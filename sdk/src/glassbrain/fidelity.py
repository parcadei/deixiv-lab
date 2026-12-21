"""Axis 1: Linear-vs-SAE Fidelity Gap audit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from glassbrain._math import (
    EPS,
    fit_ridge_classifier,
    fit_ridge_direction,
    kl_divergence_from_logits,
    predict_ridge_classifier,
    stratified_split,
    to_numpy_f64,
    to_numpy_int64,
)


@dataclass(frozen=True)
class FidelityReport:
    """Comparison of a regularized linear readout probe vs. a 4x-overcomplete TopK SAE."""

    d_model: int
    dict_size: int
    topk: int
    effective_linear_rank: int
    n_train: int
    n_test: int
    task_kind: str
    linear_score: float
    sae_score: float
    accuracy_or_r2_gap: float
    linear_recon_mse: float
    sae_recon_mse: float
    kl_linear: float | None
    kl_sae: float | None
    prefer_linear: bool
    kl_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TopKAutoencoder(nn.Module):
    """Deterministic TopK Sparse Autoencoder with unit-norm decoder columns."""

    def __init__(self, d_model: int, expansion: int = 4, topk: int = 16) -> None:
        super().__init__()
        if d_model <= 0 or expansion <= 0 or topk <= 0:
            raise ValueError(
                f"Invalid SAE dimensions: d_model={d_model}, expansion={expansion}, topk={topk}."
            )
        dict_size = d_model * expansion
        if topk > dict_size:
            raise ValueError(f"topk ({topk}) cannot exceed dict_size ({dict_size}).")
        self.d_model = d_model
        self.expansion = expansion
        self.dict_size = dict_size
        self.topk = topk
        self.pre_bias = nn.Parameter(torch.zeros(d_model))
        self.encoder = nn.Linear(d_model, dict_size, bias=True)
        self.decoder = nn.Linear(dict_size, d_model, bias=False)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Project every decoder dictionary column onto the unit L2 sphere."""
        weight = self.decoder.weight
        norms = torch.linalg.norm(weight, dim=0, keepdim=True).clamp_min(1e-12)
        weight.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return sparse nonnegative TopK latent codes [N, dict_size]."""
        pre_acts = torch.relu(self.encoder(x - self.pre_bias))
        values, indices = torch.topk(pre_acts, k=self.topk, dim=-1)
        sparse = torch.zeros_like(pre_acts)
        sparse.scatter_(dim=-1, index=indices, src=values)
        return sparse

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (reconstructed_x [N, d_model], sparse_codes [N, dict_size])."""
        codes = self.encode(x)
        recon = self.decoder(codes) + self.pre_bias
        return recon, codes


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    if denom <= EPS:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _train_topk_sae(
    x_train: np.ndarray,
    expansion: int,
    topk: int,
    epochs: int,
    lr: float,
    seed: int,
) -> TopKAutoencoder:
    """Train a TopK SAE deterministically on CPU float32 using full-batch Adam."""
    # Explicit CPU seed keeps training reproducible regardless of global RNG state.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d_model = x_train.shape[1]
    sae = TopKAutoencoder(d_model=d_model, expansion=expansion, topk=topk)
    with torch.no_grad():
        # Match decoder norm and center pre_bias to training mean for stable TopK training.
        enc_w = torch.randn(sae.encoder.weight.shape, generator=gen, dtype=torch.float32)
        enc_w = enc_w / torch.linalg.norm(enc_w, dim=1, keepdim=True).clamp_min(1e-12)
        sae.encoder.weight.copy_(enc_w)
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(enc_w.T)
        sae.normalize_decoder_()
        mean_vec = torch.from_numpy(x_train.mean(axis=0).astype(np.float32))
        sae.pre_bias.copy_(mean_vec)

    x_tensor = torch.from_numpy(x_train.astype(np.float32))
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        recon, _ = sae(x_tensor)
        loss = torch.mean((recon - x_tensor) ** 2)
        loss.backward()
        optimizer.step()
        sae.normalize_decoder_()
    sae.eval()
    return sae


def audit_fidelity(
    activations: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    *,
    task_kind: str = "classification",
    expansion: int = 4,
    topk: int | None = None,
    ridge_alpha: float = 1.0,
    sae_epochs: int = 120,
    sae_lr: float = 2e-2,
    train_frac: float = 0.7,
    seed: int = 0,
    logits_fn: Callable[[np.ndarray], np.ndarray | torch.Tensor] | None = None,
    kl_tolerance: float = 1e-4,
) -> FidelityReport:
    """Compare a regularized linear probe against a matched overcomplete TopK SAE.

    Args:
        activations: Layer activations of shape ``[N, d]``.
        labels: Discrete class labels (``classification``) or float targets (``regression``).
        logits_fn: Optional callable mapping activations ``[M, d]`` to downstream model logits
            ``[M, V]``. When supplied, reports exact downstream KL divergence caused by replacing
            held-out activations with matched-rank SVD linear reconstruction vs. TopK SAE reconstruction.
        kl_tolerance: Tie-breaking tolerance favoring linear when KL is within tolerance.
    """
    h = to_numpy_f64(activations)
    if h.ndim != 2 or h.shape[0] < 4 or h.shape[1] < 1:
        raise ValueError(f"Expected activations shape [N>=4, d>=1], got {h.shape}.")
    n_samples, d_model = h.shape
    resolved_topk = min(d_model * expansion, max(4, d_model // 2)) if topk is None else topk

    if task_kind == "classification":
        y_cls = to_numpy_int64(labels)
        if y_cls.shape[0] != n_samples:
            raise ValueError(f"Label count {y_cls.shape[0]} != activation rows {n_samples}.")
        train_idx, test_idx = stratified_split(y_cls, train_frac=train_frac, seed=seed)
        classes = np.unique(y_cls)
    elif task_kind == "regression":
        y_reg = to_numpy_f64(labels).reshape(-1)
        if y_reg.shape[0] != n_samples:
            raise ValueError(f"Target count {y_reg.shape[0]} != activation rows {n_samples}.")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_samples)
        n_train = max(2, min(n_samples - 2, int(round(n_samples * train_frac))))
        train_idx = np.sort(perm[:n_train])
        test_idx = np.sort(perm[n_train:])
        classes = np.asarray([], dtype=np.int64)
    else:
        raise ValueError(f"task_kind must be 'classification' or 'regression', got {task_kind!r}.")

    h_train = h[train_idx]
    h_test = h[test_idx]
    h_mean = h_train.mean(axis=0)
    scale = float(np.sqrt(np.mean((h_train - h_mean) ** 2)))
    scale = scale if scale > EPS else 1.0
    h_train_n = (h_train - h_mean) / scale
    h_test_n = (h_test - h_mean) / scale

    sae = _train_topk_sae(
        h_train_n,
        expansion=expansion,
        topk=resolved_topk,
        epochs=sae_epochs,
        lr=sae_lr,
        seed=seed,
    )
    with torch.no_grad():
        sae_recon_train_n, sae_codes_train = sae(torch.from_numpy(h_train_n.astype(np.float32)))
        sae_recon_test_n, sae_codes_test = sae(torch.from_numpy(h_test_n.astype(np.float32)))
    z_train = sae_codes_train.numpy().astype(np.float64)
    z_test = sae_codes_test.numpy().astype(np.float64)
    h_sae_test = sae_recon_test_n.numpy().astype(np.float64) * scale + h_mean
    sae_recon_mse = float(np.mean((h_test - h_sae_test) ** 2))

    # Linear matched-rank baseline reconstruction truncated by numerical SVD rank.
    _, s_vals, vt = np.linalg.svd(h_train - h_mean, full_matrices=False)
    num_rank = int(np.sum(s_vals > 1e-10 * s_vals[0])) if s_vals.size > 0 and s_vals[0] > 0 else 0
    lin_rank = min(resolved_topk, num_rank)
    basis = vt[:lin_rank]
    h_lin_test = h_mean + (h_test - h_mean) @ basis.T @ basis
    linear_recon_mse = float(np.mean((h_test - h_lin_test) ** 2))

    if task_kind == "classification":
        w_lin, b_lin = fit_ridge_classifier(h_train_n, y_cls[train_idx], classes, alpha=ridge_alpha)
        pred_lin = predict_ridge_classifier(h_test_n, w_lin, b_lin, classes)
        linear_score = float(np.mean(pred_lin == y_cls[test_idx]))

        w_sae, b_sae = fit_ridge_classifier(z_train, y_cls[train_idx], classes, alpha=ridge_alpha)
        pred_sae = predict_ridge_classifier(z_test, w_sae, b_sae, classes)
        sae_score = float(np.mean(pred_sae == y_cls[test_idx]))
    else:
        w_lin, b_lin = fit_ridge_direction(h_train_n, y_reg[train_idx], alpha=ridge_alpha)
        pred_lin = h_test_n @ w_lin + b_lin
        linear_score = _r2_score(y_reg[test_idx], pred_lin)

        w_sae, b_sae = fit_ridge_direction(z_train, y_reg[train_idx], alpha=ridge_alpha)
        pred_sae = z_test @ w_sae + b_sae
        sae_score = _r2_score(y_reg[test_idx], pred_sae)

    kl_linear: float | None = None
    kl_sae: float | None = None
    kl_source = "unavailable"
    if logits_fn is not None:
        clean_logits = logits_fn(h_test)
        lin_logits = logits_fn(h_lin_test)
        sae_logits = logits_fn(h_sae_test)
        kl_linear = kl_divergence_from_logits(clean_logits, lin_logits)
        kl_sae = kl_divergence_from_logits(clean_logits, sae_logits)
        kl_source = "downstream_logits"

    gap = linear_score - sae_score
    if kl_linear is not None and kl_sae is not None:
        prefer_linear = bool(gap >= -1e-6 and kl_linear <= kl_sae + kl_tolerance)
    else:
        prefer_linear = bool(gap >= -1e-6)

    return FidelityReport(
        d_model=d_model,
        dict_size=d_model * expansion,
        topk=resolved_topk,
        effective_linear_rank=lin_rank,
        n_train=int(train_idx.size),
        n_test=int(test_idx.size),
        task_kind=task_kind,
        linear_score=linear_score,
        sae_score=sae_score,
        accuracy_or_r2_gap=gap,
        linear_recon_mse=linear_recon_mse,
        sae_recon_mse=sae_recon_mse,
        kl_linear=kl_linear,
        kl_sae=kl_sae,
        prefer_linear=prefer_linear,
        kl_source=kl_source,
    )

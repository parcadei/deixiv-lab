"""Axis 4: White-Box Secondary-Copy Leak Audit & Multi-Rank Iterative Nullspace Erasure."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from glassbrain._math import (
    EPS,
    fit_ridge_classifier,
    predict_ridge_classifier,
    stratified_split,
    to_numpy_f64,
    to_numpy_int64,
    unit_vector,
)


@dataclass(frozen=True)
class LeakReport:
    """Result of auditing an erased representation for hidden linear or nonlinear copies."""

    n_classes: int
    chance_accuracy: float
    pre_erasure_linear_acc: float
    post_rank1_linear_acc: float
    post_rank1_mlp_acc: float
    linear_excess_recovery: float
    mlp_excess_recovery: float
    secondary_copy_detected: bool
    leak_kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ErasureStep:
    """Per-rank trajectory entry from iterative multi-rank nullspace erasure."""

    rank: int
    linear_acc: float
    mlp_acc: float
    linear_excess: float
    retained_variance_frac: float
    retained_task_acc: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ErasureReport:
    """Result of multi-rank iterative orthogonal erasure (GRIP+TRACE-style nullspace removal)."""

    ranks_removed: int
    chance_accuracy: float
    final_linear_acc: float
    final_mlp_acc: float
    final_linear_excess: float
    final_mlp_excess: float
    retained_variance_frac: float
    retained_task_acc: float | None
    steps: list[ErasureStep]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ranks_removed": self.ranks_removed,
            "chance_accuracy": self.chance_accuracy,
            "final_linear_acc": self.final_linear_acc,
            "final_mlp_acc": self.final_mlp_acc,
            "final_linear_excess": self.final_linear_excess,
            "final_mlp_excess": self.final_mlp_excess,
            "retained_variance_frac": self.retained_variance_frac,
            "retained_task_acc": self.retained_task_acc,
            "steps": [step.to_dict() for step in self.steps],
        }


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> float:
    """Compute macro-averaged recall so chance accuracy is strictly 1/K under class imbalance."""
    recalls: list[float] = []
    for cls in classes:
        mask = y_true == cls
        if np.any(mask):
            recalls.append(float(np.mean(y_pred[mask] == cls)))
    return float(np.mean(recalls)) if recalls else 0.0


def _balanced_accuracy_idx(y_true_idx: np.ndarray, y_pred_idx: np.ndarray, n_classes: int) -> float:
    recalls: list[float] = []
    for idx in range(n_classes):
        mask = y_true_idx == idx
        if np.any(mask):
            recalls.append(float(np.mean(y_pred_idx[mask] == idx)))
    return float(np.mean(recalls)) if recalls else 0.0


def _train_eval_mlp(
    x_train: np.ndarray,
    y_train_idx: np.ndarray,
    x_test: np.ndarray,
    y_test_idx: np.ndarray,
    n_classes: int,
    *,
    hidden_dim: int = 64,
    epochs: int = 160,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> float:
    """Train a deterministic 2-layer GELU MLP probe on CPU float32 and return held-out accuracy."""
    # Standardize per training split so nonlinear probes work cleanly even after erasure shrinks norm.
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    xt = torch.from_numpy(((x_train - mean) / std).astype(np.float32))
    xv = torch.from_numpy(((x_test - mean) / std).astype(np.float32))
    yt = torch.from_numpy(y_train_idx.astype(np.int64))

    gen = torch.Generator(device="cpu").manual_seed(seed)
    d_in = x_train.shape[1]
    fc1 = nn.Linear(d_in, hidden_dim)
    fc2 = nn.Linear(hidden_dim, n_classes)
    with torch.no_grad():
        fc1.weight.copy_(
            torch.randn(fc1.weight.shape, generator=gen) * (1.0 / np.sqrt(max(d_in, 1)))
        )
        fc1.bias.zero_()
        fc2.weight.copy_(
            torch.randn(fc2.weight.shape, generator=gen) * (1.0 / np.sqrt(max(hidden_dim, 1)))
        )
        fc2.bias.zero_()

    probe = nn.Sequential(fc1, nn.GELU(), fc2)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    probe.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(probe(xt), yt)
        loss.backward()
        optimizer.step()

    probe.eval()
    with torch.no_grad():
        preds = probe(xv).argmax(dim=-1).cpu().numpy()
    return _balanced_accuracy_idx(y_test_idx, preds, n_classes)


def _dominant_discriminant_unit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    classes: np.ndarray,
    alpha: float,
) -> np.ndarray | None:
    """Return the dominant unit-norm discriminant direction from a fitted ridge classifier."""
    w, _ = fit_ridge_classifier(x_train, y_train, classes, alpha=alpha)
    if len(classes) == 2:
        diff = w[1] - w[0]
        if float(np.linalg.norm(diff)) <= EPS:
            return None
        return unit_vector(diff)
    _, s, vt = np.linalg.svd(w, full_matrices=False)
    if s.size == 0 or s[0] <= EPS:
        return None
    return unit_vector(vt[0])


def _project_out_basis(x: np.ndarray, basis_rows: list[np.ndarray]) -> np.ndarray:
    if not basis_rows:
        return x.copy()
    q = np.vstack(basis_rows)
    return x - (x @ q.T) @ q


def _append_orthonormal(basis_rows: list[np.ndarray], vec: np.ndarray) -> bool:
    """Append vec orthogonalized via two-pass modified Gram-Schmidt; return False if dependent."""
    v = vec.copy()
    for _ in range(2):
        for q in basis_rows:
            v = v - float(np.dot(v, q)) * q
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8:
        return False
    basis_rows.append(v / norm)
    return True


def audit_secondary_leak(
    activations: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    *,
    ridge_alpha: float = 1.0,
    mlp_hidden_dim: int = 64,
    mlp_epochs: int = 160,
    train_frac: float = 0.7,
    excess_threshold: float = 0.10,
    seed: int = 0,
) -> LeakReport:
    """Perform 1st-rank orthogonal projection erasure and probe for hidden secondary copies.

    Detects the classic "fake unlearning" failure mode where erasing a single linear probe
    direction drops that probe to chance while fresh orthogonal linear or nonlinear MLP probes
    still recover the supposedly erased concept well above chance.
    """
    h = to_numpy_f64(activations)
    y = to_numpy_int64(labels)
    if h.ndim != 2 or h.shape[0] != y.size or h.shape[0] < 4:
        raise ValueError(f"Invalid shapes for leak audit: H={h.shape}, y={y.shape}.")
    classes = np.unique(y)
    n_classes = int(classes.size)
    if n_classes < 2:
        raise ValueError("Need at least 2 distinct classes for leak audit.")
    chance = 1.0 / float(n_classes)
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[int(c)] for c in y], dtype=np.int64)

    train_idx, test_idx = stratified_split(y, train_frac=train_frac, seed=seed)
    h_mean = h[train_idx].mean(axis=0)
    h_train = h[train_idx] - h_mean
    h_test = h[test_idx] - h_mean

    w_pre, b_pre = fit_ridge_classifier(h_train, y[train_idx], classes, alpha=ridge_alpha)
    pre_preds = predict_ridge_classifier(h_test, w_pre, b_pre, classes)
    pre_acc = _balanced_accuracy(y[test_idx], pre_preds, classes)

    u1 = _dominant_discriminant_unit(h_train, y[train_idx], classes, alpha=ridge_alpha)
    if u1 is None:
        # Zero-rank linear erasure: still train fresh nonlinear MLP probe to catch pure XOR copies!
        h_train_e = h_train
        h_test_e = h_test
    else:
        h_train_e = h_train - np.outer(h_train @ u1, u1)
        h_test_e = h_test - np.outer(h_test @ u1, u1)

    w_post, b_post = fit_ridge_classifier(h_train_e, y[train_idx], classes, alpha=ridge_alpha)
    post_preds = predict_ridge_classifier(h_test_e, w_post, b_post, classes)
    post_lin_acc = _balanced_accuracy(y[test_idx], post_preds, classes)
    post_mlp_acc = _train_eval_mlp(
        h_train_e,
        y_idx[train_idx],
        h_test_e,
        y_idx[test_idx],
        n_classes=n_classes,
        hidden_dim=mlp_hidden_dim,
        epochs=mlp_epochs,
        seed=seed + 17,
    )

    lin_excess = max(0.0, post_lin_acc - chance)
    mlp_excess = max(0.0, post_mlp_acc - chance)
    lin_leak = lin_excess > excess_threshold
    mlp_leak = mlp_excess > excess_threshold
    if lin_leak and mlp_leak:
        leak_kind = "linear_and_nonlinear"
    elif lin_leak:
        leak_kind = "orthogonal_linear_copy"
    elif mlp_leak:
        leak_kind = "nonlinear_hidden_copy"
    else:
        leak_kind = "none"

    return LeakReport(
        n_classes=n_classes,
        chance_accuracy=chance,
        pre_erasure_linear_acc=pre_acc,
        post_rank1_linear_acc=post_lin_acc,
        post_rank1_mlp_acc=post_mlp_acc,
        linear_excess_recovery=lin_excess,
        mlp_excess_recovery=mlp_excess,
        secondary_copy_detected=bool(lin_leak or mlp_leak),
        leak_kind=leak_kind,
    )


def iterative_nullspace_erase(
    activations: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    *,
    task_labels: np.ndarray | torch.Tensor | None = None,
    max_ranks: int = 12,
    target_excess: float = 0.05,
    ridge_alpha: float = 1.0,
    mlp_hidden_dim: int = 64,
    mlp_epochs: int = 140,
    train_frac: float = 0.7,
    eval_mlp_each_step: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, ErasureReport]:
    """Iteratively remove orthogonal concept directions to drive recovery toward chance.

    Returns ``(erased_activations [N, d], basis_Q [r, d], ErasureReport)``.
    """
    h = to_numpy_f64(activations)
    y = to_numpy_int64(labels)
    if h.ndim != 2 or h.shape[0] != y.size or max_ranks < 1:
        raise ValueError("Invalid inputs to iterative_nullspace_erase.")
    classes = np.unique(y)
    n_classes = int(classes.size)
    if n_classes < 2:
        raise ValueError("Need at least 2 distinct classes for erasure.")
    chance = 1.0 / float(n_classes)
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[int(c)] for c in y], dtype=np.int64)

    y_task = to_numpy_int64(task_labels) if task_labels is not None else None
    task_classes = np.unique(y_task) if y_task is not None else None
    if y_task is not None and y_task.size != y.size:
        raise ValueError("task_labels length must match activations rows.")

    train_idx, test_idx = stratified_split(y, train_frac=train_frac, seed=seed)
    h_mean = h[train_idx].mean(axis=0)
    h_centered_all = h - h_mean
    h_train = h_centered_all[train_idx]
    h_test = h_centered_all[test_idx]
    total_var = max(float(np.sum(h_test**2)), EPS)

    basis_rows: list[np.ndarray] = []
    steps: list[ErasureStep] = []
    limit = min(max_ranks, h.shape[1])

    for rank in range(1, limit + 1):
        curr_train = _project_out_basis(h_train, basis_rows)
        u_next = _dominant_discriminant_unit(curr_train, y[train_idx], classes, alpha=ridge_alpha)
        if u_next is None or not _append_orthonormal(basis_rows, u_next):
            break
        erased_train = _project_out_basis(h_train, basis_rows)
        erased_test = _project_out_basis(h_test, basis_rows)
        w_eval, b_eval = fit_ridge_classifier(
            erased_train, y[train_idx], classes, alpha=ridge_alpha
        )
        lin_preds = predict_ridge_classifier(erased_test, w_eval, b_eval, classes)
        lin_acc = _balanced_accuracy(y[test_idx], lin_preds, classes)
        lin_excess = max(0.0, lin_acc - chance)
        retained_var = float(np.sum(erased_test**2) / total_var)

        retained_task_acc: float | None = None
        if y_task is not None and task_classes is not None and task_classes.size >= 2:
            wt, bt = fit_ridge_classifier(
                erased_train, y_task[train_idx], task_classes, alpha=ridge_alpha
            )
            retained_task_acc = float(
                np.mean(
                    predict_ridge_classifier(erased_test, wt, bt, task_classes) == y_task[test_idx]
                )
            )

        step_mlp_acc = (
            _train_eval_mlp(
                erased_train,
                y_idx[train_idx],
                erased_test,
                y_idx[test_idx],
                n_classes=n_classes,
                hidden_dim=mlp_hidden_dim,
                epochs=mlp_epochs,
                seed=seed + 31 + rank,
            )
            if eval_mlp_each_step
            else float("nan")
        )
        steps.append(
            ErasureStep(
                rank=len(basis_rows),
                linear_acc=lin_acc,
                mlp_acc=step_mlp_acc if eval_mlp_each_step else -1.0,
                linear_excess=lin_excess,
                retained_variance_frac=retained_var,
                retained_task_acc=retained_task_acc,
            )
        )
        if lin_excess <= target_excess:
            break

    final_train = _project_out_basis(h_train, basis_rows)
    final_test = _project_out_basis(h_test, basis_rows)
    final_mlp = _train_eval_mlp(
        final_train,
        y_idx[train_idx],
        final_test,
        y_idx[test_idx],
        n_classes=n_classes,
        hidden_dim=mlp_hidden_dim,
        epochs=mlp_epochs,
        seed=seed + 101,
    )
    if steps:
        final_lin = steps[-1].linear_acc
        final_var = steps[-1].retained_variance_frac
        final_task = steps[-1].retained_task_acc
    else:
        final_lin = chance
        final_var = 1.0
        final_task = None

    # Fill the last step's MLP accuracy with the exact final MLP probe result.
    if steps and not eval_mlp_each_step:
        last = steps[-1]
        steps[-1] = ErasureStep(
            rank=last.rank,
            linear_acc=last.linear_acc,
            mlp_acc=final_mlp,
            linear_excess=last.linear_excess,
            retained_variance_frac=last.retained_variance_frac,
            retained_task_acc=last.retained_task_acc,
        )

    erased_all = _project_out_basis(h_centered_all, basis_rows) + h_mean
    basis_q = (
        np.vstack(basis_rows)
        if basis_rows
        else np.zeros((0, h.shape[1]), dtype=np.float64)
    )
    report = ErasureReport(
        ranks_removed=int(basis_q.shape[0]),
        chance_accuracy=chance,
        final_linear_acc=final_lin,
        final_mlp_acc=final_mlp,
        final_linear_excess=max(0.0, final_lin - chance),
        final_mlp_excess=max(0.0, final_mlp - chance),
        retained_variance_frac=final_var,
        retained_task_acc=final_task,
        steps=steps,
    )
    return erased_all, basis_q, report

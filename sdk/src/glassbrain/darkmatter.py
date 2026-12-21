"""Path mediation, orthogonal energy accounting, and rotary score routing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor

from glassbrain._math import round_canonical, to_numpy_f64
from glassbrain.certificate import GLASSBRAIN_VERSION, canonical_sha256


@torch.no_grad()
def audit_transcoder_commutator(
    layer_fn: Callable, transcoder_fn: Callable, x_clean: Tensor, x_corrupt: Tensor
) -> dict[str, float]:
    """Signed recovery of the true finite shift; over-recovery is not clipped."""

    def shift(fn):
        def evaluate(x):
            out = fn(x)
            return to_numpy_f64(out[0] if isinstance(out, tuple) else out)

        a, b = evaluate(x_clean), evaluate(x_corrupt)
        if a.shape != b.shape:
            raise ValueError("Mismatched clean and corrupt shapes")
        return b - a

    real, surrogate = shift(layer_fn), shift(transcoder_fn)
    energy = np.sum(real**2)
    if not energy or real.shape != surrogate.shape:
        raise ValueError("Need matching shapes and a nonzero true path shift")
    recovery = float(np.sum(real * surrogate) / energy)
    return {
        "norm_defect": float(np.linalg.norm(real - surrogate) / np.sqrt(energy)),
        "causal_recovery": recovery,
        "missed_causal_fraction": 1 - recovery,
    }


@torch.enable_grad()
def audit_dark_matter(
    h_orig: Tensor, h_recon: Tensor, classifier_fn: Callable, targets: Tensor
) -> dict[str, float]:
    """Mean per-row energy fractions for the span of each reconstruction.

    targets selects one class per row vs its strongest other class. The gradient
    is local to the original state; decision flips use actual reconstructed logits.
    The classifier must operate independently on rows.
    """
    if h_orig.ndim != 2 or not h_orig.numel() or h_orig.shape != h_recon.shape:
        raise ValueError("Expected matching nonempty [N,d] tensors")
    h, r = map(to_numpy_f64, (h_orig, h_recon))
    energy = np.sum(h * h, axis=1)
    if np.any(energy == 0):
        raise ValueError("Energy fractions undefined for zero input rows")
    x = h_orig.detach().requires_grad_()
    z = classifier_fn(x)
    with torch.no_grad():
        zr = classifier_fn(h_recon)
    y = torch.as_tensor(targets, device=x.device)
    if (
        z.ndim != 2
        or z.shape[1] < 2
        or len(z) != len(h)
        or z.shape != zr.shape
        or y.shape != (len(h),)
        or y.is_floating_point()
        or not ((y >= 0) & (y < z.shape[1])).all()
        or not torch.isfinite(z).all()
        or not torch.isfinite(zr).all()
    ):
        raise ValueError("Expected finite [N,C] logits and valid [N] class indices")
    index = y.long()[:, None]
    margin = z.gather(1, index) - z.scatter(1, index, -torch.inf).max(1, keepdim=True).values
    grad = to_numpy_f64(torch.autograd.grad(margin.sum(), x)[0])

    def project(a, direction):
        denom = np.sum(direction**2, axis=1, keepdims=True)
        return direction * (
            np.sum(a * direction, axis=1, keepdims=True) / np.where(denom == 0, 1, denom)
        )

    mapped = project(h, r)
    residual = h - mapped
    normal = grad - project(grad, r)
    normal[np.linalg.norm(normal, axis=1) <= 1e-12 * np.linalg.norm(grad, axis=1)] = 0
    active = project(residual, normal)

    def fraction(v):
        return float(np.mean(np.sum(v**2, axis=1) / energy))

    return {
        "mapped_fraction": fraction(mapped),
        "active_dark_fraction": fraction(active),
        "null_dark_fraction": fraction(residual - active),
        "decision_flip_rate": float((z.argmax(1) != zr.argmax(1)).sum().item() / len(h)),
    }


def rope_factored_svd_routing(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, rank: int = 32
) -> dict[str, float]:
    """Score R² for [...,T,d] Q/K. Use split-half RoPE tables of width d/2 or d."""
    q, k, c, s = map(to_numpy_f64, (q, k, cos, sin))
    if (
        q.shape != k.shape
        or q.ndim < 2
        or not q.size
        or q.shape[-1] % 2
        or c.shape != s.shape
        or not c.ndim
        or rank < 1
    ):
        raise ValueError("Expected matching even-width Q/K, matching tables and positive rank")
    d = q.shape[-1]
    if c.shape[-1] == d // 2:
        c, s = np.concatenate([c, c], -1), np.concatenate([s, s], -1)
    if c.shape[-1] != d or np.broadcast_shapes(q.shape, c.shape) != q.shape:
        raise ValueError("Incompatible rotary tables")

    def rotate(x):
        left, right = np.split(x, 2, axis=-1)
        return x * c + np.concatenate([-right, left], -1) * s

    # Joint QR preserves Frobenius errors, including centering, without T² scores.
    def factors(x):
        rotated = rotate(x)
        packed = np.concatenate((rotated, x, np.ones_like(x[..., :1])), axis=-1)
        r = np.linalg.qr(packed, mode="r")
        return np.split(r, (d, 2 * d), axis=-1)

    rq, plain_q, ones_q = factors(q)
    rk, plain_k, ones_k = factors(k)
    scores = rq @ rk.swapaxes(-1, -2)
    ones = ones_q @ ones_k.swapaxes(-1, -2)
    mean = np.sum(scores * ones) / np.sum(ones**2)
    variance = np.sum((scores - mean * ones) ** 2)
    u, sigma, vt = np.linalg.svd(scores, full_matrices=False)
    left = u * sigma[..., None, :]
    tolerance = np.finfo(float).eps ** 2 * np.sum(scores**2) * 100

    def r2(pred):
        error = np.sum((scores - pred) ** 2)
        if variance <= tolerance:
            return float(error <= tolerance)
        return float(1 - error / variance)

    return {
        "exact_r2": r2(left @ vt),
        "rank_r2": r2(left[..., :rank] @ vt[..., :rank, :]),
        "unrotated_r2": r2(plain_q @ plain_k.swapaxes(-1, -2)),
    }


def dark_matter_certificate(
    dark: dict, *, commutator: dict | None = None, routing: dict | None = None
) -> dict[str, Any]:
    """Seal the energy audit and optional complementary measurements."""
    cert = round_canonical(
        {
            "schema_version": "DarkMatterCertV1",
            "glassbrain_version": GLASSBRAIN_VERSION,
            "dark_matter": dark,
            "commutator": commutator,
            "routing": routing,
        }
    )
    cert["canonical_sha256"] = canonical_sha256(cert)
    return cert

"""Shared deterministic numerical, linear-algebra, and canonical JSON helpers."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
import torch

CANONICAL_FLOAT_DECIMALS = 6
EPS = 1e-12


def to_numpy_f64(array: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a contiguous float64 NumPy array."""
    if isinstance(array, torch.Tensor):
        # Move off accelerators (e.g. MPS, which lacks float64) before casting to float64.
        out = array.detach().to("cpu").to(dtype=torch.float64).numpy()
    else:
        out = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError("Input array contains non-finite values (NaN or Inf).")
    return np.ascontiguousarray(out, dtype=np.float64)


def to_numpy_int64(array: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert integer labels to a contiguous 1-D int64 NumPy array."""
    if isinstance(array, torch.Tensor):
        out = array.detach().to(device="cpu", dtype=torch.int64).numpy()
    else:
        out = np.asarray(array, dtype=np.int64)
    if out.ndim != 1:
        raise ValueError(f"Expected 1-D label array, got shape {out.shape}.")
    return np.ascontiguousarray(out, dtype=np.int64)


def unit_vector(vec: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Return unit-normalized copy of a 1-D vector, failing explicitly on zero norm."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains non-finite values.")
    norm = float(np.linalg.norm(arr))
    if norm <= eps:
        raise ValueError(f"Cannot normalize near-zero vector (norm={norm:.3e} <= {eps:.3e}).")
    return arr / norm


def stratified_split(
    labels: np.ndarray,
    train_frac: float = 0.7,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified train/test index split for discrete class labels."""
    y = to_numpy_int64(labels)
    if not (0.1 <= train_frac <= 0.9):
        raise ValueError(f"train_frac must be in [0.1, 0.9], got {train_frac}.")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("Need at least 2 distinct classes for stratified split.")
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in classes:
        cls_indices = np.flatnonzero(y == cls).copy()
        if len(cls_indices) < 2:
            raise ValueError(
                f"Class {int(cls)} has only {len(cls_indices)} sample(s); need >= 2 for split."
            )
        rng.shuffle(cls_indices)
        n_train = max(1, min(len(cls_indices) - 1, int(round(len(cls_indices) * train_frac))))
        train_idx.extend(int(i) for i in cls_indices[:n_train])
        test_idx.extend(int(i) for i in cls_indices[n_train:])
    train_arr = np.asarray(sorted(train_idx), dtype=np.int64)
    test_arr = np.asarray(sorted(test_idx), dtype=np.int64)
    return train_arr, test_arr


def fit_ridge_direction(
    features: np.ndarray,
    targets: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Fit exact regularized linear ridge regression (w, b) using dual/primal SVD in float64."""
    if alpha < 0.0 or not math.isfinite(alpha):
        raise ValueError(f"Ridge alpha must be finite and >= 0, got {alpha}.")
    x = to_numpy_f64(features)
    y = to_numpy_f64(targets).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError(f"Invalid shapes for ridge fit: X={x.shape}, y={y.shape}.")
    x_mean = x.mean(axis=0)
    y_mean = float(y.mean())
    xc = x - x_mean
    yc = y - y_mean
    # SVD solves both over- and under-determined systems stably without forming X^T X.
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    denom = s * s + alpha
    # Avoid dividing by zero when alpha == 0 and a singular value is zero.
    coeffs = np.where(denom > EPS, (s * (u.T @ yc)) / denom, 0.0)
    w = vt.T @ coeffs
    b = y_mean - float(x_mean @ w)
    return w, b


def fit_ridge_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    classes: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit multi-class one-vs-rest exact ridge classifier returning (W [C, d], b [C])."""
    x = to_numpy_f64(x_train)
    y = to_numpy_int64(y_train)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Invalid shapes for classifier fit: X={x.shape}, y={y.shape}.")
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError("Classifier requires at least 2 classes.")
    x_mean = x.mean(axis=0)
    xc = x - x_mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    denom = s * s + alpha
    filter_mat = np.where(denom > EPS, s / denom, 0.0)
    targets = np.zeros((x.shape[0], n_classes), dtype=np.float64)
    for idx, cls in enumerate(classes):
        targets[:, idx] = (y == cls).astype(np.float64)
    t_mean = targets.mean(axis=0)
    tc = targets - t_mean
    # (vt.T * filter) @ (u.T @ tc) -> [d, C]
    w_t = vt.T @ (filter_mat[:, None] * (u.T @ tc))
    w = w_t.T
    b = t_mean - x_mean @ w_t
    return w, b


def predict_ridge_classifier(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """Predict discrete class labels from a fitted ridge classifier."""
    scores = to_numpy_f64(x) @ w.T + b[None, :]
    return classes[np.argmax(scores, axis=1)]


def kl_divergence_from_logits(
    logits_p: np.ndarray | torch.Tensor,
    logits_q: np.ndarray | torch.Tensor,
) -> float:
    """Compute mean KL(softmax(logits_p) || softmax(logits_q)) along the last axis in float64."""
    p_log = _log_softmax_f64(to_numpy_f64(logits_p))
    q_log = _log_softmax_f64(to_numpy_f64(logits_q))
    if p_log.shape != q_log.shape:
        raise ValueError(f"Logit shape mismatch: {p_log.shape} vs {q_log.shape}.")
    p_prob = np.exp(p_log)
    kl = np.sum(p_prob * (p_log - q_log), axis=-1)
    # Clamp tiny negative rounding noise (e.g., -1e-16) to exact 0.0.
    mean_kl = float(np.mean(np.maximum(kl, 0.0)))
    if not math.isfinite(mean_kl):
        raise ValueError("Computed KL divergence is non-finite.")
    return mean_kl


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_z


def orthonormal_basis(matrix: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return orthonormal row basis Q [r, d] spanning rows of matrix [k, d] via SVD."""
    mat = to_numpy_f64(matrix)
    if mat.ndim == 1:
        mat = mat[None, :]
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros((0, mat.shape[-1] if mat.ndim >= 1 else 0), dtype=np.float64)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((0, mat.shape[1]), dtype=np.float64)
    rank = int(np.sum(s > tol * s[0]))
    return np.ascontiguousarray(vt[:rank], dtype=np.float64)


def round_canonical(value: Any, decimals: int = CANONICAL_FLOAT_DECIMALS) -> Any:
    """Recursively normalize Python/NumPy values for cross-architecture canonical JSON."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float cannot be canonically serialized: {fval!r}.")
        rounded = round(fval, decimals)
        # Normalize signed zero so -0.0 and +0.0 hash identically across platforms.
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(value, dict):
        return {str(k): round_canonical(v, decimals) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [round_canonical(v, decimals) for v in value]
    raise TypeError(f"Unsupported type for canonical serialization: {type(value).__name__}.")


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize dictionary to canonical UTF-8 JSON bytes (sorted keys, no whitespace, no NaN)."""
    normalized = round_canonical(payload)
    text = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def sha256_hex(payload: dict[str, Any]) -> str:
    """Compute SHA-256 hex digest of a canonical JSON payload."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()

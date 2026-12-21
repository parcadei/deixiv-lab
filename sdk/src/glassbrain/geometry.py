"""Axis 2: Read-vs-Control Angle (theta) audit via real counterfactual forward passes."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from glassbrain._math import EPS, fit_ridge_direction, to_numpy_f64, unit_vector


@dataclass(frozen=True)
class GeometryReport:
    """Geometric misalignment between optimal linear read direction and causal control direction."""

    d_model: int
    method: str
    theta_deg: float
    cos_theta: float
    sin_theta: float
    collateral_ratio: float | None
    is_nearly_orthogonal: bool
    causal_grad_norm: float
    linear_read_norm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_angle_metrics(
    w_read: np.ndarray | torch.Tensor,
    w_ctrl: np.ndarray | torch.Tensor,
    *,
    method: str = "direct",
    orthogonal_cos_tol: float = 0.05,
) -> GeometryReport:
    """Compute exact angle theta and naive-steering collateral ratio between two vectors."""
    r_raw = to_numpy_f64(w_read).reshape(-1)
    c_raw = to_numpy_f64(w_ctrl).reshape(-1)
    if r_raw.shape != c_raw.shape or r_raw.ndim != 1:
        raise ValueError(f"Direction shape mismatch: {r_raw.shape} vs {c_raw.shape}.")
    r_norm = float(np.linalg.norm(r_raw))
    c_norm = float(np.linalg.norm(c_raw))
    r_hat = unit_vector(r_raw)
    c_hat = unit_vector(c_raw)
    cos_theta = float(np.clip(np.dot(r_hat, c_hat), -1.0, 1.0))
    theta_rad = math.acos(cos_theta)
    theta_deg = math.degrees(theta_rad)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    nearly_orth = abs(cos_theta) < orthogonal_cos_tol
    collateral_ratio = None if abs(cos_theta) < 1e-6 else sin_theta / abs(cos_theta)
    return GeometryReport(
        d_model=int(r_hat.size),
        method=method,
        theta_deg=theta_deg,
        cos_theta=cos_theta,
        sin_theta=sin_theta,
        collateral_ratio=collateral_ratio,
        is_nearly_orthogonal=nearly_orth,
        causal_grad_norm=c_norm,
        linear_read_norm=r_norm,
    )


def estimate_causal_direction_vjp(
    margin_fn: Callable[[torch.Tensor], torch.Tensor],
    base_activations: torch.Tensor,
) -> np.ndarray:
    """Compute mean exact gradient of target logit margin w.r.t. hidden activations via autograd."""
    if base_activations.ndim != 2:
        raise ValueError(
            f"Expected 2-D base_activations [N, d], got {tuple(base_activations.shape)}."
        )
    h = base_activations.detach().clone().to(dtype=torch.float32)
    h.requires_grad_(True)
    margin = margin_fn(h)
    # Differentiate the sum (not mean) so averaging grad across rows computes exact 1/N sum grad_i.
    scalar = margin.sum() if margin.ndim > 0 else margin
    if not torch.isfinite(scalar):
        raise ValueError("margin_fn returned non-finite scalar margin.")
    grad = torch.autograd.grad(scalar, h, retain_graph=False, create_graph=False)[0]
    mean_grad = grad.mean(dim=0).detach().to("cpu").to(dtype=torch.float64).numpy()
    if not np.all(np.isfinite(mean_grad)):
        raise ValueError("Autograd produced non-finite causal gradient.")
    return mean_grad


def estimate_causal_direction_fd(
    margin_fn: Callable[[np.ndarray], float],
    base_activation: np.ndarray | torch.Tensor,
    *,
    num_directions: int = 32,
    eps: float = 1e-2,
    seed: int = 0,
) -> np.ndarray:
    """Estimate causal control direction via deterministic central finite-difference patching."""
    h0 = to_numpy_f64(base_activation).reshape(-1)
    if num_directions < 1 or eps <= 0.0:
        raise ValueError(f"Invalid FD params: num_directions={num_directions}, eps={eps}.")
    d = h0.size
    rng = np.random.default_rng(seed)
    n_dir = min(num_directions, d)
    # Use orthonormal random probes (or coordinate basis if d <= num_directions) for low variance.
    if d <= num_directions:
        basis = np.eye(d, dtype=np.float64)
    else:
        raw = rng.standard_normal((n_dir, d))
        q, _ = np.linalg.qr(raw.T, mode="reduced")
        basis = q.T
    grad_est = np.zeros(d, dtype=np.float64)
    for u in basis:
        f_plus = float(margin_fn(h0 + eps * u))
        f_minus = float(margin_fn(h0 - eps * u))
        if not (math.isfinite(f_plus) and math.isfinite(f_minus)):
            raise ValueError("margin_fn returned non-finite value during finite differences.")
        deriv = (f_plus - f_minus) / (2.0 * eps)
        grad_est += deriv * u
    if float(np.linalg.norm(grad_est)) <= EPS:
        raise ValueError("Finite-difference causal gradient collapsed to zero.")
    return grad_est


def audit_geometry(
    activations: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    *,
    w_ctrl: np.ndarray | torch.Tensor | None = None,
    margin_fn_torch: Callable[[torch.Tensor], torch.Tensor] | None = None,
    margin_fn_numpy: Callable[[np.ndarray], float] | None = None,
    ridge_alpha: float = 1.0,
    fd_directions: int = 32,
    fd_eps: float = 1e-2,
    seed: int = 0,
) -> GeometryReport:
    """Fit optimal linear read probe w_read and compare it against causal control vector w_ctrl.

    Supply exactly one of ``w_ctrl``, ``margin_fn_torch`` (exact autograd VJP on real forward
    passes), or ``margin_fn_numpy`` (central finite-difference counterfactual patching).
    """
    supplied = sum(x is not None for x in (w_ctrl, margin_fn_torch, margin_fn_numpy))
    if supplied != 1:
        raise ValueError(
            "Provide exactly one of w_ctrl, margin_fn_torch, or margin_fn_numpy."
        )
    h = to_numpy_f64(activations)
    y = to_numpy_f64(labels).reshape(-1)
    w_read, _ = fit_ridge_direction(h, y, alpha=ridge_alpha)

    if w_ctrl is not None:
        ctrl_vec = to_numpy_f64(w_ctrl).reshape(-1)
        method = "supplied_ctrl"
    elif margin_fn_torch is not None:
        h_t = (
            activations
            if isinstance(activations, torch.Tensor)
            else torch.from_numpy(h.astype(np.float32))
        )
        ctrl_vec = estimate_causal_direction_vjp(margin_fn_torch, h_t)
        method = "autograd_vjp"
    else:
        assert margin_fn_numpy is not None
        ctrl_vec = estimate_causal_direction_fd(
            margin_fn_numpy,
            h.mean(axis=0),
            num_directions=fd_directions,
            eps=fd_eps,
            seed=seed,
        )
        method = "central_fd"

    return compute_angle_metrics(w_read, ctrl_vec, method=method)

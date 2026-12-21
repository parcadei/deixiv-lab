"""Authentic tests for Axis 2: Read-vs-Control Angle theta."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from glassbrain.geometry import audit_geometry, compute_angle_metrics


def test_exact_angle_geometry_orthogonal_and_aligned() -> None:
    e0 = np.array([1.0, 0.0, 0.0, 0.0])
    e1 = np.array([0.0, 1.0, 0.0, 0.0])
    rep_orth = compute_angle_metrics(e0, e1)
    assert math.isclose(rep_orth.theta_deg, 90.0, abs_tol=1e-9)
    assert math.isclose(rep_orth.cos_theta, 0.0, abs_tol=1e-9)
    assert rep_orth.is_nearly_orthogonal is True
    assert rep_orth.collateral_ratio is None

    rep_same = compute_angle_metrics(e0, 5.0 * e0)
    assert math.isclose(rep_same.theta_deg, 0.0, abs_tol=1e-9)
    assert math.isclose(rep_same.collateral_ratio or 0.0, 0.0, abs_tol=1e-9)
    assert rep_same.is_nearly_orthogonal is False

    rep_60 = compute_angle_metrics(e0, np.array([0.5, math.sqrt(3) / 2, 0.0, 0.0]))
    assert math.isclose(rep_60.theta_deg, 60.0, abs_tol=1e-6)
    assert math.isclose(rep_60.collateral_ratio or 0.0, math.sqrt(3), abs_tol=1e-6)


def test_autograd_vjp_and_fd_agree_on_real_module() -> None:
    rng = np.random.default_rng(19)
    n, d = 64, 8
    u_read = np.zeros(d)
    u_read[0] = 1.0
    u_ctrl = np.zeros(d)
    u_ctrl[0] = math.cos(math.radians(72.0))
    u_ctrl[1] = math.sin(math.radians(72.0))

    y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    h = rng.normal(scale=0.15, size=(n, d)) + np.outer(2 * y - 1, u_read) * 1.5
    w_ctrl_t = torch.tensor(u_ctrl, dtype=torch.float32)

    rep_vjp = audit_geometry(
        h,
        y,
        margin_fn_torch=lambda x: (x @ w_ctrl_t),
    )
    rep_fd = audit_geometry(
        h,
        y,
        margin_fn_numpy=lambda x: float(np.dot(x, u_ctrl)),
        fd_directions=16,
        fd_eps=1e-3,
        seed=19,
    )
    assert rep_vjp.method == "autograd_vjp"
    assert rep_fd.method == "central_fd"
    assert abs(rep_vjp.theta_deg - 72.0) < 3.0
    assert abs(rep_fd.theta_deg - rep_vjp.theta_deg) < 1e-4
    # Confirm VJP gradient norm is NOT double-averaged by 1/N.
    assert math.isclose(rep_vjp.causal_grad_norm, 1.0, abs_tol=1e-4)


def test_geometry_requires_exactly_one_control_source() -> None:
    h = np.eye(4)
    y = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError):
        audit_geometry(h, y)
    with pytest.raises(ValueError):
        audit_geometry(h, y, w_ctrl=np.ones(4), margin_fn_numpy=lambda x: 1.0)

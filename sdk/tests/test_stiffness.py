"""Authentic tests for Axis 3: Router Stiffness & Nonlinear Sign-Flip Audit."""

from __future__ import annotations

import math

import numpy as np

from glassbrain.stiffness import audit_router_perturbation, audit_stiffness, jaccard_overlap


def test_sign_flip_rate_detects_exact_opposite_shifts_and_ignores_dead_units() -> None:
    # predicted = -vals * grads = [-1.0, -2.0, +1.0, 0.0]
    # actual    =                [+1.0, -2.0, +1.0, 0.0]  -> 1 flip out of 3 nonzero shifts!
    vals = np.array([1.0, 2.0, -1.0, 0.0])
    grads = np.array([1.0, 1.0, 1.0, 0.0])
    actual = np.array([1.0, -2.0, 1.0, 0.0])

    rep = audit_stiffness(
        vals,
        grads,
        actual,
        clean_routes=np.array([0, 1, 2]),
        ablated_routes=[np.array([0, 1, 3]), np.array([0, 1, 2])],
    )
    assert rep.n_units_tested == 4
    assert rep.n_nonzero_shifts == 3
    assert rep.sign_flip_count == 1
    assert math.isclose(rep.sign_flip_rate, 1.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(rep.router_jaccard_min, 0.5, abs_tol=1e-9)
    assert math.isclose(rep.router_jaccard_mean, 0.75, abs_tol=1e-9)
    assert rep.linear_attribution_r2 < 0.5


def test_symmetric_tolerance_sign_quantization() -> None:
    # (pred=0, actual=+1) and (pred=+1, actual=0) must be treated symmetrically as flips.
    rep1 = audit_stiffness(np.array([1.0]), np.array([0.0]), np.array([1.0]), shift_zero_tol=1e-6)
    rep2 = audit_stiffness(np.array([1.0]), np.array([-1.0]), np.array([0.0]), shift_zero_tol=1e-6)
    assert rep1.sign_flip_count == 1
    assert rep2.sign_flip_count == 1
    assert rep1.sign_flip_rate == rep2.sign_flip_rate == 1.0


def test_router_perturbation_measures_stiffness() -> None:
    rng = np.random.default_rng(3)
    d, n_exp = 12, 8
    w_stable = np.zeros((n_exp, d))
    w_stable[0, 0] = 5.0
    w_stable[1, 1] = 4.0
    h0 = np.zeros(d)
    h0[0] = 1.0
    h0[1] = 1.0

    j_mean, j_min, _ = audit_router_perturbation(
        lambda x: w_stable @ x, h0, topk=2, noise_scale=0.01, num_trials=12, seed=3
    )
    assert j_mean == 1.0 and j_min == 1.0

    # Nearly tied router flips under tiny nudges.
    w_tied = rng.normal(scale=1.0, size=(n_exp, d))
    h_tied = np.ones(d) * 1e-3
    j_mean_tied, _, _ = audit_router_perturbation(
        lambda x: w_tied @ x, h_tied, topk=2, noise_scale=5.0, num_trials=16, seed=3
    )
    assert j_mean_tied < 1.0
    assert jaccard_overlap(np.array([1, 2]), np.array([2, 3])) == pytest.approx(1.0 / 3.0)


import pytest  # noqa: E402

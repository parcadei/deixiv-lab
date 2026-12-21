"""Authentic tests for Axis 4: Secondary-Copy Leak Audit & Iterative Nullspace Erasure."""

from __future__ import annotations

import numpy as np

from glassbrain.leak import audit_secondary_leak, iterative_nullspace_erase


def test_catches_fake_unlearning_from_redundant_orthogonal_linear_copies() -> None:
    rng = np.random.default_rng(21)
    n, d = 120, 16
    y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    sign = (2 * y - 1).astype(np.float64)
    # Include independent task signal on dims 3..15 so retained variance is realistic.
    h = rng.normal(scale=1.2, size=(n, d))
    # Plant 3 orthogonal redundant copies of the same binary concept on dims 0..2.
    h[:, 0] = 3.0 * sign + rng.normal(scale=0.35, size=n)
    h[:, 1] = 2.2 * sign + rng.normal(scale=0.35, size=n)
    h[:, 2] = 1.8 * sign + rng.normal(scale=0.35, size=n)

    leak = audit_secondary_leak(h, y, excess_threshold=0.10, mlp_epochs=100, seed=21)
    assert leak.pre_erasure_linear_acc >= 0.95
    assert leak.post_rank1_linear_acc >= 0.90
    assert leak.secondary_copy_detected is True
    assert leak.leak_kind in ("orthogonal_linear_copy", "linear_and_nonlinear")

    # Iterative nullspace erasure removes the redundant copies cleanly while keeping bulk variance.
    erased, basis_q, rep = iterative_nullspace_erase(
        h, y, max_ranks=6, target_excess=0.10, mlp_epochs=100, seed=21
    )
    assert basis_q.shape[0] >= 1
    gram = basis_q @ basis_q.T
    assert np.allclose(gram, np.eye(basis_q.shape[0]), atol=1e-8)
    assert rep.final_linear_acc < leak.pre_erasure_linear_acc - 0.25
    assert erased.shape == h.shape
    assert rep.retained_variance_frac > 0.30


def test_catches_pure_nonlinear_xor_copy_with_zero_linear_signal() -> None:
    """Exact balanced XOR in orthogonal coords: linear probe is ~chance, MLP recovers 100%."""
    n, d = 240, 8
    # Analytically balanced 4-stratum XOR design: E[h | y=0] == E[h | y=1] == 0.
    reps = n // 4
    pairs = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    ab = np.repeat(pairs, reps, axis=0)
    y = ((ab[:, 0] * ab[:, 1]) > 0).astype(np.int64)
    h = np.zeros((n, d), dtype=np.float64)
    h[:, 0] = 2.0 * ab[:, 0]
    h[:, 1] = 2.0 * ab[:, 1]
    # Zero linear nuisance: exercises the exact zero-discriminant (u1 is None) branch.

    leak = audit_secondary_leak(h, y, excess_threshold=0.10, mlp_epochs=240, seed=55)
    assert leak.post_rank1_linear_acc <= 0.55
    assert leak.linear_excess_recovery <= 0.05
    assert leak.post_rank1_mlp_acc >= 0.90
    assert leak.secondary_copy_detected is True
    assert leak.leak_kind == "nonlinear_hidden_copy"

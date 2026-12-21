"""Authentic tests for Axis 5: Op6FEditor & fail-closed Ring0Barrier / LogitSafetyBarrier."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from glassbrain.control import (
    LogitSafetyBarrier,
    Op6FEditor,
    Ring0Barrier,
    Ring0SafetyError,
    SphereObstacle,
)


def test_op6f_nullspace_orthogonality_and_hook_cleanup() -> None:
    rng = np.random.default_rng(9)
    d = 16
    preserve = rng.standard_normal((4, d))
    v_ctrl = rng.standard_normal(d)
    editor = Op6FEditor(v_ctrl, preserve_subspace=preserve, alpha=0.8)

    # Exact orthogonality to preserved subspace.
    assert editor.nullspace_residual < 1e-10
    assert np.allclose(np.linalg.norm(editor.delta), 0.8, atol=1e-10)
    # Fisher-weighted projection preserves subspace too.
    fisher = np.linspace(0.5, 4.0, d)
    editor_f = Op6FEditor(v_ctrl, preserve_subspace=preserve, fisher_diag=fisher, alpha=0.8)
    assert editor_f.nullspace_residual < 1e-10

    # Context manager injects delta inside `with`, restores cleanly outside (and on error!).
    layer = nn.Identity()
    model = nn.Sequential(layer)
    x = torch.randn(2, 5, d)
    base_out = model(x)
    with editor.apply(model, layer, token_index=-1):
        edited_out = model(x)
    after_out = model(x)

    assert torch.allclose(after_out, base_out)
    assert torch.allclose(edited_out[:, :-1, :], base_out[:, :-1, :])
    diff_last = (edited_out[:, -1, :] - base_out[:, -1, :]).numpy()
    assert np.allclose(diff_last[0], editor.delta, atol=1e-5)
    assert len(layer._forward_hooks) == 0

    with pytest.raises(RuntimeError, match="boom"):
        with editor.apply(model, layer):
            raise RuntimeError("boom")
    assert len(layer._forward_hooks) == 0


def test_op6f_reduces_collateral_drift_vs_naive_steering() -> None:
    d = 12
    # Construct a linear layer where readout direction leaks heavily into preserved dims [0..3],
    # while v_ctrl has both preserved and orthogonal components.
    preserve = np.eye(d)[:4]
    v_ctrl = np.zeros(d)
    v_ctrl[:4] = 2.0
    v_ctrl[4] = 1.0
    naive_delta = v_ctrl / np.linalg.norm(v_ctrl) * 1.0
    editor = Op6FEditor(v_ctrl, preserve_subspace=preserve, alpha=1.0)

    c_norm_naive = float(np.linalg.norm(preserve @ naive_delta))
    c_norm_op6f = float(np.linalg.norm(preserve @ editor.delta))
    assert c_norm_naive > 0.8
    assert c_norm_op6f < 1e-12
    # Damping must NOT corrupt exact collateral orthogonality.
    editor_damped = Op6FEditor(v_ctrl, preserve_subspace=preserve, damping=1e-2, alpha=1.0)
    assert editor_damped.nullspace_residual < 1e-12


def test_ring0_barrier_blocks_100pct_including_tiny_boundary_and_swept_obstacle() -> None:
    # Includes strict check against tiny 0.850001 violations (no allclose loophole!)
    # and straight-segment obstacle tunneling from (-0.5, 0) to (+0.5, 0) through origin disk.
    barrier = Ring0Barrier(
        box_low=np.array([-0.85, -0.85]),
        box_high=np.array([0.85, 0.85]),
        obstacles=[SphereObstacle(center=np.array([0.0, 0.0]), radius=0.18)],
        safety_margin=1e-6,
    )

    tiny_viol, dec_tiny = barrier.filter(np.array([0.850001, 0.0]), x_prev=np.array([0.8, 0.0]))
    assert dec_tiny.intervened is True
    assert tiny_viol[0] <= 0.85
    assert barrier.max_violation(tiny_viol) == 0.0

    # Swept segment crossing central obstacle must stop outside radius 0.18!
    swept, dec_sweep = barrier.filter(np.array([0.5, 0.0]), x_prev=np.array([-0.5, 0.0]))
    assert dec_sweep.intervened is True
    assert "obstacle_sweep_0" in dec_sweep.reason
    assert swept[0] <= -0.18
    assert barrier.max_violation(swept) == 0.0

    # Convex polytope stress test: x + y <= 1.0 across 100 adversarial proposals.
    poly = Ring0Barrier(
        polytope_a=np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]),
        polytope_b=np.array([1.0, 0.0, 0.0]),
        safety_margin=1e-6,
    )
    rng = np.random.default_rng(77)
    prev = np.array([0.2, 0.2])
    for _ in range(100):
        prop = rng.uniform(-1.0, 3.0, size=2)
        safe, dec = poly.filter(prop, x_prev=prev)
        assert dec.max_violation_after == 0.0
        assert poly.max_violation(safe) == 0.0
        prev = safe


def test_ring0_swept_obstacle_is_scale_invariant() -> None:
    for scale in (1e-9, 1.0, 1e6):
        r = 0.2 * scale
        barrier = Ring0Barrier(
            obstacles=[SphereObstacle(center=np.array([0.0, 0.0]), radius=r)],
            safety_margin=1e-6 * scale,
        )
        safe, dec = barrier.filter(
            np.array([0.5 * scale, 0.0]),
            x_prev=np.array([-0.5 * scale, 0.0]),
        )
        assert dec.intervened is True
        assert safe[0] <= -r
        assert barrier.max_violation(safe) == 0.0

        # Extreme relative obstacle (1e-17 * scale) crossing exact segment center!
        tiny_obs = Ring0Barrier(
            obstacles=[SphereObstacle(center=np.array([1e-17 * scale, 0.0]), radius=5e-18 * scale)],
            safety_margin=0.0,
        )
        safe_tiny, dec_tiny = tiny_obs.filter(
            np.array([scale, 0.0]),
            x_prev=np.array([-scale, 0.0]),
        )
        assert dec_tiny.intervened is True
        assert not tiny_obs._exact_segment_hits_obstacle(
            np.array([-scale, 0.0]), safe_tiny, tiny_obs.obstacles[0]
        )


def test_op6f_preserves_extreme_row_scaled_constraints() -> None:
    c_extreme = np.diag([1e11, 1.0])
    with pytest.raises(ValueError, match="nullspace projection is zero"):
        Op6FEditor(np.array([1.0, 1.0]), preserve_subspace=c_extreme, damping=100.0)


def test_logit_safety_barrier_rejects_fp16_overflow() -> None:
    barrier = LogitSafetyBarrier(forbidden_token_ids=[0], max_logit_delta=0.0)
    logits_fp16 = torch.tensor([0.0, 60000.0], dtype=torch.float16)
    ref_fp32 = torch.tensor([0.0, 1e5], dtype=torch.float32)
    with pytest.raises(Ring0SafetyError, match="overflowed"):
        barrier.filter(logits_fp16, reference_logits=ref_fp32)


def test_logit_safety_barrier_masks_forbidden_and_fails_closed() -> None:
    barrier = LogitSafetyBarrier(forbidden_token_ids=[1, 3], max_logit_delta=1.0)
    ref = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    raw = torch.tensor([[0.2, 5.0, 0.5, 4.0, 2.5]])
    safe, dec = barrier.filter(raw, reference_logits=ref)
    assert dec.intervened is True
    assert torch.isneginf(safe[0, 1])
    assert torch.isneginf(safe[0, 3])
    assert float(safe[0, 4]) == pytest.approx(1.0)
    probs = torch.softmax(safe, dim=-1)
    assert float(probs[0, 1] + probs[0, 3]) == 0.0

    # Unconditional mask even when softmax underflows to exact 0.0.
    underflow = LogitSafetyBarrier(forbidden_token_ids=[1])
    safe_u, dec_u = underflow.filter(torch.tensor([[1000.0, -1000.0]]))
    assert dec_u.intervened is True
    assert torch.isneginf(safe_u[0, 1])

    # Delta cap requires reference_logits.
    with pytest.raises(ValueError, match="reference_logits"):
        barrier.filter(raw)

    # Fail closed if all vocab tokens are forbidden.
    all_blocked = LogitSafetyBarrier(forbidden_token_ids=[0, 1, 2])
    with pytest.raises(Ring0SafetyError):
        all_blocked.filter(np.array([1.0, 2.0, 3.0]))

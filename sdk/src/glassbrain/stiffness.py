"""Axis 3: Router Stiffness & Nonlinear Sign-Flip Audit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from glassbrain._math import EPS, to_numpy_f64


@dataclass(frozen=True)
class StiffnessReport:
    """Routing stability, linear attribution accuracy, and nonlinear sign-flip rate."""

    n_units_tested: int
    n_nonzero_shifts: int
    router_jaccard_mean: float
    router_jaccard_min: float
    linear_attribution_r2: float
    sign_flip_count: int
    sign_flip_rate: float
    mean_abs_prediction_error: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def jaccard_overlap(set_a: set[int] | np.ndarray, set_b: set[int] | np.ndarray) -> float:
    """Compute exact Jaccard similarity |A ∩ B| / |A ∪ B| over active expert/unit indices."""
    a = {int(x) for x in set_a}
    b = {int(x) for x in set_b}
    union = a | b
    if not union:
        return 1.0
    return float(len(a & b) / len(union))


def audit_stiffness(
    unit_values: np.ndarray,
    unit_grads: np.ndarray,
    actual_margin_shifts: np.ndarray,
    *,
    clean_routes: np.ndarray | None = None,
    ablated_routes: list[np.ndarray] | None = None,
    shift_zero_tol: float = 1e-6,
) -> StiffnessReport:
    """Evaluate linear attribution fidelity and exact sign-flip rate under single-unit ablations.

    For unit ``i`` with activation value ``v_i`` and first-order sensitivity ``g_i``, ablating
    unit ``i`` changes its value by ``-v_i``, so the first-order predicted margin shift is
    ``pred_i = -g_i * v_i``. A sign flip occurs whenever ``sign(pred_i) != sign(actual_i)`` for
    a non-negligible shift (``max(|pred_i|, |actual_i|) > shift_zero_tol``).
    """
    vals = to_numpy_f64(unit_values).reshape(-1)
    grads = to_numpy_f64(unit_grads).reshape(-1)
    actual = to_numpy_f64(actual_margin_shifts).reshape(-1)
    if not (vals.shape == grads.shape == actual.shape) or vals.size < 1:
        raise ValueError(
            f"Shape mismatch: unit_values={vals.shape}, unit_grads={grads.shape}, "
            f"actual_margin_shifts={actual.shape}."
        )
    predicted = -grads * vals

    # Held-out / empirical R^2 of first-order linear attribution against actual ablation shift.
    var_denom = float(np.sum((actual - actual.mean()) ** 2))
    if var_denom <= EPS:
        r2 = 1.0 if float(np.sum((actual - predicted) ** 2)) <= EPS else 0.0
    else:
        r2 = float(1.0 - np.sum((actual - predicted) ** 2) / var_denom)

    # Symmetric tolerance-based sign quantization; exclude only simultaneous zeros.
    q_pred = np.where(np.abs(predicted) <= shift_zero_tol, 0, np.sign(predicted).astype(np.int8))
    q_act = np.where(np.abs(actual) <= shift_zero_tol, 0, np.sign(actual).astype(np.int8))
    nonzero_mask = (q_pred != 0) | (q_act != 0)
    n_nonzero = int(np.sum(nonzero_mask))
    if n_nonzero == 0:
        sign_flip_count = 0
        sign_flip_rate = 0.0
    else:
        flipped = q_pred[nonzero_mask] != q_act[nonzero_mask]
        sign_flip_count = int(np.sum(flipped))
        sign_flip_rate = float(sign_flip_count / n_nonzero)

    if clean_routes is not None and ablated_routes is not None:
        if len(ablated_routes) == 0:
            raise ValueError("ablated_routes must be non-empty when provided.")
        overlaps = [jaccard_overlap(clean_routes, route) for route in ablated_routes]
        j_mean = float(np.mean(overlaps))
        j_min = float(np.min(overlaps))
    elif clean_routes is None and ablated_routes is None:
        # No router supplied (dense layer): routing is trivially invariant (Jaccard = 1.0).
        j_mean = 1.0
        j_min = 1.0
    else:
        raise ValueError("Provide both clean_routes and ablated_routes, or neither.")

    return StiffnessReport(
        n_units_tested=int(vals.size),
        n_nonzero_shifts=n_nonzero,
        router_jaccard_mean=j_mean,
        router_jaccard_min=j_min,
        linear_attribution_r2=r2,
        sign_flip_count=sign_flip_count,
        sign_flip_rate=sign_flip_rate,
        mean_abs_prediction_error=float(np.mean(np.abs(actual - predicted))),
    )


def audit_router_perturbation(
    router_fn: Callable[[np.ndarray], np.ndarray],
    base_activation: np.ndarray,
    *,
    topk: int,
    noise_scale: float = 0.01,
    num_trials: int = 16,
    seed: int = 0,
) -> tuple[float, float, list[np.ndarray]]:
    """Measure mean/min TopK expert-routing Jaccard overlap under small relative input nudges."""
    h0 = to_numpy_f64(base_activation).reshape(-1)
    if topk < 1 or noise_scale < 0.0 or num_trials < 1:
        raise ValueError("Invalid perturbation parameters.")
    clean_logits = to_numpy_f64(router_fn(h0)).reshape(-1)
    k = min(topk, clean_logits.size)
    clean_top = np.argsort(-clean_logits, kind="stable")[:k]

    h_norm = max(float(np.linalg.norm(h0)), EPS)
    rng = np.random.default_rng(seed)
    ablated_routes: list[np.ndarray] = []
    overlaps: list[float] = []
    for _ in range(num_trials):
        delta = rng.standard_normal(h0.shape)
        delta = delta / max(float(np.linalg.norm(delta)), EPS) * (noise_scale * h_norm)
        p_logits = to_numpy_f64(router_fn(h0 + delta)).reshape(-1)
        p_top = np.argsort(-p_logits, kind="stable")[:k]
        ablated_routes.append(p_top)
        overlaps.append(jaccard_overlap(clean_top, p_top))
    return float(np.mean(overlaps)), float(np.min(overlaps)), ablated_routes

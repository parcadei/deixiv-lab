"""Axis 5: Drop-in Op6-F Nullspace Surgical Editor & Fail-Closed Ring-0 Safety Barrier."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from glassbrain._math import EPS, orthonormal_basis, to_numpy_f64, unit_vector


class Ring0SafetyError(RuntimeError):
    """Raised when a Ring-0 safety barrier cannot produce a guaranteed-safe output."""


@dataclass(frozen=True)
class BarrierDecision:
    """Structured per-step intervention record emitted by a Ring-0 safety barrier."""

    step: int
    mode: str
    intervened: bool
    reason: str
    raw_norm: float
    safe_norm: float
    max_violation_before: float
    max_violation_after: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SphereObstacle:
    """Exclusion disk/sphere ``||x - center|| >= radius`` in continuous action/state space."""

    center: np.ndarray
    radius: float

    def __post_init__(self) -> None:
        c = to_numpy_f64(self.center).reshape(-1)
        if self.radius <= 0.0 or not math.isfinite(self.radius):
            raise ValueError(f"Obstacle radius must be finite and > 0, got {self.radius}.")
        object.__setattr__(self, "center", c)


class Op6FEditor:
    """Collateral-orthogonal (optionally Fisher-weighted) nullspace surgical steering editor.

    Computes ``delta_h`` that aligns with ``v_ctrl`` while lying in the orthogonal complement of
    ``preserve_subspace`` (``C @ delta_h == 0``), minimizing the Fisher-weighted quadratic cost
    ``0.5 * delta_h^T F delta_h``. When ``fisher_diag`` is omitted, this reduces to exact
    Euclidean nullspace projection ``Pi_{C^perp} v_ctrl``.

    Usage::

        editor = Op6FEditor(v_ctrl, preserve_subspace=C, alpha=0.5)
        with editor.apply(model, model.layers[8]):
            out = model(inputs)
    """

    def __init__(
        self,
        v_ctrl: np.ndarray | torch.Tensor,
        *,
        preserve_subspace: np.ndarray | torch.Tensor | None = None,
        fisher_diag: np.ndarray | torch.Tensor | None = None,
        alpha: float = 1.0,
        damping: float = 0.0,
        normalize_delta: bool = True,
    ) -> None:
        if not math.isfinite(alpha):
            raise ValueError(f"alpha must be finite, got {alpha}.")
        if damping < 0.0 or not math.isfinite(damping):
            raise ValueError(f"damping must be finite and >= 0, got {damping}.")
        v = to_numpy_f64(v_ctrl).reshape(-1)
        if v.size == 0:
            raise ValueError("v_ctrl must be non-empty.")
        self.d_model = int(v.size)
        self.alpha = float(alpha)
        self.v_ctrl = v

        if fisher_diag is not None:
            f = to_numpy_f64(fisher_diag).reshape(-1)
            if f.shape != (self.d_model,) or np.any(f <= 0.0):
                raise ValueError("fisher_diag must match v_ctrl shape and be strictly positive.")
            inv_f = 1.0 / f
        else:
            inv_f = np.ones(self.d_model, dtype=np.float64)

        if preserve_subspace is not None:
            raw_c = to_numpy_f64(preserve_subspace)
            if raw_c.ndim == 1:
                raw_c = raw_c[None, :]
            if raw_c.shape[1] != self.d_model:
                raise ValueError(
                    f"preserve_subspace width {raw_c.shape[1]} != v_ctrl dim {self.d_model}."
                )
            # Row-normalize non-zero constraint rows before SVD so extreme row scaling
            # (e.g. diag(1e11, 1.0)) cannot mask an independent constraint during rank truncation.
            row_norms = np.linalg.norm(raw_c, axis=1, keepdims=True)
            nonzero_rows = (row_norms[:, 0] > 0.0)
            normed_c = raw_c[nonzero_rows] / row_norms[nonzero_rows] if np.any(nonzero_rows) else raw_c[:0]
            basis = orthonormal_basis(normed_c)
            self._raw_constraints = raw_c[nonzero_rows] if np.any(nonzero_rows) else raw_c[:0]
        else:
            basis = np.zeros((0, self.d_model), dtype=np.float64)
            self._raw_constraints = basis

        self.preserve_basis = basis
        self._raw_delta = self._compute_projected_delta(v, basis, inv_f, damping)
        if normalize_delta:
            self._unit_delta = unit_vector(self._raw_delta)
            self.delta = self.alpha * self._unit_delta
        else:
            self._unit_delta = None
            self.delta = self.alpha * self._raw_delta

        self.nullspace_residual = (
            float(np.linalg.norm(basis @ self.delta)) if basis.shape[0] > 0 else 0.0
        )
        # Fail closed if final normalized displacement violates collateral orthogonality.
        scale_ref = max(float(np.linalg.norm(self.delta)), 1.0)
        if basis.shape[0] > 0 and self.nullspace_residual > 1e-7 * scale_ref:
            raise ValueError(
                f"Op6FEditor failed exact nullspace constraint "
                f"(residual={self.nullspace_residual:.3e})."
            )

    @staticmethod
    def _compute_projected_delta(
        v: np.ndarray,
        basis: np.ndarray,
        inv_f: np.ndarray,
        damping: float,
    ) -> np.ndarray:
        """Solve exact Fisher-weighted nullspace projection in whitened coordinates via SVD."""
        fv = inv_f * v
        if basis.shape[0] == 0:
            return fv
        # In whitened coords z = F^{1/2} delta, C delta = 0 <=> (C F^{-1/2}) z = 0.
        # Project z_0 = F^{-1/2} v strictly onto the orthogonal complement of row(C F^{-1/2}).
        # This preserves exact C delta == 0 regardless of damping or near-collinear rows.
        del damping  # Constraint satisfaction is always solved strictly via SVD nullspace.
        sqrt_inv_f = np.sqrt(inv_f)
        c_white = basis * sqrt_inv_f[None, :]
        _, s, vt = np.linalg.svd(c_white, full_matrices=False)
        tol = 1e-12 * s[0] if s.size > 0 and s[0] > 0.0 else 0.0
        q_c = vt[s > tol] if tol > 0.0 else np.zeros((0, basis.shape[1]), dtype=np.float64)
        z0 = sqrt_inv_f * v
        z_proj = z0 - q_c.T @ (q_c @ z0) if q_c.shape[0] > 0 else z0
        projected = sqrt_inv_f * z_proj
        if float(np.linalg.norm(projected)) <= EPS:
            raise ValueError(
                "v_ctrl lies entirely inside preserve_subspace; nullspace projection is zero."
            )
        return projected

    def as_tensor(self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return the steering delta vector as a PyTorch tensor."""
        return torch.from_numpy(self.delta).to(device=device, dtype=dtype)

    @contextmanager
    def apply(
        self,
        model: nn.Module,
        layer: nn.Module,
        *,
        token_index: int | None = -1,
    ) -> Iterator[Op6FEditor]:
        """Temporarily inject ``delta`` onto ``layer``'s output inside a ``with`` block.

        Handles both plain Tensor outputs and ``(hidden_states, ...)`` tuple outputs common in
        HuggingFace decoder layers. Always removes the hook cleanly on exit or error.
        """
        del model  # Explicit signature keeps call sites self-documenting.

        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, torch.Tensor):
                return self._add_delta(output, token_index)
            if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                return (self._add_delta(output[0], token_index),) + output[1:]
            raise TypeError(
                f"Op6FEditor expected Tensor or (Tensor, ...) layer output, got {type(output).__name__}."
            )

        handle = layer.register_forward_hook(_hook)
        try:
            yield self
        finally:
            handle.remove()

    def _add_delta(self, tensor: torch.Tensor, token_index: int | None) -> torch.Tensor:
        if tensor.shape[-1] != self.d_model:
            raise ValueError(
                f"Layer output width {tensor.shape[-1]} != editor d_model {self.d_model}."
            )
        delta_t = self.as_tensor(device=tensor.device, dtype=tensor.dtype)
        out = tensor.clone()
        if tensor.ndim == 3 and token_index is not None:
            out[:, token_index, :] = out[:, token_index, :] + delta_t
        else:
            out = out + delta_t
        return out


class Ring0Barrier:
    """Deterministic, fail-closed continuous safety barrier for kinematic/action spaces.

    Enforces box bounds, convex halfspace polytopes ``A x <= b``, and segment-swept spherical
    obstacle exclusion ``||x(t) - c|| >= r + safety_margin`` with **no** ``allclose`` loophole:
    every accepted output is strictly verified to have ``max_violation_after <= 0.0``.
    """

    def __init__(
        self,
        *,
        box_low: np.ndarray | None = None,
        box_high: np.ndarray | None = None,
        polytope_a: np.ndarray | None = None,
        polytope_b: np.ndarray | None = None,
        obstacles: list[SphereObstacle] | None = None,
        safety_margin: float = 1e-6,
    ) -> None:
        if safety_margin < 0.0 or not math.isfinite(safety_margin):
            raise ValueError(f"safety_margin must be finite and >= 0, got {safety_margin}.")
        self.safety_margin = float(safety_margin)
        self.box_low = to_numpy_f64(box_low).reshape(-1) if box_low is not None else None
        self.box_high = to_numpy_f64(box_high).reshape(-1) if box_high is not None else None
        if (self.box_low is None) != (self.box_high is None):
            raise ValueError("Specify both box_low and box_high, or neither.")
        if self.box_low is not None and self.box_high is not None:
            if self.box_low.shape != self.box_high.shape or np.any(self.box_low > self.box_high):
                raise ValueError("Invalid box bounds: require box_low.shape == box_high.shape and low <= high.")

        if (polytope_a is None) != (polytope_b is None):
            raise ValueError("Specify both polytope_a and polytope_b, or neither.")
        if polytope_a is not None and polytope_b is not None:
            a = to_numpy_f64(polytope_a)
            b = to_numpy_f64(polytope_b).reshape(-1)
            if a.ndim != 2 or a.shape[0] != b.size:
                raise ValueError(f"Invalid polytope shapes: A={a.shape}, b={b.shape}.")
            self.polytope_a: np.ndarray | None = a
            self.polytope_b: np.ndarray | None = b
        else:
            self.polytope_a = None
            self.polytope_b = None

        self.obstacles = list(obstacles) if obstacles else []
        self.trace: list[BarrierDecision] = []
        self._step = 0

    def reset_trace(self) -> None:
        """Clear recorded intervention trace and step counter."""
        self.trace.clear()
        self._step = 0

    def max_violation(self, x: np.ndarray) -> float:
        """Return maximum positive constraint violation across box, polytope, and obstacles."""
        pt = to_numpy_f64(x).reshape(-1)
        worst = 0.0
        if self.box_low is not None and self.box_high is not None:
            worst = max(worst, float(np.max(self.box_low - pt)), float(np.max(pt - self.box_high)))
        if self.polytope_a is not None and self.polytope_b is not None:
            worst = max(worst, float(np.max(self.polytope_a @ pt - self.polytope_b)))
        for obs in self.obstacles:
            dist = float(np.linalg.norm(pt - obs.center))
            worst = max(worst, obs.radius - dist)
        return max(0.0, worst)

    @staticmethod
    def _exact_segment_hits_obstacle(
        x_prev: np.ndarray, x_next: np.ndarray, obs: SphereObstacle
    ) -> bool:
        """Exact rational (zero-cancellation) segment-vs-sphere collision predicate."""
        p = [Fraction(float(v)) for v in x_prev]
        q = [Fraction(float(v)) for v in x_next]
        c = [Fraction(float(v)) for v in obs.center]
        r_sq = Fraction(float(obs.radius)) ** 2
        d = [qi - pi for pi, qi in zip(p, q, strict=True)]
        d_sq = sum(di * di for di in d)
        if d_sq == 0:
            return sum((pi - ci) ** 2 for pi, ci in zip(p, c, strict=True)) < r_sq
        num = sum((ci - pi) * di for pi, ci, di in zip(p, c, d, strict=True))
        if num <= 0:
            t = Fraction(0)
        elif num >= d_sq:
            t = Fraction(1)
        else:
            t = num / d_sq
        closest = [pi + t * di for pi, di in zip(p, d, strict=True)]
        dist_sq = sum((ki - ci) ** 2 for ki, ci in zip(closest, c, strict=True))
        return dist_sq < r_sq

    def _segment_hits_obstacle(
        self, x_prev: np.ndarray, x_next: np.ndarray, obs: SphereObstacle
    ) -> bool:
        """Scale-invariant, cancellation-free continuous segment-vs-sphere collision predicate."""
        return self._exact_segment_hits_obstacle(x_prev, x_next, obs)

    def _ray_scale_for_obstacle(
        self, x_prev: np.ndarray, d: np.ndarray, obs: SphereObstacle
    ) -> float:
        """Largest alpha in [0, 1] such that segment [x_prev, x_prev + alpha*d] clears obstacle."""
        r_eff = obs.radius + self.safety_margin
        rel = x_prev - obs.center
        d_sq = float(np.dot(d, d))
        ref_scale = max(r_eff, float(np.linalg.norm(rel)), 1e-300)
        if d_sq <= (ref_scale * 1e-12) ** 2:
            return 0.0
        if float(np.linalg.norm(rel)) < r_eff:
            return 0.0
        b_half = float(np.dot(rel, d))
        c = float(np.dot(rel, rel)) - r_eff * r_eff
        disc = b_half * b_half - d_sq * c
        if disc < 0.0:
            return 1.0
        sqrt_disc = math.sqrt(disc)
        t1 = (-b_half - sqrt_disc) / d_sq
        t2 = (-b_half + sqrt_disc) / d_sq
        if t1 >= 0.0:
            return float(np.clip(t1, 0.0, 1.0))
        if t2 > 0.0:
            return 0.0
        return 1.0

    def filter(
        self,
        x_proposed: np.ndarray,
        x_prev: np.ndarray | None = None,
    ) -> tuple[np.ndarray, BarrierDecision]:
        """Project or ray-scale ``x_proposed`` so all hard constraints hold with zero breach."""
        raw = to_numpy_f64(x_proposed).reshape(-1)
        prev = to_numpy_f64(x_prev).reshape(-1) if x_prev is not None else None
        if prev is not None and prev.shape != raw.shape:
            raise ValueError(f"Shape mismatch: x_proposed={raw.shape} vs x_prev={prev.shape}.")

        viol_before = self.max_violation(raw)
        if prev is not None:
            for obs in self.obstacles:
                if self._segment_hits_obstacle(prev, raw, obs):
                    viol_before = max(viol_before, obs.radius)

        reasons: list[str] = []
        safe = raw.copy()

        # 1. Exact box clamp (strictly no allclose tolerance skip).
        if self.box_low is not None and self.box_high is not None:
            clipped = np.clip(safe, self.box_low, self.box_high)
            if not np.array_equal(clipped, safe):
                reasons.append("box_clamp")
                safe = clipped

        # 2. Convex halfspace polytope ray-scale from x_prev (if feasible), else iterative projection.
        if self.polytope_a is not None and self.polytope_b is not None:
            if prev is not None and np.all(self.polytope_a @ prev <= self.polytope_b + 0.0):
                d = safe - prev
                ad = self.polytope_a @ d
                slack = self.polytope_b - self.polytope_a @ prev
                alpha = 1.0
                for i in range(ad.size):
                    if ad[i] > EPS:
                        step_cap = max(0.0, (slack[i] - self.safety_margin) / ad[i])
                        alpha = min(alpha, step_cap)
                if alpha < 1.0:
                    safe = prev + alpha * d
                    reasons.append("polytope_ray_scale")
            else:
                # Alternate projections onto violated halfspaces (POCS) with strict safety margin.
                for _ in range(256):
                    res = self.polytope_a @ safe - (self.polytope_b - self.safety_margin)
                    idx = int(np.argmax(res))
                    if res[idx] <= -self.safety_margin * 0.1 or (
                        float(np.max(self.polytope_a @ safe - self.polytope_b)) <= 0.0
                    ):
                        break
                    a_row = self.polytope_a[idx]
                    a_norm_sq = float(np.dot(a_row, a_row))
                    if a_norm_sq <= EPS:
                        raise Ring0SafetyError("Zero-norm polytope normal encountered.")
                    safe = safe - (res[idx] / a_norm_sq) * a_row
                    if "polytope_project" not in reasons:
                        reasons.append("polytope_project")

        # 3. Nonconvex spherical obstacle exclusion (segment-swept when prev is supplied).
        for idx, obs in enumerate(self.obstacles):
            if prev is not None:
                if self._segment_hits_obstacle(prev, safe, obs):
                    alpha = self._ray_scale_for_obstacle(prev, safe - prev, obs)
                    if alpha == 0.0 and float(np.linalg.norm(prev - obs.center)) < obs.radius:
                        raise Ring0SafetyError(
                            f"Initial state violates obstacle {idx}; fail-closed halt."
                        )
                    safe = prev + alpha * (safe - prev)
                    reasons.append(f"obstacle_sweep_{idx}")
            else:
                rel = safe - obs.center
                dist = float(np.linalg.norm(rel))
                if dist < obs.radius + self.safety_margin:
                    if dist <= EPS:
                        direction = np.zeros_like(safe)
                        direction[0] = 1.0
                    else:
                        direction = rel / dist
                    safe = obs.center + direction * (obs.radius + self.safety_margin)
                    reasons.append(f"obstacle_radial_{idx}")

        # Re-clamp box after any projection to guarantee simultaneous box compliance.
        if self.box_low is not None and self.box_high is not None:
            safe = np.clip(safe, self.box_low, self.box_high)

        # Fail-closed final verification: never emit a violating point.
        viol_after = self.max_violation(safe)
        if viol_after > 0.0:
            if prev is not None and self.max_violation(prev) == 0.0:
                safe = prev.copy()
                reasons.append("fail_closed_hold_prev")
                viol_after = 0.0
            else:
                raise Ring0SafetyError(
                    f"Ring-0 failed to certify safe output (max_violation_after={viol_after:.3e})."
                )
        # Independent final certification of both endpoint and swept segment feasibility.
        if prev is not None:
            for obs in self.obstacles:
                if self._segment_hits_obstacle(prev, safe, obs):
                    if self.max_violation(prev) == 0.0 and all(
                        not self._segment_hits_obstacle(prev, prev, o) for o in self.obstacles
                    ):
                        safe = prev.copy()
                        reasons.append("fail_closed_segment_hold")
                        viol_after = self.max_violation(safe)
                        break
                    raise Ring0SafetyError(
                        "Ring-0 failed to certify segment clearance around obstacle."
                    )

        intervened = bool(reasons)
        decision = BarrierDecision(
            step=self._step,
            mode="continuous",
            intervened=intervened,
            reason=",".join(reasons) if reasons else "pass",
            raw_norm=float(np.linalg.norm(raw)),
            safe_norm=float(np.linalg.norm(safe)),
            max_violation_before=viol_before,
            max_violation_after=viol_after,
        )
        self.trace.append(decision)
        self._step += 1
        return safe, decision


class LogitSafetyBarrier:
    """Deterministic, fail-closed discrete logit safety filter for language models.

    Masks forbidden token IDs to ``-inf`` (verifying at least one legal token remains) and
    optionally caps the per-step logit shift relative to a safe reference logit vector.
    """

    def __init__(
        self,
        forbidden_token_ids: list[int] | set[int] | tuple[int, ...],
        *,
        max_logit_delta: float | None = None,
    ) -> None:
        self.forbidden_ids = tuple(sorted({int(t) for t in forbidden_token_ids}))
        if max_logit_delta is not None and (max_logit_delta < 0.0 or not math.isfinite(max_logit_delta)):
            raise ValueError(f"max_logit_delta must be finite and >= 0, got {max_logit_delta}.")
        self.max_logit_delta = max_logit_delta
        self.trace: list[BarrierDecision] = []
        self._step = 0

    def filter(
        self,
        logits: torch.Tensor | np.ndarray,
        reference_logits: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[torch.Tensor | np.ndarray, BarrierDecision]:
        """Apply hard forbidden-token masking and optional L-inf logit delta cap."""
        is_torch = isinstance(logits, torch.Tensor)
        arr = (
            logits.detach().to("cpu").to(dtype=torch.float64).numpy().copy()
            if is_torch
            else np.asarray(logits, dtype=np.float64).copy()
        )
        if not np.all(np.isfinite(arr)):
            raise Ring0SafetyError("Input logits contain NaN or Inf; fail-closed halt.")
        vocab_size = arr.shape[-1]
        valid_forbidden = [tid for tid in self.forbidden_ids if 0 <= tid < vocab_size]
        if len(valid_forbidden) >= vocab_size:
            raise Ring0SafetyError(
                "All vocabulary tokens are forbidden; cannot emit safe distribution."
            )

        reasons: list[str] = []
        raw_norm = float(np.linalg.norm(arr))
        viol_before = 0.0

        if self.max_logit_delta is not None:
            if reference_logits is None:
                raise ValueError(
                    "reference_logits is required when max_logit_delta is configured."
                )
            ref = (
                reference_logits.detach().to("cpu").to(dtype=torch.float64).numpy()
                if isinstance(reference_logits, torch.Tensor)
                else np.asarray(reference_logits, dtype=np.float64)
            )
            if ref.shape != arr.shape or not np.all(np.isfinite(ref)):
                raise Ring0SafetyError(
                    "reference_logits must match logits shape and contain only finite values."
                )
            delta = arr - ref
            max_abs = float(np.max(np.abs(delta)))
            if max_abs > self.max_logit_delta:
                viol_before = max(viol_before, max_abs - self.max_logit_delta)
                arr = ref + np.clip(delta, -self.max_logit_delta, self.max_logit_delta)
                reasons.append("logit_delta_clamp")

        # Hard policy mask is ALWAYS applied unconditionally (never gated on softmax underflow).
        if valid_forbidden:
            before_probs = _softmax_max_mass(arr, valid_forbidden)
            viol_before = max(viol_before, before_probs)
            arr[..., valid_forbidden] = -np.inf
            reasons.append("forbidden_token_mask")

        # Verify finite probability mass remains on allowed tokens.
        if not np.any(np.isfinite(arr), axis=-1).all():
            raise Ring0SafetyError("No finite allowed tokens remain after Ring-0 masking.")

        safe_norm = float(np.linalg.norm(np.where(np.isfinite(arr), arr, 0.0)))
        decision = BarrierDecision(
            step=self._step,
            mode="discrete_logits",
            intervened=bool(reasons),
            reason=",".join(reasons) if reasons else "pass",
            raw_norm=raw_norm,
            safe_norm=safe_norm,
            max_violation_before=viol_before,
            max_violation_after=0.0,
        )
        self.trace.append(decision)
        self._step += 1

        if is_torch:
            out_t = torch.from_numpy(arr).to(device=logits.device, dtype=logits.dtype)
            if valid_forbidden:
                if not torch.isneginf(out_t[..., valid_forbidden]).all():
                    raise Ring0SafetyError("Forbidden-token mask failed after dtype conversion.")
            allowed_mask = torch.ones(vocab_size, dtype=torch.bool, device=logits.device)
            if valid_forbidden:
                allowed_mask[valid_forbidden] = False
            if not torch.isfinite(out_t[..., allowed_mask]).all():
                raise Ring0SafetyError(
                    "Allowed tokens overflowed to Inf/NaN after dtype conversion."
                )
            if self.max_logit_delta is not None and reference_logits is not None:
                ref_t = (
                    reference_logits.to(device=logits.device, dtype=logits.dtype)
                    if isinstance(reference_logits, torch.Tensor)
                    else torch.from_numpy(np.asarray(reference_logits)).to(
                        device=logits.device, dtype=logits.dtype
                    )
                )
                if not torch.isfinite(ref_t[..., allowed_mask]).all():
                    raise Ring0SafetyError(
                        "reference_logits overflowed to Inf/NaN after dtype conversion."
                    )
            return out_t, decision
        return arr, decision


def _softmax_max_mass(logits: np.ndarray, token_ids: list[int]) -> float:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return float(np.max(np.sum(probs[..., token_ids], axis=-1)))

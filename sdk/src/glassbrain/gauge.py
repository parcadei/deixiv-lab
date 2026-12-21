"""Neural dimensional-analysis verifier, exact-rescale fuzzer, and residual mapper.

Provides three fail-closed defense layers under ``GaugeUnitVerifier``:
  1. Static per-layer scaling-weight typechecker (``GaugeLeakError`` on leaks)
  2. Live exact-rescale symmetry fuzzer (identity ``p2_logit == 0.0`` and
     alternating ``{0.1, 10.0}`` coordinate-rescaling invariance)
  3. Automatic residual-conservation graph mapper (rejects miswired post-norm
     denominators, wrong-norm hooks, uncentered or non-equivariant hooks)
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from itertools import combinations
from typing import Any, Union

import numpy as np
import torch
import torch.nn as nn

from glassbrain._math import canonical_json_bytes, round_canonical, sha256_hex
from glassbrain.demo_model import build_demo_model_and_suite
from glassbrain.hf_adapter import load_hf_model_handle, resolve_device
from glassbrain.scan import spearman_rho

GAUGE_SCHEMA_VERSION = "GaugeVerificationCertV1"
GAUGE_GLASSBRAIN_VERSION = "0.4.0"

NORM_EPS = 1e-12
DEFAULT_CONSERVATION_TOL = 1e-4
TENSOR_ALIAS_TOL = 1e-5
MAX_PRE_LN_BRANCHES = 4
DEFAULT_LOGIT_TOL = 1e-5
DEFAULT_SCORE_REL_TOL = 1e-5
DEFAULT_SPEARMAN_MIN = 0.999999
DEFAULT_SCALE_PAIR: tuple[float, float] = (0.1, 10.0)


def _require(condition: bool, message: str) -> None:
    """Fail-closed invariant check that remains active under ``python -O``."""
    if not condition:
        raise ValueError(message)


def _max_relative_diff(a: Sequence[float], b: Sequence[float], eps: float = NORM_EPS) -> float:
    _require(len(a) == len(b) and len(a) >= 1, "Sequences must be non-empty and equal length.")
    max_rel = 0.0
    for x, y in zip(a, b, strict=True):
        denom = max(abs(float(x)), abs(float(y)), eps)
        rel = abs(float(x) - float(y)) / denom
        if rel > max_rel:
            max_rel = rel
    return float(max_rel)


def _count_rank_inversions(
    before: Sequence[float],
    after: Sequence[float],
    tol: float = 1e-12,
) -> tuple[int, int]:
    _require(len(before) == len(after), "Sequences must have equal length.")
    n = len(before)
    inversions = 0
    comparable = 0
    for i in range(n):
        for j in range(i + 1, n):
            db = float(before[i]) - float(before[j])
            da = float(after[i]) - float(after[j])
            if abs(db) <= tol or abs(da) <= tol:
                continue
            comparable += 1
            if (db > 0.0) != (da > 0.0):
                inversions += 1
    return inversions, comparable


# ---------------------------------------------------------------------------
# Layer 1 — Static Neural Dimensional-Analysis Typechecker
# ---------------------------------------------------------------------------


class FrameKind(str, Enum):
    """Canonical physical coordinate-frame kinds for neural observables."""

    RESIDUAL = "Residual"
    DUAL_RESIDUAL = "DualResidual"
    NORMED_SPHERE = "NormedSphere"
    BRANCH_DELTA = "BranchDelta"
    WEIGHT = "Weight"
    LOGIT_PROB = "LogitProb"


class GaugeLeakError(ValueError):
    """Raised when a formula leaks an uncancelled coordinate-rescaling weight or mixes frames."""

    def __init__(
        self,
        message: str,
        *,
        offending_frame: str | None,
        uncancelled_exponent: int | None,
        expected_denominator: str,
        weight_map: Mapping[str, int],
        formula_str: str,
        reason: str,
    ) -> None:
        super().__init__(message)
        self.offending_frame = offending_frame
        self.uncancelled_exponent = uncancelled_exponent
        self.expected_denominator = expected_denominator
        self.weight_map = dict(weight_map)
        self.formula_str = formula_str
        self.reason = reason


@dataclass(frozen=True)
class Const:
    value: Fraction = Fraction(1, 1)
    label: str = "1"

    def __post_init__(self) -> None:
        _require(self.value > 0, f"Const value must be strictly positive, got {self.value}")


@dataclass(frozen=True)
class Atom:
    name: str
    frame_kind: FrameKind
    weights: tuple[tuple[str, int], ...]
    frame_hint: str = ""

    def __post_init__(self) -> None:
        _require(bool(self.name.strip()), "Atom name must be non-empty")


@dataclass(frozen=True)
class Mul:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Div:
    numerator: Expr
    denominator: Expr


@dataclass(frozen=True)
class Pow:
    base: Expr
    exponent: int


@dataclass(frozen=True)
class Add:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Sum:
    terms: tuple[Expr, ...]

    def __post_init__(self) -> None:
        _require(len(self.terms) >= 1, "Sum requires at least one term")


@dataclass(frozen=True)
class LogRatio:
    numerator: Expr
    denominator: Expr


@dataclass(frozen=True)
class Inner:
    covec: Expr
    vec: Expr


@dataclass(frozen=True)
class Norm:
    operand: Expr


@dataclass(frozen=True)
class ActSubspaceProj:
    grad: Expr
    act: Expr


Expr = Union[Const, Atom, Mul, Div, Pow, Add, Sum, LogRatio, Inner, Norm, ActSubspaceProj]


@dataclass(frozen=True)
class GaugeCheckResult:
    ok: bool
    formula: str
    signature: str
    weights: dict[str, int]
    offending_frame: str | None
    uncancelled_exponent: int | None
    expected_denominator: str
    message: str


def _normalize_weights(raw: Mapping[str, int]) -> dict[str, int]:
    return {
        str(frame): int(exp)
        for frame, exp in sorted(raw.items(), key=lambda kv: str(kv[0]))
        if int(exp) != 0
    }


def _combine_weights(
    left: Mapping[str, int],
    right: Mapping[str, int],
    sign: int = 1,
) -> dict[str, int]:
    merged: dict[str, int] = dict(left)
    for frame, exp in right.items():
        merged[frame] = merged.get(frame, 0) + sign * int(exp)
    return _normalize_weights(merged)


def _scale_weights(weights: Mapping[str, int], exponent: int) -> dict[str, int]:
    return _normalize_weights({frame: int(exp) * int(exponent) for frame, exp in weights.items()})


def _format_signed(exp: int) -> str:
    return f"+{exp}" if exp > 0 else str(exp)


def _sum_atom_weights(weights: tuple[tuple[str, int], ...]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for frame, exp in weights:
        key = str(frame)
        totals[key] = totals.get(key, 0) + int(exp)
    return _normalize_weights(totals)


def _format_weight_signature(atom: Atom) -> str:
    w = _sum_atom_weights(atom.weights)
    in_f = next((f for f, e in w.items() if e < 0), "")
    out_f = next((f for f, e in w.items() if e > 0), "")
    return f"Weight({in_f}->{out_f})" if (in_f and out_f) else f"Weight({atom.frame_hint or 'self'},0)"


def _atom_frame_signature(atom: Atom) -> str:
    kind = atom.frame_kind
    if kind is FrameKind.NORMED_SPHERE:
        return f"NormedSphere({atom.frame_hint or 'L'},0)"
    if kind is FrameKind.LOGIT_PROB:
        return "LogitProb(0)"
    if kind is FrameKind.WEIGHT:
        return _format_weight_signature(atom)
    w = _sum_atom_weights(atom.weights)
    frame = atom.frame_hint or (atom.weights[0][0] if atom.weights else "L")
    exp = w.get(frame, 0)
    return f"{kind.value}({frame},{_format_signed(exp)})"


def format_expr(expr: Expr) -> str:
    handler = _FORMAT_EXPR_DISPATCH.get(type(expr))
    if handler is None:
        raise TypeError(f"Unsupported expression type: {type(expr).__name__}")
    return handler(expr)


_FORMAT_EXPR_DISPATCH: dict[type, Callable[[Any], str]] = {
    Const: lambda e: e.label,
    Atom: lambda e: e.name,
    Mul: lambda e: f"({format_expr(e.left)} * {format_expr(e.right)})",
    Div: lambda e: f"({format_expr(e.numerator)} / {format_expr(e.denominator)})",
    Pow: lambda e: f"({format_expr(e.base)})^{e.exponent}",
    Add: lambda e: f"({format_expr(e.left)} + {format_expr(e.right)})",
    Sum: lambda e: "(" + " + ".join(format_expr(t) for t in e.terms) + ")",
    LogRatio: lambda e: f"log({format_expr(e.numerator)} / {format_expr(e.denominator)})",
    Inner: lambda e: f"<{format_expr(e.covec)}, {format_expr(e.vec)}>",
    Norm: lambda e: f"||{format_expr(e.operand)}||",
    ActSubspaceProj: lambda e: f"({format_expr(e.grad)} P_act({format_expr(e.act)}))",
}


def format_frame_signature(expr: Expr) -> str:
    handler = _FORMAT_SIG_DISPATCH.get(type(expr))
    if handler is None:
        raise TypeError(f"Unsupported expression type: {type(expr).__name__}")
    return handler(expr)


_FORMAT_SIG_DISPATCH: dict[type, Callable[[Any], str]] = {
    Const: lambda e: f"Const({e.label},0)",
    Atom: _atom_frame_signature,
    Mul: lambda e: f"{format_frame_signature(e.left)} * {format_frame_signature(e.right)}",
    Div: lambda e: f"{format_frame_signature(e.numerator)} / {format_frame_signature(e.denominator)}",
    Pow: lambda e: f"({format_frame_signature(e.base)})^{e.exponent}",
    Add: lambda e: f"{format_frame_signature(e.left)} + {format_frame_signature(e.right)}",
    Sum: lambda e: " + ".join(format_frame_signature(t) for t in e.terms),
    LogRatio: lambda e: f"log({format_frame_signature(e.numerator)} / {format_frame_signature(e.denominator)})",
    Inner: lambda e: f"<{format_frame_signature(e.covec)}, {format_frame_signature(e.vec)}>",
    Norm: lambda e: format_frame_signature(e.operand),
    ActSubspaceProj: lambda e: f"Proj({format_frame_signature(e.grad)}, {format_frame_signature(e.act)})",
}


def _expected_balancing_term(frame: str, exponent: int) -> str:
    if exponent == 1:
        return f"Residual({frame},+1) denominator H_block_out"
    if exponent == -1:
        return f"Residual({frame},+1) factor H_{frame} (or DualResidual({frame},-1) denominator)"
    if exponent > 1:
        return f"Residual({frame},+1)^{exponent} denominator ||H_block_out||^{exponent}"
    return f"Residual({frame},+1)^{-exponent} factor ||H_{frame}||^{-exponent}"


def _infer_sum_weights(terms: tuple[Expr, ...], parent: Expr) -> dict[str, int]:
    base_weights = infer_weights(terms[0])
    for term in terms[1:]:
        term_weights = infer_weights(term)
        if term_weights != base_weights:
            diff = _combine_weights(base_weights, term_weights, sign=-1)
            offending = next(iter(diff.keys()))
            exp = diff[offending]
            sig = format_frame_signature(parent)
            expected = f"homogeneous frame weights matching {base_weights}"
            raise GaugeLeakError(
                f"GaugeLeakError: mixed frames in sum {sig} "
                f"({base_weights} vs {term_weights}) with mismatch {_format_signed(exp)} "
                f"in frame {offending}; expected {expected}",
                offending_frame=offending,
                uncancelled_exponent=exp,
                expected_denominator=expected,
                weight_map=diff,
                formula_str=format_expr(parent),
                reason="mixed_frame_sum",
            )
    return base_weights


def _infer_log_ratio_weights(expr: LogRatio) -> dict[str, int]:
    diff = _combine_weights(infer_weights(expr.numerator), infer_weights(expr.denominator), sign=-1)
    if diff:
        offending = next(iter(diff.keys()))
        exp = diff[offending]
        expected = _expected_balancing_term(offending, exp)
        sig = format_frame_signature(expr)
        raise GaugeLeakError(
            f"GaugeLeakError: {sig} leaves uncancelled weight {_format_signed(exp)} "
            f"in frame {offending}; expected {expected}",
            offending_frame=offending,
            uncancelled_exponent=exp,
            expected_denominator=expected,
            weight_map=diff,
            formula_str=format_expr(expr),
            reason="non_dimensionless_log_ratio",
        )
    return {}


def _infer_proj_weights(expr: ActSubspaceProj) -> dict[str, int]:
    w_grad = infer_weights(expr.grad)
    w_act = infer_weights(expr.act)
    net = _combine_weights(w_grad, w_act, sign=1)
    if net:
        offending = next(iter(net.keys()))
        exp = net[offending]
        expected = f"dual activation frame cancelling grad weights {w_grad}"
        sig = format_frame_signature(expr)
        raise GaugeLeakError(
            f"GaugeLeakError: {sig} pairs non-dual frames ({w_grad} vs {w_act}) "
            f"leaving uncancelled weight {_format_signed(exp)} in frame {offending}; "
            f"expected {expected}",
            offending_frame=offending,
            uncancelled_exponent=exp,
            expected_denominator=expected,
            weight_map=net,
            formula_str=format_expr(expr),
            reason="non_dual_projection",
        )
    return w_grad


_INFER_WEIGHTS_DISPATCH: dict[type, Callable[[Any], dict[str, int]]] = {
    Const: lambda _e: {},
    Atom: lambda e: _sum_atom_weights(e.weights),
    Mul: lambda e: _combine_weights(infer_weights(e.left), infer_weights(e.right), sign=1),
    Div: lambda e: _combine_weights(infer_weights(e.numerator), infer_weights(e.denominator), sign=-1),
    Pow: lambda e: _scale_weights(infer_weights(e.base), e.exponent),
    Add: lambda e: _infer_sum_weights((e.left, e.right), e),
    Sum: lambda e: _infer_sum_weights(e.terms, e),
    LogRatio: _infer_log_ratio_weights,
    Inner: lambda e: _combine_weights(infer_weights(e.covec), infer_weights(e.vec), sign=1),
    Norm: lambda e: infer_weights(e.operand),
    ActSubspaceProj: _infer_proj_weights,
}


def infer_weights(expr: Expr) -> dict[str, int]:
    """Infer exact per-layer scaling weights or raise ``GaugeLeakError`` on frame mismatch."""
    handler = _INFER_WEIGHTS_DISPATCH.get(type(expr))
    if handler is None:
        raise TypeError(f"Unsupported expression type: {type(expr).__name__}")
    return handler(expr)


def check_gauge_invariant(expr: Expr, *, raise_on_leak: bool = True) -> GaugeCheckResult:
    """Verify an observable expression is strictly gauge-invariant in every layer frame."""
    formula_str = format_expr(expr)
    sig_str = format_frame_signature(expr)
    try:
        weights = infer_weights(expr)
    except GaugeLeakError as exc:
        if raise_on_leak:
            raise
        return GaugeCheckResult(
            ok=False,
            formula=formula_str,
            signature=sig_str,
            weights=exc.weight_map,
            offending_frame=exc.offending_frame,
            uncancelled_exponent=exc.uncancelled_exponent,
            expected_denominator=exc.expected_denominator,
            message=str(exc),
        )

    if not weights:
        return GaugeCheckResult(
            ok=True,
            formula=formula_str,
            signature=sig_str,
            weights={},
            offending_frame=None,
            uncancelled_exponent=None,
            expected_denominator="",
            message=f"OK: {formula_str} is gauge-invariant (weight 0 in all frames)",
        )

    offending = next(iter(weights.keys()))
    exp = weights[offending]
    expected = _expected_balancing_term(offending, exp)
    msg = (
        f"GaugeLeakError: {sig_str} leaves uncancelled weight {_format_signed(exp)} "
        f"in frame {offending}; expected {expected}"
    )
    if raise_on_leak:
        raise GaugeLeakError(
            msg,
            offending_frame=offending,
            uncancelled_exponent=exp,
            expected_denominator=expected,
            weight_map=weights,
            formula_str=formula_str,
            reason="uncancelled_scaling_weight",
        )
    return GaugeCheckResult(
        ok=False,
        formula=formula_str,
        signature=sig_str,
        weights=weights,
        offending_frame=offending,
        uncancelled_exponent=exp,
        expected_denominator=expected,
        message=msg,
    )


def _eval_atom_fraction(
    atom: Atom,
    scale_env: Mapping[str, Fraction],
    base_env: Mapping[str, Fraction],
) -> Fraction:
    base_val = base_env.get(atom.name, Fraction(1, 1))
    _require(base_val > 0, f"Base value for atom {atom.name!r} must be > 0")
    factor = Fraction(1, 1)
    for frame, exp in atom.weights:
        c_val = scale_env.get(frame, Fraction(1, 1))
        _require(c_val > 0, f"Scale factor for frame {frame!r} must be > 0")
        factor *= c_val**exp
    return factor * base_val


def _eval_sum_fraction(
    terms: tuple[Expr, ...],
    scale_env: Mapping[str, Fraction],
    base_env: Mapping[str, Fraction],
) -> Fraction:
    total = Fraction(0, 1)
    for term in terms:
        total += eval_scaled_fraction(term, scale_env, base_env)
    return total


def _eval_proj_fraction(
    expr: ActSubspaceProj,
    scale_env: Mapping[str, Fraction],
    base_env: Mapping[str, Fraction],
) -> Fraction:
    grad_val = eval_scaled_fraction(expr.grad, scale_env, base_env)
    act_val = eval_scaled_fraction(expr.act, scale_env, base_env)
    return grad_val * (act_val / act_val)


_EVAL_FRACTION_DISPATCH: dict[type, Callable[..., Fraction]] = {
    Const: lambda e, _s, _b: e.value,
    Atom: _eval_atom_fraction,
    Mul: lambda e, s, b: eval_scaled_fraction(e.left, s, b) * eval_scaled_fraction(e.right, s, b),
    Div: lambda e, s, b: eval_scaled_fraction(e.numerator, s, b)
    / eval_scaled_fraction(e.denominator, s, b),
    Pow: lambda e, s, b: eval_scaled_fraction(e.base, s, b) ** e.exponent,
    Add: lambda e, s, b: eval_scaled_fraction(e.left, s, b) + eval_scaled_fraction(e.right, s, b),
    Sum: lambda e, s, b: _eval_sum_fraction(e.terms, s, b),
    LogRatio: lambda e, s, b: eval_scaled_fraction(e.numerator, s, b)
    / eval_scaled_fraction(e.denominator, s, b),
    Inner: lambda e, s, b: eval_scaled_fraction(e.covec, s, b) * eval_scaled_fraction(e.vec, s, b),
    Norm: lambda e, s, b: eval_scaled_fraction(e.operand, s, b),
    ActSubspaceProj: _eval_proj_fraction,
}


def eval_scaled_fraction(
    expr: Expr,
    scale_env: Mapping[str, Fraction],
    base_env: Mapping[str, Fraction],
) -> Fraction:
    handler = _EVAL_FRACTION_DISPATCH.get(type(expr))
    if handler is None:
        raise TypeError(f"Unsupported expression type: {type(expr).__name__}")
    return handler(expr, scale_env, base_env)


def build_counterexample_env(offending_frame: str) -> dict[str, Fraction]:
    _require(bool(offending_frame.strip()), "offending_frame must be non-empty")
    return {offending_frame: Fraction(2, 1)}


def residual(frame: str, name: str = "H_block_out") -> Atom:
    return Atom(name=name, frame_kind=FrameKind.RESIDUAL, weights=((frame, 1),), frame_hint=frame)


def dual_residual(frame: str, name: str = "g_l") -> Atom:
    return Atom(
        name=name,
        frame_kind=FrameKind.DUAL_RESIDUAL,
        weights=((frame, -1),),
        frame_hint=frame,
    )


def normed_sphere(frame: str, name: str = "h_post_rmsnorm") -> Atom:
    return Atom(name=name, frame_kind=FrameKind.NORMED_SPHERE, weights=(), frame_hint=frame)


def branch_delta(frame: str, name: str = "delta_h_b") -> Atom:
    return Atom(
        name=name,
        frame_kind=FrameKind.BRANCH_DELTA,
        weights=((frame, 1),),
        frame_hint=frame,
    )


def weight_matrix(frame_in: str, frame_out: str, name: str = "W_l") -> Atom:
    raw = _combine_weights({frame_out: 1}, {frame_in: 1}, sign=-1)
    weights = tuple(sorted(raw.items()))
    return Atom(
        name=name,
        frame_kind=FrameKind.WEIGHT,
        weights=weights,
        frame_hint=f"{frame_in}->{frame_out}",
    )


def logit_prob(name: str = "p_logit") -> Atom:
    return Atom(name=name, frame_kind=FrameKind.LOGIT_PROB, weights=(), frame_hint="")


def canonical_formula_suite(
    frame: str = "L",
    next_frame: str = "L_next",
) -> dict[str, tuple[Expr, bool]]:
    """Return the 10 canonical formulas (5 accepted valid, 5 rejected leaking)."""
    dh = branch_delta(frame, "delta_h_b")
    h_out = residual(frame, "H_block_out")
    h_norm = normed_sphere(frame, "h_post_rmsnorm")
    grad = dual_residual(frame, "g_l")
    weight = weight_matrix(frame, next_frame, "W_l")

    branch_res_ratio = Div(Norm(dh), Norm(h_out))
    downstream_sens = Mul(Norm(ActSubspaceProj(grad, h_out)), Norm(h_out))
    coupled_product = Mul(downstream_sens, branch_res_ratio)
    op6b_kkt_scalar = Mul(Pow(Norm(ActSubspaceProj(grad, h_out)), 2), Pow(Norm(dh), 2))
    op6b_exact_kl = Pow(Inner(grad, dh), 2)

    post_rmsnorm_ratio = Div(Norm(dh), Norm(h_norm))
    raw_weight_norm = Norm(weight)
    isotropic_grad_norm = Norm(grad)
    unscaled_branch_delta = Norm(dh)
    mixed_frame_sum = Add(Norm(h_out), Norm(h_norm))

    return {
        "branch_res_ratio": (branch_res_ratio, True),
        "downstream_sens": (downstream_sens, True),
        "coupled_product": (coupled_product, True),
        "op6b_kkt_scalar": (op6b_kkt_scalar, True),
        "op6b_exact_kl": (op6b_exact_kl, True),
        "post_rmsnorm_ratio": (post_rmsnorm_ratio, False),
        "raw_weight_norm": (raw_weight_norm, False),
        "isotropic_grad_norm": (isotropic_grad_norm, False),
        "unscaled_branch_delta": (unscaled_branch_delta, False),
        "mixed_frame_sum": (mixed_frame_sum, False),
    }


def audit_canonical_formula_suite(
    frame: str = "L",
    next_frame: str = "L_next",
) -> dict[str, dict[str, Any]]:
    """Run Layer 1 static check + exact rational counterexample check on all 10 formulas."""
    suite = canonical_formula_suite(frame=frame, next_frame=next_frame)
    unit_scale: dict[str, Fraction] = {}
    base_env: dict[str, Fraction] = {
        "delta_h_b": Fraction(3, 5),
        "H_block_out": Fraction(7, 2),
        "h_post_rmsnorm": Fraction(1, 1),
        "g_l": Fraction(4, 3),
        "W_l": Fraction(5, 2),
    }
    probe_scale: dict[str, Fraction] = {frame: Fraction(2, 1), next_frame: Fraction(3, 1)}

    results: dict[str, dict[str, Any]] = {}
    for name, (expr, expected_ok) in suite.items():
        res = check_gauge_invariant(expr, raise_on_leak=False)
        _require(
            res.ok == expected_ok,
            f"Canonical formula {name!r} verdict mismatch: got {res.ok}, expected {expected_ok}",
        )
        v_unit = eval_scaled_fraction(expr, unit_scale, base_env)
        if res.ok:
            v_scaled = eval_scaled_fraction(expr, probe_scale, base_env)
            changed = v_scaled != v_unit
            _require(not changed, f"Accepted formula {name!r} drifted under exact rescaling")
        else:
            cx_frame = res.offending_frame or frame
            v_scaled = eval_scaled_fraction(expr, build_counterexample_env(cx_frame), base_env)
            changed = v_scaled != v_unit
            _require(changed, f"Rejected formula {name!r} failed to change on counterexample")
        results[name] = {
            "expected_accept": expected_ok,
            "typecheck_ok": res.ok,
            "formula": res.formula,
            "weights": res.weights,
            "offending_frame": res.offending_frame,
            "uncancelled_exponent": res.uncancelled_exponent,
            "changed_under_rescaling": changed,
        }
    return results


# ---------------------------------------------------------------------------
# Layer 3 — Automatic Residual-Conservation Graph Mapper
# ---------------------------------------------------------------------------


class ResidualConservationError(ValueError):
    """Raised when residual conservation fails or a miswired hook is bound."""

    def __init__(
        self,
        message: str,
        *,
        block_path: str,
        measured_residual: float,
        tolerance: float,
        miswired_hook: str = "",
        expected_parent_hook: str = "",
    ) -> None:
        super().__init__(message)
        self.block_path = block_path
        self.measured_residual = measured_residual
        self.tolerance = tolerance
        self.miswired_hook = miswired_hook
        self.expected_parent_hook = expected_parent_hook


@dataclass(frozen=True)
class BranchBinding:
    branch_id: str
    block_path: str
    branch_path: str
    output_proj_path: str
    norm_path: str
    parent_residual_path: str
    parent_residual_kind: str
    stage_index: int
    residual_add_wrapper_path: str = ""
    skip_arg_index: int = -1
    delta_norm: float = 0.0
    parent_norm: float = 0.0
    norm_output_norm: float = 0.0
    branch_res_ratio: float = 0.0


@dataclass(frozen=True)
class BlockConservationMap:
    block_index: int
    block_path: str
    stack_path: str
    norm_placement: str
    conservation_residual: float
    tolerance: float
    branches: tuple[BranchBinding, ...]
    norm_paths: tuple[str, ...]
    h_in_norm: float
    h_out_norm: float


@dataclass(frozen=True)
class ModelResidualGraph:
    model_class: str
    stack_path: str
    norm_placement: str
    blocks: tuple[BlockConservationMap, ...]
    max_conservation_residual: float
    final_consumer_path: str
    tolerance: float


@dataclass
class _SubmoduleEvent:
    rel_path: str
    full_path: str
    module: nn.Module
    depth: int
    order: int
    is_norm: bool
    is_linear_proj: bool
    in_tensor: torch.Tensor | None
    out_tensor: torch.Tensor
    all_in_tensors: tuple[tuple[int, torch.Tensor], ...]


@dataclass
class _BlockTrace:
    block_index: int
    block_path: str
    stack_path: str
    block_module: nn.Module
    h_in: torch.Tensor | None = None
    h_out: torch.Tensor | None = None
    events: list[_SubmoduleEvent] | None = None


def _extract_primary_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj if (obj.is_floating_point() and obj.ndim >= 2) else None
    if isinstance(obj, Mapping):
        candidates = (
            ([obj["hidden_states"]] if "hidden_states" in obj else []) + list(obj.values())
        )
        return _first_matching_tensor(candidates)
    if isinstance(obj, (tuple, list)):
        return _first_matching_tensor(obj)
    return None


def _first_matching_tensor(items: Sequence[Any]) -> torch.Tensor | None:
    for item in items:
        found = _extract_primary_tensor(item)
        if found is not None:
            return found
    return None


def _extract_input_hidden(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> torch.Tensor | None:
    if "hidden_states" in kwargs:
        found = _extract_primary_tensor(kwargs["hidden_states"])
        if found is not None:
            return found
    return _extract_primary_tensor(args)


def _extract_all_arg_tensors(args: tuple[Any, ...]) -> tuple[tuple[int, torch.Tensor], ...]:
    out: list[tuple[int, torch.Tensor]] = []
    for idx, item in enumerate(args):
        if isinstance(item, torch.Tensor) and item.is_floating_point() and item.ndim >= 2:
            out.append((idx, item.detach().to(dtype=torch.float64)))
    return tuple(out)


def _relative_l2_error(lhs: torch.Tensor, rhs: torch.Tensor, eps: float = NORM_EPS) -> float:
    diff = (lhs.to(dtype=torch.float64) - rhs.to(dtype=torch.float64)).reshape(-1)
    ref = rhs.to(dtype=torch.float64).reshape(-1)
    return float(torch.linalg.vector_norm(diff).item() / (torch.linalg.vector_norm(ref).item() + eps))


def _tensor_l2_norm(tensor: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(tensor.detach().to(dtype=torch.float64).reshape(-1)).item())


def _is_norm_module(mod: nn.Module) -> bool:
    if isinstance(mod, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
        return True
    if hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm):
        return True
    if any(mod.children()):
        return False
    cls_name = type(mod).__name__.lower()
    if "norm" not in cls_name:
        return False
    params = list(mod.parameters(recurse=False))
    return len(params) <= 2 and all(p.ndim == 1 for p in params)


def _is_linear_projection(mod: nn.Module) -> bool:
    if isinstance(mod, nn.Linear):
        return True
    if any(mod.children()):
        return False
    weight = getattr(mod, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.ndim == 2 and not _is_norm_module(mod)


def _is_passthrough_module(mod: nn.Module) -> bool:
    return isinstance(mod, (nn.Dropout, nn.Identity))


def discover_candidate_block_stacks(model: nn.Module) -> list[tuple[str, nn.ModuleList]]:
    """Discover top-level composite ``nn.ModuleList`` block stacks without hard-coded names."""
    discovered: list[tuple[str, nn.ModuleList]] = []
    for path, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList) or len(mod) < 2:
            continue
        if any(path.startswith(f"{existing}.") for existing, _ in discovered):
            continue
        first_has_children = any(mod[0].children())
        first_has_params = any(True for _ in mod[0].parameters())
        if first_has_children and first_has_params:
            discovered.append((path, mod))
    return discovered


def _find_output_proj_in_group(group: Sequence[_SubmoduleEvent]) -> str:
    linear_members = [ev for ev in group if ev.is_linear_proj]
    if linear_members:
        return max(linear_members, key=lambda ev: (ev.depth, ev.order)).full_path
    return max(group, key=lambda ev: (ev.depth, ev.order)).full_path


def _is_nontrivial_branch_event(ev: _SubmoduleEvent, h_in: torch.Tensor) -> bool:
    if ev.is_norm or _is_passthrough_module(ev.module):
        return False
    if _tensor_l2_norm(ev.out_tensor) <= NORM_EPS:
        return False
    if _relative_l2_error(ev.out_tensor, h_in) <= TENSOR_ALIAS_TOL:
        return False
    if ev.in_tensor is not None and ev.in_tensor.shape == ev.out_tensor.shape:
        if _relative_l2_error(ev.out_tensor, ev.in_tensor) <= TENSOR_ALIAS_TOL:
            return False
    return True


def _deduplicate_branch_candidates(
    events: Sequence[_SubmoduleEvent],
    h_in: torch.Tensor,
) -> list[tuple[_SubmoduleEvent, str]]:
    groups: list[list[_SubmoduleEvent]] = []
    for ev in events:
        if not _is_nontrivial_branch_event(ev, h_in):
            continue
        placed = False
        for grp in groups:
            if _relative_l2_error(ev.out_tensor, grp[0].out_tensor) <= TENSOR_ALIAS_TOL:
                grp.append(ev)
                placed = True
                break
        if not placed:
            groups.append([ev])
    deduped = [
        (min(grp, key=lambda ev: (ev.depth, ev.order)), _find_output_proj_in_group(grp))
        for grp in groups
    ]
    deduped.sort(key=lambda pair: pair[0].order)
    return deduped


def _paths_disjoint(paths: Sequence[str]) -> bool:
    for i, p_i in enumerate(paths):
        for j, p_j in enumerate(paths):
            if i == j:
                continue
            if p_i.startswith(f"{p_j}.") or p_j.startswith(f"{p_i}."):
                return False
    return True


def _match_preceding_norm(
    branch_ev: _SubmoduleEvent,
    norm_events: Sequence[_SubmoduleEvent],
) -> _SubmoduleEvent | None:
    if branch_ev.in_tensor is not None:
        for nev in norm_events:
            if nev.order < branch_ev.order and branch_ev.in_tensor.shape == nev.out_tensor.shape:
                if _relative_l2_error(branch_ev.in_tensor, nev.out_tensor) <= TENSOR_ALIAS_TOL:
                    return nev
    earlier = [nev for nev in norm_events if nev.order < branch_ev.order]
    return earlier[-1] if earlier else None


def _solve_pre_norm_block(
    trace: _BlockTrace,
    events: Sequence[_SubmoduleEvent],
    tol: float,
) -> BlockConservationMap | None:
    h_in, h_out = trace.h_in, trace.h_out
    if h_in is None or h_out is None:
        return None
    candidates = _deduplicate_branch_candidates(events, h_in)
    if not candidates:
        return None

    best_combo: tuple[tuple[_SubmoduleEvent, str], ...] | None = None
    best_err = float("inf")
    for k in range(1, min(MAX_PRE_LN_BRANCHES, len(candidates)) + 1):
        for combo in combinations(candidates, k):
            if not _paths_disjoint([pair[0].rel_path for pair in combo]):
                continue
            accum = h_in.clone()
            for ev, _ in combo:
                accum = accum + ev.out_tensor
            err = _relative_l2_error(accum, h_out)
            if err < best_err:
                best_err = err
                best_combo = combo
        if best_combo is not None and best_err < tol:
            break
    if best_combo is None or best_err >= tol:
        return None

    norm_events = [ev for ev in events if ev.is_norm]
    h_out_norm = _tensor_l2_norm(h_out)
    bindings: list[BranchBinding] = []
    for idx, (ev, proj_path) in enumerate(best_combo):
        pre_norm = _match_preceding_norm(ev, norm_events)
        delta_n = _tensor_l2_norm(ev.out_tensor)
        norm_out_n = _tensor_l2_norm(pre_norm.out_tensor) if pre_norm is not None else 0.0
        bindings.append(
            BranchBinding(
                branch_id=f"{trace.block_path}::branch_{idx}::{ev.rel_path}",
                block_path=trace.block_path,
                branch_path=ev.full_path,
                output_proj_path=proj_path,
                norm_path=pre_norm.full_path if pre_norm is not None else "",
                parent_residual_path=trace.block_path,
                parent_residual_kind="block_out",
                stage_index=idx,
                delta_norm=delta_n,
                parent_norm=h_out_norm,
                norm_output_norm=norm_out_n,
                branch_res_ratio=delta_n / (h_out_norm + NORM_EPS),
            )
        )
    return BlockConservationMap(
        block_index=trace.block_index,
        block_path=trace.block_path,
        stack_path=trace.stack_path,
        norm_placement="pre_norm",
        conservation_residual=best_err,
        tolerance=tol,
        branches=tuple(bindings),
        norm_paths=tuple(ev.full_path for ev in norm_events),
        h_in_norm=_tensor_l2_norm(h_in),
        h_out_norm=h_out_norm,
    )


def _find_post_ln_wrapper(
    events: Sequence[_SubmoduleEvent],
    branch_ev: _SubmoduleEvent,
    ln_ev: _SubmoduleEvent,
    h_prev: torch.Tensor,
) -> tuple[str, int]:
    for ev in events:
        if not ln_ev.rel_path.startswith(f"{ev.rel_path}."):
            continue
        if not (
            branch_ev.rel_path == ev.rel_path or branch_ev.rel_path.startswith(f"{ev.rel_path}.")
        ):
            continue
        for arg_idx, arg_tensor in ev.all_in_tensors:
            if (
                arg_tensor.shape == h_prev.shape
                and _relative_l2_error(arg_tensor, h_prev) <= TENSOR_ALIAS_TOL
            ):
                return ev.full_path, arg_idx
    return "", -1


def _solve_post_norm_block(
    trace: _BlockTrace,
    events: Sequence[_SubmoduleEvent],
    tol: float,
) -> BlockConservationMap | None:
    h_in, h_out = trace.h_in, trace.h_out
    if h_in is None or h_out is None:
        return None
    norm_events = [ev for ev in events if ev.is_norm and ev.in_tensor is not None]
    if not norm_events or _relative_l2_error(norm_events[-1].out_tensor, h_out) >= tol:
        return None

    h_prev = h_in
    prev_norm_order = -1
    max_err = 0.0
    bindings: list[BranchBinding] = []
    for stage_idx, ln_ev in enumerate(norm_events):
        h_pre_ln = ln_ev.in_tensor
        if h_pre_ln is None:
            return None
        stage_events = [
            ev
            for ev in events
            if prev_norm_order < ev.order < ln_ev.order
            and not ev.is_norm
            and not _is_passthrough_module(ev.module)
        ]
        stage_candidates = _deduplicate_branch_candidates(stage_events, h_prev)
        if not stage_candidates:
            return None
        branch_ev, proj_path = min(
            stage_candidates,
            key=lambda pair: _relative_l2_error(h_prev + pair[0].out_tensor, h_pre_ln),
        )
        add_err = _relative_l2_error(h_prev + branch_ev.out_tensor, h_pre_ln)
        if add_err >= tol:
            return None
        with torch.no_grad():
            orig_dtype = next(ln_ev.module.parameters(), h_pre_ln).dtype
            recomputed = ln_ev.module((h_prev + branch_ev.out_tensor).to(dtype=orig_dtype))
        ln_err = _relative_l2_error(recomputed, ln_ev.out_tensor)
        if ln_err >= tol:
            return None
        wrapper_path, skip_idx = _find_post_ln_wrapper(events, branch_ev, ln_ev, h_prev)
        delta_n = _tensor_l2_norm(branch_ev.out_tensor)
        pre_ln_n = _tensor_l2_norm(h_pre_ln)
        bindings.append(
            BranchBinding(
                branch_id=f"{trace.block_path}::stage_{stage_idx}::{branch_ev.rel_path}",
                block_path=trace.block_path,
                branch_path=branch_ev.full_path,
                output_proj_path=proj_path,
                norm_path=ln_ev.full_path,
                parent_residual_path=f"{ln_ev.full_path}:input",
                parent_residual_kind="post_ln_pre_add",
                stage_index=stage_idx,
                residual_add_wrapper_path=wrapper_path,
                skip_arg_index=skip_idx,
                delta_norm=delta_n,
                parent_norm=pre_ln_n,
                norm_output_norm=_tensor_l2_norm(ln_ev.out_tensor),
                branch_res_ratio=delta_n / (pre_ln_n + NORM_EPS),
            )
        )
        max_err = max(max_err, add_err, ln_err)
        h_prev = ln_ev.out_tensor
        prev_norm_order = ln_ev.order

    max_err = max(max_err, _relative_l2_error(h_prev, h_out))
    if max_err >= tol:
        return None
    return BlockConservationMap(
        block_index=trace.block_index,
        block_path=trace.block_path,
        stack_path=trace.stack_path,
        norm_placement="post_norm",
        conservation_residual=max_err,
        tolerance=tol,
        branches=tuple(bindings),
        norm_paths=tuple(ev.full_path for ev in norm_events),
        h_in_norm=_tensor_l2_norm(h_in),
        h_out_norm=_tensor_l2_norm(h_out),
    )


def _trace_stack_forward(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    stack_path: str,
    stack_mod: nn.ModuleList,
    block_indices: Sequence[int] | None,
) -> tuple[list[_BlockTrace], dict[str, torch.Tensor]]:
    selected = list(range(len(stack_mod))) if block_indices is None else [int(i) for i in block_indices]
    _require(len(selected) >= 1, "block_indices must select at least one block.")
    for idx in selected:
        _require(0 <= idx < len(stack_mod), f"Block index {idx} out of range.")

    traces: list[_BlockTrace] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    outer_inputs: dict[str, torch.Tensor] = {}

    for idx in selected:
        trace = _BlockTrace(
            block_index=idx,
            block_path=f"{stack_path}.{idx}",
            stack_path=stack_path,
            block_module=stack_mod[idx],
            events=[],
        )
        traces.append(trace)
        order_counter = [0]

        def _make_blk_hook(tr: _BlockTrace):
            def _hook(
                _mod: nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                output: Any,
            ) -> None:
                h_in = _extract_input_hidden(args, kwargs)
                h_out = _extract_primary_tensor(output)
                if h_in is not None and h_out is not None and h_in.shape == h_out.shape and tr.h_in is None:
                    tr.h_in = h_in.detach().to(dtype=torch.float64)
                    tr.h_out = h_out.detach().to(dtype=torch.float64)

            return _hook

        handles.append(trace.block_module.register_forward_hook(_make_blk_hook(trace), with_kwargs=True))

        for rel_path, sub in trace.block_module.named_modules():
            if not rel_path:
                continue
            full_path = f"{trace.block_path}.{rel_path}"
            depth = rel_path.count(".") + 1
            is_norm = _is_norm_module(sub)
            is_lin = _is_linear_projection(sub)

            def _make_sub_hook(
                tr: _BlockTrace,
                cnt: list[int],
                rp: str,
                fp: str,
                sm: nn.Module,
                dp: int,
                norm_flag: bool,
                lin_flag: bool,
            ):
                def _hook(
                    _m: nn.Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                    output: Any,
                ) -> None:
                    out_t = _extract_primary_tensor(output)
                    if out_t is None or tr.events is None:
                        return
                    in_t = _extract_input_hidden(args, kwargs)
                    tr.events.append(
                        _SubmoduleEvent(
                            rel_path=rp,
                            full_path=fp,
                            module=sm,
                            depth=dp,
                            order=cnt[0],
                            is_norm=norm_flag,
                            is_linear_proj=lin_flag,
                            in_tensor=in_t.detach().to(dtype=torch.float64) if in_t is not None else None,
                            out_tensor=out_t.detach().to(dtype=torch.float64),
                            all_in_tensors=_extract_all_arg_tensors(args),
                        )
                    )
                    cnt[0] += 1

                return _hook

            handles.append(
                sub.register_forward_hook(
                    _make_sub_hook(trace, order_counter, rel_path, full_path, sub, depth, is_norm, is_lin),
                    with_kwargs=True,
                )
            )

    for path, mod in model.named_modules():
        if not path or path == stack_path or path.startswith(f"{stack_path}."):
            continue
        if not (_is_norm_module(mod) or _is_linear_projection(mod)):
            continue

        def _make_outer_hook(p_name: str):
            def _hook(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                if p_name in outer_inputs:
                    return
                t_in = _extract_input_hidden(args, kwargs)
                if t_in is not None:
                    outer_inputs[p_name] = t_in.detach().to(dtype=torch.float64)

            return _hook

        handles.append(mod.register_forward_pre_hook(_make_outer_hook(path), with_kwargs=True))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(**dict(model_inputs))
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()
    return traces, outer_inputs


def map_residual_graph(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    *,
    stack_path: str | None = None,
    block_indices: Sequence[int] | None = None,
    tolerance: float = DEFAULT_CONSERVATION_TOL,
) -> ModelResidualGraph:
    """Automatically discover and prove exact residual conservation across a model's blocks."""
    _require(tolerance > 0.0, f"tolerance must be > 0, got {tolerance}")
    stacks = discover_candidate_block_stacks(model)
    _require(len(stacks) >= 1, f"No composite block ModuleList discovered in {type(model).__name__}")
    if stack_path is None:
        chosen_path, chosen_mod = stacks[0]
    else:
        matched = [(p, m) for p, m in stacks if p == stack_path]
        if not matched:
            raise ValueError(f"Requested stack_path {stack_path!r} not found.")
        chosen_path, chosen_mod = matched[0]

    traces, outer_inputs = _trace_stack_forward(
        model, model_inputs, chosen_path, chosen_mod, block_indices
    )
    block_maps: list[BlockConservationMap] = []
    for trace in traces:
        if trace.h_in is None or trace.h_out is None or trace.events is None:
            raise ResidualConservationError(
                f"Block {trace.block_path} did not produce shape-matched residual I/O.",
                block_path=trace.block_path,
                measured_residual=float("inf"),
                tolerance=tolerance,
            )
        shape_events = [ev for ev in trace.events if ev.out_tensor.shape == trace.h_in.shape]
        bmap = _solve_pre_norm_block(trace, shape_events, tolerance)
        if bmap is None:
            bmap = _solve_post_norm_block(trace, shape_events, tolerance)
        if bmap is None:
            raise ResidualConservationError(
                f"Residual conservation violated in {trace.block_path} within tol={tolerance:.2e}.",
                block_path=trace.block_path,
                measured_residual=float("inf"),
                tolerance=tolerance,
            )
        block_maps.append(bmap)

    final_consumer = ""
    last_h_out = traces[-1].h_out
    if last_h_out is not None:
        for mod_path, in_tensor in outer_inputs.items():
            if in_tensor.shape == last_h_out.shape and _relative_l2_error(in_tensor, last_h_out) < tolerance:
                final_consumer = mod_path
                break

    placements = {bm.norm_placement for bm in block_maps}
    overall_placement = next(iter(placements)) if len(placements) == 1 else "mixed"
    return ModelResidualGraph(
        model_class=type(model).__name__,
        stack_path=chosen_path,
        norm_placement=overall_placement,
        blocks=tuple(block_maps),
        max_conservation_residual=max(bm.conservation_residual for bm in block_maps),
        final_consumer_path=final_consumer,
        tolerance=tolerance,
    )


def _build_denom_atom(frame_label: str, hook_path: str, kind: FrameKind) -> Atom:
    builders = {
        FrameKind.RESIDUAL: lambda: residual(frame_label, hook_path or "H_block_out"),
        FrameKind.BRANCH_DELTA: lambda: branch_delta(frame_label, hook_path or "delta_h_b"),
        FrameKind.NORMED_SPHERE: lambda: normed_sphere(frame_label, hook_path or "h_post_rmsnorm"),
        FrameKind.DUAL_RESIDUAL: lambda: dual_residual(frame_label, hook_path or "g_l"),
        FrameKind.LOGIT_PROB: lambda: logit_prob(hook_path or "p_logit"),
        FrameKind.WEIGHT: lambda: weight_matrix(frame_label, f"{frame_label}_next", hook_path or "W_l"),
    }
    builder = builders.get(kind)
    if builder is None:
        raise ValueError(f"Unsupported candidate_frame_kind: {kind!r}")
    return builder()


def verify_and_bind_branch_ratio(
    block_map: BlockConservationMap,
    branch: BranchBinding,
    delta_tensor: torch.Tensor,
    candidate_denom_tensor: torch.Tensor,
    candidate_hook_path: str,
    candidate_frame_kind: FrameKind,
    proved_parent_tensor: torch.Tensor,
    *,
    tolerance: float = DEFAULT_CONSERVATION_TOL,
) -> float:
    """Bind ``||delta_h_b|| / ||H_parent||`` with Layer 1 + Layer 3 fail-closed checks."""
    if not torch.isfinite(delta_tensor).all() or not torch.isfinite(candidate_denom_tensor).all():
        raise ResidualConservationError(
            f"Non-finite tensor passed to verify_and_bind_branch_ratio for {candidate_hook_path!r}.",
            block_path=block_map.block_path,
            measured_residual=float("inf"),
            tolerance=tolerance,
            miswired_hook=candidate_hook_path,
            expected_parent_hook=branch.parent_residual_path,
        )
    if tuple(candidate_denom_tensor.shape) != tuple(proved_parent_tensor.shape):
        raise ResidualConservationError(
            f"Shape mismatch for hook {candidate_hook_path!r}: "
            f"{tuple(candidate_denom_tensor.shape)} != {tuple(proved_parent_tensor.shape)}.",
            block_path=block_map.block_path,
            measured_residual=float("inf"),
            tolerance=tolerance,
            miswired_hook=candidate_hook_path,
            expected_parent_hook=branch.parent_residual_path,
        )
    if _tensor_l2_norm(candidate_denom_tensor) <= NORM_EPS:
        raise ResidualConservationError(
            f"Zero-norm denominator rejected for hook {candidate_hook_path!r}.",
            block_path=block_map.block_path,
            measured_residual=float("inf"),
            tolerance=tolerance,
            miswired_hook=candidate_hook_path,
            expected_parent_hook=branch.parent_residual_path,
        )

    frame_label = f"L{block_map.block_index}"
    denom_atom = _build_denom_atom(frame_label, candidate_hook_path, candidate_frame_kind)
    expr = Div(Norm(branch_delta(frame_label, branch.branch_path)), Norm(denom_atom))
    try:
        check_gauge_invariant(expr, raise_on_leak=True)
    except GaugeLeakError as exc:
        raise ResidualConservationError(
            f"Miswired denominator hook {candidate_hook_path!r} rejected by Layer 1: {exc}",
            block_path=block_map.block_path,
            measured_residual=float("inf"),
            tolerance=tolerance,
            miswired_hook=candidate_hook_path,
            expected_parent_hook=branch.parent_residual_path,
        ) from exc

    if candidate_hook_path in block_map.norm_paths:
        raise ResidualConservationError(
            f"Miswired normalization hook {candidate_hook_path!r} cannot serve as denominator.",
            block_path=block_map.block_path,
            measured_residual=float("inf"),
            tolerance=tolerance,
            miswired_hook=candidate_hook_path,
            expected_parent_hook=branch.parent_residual_path,
        )

    mismatch = _relative_l2_error(candidate_denom_tensor, proved_parent_tensor)
    if mismatch >= tolerance:
        raise ResidualConservationError(
            f"Miswired hook {candidate_hook_path!r} violates residual conservation "
            f"(rel_err={mismatch:.3e} >= tol={tolerance:.2e}).",
            block_path=block_map.block_path,
            measured_residual=mismatch,
            tolerance=tolerance,
            miswired_hook=candidate_hook_path,
            expected_parent_hook=branch.parent_residual_path,
        )

    return _tensor_l2_norm(delta_tensor) / (_tensor_l2_norm(candidate_denom_tensor) + NORM_EPS)


def audit_miswired_norm_rejection(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    graph: ModelResidualGraph,
) -> dict[str, Any]:
    """Capture live block tensors and verify 100% rejection of injected post-norm hooks."""
    named_mods = dict(model.named_modules())
    watched = {blk.block_path for blk in graph.blocks}
    for blk in graph.blocks:
        watched.update(blk.norm_paths)
        for br in blk.branches:
            watched.add(br.branch_path)
            if br.norm_path:
                watched.add(br.norm_path)

    captured_out: dict[str, torch.Tensor] = {}
    captured_in: dict[str, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for path in sorted(watched):
        mod = named_mods.get(path)
        if mod is None:
            continue

        def _make_cap(p_name: str):
            def _hook(
                _m: nn.Module,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                output: Any,
            ) -> None:
                if p_name not in captured_out:
                    out_t = _extract_primary_tensor(output)
                    if out_t is not None:
                        captured_out[p_name] = out_t.detach().to(dtype=torch.float64)
                if p_name not in captured_in:
                    in_t = _extract_input_hidden(args, kwargs)
                    if in_t is not None:
                        captured_in[p_name] = in_t.detach().to(dtype=torch.float64)

            return _hook

        handles.append(mod.register_forward_hook(_make_cap(path), with_kwargs=True))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(**dict(model_inputs))
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    valid_bound = 0
    miswired_tested = 0
    miswired_rejected = 0
    max_ratio_drift = 0.0
    for blk in graph.blocks:
        for br in blk.branches:
            delta_t = captured_out[br.branch_path]
            parent_t = (
                captured_out[blk.block_path]
                if br.parent_residual_kind == "block_out"
                else captured_in[br.parent_residual_path.removesuffix(":input")]
            )
            ratio = verify_and_bind_branch_ratio(
                blk,
                br,
                delta_t,
                parent_t,
                br.parent_residual_path,
                FrameKind.RESIDUAL,
                parent_t,
                tolerance=graph.tolerance,
            )
            valid_bound += 1
            max_ratio_drift = max(max_ratio_drift, abs(ratio - br.branch_res_ratio))

            if br.norm_path and br.norm_path in captured_out:
                norm_t = captured_out[br.norm_path]
                variants = (
                    (br.norm_path, FrameKind.NORMED_SPHERE),
                    (br.norm_path, FrameKind.RESIDUAL),
                    ("spoofed_parent_hook", FrameKind.RESIDUAL),
                )
                for hook_path, frame_kind in variants:
                    miswired_tested += 1
                    try:
                        verify_and_bind_branch_ratio(
                            blk,
                            br,
                            delta_t,
                            norm_t,
                            hook_path,
                            frame_kind,
                            parent_t,
                            tolerance=graph.tolerance,
                        )
                    except ResidualConservationError:
                        miswired_rejected += 1

    _require(
        miswired_tested > 0 and miswired_rejected == miswired_tested,
        f"Miswired hook rejection incomplete: {miswired_rejected}/{miswired_tested}",
    )
    return {
        "valid_branches_bound": valid_bound,
        "miswired_hooks_tested": miswired_tested,
        "miswired_hooks_rejected": miswired_rejected,
        "rejection_rate": float(miswired_rejected / miswired_tested),
        "max_bound_ratio_drift": max_ratio_drift,
    }


# ---------------------------------------------------------------------------
# Layer 2 — Exact-Rescale Symmetry Fuzzer & High-Level GaugeUnitVerifier
# ---------------------------------------------------------------------------


class RescaleInvarianceError(ValueError):
    """Raised when an attempted coordinate rescale fails forward function preservation."""


@dataclass(frozen=True)
class FuzzVerdict:
    formula_name: str
    passed: bool
    max_logit_diff: float
    max_rel_diff: float
    spearman_rho: float
    rank_inversions: int
    comparable_pairs: int
    num_scores: int
    elapsed_ms: float
    scales_applied: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class BranchObservables:
    branch_id: str
    block_index: int
    delta_h: torch.Tensor
    parent_h: torch.Tensor
    grad_parent: torch.Tensor
    post_norm_h: torch.Tensor
    weight_norm: float


CANONICAL_VALID_FORMULAS: tuple[str, ...] = (
    "branch_res_ratio",
    "downstream_sens",
    "coupled_product",
    "op6b_kkt_scalar",
    "op6b_exact_kl",
)
CANONICAL_BROKEN_FORMULAS: tuple[str, ...] = (
    "post_rmsnorm_ratio",
    "raw_weight_norm",
    "isotropic_grad_norm",
    "unscaled_branch_delta",
)


def _extract_output_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("logits", "last_hidden_state"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(output, Mapping):
        for key in ("logits", "last_hidden_state"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor) and item.is_floating_point():
                return item
    raise ValueError(f"Could not extract floating-point output tensor from {type(output).__name__}")


def _scale_primary_arg(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    factor: float,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
        new_kwargs = dict(kwargs)
        new_kwargs["hidden_states"] = kwargs["hidden_states"] * factor
        return args, new_kwargs
    arg_list = list(args)
    for idx, item in enumerate(arg_list):
        if isinstance(item, torch.Tensor) and item.is_floating_point() and item.ndim >= 2:
            arg_list[idx] = item * factor
            return tuple(arg_list), kwargs
    raise ValueError("Unable to locate primary floating-point hidden tensor in forward inputs")


def _scale_indexed_arg(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    arg_index: int,
    factor: float,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    _require(0 <= arg_index < len(args), f"arg_index {arg_index} out of bounds.")
    target = args[arg_index]
    _require(isinstance(target, torch.Tensor), f"Expected Tensor at arg {arg_index}")
    arg_list = list(args)
    arg_list[arg_index] = target * factor
    return tuple(arg_list), kwargs


def build_alternating_scales(
    block_indices: Sequence[int],
    scale_pair: tuple[float, float] = DEFAULT_SCALE_PAIR,
) -> dict[int, float]:
    """Build deterministic alternating per-block rescalings ``{block_idx: alpha}``."""
    _require(len(block_indices) >= 2, "Need >= 2 blocks to construct alternating scales.")
    lo, hi = float(scale_pair[0]), float(scale_pair[1])
    _require(lo > 0.0 and hi > 0.0 and lo != hi, "scale_pair must be two distinct positive floats.")
    return {int(bidx): (hi if pos % 2 == 0 else lo) for pos, bidx in enumerate(block_indices)}


class ExactCoordinateRescale:
    """Non-destructive context manager applying exact function-preserving coordinate rescaling."""

    def __init__(
        self,
        model: nn.Module,
        graph: ModelResidualGraph,
        scales: Mapping[int, float],
    ) -> None:
        _require(len(scales) >= 1, "scales must contain at least one block.")
        for bidx, alpha in scales.items():
            _require(float(alpha) > 0.0, f"Scale for block {bidx} must be > 0, got {alpha}")
        self._model = model
        self._graph = graph
        self._scales = {int(k): float(v) for k, v in scales.items()}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._param_backups: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        self._forward_backups: list[tuple[nn.Module, Any]] = []

    def _backup_and_scale_param(
        self,
        param: torch.nn.Parameter,
        alpha: float,
        seen: set[int],
    ) -> None:
        pid = id(param)
        if pid in seen:
            return
        seen.add(pid)
        self._param_backups.append((param, param.detach().clone()))
        with torch.no_grad():
            param.mul_(alpha)

    def _wrap_input_pullback(self, mod: nn.Module, inv_alpha: float) -> None:
        orig_forward = mod.forward
        self._forward_backups.append((mod, orig_forward))

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            new_args, new_kwargs = _scale_primary_arg(args, kwargs, inv_alpha)
            return orig_forward(*new_args, **new_kwargs)

        setattr(mod, "forward", _wrapped)

    def _scale_branch_output_proj(
        self,
        named_mods: Mapping[str, nn.Module],
        proj_path: str,
        branch_path: str,
        alpha: float,
        seen_params: set[int],
    ) -> None:
        proj_mod = named_mods.get(proj_path)
        if proj_mod is not None:
            weight = getattr(proj_mod, "weight", None)
            if isinstance(weight, torch.nn.Parameter) and weight.ndim == 2:
                self._backup_and_scale_param(weight, alpha, seen_params)
                bias = getattr(proj_mod, "bias", None)
                if isinstance(bias, torch.nn.Parameter):
                    self._backup_and_scale_param(bias, alpha, seen_params)
                return
        branch_mod = named_mods[branch_path]
        orig_forward = branch_mod.forward
        self._forward_backups.append((branch_mod, orig_forward))

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            out = orig_forward(*args, **kwargs)
            if isinstance(out, torch.Tensor):
                return out * alpha
            if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                return (out[0] * alpha,) + out[1:]
            return out

        setattr(branch_mod, "forward", _wrapped)

    def __enter__(self) -> ExactCoordinateRescale:
        named_mods = dict(self._model.named_modules())
        seen_params: set[int] = set()
        block_map_by_idx = {bm.block_index: bm for bm in self._graph.blocks}
        try:
            if self._graph.norm_placement == "pre_norm":
                stack_mod = named_mods[self._graph.stack_path]
                if not isinstance(stack_mod, nn.ModuleList):
                    raise ValueError("Expected nn.ModuleList for stack_path.")
                n_total = len(stack_mod)
                for idx in range(n_total):
                    alpha_prev = self._scales.get(idx - 1, 1.0)
                    alpha_cur = self._scales.get(idx, 1.0)
                    ratio = alpha_cur / alpha_prev
                    if abs(ratio - 1.0) > NORM_EPS:
                        def _make_pre(factor: float):
                            def _pre(
                                _m: nn.Module,
                                args: tuple[Any, ...],
                                kwargs: dict[str, Any],
                            ):
                                return _scale_primary_arg(args, kwargs, factor)

                            return _pre

                        self._handles.append(
                            stack_mod[idx].register_forward_pre_hook(
                                _make_pre(ratio), with_kwargs=True
                            )
                        )
                    if abs(alpha_cur - 1.0) > NORM_EPS:
                        bmap = block_map_by_idx[idx]
                        inv_alpha = 1.0 / alpha_cur
                        for npath in bmap.norm_paths:
                            self._wrap_input_pullback(named_mods[npath], inv_alpha)
                        for br in bmap.branches:
                            self._scale_branch_output_proj(
                                named_mods,
                                br.output_proj_path,
                                br.branch_path,
                                alpha_cur,
                                seen_params,
                            )
                alpha_last = self._scales.get(n_total - 1, 1.0)
                if abs(alpha_last - 1.0) > NORM_EPS:
                    _require(
                        bool(self._graph.final_consumer_path),
                        "Final block rescaled but no final_consumer_path discovered.",
                    )
                    self._wrap_input_pullback(
                        named_mods[self._graph.final_consumer_path], 1.0 / alpha_last
                    )
            elif self._graph.norm_placement == "post_norm":
                for idx, alpha_cur in sorted(self._scales.items()):
                    if abs(alpha_cur - 1.0) <= NORM_EPS:
                        continue
                    bmap = block_map_by_idx[idx]
                    inv_alpha = 1.0 / alpha_cur
                    for br in bmap.branches:
                        _require(
                            bool(br.residual_add_wrapper_path) and br.skip_arg_index >= 0,
                            f"Post-LN branch {br.branch_id} missing residual_add_wrapper_path.",
                        )
                        self._scale_branch_output_proj(
                            named_mods, br.output_proj_path, br.branch_path, alpha_cur, seen_params
                        )
                        wrapper_mod = named_mods[br.residual_add_wrapper_path]
                        skip_idx = br.skip_arg_index

                        def _make_skip_pre(arg_i: int, factor: float):
                            def _pre(
                                _m: nn.Module,
                                args: tuple[Any, ...],
                                kwargs: dict[str, Any],
                            ):
                                return _scale_indexed_arg(args, kwargs, arg_i, factor)

                            return _pre

                        self._handles.append(
                            wrapper_mod.register_forward_pre_hook(
                                _make_skip_pre(skip_idx, alpha_cur), with_kwargs=True
                            )
                        )
                        self._wrap_input_pullback(named_mods[br.norm_path], inv_alpha)
            else:
                raise ValueError(f"Unsupported norm_placement: {self._graph.norm_placement!r}")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for mod, orig_forward in reversed(self._forward_backups):
            setattr(mod, "forward", orig_forward)
        self._forward_backups.clear()
        with torch.no_grad():
            for param, backup in reversed(self._param_backups):
                param.copy_(backup)
        self._param_backups.clear()


def verify_exact_logit_preservation(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    graph: ModelResidualGraph,
    scales: Mapping[int, float],
    *,
    logit_tol: float = DEFAULT_LOGIT_TOL,
) -> float:
    """Verify forward logits remain invariant under exact coordinate rescaling."""
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            orig_logits = _extract_output_logits(model(**dict(model_inputs))).detach().to(
                dtype=torch.float64
            )
            with ExactCoordinateRescale(model, graph, scales):
                rescaled_logits = _extract_output_logits(model(**dict(model_inputs))).detach().to(
                    dtype=torch.float64
                )
    finally:
        if was_training:
            model.train()

    max_diff = float(torch.max(torch.abs(rescaled_logits - orig_logits)).item())
    if max_diff >= logit_tol:
        raise RescaleInvarianceError(
            f"Exact coordinate rescale failed logit invariance: "
            f"max |logits_rescaled - logits_orig| = {max_diff:.3e} >= {logit_tol:.2e}"
        )
    return max_diff


def capture_branch_observables(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    graph: ModelResidualGraph,
) -> list[BranchObservables]:
    """Capture live forward activations and autograd residual gradients for all branches."""
    named_mods = dict(model.named_modules())
    captured_delta: dict[str, torch.Tensor] = {}
    captured_parent: dict[str, torch.Tensor] = {}
    captured_grad: dict[str, torch.Tensor] = {}
    captured_norm: dict[str, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _reg_grad(key: str, tensor: torch.Tensor) -> None:
        def _gh(grad: torch.Tensor) -> None:
            if key not in captured_grad:
                captured_grad[key] = grad.detach().to(dtype=torch.float64)

        tensor.register_hook(_gh)

    for blk in graph.blocks:
        if blk.norm_placement == "pre_norm":
            bpath = blk.block_path

            def _make_blk_cap(key: str):
                def _hook(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                    t = output[0] if isinstance(output, tuple) else output
                    if isinstance(t, torch.Tensor) and key not in captured_parent:
                        captured_parent[key] = t.detach().to(dtype=torch.float64)
                        if t.requires_grad:
                            _reg_grad(key, t)

                return _hook

            handles.append(named_mods[bpath].register_forward_hook(_make_blk_cap(bpath)))

        for br in blk.branches:
            def _make_br_cap(bid: str):
                def _hook(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                    t = output[0] if isinstance(output, tuple) else output
                    if isinstance(t, torch.Tensor) and bid not in captured_delta:
                        captured_delta[bid] = t.detach().to(dtype=torch.float64)

                return _hook

            handles.append(named_mods[br.branch_path].register_forward_hook(_make_br_cap(br.branch_id)))
            if not br.norm_path:
                continue
            nmod = named_mods[br.norm_path]

            def _make_norm_cap(bid: str, need_pre: bool):
                def _pre(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    if not need_pre or bid in captured_parent:
                        return
                    t_in = kwargs.get("hidden_states", args[0] if args else None)
                    if isinstance(t_in, torch.Tensor):
                        captured_parent[bid] = t_in.detach().to(dtype=torch.float64)
                        if t_in.requires_grad:
                            _reg_grad(bid, t_in)

                def _post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
                    t = output[0] if isinstance(output, tuple) else output
                    if isinstance(t, torch.Tensor) and bid not in captured_norm:
                        captured_norm[bid] = t.detach().to(dtype=torch.float64)

                return _pre, _post

            pre_fn, post_fn = _make_norm_cap(br.branch_id, blk.norm_placement == "post_norm")
            if blk.norm_placement == "post_norm":
                handles.append(nmod.register_forward_pre_hook(pre_fn, with_kwargs=True))
            handles.append(nmod.register_forward_hook(post_fn))

    was_training = model.training
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        out = model(**dict(model_inputs))
        logits = _extract_output_logits(out)
        probe_loss = 0.5 * torch.mean(logits.to(dtype=torch.float64).pow(2))
        probe_loss.backward()
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    records: list[BranchObservables] = []
    for blk in graph.blocks:
        for br in blk.branches:
            parent_key = blk.block_path if blk.norm_placement == "pre_norm" else br.branch_id
            _require(br.branch_id in captured_delta, f"Missing delta_h for {br.branch_id}")
            _require(parent_key in captured_parent, f"Missing H_parent for {br.branch_id}")
            _require(parent_key in captured_grad, f"Missing grad_parent for {br.branch_id}")
            _require(br.branch_id in captured_norm, f"Missing post_norm_h for {br.branch_id}")

            proj_mod = named_mods.get(br.output_proj_path)
            weight_t = getattr(proj_mod, "weight", None)
            if isinstance(weight_t, torch.Tensor):
                w_norm = float(
                    torch.linalg.vector_norm(
                        weight_t.detach().to(dtype=torch.float64).reshape(-1)
                    ).item()
                )
            else:
                w_norm = 0.0
            records.append(
                BranchObservables(
                    branch_id=br.branch_id,
                    block_index=blk.block_index,
                    delta_h=captured_delta[br.branch_id],
                    parent_h=captured_parent[parent_key],
                    grad_parent=captured_grad[parent_key],
                    post_norm_h=captured_norm[br.branch_id],
                    weight_norm=w_norm,
                )
            )
    return records


def _compute_branch_scalars(obs: BranchObservables) -> dict[str, float]:
    d_flat = obs.delta_h.reshape(-1)
    h_flat = obs.parent_h.reshape(-1)
    g_flat = obs.grad_parent.reshape(-1)
    n_flat = obs.post_norm_h.reshape(-1)

    delta_norm = float(torch.linalg.vector_norm(d_flat).item())
    parent_norm = float(torch.linalg.vector_norm(h_flat).item())
    grad_norm = float(torch.linalg.vector_norm(g_flat).item())
    post_norm_norm = float(torch.linalg.vector_norm(n_flat).item())

    h_mat = obs.parent_h.reshape(-1, obs.parent_h.shape[-1])
    g_mat = obs.grad_parent.reshape(-1, obs.grad_parent.shape[-1])
    q_basis, _ = torch.linalg.qr(h_mat.transpose(0, 1), mode="reduced")
    g_proj_norm = float(torch.linalg.matrix_norm(g_mat @ q_basis, ord="fro").item())

    branch_res_ratio = delta_norm / (parent_norm + NORM_EPS)
    downstream_sens = g_proj_norm * parent_norm
    inner_val = float(torch.dot(g_flat, d_flat).item())

    return {
        "branch_res_ratio": branch_res_ratio,
        "downstream_sens": downstream_sens,
        "coupled_product": downstream_sens * branch_res_ratio,
        "op6b_kkt_scalar": (g_proj_norm**2) * (delta_norm**2),
        "op6b_exact_kl": inner_val * inner_val,
        "post_rmsnorm_ratio": delta_norm / (post_norm_norm + NORM_EPS),
        "raw_weight_norm": obs.weight_norm,
        "isotropic_grad_norm": grad_norm,
        "unscaled_branch_delta": delta_norm,
    }


def score_observables_by_formula(
    observables: Sequence[BranchObservables],
    formula_name: str,
) -> dict[str, float]:
    valid_names = set(CANONICAL_VALID_FORMULAS) | set(CANONICAL_BROKEN_FORMULAS)
    _require(formula_name in valid_names, f"Unknown formula_name: {formula_name!r}")
    return {obs.branch_id: float(_compute_branch_scalars(obs)[formula_name]) for obs in observables}


def fuzz_canonical_formulas_on_model(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    *,
    graph: ModelResidualGraph | None = None,
    scales: Mapping[int, float] | None = None,
    logit_tol: float = DEFAULT_LOGIT_TOL,
    rel_tol: float = DEFAULT_SCORE_REL_TOL,
    spearman_min: float = DEFAULT_SPEARMAN_MIN,
) -> dict[str, Any]:
    """Run all 5 valid + 4 broken formulas under alternating exact coordinate rescaling."""
    t0 = time.perf_counter()
    resolved_graph = graph if graph is not None else map_residual_graph(model, model_inputs)
    block_indices = [bm.block_index for bm in resolved_graph.blocks]
    resolved_scales = (
        dict(scales)
        if scales is not None
        else build_alternating_scales(block_indices, DEFAULT_SCALE_PAIR)
    )
    max_logit_diff = verify_exact_logit_preservation(
        model, model_inputs, resolved_graph, resolved_scales, logit_tol=logit_tol
    )

    obs_before = capture_branch_observables(model, model_inputs, resolved_graph)
    with ExactCoordinateRescale(model, resolved_graph, resolved_scales):
        obs_after = capture_branch_observables(model, model_inputs, resolved_graph)

    verdicts: dict[str, dict[str, Any]] = {}
    for fname in CANONICAL_VALID_FORMULAS + CANONICAL_BROKEN_FORMULAS:
        s_before = score_observables_by_formula(obs_before, fname)
        s_after = score_observables_by_formula(obs_after, fname)
        keys = sorted(s_before.keys())
        vec_b = np.asarray([s_before[k] for k in keys], dtype=np.float64)
        vec_a = np.asarray([s_after[k] for k in keys], dtype=np.float64)
        rel_diff = _max_relative_diff(vec_b.tolist(), vec_a.tolist())
        rho = spearman_rho(vec_b, vec_a)
        inversions, comparable = _count_rank_inversions(vec_b.tolist(), vec_a.tolist())
        passed = bool(rel_diff < rel_tol and rho >= spearman_min and inversions == 0)
        expected_pass = fname in CANONICAL_VALID_FORMULAS
        verdicts[fname] = {
            "expected_pass": expected_pass,
            "passed": passed,
            "matches_expectation": bool(passed == expected_pass),
            "max_rel_diff": rel_diff,
            "spearman_rho": rho,
            "rank_inversions": inversions,
            "comparable_pairs": comparable,
            "num_scores": len(keys),
        }

    valid_passed = sum(1 for f in CANONICAL_VALID_FORMULAS if verdicts[f]["passed"])
    broken_rejected = sum(1 for f in CANONICAL_BROKEN_FORMULAS if not verdicts[f]["passed"])
    return {
        "model_class": resolved_graph.model_class,
        "norm_placement": resolved_graph.norm_placement,
        "num_blocks_fuzzed": len(resolved_graph.blocks),
        "num_branches_fuzzed": len(obs_before),
        "max_logit_diff": max_logit_diff,
        "logit_preserved": bool(max_logit_diff < logit_tol),
        "valid_passed": valid_passed,
        "valid_total": len(CANONICAL_VALID_FORMULAS),
        "broken_rejected": broken_rejected,
        "broken_total": len(CANONICAL_BROKEN_FORMULAS),
        "all_verdicts_match": bool(
            valid_passed == len(CANONICAL_VALID_FORMULAS)
            and broken_rejected == len(CANONICAL_BROKEN_FORMULAS)
        ),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "formulas": verdicts,
    }


def canonical_gauge_sha256(receipt: dict[str, Any]) -> str:
    payload = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    return sha256_hex(payload)


class GaugeUnitVerifier:
    """3-layer verifier for neural dimensional invariance and exact gauge-unit hooks."""

    def __init__(
        self,
        *,
        logit_tol: float = DEFAULT_LOGIT_TOL,
        conservation_tol: float = DEFAULT_CONSERVATION_TOL,
        rel_tol: float = DEFAULT_SCORE_REL_TOL,
        spearman_min: float = DEFAULT_SPEARMAN_MIN,
    ) -> None:
        _require(logit_tol > 0.0 and math.isfinite(logit_tol), "logit_tol must be finite and > 0.")
        _require(
            conservation_tol > 0.0 and math.isfinite(conservation_tol),
            "conservation_tol must be finite and > 0.",
        )
        self.logit_tol = float(logit_tol)
        self.conservation_tol = float(conservation_tol)
        self.rel_tol = float(rel_tol)
        self.spearman_min = float(spearman_min)

    def verify_formula(self, expr: Expr, *, raise_on_leak: bool = False) -> GaugeCheckResult:
        """Statically check whether ``expr`` is gauge-invariant across all layer frames."""
        return check_gauge_invariant(expr, raise_on_leak=raise_on_leak)

    def verify_hook(
        self,
        block_map: BlockConservationMap,
        branch: BranchBinding,
        delta_tensor: torch.Tensor,
        candidate_denom_tensor: torch.Tensor,
        candidate_hook_path: str,
        candidate_frame_kind: FrameKind,
        proved_parent_tensor: torch.Tensor,
        *,
        tolerance: float | None = None,
    ) -> float:
        """Verify and bind a denominator hook, rejecting wrong-norm or miswired hooks."""
        return verify_and_bind_branch_ratio(
            block_map,
            branch,
            delta_tensor,
            candidate_denom_tensor,
            candidate_hook_path,
            candidate_frame_kind,
            proved_parent_tensor,
            tolerance=self.conservation_tol if tolerance is None else tolerance,
        )

    def verify_hook_equivariance(
        self,
        hook_fn: Callable[[torch.Tensor], torch.Tensor],
        sample_input: torch.Tensor,
        *,
        scale_factors: Sequence[float] = DEFAULT_SCALE_PAIR,
        expected_degree: int = 1,
        require_zero_mean: bool = False,
        mean_tol: float = 1e-5,
        tol: float = 1e-5,
    ) -> dict[str, Any]:
        """Test a hook callable for identity exactness, homogeneity, and optional centering."""
        x = sample_input.detach().to(dtype=torch.float64)
        base_out = hook_fn(x).detach().to(dtype=torch.float64)
        ident_out = hook_fn(x * 1.0).detach().to(dtype=torch.float64)
        identity_drift = float(torch.max(torch.abs(ident_out - base_out)).item())

        max_rel_err = 0.0
        for alpha in scale_factors:
            a = float(alpha)
            _require(a > 0.0, f"scale_factor must be > 0, got {a}")
            scaled_out = hook_fn(x * a).detach().to(dtype=torch.float64)
            expected_out = base_out * (a**expected_degree)
            rel_err = _relative_l2_error(scaled_out, expected_out)
            if rel_err > max_rel_err:
                max_rel_err = rel_err

        mean_abs = float(torch.abs(base_out.mean()).item())
        reasons: list[str] = []
        if not torch.isfinite(base_out).all():
            reasons.append("non_finite_output")
        if identity_drift != 0.0:
            reasons.append(f"identity_drift={identity_drift:.3e}")
        if max_rel_err >= tol:
            reasons.append(f"non_equivariant(max_rel_err={max_rel_err:.3e}>={tol:.2e})")
        if require_zero_mean and mean_abs > mean_tol:
            reasons.append(f"uncentered_output(mean_abs={mean_abs:.3e}>{mean_tol:.2e})")

        return {
            "passed": len(reasons) == 0,
            "identity_drift": identity_drift,
            "max_rel_error": max_rel_err,
            "mean_abs": mean_abs,
            "expected_degree": int(expected_degree),
            "reasons": reasons if reasons else ["ok"],
        }

    def verify_identity_transform(
        self,
        model: nn.Module,
        model_inputs: Mapping[str, Any],
        *,
        graph: ModelResidualGraph | None = None,
        fail_closed: bool = True,
    ) -> dict[str, Any]:
        """Verify identity gauge transform (``alpha_l == 1.0``) produces exact ``p2_logit == 0.0``."""
        resolved_graph = (
            graph
            if graph is not None
            else map_residual_graph(model, model_inputs, tolerance=self.conservation_tol)
        )
        identity_scales = {bm.block_index: 1.0 for bm in resolved_graph.blocks}
        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                base_logits = _extract_output_logits(model(**dict(model_inputs))).detach().to(
                    dtype=torch.float64
                )
                with ExactCoordinateRescale(model, resolved_graph, identity_scales):
                    id_logits = _extract_output_logits(model(**dict(model_inputs))).detach().to(
                        dtype=torch.float64
                    )
        finally:
            if was_training:
                model.train()

        p2_logit = float(torch.max(torch.abs(id_logits - base_logits)).item())
        passed = p2_logit == 0.0
        if fail_closed and not passed:
            raise RescaleInvarianceError(
                f"Identity gauge transform produced nonzero logit drift: p2_logit={p2_logit:.3e}"
            )
        return {
            "passed": passed,
            "p2_logit": p2_logit,
            "num_blocks": len(resolved_graph.blocks),
        }

    def verify_model(
        self,
        model: nn.Module,
        model_inputs: Mapping[str, Any],
        *,
        model_id: str = "custom-model",
        scales: Mapping[int, float] | None = None,
        stack_path: str | None = None,
        block_indices: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Run all 3 defense layers + identity ``p2_logit == 0.0`` check and emit sealed receipt."""
        layer1 = audit_canonical_formula_suite()
        layer1_ok = all(
            row["typecheck_ok"] == row["expected_accept"] for row in layer1.values()
        )
        graph = map_residual_graph(
            model,
            model_inputs,
            stack_path=stack_path,
            block_indices=block_indices,
            tolerance=self.conservation_tol,
        )
        identity = self.verify_identity_transform(
            model, model_inputs, graph=graph, fail_closed=False
        )
        miswired_audit = audit_miswired_norm_rejection(model, model_inputs, graph)
        fuzz = fuzz_canonical_formulas_on_model(
            model,
            model_inputs,
            graph=graph,
            scales=scales,
            logit_tol=self.logit_tol,
            rel_tol=self.rel_tol,
            spearman_min=self.spearman_min,
        )
        # Drop runtime timing before hashing so receipts are bitwise reproducible across runs.
        fuzz_det = {k: v for k, v in fuzz.items() if k != "elapsed_ms"}

        passed = bool(
            layer1_ok
            and identity["passed"]
            and miswired_audit["miswired_hooks_rejected"] == miswired_audit["miswired_hooks_tested"]
            and fuzz_det["logit_preserved"]
            and fuzz_det["all_verdicts_match"]
        )
        receipt: dict[str, Any] = {
            "schema_version": GAUGE_SCHEMA_VERSION,
            "glassbrain_version": GAUGE_GLASSBRAIN_VERSION,
            "model_id": model_id,
            "model_class": graph.model_class,
            "stack_path": graph.stack_path,
            "norm_placement": graph.norm_placement,
            "num_blocks": len(graph.blocks),
            "max_conservation_residual": graph.max_conservation_residual,
            "identity_p2_logit": identity["p2_logit"],
            "layer1_typecheck": {
                "passed": layer1_ok,
                "accepted": sum(1 for r in layer1.values() if r["typecheck_ok"]),
                "rejected": sum(1 for r in layer1.values() if not r["typecheck_ok"]),
                "total": len(layer1),
            },
            "layer2_rescale_fuzz": fuzz_det,
            "layer3_miswired_audit": miswired_audit,
            "passed": passed,
        }
        receipt = round_canonical(receipt)
        receipt["canonical_sha256"] = canonical_gauge_sha256(receipt)
        return receipt


def verify_gauge_model(
    model_id: str = "builtin-demo",
    *,
    device: str = "cpu",
    seed: int = 42,
    dtype: str = "float64",
    logit_tol: float = DEFAULT_LOGIT_TOL,
    conservation_tol: float = DEFAULT_CONSERVATION_TOL,
) -> dict[str, Any]:
    """Run ``GaugeUnitVerifier.verify_model`` on ``builtin-demo`` or a HuggingFace CausalLM."""
    resolved_device = resolve_device(device)
    if model_id == "builtin-demo":
        model, suite = build_demo_model_and_suite(seed=seed, device=resolved_device)
        if dtype == "float64":
            model = model.double()
        inputs: dict[str, Any] = {"input_ids": suite["control_ids"][:4]}
    else:
        handle = load_hf_model_handle(model_id, device=resolved_device)
        model = handle.model
        if dtype == "float64":
            model = model.double()
        inputs = {"input_ids": handle.control_ids[:2]}
        if handle.control_mask is not None:
            inputs["attention_mask"] = handle.control_mask[:2]

    verifier = GaugeUnitVerifier(logit_tol=logit_tol, conservation_tol=conservation_tol)
    return verifier.verify_model(model, inputs, model_id=model_id)


def verify_gauge_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Offline verifier checking ``GaugeVerificationCertV1`` schema, bounds, and SHA-256."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["gauge receipt must be a JSON object"]
    required = (
        "schema_version",
        "glassbrain_version",
        "model_id",
        "model_class",
        "stack_path",
        "norm_placement",
        "num_blocks",
        "max_conservation_residual",
        "identity_p2_logit",
        "layer1_typecheck",
        "layer2_rescale_fuzz",
        "layer3_miswired_audit",
        "passed",
        "canonical_sha256",
    )
    for key in required:
        if key not in receipt:
            errors.append(f"missing required key: {key}")
    if errors:
        return False, errors
    if receipt["schema_version"] != GAUGE_SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {receipt['schema_version']!r}")
    if not isinstance(receipt["passed"], bool):
        errors.append("passed must be a boolean")
    if receipt["identity_p2_logit"] < 0.0:
        errors.append("identity_p2_logit must be >= 0")

    payload = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    try:
        raw_bytes = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if raw_bytes != canonical_json_bytes(payload):
            errors.append("gauge receipt contains non-canonical float/zero representation")
    except (TypeError, ValueError) as exc:
        errors.append(f"non-canonical gauge receipt payload: {exc}")

    try:
        expected_sha = canonical_gauge_sha256(receipt)
        if receipt["canonical_sha256"] != expected_sha:
            errors.append(
                f"canonical_sha256 mismatch: declared={receipt['canonical_sha256']!r} "
                f"expected={expected_sha!r}"
            )
    except (TypeError, ValueError) as exc:
        errors.append(f"failed to compute canonical_sha256: {exc}")
    return len(errors) == 0, errors

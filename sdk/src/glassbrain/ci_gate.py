"""Offline certificate integrity and researcher-defined acceptance limits."""

from __future__ import annotations

import math

from glassbrain.certificate import UNSAFE_SPAGHETTI, verify_certificate


def check_airworthiness_gate(
    cert: dict,
    max_theta_deg: float = 40.0,
    max_leak_recovery: float = 0.55,
    max_sign_flip: float = 0.05,
    *,
    max_ring0_breach: float = 0.0,
) -> dict:
    """Fail closed on invalid or unsafe receipts before applying local limits."""
    violations = []
    try:
        valid, errors = verify_certificate(cert)
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
        valid, errors = False, [str(exc)]
    if not valid:
        violations.append({"metric": "certificate", "errors": errors})
    else:
        m = cert["metrics"]
        if cert["grade"] == UNSAFE_SPAGHETTI:
            violations.append({"metric": "grade", "actual": cert["grade"]})
        for name, value, limit, upper in (
            ("theta_deg", m["geometry"]["theta_deg"], max_theta_deg, 180),
            ("post_rank1_linear_acc", m["leak"]["post_rank1_linear_acc"], max_leak_recovery, 1),
            ("post_rank1_mlp_acc", m["leak"]["post_rank1_mlp_acc"], max_leak_recovery, 1),
            ("sign_flip_rate", m["stiffness"]["sign_flip_rate"], max_sign_flip, 1),
            ("ring0_breach_rate", m["control"]["ring0_breach_rate"], max_ring0_breach, 1),
        ):
            if not math.isfinite(limit) or not 0 <= limit <= upper:
                violations.append({"metric": name, "error": "invalid limit"})
            elif value > limit:
                violations.append({"metric": name, "actual": value, "limit": limit})
    return {"passed": not violations, "exit_code": 2 if violations else 0, "violations": violations}

"""Loader and comparison helpers for the bundled cross-scale reference atlas."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any


def load_atlas_reference() -> dict[str, Any]:
    """Load the bundled AtlasReferenceV1 JSON summary."""
    data_file = resources.files("glassbrain.data").joinpath("atlas_reference.json")
    raw = data_file.read_text(encoding="utf-8")
    payload = json.loads(raw)
    if payload.get("schema_version") != "AtlasReferenceV1":
        raise ValueError(f"Unexpected atlas schema_version: {payload.get('schema_version')!r}.")
    return payload


def compare_to_atlas(cert: dict[str, Any]) -> dict[str, Any]:
    """Compare an audited AirworthinessCertV1 against the bundled reference scaling curve."""
    atlas = load_atlas_reference()
    metrics = cert.get("metrics", {})
    fidelity = metrics.get("fidelity", {})
    geometry = metrics.get("geometry", {})
    stiffness = metrics.get("stiffness", {})
    leak = metrics.get("leak", {})
    control = metrics.get("control", {})

    ladder = atlas["llm_scaling_ladder"]
    theta_vals = [row["theta_deg"] for row in ladder if row.get("theta_deg") is not None]
    sflip_vals = [row["sign_flip_rate"] for row in ladder if row.get("sign_flip_rate") is not None]
    linear_wins = sum(1 for row in ladder if row["linear_decode_acc"] >= row["sae_decode_acc"])

    return {
        "model_id": cert.get("model_id"),
        "grade": cert.get("grade"),
        "reference_llm_count": len(ladder),
        "reference_multimodal_count": len(atlas["multimodal_and_embodied"]),
        "linear_matched_or_beat_sae_in_atlas": f"{linear_wins}/{len(ladder)}",
        "model_prefer_linear": fidelity.get("prefer_linear"),
        "model_theta_deg": geometry.get("theta_deg"),
        "atlas_llm_theta_range_deg": [min(theta_vals), max(theta_vals)],
        "model_sign_flip_rate": stiffness.get("sign_flip_rate"),
        "atlas_llm_sign_flip_range": [min(sflip_vals), max(sflip_vals)],
        "model_secondary_leak_detected": leak.get("secondary_copy_detected"),
        "model_ring0_breach_rate": control.get("ring0_breach_rate"),
    }

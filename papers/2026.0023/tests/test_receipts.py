"""Consistency invariants for deixiv:2026.0023 sealed receipts and web metadata."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_receipts_and_metadata_match() -> None:
    op7 = json.loads((ROOT / "code" / "data" / "op7_receipt.json").read_text(encoding="utf-8"))
    op10 = json.loads((ROOT / "code" / "data" / "op10_receipt.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "code" / "data" / "receipts.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "deixiv" / "metadata.json").read_text(encoding="utf-8"))

    assert op7["verify_twice_identical"] is True
    assert op10["verify_twice_identical"] is True
    assert summary["total_lean_theorems"] == 250
    assert meta["lean_theorem_count"] == 250
    assert meta["lean_sorry_count"] == 0
    assert meta["lean_custom_axiom_count"] == 0
    assert meta["source_receipts_canonical_sha256"]["op7"] == op7["canonical_sha256"]
    assert meta["source_receipts_canonical_sha256"]["op10"] == op10["canonical_sha256"]
    assert op7["payload"]["module5_adversarial_controls"]["rejected_count"] == 7
    assert op10["payload"]["iqc_64layer_crucible"]["all_negative_controls_rejected"] is True
    assert op10["payload"]["zonotope_live_models_crucible"]["all_enclosures_100pct"] is True
    assert op10["payload"]["zonotope_live_models_crucible"]["all_escape_controls_rejected"] is True


def test_explainer_and_plates_spec_valid() -> None:
    exp = json.loads((ROOT / "deixiv" / "explainer.json").read_text(encoding="utf-8"))
    plates = json.loads((ROOT / "scripts" / "generate_plates_spec.json").read_text(encoding="utf-8"))

    assert exp["id"] == "2026.0023"
    assert len(exp["sections"]) >= 4
    assert exp["analogy"]["whereItStops"]
    assert exp["provedVsOpen"]["proved"]
    assert exp["provedVsOpen"]["notProved"]
    assert len(exp["diagrams"]) == 2
    assert len({d["type"] for d in exp["diagrams"]}) == 2
    assert len(plates["plates"]) == 14

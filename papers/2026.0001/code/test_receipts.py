"""Deterministic verification tests for deixiv:2026.0001 receipts and artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "code" / "data" / "receipts.json"
META = ROOT / "deixiv" / "metadata.json"
MACROS = ROOT / "paper" / "generated_macros.tex"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_receipts_match_metadata_and_invariants() -> None:
    r = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    m = json.loads(META.read_text(encoding="utf-8"))

    assert m["id"] == "deixiv:2026.0001"
    assert m["number"] == "2026.0001"
    assert m["receipts"][0]["sha256"] == sha256_file(RECEIPTS)

    p = r["primary_217"]
    assert len(p["clean_e20_flips"]) == 3
    for e in p["clean_e20_flips"]:
        assert e["expert"] == "L17:E20"
        assert e["p1_drift"] == 0.0 and e["p2_drift"] == 0.0
        assert e["control_flips"] == 0
        assert e["control_kl"] > 0.0

    # Negative control L17:E21 must hit 16/32 control flips on all 4 targets
    assert len(p["e21_negative_control"]) == 4
    for e in p["e21_negative_control"]:
        assert e["native_counts"] == [0, 0, 213]
        assert e["p1_drift"] == 0.0 and e["p2_drift"] == 0.0
        assert e["flip"] is False
        assert e["control_flips"] == 16

    # Bit-exact rollback across all 96 BF16 weight trials
    assert p["verification"]["weight_trials_total"] == 96
    assert p["verification"]["rollback_exact_zero_ulp"] == 96

    # Capitals frozen-chain sign flip preserved
    fact_chain = next(c for c in p["frozen_chains"] if c["domain"] == "fact")
    assert fact_chain["sign_flip"] is True
    assert round(fact_chain["predicted_drop"], 3) == 1.305
    assert round(fact_chain["actual_nonlinear_drop"], 3) == -0.695

    # Mission 218 router boundary preserved
    s8 = r["supporting_218"]
    assert s8["all_unspliced_exact"] is True
    assert s8["arms"]["clean"]["B_mean_pct"] == 100.0
    assert s8["arms"]["clean"]["A_mean_pct"] == s8["arms"]["base"]["A_mean_pct"]
    assert s8["arms"]["learned"]["collision_mean_pct"] > 9.0


def test_required_outputs_exist_and_nonempty() -> None:
    assert MACROS.exists() and MACROS.stat().st_size > 100
    for i in range(1, 5):
        pdf = ROOT / "paper" / "figures" / f"fig{i}.pdf"
        png = ROOT / "deixiv" / f"fig{i}.png"
        assert pdf.exists() and pdf.stat().st_size > 1000
        assert png.exists() and png.stat().st_size > 10000
    assert (ROOT / "deixiv" / "citation.bib").exists()

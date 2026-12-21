"""Integrity, receipt-parity, and schema tests for deixiv:2026.0025."""

from __future__ import annotations

import json
import re
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_ROOT.parents[1]


def test_receipts_and_lean_counts() -> None:
    data = json.loads((PAPER_ROOT / "code" / "data" / "receipts.json").read_text(encoding="utf-8"))
    sm = data["summary_metrics"]
    assert sm["lean_h21_public"] == 38
    assert sm["lean_h21_private"] == 1
    assert sm["lean_h23_public"] == 45
    assert sm["lean_h23_private"] == 0
    assert sm["lean_total_public"] == 83
    assert data["source_receipts"]["h2_1_verify_twice_identical"] is True
    assert data["source_receipts"]["h2_3_verify_twice_identical"] is True
    assert sm["h21_bound_violations"] == 0
    assert sm["h21_n_bound_checks"] == 1152


def test_upstream_canonical_sha256_parity() -> None:
    local = json.loads((PAPER_ROOT / "code" / "data" / "receipts.json").read_text(encoding="utf-8"))
    meta = json.loads((PAPER_ROOT / "deixiv" / "metadata.json").read_text(encoding="utf-8"))
    h1 = json.loads(
        (REPO_ROOT / "experiments" / "gb_h2_1_clt_faithfulness_qk_routing" / "receipts" / "h2_1_clt_qk_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    h3 = json.loads(
        (REPO_ROOT / "experiments" / "gb_h2_3_autointerp_faithfulness_splitting" / "receipts" / "h2_3_autointerp_splitting_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert local["source_receipts"]["h2_1_canonical_sha256"] == h1["canonical_sha256"]
    assert local["source_receipts"]["h2_3_canonical_sha256"] == h3["canonical_sha256"]
    assert meta["receipts_sha256"]["h2_1_canonical_sha256"] == h1["canonical_sha256"]
    assert meta["receipts_sha256"]["h2_3_canonical_sha256"] == h3["canonical_sha256"]


def test_explainer_and_plate_spec_counts() -> None:
    exp = json.loads((PAPER_ROOT / "deixiv" / "explainer.json").read_text(encoding="utf-8"))
    spec = json.loads((PAPER_ROOT / "scripts" / "generate_plates_spec.json").read_text(encoding="utf-8"))
    assert exp["paperId"] == "deixiv:2026.0025"
    assert len(exp["sections"]) == 6
    assert len(exp["diagrams"]) == 2
    assert {d["primitive"] for d in exp["diagrams"]} == {"StepFlow", "ComparisonGrid"}
    assert "whereItStops" in exp["analogy"] and exp["analogy"]["whereItStops"]
    assert len(exp["provedVsOpen"]["proved"]) >= 3
    assert len(exp["provedVsOpen"]["notProved"]) >= 3
    assert spec["plate_count"] == 14
    assert len(spec["plates"]) == 14
    assert sum(1 for p in spec["plates"] if p["theme"] == "dark") == 7
    assert sum(1 for p in spec["plates"] if p["theme"] == "light") == 7

    # Grade-8 readability sanity check across explainer prose
    prose = " ".join(p for s in exp["sections"] for p in s["paragraphs"])
    words = len(re.findall(r"[A-Za-z0-9]+", prose))
    assert 500 <= words <= 1150, f"Unexpected explainer word count: {words}"


def test_compiled_pdf_and_figures_present() -> None:
    assert (PAPER_ROOT / "paper" / "main.pdf").is_file()
    for i in range(1, 5):
        assert (PAPER_ROOT / "deixiv" / f"fig{i}.png").is_file()
    pdfs = list((PAPER_ROOT / "paper" / "figures").glob("fig*.pdf"))
    assert len(pdfs) == 4

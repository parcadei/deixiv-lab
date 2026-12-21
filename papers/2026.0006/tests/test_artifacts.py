"""Invariant tests for deixiv:2026.0006 single-source artifacts."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_receipts_transitive_pins_and_claims_aligned() -> None:
    receipts = json.loads((REPO_ROOT / "code/data/receipts.json").read_text(encoding="utf-8"))
    claims = yaml.safe_load((REPO_ROOT / "CLAIMS.yaml").read_text(encoding="utf-8"))
    assert receipts["paper_id"] == "deixiv:2026.0006"
    assert claims["paper_id"] == "deixiv:2026.0006"

    for key in ("boss1_226", "boss2_227", "boss3_228", "boss4_229"):
        assert receipts[key]["upstream_sha256"] == claims["source_experiments"][key]["receipt_sha256"]
        assert len(receipts[key]["verified_aux_sha256"]) >= 3

    allowed_tiers = {"proved", "certified", "numerical", "not_claimed"}
    tiers_present = set()
    for c in claims["claims"]:
        assert c["tier"] in allowed_tiers
        tiers_present.add(c["tier"])
        if c["tier"] == "not_claimed":
            assert "%" not in c["statement"] and "0.00186" not in c["statement"]
    assert tiers_present == allowed_tiers


def test_metadata_matches_receipts_status_and_pdf_pages() -> None:
    receipts = json.loads((REPO_ROOT / "code/data/receipts.json").read_text(encoding="utf-8"))
    claims = yaml.safe_load((REPO_ROOT / "CLAIMS.yaml").read_text(encoding="utf-8"))
    meta = json.loads((REPO_ROOT / "deixiv/metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == receipts["paper_id"]
    assert meta["status"] == claims["status"]
    assert meta["receipts"][0]["sha256"] == _sha256(REPO_ROOT / "code/data/receipts.json")

    pdf_path = REPO_ROOT / "paper/main.pdf"
    assert pdf_path.exists()
    info = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True).stdout
    m_pages = re.search(r"^Pages:\s+(\d+)", info, flags=re.M)
    assert m_pages and int(m_pages.group(1)) == meta["pages"]

    m = meta["metrics"]
    assert m["d3AlignedAuroc"] == round(receipts["boss1_226"]["regimes"][2]["auc"][2], 3)
    assert m["e4SingleCleanPct"] == 52.8125
    assert m["e6SingleCleanPct"] == 53.125
    assert m["e6Seq8CleanPct"] == 0.0
    assert m["e7cSeq8CleanPct"] == 100.0
    assert m["c5WrongSignPct"] == round(receipts["boss3_228"]["single_pooled"]["flip"][4], 3)
    assert m["c1WrongSignPct"] == round(receipts["boss3_228"]["single_pooled"]["flip"][0], 2)
    assert m["g4DeltaOodPp"] == round(receipts["boss4_229"]["g4_minus_g0_exact"]["OOD_pp"], 2)
    assert m["g4ZeroCollateralEdits"] == "0/245"


def test_all_vector_figures_and_pngs_exist() -> None:
    for name in (
        "fig1_decompiler",
        "fig2_sequential_edits",
        "fig3_circuit_calculus",
        "fig4_glass_brain",
    ):
        pdf = REPO_ROOT / f"paper/figures/{name}.pdf"
        assert pdf.exists() and pdf.stat().st_size > 1000
    for i in range(1, 5):
        png = REPO_ROOT / f"deixiv/fig{i}.png"
        assert png.exists() and png.stat().st_size > 5000
    assert (REPO_ROOT / "paper/generated_macros.tex").exists()
    assert (REPO_ROOT / "deixiv/citation.bib").exists()


def test_sequential_drop_and_exact_rationals() -> None:
    rec = json.loads((REPO_ROOT / "code/data/receipts.json").read_text(encoding="utf-8"))
    seq = rec["boss2_227"]["sequential_loop"]
    assert len(seq["E6@128"]) == 8
    assert len(seq["E4@16"]) == 8
    assert len(seq["E7C@32"]) == 8
    assert seq["E6@128"][-1]["clean"] == 0.0
    assert seq["E4@16"][-1]["clean"] == 0.0
    assert all(r["clean"] == 100.0 for r in seq["E7C@32"])
    assert seq["E6@128"][-1]["other"] == 31.874999999999996
    assert seq["E4@16"][-1]["other"] == 10.9375

    adv = rec["boss4_229"]["g4_minus_g0_exact"]
    assert adv["ID_frac"] == "223193380767591/70368744177664"
    assert adv["OOD_frac"] == "14762626528853681/351843720888320"


def test_glass_brain_honest_boundaries() -> None:
    b4 = json.loads((REPO_ROOT / "code/data/receipts.json").read_text(encoding="utf-8"))["boss4_229"]
    assert b4["max_cayley_frobenius_error"] < 9.26e-7
    assert b4["means"]["G4"]["theta"] > 65.0
    assert b4["means"]["G5a"]["flip"] < b4["means"]["G4"]["flip"]
    assert b4["means"]["G5o"]["ID"] < b4["means"]["G0"]["ID"]
    assert b4["g4_zero_collateral_edits"] == {"clean": 0, "total": 245}

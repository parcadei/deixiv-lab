"""Invariant and consistency tests for deixiv:2026.0002 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "code" / "data" / "receipts.json"
META = ROOT / "deixiv" / "metadata.json"
MACROS = ROOT / "paper" / "generated_macros.tex"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_receipts_and_algebraic_counterexample() -> None:
    r = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    assert r["paper_id"] == "deixiv:2026.0002"
    ap = r["algebraic_proof"]
    assert ap["diagonal_commutator"] == 0
    assert ap["witness_AB"] == 0.25
    assert ap["witness_BA"] == 1.0
    assert ap["gate_diff"] == 0.05


def test_mission_219_headline_invariants() -> None:
    r = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    m = r["mission_219"]
    assert m["parameters"] == 4_205_751_296
    assert m["n_gdn"] == 24 and m["n_fa"] == 8
    assert m["selected_pairs"] == 48 and m["distinct_prompts"] == 92
    assert m["remote_sha256_mismatches"] == 0
    assert m["cleanup_matches"] == 0
    assert m["dogs_stop_line"] == 0
    assert m["cap"]["passed"] is True
    assert m["cap"]["worst_error"] < m["cap"]["tolerance"]
    assert m["reversible_witness"]["xor"] == 0 and m["reversible_witness"]["rejected"] == 1024

    s2 = m["stage2_table"]
    assert s2["A"]["best_gdn_rec_pct"] == 19.48
    assert s2["A"]["best_fa_rec_pct"] == 19.56
    assert s2["C"]["best_gdn_rec_pct"] == 1.24
    assert s2["C"]["best_fa_rec_pct"] == 25.39

    top8 = m["stage3_top8_blocks"]
    assert len(top8) == 8
    assert sum(1 for b in top8 if b["kind"] == "FA") == 4
    assert sum(1 for b in top8 if b["kind"] == "GDN") == 4

    c_both_25 = next(c for c in m["stage3_curves"] if c["unit"] == "blocks" and c["group"] == "both" and c["percent"] == 25)
    assert c_both_25["ki_pct"] == 94.90
    assert c_both_25["ko_pct"] == 96.40

    for row in m["stage4_rows"]:
        assert row["decode_correct"] == 64
        assert row["target_flips"] == 0

    for row in m["stage5_rows"]:
        assert row["h_probe_correct"] == 48
        assert row["s_probe_correct"] == 48


def test_metadata_matches_receipts_and_figures_exist() -> None:
    meta = json.loads(META.read_text(encoding="utf-8"))
    assert meta["id"] == "deixiv:2026.0002"
    assert meta["receipts"]
    rec_entry = next(x for x in meta["receipts"] if x["file"] == "code/data/receipts.json")
    assert rec_entry["sha256"] == sha256(RECEIPTS)
    for fig in meta["figures"]:
        fid = fig["id"]
        assert (ROOT / "paper" / "figures" / f"{fid}.pdf").is_file()
        assert (ROOT / "deixiv" / f"{fid}.png").is_file()
    assert MACROS.is_file() and "\\newcommand{\\ABestGdnRec}{19.48}" in MACROS.read_text(encoding="utf-8")


def test_manuscript_hardcoded_table_cells_match_receipts() -> None:
    """Guard against silent drift between receipts.json and main.tex table literals."""
    r = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    # Every Stage 3 KI/KO cell appearing as literal text in Table 2
    for c in r["mission_219"]["stage3_curves"]:
        if (c["unit"], c["group"], c["percent"]) in {
            ("blocks", "both", 25),
            ("heads", "both", 1),
            ("heads", "both", 5),
            ("heads", "both", 10),
            ("heads", "both", 25),
        }:
            continue
        assert f"{c['ki_pct']:.2f}" in tex, f"Missing KI {c['ki_pct']:.2f} for {c}"
        assert f"{c['ko_pct']:.2f}" in tex, f"Missing KO {c['ko_pct']:.2f} for {c}"
    # Every Stage 4 control KL literal (except GDN 30 which uses macros)
    for row in r["mission_219"]["stage4_rows"]:
        if row["site"] != 30:
            assert f"{row['control_kl_nats']:.6f}" in tex
        if row["method"] == "sae":
            assert f"{row['test_mse']:.4f}" in tex
    # Stage 1 sample counts match prose
    for fam in ["A", "B", "C"]:
        assert r["mission_219"]["stage1_stats"][fam]["n_lag1"] == 16
        assert r["mission_219"]["stage1_stats"][fam]["n_lag96"] == 4


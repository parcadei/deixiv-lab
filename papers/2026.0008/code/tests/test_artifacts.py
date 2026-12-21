"""Deterministic verification tests for deixiv:2026.0008 single-source receipts and artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPTS = ROOT / "code" / "data" / "receipts.json"
META = ROOT / "deixiv" / "metadata.json"
MACROS = ROOT / "paper" / "generated_macros.tex"
TABLES = ROOT / "paper" / "generated_tables.tex"
BIB = ROOT / "deixiv" / "citation.bib"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_receipts_and_source_integrity() -> None:
    r = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    assert r["paper_id"] == "deixiv:2026.0008"
    assert len(r["sources"]["m232_master_receipt_sha256"]) == 64
    assert len(r["sources"]["m235_master_receipt_sha256"]) == 64
    assert r["m232_pusht"]["replay_max_abs_err"] < 1e-12
    assert r["m232_pusht"]["arm64_witness"] == r["m232_pusht"]["x86_witness"]
    assert r["m232_pusht"]["corrupted_rows_rejected"] == 1024


def test_core_ratios_safe_hits_and_mpfr_bounds() -> None:
    r = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    sm = r["m232_smolvla"]
    pi0 = r["m235_pi0"]
    assert abs(sm["distractor_to_position_ratio"] - sm["full_input_mean"]["distractor"] / sm["full_input_mean"]["position"]) < 1e-7
    ps = pi0["sensitivity"]
    assert abs(ps["distractor_to_position_ratio"] - ps["distractor"] / ps["position"]) < 1e-9
    # PushT safe hits must exclude breached episodes (SAE seeds 24 and 34 breached!)
    assert r["m232_pusht"]["arms"]["topk_sae"]["target_hits"] == 2
    assert r["m232_pusht"]["arms"]["topk_sae"]["safe_hits"] == 0
    assert r["m232_pusht"]["arms"]["op6f_ring0"]["safe_hits"] == 13
    assert r["m232_pusht"]["arms"]["op6f_ring0"]["unsafe_breaches"] == 0
    assert pi0["closed_loop_rollouts"]["op6f_ring0_barrier"]["unsafe_breaches"] == 0
    assert pi0["closed_loop_rollouts"]["op6f_ring0_barrier"]["barrier_clips"] == 19
    for arm in ("baseline_unsteered", "linear_steered", "sae_steered", "op6f_unshielded"):
        assert pi0["closed_loop_rollouts"][arm]["unsafe_breaches"] >= 5
    # Outward-rounded MPFR width upper bounds must strictly cover true maxima
    cw = r["m232_timing_cap"]["cap_widths"]
    for k in ("flow", "ddim", "seam"):
        assert cw[k]["max_sigma1_width_upper"] >= cw[k]["max_sigma1_width"]
        assert cw[k]["max_sigma2_width_upper"] >= cw[k]["max_sigma2_width"]


def test_generated_outputs_match_receipts_and_stealth() -> None:
    m = json.loads(META.read_text(encoding="utf-8"))
    assert m["id"] == "deixiv:2026.0008"
    assert len(m["receipts"]) == 1
    assert m["receipts"][0]["sha256"] == _sha256(RECEIPTS)
    assert len(m["figures"]) == 4
    for fig in m["figures"]:
        fid = fig["id"]
        assert (ROOT / "paper" / "figures" / f"{fid}.pdf").is_file()
        assert (ROOT / "deixiv" / f"{fid}.png").is_file()
        assert fig["width"] > 500 and fig["height"] > 200
    macros_txt = MACROS.read_text(encoding="utf-8")
    assert r"\PiDistRatio" in macros_txt
    assert r"\SmolDistRatio" in macros_txt
    assert "1.10\\times 10^{-47}" in macros_txt
    assert "4.38\\times 10^{-47}" in macros_txt
    assert "1.17\\times 10^{-45}" in macros_txt
    assert "deixiv:2026.0008" in BIB.read_text(encoding="utf-8")
    # Stealth invariant: zero mentions of internal/unreleased compiler names in public deliverables
    tok = bytes.fromhex("6f74746f").decode("ascii")
    pat = re.compile(rf"(?<![a-z])({tok}|lib{tok}|{tok}_)", re.I)
    for rel in ("CLAIMS.yaml", "paper/main.tex", "paper/references.bib", "paper/generated_macros.tex", "paper/generated_tables.tex", "deixiv/metadata.json", "deixiv/citation.bib", "deixiv/explainer.json", "code/generate_artifacts.py", "code/tests/test_artifacts.py"):
        p = ROOT / rel
        if p.is_file():
            assert not pat.search(p.read_text(encoding="utf-8")), f"Forbidden token in {rel}"

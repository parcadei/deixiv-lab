"""Automated integrity, receipt provenance, readability, and stealth tests for deixiv:2026.0020."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "code" / "data"
PAPER_DIR = ROOT / "paper"
DEIXIV_DIR = ROOT / "deixiv"

FORBIDDEN_SHA256 = {
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
    "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68",
    "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
    "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
    "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
    "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a",
    "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
    "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
    "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
    "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
    "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
}


def _sha256_text(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def test_required_files_and_figures_exist() -> None:
    expected = [
        ROOT / "CLAIMS.yaml",
        ROOT / "Makefile",
        PAPER_DIR / "main.tex",
        PAPER_DIR / "main.pdf",
        PAPER_DIR / "generated_macros.tex",
        PAPER_DIR / "references.bib",
        DEIXIV_DIR / "metadata.json",
        DEIXIV_DIR / "citation.bib",
        DEIXIV_DIR / "explainer.json",
        ROOT / "scripts" / "generate_plates_spec.json",
    ]
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty: {path}"
    assert len(list((PAPER_DIR / "figures").glob("fig*.pdf"))) == 5
    assert len(list(DEIXIV_DIR.glob("fig*.png"))) == 5


def test_receipt_provenance_and_metadata_match() -> None:
    meta = json.loads((DEIXIV_DIR / "metadata.json").read_text(encoding="utf-8"))
    op6b = json.loads((DATA_DIR / "op6b_receipt.json").read_text(encoding="utf-8"))
    gauge = json.loads((DATA_DIR / "gauge_receipt.json").read_text(encoding="utf-8"))
    master = json.loads((DATA_DIR / "frontier_master_receipt.json").read_text(encoding="utf-8"))
    cs = json.loads((DATA_DIR / "cross_scale_receipt.json").read_text(encoding="utf-8"))
    glm = json.loads((DATA_DIR / "glm_status_receipt.json").read_text(encoding="utf-8"))
    mp = json.loads((DATA_DIR / "mixed_precision_receipt.json").read_text(encoding="utf-8"))

    src = meta["source_receipts_canonical_sha256"]
    assert src["op6b_activation_fragility"] == op6b["canonical_sha256"]
    assert src["gauge_unit_verifier"] == gauge["canonical_sha256"]
    assert src["frontier_live_h200_master"] == master["canonical_sha256"]
    assert src["cross_scale_synthesis"] == cs["canonical_sha256"]
    assert src["glm_5_3_flash_status"] == glm["canonical_sha256"]
    assert src["mixed_precision_cross_validation"] == mp["upstream_canonical_sha256"]
    assert meta["lean_theorem_count"] == 135
    assert meta["lean_sorry_count"] == 0
    assert meta["lean_custom_axiom_count"] == 0


def test_regression_invariants_from_referee_audit() -> None:
    op6b = json.loads((DATA_DIR / "op6b_receipt.json").read_text(encoding="utf-8"))
    cs = json.loads((DATA_DIR / "cross_scale_receipt.json").read_text(encoding="utf-8"))
    mp = json.loads((DATA_DIR / "mixed_precision_receipt.json").read_text(encoding="utf-8"))
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")

    wc = op6b["runtime_telemetry"]["run1"]["crucible_wallclock"]["aggregate_wallclock_sec"]
    assert abs(wc["tier1_plus_tier2_sec"] - 3.5891) < 1e-4
    assert r"\OpSixBCombinedSec{}" in tex

    t2 = op6b["op6b_crucible"]["evaluations"]["loao_model_log_kl_rank1"]["tiers"]["Tier2_CalibSens2"]
    assert t2["feature_names"] == ["downstream_sens", "coupled_product"]

    frontier_rows = [r for r in cs["synthesis"]["model_ledger"] if r["cohort"] != "op6b_local_under_1b"]
    assert len(frontier_rows) == 9
    assert all(r["sampled_layers_live_edit"] == 14 for r in frontier_rows)

    assert "0 custom ax." in tex
    assert "0 axioms" not in tex

    for mv in mp["models"]:
        rev_blk = mv["regimes"]["signed_rht"]["block"]["budgets"]["bpw_3.00_bits234"]["methods"]["reverse_op6b_negctrl"]
        assert rev_blk["bit_hist"]["2"] == 0 and rev_blk["bit_hist"]["4"] == 0


def test_explainer_schema_readability_and_plates() -> None:
    exp = json.loads((DEIXIV_DIR / "explainer.json").read_text(encoding="utf-8"))
    spec = json.loads((ROOT / "scripts" / "generate_plates_spec.json").read_text(encoding="utf-8"))

    assert exp["id"] == "2026.0020"
    assert exp["analogy"]["whereItStops"]
    assert len(exp["provedVsOpen"]["proved"]) >= 4
    assert len(exp["provedVsOpen"]["notProved"]) >= 4
    assert len(exp["diagrams"]) == 2
    assert {d["type"] for d in exp["diagrams"]} == {"ComparisonGrid", "ScaleBar"}
    assert len(exp["sections"]) == 6
    assert spec["plate_count"] == 14
    assert len(spec["plates"]) == 14

    all_prose = " ".join(
        [exp["analogy"]["setup"], exp["analogy"]["whereItStops"]]
        + [s["body"] for s in exp["sections"]]
    )
    assert "$" not in all_prose and "\\" not in all_prose
    words = re.findall(r"[A-Za-z0-9'-]+", all_prose)
    sentences = [s for s in re.split(r"[.!?]+", all_prose) if s.strip()]
    syllables = sum(_count_syllables(w) for w in words)
    fk_grade = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
    assert 600 <= len(words) <= 1050, f"Unexpected word count: {len(words)}"
    assert fk_grade <= 10.2, f"Flesch-Kincaid grade too high: {fk_grade:.2f}"


def test_macros_match_receipts() -> None:
    macros = (PAPER_DIR / "generated_macros.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\TotalLeanThms}{135}" in macros
    assert r"\newcommand{\OpSixBCombinedSec}{3.59}" in macros
    assert r"\newcommand{\GaugeHooksRejected}{744/744}" in macros
    assert r"\newcommand{\GaugeValidPassed}{40/40}" in macros
    assert r"\newcommand{\GaugeBrokenCaught}{32/32}" in macros
    assert r"\newcommand{\QuantWinsAll}{31/32}" in macros
    assert r"\newcommand{\QuantWinsThreeFour}{23/24}" in macros


def test_zero_stealth_leaks_hashed() -> None:
    exts = {".json", ".tex", ".bib", ".yaml", ".yml", ".py", ".md", ".txt"}
    token_re = re.compile(r"[a-z0-9_/-]+")
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in exts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for raw_tok in set(token_re.findall(text)):
            if _sha256_text(raw_tok) in FORBIDDEN_SHA256:
                raise AssertionError(f"Stealth token match in {path.relative_to(ROOT)}")
            for part in re.split(r"[-_/]", raw_tok):
                if part and _sha256_text(part) in FORBIDDEN_SHA256:
                    raise AssertionError(f"Stealth sub-token match in {path.relative_to(ROOT)}")

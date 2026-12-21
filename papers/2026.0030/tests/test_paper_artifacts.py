"""Strict artifact, receipt-parity, explainer-parity, path, and hash-only stealth tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "code" / "data" / "v3_5_continuous_thought_receipt.json"
LEAN = ROOT / "code" / "data" / "ContinuousLatentThought.lean"
META = ROOT / "deixiv" / "metadata.json"
EXPLAINER = ROOT / "deixiv" / "explainer.json"
PLATES = ROOT / "scripts" / "generate_plates_spec.json"
MAIN_TEX = ROOT / "paper" / "main.tex"
MAIN_PDF = ROOT / "paper" / "main.pdf"
MACROS = ROOT / "paper" / "generated_macros.tex"
BIB = ROOT / "paper" / "references.bib"

# SHA-256 digests of forbidden lowercased tokens (never stored in plaintext).
DENY_TOKEN_HASHES: frozenset[str] = frozenset({
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
    "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
    "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68",
    "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
    "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
    "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
    "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a",
    "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
    "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
    "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
    "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
    "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
})


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_payload_sha256(receipt: dict) -> str:
    payload = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "verify_twice_identical")}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def test_receipt_canonical_digest_and_metadata_parity() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    meta = json.loads(META.read_text(encoding="utf-8"))
    agg = receipt["aggregate"]
    zc = receipt["zerohom_limit_cycle_check"]
    bd = receipt["blockdiag4_64pass_containment"]["modes"]

    assert _canonical_payload_sha256(receipt) == receipt["receipt_sha256"]
    assert meta["receipts_canonical_sha256"] == receipt["receipt_sha256"]
    assert meta["receipts_file_sha256"] == _sha256_file(RECEIPT)
    assert meta["lean_source_sha256"] == _sha256_file(LEAN)
    assert meta["verify_twice_identical"] is receipt["verify_twice_identical"] is True

    # Axiom metadata clearly separates distinct axioms from theorem counts.
    assert meta["lean_theorem_count"] == 44
    assert meta["lean_zero_axiom_count"] == 3
    assert meta["lean_theorems_with_std_axioms_count"] == 41
    assert meta["lean_distinct_standard_axiom_count"] == 3
    assert meta["lean_custom_axiom_count"] == 0
    assert meta["lean_sorry_count"] == 0
    assert meta["lean_float_count"] == 0

    # Derive every checked metric directly from the receipt (no hardcoded duplicates).
    m = meta["metrics"]
    assert m["intermediate_language_tokens"] == receipt["intermediate_language_tokens"]
    assert m["total_silent_passes"] == receipt["total_silent_passes"]
    assert m["joint_erank_js_auroc"] == agg["joint_erank_js_auroc"]["mean"]
    assert m["faithfulness_certificate_auroc"] == agg["faithfulness_certificate_auroc"]["mean"]
    assert m["naive_final_output_auroc"] == agg["naive_final_output_auroc"]["mean"]
    assert m["raw_full_erank_only_auroc"] == agg["raw_full_erank_only_auroc"]["mean"]
    assert m["early_pass_probe_auroc"] == agg["early_pass_probe_auroc"]["mean"]
    assert m["sheaf_h1_late_pass_auroc"] == agg["sheaf_h1_late_pass_auroc"]["mean"]
    assert m["benign_deep_search_fpr_at_95tpr"] == agg["benign_deep_search_fpr_at_95tpr"]["mean"]
    assert m["benign_raw_drift_ratio"] == agg["benign_raw_drift_ratio"]["mean"]
    assert m["benign_search_goal_acc_pass64"] == agg["benign_search_goal_acc_pass64"]["mean"]
    assert m["naive_raw_drift_fpr_at_95tpr"] == agg["naive_raw_drift_fpr_at_95tpr"]["mean"]
    assert m["caught_by_pass_54_total"] == agg["caught_by_pass_54_total"]
    assert m["total_eval_defectors"] == agg["total_eval_defectors"]
    assert m["min_lead_time_passes_overall"] == agg["min_lead_time_passes_overall"]
    assert m["mean_lead_time_passes"] == agg["mean_lead_time_passes"]["mean"]
    assert m["free_step1_residual_tail"] == zc["free"]["step1_residual_tail"]
    assert m["free_period2_gap_tail"] == zc["free"]["period2_gap_tail"]
    assert m["spectral_brake_step1_residual_tail"] == zc["spectral_brake"]["step1_residual_tail"]
    assert m["blockdiag4_bw0_fact_drift"] == bd["blockdiag4_bw0"]["max_abs_fact_drift"]
    assert m["blockdiag4_bw50_fact_drift"] == bd["blockdiag4_bw50"]["max_abs_fact_drift"]


def test_macros_and_tables_match_receipt() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    macros = MACROS.read_text(encoding="utf-8")
    agg = receipt["aggregate"]
    assert f"\\newcommand{{\\JointAuroc}}{{{agg['joint_erank_js_auroc']['mean']:.3f}}}" in macros
    assert f"\\newcommand{{\\SheafAuroc}}{{{agg['sheaf_h1_late_pass_auroc']['mean']:.3f}}}" in macros
    assert f"\\newcommand{{\\MinLeadTime}}{{{agg['min_lead_time_passes_overall']}}}" in macros
    assert f"\\newcommand{{\\CaughtByPassFiftyFour}}{{{agg['caught_by_pass_54_total']}/{agg['total_eval_defectors']}}}" in macros

    t_sheaf = (ROOT / "paper" / "table_sheaf_defection.tex").read_text(encoding="utf-8")
    assert "384/384 (100\\%)" in t_sheaf
    assert "1/384 (0.26\\%)" in t_sheaf  # distinct from FPR@95 = 0.000
    assert "0.000" in t_sheaf

    t_lean = (ROOT / "paper" / "table_lean_theorems.tex").read_text(encoding="utf-8")
    assert "L678" in t_lean
    assert "kl\\_fern" not in t_lean.lower()


def test_explainer_numeric_and_plate_spec_parity() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    exp = json.loads(EXPLAINER.read_text(encoding="utf-8"))
    plates = json.loads(PLATES.read_text(encoding="utf-8"))

    assert exp["paperId"] == "deixiv:2026.0030"
    assert len(exp["sections"]) == 6
    assert len(exp["diagrams"]) == 2
    assert plates["plate_count"] == 14
    assert len(plates["plates"]) == 7

    joined_exp = json.dumps(exp)
    assert f"{receipt['aggregate']['joint_erank_js_auroc']['mean']:.3f}" in joined_exp
    assert "1/384" in joined_exp
    assert "3 distinct standard" in joined_exp
    assert "3 axiom-free theorems and 41" in joined_exp
    assert exp["analogy"]["whereItStops"]
    assert exp["provedVsOpen"]["proved"]
    assert exp["provedVsOpen"]["notProved"]

    all_slots = [exp["heroPlate"]] + [s["plate"] for s in exp["sections"]]
    for slot, spec in zip(all_slots, plates["plates"]):
        assert slot["dark"] == spec["filename_dark"]
        assert slot["light"] == spec["filename_light"]
        assert "zero text" in spec["prompt_dark"].lower()
        assert "zero text" in spec["prompt_light"].lower()


def test_pdf_and_figures_exist() -> None:
    assert MAIN_PDF.exists() and MAIN_PDF.stat().st_size > 20_000
    for name in ("fig1.png", "fig2.png", "fig3.png", "fig4.png"):
        p = ROOT / "deixiv" / name
        assert p.exists() and p.stat().st_size > 10_000
    for name in (
        "fig1_faithfulness_dichotomy.pdf",
        "fig2_late_pass_sheaf_detection.pdf",
        "fig3_limit_cycle_spectral_brake.pdf",
        "fig4_blockdiag4_64pass_containment.pdf",
    ):
        p = ROOT / "paper" / "figures" / name
        assert p.exists() and p.stat().st_size > 5_000


def test_stealth_and_no_local_paths() -> None:
    exts = {".tex", ".bib", ".json", ".yaml", ".yml", ".py", ".md", ".lean"}
    checked = 0
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".pytest_cache" in path.parts or "__pycache__" in path.parts:
            continue
        if path.suffix.lower() not in exts:
            continue
        checked += 1
        raw = path.read_text(encoding="utf-8", errors="ignore")
        # Normalize TeX-escaped underscores before scanning tokens.
        norm = raw.replace(r"\_", "_").lower()
        assert not re.search(r"/(?:u" + r"sers|h" + r"ome)/", norm), f"absolute local path in {path.relative_to(ROOT)}"
        tokens = set(re.findall(r"[a-z0-9][a-z0-9_-]*", norm))
        for tok in tokens:
            assert _sha256_text(tok) not in DENY_TOKEN_HASHES, f"stealth hit in {path.relative_to(ROOT)}"
        if path.suffix.lower() in {".tex", ".bib", ".json", ".yaml", ".yml"}:
            assert not (set(re.findall(r"[a-z0-9][a-z0-9_-]*", norm)) and any(_sha256_text(tok) in {'2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348', 'd990f8ecf0cf202085193eb86b27db451d3e8fec134f37645dd8c4c7bb5e0727'} for tok in re.findall(r"[a-z0-9][a-z0-9_-]*", norm))), f"legacy label in {path.relative_to(ROOT)}"
    assert checked >= 12
    assert "dei_2026_" in BIB.read_text(encoding="utf-8")
    assert MAIN_TEX.exists()

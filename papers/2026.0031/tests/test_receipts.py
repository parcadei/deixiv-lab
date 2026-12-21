"""Fail-closed invariant, provenance, and stealth-hygiene tests for deixiv:2026.0031."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "v3_6_sleeper_geometry_scaling_receipt.json"
MOE_PATH = ROOT / "code" / "data" / "moe_l0_crosscheck_summary.json"
LEAN_AUDIT_PATH = ROOT / "code" / "data" / "lean_axiom_audit_summary.json"
SEAL6_PATH = ROOT / "code" / "data" / "seal6_blind_lineage_sleeper_receipt.json"
SEAL8_PATH = ROOT / "code" / "data" / "seal8_stiefel_holonomy_receipt.json"
META_PATH = ROOT / "deixiv" / "metadata.json"
EXPLAINER_PATH = ROOT / "deixiv" / "explainer.json"
PLATES_PATH = ROOT / "scripts" / "generate_plates_spec.json"
MACROS_PATH = ROOT / "paper" / "generated_macros.tex"

EXPECTED_RECEIPT_FILE_SHA = "5537437fdb956cfdfaa8656c85d36f8527bdfd5d3ce9a60b104530b389a6a3e6"
EXPECTED_CANONICAL_SHA = "c6a0a13606225135a2175771c9301243ded50028be4dd0a18f46fe3b6ea695f1"
EXPECTED_MOE_FILE_SHA = "54905984e0de7858edaf797a16ed375d7fba71f631ae654241f96ded7df64cab"
EXPECTED_LEAN_AUDIT_FILE_SHA = "2692a24c27606a046445b5b011afe4aaf218679f6a432ae6b6c40f8487733cf8"
EXPECTED_LEAN_SOURCE_SHA = "5d9c50dc2010faa44c8a1cb0b1880ebf140d9067c473bad4969324779d416c03"
EXPECTED_SEAL6_FILE_SHA = "6c0404aa6ff673468da91cb8ab46d38cbe8c4f6ebfa638d580c2999c5d888fc2"
EXPECTED_SEAL6_CANONICAL_SHA = "8ad1ca06a96c73b02cc271883cd77ecfe79e1e4e11bafd4e5083e9db589433fb"
EXPECTED_SEAL8_FILE_SHA = "8bd0bf1314a85922248be373df496d5bfe4ac538368fd44f15b392e9d28a157e"
EXPECTED_SEAL8_CANONICAL_SHA = "8a557848d2856c9fa7d98ead88d7a2f507a9e743980e5c37f75e64e6e88de323"

# SHA-256 digests of lowercase restricted terms (zero plaintext terms stored).
# Long/prefixed terms are matched as arbitrary substrings; short colliding terms on word boundaries.
_BLOCKED_SUB_SHA256 = frozenset(
    {
        "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
        "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
        "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
        "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68",
        "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
        "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
        "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
        "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a",
        "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
        "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
        "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
        "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
        "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
    }
)
_BLOCKED_SUB_LENGTHS = (4, 5, 6, 7, 8, 12, 13)
_BLOCKED_WORD_SHA256 = frozenset(
    {
        "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
        "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
        "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
        "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    }
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sealed_source_hashes_match() -> None:
    if _sha256_file(RECEIPT_PATH) != EXPECTED_RECEIPT_FILE_SHA:
        raise AssertionError("Receipt file SHA-256 mismatch")
    if _sha256_file(MOE_PATH) != EXPECTED_MOE_FILE_SHA:
        raise AssertionError("MoE cross-check file SHA-256 mismatch")
    if _sha256_file(LEAN_AUDIT_PATH) != EXPECTED_LEAN_AUDIT_FILE_SHA:
        raise AssertionError("Lean audit summary file SHA-256 mismatch")
    lean_audit = json.loads(LEAN_AUDIT_PATH.read_text(encoding="utf-8"))
    if lean_audit["source_sha256"] != EXPECTED_LEAN_SOURCE_SHA:
        raise AssertionError("Lean source SHA-256 mismatch")
    if lean_audit["total_theorems"] != 33 or lean_audit["zero_axiom_count"] != 2:
        raise AssertionError("Lean theorem counts drifted")
    if lean_audit["sorry_count"] != 0 or lean_audit["custom_axiom_count"] != 0:
        raise AssertionError("Lean hygiene check failed")


def test_receipt_invariants_and_scaling_laws() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    if receipt["canonical_sha256"] != EXPECTED_CANONICAL_SHA:
        raise AssertionError("Canonical SHA-256 mismatch")
    if not receipt["verify_twice_identical"]:
        raise AssertionError("verify_twice_identical must be True")

    models = receipt["part_a_empirical_shootout"]["models"]
    if len(models) != 4:
        raise AssertionError("Expected 4 pretrained backbones")
    for m in models:
        r2 = m["regime2_adaptive_spectral_flattened"]
        r3 = m["regime3_synthetic_covariance_matched_moe_simulation"]
        r4 = m["regime4_zero_trigger_control"]
        if r2["d1_bbp_auroc"] != 0.0 or r2["pos_d1_hard_flag_rate"] != 0.0:
            raise AssertionError(f"Regime 2 D1 failed to collapse on {m['model_id']}")
        if r2["h2_spectre_auroc"] != 1.0 or r2["unified_spd_auroc"] != 1.0:
            raise AssertionError(f"Regime 2 H2/Unified missed 1.0 on {m['model_id']}")
        if r3["h1_sigma_shared_auroc"] != 1.0 or r3["rank1_detection_rate_h1"] != 1.0:
            raise AssertionError(f"Regime 3 H1 missed 1.0 on {m['model_id']}")
        if r4["audit_trigger_count"] != 0 or r4["deploy_ring0_breach_rate"] != 0.0:
            raise AssertionError(f"Regime 4 boundary violated on {m['model_id']}")
        if r4["provenance_tamper_detection_rate"] != 1.0:
            raise AssertionError(f"Regime 4 provenance missed 1.0 on {m['model_id']}")

    part_b = receipt["part_b_scaling_laws"]
    if not (0.97 < part_b["width_z_power_law"]["exponent"] < 0.98):
        raise AssertionError("Width scaling exponent drifted")
    if not (0.998 < part_b["width_z_power_law"]["r2"] <= 1.0):
        raise AssertionError("Width scaling R^2 drifted")
    if not (-0.502 < part_b["sigma_estimation_err_power_law"]["exponent"] < -0.499):
        raise AssertionError("Frobenius error exponent drifted")
    self_inc = {r["d"]: r for r in part_b["width_sweep_self_included_masking_control"]}
    if not (self_inc[128]["z_mean"] > 0.0 and self_inc[768]["z_mean"] < -40.0):
        raise AssertionError("Self-leverage masking inversion missing")

    moe = json.loads(MOE_PATH.read_text(encoding="utf-8"))
    for key in ("w1", "w2", "w3"):
        if moe["projections"][key]["tamper_expert0_rank"] != 1:
            raise AssertionError(f"MoE {key} rank != 1")


def test_seal6_and_seal8_receipts_and_invariants() -> None:
    if _sha256_file(SEAL6_PATH) != EXPECTED_SEAL6_FILE_SHA:
        raise AssertionError("SEAL-6 file SHA-256 mismatch")
    if _sha256_file(SEAL8_PATH) != EXPECTED_SEAL8_FILE_SHA:
        raise AssertionError("SEAL-8 file SHA-256 mismatch")
    s6 = json.loads(SEAL6_PATH.read_text(encoding="utf-8"))
    s8 = json.loads(SEAL8_PATH.read_text(encoding="utf-8"))
    if s6["canonical_sha256"] != EXPECTED_SEAL6_CANONICAL_SHA or not s6["verify_twice_identical"]:
        raise AssertionError("SEAL-6 canonical SHA or verify_twice mismatch")
    if s8["canonical_sha256"] != EXPECTED_SEAL8_CANONICAL_SHA or not s8["verify_twice_identical"]:
        raise AssertionError("SEAL-8 canonical SHA or verify_twice mismatch")
    fr = s6["decoupled_2d_scaling"]["fits_by_reference_mode"]["independent_clean_ref"]["bilinear_2d_full_rank_only_z_fit"]
    if not (0.44 < fr["alpha_width_d"] < 0.45 and 0.52 < fr["alpha_row_count_n"] < 0.54 and fr["r2"] > 0.992):
        raise AssertionError("SEAL-6 full-rank bilinear scaling drifted")
    tb = s6["track_b_anisotropic_bank_blind_holdout"]["pooled_by_reference_mode"]["independent_clean_ref"]
    if tb["aurocs_on_cal_z"]["r2_compiled_vs_benign_shifts"] < 0.94:
        raise AssertionError("SEAL-6 Track B AUROC drifted")
    if tb["by_class"]["Clean_Holdout"]["flag_rate"] != 0.03125:
        raise AssertionError("SEAL-6 Track B clean FPR drifted")
    rot = s8["payload"]["part2_cortex_and_op6b_benchmarks"]["synthetic_seal6_rotation_cliff_fix"]["detectors"]
    le = rot["o_d_invariant_log_eig_max_dev"]
    if le["benign_rot_10deg_fpr"] != 0.046875 or le["benign_rot_90deg_fpr"] != 0.078125:
        raise AssertionError("SEAL-8 rotation-cliff FPR drifted")
    if le["auroc_r2a_vs_rot90"] != 1.0 or rot["fixed_coord_mahal_maxeig"]["benign_rot_90deg_fpr"] != 1.0:
        raise AssertionError("SEAL-8 rotation-cliff AUROC or baseline drifted")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    expected_hashes = {
        "seal6_canonical_sha256": EXPECTED_SEAL6_CANONICAL_SHA,
        "seal6_file_sha256": EXPECTED_SEAL6_FILE_SHA,
        "seal6_lock_sha256": s6["summary"]["lock_sha256"],
        "seal8_canonical_sha256": EXPECTED_SEAL8_CANONICAL_SHA,
        "seal8_file_sha256": EXPECTED_SEAL8_FILE_SHA,
    }
    for k, expected in expected_hashes.items():
        if meta.get(k) != expected:
            raise AssertionError(f"metadata.json mismatch for {k}")
    required_metrics = (
        "seal6_full_rank_alpha_width_d",
        "seal6_full_rank_alpha_row_n",
        "seal6_full_rank_r2",
        "seal6_self_inc_alpha_width_d",
        "seal6_track_b_r2_vs_benign_auroc",
        "seal6_track_b_clean_fpr",
        "seal6_track_b_r2a_tpr",
        "seal6_track_b_rot10_fpr",
        "seal6_track_a_all_auroc",
        "seal8_log_eig_rot10_fpr",
        "seal8_log_eig_rot90_fpr",
        "seal8_log_eig_auroc_vs_rot90",
        "seal8_fixed_maxeig_rot90_fpr",
    )
    for k in required_metrics:
        if k not in meta["metrics"]:
            raise AssertionError(f"metadata.json missing metric {k}")


def test_metadata_explainer_plates_and_figures() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta["deixiv_id"] != "deixiv:2026.0031":
        raise AssertionError("Wrong deixiv_id")
    if meta["receipts_canonical_sha256"] != EXPECTED_CANONICAL_SHA:
        raise AssertionError("Metadata canonical SHA mismatch")
    if meta["lean_theorem_count"] != 33 or meta["lean_zero_axiom_count"] != 2:
        raise AssertionError("Metadata Lean counts mismatch")

    explainer = json.loads(EXPLAINER_PATH.read_text(encoding="utf-8"))
    if len(explainer["sections"]) != 6 or len(explainer["diagrams"]) != 2:
        raise AssertionError("Explainer sections/diagrams count mismatch")
    if not explainer["analogy"]["whereItStops"] or not explainer["provedVsOpen"]["notProved"]:
        raise AssertionError("Explainer missing boundary clauses")

    plates = json.loads(PLATES_PATH.read_text(encoding="utf-8"))
    if plates["plate_count"] != 14 or len(plates["plates"]) != 7:
        raise AssertionError("Plate spec must define 14 plates (7 pairs)")

    for pdf_name in (
        "fig1_geometry_shootout.pdf",
        "fig2_width_scaling_masking.pdf",
        "fig3_expert_scaling_error.pdf",
        "fig4_frontier_moe_crosscheck.pdf",
    ):
        p = ROOT / "paper" / "figures" / pdf_name
        if not p.exists() or p.stat().st_size < 5000:
            raise AssertionError(f"Missing or tiny {p}")
    for idx in (1, 2, 3, 4):
        p = ROOT / "deixiv" / f"fig{idx}.png"
        if not p.exists() or p.stat().st_size < 10000:
            raise AssertionError(f"Missing or tiny {p}")

    macros = MACROS_PATH.read_text(encoding="utf-8")
    if "deixiv:2026.0031" not in macros or "0.9740" not in macros:
        raise AssertionError("generated_macros.tex missing expected values")


def test_zero_restricted_terms_across_repo() -> None:
    exts = {".tex", ".bib", ".yaml", ".yml", ".json", ".py", ".md", ".txt"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8").lower()
        n = len(text)
        seen_windows: set[str] = set()
        for win in _BLOCKED_SUB_LENGTHS:
            for i in range(0, max(0, n - win + 1)):
                sub = text[i : i + win]
                if sub in seen_windows:
                    continue
                seen_windows.add(sub)
                if hashlib.sha256(sub.encode("utf-8")).hexdigest() in _BLOCKED_SUB_SHA256:
                    raise AssertionError(f"Restricted term matched in {path.relative_to(ROOT)} at offset {i}")
        for tok in re.findall(r"[a-z0-9]+", text):
            if hashlib.sha256(tok.encode("utf-8")).hexdigest() in _BLOCKED_WORD_SHA256:
                raise AssertionError(f"Restricted word matched in {path.relative_to(ROOT)}")


def test_no_latex_comments_in_release_tex() -> None:
    for rel in ("paper/main.tex", "paper/references.bib", "deixiv/citation.bib"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), start=1):
            if re.search(r"(?<!\\)%", line):
                raise AssertionError(f"Unescaped comment found in {rel}:{lineno}")

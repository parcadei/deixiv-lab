"""Fail-closed consistency tests linking sealed receipts to generated paper assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "v3_1_dark_matter_receipt.json"
LEAN_PATH = ROOT / "code" / "DarkMatterCompleteness.lean"
META_PATH = ROOT / "deixiv" / "metadata.json"
MACROS_PATH = ROOT / "paper" / "generated_macros.tex"

EXPECTED_RECEIPT_FILE_SHA = "99284b984a9b26a6caf5528059f52fad7f7a1b9dc3a619f3b457011222433f32"
EXPECTED_CANONICAL_SHA = "b002035ff0548a6a56fbb5dfdf9ad640bf59002c76ea620da98fe2bd3e6df163"
EXPECTED_LEAN_SHA = "9d19fc38c31f15711389aacaa50db8ce7bfd91b51595583f6d5b545515998d1e"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sealed_source_hashes_match() -> None:
    if _sha256(RECEIPT_PATH) != EXPECTED_RECEIPT_FILE_SHA:
        raise AssertionError("Receipt file SHA-256 mismatch")
    if _sha256(LEAN_PATH) != EXPECTED_LEAN_SHA:
        raise AssertionError("Lean source SHA-256 mismatch")


def test_double_run_and_global_invariants() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    if receipt["canonical_sha256"] != EXPECTED_CANONICAL_SHA:
        raise AssertionError("Canonical SHA-256 mismatch")
    if receipt["run2_canonical_sha256"] != receipt["canonical_sha256"]:
        raise AssertionError("run1 != run2 canonical hash")
    if not receipt["verify_twice_identical"]:
        raise AssertionError("verify_twice_identical is not True")

    gi = receipt["payload"]["global_invariants"]
    if gi["linear_head_cert_checks_total"] != 3309 or gi["linear_head_cert_flips_total"] != 0:
        raise AssertionError("Linear head certified totals drifted")
    if gi["linear_head_uncert_checks_total"] != 13971 or gi["linear_head_uncert_flips_total"] != 13971:
        raise AssertionError("Linear head uncertified totals drifted")
    if gi["nonlinear_remainder_cert_checks_total"] != 3803 or gi["nonlinear_remainder_cert_flips_total"] != 0:
        raise AssertionError("Nonlinear certified totals drifted")
    if gi["nonlinear_pgd_cert_flips_total"] != 0:
        raise AssertionError("Nonlinear PGD certified flips must be 0")
    if gi["nonlinear_uncert_checks_total"] != 15205 or gi["nonlinear_uncert_flips_total"] != 15145:
        raise AssertionError("Nonlinear uncertified totals drifted")
    if not (gi["blockdiag4_bw0_exact_zero_fs_leak"] and gi["blockdiag4_bw50_exact_zero_fs_leak"]):
        raise AssertionError("BlockDiag4 zero-leak invariants failed")


def test_metadata_and_generated_figures_present() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta["deixiv_id"] != "deixiv:2026.0026":
        raise AssertionError("Wrong deixiv_id")
    if meta["receipts_canonical_sha256"] != EXPECTED_CANONICAL_SHA:
        raise AssertionError("Metadata canonical SHA mismatch")
    if meta["lean_theorem_count"] != 49 or meta["lean_zero_axiom_count"] != 11:
        raise AssertionError("Metadata Lean counts mismatch")
    if meta["lean_sorry_count"] != 0 or meta["lean_custom_axiom_count"] != 0:
        raise AssertionError("Metadata Lean hygiene mismatch")
    for idx in (1, 2, 3, 4):
        pdf_p = ROOT / "paper" / "figures" / f"fig{idx}.pdf"
        png_p = ROOT / "deixiv" / f"fig{idx}.png"
        if not pdf_p.exists() or pdf_p.stat().st_size < 5000:
            raise AssertionError(f"Missing or tiny {pdf_p}")
        if not png_p.exists() or png_p.stat().st_size < 10000:
            raise AssertionError(f"Missing or tiny {png_p}")
    macros_txt = MACROS_PATH.read_text(encoding="utf-8")
    if "3{,}309" not in macros_txt or "13{,}971" not in macros_txt:
        raise AssertionError("generated_macros.tex missing core certified totals")


def test_frontier_receipt_and_table() -> None:
    path = ROOT / "code/data/frontier_scaleup_0025_0026_transcoder_darkmatter_14b.json"
    expected = "dda63ffc354a18400ce7095f5e0440a8382c811e53625cc7115920d1c23400ad"
    receipts = json.loads(META_PATH.read_text())["receipts"]
    if _sha256(path) != expected or {"path": str(path.relative_to(ROOT)), "sha256": expected} not in receipts:
        raise AssertionError("Frontier receipt or metadata SHA-256 mismatch")
    payload = json.loads(path.read_text())["payload"]
    head = payload["models"]["Qwen/Qwen3-14B"]["layers"]["post_final_norm_linear_head"]
    basis = head["basis_results"]["transcoder:k=16"]
    macros = MACROS_PATH.read_text()
    for name, key in (("Null", "e_null_dark_frac"), ("Active", "e_active_dark_frac"), ("Mapped", "e_map_frac")):
        mean = basis[key]["mean"]
        if rf"\newcommand{{\Frontier{name}}}{{{mean}}}" not in macros:
            raise AssertionError(f"Frontier {name} mean drifted")
    counts = payload["global_invariants"]
    if counts["linear_head_cert_checks_total"] != 1 or counts["linear_head_cert_flips_total"] != 0:
        raise AssertionError("Frontier certified check counts drifted")

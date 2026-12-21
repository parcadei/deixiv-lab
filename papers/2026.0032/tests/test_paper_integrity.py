"""Fail-closed integrity and publication-hygiene tests for deixiv:2026.0032."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# SHA-256 digests of lowercase restricted tokens so the denylist itself stays clean.
RESTRICTED_TOKEN_HASHES: frozenset[str] = frozenset(
    {
        "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
        "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
        "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
        "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
        "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
        "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
        "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
        "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
        "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
        "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
        "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
        "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
        "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
        "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68",
        "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
        "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
        "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a",
    }
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_digest_without_hashes(receipt: dict) -> str:
    payload = {
        k: v
        for k, v in receipt.items()
        if k not in {"canonical_sha256", "run_1_sha256", "run_2_sha256", "verify_twice_identical", "runtime_note"}
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_receipt_hashes_and_canonical_digest() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    receipt = json.loads((ROOT / "code" / "data" / "v3_7_diffusion_ssm_receipt.json").read_text(encoding="utf-8"))
    _require(manifest["verify_twice_identical"] is True, "verify_twice_identical must be True")
    _require(manifest["gates_passed"] == manifest["gates_total"] == 20, "Expected 20/20 gates passed")
    _require(manifest["canonical_sha256"] == receipt["canonical_sha256"], "Manifest canonical_sha256 mismatch")
    _require(_canonical_digest_without_hashes(receipt) == receipt["canonical_sha256"], "Recomputed canonical digest mismatch")
    for name, expected in manifest["files"].items():
        path = (ROOT / "code" / name) if name.endswith(".lean") else (ROOT / "code" / "data" / name)
        _require(_sha256_file(path) == expected, f"SHA-256 mismatch for {name}")
    for name, expected in manifest["figures"].items():
        _require(_sha256_file(ROOT / "deixiv" / name) == expected, f"SHA-256 mismatch for {name}")
    stiefel = json.loads((ROOT / "code" / "data" / "stiefel_holonomy_smds_receipt.json").read_text(encoding="utf-8"))
    stiefel_recomp = hashlib.sha256(
        json.dumps(stiefel["payload"], sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    _require(stiefel["verify_twice_identical"] is True, "Stiefel verify_twice_identical must be True")
    _require(
        stiefel["canonical_sha256"] == manifest["stiefel_holonomy_canonical_sha256"] == stiefel_recomp,
        "Stiefel canonical_sha256 mismatch",
    )
    _require(
        stiefel["payload"]["part3_lean_formalization"]["public_theorem_count"] == 49,
        "Expected 49 public theorems in StiefelHolonomyBundleProofs.lean",
    )


def test_generated_macros_match_receipt() -> None:
    receipt = json.loads((ROOT / "code" / "data" / "v3_7_diffusion_ssm_receipt.json").read_text(encoding="utf-8"))
    lfm2 = json.loads((ROOT / "code" / "data" / "lfm2_shortconv_crosscheck.json").read_text(encoding="utf-8"))
    stiefel = json.loads((ROOT / "code" / "data" / "stiefel_holonomy_smds_receipt.json").read_text(encoding="utf-8"))
    macros = (ROOT / "paper" / "generated_macros.tex").read_text(encoding="utf-8")
    parsed = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", macros))
    ma = receipt["module_a_flow_matching"]["aggregate"]
    mb = receipt["module_b_pure_selective_ssm"]["aggregate"]
    _require(parsed["StrictRhoSem"] == f"{ma['blockdiag4_strict_spearman_sem']['mean']:.3f}", "StrictRhoSem mismatch")
    _require(parsed["StrictRhoTex"] == f"{ma['blockdiag4_strict_spearman_tex']['mean']:.3f}", "StrictRhoTex mismatch")
    _require(parsed["DenseHeunPRBleed"] == f"{ma['dense_max_fs_bleed_heun']:.3f}", "DenseHeunPRBleed mismatch")
    _require(parsed["SSMNaiveRtwo"] == f"{mb['naive_state_norm_r2']['mean']:.4f}", "SSMNaiveRtwo mismatch")
    _require(parsed["SSMDenseOwBleed"] == f"{mb['dense_max_fs_overwrite_bleed']:.3f}", "SSMDenseOwBleed mismatch")
    _require(parsed["LfmLfifteenLagZero"] == f"{lfm2['layers'][-1]['tap_sq_energy_fracs'][0] * 100:.2f}\\%", "LfmLfifteenLagZero mismatch")
    octant = stiefel["payload"]["part1_exact_stiefel_bundle_holonomy"]["geodesic_berry_phase_triangle_st_3_2"]["octant_triangle_90deg"]
    _require(parsed["StiefelNaiveRtwo"] == f"{octant['decoder_eval']['naive_decoder_r2']:.4f}", "StiefelNaiveRtwo mismatch")
    _require(parsed["StiefelLeanDeclCount"] == "49", "StiefelLeanDeclCount mismatch")


def test_explainer_and_plate_specs_complete() -> None:
    explainer = json.loads((ROOT / "deixiv" / "explainer.json").read_text(encoding="utf-8"))
    _require(explainer["paperId"] == "2026.0032", "Unexpected explainer paperId")
    _require(bool(explainer["analogy"]["whereItStops"]), "Missing analogy.whereItStops")
    _require(len(explainer["provedVsOpen"]["proved"]) >= 3, "Too few proved items")
    _require(len(explainer["provedVsOpen"]["notProved"]) >= 4, "Too few notProved items")
    _require(len(explainer["sections"]) == 6, "Expected 6 explainer sections")
    primitives = {d["primitive"] for d in explainer["diagrams"]}
    _require({"ComparisonGrid", "ScaleBar", "EquationAnatomy"}.issubset(primitives), "Missing explainer diagram primitives")
    _require(all(s.get("plainEnglish") for s in explainer["sections"]), "Missing plainEnglish field")
    for d in explainer["diagrams"]:
        if d["primitive"] == "ScaleBar":
            _require(d["props"]["unit"] == "AUROC", "ScaleBar unit must be AUROC")
            _require(all("R2" not in b["label"] for b in d["props"]["bars"]), "ScaleBar must not mix R2 labels")

    plates = json.loads((ROOT / "scripts" / "generate_plates_spec.json").read_text(encoding="utf-8"))
    _require(plates["plate_count"] == 14, "Expected plate_count == 14")
    _require(len(plates["plates"]) == 14, "Expected 14 plates")
    _require(sum(1 for p in plates["plates"] if p["mode"] == "dark") == 7, "Expected 7 dark plates")
    _require(sum(1 for p in plates["plates"] if p["mode"] == "light") == 7, "Expected 7 light plates")


def test_latex_no_comments_and_required_artifacts_present() -> None:
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    for idx, line in enumerate(tex.splitlines(), start=1):
        _require(not line.lstrip().startswith("%"), f"Comment found in paper/main.tex line {idx}")
    _require((ROOT / "paper" / "main.pdf").is_file(), "Missing paper/main.pdf")
    _require((ROOT / "deixiv" / "main.pdf").is_file(), "Missing deixiv/main.pdf")
    _require(_sha256_file(ROOT / "paper" / "main.pdf") == _sha256_file(ROOT / "deixiv" / "main.pdf"), "PDF copies diverge")


def test_zero_restricted_tokens_across_distribution() -> None:
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        _require("__pycache__" not in path.parts, f"Cache directory present: {path.relative_to(ROOT)}")
        _require(".pytest_cache" not in path.parts, f"Pytest cache present: {path.relative_to(ROOT)}")
        content = path.read_bytes().decode("latin-1").lower()
        checked += 1
        tokens = set(re.findall(r"[a-z0-9_/-]+", content))
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            _require(digest not in RESTRICTED_TOKEN_HASHES, f"Restricted token hash hit in {path.relative_to(ROOT)}")
    _require(checked >= 12, f"Too few files checked: {checked}")

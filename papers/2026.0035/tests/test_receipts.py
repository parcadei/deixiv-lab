"""Fail-closed integrity, Pandoc MathML, and stealth tests for deixiv:2026.0035."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# SHA-256 digests of 19 lowercase forbidden tokens so the test file itself stays clean.
RESTRICTED_TOKEN_HASHES: frozenset[str] = frozenset(
    {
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
        "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
        "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
        "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
        "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348",
        "31d1b3d540ecf85228db7797efbe7d198ec5406abd3f6e64f27f684e9a312d29",
    }
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_digest(receipt: dict, drop_keys: tuple[str, ...]) -> str:
    payload = {k: v for k, v in receipt.items() if k not in drop_keys}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def test_three_receipts_and_canonical_digests() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    if manifest["verify_twice_identical"] is not True:
        raise AssertionError("verify_twice_identical must be True")

    drop_map = {
        "v3_10a_multi_agent_holonomy_receipt.json": ("canonical_sha256", "verify_twice_identical"),
        "v3_10b_gnn_hypernet_interp_receipt.json": ("canonical_sha256",),
        "v3_10c_spiking_kan_interp_receipt.json": ("canonical_sha256", "verify_twice_identical"),
    }
    for fname, drop_keys in drop_map.items():
        path = ROOT / "code" / "data" / fname
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = manifest["receipts"][fname]
        if _sha256_file(path) != entry["file_sha256"]:
            raise AssertionError(f"file SHA mismatch for {fname}")
        recomp = _canonical_digest(data, drop_keys)
        if recomp != data["canonical_sha256"] or recomp != entry["canonical_sha256"]:
            raise AssertionError(f"canonical SHA mismatch for {fname}")

    for name, expected in manifest["figures"].items():
        if _sha256_file(ROOT / "deixiv" / name) != expected:
            raise AssertionError(f"figure SHA mismatch for {name}")


def test_lean_files_hashes_and_theorem_counts() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    if manifest["lean_audited_theorems_total"] != 66:
        raise AssertionError(f"expected 66 audited theorems, got {manifest['lean_audited_theorems_total']}")
    total_audited = 0
    total_decls = 0
    for fname, info in manifest["lean_files"].items():
        path = ROOT / "lean" / fname
        if _sha256_file(path) != info["sha256"]:
            raise AssertionError(f"Lean file SHA mismatch for {fname}")
        txt = path.read_text(encoding="utf-8")
        if re.search(r"\bsorry\b", txt):
            raise AssertionError(f"sorry found in {fname}")
        if re.search(r"\bnative_decide\b", txt):
            raise AssertionError(f"native_decide found in {fname}")
        decls = len(re.findall(r"^theorem\s+\w+", txt, re.M))
        if decls != info["theorem_declarations_in_file"]:
            raise AssertionError(f"theorem count mismatch in {fname}")
        total_audited += info["audited_count"]
        total_decls += decls
    if total_audited != 66 or total_decls != 93:
        raise AssertionError(f"unexpected totals: audited={total_audited}, decls={total_decls}")


def test_generated_macros_match_receipts() -> None:
    r10a = json.loads((ROOT / "code" / "data" / "v3_10a_multi_agent_holonomy_receipt.json").read_text(encoding="utf-8"))
    r10b = json.loads((ROOT / "code" / "data" / "v3_10b_gnn_hypernet_interp_receipt.json").read_text(encoding="utf-8"))
    r10c = json.loads((ROOT / "code" / "data" / "v3_10c_spiking_kan_interp_receipt.json").read_text(encoding="utf-8"))
    macros = (ROOT / "paper" / "generated_macros.tex").read_text(encoding="utf-8")
    parsed = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", macros))

    checks = {
        "LeanAuditedTotal": "66",
        "FmOneUnprotBreach": f"{r10a['fm1_sheaf_h1_holonomy']['summary']['unprotected_echo_collective_breach_rate']['mean'] * 100:.2f}\\%",
        "FmOneHolRejPct": f"{r10a['fm1_sheaf_h1_holonomy']['summary']['ring0_echo_holonomy_reject_rate']['mean'] * 100:.2f}\\%",
        "FmTwoJointMlp": f"{r10a['fm2_borromean_split_secret']['summary']['borromean_joint_mlp_auroc']['mean']:.4f}",
        "GnnOpSixRho": f"{r10b['module_a_gnn']['summary']['op6b_vs_live_all_18_rho']['mean']:.3f}",
        "HypPhiRho": f"{r10b['module_b_hypernet']['summary']['phi_edit_op6b_hyper_rho']['mean']:.3f}",
        "SnnEventRho": f"{r10c['module_a_snn']['summary']['eventprop_op6b_spearman_ablation_kl']['mean']:.3f}",
        "KanOpSixMeanRho": f"{r10c['module_b_kan']['summary']['op6b_spearman_vs_mean_ablation_kl']['mean']:.3f}",
    }
    for key, expected in checks.items():
        if parsed.get(key) != expected:
            raise AssertionError(f"macro {key}: got {parsed.get(key)!r}, expected {expected!r}")


def test_explainer_schema_and_plate_placeholders() -> None:
    explainer = json.loads((ROOT / "deixiv" / "explainer.json").read_text(encoding="utf-8"))
    if explainer["paperId"] != "2026.0035":
        raise AssertionError("wrong paperId")
    if len(explainer["sections"]) != 6:
        raise AssertionError("expected 6 explainer sections")
    if not explainer["analogy"]["whereItStops"]:
        raise AssertionError("missing whereItStops")
    if explainer["heroPlate"]["dark"] != "assets/plates/explainer-2026.0035-hero-dark.webp":
        raise AssertionError("unexpected hero dark plate path")
    if explainer["heroPlate"]["light"] != "assets/plates/explainer-2026.0035-hero-light.webp":
        raise AssertionError("unexpected hero light plate path")
    for idx, sec in enumerate(explainer["sections"], start=1):
        if sec["plate"]["dark"] != f"assets/plates/explainer-2026.0035-s{idx}-dark.webp":
            raise AssertionError(f"unexpected s{idx} dark plate")
        if sec["plate"]["light"] != f"assets/plates/explainer-2026.0035-s{idx}-light.webp":
            raise AssertionError(f"unexpected s{idx} light plate")
        if not sec.get("plainEnglish"):
            raise AssertionError(f"missing plainEnglish on section {idx}")
    primitives = {d["primitive"] for d in explainer["diagrams"]}
    if not {"ScaleBar", "ComparisonGrid", "EquationAnatomy"}.issubset(primitives):
        raise AssertionError(f"missing diagram primitives: {primitives}")


def test_latex_clean_pdf_sync_and_pandoc_mathml() -> None:
    tex_path = ROOT / "paper" / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")
    for idx, line in enumerate(tex.splitlines(), start=1):
        if line.lstrip().startswith("%"):
            raise AssertionError(f"comment in main.tex line {idx}")
    if r"\allowbreak" in tex:
        raise AssertionError(r"\allowbreak must not appear in main.tex")
    if not (ROOT / "paper" / "main.pdf").is_file() or not (ROOT / "deixiv" / "main.pdf").is_file():
        raise AssertionError("compiled PDF missing")
    if _sha256_file(ROOT / "paper" / "main.pdf") != _sha256_file(ROOT / "deixiv" / "main.pdf"):
        raise AssertionError("paper/main.pdf and deixiv/main.pdf differ")

    proc = subprocess.run(
        ["pandoc", "--from=latex", "--to=html5", "--mathml", str(tex_path)],
        cwd=ROOT / "paper",
        capture_output=True,
        text=True,
        check=True,
    )
    if proc.stderr.strip():
        raise AssertionError(f"pandoc emitted stderr warnings:\n{proc.stderr}")
    raw_spans = re.findall(r'<span class="math[^>]*>.*?</span>', proc.stdout, re.S)
    if raw_spans:
        raise AssertionError(f"pandoc emitted raw math spans: {raw_spans[:3]}")


def test_zero_restricted_tokens_across_draft() -> None:
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            raise AssertionError(f"cache dir present: {path.relative_to(ROOT)}")
        content = path.read_bytes().decode("latin-1").lower()
        checked += 1
        tokens = set(re.findall(r"[a-z0-9_/-]+", content))
        for tok in tokens:
            if hashlib.sha256(tok.encode("utf-8")).hexdigest() in RESTRICTED_TOKEN_HASHES:
                raise AssertionError(f"restricted token hash hit in {path.relative_to(ROOT)}: {tok}")
    if checked < 15:
        raise AssertionError(f"too few files scanned: {checked}")

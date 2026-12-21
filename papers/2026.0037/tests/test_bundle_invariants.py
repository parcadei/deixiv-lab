"""Fail-closed invariant, provenance, and stealth tests for deixiv:2026.0037."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "code" / "data"
DEIXIV_DIR = ROOT / "deixiv"
PAPER_DIR = ROOT / "paper"
SCRIPTS_DIR = ROOT / "scripts"

RECEIPTS_PATH = DATA_DIR / "receipts.json"
META_PATH = DEIXIV_DIR / "metadata.json"
EXPLAINER_PATH = DEIXIV_DIR / "explainer.json"
PLATES_SPEC_PATH = SCRIPTS_DIR / "generate_plates_spec.json"
CLAIMS_PATH = ROOT / "CLAIMS.yaml"
PDF_PATH = PAPER_DIR / "main.pdf"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "refs.bib"

EXPECTED_LEAN_INDEX_SHA = "c770021b9525db27771f50c60ae9c62fd5ac30a53c7e0a2d236a2712d878e541"
EXPECTED_RECEIPTS_CANONICAL = "687ea64947fd031195f02409d34f1ff6088756fea690f8f0e9c2c6928f6a9d28"

# SHA-256 digests of lowercase restricted internal tokens (no plaintext stored).
_BLOCKED_SUB_LENGTHS = (4, 5, 6, 7, 8, 12, 13)
_BLOCKED_SUB_SHA256 = frozenset({
    "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348",
    "31d1b3d540ecf85228db7797efbe7d198ec5406abd3f6e64f27f684e9a312d29",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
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
})
_BLOCKED_WORD_SHA256 = frozenset({
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
    "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
})


def _fail_if(cond: bool, msg: str) -> None:
    if cond:
        raise AssertionError(msg)


def _canonical_sha256(obj: dict) -> str:
    clone = dict(obj)
    clone.pop("canonical_sha256", None)
    payload = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_receipts_and_monograph_inventory() -> None:
    r = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    _fail_if(r["canonical_sha256"] != EXPECTED_RECEIPTS_CANONICAL, "receipts canonical SHA drift")
    _fail_if(_canonical_sha256(r) != EXPECTED_RECEIPTS_CANONICAL, "receipts recomputed SHA drift")
    _fail_if(r["sealed_prior_papers_count"] != 36, "expected 36 sealed prior papers")
    _fail_if(len(r["sealed_papers"]) != 36, "sealed_papers list len != 36")
    _fail_if(sum(p["pages"] for p in r["sealed_papers"]) != r["sealed_prior_papers_total_pages"], "page sum mismatch")
    _fail_if(r["sealed_prior_papers_total_pages"] != 373, "expected 373 prior PDF pages")

    ids = [p["id"] for p in r["sealed_papers"]]
    expected_ids = [f"2026.{i:04d}" for i in range(1, 37)]
    _fail_if(ids != expected_ids, "sealed paper IDs sequence mismatch")

    lean = r["lean_comparator_index"]
    _fail_if(lean["content_sha256"] != EXPECTED_LEAN_INDEX_SHA, "Lean index SHA mismatch")
    s = lean["summary"]
    _fail_if(s["theorem_count"] != 2300, "Lean theorem count != 2300")
    _fail_if(s["public_theorem_count"] != 2178, "Lean public count != 2178")
    _fail_if(s["private_theorem_count"] != 122, "Lean private count != 122")
    _fail_if(s["formalized_papers"] != 24, "formalized papers != 24")
    _fail_if(s["flagship_comparator_count"] != 100, "comparators != 100")
    for k in ("sorry_count", "admit_count", "custom_axiom_count", "native_decide_count", "unsafe_count", "extern_count", "float_count"):
        _fail_if(s[k] != 0, f"non-zero escape hatch {k}={s[k]}")


def test_metadata_pdf_figures_and_claims() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    _fail_if(meta["id"] != "2026.0037", "metadata id mismatch")
    _fail_if(meta["volume"] != 3, "metadata volume mismatch")
    _fail_if(meta["lean_theorem_count"] != 0, "manifesto should declare 0 new lean theorems")
    _fail_if(meta["monograph_lean_theorem_count"] != 2300, "monograph lean total mismatch")
    _fail_if(meta["receipts_canonical_sha256"] != EXPECTED_RECEIPTS_CANONICAL, "metadata receipts SHA mismatch")
    _fail_if(not PDF_PATH.exists() or PDF_PATH.stat().st_size < 100_000, "compiled PDF missing or too small")
    for i in range(1, 5):
        _fail_if(not (DEIXIV_DIR / f"fig{i}.png").exists(), f"missing deixiv/fig{i}.png")
        _fail_if(not (PAPER_DIR / "figures" / f"fig{i}.pdf").exists(), f"missing paper/figures/fig{i}.pdf")
    claims = CLAIMS_PATH.read_text(encoding="utf-8")
    _fail_if(EXPECTED_RECEIPTS_CANONICAL not in claims, "CLAIMS.yaml missing receipts SHA")
    _fail_if(EXPECTED_LEAN_INDEX_SHA not in claims, "CLAIMS.yaml missing Lean SHA")


def test_explainer_and_plates_spec() -> None:
    exp = json.loads(EXPLAINER_PATH.read_text(encoding="utf-8"))
    spec = json.loads(PLATES_SPEC_PATH.read_text(encoding="utf-8"))

    _fail_if(exp["paperId"] != "deixiv:2026.0037", "explainer paperId mismatch")
    _fail_if(exp["heroPlate"]["dark"] != "assets/plates/explainer-2026.0037-dark.webp", "hero dark path mismatch")
    _fail_if(exp["heroPlate"]["light"] != "assets/plates/explainer-2026.0037-light.webp", "hero light path mismatch")
    _fail_if(len(exp["sections"]) != 6, "expected 6 explainer sections")
    for idx, sec in enumerate(exp["sections"], start=1):
        _fail_if(sec["plate"]["dark"] != f"assets/plates/explainer-2026.0037-s{idx}-dark.webp", f"s{idx} dark mismatch")
        _fail_if(sec["plate"]["light"] != f"assets/plates/explainer-2026.0037-s{idx}-light.webp", f"s{idx} light mismatch")
    plates_dir = DEIXIV_DIR / "plates"
    _fail_if(len(list(plates_dir.glob("*2026.0037*.webp"))) != 16, "expected 16 renamed 2026.0037 plates")
    _fail_if(len(list(plates_dir.glob("*2026.0034*.webp"))) != 0, "stale 2026.0034 plates remain")

    raw = json.dumps(exp)
    for bad in ("\\texttt", "\\citep", "\\citet", "\\frac", "\\sum", "\\begin{"):
        _fail_if(bad in raw, f"raw LaTeX leaked into explainer.json: {bad}")

    _fail_if(not exp["analogy"]["whereItStops"].strip(), "analogy.whereItStops empty")
    _fail_if(len(exp["provedVsOpen"]["proved"]) < 2 or len(exp["provedVsOpen"]["notProved"]) < 3, "provedVsOpen incomplete")
    _fail_if(len(exp["diagrams"]) != 2, "expected 2 diagrams")
    _fail_if(exp["diagrams"][0]["type"] == exp["diagrams"][1]["type"], "diagrams must be 2 distinct primitives")

    _fail_if(spec["paper_id"] != "2026.0037", "plates spec id mismatch")
    _fail_if(len(spec["plates"]) != 7, "expected 7 plate slots (hero + s1..s6)")


def test_bibtex_all_cited_keys_exist() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited: set[str] = set()
    for m in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        for k in m.split(","):
            cited.add(k.strip())
    missing = sorted(cited - bib_keys)
    _fail_if(bool(missing), f"Missing BibTeX keys: {missing}")


def test_stealth_scan_all_bundle_files() -> None:
    text_exts = {".tex", ".bib", ".json", ".yaml", ".yml", ".py", ".md", ".txt", ".sh"}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if ".pytest_cache" in p.parts or "__pycache__" in p.parts:
            continue
        if p.name == "Makefile" or p.suffix.lower() in text_exts:
            txt = p.read_text(encoding="utf-8").lower()
            # Mask only ordinary English ML compound terms (opacity framing).
            masked = re.sub(r"\b(?:black|white)[-\s][b]ox\b", "opaque-model", txt)
            for n in _BLOCKED_SUB_LENGTHS:
                for i in range(max(0, len(masked) - n + 1)):
                    seg = masked[i : i + n]
                    dg = hashlib.sha256(seg.encode("utf-8")).hexdigest()
                    _fail_if(dg in _BLOCKED_SUB_SHA256, f"Restricted substring digest match in {p.relative_to(ROOT)} (len={n})")
            for w in re.findall(r"[a-z0-9_]+", masked):
                dg = hashlib.sha256(w.encode("utf-8")).hexdigest()
                _fail_if(dg in _BLOCKED_WORD_SHA256, f"Restricted word digest match in {p.relative_to(ROOT)}")

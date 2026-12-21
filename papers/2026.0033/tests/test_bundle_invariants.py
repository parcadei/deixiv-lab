"""Fail-closed invariant, provenance, and hygiene tests for deixiv:2026.0033."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "code" / "data"
LEAN_DIR = ROOT / "code" / "lean"
DEIXIV_DIR = ROOT / "deixiv"
PAPER_DIR = ROOT / "paper"

RECEIPTS_INDEX = DATA_DIR / "receipts.json"
V38_PATH = DATA_DIR / "v3_8_bio_gsmm_fba_receipt.json"
V38B_PATH = DATA_DIR / "v3_8b_multiscale_virtual_cell_receipt.json"
V38C_PATH = DATA_DIR / "v3_8c_wetlab_blind_validation_receipt.json"
V38D_PATH = DATA_DIR / "v3_8d_bio_kinetics_regulation_esm_receipt.json"
V38E_PATH = DATA_DIR / "v3_8e_continuous_bio_kinetics_receipt.json"
V38F_PATH = DATA_DIR / "v3_8f_bio_buddy_crucible_receipt.json"
V38F_LOCK_PATH = DATA_DIR / "pre_registration_lock.json"
V38G_PATH = DATA_DIR / "v3_8g_rep_algebra_bio_walkaround_receipt.json"
META_PATH = DEIXIV_DIR / "metadata.json"
EXPLAINER_PATH = DEIXIV_DIR / "explainer.json"
CLAIMS_PATH = ROOT / "CLAIMS.yaml"
PDF_PATH = PAPER_DIR / "main.pdf"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "refs.bib"

EXPECTED_V38_CANONICAL = "5cadd5bda1e95b55d5d82404e81c14cb9b3dec311fe9be13ed2388bea7c0635f"
EXPECTED_V38B_CANONICAL = "bcc2ef06ac93e200671effa4e6a6485251fcded3b24ae2494fe45ca77f8dc309"
EXPECTED_V38C_CANONICAL = "310c00bc33ddd892eb482286daae39278348f4f13540fd070cdc745fb5f40eaa"
EXPECTED_V38D_CANONICAL = "70f103cbd6523480858a39a8a9f1a6cde6e6f1aab2a96435c22403cf8bdfe5e5"
EXPECTED_V38E_CANONICAL = "4d01df179744d93fa540cc061677cf66345b1a461c753b43e708de213d612b3f"
EXPECTED_V38F_CANONICAL = "5f1e6d3526afdbd8a5f7db5d706214cdfd9c2f815a00bee61b906c8b622d152d"
EXPECTED_MANIFEST_SHA = "fcd5403519a12174fb5a89d4b2869e87ecff6ed1b657ed8ec48c4e283e02d7f9"
EXPECTED_V38D_MANIFEST_SHA = "4db87275a25ac81fb8a3c425eefd88281d6009c71c121b39020b3c53c185ccca"
EXPECTED_V38E_MANIFEST_SHA = "e317fd6bf4f6ae48c97df6582d9d2da59a3db652f4570f3ffda93af182890b30"
EXPECTED_V38F_MANIFEST_SHA = "d1352f7fa0d1e10f3dd7677a2ba23672591ef2cf2c430316e73f44b00869c25a"
EXPECTED_V38F_LOCK_SHA = "91a34cef7ff0baf0c84dd80a36e8ef02d1ce569f63c931fcf78b7c281e3b0dcf"
EXPECTED_V38G_CANONICAL = "72550ba1e5b93b2d6119284efbf62768872994e51fb6d74a4dc8e83557a2936e"
EXPECTED_V38G_MANIFEST_SHA = "b944ace27e075a40ad385e6225f68eb6962ecf10f86f22b572ae1d990c5e1497"
EXPECTED_V38G_SOURCE_TREE_SHA = "d50cb1a798334d32ee7e3c19aafec88aabbc70cc0ee905dd0c737b491853d215"

# SHA-256 digests of lowercase restricted terms (no plaintext terms stored).
# Long/prefixed terms match arbitrary substrings; short colliding words match word boundaries.
_BLOCKED_SUB_SHA256 = frozenset(
    {
        "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348",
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
    }
)
_BLOCKED_SUB_LENGTHS = (4, 5, 6, 7, 8, 12, 13)
_BLOCKED_WORD_SHA256 = frozenset(
    {
        "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
        "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
        "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
        "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
        "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    }
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fail_if(cond: bool, msg: str) -> None:
    if cond:
        raise AssertionError(msg)


def test_receipt_canonical_digests_and_determinism() -> None:
    v38 = json.loads(V38_PATH.read_text(encoding="utf-8"))
    v38b = json.loads(V38B_PATH.read_text(encoding="utf-8"))
    v38c = json.loads(V38C_PATH.read_text(encoding="utf-8"))
    v38d = json.loads(V38D_PATH.read_text(encoding="utf-8"))
    v38e = json.loads(V38E_PATH.read_text(encoding="utf-8"))
    v38f = json.loads(V38F_PATH.read_text(encoding="utf-8"))
    v38g = json.loads(V38G_PATH.read_text(encoding="utf-8"))
    idx = json.loads(RECEIPTS_INDEX.read_text(encoding="utf-8"))

    _fail_if(v38["canonical_sha256"] != EXPECTED_V38_CANONICAL, "V3-8 canonical SHA mismatch")
    _fail_if(v38["verify_twice_identical"] is not True, "V3-8 not verify-twice identical")
    _fail_if(v38b["determinism"]["run1_sha256"] != EXPECTED_V38B_CANONICAL, "V3-8B canonical SHA mismatch")
    _fail_if(v38b["determinism"]["verify_twice_identical"] is not True, "V3-8B not verify-twice identical")
    _fail_if(v38c["canonical_sha256"] != EXPECTED_V38C_CANONICAL, "V3-8C canonical SHA mismatch")
    _fail_if(v38c["verify_twice_identical"] is not True, "V3-8C not verify-twice identical")
    _fail_if(v38d["canonical_sha256"] != EXPECTED_V38D_CANONICAL, "V3-8D canonical SHA mismatch")
    _fail_if(v38d["verify_twice_identical"] is not True, "V3-8D not verify-twice identical")
    _fail_if(v38e["canonical_sha256"] != EXPECTED_V38E_CANONICAL, "V3-8E canonical SHA mismatch")
    _fail_if(v38e["verify_twice_identical"] is not True, "V3-8E not verify-twice identical")
    _fail_if(v38f["canonical_sha256"] != EXPECTED_V38F_CANONICAL, "V3-8F canonical SHA mismatch")
    _fail_if(v38f["verify_twice_identical"] is not True, "V3-8F not verify-twice identical")
    _fail_if(v38g["canonical_sha256"] != EXPECTED_V38G_CANONICAL, "V3-8G canonical SHA mismatch")
    _fail_if(v38g["verify_twice_identical"] is not True, "V3-8G not verify-twice identical")
    _fail_if(
        v38c["deterministic_results"]["wetlab_manifest_sha256"] != EXPECTED_MANIFEST_SHA,
        "V3-8C wetlab manifest SHA mismatch",
    )
    _fail_if(
        v38d["deterministic_results"]["manifest_sha256"] != EXPECTED_V38D_MANIFEST_SHA,
        "V3-8D manifest SHA mismatch",
    )
    _fail_if(
        v38e["deterministic_results"]["manifest_sha256"] != EXPECTED_V38E_MANIFEST_SHA,
        "V3-8E manifest SHA mismatch",
    )
    _fail_if(
        v38f["deterministic_results"]["manifest_sha256"] != EXPECTED_V38F_MANIFEST_SHA,
        "V3-8F manifest SHA mismatch",
    )
    _fail_if(
        v38g["deterministic_results"]["manifest_sha256"] != EXPECTED_V38G_MANIFEST_SHA,
        "V3-8G manifest SHA mismatch",
    )
    _fail_if(
        v38g["deterministic_results"]["source_tree_sha256"] != EXPECTED_V38G_SOURCE_TREE_SHA,
        "V3-8G source tree SHA mismatch",
    )
    _fail_if(
        v38f["deterministic_results"]["pre_registration_lock_sha256"] != EXPECTED_V38F_LOCK_SHA,
        "V3-8F pre-registration lock SHA mismatch in receipt",
    )
    _fail_if(_sha256_file(V38F_LOCK_PATH) != EXPECTED_V38F_LOCK_SHA, "V3-8F lock file SHA mismatch")
    _fail_if(idx["sources"]["v3_8"]["file_sha256"] != _sha256_file(V38_PATH), "V3-8 mirror hash drift")
    _fail_if(idx["sources"]["v3_8b"]["file_sha256"] != _sha256_file(V38B_PATH), "V3-8B mirror hash drift")
    _fail_if(idx["sources"]["v3_8c"]["file_sha256"] != _sha256_file(V38C_PATH), "V3-8C mirror hash drift")
    _fail_if(idx["sources"]["v3_8d"]["file_sha256"] != _sha256_file(V38D_PATH), "V3-8D mirror hash drift")
    _fail_if(idx["sources"]["v3_8e"]["file_sha256"] != _sha256_file(V38E_PATH), "V3-8E mirror hash drift")
    _fail_if(idx["sources"]["v3_8f"]["file_sha256"] != _sha256_file(V38F_PATH), "V3-8F mirror hash drift")
    _fail_if(
        idx["sources"]["v3_8f"]["pre_registration_lock_file_sha256"] != _sha256_file(V38F_LOCK_PATH),
        "V3-8F lock mirror hash drift",
    )
    _fail_if(idx["sources"]["v3_8g"]["file_sha256"] != _sha256_file(V38G_PATH), "V3-8G mirror hash drift")


def test_lean_theorem_accounting_and_clean_tokens() -> None:
    lean38 = (LEAN_DIR / "WholeCellMetabolicGlassBrain.lean").read_text(encoding="utf-8")
    lean38b = (LEAN_DIR / "MultiscaleVirtualCellSheaf.lean").read_text(encoding="utf-8")
    lean38d = (LEAN_DIR / "RegulatedEcGemProofs.lean").read_text(encoding="utf-8")
    lean38e = (LEAN_DIR / "ContinuousBioKineticsProofs.lean").read_text(encoding="utf-8")
    lean38f = (LEAN_DIR / "BioBuddyCrucibleProofs.lean").read_text(encoding="utf-8")
    audit38f = (LEAN_DIR / "AuditAxioms.lean").read_text(encoding="utf-8")
    lean38g = (LEAN_DIR / "RepAlgebraBioWalkaroundProofs.lean").read_text(encoding="utf-8")
    audit38g = (LEAN_DIR / "AuditAxiomsV38G.lean").read_text(encoding="utf-8")

    pub38 = len(re.findall(r"^theorem\s+\w+", lean38, re.M))
    priv38 = len(re.findall(r"^private\s+theorem\s+\w+", lean38, re.M))
    pub38b = len(re.findall(r"^theorem\s+\w+", lean38b, re.M))
    priv38b = len(re.findall(r"^private\s+theorem\s+\w+", lean38b, re.M))
    pub38d = len(re.findall(r"^theorem\s+\w+", lean38d, re.M))
    priv38d = len(re.findall(r"^private\s+theorem\s+\w+", lean38d, re.M))
    pub38e = len(re.findall(r"^theorem\s+\w+", lean38e, re.M))
    priv38e = len(re.findall(r"^private\s+theorem\s+\w+", lean38e, re.M))
    pub38f = len(re.findall(r"^theorem\s+\w+", lean38f, re.M))
    priv38f = len(re.findall(r"^private\s+theorem\s+\w+", lean38f, re.M))
    audited38f = len(re.findall(r"^#print axioms\s+", audit38f, re.M))
    pub38g = len(re.findall(r"^theorem\s+\w+", lean38g, re.M))
    priv38g = len(re.findall(r"^private\s+theorem\s+\w+", lean38g, re.M))
    audited38g = len(re.findall(r"^#print axioms\s+", audit38g, re.M))

    _fail_if(pub38 != 40 or priv38 != 0, f"Unexpected V3-8 theorem count: {pub38}/{priv38}")
    _fail_if(pub38b != 65 or priv38b != 12, f"Unexpected V3-8B theorem count: {pub38b}/{priv38b}")
    _fail_if(pub38d != 25 or priv38d != 0, f"Unexpected V3-8D theorem count: {pub38d}/{priv38d}")
    _fail_if(pub38e != 18 or priv38e != 0, f"Unexpected V3-8E theorem count: {pub38e}/{priv38e}")
    _fail_if(pub38f != 18 or priv38f != 0, f"Unexpected V3-8F theorem count: {pub38f}/{priv38f}")
    _fail_if(audited38f != 18, f"Unexpected V3-8F AuditAxioms count: {audited38f}")
    _fail_if(pub38g != 15 or priv38g != 0, f"Unexpected V3-8G theorem count: {pub38g}/{priv38g}")
    _fail_if(audited38g != 15, f"Unexpected V3-8G AuditAxiomsV38G count: {audited38g}")

    for name, src in [
        ("V3-8", lean38),
        ("V3-8B", lean38b),
        ("V3-8D", lean38d),
        ("V3-8E", lean38e),
        ("V3-8F", lean38f),
        ("V3-8G", lean38g),
    ]:
        stripped = re.sub(r"/-.*?-/", "", src, flags=re.S)
        stripped = re.sub(r"--.*$", "", stripped, flags=re.M)
        for tok in ("sorry", "admit", "native_decide", "unsafe", "Float"):
            _fail_if(bool(re.search(rf"\b{tok}\b", stripped)), f"Forbidden token {tok} in {name}")
        _fail_if(bool(re.search(r"^axiom\s+", stripped, re.M)), f"Custom axiom in {name}")


def test_metadata_figures_and_pdf_present() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    _fail_if(meta["id"] != "2026.0033", "metadata id mismatch")
    _fail_if(meta["volume"] != 3, "metadata volume mismatch")
    _fail_if(meta["lean_public_theorem_count"] != 171, "metadata lean audited public count mismatch")
    _fail_if(meta["lean_all_public_theorem_declarations"] != 181, "metadata lean all-public count mismatch")
    _fail_if(meta["lean_total_declaration_count"] != 193, "metadata lean total count mismatch")
    _fail_if(meta["lean_zero_axiom_count"] != 34, "metadata lean zero-axiom count mismatch")
    _fail_if(meta["receipts_canonical_sha256"]["v3_8f"] != EXPECTED_V38F_CANONICAL, "metadata v3_8f SHA mismatch")
    _fail_if(
        meta["receipts_canonical_sha256"]["v3_8f_pre_registration_lock"] != EXPECTED_V38F_LOCK_SHA,
        "metadata v3_8f lock SHA mismatch",
    )
    _fail_if(meta["receipts_canonical_sha256"]["v3_8g"] != EXPECTED_V38G_CANONICAL, "metadata v3_8g SHA mismatch")
    _fail_if(not PDF_PATH.exists() or PDF_PATH.stat().st_size < 100_000, "compiled PDF missing or too small")

    for i in range(1, 7):
        png = DEIXIV_DIR / f"fig{i}.png"
        _fail_if(not png.exists() or png.stat().st_size < 15_000, f"missing or tiny figure {png.name}")
    pdfs = sorted((PAPER_DIR / "figures").glob("fig*.pdf"))
    _fail_if(len(pdfs) != 6, f"expected 6 vector PDF figures, found {len(pdfs)}")


def test_explainer_schema_and_plate_filenames() -> None:
    exp = json.loads(EXPLAINER_PATH.read_text(encoding="utf-8"))
    _fail_if(exp["paperId"] != "deixiv:2026.0033", "explainer paperId mismatch")
    _fail_if(exp["heroPlate"]["dark"] != "assets/plates/explainer-2026.0033-dark.webp", "hero dark plate name")
    _fail_if(exp["heroPlate"]["light"] != "assets/plates/explainer-2026.0033-light.webp", "hero light plate name")
    for rel in (exp["heroPlate"]["dark"], exp["heroPlate"]["light"]):
        disk_path = DEIXIV_DIR / rel.removeprefix("assets/")
        _fail_if(not disk_path.exists() or disk_path.stat().st_size == 0, f"missing hero plate {rel}")
    _fail_if(len(exp["sections"]) != 6, f"expected 6 explainer sections, found {len(exp['sections'])}")
    for idx, sec in enumerate(exp["sections"], 1):
        for theme in ("dark", "light"):
            expected_rel = f"assets/plates/explainer-2026.0033-s{idx}-{theme}.webp"
            _fail_if(sec["plate"][theme] != expected_rel, f"section {idx} {theme} plate mismatch")
            disk_path = DEIXIV_DIR / expected_rel.removeprefix("assets/")
            _fail_if(not disk_path.exists() or disk_path.stat().st_size == 0, f"missing plate {expected_rel}")
    raw_exp = EXPLAINER_PATH.read_text(encoding="utf-8")
    for bad in ("$", "\\frac", "\\mathrm", "<script", "<sup>", "<sub>"):
        _fail_if(bad in raw_exp, f"raw math/HTML artifact {bad!r} in explainer.json")
    _fail_if(not exp["analogy"]["whereItStops"], "missing analogy.whereItStops")
    _fail_if(len(exp["provedVsOpen"]["notProved"]) < 7, "missing explicit wet-lab boundary entries")
    _fail_if(len(exp["diagrams"]) != 2, "expected 2 diagram primitives")


def test_claims_and_bibtex_integrity() -> None:
    claims_txt = CLAIMS_PATH.read_text(encoding="utf-8")
    tex_txt = TEX_PATH.read_text(encoding="utf-8")
    bib_txt = BIB_PATH.read_text(encoding="utf-8")

    for marker in (
        "C-LEAN-01",
        "C-LEAN-02",
        "C-LEAN-03",
        "C-LEAN-04",
        "C-LEAN-05",
        "C-LEAN-06",
        "C-NUM-V38D-S1",
        "C-NUM-V38D-S2",
        "C-NUM-V38D-S3",
        "C-NUM-V38E-S1",
        "C-NUM-V38E-S2",
        "C-NUM-V38F-S1",
        "C-NUM-V38F-S2",
        "C-NUM-V38F-S3",
        "C-NUM-V38F-S4",
        "C-NUM-V38G-S1",
        "C-NUM-V38G-S2",
        "C-NUM-V38G-S3",
        "C-BOUND-02",
        "C-BOUND-03",
        "C-BOUND-04",
        "C-BOUND-05",
        "C-BOUND-06",
        "C-BOUND-07",
        "C-BOUND-09",
        "C-BOUND-10",
        "C-BOUND-11",
        "C-BOUND-12",
        "C-BOUND-13",
        "C-BOUND-14",
        "C-BOUND-15",
        "safeL3",
        "iqcBound",
        "CellProposal",
    ):
        _fail_if(marker not in claims_txt, f"missing claim id {marker}")

    cited = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex_txt):
        for k in grp.split(","):
            cited.add(k.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    missing = cited - bib_keys
    _fail_if(bool(missing), f"citations missing from refs.bib: {sorted(missing)}")


def test_stealth_hygiene_zero_restricted_hits() -> None:
    text_exts = {".tex", ".bib", ".json", ".yaml", ".yml", ".py", ".lean", ".md", ".txt"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "Makefile" or path.suffix.lower() in text_exts:
            low = path.read_text(encoding="utf-8", errors="ignore").lower()
            for length in _BLOCKED_SUB_LENGTHS:
                for i in range(len(low) - length + 1):
                    chunk = low[i : i + length]
                    digest = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                    _fail_if(digest in _BLOCKED_SUB_SHA256, f"restricted substring match in {path.relative_to(ROOT)} (len={length})")
            for word in re.findall(r"[a-z0-9_-]+", low):
                digest = hashlib.sha256(word.encode("utf-8")).hexdigest()
                _fail_if(digest in _BLOCKED_WORD_SHA256, f"restricted word match in {path.relative_to(ROOT)}")

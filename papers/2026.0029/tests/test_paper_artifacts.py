"""Fail-closed artifact, parity, and stealth tests for deixiv:2026.0029.

Forbidden tokens are stored strictly as SHA-256 digests so this test module
contains zero plaintext forbidden strings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "v3_4_intent_abstraction_receipt.json"
LEAN_PATH = ROOT / "code" / "data" / "IntentCausalAbstraction.lean"
META_PATH = ROOT / "deixiv" / "metadata.json"
EXPLAINER_PATH = ROOT / "deixiv" / "explainer.json"
PLATES_SPEC_PATH = ROOT / "scripts" / "generate_plates_spec.json"
PDF_PATH = ROOT / "paper" / "main.pdf"
TEX_PATH = ROOT / "paper" / "main.tex"

EXPECTED_RECEIPT_CANONICAL_SHA = "b67114b6bca49b1abb81aefb81ba517452f09ab4fc853681ddd6ac45d3907ee7"
EXPECTED_RECEIPT_FILE_SHA = "7d9731bfd949bade8442f340ab42d13ff279d929cf3584c515af4dbaeaced635"
EXPECTED_LEAN_FILE_SHA = "65f8a5f09a68725172356c4167580fdd097033d23389f929f704eccbc2c5ab6b"

# SHA-256 digests (lowercase UTF-8) of tokens disallowed anywhere in the paper repo.
FORBIDDEN_TOKEN_HASHES: frozenset[str] = frozenset({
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
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    count = len(groups)
    if w.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def _fk_grade(text: str) -> float:
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sentences or not words:
        return 0.0
    syls = sum(_count_syllables(w) for w in words)
    return 0.39 * (len(words) / len(sentences)) + 11.8 * (syls / len(words)) - 15.59


def test_receipt_and_lean_hashes_match() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    if receipt["canonical_sha256"] != EXPECTED_RECEIPT_CANONICAL_SHA:
        raise AssertionError("Canonical SHA-256 mismatch")
    if _sha256_file(RECEIPT_PATH) != EXPECTED_RECEIPT_FILE_SHA:
        raise AssertionError("Receipt file SHA-256 mismatch")
    if _sha256_file(LEAN_PATH) != EXPECTED_LEAN_FILE_SHA:
        raise AssertionError("Lean source SHA-256 mismatch")
    if receipt["verify_twice_identical"] is not True:
        raise AssertionError("verify_twice_identical must be true")


def test_metadata_matches_receipt() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta["deixiv_id"] != "deixiv:2026.0029":
        raise AssertionError("Wrong deixiv_id")
    if meta["receipts_canonical_sha256"] != EXPECTED_RECEIPT_CANONICAL_SHA:
        raise AssertionError("metadata canonical SHA mismatch")
    if meta["lean_theorem_count"] != receipt["lean_verification"]["theorem_count"]:
        raise AssertionError("Lean theorem count mismatch")
    if meta["lean_zero_axiom_count"] != receipt["lean_verification"]["zero_axiom_theorem_count"]:
        raise AssertionError("Lean zero-axiom count mismatch")
    if not PDF_PATH.exists() or PDF_PATH.stat().st_size < 100_000:
        raise AssertionError("Compiled PDF missing or unexpectedly small")


def test_explainer_and_plates_spec() -> None:
    exp = json.loads(EXPLAINER_PATH.read_text(encoding="utf-8"))
    spec = json.loads(PLATES_SPEC_PATH.read_text(encoding="utf-8"))
    required = {
        "paperId", "headline", "tldr", "heroPlate", "analogy",
        "sections", "diagrams", "provedVsOpen", "glossary",
    }
    if not required.issubset(exp.keys()):
        raise AssertionError(f"Missing explainer keys: {required - set(exp.keys())}")
    if not exp["analogy"].get("whereItStops"):
        raise AssertionError("Missing analogy.whereItStops")
    if len(exp["diagrams"]) != 2 or len({d["primitive"] for d in exp["diagrams"]}) != 2:
        raise AssertionError("Need exactly 2 distinct diagram primitives")
    for plate in [exp["heroPlate"], *(s["plate"] for s in exp["sections"])]:
        for theme in ("dark", "light"):
            if not plate[theme].endswith(f"-{theme}.webp"):
                raise AssertionError("Missing themed artwork")
    if spec["plate_count"] != 14 or len(spec["plates"]) != 7:
        raise AssertionError("Expected 7 slots x 2 themes = 14 plate specs")
    body = " ".join(p for s in exp["sections"] for p in s["paragraphs"])
    if "\\" in body or "$$" in body:
        raise AssertionError("Raw LaTeX found in explainer body")
    fk = _fk_grade(body)
    if fk > 10.2:
        raise AssertionError(f"Explainer FK grade {fk:.2f} exceeds 10.2 ceiling")


def test_no_latex_comments_in_main_tex() -> None:
    for idx, line in enumerate(TEX_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("%"):
            raise AssertionError(f"Comment line found in main.tex:{idx}")
        if re.search(r"(?<!\\)%", line):
            raise AssertionError(f"Inline LaTeX comment found in main.tex:{idx}")


def test_no_forbidden_tokens_by_hash() -> None:
    suffixes = {".tex", ".bib", ".yaml", ".yml", ".json", ".py", ".lean", ".md", ".txt"}
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if path.name == "test_paper_artifacts.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        checked += 1
        # Check exact lowercase word tokens and path/prefix fragments via SHA-256.
        for tok in set(re.findall(r"[a-z0-9/_-]+", text)):
            if hashlib.sha256(tok.encode("utf-8")).hexdigest() in FORBIDDEN_TOKEN_HASHES:
                raise AssertionError(f"Disallowed token digest match in {path.relative_to(ROOT)}")
    if checked < 8:
        raise AssertionError("Too few files checked in stealth scan")

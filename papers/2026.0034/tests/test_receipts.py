"""Fail-closed receipt, Lean, Pandoc, and stealth integrity tests for deixiv:2026.0034."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# SHA-256 digests of forbidden lowercased tokens (no plaintext restricted literals in tests).
STEALTH_TOKEN_SHA256: tuple[tuple[int, str], ...] = (
    (4, "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5"),
    (7, "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b"),
    (5, "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68"),
    (6, "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a"),
    (12, "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4"),
    (4, "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd"),
    (4, "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777"),
    (5, "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4"),
    (4, "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac"),
    (8, "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a"),
    (8, "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74"),
    (4, "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622"),
    (6, "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864"),
    (13, "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8"),
    (3, "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae"),
    (7, "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d"),
    (6, "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2"),
    (7, "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348"),
)

EXTRA_TAG_SHA256: frozenset[str] = frozenset(
    {
        "4f64b459225b7a1ba6b3589a31f1533bdb99ba4a0cec7765ad62525df8cf7f8e",
        "35cae70fff0dcc77c69f8c62825fde0aca7e530caa5250966c8ee09ca92b2a5e",
        "b75d5a3aa7df307534da9f257e4cc3ff8fa6928e70b8d35955ca164e1feb8c5f",
    }
)

EXPECTED_CANONICAL: dict[str, str] = {
    "9a": "ffd63d085946f0a4cdddb4d5b9ca4f7d96ded0ab835a3edcd46cda0a439db305",
    "9b": "4e0313e05b5aa5500150693c1b9dd8eea159236c42e43ec0b02ee793d0ee7743",
    "9c": "a7e68bf59b89173b5b400f816ad316ca50b8ea8c2f64ed25c7d0e3873cd65223",
    "9d": "e0844d904fdbd47581e9e05179156e81f29515cc0c1a70621d1bfa67ea8e4025",
    "9e": "5933014766ed0d69487aa940478c724893f3066d4c06fbc31dc11847507a1183",
    "9f": "09797e27580bccea85e21a23f24d2feba9f3b48bee5d72a0b0be12cbb8b647a5",
}

TEXT_EXTENSIONS: frozenset[str] = frozenset({".py", ".tex", ".bib", ".yaml", ".yml", ".json", ".lean", ".md", ".txt"})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_timing(v)
            for k, v in obj.items()
            if "wall" not in k and "seconds" not in k and "elapsed" not in k and "duration" not in k
        }
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


def _canonical_digest(track: str, receipt: dict[str, Any]) -> str:
    if track in {"9a", "9b", "9f"}:
        drop = {"canonical_sha256", "run_1_sha256", "run_2_sha256", "verify_twice_identical", "runtime_note"}
        payload = {k: v for k, v in receipt.items() if k not in drop}
    elif track == "9c":
        drop = {"canonical_sha256", "verify_twice_identical", "total_wall_seconds"}
        payload = _strip_timing({k: v for k, v in receipt.items() if k not in drop})
    elif track == "9d":
        payload = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    elif track == "9e":
        drop = {"canonical_sha256", "verify_twice_identical"}
        payload = {k: v for k, v in receipt.items() if k not in drop}
    else:
        raise ValueError(f"Unknown track {track}")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_six_receipts_and_canonical_digests() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    _require(len(manifest["receipts"]) == 6, "Expected exactly 6 receipts in manifest")
    _require(manifest["total_lean_theorems"] == 191, "Expected 191 total Lean theorems")
    seen_tracks: set[str] = set()
    for entry in manifest["receipts"]:
        t = entry["track"].lower()
        seen_tracks.add(t)
        rpath = ROOT / entry["file"]
        _require(rpath.is_file(), f"Missing receipt {rpath}")
        _require(_sha256_file(rpath) == entry["sha256"], f"File SHA mismatch for {entry['file']}")
        data = json.loads(rpath.read_text(encoding="utf-8"))
        _require(data.get("verify_twice_identical") is True, f"verify_twice_identical not True on {t}")
        _require(data["canonical_sha256"] == EXPECTED_CANONICAL[t], f"Unexpected canonical SHA on {t}")
        _require(_canonical_digest(t, data) == EXPECTED_CANONICAL[t], f"Recomputed canonical SHA mismatch on {t}")
    _require(seen_tracks == set(EXPECTED_CANONICAL.keys()), "Missing tracks in manifest")


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    return re.sub(r"--[^\n]*", "", no_block)


def test_six_lean_files_byte_verified_and_clean() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    thm_sum = 0
    for entry in manifest["receipts"]:
        lpath = ROOT / entry["leanFile"]
        _require(lpath.is_file(), f"Missing Lean file {lpath}")
        _require(_sha256_file(lpath) == entry["leanSha256"], f"Lean SHA mismatch for {entry['leanFile']}")
        code = _strip_lean_comments(lpath.read_text(encoding="utf-8"))
        _require(not re.search(r"\bsorry\b", code), f"sorry found in {lpath.name}")
        _require(not re.search(r"\badmit\b", code), f"admit found in {lpath.name}")
        _require(not re.search(r"\bnative_decide\b", code), f"native_decide found in {lpath.name}")
        _require(not re.search(r"\bFloat\b", code), f"Float found in {lpath.name}")
        thm_sum += int(entry["leanTheorems"])
    _require(thm_sum == 191, f"Expected 191 flagship Lean theorems, got {thm_sum}")

    audit_path = ROOT / "lean" / "lean_theorem_audit_manifest.json"
    _require(audit_path.is_file(), f"Missing {audit_path}")
    _require(_sha256_file(audit_path) == manifest["lean_audit_manifest_sha256"], "Lean audit manifest SHA mismatch")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    totals = audit["totals"]
    _require(totals["source_theorem_declarations_total"] == 293, f"Expected 293 total decls, got {totals}")
    _require(totals["public_declarations"] == 244, f"Expected 244 public decls, got {totals}")
    _require(totals["private_helper_declarations"] == 49, f"Expected 49 private helpers, got {totals}")
    _require(totals["public_helper_declarations"] == 53, f"Expected 53 public helpers, got {totals}")
    _require(totals["flagship_theorems"] == 191, f"Expected 191 flagship decls, got {totals}")
    _require(totals["live_exhaustive_public_axiom_audited"] == 244, f"Expected 244 live audited, got {totals}")

    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    for t in audit["tracks"]:
        _require(t["lake_build_exit_code"] == 0, f"lake build failed for {t['track']}")
        _require(t["axiom_audit_exit_code"] == 0, f"axiom audit failed for {t['track']}")
        _require(t["sorry_count"] == 0 and t["admit_count"] == 0 and t["native_decide_count"] == 0 and t["float_count"] == 0, f"hygiene failure in {t['track']}")
        _require(_sha256_file(ROOT / t["lean_file"]) == t["sha256"], f"Lean file SHA drift in manifest for {t['track']}")
        c = t["counts"]
        _require(c["live_exhaustive_public_axiom_audited"] == c["public_declarations"], f"Incomplete public audit in {t['track']}")
        if t["track"] == "V3-9F":
            _require(c["flagship_theorems"] == 73 and c["live_exhaustive_public_axiom_audited"] == 73, "V3-9F must be 73/73 audited")
        for decl in t["declarations"]:
            if decl["visibility"] != "private":
                _require(decl["live_axiom_audited"] is True, f"Unaudited public decl {decl['fq_name']}")
                _require(set(decl["axioms"]).issubset(allowed_axioms), f"Non-standard axiom on {decl['fq_name']}: {decl['axioms']}")


def test_figures_pdf_and_explainer_present() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["figures"].items():
        fpath = ROOT / "deixiv" / name
        _require(fpath.is_file(), f"Missing figure {fpath}")
        _require(_sha256_file(fpath) == expected, f"Figure SHA mismatch for {name}")
    _require((ROOT / "paper" / "main.pdf").is_file(), "Missing paper/main.pdf")
    _require((ROOT / "deixiv" / "main.pdf").is_file(), "Missing deixiv/main.pdf")
    _require(_sha256_file(ROOT / "paper" / "main.pdf") == _sha256_file(ROOT / "deixiv" / "main.pdf"), "PDF copies diverge")

    exp = json.loads((ROOT / "deixiv" / "explainer.json").read_text(encoding="utf-8"))
    _require(exp["paperId"] == "2026.0034", "Wrong explainer paperId")
    _require(len(exp["sections"]) == 6, "Expected 6 explainer sections")
    _require("hero-dark" in exp["heroPlate"]["dark"] and "hero-light" in exp["heroPlate"]["light"], "Bad hero plate paths")
    for idx, sec in enumerate(exp["sections"], start=1):
        _require(f"-s{idx}-dark.webp" in sec["plate"]["dark"], f"Bad s{idx} dark plate path")
        _require(f"-s{idx}-light.webp" in sec["plate"]["light"], f"Bad s{idx} light plate path")


def test_pandoc_zero_stderr_and_zero_raw_math() -> None:
    proc = subprocess.run(
        ["pandoc", "--from=latex", "--to=html5", "--mathml", "main.tex"],
        cwd=ROOT / "paper",
        capture_output=True,
        text=True,
        check=True,
    )
    _require(proc.stderr.strip() == "", f"Pandoc stderr not empty: {proc.stderr}")
    raw_spans = re.findall(r'class="math [^"]*"[^>]*>.*?\\', proc.stdout, re.S)
    _require(len(raw_spans) == 0, f"Found {len(raw_spans)} raw LaTeX math spans in Pandoc output")


def test_companion_extensions_and_lean_proofs() -> None:
    manifest = json.loads((ROOT / "code" / "data" / "receipt_manifest.json").read_text(encoding="utf-8"))
    exts = manifest["companion_extensions"]
    _require(len(exts) == 2, f"Expected 2 companion extensions, got {len(exts)}")
    for ext in exts:
        rpath = ROOT / ext["file"]
        _require(rpath.is_file(), f"Missing extension receipt {rpath}")
        _require(_sha256_file(rpath) == ext["sha256"], f"SHA mismatch on {ext['file']}")
        data = json.loads(rpath.read_text(encoding="utf-8"))
        _require(data.get("verify_twice_identical") is True, f"verify_twice_identical not True on {ext['id']}")
        drop = {"canonical_sha256", "run_1_sha256", "run_2_sha256", "verify_twice_identical", "runtime_note"}
        recomp = hashlib.sha256(
            json.dumps({k: v for k, v in data.items() if k not in drop}, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        _require(recomp == ext["canonicalSha256"] == data["canonical_sha256"], f"Canonical SHA mismatch on {ext['id']}")
        lpath = ROOT / ext["leanFile"]
        _require(lpath.is_file(), f"Missing extension Lean file {lpath}")
        _require(_sha256_file(lpath) == ext["leanSha256"], f"Lean SHA mismatch on {ext['leanFile']}")
        code = _strip_lean_comments(lpath.read_text(encoding="utf-8"))
        _require(not re.search(r"\b(sorry|admit|native_decide|Float)\b", code), f"Lean hygiene failure in {lpath.name}")
        pubs = re.findall(r"^(?:@\S+\s+)*theorem\s+\w+", code, flags=re.M)
        _require(len(pubs) == ext["leanPublicTheorems"], f"Expected {ext['leanPublicTheorems']} public theorems in {lpath.name}, got {len(pubs)}")


def test_stealth_scan_zero_hits_across_package() -> None:
    # Match token-bounded identifiers and paths (avoiding false hits like "bottom"/"bbox_to_anchor")
    # matching the 2026.0032 integrity-test convention.
    digests: set[str] = {digest for _, digest in STEALTH_TOKEN_SHA256} | set(EXTRA_TAG_SHA256)

    files_checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        files_checked += 1
        tokens = set(re.findall(r"[a-z0-9_/-]+", text))
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            _require(h not in digests, f"Stealth token hash hit in {path.relative_to(ROOT)}")
        # Also check hyphen/underscore-split subtokens so compound names cannot hide restricted words.
        for tok in tokens:
            for part in re.split(r"[_/-]+", tok):
                if not part:
                    continue
                hp = hashlib.sha256(part.encode("utf-8")).hexdigest()
                _require(hp not in digests, f"Stealth subtoken hash hit in {path.relative_to(ROOT)}")
    _require(files_checked >= 15, f"Too few files scanned: {files_checked}")

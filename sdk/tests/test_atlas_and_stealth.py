"""Verify bundled atlas schema integrity and public package standalone invariants."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from glassbrain.atlas import load_atlas_reference

# SHA-256 digests of lowercase internal identifiers that must never appear in the public SDK.
# No plaintext forbidden strings are stored in this repository.
_FORBIDDEN_TOKEN_SHA256 = frozenset(
    {
        "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
        "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
        "1ce01399d15e1fc130e62a414b742405de8d9e8c38761905e7ebff214f6ed308",
        "4b72c5da6b7a65da9dbc91d9b92d13d9ff515f05fb7bc7a5b5bdb6cae5df3b85",
        "649379ff9431ca90a9217c73c206fda4be4debde1df0be453aacced77329e0dd",
        "31d1b3d540ecf85228db7797efbe7d198ec5406abd3f6e64f27f684e9a312d29",
        "ae780684e949c21952aaf03a2ac393faafa8f538364ce53d2fd333d4dd37a7a0",
        "082eb8b83f7642e3e7cfcbe8cb9f6904eb46ddd48e5453679d90a1b8af53bbe6",
        "bd95915c88d043e79997f4f4adceb471bcf848a692029b75d86cd9b782167a56",
        "0b2319dc1ccf78038936020d8eeef539ed8a6485fc6b9eb7826225a5276393b2",
        "2b1004b07f3cd04301139a25c29999d66e17102914ad404e3c41668066c511d5",
        "4e92d34de654aae7b679219e36ad112c660e86d2e37715937e89a786d20c16dc",
        "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
        "6037c4985ebae0908016bda441e857d9b0f00ccf38a7333d509ad5a63db6ab85",
    }
)


def _iter_public_files(root: Path) -> list[Path]:
    skip_dirs = {".pytest_cache", "__pycache__", ".ruff_cache", ".venv", "venv", "dist", "build"}
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix in {".pyc", ".whl"} or ".egg-info" in str(path):
            continue
        out.append(path)
    return out


def test_atlas_reference_loads_and_matches_expected_coverage() -> None:
    atlas = load_atlas_reference()
    assert atlas["schema_version"] == "AtlasReferenceV1"
    assert len(atlas["llm_scaling_ladder"]) == 8
    assert len(atlas["multimodal_and_embodied"]) >= 6
    names = [row["model"] for row in atlas["llm_scaling_ladder"]]
    assert "Qwen3.5-0.8B" in names
    assert "DeepSeek-V3.2" in names
    assert "Amazon-FMR/Ergo-1.1T" in names
    for row in atlas["llm_scaling_ladder"]:
        assert 0.0 <= row["linear_decode_acc"] <= 1.0
        assert 0.0 <= row["sae_decode_acc"] <= 1.0
        assert 0.0 <= row["sign_flip_rate"] <= 1.0
        if row["theta_deg"] is not None:
            assert 0.0 <= row["theta_deg"] <= 180.0


def test_no_machine_local_home_paths_in_package() -> None:
    root = Path(__file__).resolve().parents[1]
    slash = chr(47)
    markers = (f"{slash}Users{slash}", f"{slash}home{slash}")
    hits: list[str] = []
    for path in _iter_public_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(m in text for m in markers):
            hits.append(str(path.relative_to(root)))
    assert hits == [], f"Machine-local paths found in: {hits}"
    # Confirm bundled JSON is valid UTF-8 and strictly parseable.
    data_path = root / "src" / "glassbrain" / "data" / "atlas_reference.json"
    parsed = json.loads(data_path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "AtlasReferenceV1"


def test_stealth_sha256_hashed_denylist() -> None:
    """Confirm zero forbidden internal identifiers exist anywhere in the public SDK."""
    root = Path(__file__).resolve().parents[1]
    token_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
    hits: list[tuple[str, str]] = []
    for path in _iter_public_files(root):
        if path.suffix not in {".py", ".md", ".toml", ".json", ".txt", ".cfg", ".ini"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in token_re.finditer(text):
            tok = match.group(0).lower()
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            if digest in _FORBIDDEN_TOKEN_SHA256:
                hits.append((str(path.relative_to(root)), digest[:12]))
            # Also inspect underscore/hyphen split subtokens.
            for sub in re.split(r"[_-]+", tok):
                if not sub:
                    continue
                sub_digest = hashlib.sha256(sub.encode("utf-8")).hexdigest()
                if sub_digest in _FORBIDDEN_TOKEN_SHA256:
                    hits.append((str(path.relative_to(root)), sub_digest[:12]))
    assert hits == [], f"Forbidden hashed identifier hits: {hits}"

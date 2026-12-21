"""Deterministic receipt parity, figure presence, and stealth checks for deixiv:2026.0021."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "op5_kfac_kuranishi_receipt.json"
EXPECTED_CANONICAL_SHA = "18b95da44e017e0e47de159a210c23da042a256fd0803fba86d60e4d7d1d814e"
EXPECTED_FILE_SHA = "6e824ea0d0206df96e2df40cb223f72741afbbd5dfaac8dfeb1fe27b9b054088"
EXPECTED_LEAN_SHA = "5677a95bb07f537d5fd22edcabaa7e641114b572298477a11e26ea8b434f1687"

# SHA-256 digests of forbidden lowercase identifiers/prefixes (keeps test file stealth-clean)
FORBIDDEN_WORD_HASHES = frozenset({
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
    "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
    "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
    "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
    "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
    "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
    "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
})
FORBIDDEN_PREFIX_HASHES: dict[int, frozenset[str]] = {
    5: frozenset({
        "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68",
        "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
    }),
    6: frozenset({
        "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
    }),
    8: frozenset({
        "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a",
    }),
    13: frozenset({
        "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
    }),
}


def _has_forbidden_token(txt: str) -> str | None:
    low = txt.lower()
    for m in re.finditer(r"[a-z0-9_]+", low):
        tok = m.group(0)
        if hashlib.sha256(tok.encode("utf-8")).hexdigest() in FORBIDDEN_WORD_HASHES:
            return f"word@{m.start()}"
    for length, digests in FORBIDDEN_PREFIX_HASHES.items():
        for i in range(max(0, len(low) - length + 1)):
            if hashlib.sha256(low[i : i + length].encode("utf-8")).hexdigest() in digests:
                return f"prefix{length}@{i}"
    return None


def test_receipt_hashes_and_gate() -> None:
    raw = RECEIPT_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_FILE_SHA
    data = json.loads(raw.decode("utf-8"))
    assert data["canonical_sha256"] == EXPECTED_CANONICAL_SHA
    assert data["verify_twice_identical"] is True
    payload = data["payload"]
    assert payload["lean_formalization"]["source_sha256"] == EXPECTED_LEAN_SHA
    assert payload["lean_formalization"]["public_theorem_count"] == 46
    assert payload["lean_formalization"]["private_helper_count"] == 3
    assert all(payload["verification_gate"].values())


def test_frontier_receipt_and_table() -> None:
    path = "code/data/frontier_scaleup_0021_oas_kfac_merge_14b.json"
    raw = (ROOT / path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "0c7f90abf93cc8c59dff46ffc825eca3e8db3b2d673ad727c9b0e06db6115e2d"
    meta = json.loads((ROOT / "deixiv/metadata.json").read_text())
    assert meta["receipts"] == [
        {"path": str(RECEIPT_PATH.relative_to(ROOT)), "sha256": EXPECTED_FILE_SHA},
        {"path": path, "sha256": digest},
    ]
    data = json.loads(raw)
    payload = data["payload"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == data["canonical_sha256"]
    assert payload["smoke"] is False
    merge, = payload["benchmark"]["per_model"]["Qwen/Qwen3-14B"]["merges"]
    assert merge["cholesky_certified_spd"] is True
    macros = (ROOT / "paper/generated_macros.tex").read_text()
    for arm in merge["arms"].values():
        assert arm["task_acc"] == 0.0
        assert f'{arm["symmetric_kl"]} & {arm["hidden_interference"]} & 0.0' in macros


def test_zero_regression_primary_metrics() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    agg = data["payload"]["benchmark"]["cross_model_aggregate_all"]
    gated = agg["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]
    oas = agg["arms_vs_naive_linear"]["oas_kfac_whitened_kuranishi"]
    assert gated["hidden_interference_vs_linear"]["n_improved"] == 52
    assert gated["hidden_interference_vs_linear"]["n_regressed"] == 0
    assert gated["cosine_tearing_vs_linear"]["n_improved"] == 52
    assert gated["symmetric_kl_vs_linear"]["n_improved"] == 39
    assert oas["hidden_interference_vs_linear"]["n_improved"] == 52
    assert oas["hidden_interference_vs_linear"]["n_regressed"] == 0
    assert oas["mean_edit_cosine_retention"] == 1.0


def test_generated_outputs_and_metadata_parity() -> None:
    meta = json.loads((ROOT / "deixiv" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "2026.0021"
    assert meta["receipts_canonical_sha256"] == EXPECTED_CANONICAL_SHA
    assert meta["lean_theorem_count"] == 46
    assert (ROOT / "paper" / "generated_macros.tex").is_file()
    assert (ROOT / "paper" / "main.pdf").is_file()
    assert (ROOT / "deixiv" / "explainer.json").is_file()
    assert (ROOT / "scripts" / "generate_plates_spec.json").is_file()
    for idx in range(1, 5):
        assert (ROOT / "paper" / "figures" / f"fig{idx}.pdf").stat().st_size > 1000
        assert (ROOT / "deixiv" / f"fig{idx}.png").stat().st_size > 5000


def test_stealth_clean_across_text_artifacts() -> None:
    hits: list[str] = []
    text_exts = {".tex", ".bib", ".yaml", ".yml", ".json", ".py", ".md"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_exts:
            continue
        if path == Path(__file__).resolve():
            continue
        if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        txt = path.read_text(encoding="utf-8")
        hit = _has_forbidden_token(txt)
        if hit is not None:
            hits.append(f"{path.relative_to(ROOT)}:{hit}")
    assert not hits, f"Stealth violations detected: {hits[:10]}"

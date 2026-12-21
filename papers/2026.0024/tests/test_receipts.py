"""Invariant & receipt verification tests for deixiv:2026.0024."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "code" / "data"
DEIXIV = ROOT / "deixiv"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_receipts_verify_twice_identical() -> None:
    op8 = _load(DATA / "op8_scale_transfer_receipt.json")
    h22 = _load(DATA / "h2_2_developmental_slt_receipt.json")
    h25 = _load(DATA / "h2_5_gauge_equiv_receipt.json")
    s1 = _load(DATA / "seal1_clock_tournament_receipt.json")
    assert op8["verify_twice_identical"] is True
    assert h22["verify_twice_identical"] is True
    assert h25["determinism"]["verify_twice_identical"] is True
    assert s1["verify_twice_identical"] is True


def test_seal1_tournament_invariants() -> None:
    s1 = _load(DATA / "seal1_clock_tournament_receipt.json")
    t = s1["deterministic_payload"]["tournament"]
    spread = t["grok_step_50_spread"]
    assert spread["n_transitioning"] == 16
    assert spread["min_grok_step_50"] == 400
    assert spread["max_grok_step_50"] == 4300
    eta = t["detectors_all"]["eta_spec"]
    assert eta["all_causality_verified"] is True
    assert eta["null_false_positives"] == 0
    assert eta["n_null"] == 8
    assert eta["strict_early_warning_rate"] == 1.0
    assert abs(eta["spearman_alarm_vs_grok50"] - 0.9431155115467079) < 1e-9
    assert abs(eta["partial_spearman_ctrl_inv_lr_wd"] - (-0.021429316541645753)) < 1e-9
    assert t["verdicts_all"]["eta_spec"] == "BEATS_CLOCK"
    lam = t["detectors_all"]["lambda_spec_oas"]
    assert lam["null_fpr"] == 1.0
    assert lam["partial_spearman_ctrl_inv_lr_wd"] > 0.47
    cliff = t["detectors_all"]["f_plaq_rolling_cliff"]
    assert cliff["null_false_positives"] == 0
    assert cliff["median_lead_steps"] == 0.0


def test_metadata_matches_receipt_sha256() -> None:
    meta = _load(DEIXIV / "metadata.json")
    for key, fname in [
        ("op8", "op8_scale_transfer_receipt.json"),
        ("h2_2", "h2_2_developmental_slt_receipt.json"),
        ("h2_5", "h2_5_gauge_equiv_receipt.json"),
        ("seal1", "seal1_clock_tournament_receipt.json"),
    ]:
        p = DATA / fname
        d = _load(p)
        assert meta["receipts_sha256"][f"{key}_canonical"] == d["canonical_sha256"]
        assert meta["receipts_sha256"][f"{key}_file"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_lean_audit_totals_zero_sorry_zero_axioms() -> None:
    lean = _load(DATA / "lean_audit_summary.json")
    assert lean["totals"]["explicit_public_theorems"] == 203
    assert lean["totals"]["private_helper_theorems"] == 1
    assert lean["totals"]["sorry_count"] == 0
    assert lean["totals"]["custom_axiom_count"] == 0
    assert lean["files"]["op8"]["explicit_public_theorems"] == 57
    assert lean["files"]["h2_2"]["explicit_public_theorems"] == 82
    assert lean["files"]["h2_5"]["explicit_public_theorems"] == 64


def test_stealth_tokens_absent_from_paper_and_metadata() -> None:
    import re
    # SHA-256 digests of forbidden lowercase strings (zero plaintext terms stored).
    raw_banned_hashes = {
        (4, "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac"),
        (4, "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622"),
        (5, "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4"),
        (5, "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68"),
        (6, "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a"),
        (6, "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2"),
        (6, "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864"),
        (7, "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d"),
        (7, "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b"),
        (8, "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74"),
        (8, "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a"),
        (12, "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4"),
        (13, "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8"),
    }
    raw_lengths = sorted({length for length, _ in raw_banned_hashes})
    word_banned_hashes = {
        "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
        "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
        "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
        "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    }
    targets = [
        ROOT / "paper" / "main.tex",
        ROOT / "paper" / "references.bib",
        ROOT / "paper" / "generated_macros.tex",
        ROOT / "CLAIMS.yaml",
        DEIXIV / "metadata.json",
        DEIXIV / "explainer.json",
        DEIXIV / "citation.bib",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        for length in raw_lengths:
            for i in range(0, max(0, len(text) - length + 1)):
                sub = text[i : i + length]
                digest = hashlib.sha256(sub.encode("utf-8")).hexdigest()
                assert (length, digest) not in raw_banned_hashes, (
                    f"Forbidden stealth substring digest matched in {path.name}"
                )
        for tok in set(re.findall(r"[a-z0-9_-]+", text)):
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            assert digest not in word_banned_hashes, (
                f"Forbidden stealth word digest matched in {path.name}"
            )

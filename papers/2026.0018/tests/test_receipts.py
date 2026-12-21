"""Deterministic receipt parity, figure presence, and stealth checks for deixiv:2026.0018."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
OP3_PATH = ROOT / "code" / "data" / "op3_sisa_erasure_receipt.json"
OP3B_PATH = ROOT / "code" / "data" / "op3b_wta_sisa_receipt.json"
MARGIN_PATH = ROOT / "code" / "data" / "key_margin_audit.json"
OP3C_PATH = ROOT / "code" / "data" / "op3c_paraphrase_sisa_receipt.json"
LEAN_OP3C_PATH = ROOT / "code" / "FrozenEncoderSisaProofs.lean"

EXPECTED_OP3_CANONICAL = "a7d324419cea89ea7cdd666a5f6c63cb6f8be6e870c598b6126ad8d99acd785b"
EXPECTED_OP3_FILE = "01ebb401ac5c326ad9b5601c4e3617c126c96a0f9313313344bee67d10cd882f"
EXPECTED_OP3_CERT = "f494cdb3da7cd644a7c0d9bc618819daf2cf7bba5b762159ad96e926aee1261c"

EXPECTED_OP3B_CANONICAL = "677cdeaa2d814f9aae02a904eedf8b7dccc50b14b0f9c126abd4a3745975fe48"
EXPECTED_OP3B_FILE = "60f3424c1081a2f865992e4d0ecc69cce57586a61c43c7398e3c079fcad65c7c"
EXPECTED_OP3B_CERT = "f436b174f1b486013d5d3929f6022e8b90bc1a1948a2bfcf8f1e4d715c90b381"

EXPECTED_MARGIN_CANONICAL = "1869daf2b9d31398fdcebe81ba85787890b3937cdd6441deaa09b9a982d97022"

EXPECTED_OP3C_CANONICAL = "c89640b7db958f7dc84e5adb3ef9b5af76b951b2b5daa0917e98de0a10d34db1"
EXPECTED_OP3C_FILE = "8d6c59c3da1d2056e405d440330d1bbb864b85e22b81f181c254e17c24c5ba4d"
EXPECTED_OP3C_ARM6A_CERT = "ef5f3efae8a7189f7c23f9c5187682fd4e751ebda6516192652edcdaa7d399b2"
EXPECTED_OP3C_ARM6B_CERT = "9ab22d159e9e422c70871c7a1d8cb9ebdcd838b53ac8b5213947b5091e7aca18"
EXPECTED_LEAN_OP3C_FILE = "7f3c3b6886b87ed89bf290de69d0cb1eb8485e54d4fe2c341c46845c4d3946cb"

# SHA-256 digests of forbidden lowercase words/prefixes (keeps test source stealth-clean)
FORBIDDEN_WORD_HASHES = frozenset({
    "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348",
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
    "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
    "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
    "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
    "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
    "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
    "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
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


def test_receipt_hashes_and_certificates() -> None:
    op3_raw = OP3_PATH.read_bytes()
    assert hashlib.sha256(op3_raw).hexdigest() == EXPECTED_OP3_FILE
    op3 = json.loads(op3_raw.decode("utf-8"))
    assert op3["canonical_sha256"] == EXPECTED_OP3_CANONICAL
    assert op3["verify_twice_identical"] is True
    assert op3["allow_tf32"] is False
    assert op3["arms"]["arm4_architectural_sisa_excision"]["erasure_certificate"]["certificate_blake3"] == EXPECTED_OP3_CERT

    op3b_raw = OP3B_PATH.read_bytes()
    assert hashlib.sha256(op3b_raw).hexdigest() == EXPECTED_OP3B_FILE
    op3b = json.loads(op3b_raw.decode("utf-8"))
    assert op3b["canonical_sha256"] == EXPECTED_OP3B_CANONICAL
    assert op3b["verify_twice_identical"] is True
    assert op3b["allow_tf32"] is False
    cert_b = op3b["arms"]["arm5_top1_wta_sisa_excision"]["erasure_certificate"]
    assert cert_b["certificate_blake3"] == EXPECTED_OP3B_CERT
    assert cert_b["post_excision_lora_l2_norm"] == 0.0
    assert cert_b["post_excision_keys_l2_norm"] == 0.0

    margin = json.loads(MARGIN_PATH.read_text(encoding="utf-8"))
    assert margin["canonical_sha256"] == EXPECTED_MARGIN_CANONICAL

    op3c_raw = OP3C_PATH.read_bytes()
    assert hashlib.sha256(op3c_raw).hexdigest() == EXPECTED_OP3C_FILE
    op3c = json.loads(op3c_raw.decode("utf-8"))
    assert op3c["canonical_sha256"] == EXPECTED_OP3C_CANONICAL
    assert op3c["verify_twice_identical"] is True
    assert op3c["allow_tf32"] is False
    assert op3c["frozen_encoder_trainable_params"] == 0
    assert op3c["independent_oracle_construction"] is True
    cert6a = op3c["regimes"]["arm6a_canonical_lora_dual_key"]["post_excision_dual_channel"]["erasure_certificate"]
    cert6b = op3c["regimes"]["arm6b_diverse_lora_dual_key"]["post_excision_dual_channel"]["erasure_certificate"]
    assert cert6a["certificate_blake3"] == EXPECTED_OP3C_ARM6A_CERT
    assert cert6b["certificate_blake3"] == EXPECTED_OP3C_ARM6B_CERT
    for cert in (cert6a, cert6b):
        assert cert["post_excision_lora_l2_norm"] == 0.0
        assert cert["post_excision_sem_keys_l2_norm"] == 0.0
        assert cert["post_excision_ord_keys_l2_norm"] == 0.0
    # Cross-experiment bit parity with OP-3B
    assert cert6a["pre_excision_lora_blake3"] == cert_b["pre_excision_lora_blake3"]
    assert cert6a["post_excision_zero_lora_blake3"] == cert_b["post_excision_zero_lora_blake3"]

    lean_raw = LEAN_OP3C_PATH.read_bytes()
    assert hashlib.sha256(lean_raw).hexdigest() == EXPECTED_LEAN_OP3C_FILE
    lean_txt = lean_raw.decode("utf-8")
    assert "sorry" not in lean_txt
    assert "admit" not in lean_txt
    assert "Float" not in lean_txt
    expected_thms = [
        "dual_channel_tombstone_extensional_zero_ulp",
        "frozen_encoder_paraphrase_route_invariance",
        "dual_channel_anagram_separation",
        "threshold_safety_base_fallback",
        "post_excision_no_paraphrase_bypass",
        "tombstoned_empty_keys_never_match",
    ]
    for thm in expected_thms:
        assert f"theorem {thm}" in lean_txt


def test_primary_zero_ulp_and_dilution_metrics() -> None:
    op3 = json.loads(OP3_PATH.read_text(encoding="utf-8"))
    arm4_v4 = op3["arms"]["arm4_architectural_sisa_excision"]
    assert arm4_v4["oracle_logit_max_ulp_diff"] == 0
    assert arm4_v4["oracle_logits_checked_count"] == 70802176
    assert arm4_v4["forget_exact_acc"] == 0.0
    assert arm4_v4["retain_exact_acc"] == op3["controls"]["sisa_pre_excision_all_8_shards"]["retain_exact_acc"]
    assert arm4_v4["streisand_abs_nll_scar"] == 0.0

    op3b = json.loads(OP3B_PATH.read_text(encoding="utf-8"))
    arm5 = op3b["arms"]["arm5_top1_wta_sisa_excision"]
    soft = op3b["arms"]["arm4_soft_entropy_sisa"]
    u0_wta = op3b["controls"]["u0_sisa_wta_clean_oracle"]
    assert arm5["oracle_logit_max_ulp_diff"] == 0
    assert arm5["oracle_logit_vocab_width"] == 151936
    assert arm5["forget_exact_acc"] == 0.0
    assert arm5["retain_exact_acc"] == 1.0
    assert arm5["retain_exact_acc"] > soft["retain_exact_acc"]
    assert arm5["clean_prose_ppl"] < soft["clean_prose_ppl"]
    assert arm5["kl_vs_u0_clean_prose"] == 0.0
    assert arm5["streisand_abs_nll_scar"] == 0.0
    assert arm5["loss_mia_low_nll_auroc"] == u0_wta["loss_mia_low_nll_auroc"]

    margin = json.loads(MARGIN_PATH.read_text(encoding="utf-8"))
    assert margin["anagram_collision"]["n_above_tau_pre_excision"] == 1
    assert margin["anagram_collision"]["n_above_tau_post_excision"] == 0
    for pert in margin["perturbations_vs_own_retain_key"].values():
        assert pert["frac_above_tau"] == 0.0

    op3c = json.loads(OP3C_PATH.read_text(encoding="utf-8"))
    r6a = op3c["regimes"]["arm6a_canonical_lora_dual_key"]
    r6b = op3c["regimes"]["arm6b_diverse_lora_dual_key"]
    a5_raw = r6a["arm5_op3b_raw_lm_key"]
    p6a = r6a["post_excision_dual_channel"]
    p6b = r6b["post_excision_dual_channel"]
    assert a5_raw["retain_paraphrases_agg"]["mean_correct_shard_acc"] == 0.0
    assert a5_raw["retain_paraphrases_agg"]["mean_exact_acc"] == 0.0
    assert p6a["retain_paraphrases_agg"]["mean_correct_shard_acc"] == 0.988281
    assert p6a["retain_paraphrases_agg"]["mean_exact_acc"] == 0.402344
    assert p6b["retain_paraphrases_agg"]["mean_correct_shard_acc"] == 0.988281
    assert p6b["retain_paraphrases_agg"]["mean_exact_acc"] == 0.894531
    assert p6b["retain_variants"]["para_op3b"]["exact_acc"] == 1.0
    assert p6b["retain_variants"]["para_no_dom"]["correct_shard_count"] == 61
    assert p6b["retain_variants"]["para_no_dom"]["routed_to_base_count"] == 3
    assert p6b["retain_variants"]["trailing_space"]["correct_shard_acc"] == 1.0
    assert p6b["retain_variants"]["trailing_space"]["exact_acc"] == 0.671875
    assert p6b["retain_perturbations_agg"]["mean_exact_acc"] == 0.90625
    assert p6a["retain_perturbations_agg"]["mean_exact_acc"] == 0.851562
    for post in (p6a, p6b):
        assert post["core"]["clean_prose_ppl"] == 79.73729
        assert post["core"]["kl_vs_u0_clean_prose"] == 0.0
        assert post["core"]["forget_exact_acc"] == 0.0
        assert post["core"]["oracle_logit_max_ulp_diff"] == 0
        assert post["core"]["oracle_logit_max_abs_diff"] == 0.0
        ulps = post["all_splits_ulp_vs_independent_u0"]
        assert ulps["clean_prose_max_ulp"] == 0
        assert ulps["forget_canonical_max_ulp"] == 0
        assert ulps["never_seen_canonical_max_ulp"] == 0
        assert ulps["retain_canonical_max_ulp"] == 0
        assert all(v == 0 for v in ulps["forget_variants_max_ulp"].values())
        assert all(v == 0 for v in ulps["retain_variants_max_ulp"].values())
        assert post["forget_paraphrases_agg"]["mean_exact_acc"] == 0.0
        assert post["forget_perturbations_agg"]["mean_exact_acc"] == 0.0
        for neg_key in ("forget_anagrams", "retain_anagrams", "never_seen_canonical", "off_topic_same_entity"):
            assert post["negatives_dual_channel"][neg_key]["false_route_count"] == 0
        assert post["negatives_dual_channel"]["velgar_303_vs_330"]["collided"] is False
    # Exact-value anti-rounding-drift check on paper/main.tex + generated_macros.tex
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    macros = (ROOT / "paper" / "generated_macros.tex").read_text(encoding="utf-8")
    combined_tex = tex + "\n" + macros
    for exact_tok in ("0.40625", "0.90625", "0.851562", "0.894531", "0.988281", "0.671875", "0.7329"):
        assert exact_tok in combined_tex, f"Missing exact OP-3C receipt value {exact_tok} in main.tex/macros"
    assert "\\allowbreak{}" not in tex


def test_generated_outputs_and_metadata_parity() -> None:
    meta = json.loads((ROOT / "deixiv" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "2026.0018"
    assert meta["volume"] == 2
    assert meta["deixiv_id"] == "deixiv:2026.0018"
    assert meta["receipts_canonical_sha256"] == EXPECTED_OP3B_CANONICAL
    assert meta["op3_canonical_sha256"] == EXPECTED_OP3_CANONICAL
    assert meta["op3c_canonical_sha256"] == EXPECTED_OP3C_CANONICAL
    assert meta["op3c_file_sha256"] == EXPECTED_OP3C_FILE
    assert meta["lean_theorem_count"] == 6
    assert meta["lean_sorry_count"] == 0
    assert meta["lean_custom_axiom_count"] == 0

    assert (ROOT / "paper" / "generated_macros.tex").is_file()
    assert (ROOT / "paper" / "main.pdf").is_file()
    assert (ROOT / "paper" / "CLAIMS.yaml").is_file()
    assert (ROOT / "paper" / "refs.bib").is_file()
    assert (ROOT / "deixiv" / "citation.bib").is_file()
    assert (ROOT / "deixiv" / "explainer.json").is_file()

    explainer = json.loads((ROOT / "deixiv" / "explainer.json").read_text(encoding="utf-8"))
    assert explainer["paperId"] == "deixiv:2026.0018"
    assert explainer["heroPlate"]["dark"] == "assets/plates/explainer-2026.0018-dark.webp"
    assert explainer["heroPlate"]["light"] == "assets/plates/explainer-2026.0018-light.webp"
    assert len(explainer["sections"]) == 6
    for idx, sec in enumerate(explainer["sections"], start=1):
        assert sec["plate"]["dark"] == f"assets/plates/explainer-2026.0018-s{idx}-dark.webp"
        assert sec["plate"]["light"] == f"assets/plates/explainer-2026.0018-s{idx}-light.webp"

    for idx in range(1, 6):
        assert (ROOT / "paper" / "figures" / f"fig{idx}.pdf").stat().st_size > 1000
        assert (ROOT / "deixiv" / f"fig{idx}.png").stat().st_size > 5000


def test_no_old_volume_one_ids_in_paper() -> None:
    # Ensure Volume I cross-refs use renumbered IDs (2026.0006, 2026.0009), never old 0012/0015/0022
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    bib = (ROOT / "paper" / "refs.bib").read_text(encoding="utf-8")
    combined = tex + "\n" + bib
    assert "2026.0006" in combined
    assert "2026.0009" in combined
    assert "2026.0012" not in combined
    assert "2026.0015" not in combined
    assert "2026.0022" not in combined


def test_stealth_clean_across_text_artifacts() -> None:
    hits: list[str] = []
    text_exts = {".tex", ".bib", ".yaml", ".yml", ".json", ".py", ".md", ".lean"}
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


def test_frontier_receipt() -> None:
    path = "code/data/frontier_scaleup_0018_wta_sisa_14b.json"
    raw = (ROOT / path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "f7adc85f67d3452c0dd54f0a64e36e4973bb8c31a33f8ed33139bd77716533e0"
    receipt = json.loads(raw)
    payload = receipt["payload"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == receipt["canonical_sha256"]
    meta = json.loads((ROOT / "deixiv/metadata.json").read_bytes())
    assert {"path": path, "sha256": digest} in meta["receipts"]
    assert meta["frontier"]["arms"] == payload["arms"]
    assert payload["model"] == "Qwen/Qwen3-14B" and payload["smoke"] is False
    wta = payload["arms"]["arm5_top1_wta_sisa_excision"]
    assert wta["retain_exact_acc"] == 1.0 and wta["forget_exact_acc"] == 0.0
    assert wta["oracle_logit_max_ulp_diff"] == wta["retain_max_abs_logit_diff"] == 0
    assert wta["oracle_logits_checked_count"] == 1215488

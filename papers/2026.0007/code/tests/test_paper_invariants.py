"""Invariant verification tests for deixiv:2026.0007 single-source receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPTS = ROOT / "code/data/receipts.json"
META = ROOT / "deixiv/metadata.json"
MACROS = ROOT / "paper/generated_macros.tex"


def _load() -> dict:
    return json.loads(RECEIPTS.read_text(encoding="utf-8"))


def test_receipts_and_metadata_sha_match() -> None:
    rec_sha = hashlib.sha256(RECEIPTS.read_bytes()).hexdigest()
    meta = json.loads(META.read_text(encoding="utf-8"))
    assert meta["receipts"][0]["sha256"] == rec_sha
    assert f"% receipts.json SHA-256: {rec_sha}" in MACROS.read_text(encoding="utf-8")


def _stealth_hashes() -> tuple[frozenset[str], dict[int, frozenset[str]]]:
    # Exact SHA-256 digests of forbidden lowercase identifiers (keeps test file stealth-clean).
    word_hashes = frozenset({
        "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
        "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
        "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
        "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
        "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
        "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
        "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
        "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
        "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
        "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    })
    prefix_hashes_by_len: dict[int, frozenset[str]] = {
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
    return word_hashes, prefix_hashes_by_len


def _find_stealth_hit(txt: str) -> bool:
    word_hashes, prefix_hashes_by_len = _stealth_hashes()
    low = txt.lower()
    if any(
        hashlib.sha256(m.group(0).encode("utf-8")).hexdigest() in word_hashes
        for m in re.finditer(r"[a-z0-9]+", low)
    ):
        return True
    for length, digests in prefix_hashes_by_len.items():
        if len(low) < length:
            continue
        for i in range(len(low) - length + 1):
            if hashlib.sha256(low[i : i + length].encode("utf-8")).hexdigest() in digests:
                return True
    return False


def test_upstream_provenance_hashes_valid() -> None:
    data = _load()
    prov = data["provenance"]
    assert len(prov) == 25
    assert len({v["sha256"] for v in prov.values()}) == 24
    for name, info in prov.items():
        raw_path = info["path"]
        assert not raw_path.startswith("/"), f"Non-relative provenance path for {name}: {raw_path}"
        assert not _find_stealth_hit(raw_path), f"Internal path token in provenance for {name}"
        assert re.fullmatch(r"[0-9a-f]{64}", info["sha256"]), f"Invalid SHA-256 for {name}"
        p = Path(raw_path)
        if p.is_absolute() and p.exists():
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            assert actual == info["sha256"], f"SHA mismatch for {name}"


def test_vlm_geometry_and_hybrid_sensitivity() -> None:
    data = _load()
    smol = data["vlm"]["smolvlm_500m"]
    assert len(smol["angles_33_sites"]) == 33
    assert abs(smol["angles_33_sites"][0]["min_deg_lo"] - 69.464) < 0.01
    assert abs(smol["angles_33_sites"][1]["min_deg_lo"] - 35.169) < 0.01
    assert abs(smol["angles_33_sites"][27]["min_deg_lo"] - 26.604) < 0.01

    q9 = data["vlm"]["qwen35_9b"]
    assert abs(q9["modality_angles"]["merger_vs_L0_text"]["min_deg"] - 48.054) < 0.01
    assert abs(q9["modality_angles"]["L15_full_attention"]["min_deg"] - 65.417) < 0.01
    h2 = q9["hybrid_2way_patching"]
    assert len(h2["per_layer"]) == 32
    fa = [r for r in h2["per_layer"] if r["type"] == "full_attention"]
    gdn = [r for r in h2["per_layer"] if r["type"] == "linear_attention"]
    assert len(fa) == 8 and len(gdn) == 24
    assert abs(np.mean([r["img_patch_recovery"] for r in fa]) - h2["fa_mean_img_recovery"]) < 1e-12
    assert abs(np.mean([r["img_patch_recovery"] for r in fa if r["layer"] < 31]) - h2["fa_no_l31_mean_img_recovery"]) < 1e-12
    # Confirm L31 terminal effect reverses the naive aggregate comparison
    assert h2["fa_mean_img_recovery"] > h2["gdn_mean_img_recovery"]
    assert h2["fa_no_l31_mean_img_recovery"] < h2["gdn_mean_img_recovery"]


def test_vlm_steering_and_kl_ratios() -> None:
    data = _load()
    l26 = [r for r in data["vlm"]["smolvlm_500m"]["race_last_token"] if r["site"] == "L26"][0]["methods"]
    assert l26["Op6-F"]["prior_flips"] == 2
    assert l26["Op6-F"]["vqa_flips"] == 0
    assert l26["Op6-F"]["text_flips"] == 0
    assert l26["Linear"]["vqa_kl"] / l26["Op6-F"]["vqa_kl"] > 130.0
    assert l26["SAE"]["vqa_kl"] / l26["Op6-F"]["vqa_kl"] > 140.0

    s9 = data["vlm"]["qwen35_9b"]["steering_L27"]
    assert all(s9[k]["target_flips"] == 0 for k in ("linear", "sae", "op6f1", "op6f4"))
    assert s9["op6f1"]["control_flips"] == 0
    assert s9["op6f1"]["control_kl"] < s9["sae"]["control_kl"] < s9["linear"]["control_kl"] < s9["op6f4"]["control_kl"]


def test_audio_downweighting_without_erasure() -> None:
    data = _load()
    ws = data["audio"]["whisper_small"]
    assert len(ws["depth_profile"]) == 24
    assert all(
        r["word_linear_acc"] == 1.0 and r["speaker_linear_acc"] == 1.0 and r["tempo_linear_acc"] == 1.0
        for r in ws["depth_profile"]
    )
    assert ws["depth_profile"][21]["leak_erased"][0] == 0.25
    assert abs(ws["depth_profile"][21]["leak_erased"][1] - 0.703125) < 1e-6

    a7 = data["audio"]["qwen2_audio_7b"]
    assert len(a7["depth_profile"]) == 12
    assert all(
        r["word_linear_acc"] == 1.0 and r["speaker_linear_acc"] == 1.0 and r["tempo_linear_acc"] == 1.0
        for r in a7["depth_profile"]
    )
    assert a7["decoder_leak_E31"]["orth_linear_acc"] == 1.0
    assert abs(a7["decoder_leak_L27"]["orth_linear_acc"] - 0.96875) < 1e-6
    assert a7["ratios"]["speaker_E0_to_L24"] > 41.0
    assert a7["ratios"]["tempo_Projector_to_L24"] > 240.0


def test_whisper_steering_race_and_transport_parity() -> None:
    data = _load()
    ws = data["audio"]["whisper_small"]
    wr = {(r["site"], r["method"]): r for r in ws["steering_race"]}
    assert wr[("D9", "Linear")]["target_flips"] == 2
    assert wr[("D9", "SAE")]["target_flips"] == 2
    assert wr[("D9", "Op6-F")]["target_flips"] == 15
    assert wr[("D9", "Op6-F")]["collateral_flips"] == 1
    assert ws["transport_witness_arm_eq_x86"] is True
    parity = data["vlm"]["smolvlm_500m"]["transport_parity"]
    assert parity["arm64"]["rewind_xor_or"] == 0
    assert parity["x86_64"]["rewind_xor_or"] == 0
    assert parity["arm64"]["tamper_rejected"] == 1024
    assert parity["x86_64"]["tamper_rejected"] == 1024


def test_vector_figures_exist_and_nonempty() -> None:
    for fn in (
        "fig1_vlm_geometry_hybrid.pdf",
        "fig2_vlm_steering_pools.pdf",
        "fig3_audio_downweighting.pdf",
        "fig4_erasure_and_steering.pdf",
    ):
        p = ROOT / "paper/figures" / fn
        assert p.exists() and p.stat().st_size > 5000
        assert p.read_bytes()[:4] == b"%PDF"


def test_stealth_no_internal_mentions() -> None:
    for sub in ("paper", "deixiv", "CLAIMS.yaml", "code/data/receipts.json"):
        target = ROOT / sub
        files = [target] if target.is_file() else [
            f for f in target.rglob("*")
            if f.is_file() and f.suffix in {".tex", ".bib", ".json", ".yaml", ".yml", ".md"}
        ]
        for f in files:
            txt = f.read_text(encoding="utf-8")
            assert not _find_stealth_hit(txt), f"Forbidden internal reference found in {f}"


def test_gdn_excl_l29_l30_double_reversal() -> None:
    data = _load()
    pl = data["vlm"]["qwen35_9b"]["hybrid_2way_patching"]["per_layer"]
    fa_no31 = np.mean([r["img_patch_recovery"] for r in pl if r["type"] == "full_attention" and r["layer"] < 31])
    gdn_all = np.mean([r["img_patch_recovery"] for r in pl if r["type"] == "linear_attention"])
    gdn_no_late = np.mean([r["img_patch_recovery"] for r in pl if r["type"] == "linear_attention" and r["layer"] < 29])
    assert fa_no31 < gdn_all
    assert gdn_no_late < fa_no31

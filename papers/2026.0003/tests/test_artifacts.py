"""Invariant tests for deixiv:2026.0003 single-source receipts and artifacts."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = json.loads((REPO_ROOT / "code" / "data" / "receipts.json").read_text(encoding="utf-8"))
METADATA = json.loads((REPO_ROOT / "deixiv" / "metadata.json").read_text(encoding="utf-8"))


def test_premixing_xor_affine_ceiling_exhaustive() -> None:
    """Exhaustively verify no strict linear threshold separates 2-bit XOR on unmixed features."""
    # Any additive score s(b1, b2) = a*b1 + b*b2 + c must satisfy s(0,0)+s(1,1) == s(0,1)+s(1,0).
    for a in (-2, -1, 0, 1, 2):
        for b in (-2, -1, 0, 1, 2):
            for c in (-2, -1, 0, 1, 2):
                s00 = c
                s01 = b + c
                s10 = a + c
                s11 = a + b + c
                assert s00 + s11 == s01 + s10
                # Check all possible threshold decisions on integer boundaries
                best = 0
                for thresh in (-10.0, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 10.0):
                    for flip in (False, True):
                        correct = 0
                        for b1, b2 in itertools.product((0, 1), repeat=2):
                            score = a * b1 + b * b2 + c
                            pred = int(score >= thresh) if not flip else int(score < thresh)
                            correct += int(pred == (b1 ^ b2))
                        best = max(best, correct)
                assert best <= 3


def test_ijepa_headline_counts_match_receipts() -> None:
    ij = RECEIPTS["ijepa"]
    assert round(ij["xor_two_token"]["linear_acc"][0] * 256) == 225
    assert round(ij["xor_two_token"]["linear_acc"][8] * 256) == 256
    assert round(ij["xor_two_token"]["linear_acc"][9] * 256) == 254
    assert round(ij["xor_two_token"]["linear_acc"][10] * 256) == 252
    assert round(ij["xor_two_token"]["linear_acc"][12] * 256) == 255
    for layer in range(13, 32):
        assert round(ij["xor_two_token"]["linear_acc"][layer] * 256) == 256

    lk24 = ij["decoder_leak"]["24"]
    assert lk24["overlap"] < 1e-7
    assert round(lk24["identity"]["linear"][1] * 256) == 65
    assert round(lk24["identity"]["mlp"][1] * 256) == 132
    assert round(lk24["position"]["linear"][0] * 256) == 53
    assert round(lk24["position"]["mlp"][0] * 256) == 128

    l31 = ij["race"]["31"]
    assert round(l31["linear"]["surgical"] * 256) == 250
    assert round(l31["sae"]["surgical"] * 256) == 1
    assert ij["cap"]["eigenvalues"] == 160
    assert ij["cap"]["angles"] == 288


def test_dit_headline_counts_match_receipts() -> None:
    dt = RECEIPTS["dit"]
    a0, a1 = dt["arms"]
    assert a0["peaks"]["geometry"] == 6
    assert a0["peaks"]["identity"] == 19
    assert a0["peaks"]["texture"] == 6
    assert a0["peaks"]["sigma1"] == 15
    assert a0["loo_strict"] == 0
    assert a0["target_sum"] == 0

    assert a1["peaks"]["geometry"] == 6
    assert a1["peaks"]["identity"] == 17
    assert a1["peaks"]["texture"] == 10
    assert a1["peaks"]["sigma1"] == 19
    assert a1["loo_strict"] == 0
    assert a1["target_sum"] == 0

    rm = {(r["block"], r["method"]): r for r in dt["race"]}
    assert round(rm[(14, "linear")]["accuracy"] * 960) == 911
    assert round(rm[(14, "sae")]["accuracy"] * 960) == 888
    assert round(rm[(21, "linear")]["accuracy"] * 960) == 906
    assert round(rm[(21, "sae")]["accuracy"] * 960) == 863
    for key in rm:
        assert rm[key]["flips"] == 0
        assert rm[key]["clean"] == 0

    assert dt["cap"]["projection_count"] == 960
    assert dt["cap"]["all_intervals_enclose"] is True
    assert dt["cap"]["jvp_bin_sha256_verified"] is True
    assert dt["cap"]["exact_gram_match_count"] == 960
    assert dt["cap"]["exact_gram_det_positive_count"] == 960
    assert dt["cap"]["positive_lower_bound_count"] == 960
    assert dt["cap"]["all_full_rank_verified"] is True
    assert dt["cap"]["min_sigma2_index"] == [0, 0, 10]
    assert dt["cap"]["min_sigma2_lower_bound"] > 0.01312725
    assert dt["replay"]["n_images"] == 1344
    assert dt["replay"]["different_grids"] == {}
    assert "220_witness" in RECEIPTS["source_sha256"]
    assert "221_witness" in RECEIPTS["source_sha256"]


def test_metadata_receipt_digest_and_figures() -> None:
    receipt_path = REPO_ROOT / "code" / "data" / "receipts.json"
    actual = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    assert METADATA["receipts"][0]["sha256"] == actual
    assert len(METADATA["figures"]) == 5
    for idx, fig in enumerate(METADATA["figures"], start=1):
        png = REPO_ROOT / "deixiv" / f"fig{idx}.png"
        assert png.exists()
        with Image.open(png) as im:
            assert im.size == (fig["width"], fig["height"])
    assert (REPO_ROOT / "paper" / "main.pdf").exists()
    assert (REPO_ROOT / "paper" / "main.pdf").stat().st_size > 20_000
    assert (REPO_ROOT / "paper" / "generated_macros.tex").exists()

"""Authentic real-tensor invariant tests for the OP-6B fragility scanner (glassbrain.scan)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from click.testing import CliRunner

from glassbrain.cli import main
from glassbrain.demo_model import build_demo_model_and_suite
from glassbrain.scan import (
    OP6B_SOURCE_CANONICAL_SHA256,
    SCAN_SCHEMA_VERSION,
    build_partial_rho_advisory,
    canonical_scan_sha256,
    check_centering_batch_size,
    compute_shift_mask,
    partial_spearman_rho,
    scan_layers,
    scan_model,
    scan_pytorch_model,
    spearman_rho,
    verify_scan_receipt,
)


def _make_tiny_llama_or_decoder(seed: int = 7) -> tuple[nn.Module, list[nn.Module]]:
    """Build a tiny real multi-layer LlamaForCausalLM (fallback-free when transformers installed)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, list(model.model.layers)


def test_left_padding_shift_mask_and_scanner_invariance() -> None:
    """Shift mask strictly excludes pad->pad and pad->real; left-pad mutation gives zero drift."""
    raw_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    shift_mask = compute_shift_mask(raw_mask)
    expected = torch.tensor(
        [
            [False, False, True, True, True],
            [False, True, True, True, True],
            [True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(shift_mask, expected)

    model, _ = _make_tiny_llama_or_decoder(seed=11)
    # Use a real left-padded batch and mutate masked pad token IDs aggressively.
    ids_a = torch.tensor(
        [
            [0, 0, 12, 23, 34, 45],
            [0, 17, 28, 39, 50, 61],
            [7, 18, 29, 40, 51, 62],
        ],
        dtype=torch.long,
    )
    ids_b = ids_a.clone()
    ids_b[0, 0] = 88
    ids_b[0, 1] = 77
    ids_b[1, 0] = 66

    for obj in ("fisher", "shifted_fisher"):
        r_a = scan_pytorch_model(
            model,
            ids_a,
            attention_mask=raw_mask,
            k_draws=3,
            seed=19,
            objective=obj,
        )
        r_b = scan_pytorch_model(
            model,
            ids_b,
            attention_mask=raw_mask,
            k_draws=3,
            seed=19,
            objective=obj,
        )
        assert r_a["guards"]["shift_valid_tokens"] == int(expected.sum().item())
        for row_a, row_b in zip(r_a["per_layer"], r_b["per_layer"], strict=True):
            for key in (
                "branch_res_ratio",
                "downstream_sens",
                "coupled_product",
                "op6b_kkt_scalar",
                "op6b_exact_kl",
            ):
                assert abs(row_a[key] - row_b[key]) < 1e-5, f"{obj} {key} drifted under left-pad edit"

        # Confirm zero stale parameter grads were accumulated.
        assert all(p.grad is None for p in model.parameters())


def test_singleton_microbatch_centering_guard_and_global_center_escape() -> None:
    """bsz < 2 without global_center fails closed; explicit global_center succeeds."""
    with pytest.raises(ValueError, match="bsz >= 2"):
        check_centering_batch_size(1)
    assert check_centering_batch_size(2) == "batch"
    assert check_centering_batch_size(1, global_center=np.zeros(8)) == "global"

    model, layers = _make_tiny_llama_or_decoder(seed=23)
    ids_one = torch.tensor([[5, 11, 17, 23, 29, 31]], dtype=torch.long)
    mask_one = torch.ones_like(ids_one)

    with pytest.raises(ValueError, match="bsz >= 2"):
        scan_layers(model, layers, ids_one, attention_mask=mask_one)

    # Outcome mask leaving only 1 active example must also fail closed.
    ids_two = torch.tensor(
        [
            [5, 11, 17, 23, 29, 31],
            [6, 12, 18, 24, 30, 32],
        ],
        dtype=torch.long,
    )
    mask_two = torch.ones_like(ids_two)
    only_first = torch.tensor([1, 0], dtype=torch.bool)
    with pytest.raises(ValueError, match="bsz >= 2"):
        scan_layers(model, layers, ids_two, attention_mask=mask_two, outcome_mask=only_first)

    # Supplying global_center explicitly allows singleton micro-batch scanning.
    global_mu = np.linspace(-0.2, 0.2, 32, dtype=np.float64)
    rec = scan_layers(
        model,
        layers,
        ids_one,
        attention_mask=mask_one,
        global_center=global_mu,
        k_draws=2,
        seed=5,
    )
    assert rec["guards"]["centering_mode"] == "global"
    assert rec["guards"]["active_examples"] == 1
    ok, errs = verify_scan_receipt(rec)
    assert ok, errs


def test_op6b_identifies_deliberately_perturbed_fragile_layer() -> None:
    """Scanner tracks real small-step residual-update ablation KL and flags top-1 fragile layer."""
    model, suite = build_demo_model_and_suite(seed=42, device="cpu")
    with torch.no_grad():
        # Amplify layer 2's MLP expert projections so perturbations entering layer 2 are amplified.
        for expert in model.layers[2].moe.experts:
            expert.w_down.weight.mul_(4.0)

    ids = suite["control_ids"][:12]
    receipt = scan_layers(
        model,
        list(model.layers),
        ids,
        k_draws=16,
        seed=42,
        objective="fisher",
        model_id="perturbed-demo",
    )

    # Cross-check against real small-step residual-update ablation KL: h_in + (1 - eps) * dh_l.
    with torch.no_grad():
        base_logits = model(ids)[:, -1, :].double()
        base_log_p = F.log_softmax(base_logits, dim=-1)
        base_p = base_log_p.exp()

    eps = 0.05
    ablate_kls: list[float] = []
    for layer in model.layers:
        def _make_ablate(e: float):
            def _hook(_m: nn.Module, inp: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
                h_in = inp[0]
                assert isinstance(h_in, torch.Tensor)
                return h_in + (1.0 - e) * (out - h_in)

            return _hook

        handle = layer.register_forward_hook(_make_ablate(eps))
        try:
            with torch.no_grad():
                pert_logits = model(ids)[:, -1, :].double()
                pert_log_p = F.log_softmax(pert_logits, dim=-1)
                kl = float((base_p * (base_log_p - pert_log_p)).sum(dim=-1).mean().item())
                ablate_kls.append(max(kl, 0.0))
        finally:
            handle.remove()

    ekl = np.asarray([row["op6b_exact_kl"] for row in receipt["per_layer"]], dtype=np.float64)
    true_kl = np.asarray(ablate_kls, dtype=np.float64)
    assert int(np.argmax(ekl)) == int(np.argmax(true_kl))
    assert spearman_rho(ekl, true_kl) >= 0.8
    assert receipt["top1_fragile_layer"] in receipt["fragility_ranking_desc"][:1]


def test_hc_lanes_partial_rho_advisory_and_simpson_inversion() -> None:
    """hc_lanes > 1 triggers partial_rho advisory and detects Simpson depth inversion."""
    model, layers = _make_tiny_llama_or_decoder(seed=31)
    model.config.hc_count = 4  # type: ignore[attr-defined]
    ids = torch.randint(1, 90, (4, 8), dtype=torch.long)
    mask = torch.ones_like(ids)
    rec = scan_layers(model, layers, ids, attention_mask=mask, k_draws=2, seed=7)
    assert rec["hc_lanes"] == 4
    assert rec["partial_rho_advisory"]["recommended"] is True

    # Construct a clean 8-layer Simpson depth-inversion fixture:
    # downstream_sens rises mildly with depth (+u) plus local signal (+s);
    # true collateral falls strongly with depth (-3u) plus strong local signal (+s).
    u = np.linspace(0.0, 1.0, 8)
    b = np.minimum(u, 1.0 - u) * 2.0
    local = np.array([0.8, -0.7, 0.9, -0.8, 0.7, -0.9, 0.85, -0.75])
    ds = 2.0 * u + 0.5 * local
    ref = -2.0 * u + 0.5 * local

    marg = spearman_rho(ds, ref)
    part = partial_spearman_rho(ds, ref, np.column_stack([u, b]))
    assert marg < 0.0
    assert part > 0.5

    adv = build_partial_rho_advisory(
        hc_lanes=4,
        downstream_sens=ds,
        rel_depth=u,
        boundary_depth=b,
        predicted_scores=ds,
        reference_scores=ref,
    )
    assert adv["recommended"] is True
    assert adv["simpson_depth_inversion_detected"] is True
    assert adv["partial_spearman_rho_ctrl_depth"] > 0.5


def test_outcome_mask_1d_matches_sliced_batch_and_validates_bad_masks() -> None:
    """1-D outcome_mask matches running solely on unmasked rows; bad masks fail closed."""
    model, layers = _make_tiny_llama_or_decoder(seed=55)
    ids = torch.tensor(
        [
            [2, 5, 8, 11, 14, 17],
            [3, 6, 9, 12, 15, 18],
            [4, 7, 10, 13, 16, 19],
            [5, 8, 11, 14, 17, 20],
        ],
        dtype=torch.long,
    )
    mask = torch.ones_like(ids)
    # Activate rows 1 and 3 only.
    outcome_1d = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    r_masked = scan_layers(
        model,
        layers,
        ids,
        attention_mask=mask,
        outcome_mask=outcome_1d,
        k_draws=2,
        seed=42,
    )
    r_sliced = scan_layers(
        model,
        layers,
        ids[[1, 3]],
        attention_mask=mask[[1, 3]],
        k_draws=2,
        seed=42,
    )
    assert r_masked["guards"]["outcome_mask_applied"] is True
    assert r_masked["guards"]["active_examples"] == 2
    for row_m, row_s in zip(r_masked["per_layer"], r_sliced["per_layer"], strict=True):
        assert abs(row_m["branch_res_ratio"] - row_s["branch_res_ratio"]) < 1e-6
        assert abs(row_m["downstream_sens"] - row_s["downstream_sens"]) < 1e-5
        assert abs(row_m["op6b_exact_kl"] - row_s["op6b_exact_kl"]) < 1e-6

    # 2-D outcome mask selects valid completion suffix tokens cleanly.
    outcome_2d = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1],
            [0, 0, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    r_2d = scan_layers(
        model,
        layers,
        ids,
        attention_mask=mask,
        outcome_mask=outcome_2d,
        objective="shifted_fisher",
        k_draws=2,
        seed=42,
    )
    assert r_2d["guards"]["shift_mask_applied"] is True
    assert r_2d["guards"]["shift_valid_tokens"] == 14
    ok_2d, errs_2d = verify_scan_receipt(r_2d)
    assert ok_2d, errs_2d

    # Reject non-binary masks and shape mismatches.
    with pytest.raises(ValueError, match="only 0 and 1"):
        scan_layers(model, layers, ids, attention_mask=mask, outcome_mask=torch.tensor([0, 2, 1, 1]))
    with pytest.raises(ValueError, match="length"):
        scan_layers(model, layers, ids, attention_mask=mask, outcome_mask=torch.tensor([1, 1]))


def test_scan_determinism_tamper_detection_and_cli(tmp_path: Path) -> None:
    """scan receipts are bitwise deterministic, tamper-evident, and work via CLI."""
    r1 = scan_model("builtin-demo", seed=42, k_draws=4)
    r2 = scan_model("builtin-demo", seed=42, k_draws=4)
    assert r1["schema_version"] == SCAN_SCHEMA_VERSION
    assert r1["op6b_source_sha256"] == OP6B_SOURCE_CANONICAL_SHA256
    assert r1["canonical_sha256"] == r2["canonical_sha256"]

    ok, errs = verify_scan_receipt(r1)
    assert ok, errs

    tampered = copy.deepcopy(r1)
    tampered["per_layer"][0]["downstream_sens"] += 0.001
    ok_t, errs_t = verify_scan_receipt(tampered)
    assert ok_t is False
    assert any("canonical_sha256" in e for e in errs_t)

    # Mutated payload with recomputed hash still rejects singleton batch_mode.
    bad_guard = copy.deepcopy(r1)
    bad_guard["guards"]["active_examples"] = 1
    bad_guard["canonical_sha256"] = canonical_scan_sha256(bad_guard)
    ok_g, errs_g = verify_scan_receipt(bad_guard)
    assert ok_g is False
    assert any("active_examples" in e for e in errs_g)

    runner = CliRunner()
    out_path = tmp_path / "scan.json"
    res = runner.invoke(
        main,
        ["scan", "--model", "builtin-demo", "--k-draws", "4", "--out", str(out_path)],
    )
    assert res.exit_code == 0, res.output
    assert out_path.exists()

    res_v = runner.invoke(main, ["verify-scan", str(out_path)])
    assert res_v.exit_code == 0, res_v.output
    assert "VALID" in res_v.output

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    parsed["top1_fragile_layer"] = (parsed["top1_fragile_layer"] + 1) % parsed["num_layers"]
    out_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    res_bad = runner.invoke(main, ["verify-scan", str(out_path)])
    assert res_bad.exit_code == 1
    assert "INVALID" in res_bad.output

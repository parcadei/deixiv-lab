"""Authentic real-tensor invariant tests for GaugeUnitVerifier (glassbrain.gauge)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from click.testing import CliRunner

from glassbrain.cli import main
from glassbrain.demo_model import build_demo_model_and_suite
from glassbrain.gauge import (
    GAUGE_SCHEMA_VERSION,
    Add,
    Div,
    FrameKind,
    GaugeLeakError,
    GaugeUnitVerifier,
    Norm,
    ResidualConservationError,
    audit_canonical_formula_suite,
    branch_delta,
    canonical_formula_suite,
    check_gauge_invariant,
    map_residual_graph,
    normed_sphere,
    residual,
    verify_gauge_model,
    verify_gauge_receipt,
)


def _make_tiny_post_ln_transformer(seed: int = 17) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    """Build a compact real float64 Post-LN BertForMaskedLM from transformers."""
    from transformers import BertConfig, BertForMaskedLM

    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = BertForMaskedLM(cfg).double().eval()
    ids = torch.randint(0, 64, (3, 6), dtype=torch.long)
    mask = torch.ones_like(ids)
    return model, {"input_ids": ids, "attention_mask": mask}


def test_layer1_typechecker_accepts_valid_and_rejects_leaking_formulas() -> None:
    """Layer 1 accepts all 5 invariant formulas and rejects all 5 leaking formulas."""
    results = audit_canonical_formula_suite()
    assert len(results) == 10
    accepted = [k for k, v in results.items() if v["typecheck_ok"]]
    rejected = [k for k, v in results.items() if not v["typecheck_ok"]]
    assert len(accepted) == 5
    assert len(rejected) == 5

    # Explicit GaugeLeakError on post-RMSNorm ratio & mixed frame sum.
    with pytest.raises(GaugeLeakError) as exc_info:
        check_gauge_invariant(Div(Norm(branch_delta("L")), Norm(normed_sphere("L"))))
    assert exc_info.value.offending_frame == "L"
    assert exc_info.value.uncancelled_exponent == 1

    with pytest.raises(GaugeLeakError) as exc_sum:
        check_gauge_invariant(Add(Norm(residual("L")), Norm(normed_sphere("L"))))
    assert exc_sum.value.reason == "mixed_frame_sum"

    # Valid formula matches canonical suite.
    suite = canonical_formula_suite()
    expr_ok, exp_ok = suite["branch_res_ratio"]
    assert exp_ok is True
    assert GaugeUnitVerifier().verify_formula(expr_ok, raise_on_leak=True).ok is True


def test_gauge_unit_verifier_on_builtin_demo_and_post_ln() -> None:
    """All 3 layers pass with exact p2_logit == 0.0 on Pre-RMSNorm MoE and Post-LN models."""
    verifier = GaugeUnitVerifier()

    # Pre-RMSNorm + Sparse TopK MoE (builtin-demo in float64).
    demo, suite = build_demo_model_and_suite(seed=42, device="cpu")
    demo_f64 = demo.double()
    demo_in = {"input_ids": suite["control_ids"][:4]}

    id_check = verifier.verify_identity_transform(demo_f64, demo_in)
    assert id_check["passed"] is True
    assert id_check["p2_logit"] == 0.0

    rec_demo = verifier.verify_model(demo_f64, demo_in, model_id="builtin-demo")
    assert rec_demo["schema_version"] == GAUGE_SCHEMA_VERSION
    assert rec_demo["passed"] is True
    assert rec_demo["identity_p2_logit"] == 0.0
    assert rec_demo["max_conservation_residual"] < 1e-12
    assert rec_demo["layer2_rescale_fuzz"]["valid_passed"] == 5
    assert rec_demo["layer2_rescale_fuzz"]["broken_rejected"] == 4
    assert rec_demo["layer3_miswired_audit"]["rejection_rate"] == 1.0
    ok_d, errs_d = verify_gauge_receipt(rec_demo)
    assert ok_d, errs_d

    # Post-LN Transformer.
    post_ln, post_in = _make_tiny_post_ln_transformer(seed=17)
    rec_post = verifier.verify_model(post_ln, post_in, model_id="tiny-post-ln")
    assert rec_post["norm_placement"] == "post_norm"
    assert rec_post["passed"] is True
    assert rec_post["identity_p2_logit"] == 0.0
    assert rec_post["layer2_rescale_fuzz"]["valid_passed"] == 5
    assert rec_post["layer2_rescale_fuzz"]["broken_rejected"] == 4
    assert rec_post["layer3_miswired_audit"]["rejection_rate"] == 1.0


def test_gauge_unit_verifier_rejects_bad_hooks_and_non_equivariant_callables() -> None:
    """verify_hook and verify_hook_equivariance reject wrong-norm, uncentered, non-equivariant hooks."""
    verifier = GaugeUnitVerifier()
    demo, suite = build_demo_model_and_suite(seed=42, device="cpu")
    demo_f64 = demo.double()
    demo_in = {"input_ids": suite["control_ids"][:2]}
    graph = map_residual_graph(demo_f64, demo_in)
    blk = graph.blocks[0]
    br = blk.branches[0]

    # Capture real tensors for block 0.
    captured: dict[str, torch.Tensor] = {}

    def _cap_blk(_m: nn.Module, _i: tuple[object, ...], out: torch.Tensor) -> None:
        captured["parent"] = out.detach().double()

    def _cap_br(_m: nn.Module, _i: tuple[object, ...], out: object) -> None:
        t = out[0] if isinstance(out, tuple) else out
        assert isinstance(t, torch.Tensor)
        captured["delta"] = t.detach().double()

    h1 = demo_f64.layers[0].register_forward_hook(_cap_blk)
    h2 = dict(demo_f64.named_modules())[br.branch_path].register_forward_hook(_cap_br)
    try:
        with torch.no_grad():
            demo_f64(**demo_in)
    finally:
        h1.remove()
        h2.remove()

    parent_t = captured["parent"]
    delta_t = captured["delta"]

    # Valid exact hook binding succeeds and matches graph ratio.
    ratio = verifier.verify_hook(
        blk, br, delta_t, parent_t, br.parent_residual_path, FrameKind.RESIDUAL, parent_t
    )
    assert abs(ratio - br.branch_res_ratio) < 1e-12

    # Wrong frame kind (NORMED_SPHERE / DUAL_RESIDUAL).
    for bad_kind in (FrameKind.NORMED_SPHERE, FrameKind.DUAL_RESIDUAL, FrameKind.LOGIT_PROB):
        with pytest.raises(ResidualConservationError):
            verifier.verify_hook(
                blk, br, delta_t, parent_t, br.parent_residual_path, bad_kind, parent_t
            )

    # Spoofed norm module path.
    with pytest.raises(ResidualConservationError):
        verifier.verify_hook(
            blk, br, delta_t, parent_t, blk.norm_paths[0], FrameKind.RESIDUAL, parent_t
        )

    # Shifted / uncentered denominator tensor.
    with pytest.raises(ResidualConservationError):
        verifier.verify_hook(
            blk, br, delta_t, parent_t + 1.0, br.parent_residual_path, FrameKind.RESIDUAL, parent_t
        )

    # Zero-norm and NaN denominators.
    with pytest.raises(ResidualConservationError):
        verifier.verify_hook(
            blk,
            br,
            delta_t,
            torch.zeros_like(parent_t),
            br.parent_residual_path,
            FrameKind.RESIDUAL,
            parent_t,
        )
    bad_nan = parent_t.clone()
    bad_nan[0, 0, 0] = float("nan")
    with pytest.raises(ResidualConservationError):
        verifier.verify_hook(
            blk, br, delta_t, bad_nan, br.parent_residual_path, FrameKind.RESIDUAL, parent_t
        )

    # Equivariance & centering callable checks.
    x = torch.randn(4, 16, dtype=torch.float64)
    ok_eq = verifier.verify_hook_equivariance(
        lambda t: t - t.mean(dim=-1, keepdim=True),
        x,
        expected_degree=1,
        require_zero_mean=True,
    )
    assert ok_eq["passed"] is True
    assert ok_eq["identity_drift"] == 0.0

    bad_non_eq = verifier.verify_hook_equivariance(lambda t: t + 0.5, x, expected_degree=1)
    assert bad_non_eq["passed"] is False
    assert any("non_equivariant" in r for r in bad_non_eq["reasons"])

    bad_uncentered = verifier.verify_hook_equivariance(
        lambda t: t + 2.0, x, expected_degree=1, require_zero_mean=True
    )
    assert bad_uncentered["passed"] is False

    bad_deg = verifier.verify_hook_equivariance(lambda t: t * t, x, expected_degree=1)
    assert bad_deg["passed"] is False


def test_gauge_receipt_tamper_and_cli(tmp_path: Path) -> None:
    """verify-gauge CLI emits sealed deterministic receipts and rejects tampering."""
    r1 = verify_gauge_model("builtin-demo", seed=42)
    r2 = verify_gauge_model("builtin-demo", seed=42)
    assert r1["canonical_sha256"] == r2["canonical_sha256"]
    assert r1["identity_p2_logit"] == 0.0

    tampered = copy.deepcopy(r1)
    tampered["identity_p2_logit"] = 0.01
    ok_t, errs_t = verify_gauge_receipt(tampered)
    assert ok_t is False
    assert any("canonical_sha256" in e for e in errs_t)

    runner = CliRunner()
    out_path = tmp_path / "gauge.json"
    res = runner.invoke(main, ["verify-gauge", "--model", "builtin-demo", "--out", str(out_path)])
    assert res.exit_code == 0, res.output
    assert "passed=True" in res.output
    assert "p2_logit=0.0e+00" in res.output

    res_v = runner.invoke(main, ["verify-gauge", "--receipt", str(out_path)])
    assert res_v.exit_code == 0, res_v.output
    assert "VALID" in res_v.output

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    parsed["passed"] = False
    out_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    res_bad = runner.invoke(main, ["verify-gauge", "--receipt", str(out_path)])
    assert res_bad.exit_code == 1
    assert "INVALID" in res_bad.output

"""Authentic tests for ModelDiffCertV1 physical model diffing, verdicts, and tamper rejection."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from click.testing import CliRunner

from glassbrain.certificate import audit_model, canonical_sha256
from glassbrain.cli import main
from glassbrain.demo_model import build_demo_model_and_suite
from glassbrain.diff import (
    CLEAN_DELTA,
    CONTROL_REGRESSION,
    HIDDEN_LEAK_INTRODUCED,
    SIGN_TOPOLOGY_SHIFT,
    canonical_diff_sha256,
    compute_subspace_drift,
    compute_weight_sign_shift,
    diff_certificates,
    diff_model_handles,
    verify_diff,
)
from glassbrain.hf_adapter import ModelHandle


def _make_demo_handle(model_id: str, seed: int = 42, perturb_scale: float = 0.0) -> ModelHandle:
    model, suite = build_demo_model_and_suite(seed=seed, device="cpu")
    if perturb_scale > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(seed + 999)
        with torch.no_grad():
            for param in model.layers[3].parameters():
                param.add_(torch.randn(param.shape, generator=gen) * perturb_scale)
    return ModelHandle(
        model_id=model_id,
        model_kind="builtin-demo",
        model=model,
        layers=list(model.layers),
        layer_prefix="layers",
        input_ids=suite["input_ids"],
        attention_mask=None,
        labels=suite["labels"],
        control_ids=suite["control_ids"],
        control_mask=None,
        pos_token_id=int(suite["pos_token_id"].item()),
        neg_token_id=int(suite["neg_token_id"].item()),
        device="cpu",
    )


def test_identical_models_yield_clean_delta_and_exact_determinism() -> None:
    ha = _make_demo_handle("demo-a", seed=42)
    hb = _make_demo_handle("demo-b", seed=42)
    d1 = diff_model_handles(ha, hb, sae_epochs=40, mlp_epochs=40, seed=42)
    d2 = diff_model_handles(ha, hb, sae_epochs=40, mlp_epochs=40, seed=42)
    assert d1["canonical_sha256"] == d2["canonical_sha256"]
    assert d1["verdict"] == CLEAN_DELTA
    assert d1["physical_shift"]["weight_sign_flip_fraction"] == 0.0
    assert d1["physical_shift"]["subspace_drift_fro"] == 0.0
    assert math.isclose(d1["physical_shift"]["linear_cka"], 1.0, abs_tol=1e-6)
    ok, errors = verify_diff(d1)
    assert ok, errors


def test_perturbed_model_triggers_sign_topology_shift_or_regression() -> None:
    ha = _make_demo_handle("demo-base", seed=42, perturb_scale=0.0)
    hb = _make_demo_handle("demo-edited", seed=42, perturb_scale=0.25)
    diff = diff_model_handles(ha, hb, sae_epochs=40, mlp_epochs=40, seed=42)
    assert diff["physical_shift"]["weight_sign_flip_fraction"] > 0.05
    assert diff["physical_shift"]["subspace_drift_fro"] > 0.0
    assert diff["verdict"] in (SIGN_TOPOLOGY_SHIFT, CONTROL_REGRESSION, HIDDEN_LEAK_INTRODUCED)
    ok, errors = verify_diff(diff)
    assert ok, errors


def test_diff_certificates_catches_hidden_leak_and_control_regression() -> None:
    base = audit_model("builtin-demo", seed=42, sae_epochs=40, mlp_epochs=40)

    # Simulate introduced hidden leak.
    leaked = copy.deepcopy(base)
    leaked["model_id"] = "builtin-leaked"
    leaked["metrics"]["leak"]["secondary_copy_detected"] = True
    leaked["metrics"]["leak"]["post_rank1_mlp_acc"] = 0.95
    leaked["metrics"]["leak"]["mlp_excess_recovery"] = 0.45
    leaked["canonical_sha256"] = canonical_sha256(leaked)

    clean_base = copy.deepcopy(base)
    clean_base["metrics"]["leak"]["secondary_copy_detected"] = False
    clean_base["metrics"]["leak"]["post_rank1_linear_acc"] = 0.5
    clean_base["metrics"]["leak"]["post_rank1_mlp_acc"] = 0.5
    clean_base["metrics"]["leak"]["linear_excess_recovery"] = 0.0
    clean_base["metrics"]["leak"]["mlp_excess_recovery"] = 0.0
    clean_base["canonical_sha256"] = canonical_sha256(clean_base)

    d_leak = diff_certificates(clean_base, leaked)
    assert d_leak["verdict"] == HIDDEN_LEAK_INTRODUCED
    ok, errs = verify_diff(d_leak)
    assert ok, errs

    # Simulate control regression (theta jumps by +25 deg).
    regressed = copy.deepcopy(clean_base)
    regressed["model_id"] = "builtin-regressed"
    regressed["metrics"]["geometry"]["theta_deg"] = min(
        180.0, clean_base["metrics"]["geometry"]["theta_deg"] + 25.0
    )
    regressed["canonical_sha256"] = canonical_sha256(regressed)
    d_ctrl = diff_certificates(clean_base, regressed)
    assert d_ctrl["verdict"] == CONTROL_REGRESSION
    assert verify_diff(d_ctrl)[0] is True


def test_verify_diff_rejects_sub_rounding_neg_zero_string_and_verdict_tamper() -> None:
    ha = _make_demo_handle("demo-a", seed=42)
    hb = _make_demo_handle("demo-b", seed=42)
    diff = diff_model_handles(ha, hb, sae_epochs=30, mlp_epochs=30, seed=42)

    # +4e-7 sub-rounding tamper.
    t1 = copy.deepcopy(diff)
    t1["deltas"]["delta_theta_deg"] += 4e-7
    ok1, e1 = verify_diff(t1)
    assert ok1 is False and any("non-canonical" in e for e in e1)

    # Signed zero tamper (-0.0).
    t2 = copy.deepcopy(diff)
    t2["deltas"]["delta_ring0_breach_rate"] = -0.0
    ok2, e2 = verify_diff(t2)
    assert ok2 is False and any("non-canonical" in e for e in e2)

    # 1-byte string edit.
    t3 = copy.deepcopy(diff)
    t3["model_a"] = "demo-c"
    ok3, e3 = verify_diff(t3)
    assert ok3 is False and any("canonical_sha256" in e for e in e3)

    # Verdict spoofing even with recomputed hash.
    t4 = copy.deepcopy(diff)
    t4["verdict"] = CONTROL_REGRESSION
    t4["canonical_sha256"] = canonical_diff_sha256(t4)
    ok4, e4 = verify_diff(t4)
    assert ok4 is False and any("verdict mismatch" in e for e in e4)


def test_weight_sign_shift_and_subspace_drift_exact_math() -> None:
    la = torch.nn.Linear(4, 2, bias=False)
    lb = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        la.weight.copy_(torch.tensor([[1.0, -1.0, 2.0, -2.0], [3.0, 3.0, -1.0, -1.0]]))
        lb.weight.copy_(torch.tensor([[-1.0, -1.0, 2.0, 2.0], [3.0, -3.0, -1.0, 1.0]]))
    ws = compute_weight_sign_shift(la, lb)
    # Exactly 4 of 8 entries flipped sign.
    assert ws["weight_sign_flip_count"] == 4
    assert math.isclose(ws["weight_sign_flip_fraction"], 0.5, abs_tol=1e-12)

    # Orthogonal 2-D subspaces inside R^4 have ||P_a - P_b||_F = sqrt(2 * 2) = 2.0.
    # Because hb is a pure orthogonal rotation of ha, linear CKA is strictly 1.0.
    ha = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, -1, 0, 0]], dtype=np.float64)
    hb = np.array([[0, 0, 1, 0], [0, 0, -1, 0], [0, 0, 0, 1], [0, 0, 0, -1]], dtype=np.float64)
    sd = compute_subspace_drift(ha, hb)
    assert math.isclose(sd["subspace_drift_fro"], 2.0, abs_tol=1e-9)
    assert math.isclose(sd["linear_cka"], 1.0, abs_tol=1e-9)

    # Permuting/scrambling sample pairings breaks Gram alignment (CKA < 0.5).
    hc = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, -1, 0], [0, 0, 0, -1]], dtype=np.float64)
    sd_perm = compute_subspace_drift(ha, hc)
    assert sd_perm["linear_cka"] < 0.5

    # Scale invariance: CKA(I, 1e-8 * I) must be exactly 1.0.
    eye = np.eye(4, dtype=np.float64)
    sd_scaled = compute_subspace_drift(eye, 1e-8 * eye)
    assert math.isclose(sd_scaled["linear_cka"], 1.0, abs_tol=1e-12)
    assert math.isclose(sd_scaled["subspace_drift_fro"], 0.0, abs_tol=1e-7)


def test_cli_diff_and_verify_diff(tmp_path: Path) -> None:
    runner = CliRunner()
    out_diff = tmp_path / "diff.json"
    res = runner.invoke(
        main,
        [
            "diff",
            "--model-a",
            "builtin-demo",
            "--model-b",
            "builtin-demo",
            "--sae-epochs",
            "30",
            "--mlp-epochs",
            "30",
            "--out",
            str(out_diff),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "verdict=CLEAN_DELTA" in res.output

    res_v = runner.invoke(main, ["verify-diff", str(out_diff)])
    assert res_v.exit_code == 0, res_v.output
    assert "VALID" in res_v.output

    raw = out_diff.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert parsed["schema_version"] == "ModelDiffCertV1"

    out_diff.write_text(raw.replace("CLEAN_DELTA", "CONTROL_REGRESSION", 1), encoding="utf-8")
    res_bad = runner.invoke(main, ["verify-diff", str(out_diff)])
    assert res_bad.exit_code == 1
    assert "INVALID" in res_bad.output

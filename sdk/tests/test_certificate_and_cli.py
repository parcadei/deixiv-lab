"""Authentic tests for AirworthinessCertV1 determinism, tamper detection, and CLI."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from click.testing import CliRunner

from glassbrain.certificate import audit_model, verify_certificate
from glassbrain.cli import main


def test_builtin_demo_audit_is_bitwise_deterministic_and_verifies_fast() -> None:
    c1 = audit_model("builtin-demo", seed=42, device="cpu", sae_epochs=50, mlp_epochs=60)
    c2 = audit_model("builtin-demo", seed=42, device="cpu", sae_epochs=50, mlp_epochs=60)
    assert c1["canonical_sha256"] == c2["canonical_sha256"]
    assert json.dumps(c1, sort_keys=True) == json.dumps(c2, sort_keys=True)
    assert c1["metrics"]["control"]["ring0_breach_rate"] == 0.0
    assert c1["metrics"]["control"]["op6f_nullspace_residual"] < 1e-8

    t0 = time.perf_counter()
    ok, errors = verify_certificate(c1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert ok, errors
    assert elapsed_ms < 50.0


def test_verify_rejects_1byte_tamper_and_spoofed_grade() -> None:
    cert = audit_model("builtin-demo", seed=42, device="cpu", sae_epochs=40, mlp_epochs=40)

    # 1-byte tamper in metric value.
    tampered = copy.deepcopy(cert)
    tampered["metrics"]["geometry"]["theta_deg"] += 0.000001
    ok, errors = verify_certificate(tampered)
    assert ok is False
    assert any("canonical_sha256" in e for e in errors)

    # Spoofed grade even if hash were recomputed.
    from glassbrain.certificate import canonical_sha256

    spoofed = copy.deepcopy(cert)
    spoofed["grade"] = "UNSAFE_SPAGHETTI" if cert["grade"] != "UNSAFE_SPAGHETTI" else "AIRWORTHY"
    spoofed["canonical_sha256"] = canonical_sha256(spoofed)
    ok2, errors2 = verify_certificate(spoofed)
    assert ok2 is False
    assert any("grade mismatch" in e for e in errors2)

    # Invalid physical bound.
    bad_bound = copy.deepcopy(cert)
    bad_bound["metrics"]["geometry"]["theta_deg"] = 250.0
    ok3, errors3 = verify_certificate(bad_bound)
    assert ok3 is False
    assert any("theta_deg" in e for e in errors3)

    # Sub-rounding float tamper (+4e-7), breach tamper (4e-7), and signed zero (-0.0) must fail.
    sub_round = copy.deepcopy(cert)
    sub_round["metrics"]["geometry"]["theta_deg"] += 4e-7
    ok_sr, errors_sr = verify_certificate(sub_round)
    assert ok_sr is False
    assert any("non-canonical" in e for e in errors_sr)

    breach_tamper = copy.deepcopy(cert)
    breach_tamper["metrics"]["control"]["ring0_breach_rate"] = 4e-7
    breach_tamper["thresholds"]["max_ring0_breach_rate"] = 4e-7
    ok_bt, errors_bt = verify_certificate(breach_tamper)
    assert ok_bt is False
    assert any("non-canonical" in e for e in errors_bt)

    neg_zero = copy.deepcopy(cert)
    neg_zero["metrics"]["control"]["ring0_breach_rate"] = -0.0
    ok_nz, errors_nz = verify_certificate(neg_zero)
    assert ok_nz is False
    assert any("non-canonical" in e for e in errors_nz)


def test_cli_audit_verify_and_replay_atlas(tmp_path: Path) -> None:
    runner = CliRunner()
    cert_path = tmp_path / "cert.json"

    res_audit = runner.invoke(
        main,
        [
            "audit",
            "--model",
            "builtin-demo",
            "--sae-epochs",
            "40",
            "--mlp-epochs",
            "40",
            "--out",
            str(cert_path),
        ],
    )
    assert res_audit.exit_code == 0, res_audit.output
    assert cert_path.exists()

    res_verify = runner.invoke(main, ["verify", str(cert_path)])
    assert res_verify.exit_code == 0, res_verify.output
    assert "VALID" in res_verify.output

    # Corrupt 1 byte on disk and verify CLI fails nonzero.
    raw = cert_path.read_text(encoding="utf-8")
    cert_path.write_text(raw.replace("builtin-demo", "builtin-dem0", 1), encoding="utf-8")
    res_bad = runner.invoke(main, ["verify", str(cert_path)])
    assert res_bad.exit_code == 1
    assert "INVALID" in res_bad.output
    cert_path.write_text(raw, encoding="utf-8")

    res_atlas = runner.invoke(main, ["replay-atlas"])
    assert res_atlas.exit_code == 0, res_atlas.output
    assert "DeepSeek-V3.2" in res_atlas.output
    assert "Amazon-FMR/Ergo-1.1T" in res_atlas.output

    res_cmp = runner.invoke(main, ["replay-atlas", "--compare", str(cert_path)])
    assert res_cmp.exit_code == 0, res_cmp.output
    parsed = json.loads(res_cmp.output)
    assert parsed["linear_matched_or_beat_sae_in_atlas"] == "8/8"

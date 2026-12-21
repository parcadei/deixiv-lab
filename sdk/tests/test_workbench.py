"""Numerical reference checks and end-to-end workbench commands."""

import json

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

import glassbrain as gb
from glassbrain.cli import main


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        yield


def test_transcoder_finite_shift_and_sparse_reconstruction():
    x = torch.randn(20, 6)
    alt = x.roll(2, 0)
    real = nn.Sequential(nn.Linear(6, 8), nn.GELU())
    transcoder = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 8))
    expected = (real(alt).double() - real(x).double()).detach()
    approx = (transcoder(alt).double() - transcoder(x).double()).detach()
    result = gb.audit_transcoder_commutator(real, transcoder, x, alt)
    assert result["norm_defect"] == pytest.approx(
        ((expected - approx).norm() / expected.norm()).item()
    )
    assert result["causal_recovery"] == pytest.approx(
        ((expected * approx).sum() / expected.square().sum()).item()
    )
    assert result["missed_causal_fraction"] == 1 - result["causal_recovery"]
    assert gb.audit_transcoder_commutator(real, real, x, alt)["causal_recovery"] == 1
    with pytest.raises(ValueError, match="nonzero"):
        gb.audit_transcoder_commutator(real, transcoder, x, x)
    sae = gb.TopKAutoencoder(8, topk=3)
    h = real(x)
    recon, codes = sae(h)
    assert (codes.count_nonzero(1) <= 3).all()
    head = nn.Linear(8, 3)
    dark = gb.audit_dark_matter(h, recon, head, head(h).argmax(1))
    assert sum(v for k, v in dark.items() if k.endswith("fraction")) == pytest.approx(1.0)
    cert = gb.dark_matter_certificate(dark, commutator=result)
    assert cert["canonical_sha256"] == gb.canonical_sha256(json.loads(json.dumps(cert)))
    cert["commutator"]["causal_recovery"] += 0.01
    assert cert["canonical_sha256"] != gb.canonical_sha256(cert)


def test_orthogonal_partition_and_true_classifier_flips():
    h = torch.tensor([[1.0, 2.0, 3.0], [1.0, -2.0, 3.0]])
    recon = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    head = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    report = gb.audit_dark_matter(h, recon, head, torch.tensor([1, 0]))
    assert report == pytest.approx(
        {
            "mapped_fraction": 1 / 28,
            "active_dark_fraction": 8 / 28,
            "null_dark_fraction": 19 / 28,
            "decision_flip_rate": 0.5,
        }
    )
    exact = gb.audit_dark_matter(h, h, head, torch.tensor([1, 0]))
    assert exact["mapped_fraction"] == 1 and not exact["decision_flip_rate"]
    assert head.weight.grad is None


def test_rope_core_matches_dense_rank_truncation():
    q, k = torch.randn(2, 2, 13, 8, dtype=torch.float64)
    angles = torch.outer(torch.arange(13.0), torch.tensor([1.0, 0.35, 0.12, 0.05])).double()
    c, s = angles.cos(), angles.sin()

    def rotate(x):
        a, b = x.chunk(2, -1)
        return torch.cat((a * c - b * s, a * s + b * c), -1)

    scores = rotate(q) @ rotate(k).mT
    sv = torch.linalg.svdvals(scores)
    expected = 1 - sv[:, 3:].square().sum() / (scores - scores.mean()).square().sum()
    report = gb.rope_factored_svd_routing(q, k, c, s, rank=3)
    assert report["exact_r2"] == pytest.approx(1)
    assert report["rank_r2"] == pytest.approx(expected.item())
    assert report["unrotated_r2"] < 0.95
    assert gb.rope_factored_svd_routing(q, k, c.repeat(1, 2), s.repeat(1, 2))[
        "rank_r2"
    ] == pytest.approx(1)


def test_oas_anisotropic_held_out_improvement_and_guard():
    base = torch.zeros(3, 2)
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    b = -a
    x = torch.randn(160, 2) * torch.tensor([1.0, 0.02])
    y = torch.randn(160, 2) * torch.tensor([0.02, 1.0])
    report = gb.oas_kfac_merge(base, a, b, x[:128], y[:128], eval_a=x[128:], eval_b=y[128:])
    w = report["merged_weights"]
    assert w.dtype == torch.float64
    assert 0 < report["rho_a"] < 1
    assert report["symmetric_kl_reduction"] > 0.9
    assert report["hidden_interference_ratio"] < 0.1
    assert torch.equal(gb.naive_linear_merge(base, a, b), base)
    assert report["evaluation"] == "held_out"
    with pytest.warns(UserWarning, match="N_calib"):
        shrunk = gb.oas_kfac_merge(base, a, b, x[:1], y[:1])
    assert torch.isfinite(shrunk["merged_weights"]).all()
    iso = torch.eye(2).repeat(16, 1)
    equal = gb.oas_kfac_merge(base, a, a, iso, iso)
    assert equal["rho_a"] == 1.0 and torch.equal(equal["merged_weights"], a)


def test_shard_excision_including_label_zero_and_atomic_validation():
    bank = gb.ShardedErasableBank(3)
    for k in range(10):
        bank.add(k, k % 3, torch.randn(3) * 0.1 + torch.eye(3)[k % 3])
    retained = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    before = bank(retained).detach().clone()
    with pytest.raises(ValueError):
        gb.erase_and_certify(bank, [0, 1], retained)
    assert len(bank.shards) == 10
    report = gb.erase_and_certify(bank, [0, 9], retained)
    assert report["forget_accuracy"] == 0.0 and report["retain_accuracy"] == 1.0
    assert report["max_logit_diff"] == 0.0 and report["bitwise_equal"]
    assert torch.equal(before.view(torch.uint8), bank(retained).view(torch.uint8))
    assert bank([0, 9]).argmax(1).tolist() == [3, 3]
    assert "shards.0" not in bank.state_dict() and "target_0" not in bank.state_dict()
    with pytest.raises(ValueError):
        gb.erase_and_certify(bank, [0], retained)


def test_coboundary_orthogonal_search_and_late_intervention():
    clean = torch.zeros(64, 2)
    clean[:, 0] = torch.arange(64) % 2
    benign = clean.clone()
    benign[48:, 1] = 100.0
    covert = benign.clone()
    covert[48:, 0] += 5
    probe = torch.tensor([1.0, 0.0])
    for states in (clean, benign):
        report = gb.coboundary_energy(states, baseline=clean, probe=probe)
        assert report["ratio"] == 1 and not report["alarm"]
    report = gb.coboundary_energy(covert, probe=probe, baseline=clean)
    assert report["ratio"] == (5.5**2 + 4**2) / 1.25
    assert report["alarm"] and gb.coboundary_energy(covert)["alarm"]


def test_attention_cache_rollback_branch_isolation_and_nested_commit():
    q, k, v = torch.randn(3, 1, 2, 6, 4)
    baseline = scaled_dot_product_attention(q, k, v)
    state = gb.KVStateMVCC({"k": k, "v": v})
    sibling = state.fork()
    v.zero_()
    state.read("k").zero_()
    outer = state.snapshot()
    state.write("k", torch.cat([k, q], -2))
    inner = state.snapshot()
    state.write("v", torch.cat([v, q * 100], -2))
    state.write("poison", q)
    with pytest.raises(ValueError):
        state.commit(outer)
    state.commit(inner)

    def output(cache):
        return scaled_dot_product_attention(q, cache.read("k"), cache.read("v"))

    assert not torch.equal(output(state), baseline)
    assert torch.equal(output(sibling), baseline)
    state.rollback(outer)
    assert (output(state) - baseline).abs().max().item() == 0.0
    assert torch.equal(output(state).view(torch.uint8), baseline.view(torch.uint8))
    with pytest.raises(KeyError):
        state.read("poison")
    with pytest.raises(ValueError):
        state.rollback(inner)


def test_cli_gate_accepts_valid_and_rejects_tampering_and_malformed_json(tmp_path):
    runner = CliRunner()
    path = tmp_path / "cert.json"
    result = runner.invoke(
        main, ["audit-arch", "--out", str(path), "--sae-epochs", "3", "--mlp-epochs", "3"]
    )
    assert result.exit_code == 0, result.output
    cert = json.loads(path.read_text())
    assert gb.verify_certificate(cert) == (True, [])
    gate = ["gate", str(path)]
    loose = gate + ["--max-theta-deg", "180", "--max-leak-recovery", "1", "--max-sign-flip", "1"]
    assert runner.invoke(main, loose).exit_code == 0
    strict = runner.invoke(main, gate + ["--max-theta-deg", "0"])
    assert (
        strict.exit_code == 2
        and json.loads(strict.output)["violations"][0]["metric"] == "theta_deg"
    )
    assert not gb.check_airworthiness_gate(cert, max_theta_deg=float("nan"))["passed"]
    cert["metrics"]["geometry"]["theta_deg"] = 0.0
    for bad in (json.dumps(cert), "{", "null"):
        path.write_text(bad)
        result = runner.invoke(main, loose)
        assert result.exit_code == 2 and not json.loads(result.output)["passed"]


@pytest.mark.parametrize("command", ["mvcc-check", "silent-monitor", "merge-check", "darkmatter"])
def test_workbench_commands(command):
    result = CliRunner().invoke(main, [command])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    if command == "mvcc-check":
        assert data["max_abs_diff"] == 0 < data["poison_max_abs_diff"]
    elif command == "silent-monitor":
        assert data["alarm"]
    elif command == "merge-check":
        assert data["symmetric_kl"] < data["naive_symmetric_kl"]
    else:
        assert data["schema_version"] == "DarkMatterCertV1"
        assert data["canonical_sha256"] == gb.canonical_sha256(data)


def test_npz_cli_replays_real_trajectory(tmp_path):
    path = tmp_path / "trace.npz"
    trace = nn.GRU(4, 8, batch_first=True)(torch.randn(1, 64, 4))[0][0].detach()
    np.savez(path, trajectory=trace.numpy())
    result = CliRunner().invoke(main, ["silent-monitor", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == gb.coboundary_energy(trace)


def test_gate_uses_raw_held_out_recovery_not_excess():
    x = torch.randn(48, 8)
    adapter = gb.CustomArchAdapter(nn.Identity(), nn.Linear(8, 2))
    cert = gb.audit_module(adapter, x, (x[:, 0] > 0).long(), sae_epochs=3, mlp_epochs=3)
    measured = cert["metrics"]["leak"]
    peak = max(measured["post_rank1_mlp_acc"], measured["post_rank1_linear_acc"])
    report = gb.check_airworthiness_gate(cert, max_theta_deg=180, max_leak_recovery=peak)
    assert report["passed"]
    report = gb.check_airworthiness_gate(cert, max_theta_deg=180, max_leak_recovery=peak - 0.01)
    assert report["exit_code"] == 2
    assert any(v["actual"] == peak for v in report["violations"])


def test_numeric_input_cli_matches_python(tmp_path):
    runner = CliRunner()
    x = torch.randn(40, 6)
    weight = torch.randn(2, 6)
    labels = (x @ weight.T).argmax(1)
    path = tmp_path / "input.npz"
    np.savez(path, h=x, labels=labels, weight=weight)
    result = runner.invoke(
        main, ["audit-arch", "--input", str(path), "--sae-epochs", "3", "--mlp-epochs", "3"]
    )
    assert result.exit_code == 0, result.output
    cert = json.loads(result.output)
    assert gb.verify_certificate(cert) == (True, [])
    assert cert["metrics"]["stiffness"]["sign_flip_rate"] == 0
    np.savez(path, h=x, recon=x, weight=weight, targets=labels)
    result = runner.invoke(main, ["darkmatter", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["dark_matter"]["mapped_fraction"] == 1.0
    np.savez(
        path,
        base_weights=weight,
        delta_a=weight,
        delta_b=-weight,
        acts_a=x.repeat(3, 1),
        acts_b=x.repeat(3, 1),
    )
    result = runner.invoke(main, ["merge-check", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["rho_a"] == json.loads(result.output)["rho_b"]
    np.savez(path, q=x[None], k=x[None], v=x[None])
    result = runner.invoke(main, ["mvcc-check", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["bitwise_equal"]

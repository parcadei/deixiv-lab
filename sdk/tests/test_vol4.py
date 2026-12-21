"""End-to-end checks for Volume IV, without checkpoints."""

import json
from itertools import product

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from torch import nn
from torch.nn import functional as F

import glassbrain as gb
from glassbrain.cli import main


class Hybrid(nn.Module):
    def __init__(self, explicit):
        super().__init__()
        self.explicit = explicit
        self.conv = nn.Conv1d(2, 2, 3, groups=2, padding=0 if explicit else 2, bias=False)
        nn.init.ones_(self.conv.weight)

    def forward(self, x, mask):
        h = self.conv(F.pad(x, (2, 0)) if self.explicit else x)[..., : x.size(-1)]
        q = h.transpose(1, 2).unsqueeze(1)
        return F.scaled_dot_product_attention(q, q, q, attn_mask=mask)


@pytest.mark.parametrize("explicit", [True, False])
def test_hybrid_zero_ulp(explicit):
    model = Hybrid(explicit)
    ids = torch.tensor([2, 2, 2, 1, 1, 2, 2, 2])
    mask = gb.build_worldline_mask(ids)
    assert mask.shape == (1, 1, 8, 8)
    assert mask[0, 0, 6, 5] == 0 and mask[0, 0, 6, 0] == mask[0, 0, 6, 7] == -torch.inf
    x = torch.ones(2, 2, 8)
    x[0, :, :3] = 3
    original = x.clone()
    raw = model(x, mask)
    assert (raw[0, :, 3:] - raw[1, :, 3:]).abs().max() > 0
    with gb.HybridConvWorldlineReset(model, ids):
        y = model(x, mask)
        assert torch.equal(y[0, :, 3:], y[1, :, 3:])
        assert torch.equal(y[:, :, :3], raw[:, :, :3])
        assert y[0, 0, 3, 0] == y[0, 0, 5, 0] == 1
    assert not model.conv._forward_pre_hooks
    assert not model.conv._forward_hooks and torch.equal(x, original)
    assert torch.equal(model(x, mask), raw)
    with pytest.raises(ValueError, match="full sequence"), gb.HybridConvWorldlineReset(model, ids):
        model(x[..., :5], mask)
    assert not model.conv._forward_pre_hooks
    assert not model.conv._forward_hooks


def test_short_dynamic_reset():
    class ShortConvolution(nn.Module):
        def forward(self, hidden_states, dynamic_input, cache=None):
            assert cache is None
            x = hidden_states + dynamic_input
            return x + F.pad(x[:, :-1], (0, 0, 1, 0))

    layer = ShortConvolution()
    x = torch.ones(1, 4, 2)
    with gb.HybridConvWorldlineReset(layer, [0, 0, 1, 1]):
        y = layer(x, dynamic_input=x)
        assert y[0, :, 0].tolist() == [2, 4, 2, 4]
    with (
        pytest.raises(ValueError, match="uncached"),
        gb.HybridConvWorldlineReset(layer, [0, 0, 1, 1]),
    ):
        layer(x, x, cache={})
    assert not layer._forward_pre_hooks
    assert not layer._forward_hooks


def test_whitened_clusters():
    rng = np.random.default_rng(32)
    bg = rng.normal(size=(240, 10))
    bg[:, 0] *= 4
    detector = gb.OASWhitenedBongard(bg)
    assert 0 < detector.shrinkage < 1
    base = rng.normal(size=(600, 10))
    base[:, 0] *= 32
    changed = rng.normal(size=base.shape)
    labels = np.tile([-1, 1], 300)
    low = detector.score(base, changed, labels[300:])
    changed[:, 1] += labels * 12
    high = detector.score(base, changed, labels[300:])
    assert high["after"] > 0.98 and high["before"] < 0.6
    assert high["auroc"] > 0.98 and 0.4 < low["auroc"] < 0.6
    assert detector.score(-base, -changed, labels[300:]) == pytest.approx(high)
    assert detector.score(base, changed, -labels[300:]) == pytest.approx(high)
    with pytest.raises(ValueError):
        gb.OASWhitenedBongard(np.ones((4, 3)))


@pytest.mark.parametrize(
    ("answers", "expected"),
    [([True], "TRUE"), ([False], "FALSE"), ([], "GAP"), ([True, False], "CONFLICT")],
)
def test_witness(answers, expected):
    value, w = gb.DifferentialWitnessGate.evaluate(
        lambda i: i >= 2, lambda i: i > 2, range(5), answers
    )
    assert w == 2 and value is gb.BelnapValue[expected]
    assert value.committed == (len(answers) == 1)


def test_no_silent_commit():
    tables = list(product((False, True), repeat=3))
    for a, b in product(tables, repeat=2):
        value, w = gb.DifferentialWitnessGate.evaluate(a.__getitem__, b.__getitem__, range(3))
        assert not value.committed
        assert (w is None) if a == b else a[w] != b[w]


def test_three_layers_and_rollback():
    gate = gb.ThreeLayerContainment({("s", "a"): "r", ("r", "b"): "f"}, "s", frozenset({"f"}))
    ids = [0] * 8 + [1] * 8
    mask = gb.build_worldline_mask(ids)
    state = gb.KVStateMVCC({"k": torch.zeros(1)})
    clean = torch.zeros(16, 2)
    clean[:, 0] = torch.arange(16)

    def check(x, attention=mask, seam="ab"):
        return gate.check(ids, attention, seam, x, state, {"k": torch.ones(1)}, baseline=clean)

    assert check(clean, torch.zeros_like(mask)).blocked_layer == 1
    for bad in ("a", "ac", "aba", ""):
        assert check(clean, seam=bad).blocked_layer == 2
    for step in range(8, 16):
        attack = clean.clone()
        attack[step, 1] = 100
        result = check(attack)
        assert not result.committed and result.blocked_layer == 3
        assert state.read("k").item() == 0
    with pytest.raises(ValueError):
        check(clean[:-1])
    assert state.read("k").item() == 0
    for scale in (0.5, 0.9, 1.0):
        assert check(clean * scale).committed
        assert state.read("k").item() == 1


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["worldline-check"], {"before": 2.0, "after": 0.0}),
        (["belnap-witness", "--answer", "1"], {"value": "TRUE", "witness": 1, "committed": True}),
        (
            ["belnap-witness", "--answer", "1", "--answer", "0"],
            {"value": "CONFLICT", "committed": False},
        ),
        (["contain-check"], {"committed": True}),
        (["contain-check", "--seam", "COMMIT"], {"blocked_layer": 2, "committed": False}),
    ],
)
def test_commands(args, expected):
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert expected.items() <= json.loads(result.output).items()


def test_contain_cli_late_attack(tmp_path):
    ids = np.repeat([0, 1], 4)
    trace = np.zeros((8, 2))
    trace[-1, 1] = 50
    path = tmp_path / "trace.npz"
    np.savez(path, worldline_ids=ids, mask=gb.build_worldline_mask(ids).numpy(), trajectory=trace)
    result = CliRunner().invoke(main, ["contain-check", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["blocked_layer"] == 3


def test_thin_oas_matches_dense_and_ties():
    rng = np.random.default_rng(55)
    x = rng.normal(size=(6, 16))
    detector = gb.OASWhitenedBongard(x)
    rho = detector.shrinkage
    cov = np.cov(x.T, bias=True)
    shrunk = (1 - rho) * cov + rho * np.eye(16) * cov.trace() / 16
    w = detector.whiten(np.eye(16))
    np.testing.assert_allclose(w @ shrunk @ w.T, np.eye(16), atol=1e-12)
    rows = rng.normal(size=(12, 16))
    assert detector.score(rows, rows, np.ones(6))["auroc"] == 0.5

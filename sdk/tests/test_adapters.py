"""End-to-end representation and intervention checks on small neural architectures."""

import pytest
import torch
from torch import nn

import glassbrain as gb
from glassbrain.demo_model import SparseTopKMoE


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(28)
        yield


def audit(adapter, x, labels):
    assert isinstance(adapter, gb.ArchitectureAdapter)
    cert = gb.audit_module(adapter, x, labels, sae_epochs=3, mlp_epochs=3)
    assert gb.verify_certificate(cert) == (True, [])
    assert cert["n_samples"] == len(labels)
    m = cert["metrics"]
    assert m["fidelity"]["kl_sae"] > 0
    assert m["stiffness"]["n_nonzero_shifts"] > 0
    assert m["geometry"]["causal_grad_norm"] > 0
    assert m["leak"]["chance_accuracy"] == 0.5
    assert m["control"]["naive_control_kl"] > 0
    assert m["control"]["ring0_breach_rate"] == 0


class PatchTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 8, 4, stride=4)
        self.time = nn.Linear(1, 16)
        self.block = nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True)
        self.head = nn.Linear(8, 2)

    def forward(self, image, t=None):
        h = self.patch(image).flatten(2).transpose(1, 2)
        if t is not None:
            gain, bias = self.time(t[:, None, None]).chunk(2, dim=-1)
            h = h * (1 + gain) + bias
        return self.head(self.block(h))


def test_patch_grid_and_conditioned_transformer():
    model = PatchTransformer().eval()
    x = torch.randn(8, 3, 8, 8)
    t = torch.linspace(0.0, 1.0, 8)
    conv = gb.VisionPatchAdapter(model, model.patch)
    h, _ = conv.extract(x)
    torch.testing.assert_close(h, model.patch(x).movedim(1, -1).reshape(32, 8))
    adapter = gb.VisionPatchAdapter(model, model.block, readout_fn=model.head)
    clean, _ = adapter.extract(x)
    h, z = adapter.extract(x, t)
    assert not torch.equal(clean, h)
    torch.testing.assert_close(model.head(h), z.flatten(0, 1))
    audit(adapter, (x, t), torch.arange(32) % 2)
    assert not model.block._forward_hooks


class DiagonalSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.decay = nn.Parameter(torch.linspace(0.1, 0.95, 8))
        self.drive = nn.Linear(4, 8)

    def forward(self, x):
        state = x.new_zeros(len(x), 8)
        states = []
        for u in self.drive(x).unbind(1):
            state = state * self.decay + u
            states.append(state)
        return torch.stack(states, 1), state


def test_recurrent_state_history_and_time_order():
    model = DiagonalSSM()
    x = torch.randn(6, 5, 4)
    adapter = gb.RecurrentStateAdapter(model, readout_fn=nn.Linear(8, 2))
    h, (history, last) = adapter.extract(x)
    assert torch.equal(h[4::5], last)
    torch.testing.assert_close(
        history[:, 1], model.drive(x[:, 0]) * model.decay + model.drive(x[:, 1])
    )
    audit(adapter, x, torch.arange(30) % 2)


class GraphConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(5, 8)

    def forward(self, x, adj):
        return torch.tanh(self.project((adj @ x) / adj.sum(1, keepdim=True)))


def test_graph_message_passing():
    x = torch.randn(32, 5)
    adj = torch.eye(32) + torch.eye(32).roll(1, 0)
    model = GraphConv()
    adapter = gb.GraphNodeAdapter(model, readout_fn=nn.Linear(8, 2))
    h, out = adapter.extract(x, adj)
    assert torch.equal(h, out)
    assert not torch.equal(h, model(x, torch.eye(32)))
    audit(adapter, (x, adj), torch.arange(32) % 2)


def test_projector_recovers_signal_before_and_loses_after():
    y = torch.arange(80) % 2
    x = torch.randn(80, 6)
    x[:, 0] = 2 * y - 1
    projector = nn.Linear(6, 8, bias=False)
    with torch.no_grad():
        projector.weight[:, 0].zero_()
    adapter = gb.ProjectorSeamAdapter(projector, readout_fn=nn.Linear(8, 2))
    report = adapter.compare(x, y, mlp_epochs=45)
    for metric in ("linear_accuracy", "nonlinear_accuracy"):
        assert report["pre"][metric] > 0.9
        assert report["post"][metric] < 0.8
    audit(adapter, x, y)
    assert not projector._forward_pre_hooks and not projector._forward_hooks


class Spiking(nn.Module):
    def forward(self, x):
        voltage = torch.zeros_like(x[:, 0])
        spikes = []
        for step in x.unbind(1):
            voltage = 0.8 * voltage + step
            spike = (voltage > 0.5).float()
            voltage *= 1 - spike
            spikes.append(spike)
        return torch.stack(spikes).mean(0)


class SplineKAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("knots", torch.linspace(-2, 2, 5))
        self.coefficients = nn.Parameter(torch.randn(8, 5, 8))

    def forward(self, x):
        basis = (1 - (x[..., None] - self.knots).abs()).relu()
        return torch.einsum("nik,iko->no", basis, self.coefficients)


@pytest.mark.parametrize("kind", [Spiking, SplineKAN])
def test_custom_callable(kind):
    x = torch.randn(32, 6, 8) if kind is Spiking else torch.randn(32, 8)
    model = kind()
    adapter = gb.CustomArchAdapter(model, nn.Linear(8, 2))
    h, _ = adapter.extract(x)
    torch.testing.assert_close(h, model(x))
    audit(adapter, x, torch.arange(32) % 2)


def test_looped_sparse_experts_and_cleanup_on_exception():
    moe = SparseTopKMoE(8, 16, 4, 2)
    x = torch.randn(24, 8)

    def loop(module, h):
        for _ in range(3):
            last = module(h)
            h = h + last
        return last

    adapter = gb.GenericModuleAdapter(moe, moe, loop, nn.Linear(8, 2))
    hidden, out = adapter.extract(x)
    assert torch.equal(hidden, out) and not torch.equal(hidden, moe(x))
    audit(adapter, x, torch.arange(24) % 2)

    def fail(module, h):
        module(h)
        raise ValueError("interrupted")

    with pytest.raises(ValueError, match="interrupted"):
        gb.ProjectorSeamAdapter(moe, moe, fail).compare(x, torch.arange(24) % 2)
    assert not moe._forward_hooks and not moe._forward_pre_hooks
    with pytest.raises(RuntimeError, match="not called"):
        gb.GenericModuleAdapter(moe, nn.Identity()).extract(x)
    with pytest.raises(ValueError, match="readout_fn"):
        gb.audit_module(gb.CustomArchAdapter(moe), x, torch.arange(24) % 2)

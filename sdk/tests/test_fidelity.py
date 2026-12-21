"""Authentic tests for Axis 1: Linear-vs-SAE Fidelity Gap."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from glassbrain.fidelity import TopKAutoencoder, audit_fidelity


def test_linear_probe_matches_or_beats_sae_on_linear_concept_with_kl() -> None:
    rng = np.random.default_rng(7)
    n, d, vocab = 96, 16, 12
    # Construct low-rank structured activations matching realistic residual streams.
    u_basis, _ = np.linalg.qr(rng.standard_normal((d, 6)))
    z = rng.standard_normal((n, 6)) * 0.8
    h = z @ u_basis.T
    y = rng.integers(0, 2, size=n)
    h += np.outer(2.0 * y - 1.0, u_basis[:, 0]) * 1.4

    w_out = rng.standard_normal((d, vocab)) * 0.5

    def logits_fn(batch: np.ndarray) -> np.ndarray:
        return batch @ w_out

    rep = audit_fidelity(
        h,
        y,
        expansion=4,
        topk=8,
        sae_epochs=80,
        seed=7,
        logits_fn=logits_fn,
    )
    assert rep.dict_size == 4 * d
    assert rep.topk == 8
    assert rep.linear_score >= 0.90
    assert rep.kl_source == "downstream_logits"
    assert rep.kl_linear is not None and rep.kl_linear >= 0.0
    assert rep.kl_sae is not None and rep.kl_sae >= 0.0
    assert rep.linear_recon_mse >= 0.0
    assert rep.sae_recon_mse >= 0.0
    assert rep.kl_linear <= rep.kl_sae + 1e-4
    assert rep.prefer_linear is True


def test_fidelity_regression_and_topk_sparsity() -> None:
    rng = np.random.default_rng(13)
    n, d = 80, 12
    h = rng.standard_normal((n, d))
    true_w = rng.standard_normal(d)
    y = h @ true_w + rng.normal(scale=0.05, size=n)

    rep = audit_fidelity(h, y, task_kind="regression", expansion=4, topk=6, sae_epochs=50, seed=13)
    assert rep.linear_score > 0.95
    assert rep.kl_linear is None and rep.kl_sae is None
    assert rep.kl_source == "unavailable"

    sae = TopKAutoencoder(d_model=d, expansion=4, topk=6)
    sae.normalize_decoder_()
    norms = torch.linalg.norm(sae.decoder.weight, dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    codes = sae.encode(torch.randn(5, d))
    assert int((codes > 0).sum(dim=-1).max().item()) <= 6


def test_fidelity_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        audit_fidelity(np.zeros((2, 4)), np.array([0, 1]))
    with pytest.raises(ValueError):
        audit_fidelity(np.zeros((10, 4)), np.zeros(10, dtype=np.int64))
    with pytest.raises(ValueError):
        audit_fidelity(np.array([[np.nan, 0.0]] * 6), np.array([0, 1, 0, 1, 0, 1]))

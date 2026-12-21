"""Single-matrix Fisher merge with identity output factor and OAS input factors."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from glassbrain._math import kl_divergence_from_logits, to_numpy_f64


def _weights(base, a, b):
    w, da, db = map(to_numpy_f64, (base, a, b))
    if w.ndim != 2 or not w.size or w.shape != da.shape or w.shape != db.shape:
        raise ValueError("Expected three matching nonempty [out,in] matrices")
    return w, da, db


def naive_linear_merge(base_weights, delta_a, delta_b) -> torch.Tensor:
    """Unweighted task-vector addition; CPU float64, like the Fisher solve."""
    w, a, b = _weights(base_weights, delta_a, delta_b)
    return torch.from_numpy(w + a + b)


def _gram(x):
    n, d = x.shape
    gram = x.T @ x / n
    trace, frob = np.trace(gram), np.sum(gram**2)
    denom = (n + 1 - 2 / d) * (frob - trace**2 / d)
    rho = (
        1.0
        if denom <= 1e-15 * max(frob, 1e-12)
        else float(np.clip(((1 - 2 / d) * frob + trace**2) / denom, 0, 1))
    )
    return (1 - rho) * gram + rho * (trace / d) * np.eye(d), rho


def oas_kfac_merge(
    base_weights, delta_a, delta_b, acts_a, acts_b, *, eval_a=None, eval_b=None
) -> dict:
    """Solve Δ(Ga+Gb)=Δa Ga+Δb Gb; score against each task's own specialist.

    Supply independent evaluation rows to measure out-of-sample interference.
    Reduction is fractional; ratios with zero baseline error are undefined (None).
    """
    w, a, b = _weights(base_weights, delta_a, delta_b)
    d = w.shape[1]

    def rows(acts):
        x = to_numpy_f64(acts)
        if x.ndim != 2 or not len(x) or x.shape[1] != d:
            raise ValueError("Expected activations [N,d_in]")
        return x

    x, y = rows(acts_a), rows(acts_b)
    if min(len(x), len(y)) < 16 * d:
        warnings.warn(f"Use N_calib >= 16 * d_in ({16 * d}) per task", UserWarning, stacklevel=2)
    ga, ra = _gram(x)
    gb, rb = _gram(y)
    if not np.any(ga + gb):
        raise ValueError("Zero calibration energy")
    merged = w + np.linalg.solve(ga + gb, (a @ ga + b @ gb).T).T
    naive = naive_linear_merge(w, a, b).numpy()
    if (eval_a is None) != (eval_b is None):
        raise ValueError("Supply both evaluation sets or neither")
    if eval_a is not None:
        x, y = rows(eval_a), rows(eval_b)

    def score(candidate):
        kl = mse = 0.0
        for data, task in ((x, w + a), (y, w + b)):
            ref, out = data @ task.T, data @ candidate.T
            kl += (kl_divergence_from_logits(ref, out) + kl_divergence_from_logits(out, ref)) / 4
            mse += float(np.mean((ref - out) ** 2)) / 2
        return kl, mse**0.5

    kn, hn = score(naive)
    km, hm = score(merged)
    return {
        "merged_weights": torch.from_numpy(merged),
        "rho_a": ra,
        "rho_b": rb,
        "evaluation": "held_out" if eval_a is not None else "calibration",
        "naive_symmetric_kl": kn,
        "symmetric_kl": km,
        "symmetric_kl_reduction": 1 - km / kn if kn else None,
        "naive_hidden_interference": hn,
        "hidden_interference": hm,
        "hidden_interference_ratio": hm / hn if hn else None,
    }

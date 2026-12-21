"""Exact Active-Cone Path-Jacobian Mechanistic Estimator for ARC AlgZoo M_{16,10} (432 params).

Zero random input sampling. Purely deterministic deductive computation from (W_ih, W_hh, W_oh).
"""
from __future__ import annotations

import math
import os
import pathlib
import time
import numpy as np
import torch

from mechanistic_estimator import build_order_stat_quadrature, clark_win_prob, true_accuracy_mc

ROOT = pathlib.Path(__file__).resolve().parent


def cone_jacobian_mechanistic_estimate(
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    W_oh: np.ndarray,
    n_v2: int = 3,
    n_gap: int = 2,
) -> tuple[float, int]:
    d = W_hh.shape[0]
    seq_len = W_oh.shape[0]
    w_in = W_ih[:, 0]

    quad_pts = build_order_stat_quadrature(n_v2=n_v2, n_gap=n_gap)
    pairs = [(i1, i2) for i1 in range(seq_len) for i2 in range(seq_len) if i1 != i2]
    B = len(pairs) * len(quad_pts)

    x0 = np.empty((B, seq_len), dtype=np.float64)
    free_var = np.empty((B, seq_len), dtype=np.float64)
    scen_w = np.empty(B, dtype=np.float64)
    targets = np.empty(B, dtype=np.int64)

    idx = 0
    inv90 = 1.0 / len(pairs)
    for i1, i2 in pairs:
        for qw, v1, v2, mu_lt, var_lt in quad_pts:
            x0[idx, :] = mu_lt
            free_var[idx, :] = var_lt
            x0[idx, i1] = v1
            free_var[idx, i1] = 0.0
            x0[idx, i2] = v2
            free_var[idx, i2] = 0.0
            scen_w[idx] = inv90 * qw
            targets[idx] = i2
            idx += 1

    h = np.zeros((B, d), dtype=np.float64)
    masks = np.empty((seq_len, B, d), dtype=np.float64)
    W_hh_T = W_hh.T
    for t in range(seq_len):
        z = h @ W_hh_T + x0[:, t : t + 1] * w_in[None, :]
        m = (z > 0.0).astype(np.float64)
        masks[t] = m
        h = z * m
    mu_y = h @ W_oh.T

    A = np.broadcast_to(W_oh[None, :, :], (B, seq_len, d)).copy()
    J = np.empty((B, seq_len, seq_len), dtype=np.float64)
    for t in range(seq_len - 1, -1, -1):
        G = A * masks[t][:, None, :]
        J[:, :, t] = G @ w_in
        if t > 0:
            A = G @ W_hh

    J_scaled = J * np.sqrt(free_var)[:, None, :]
    cov_y = np.einsum("bik,bjk->bij", J_scaled, J_scaled)

    acc = 0.0
    for b in range(B):
        acc += scen_w[b] * clark_win_prob(mu_y[b], cov_y[b], int(targets[b]))

    flops_per_scen = 5760 + 9 * (2 * seq_len * d * d) + 10 * (2 * seq_len * d) + 2 * seq_len**3 + 600
    return float(acc), int(B * flops_per_scen)


def main():
    wdir = pathlib.Path(os.environ.get("ALGZOO_WEIGHTS_DIR", ROOT / "weights"))
    for nv, ng in [(1, 1), (2, 2), (3, 2), (4, 3)]:
        print(f"\n=== ALL OFFICIAL ARC MODELS | Q={nv}x{ng} (B={90*nv*ng}) ===")
        errs = []
        for p in sorted(wdir.glob("*.pth")):
            sd = torch.load(p, weights_only=True, map_location="cpu")
            W_ih = sd["rnn.weight_ih_l0"].double().numpy()
            W_hh = sd["rnn.weight_hh_l0"].double().numpy()
            W_oh = sd["linear.weight"].double().numpy()
            t0 = time.perf_counter()
            est, flops = cone_jacobian_mechanistic_estimate(W_ih, W_hh, W_oh, n_v2=nv, n_gap=ng)
            dt = (time.perf_counter() - t0) * 1000
            truth = true_accuracy_mc(W_ih, W_hh, W_oh, n_samples=200_000, seed=42)
            err = est - truth
            errs.append(err)
            n_eq = flops / 5760.0
            samp_rmse = math.sqrt(truth * (1 - truth) / n_eq)
            print(
                f"  {p.name:24s} | truth={truth:.4f} | mech={est:.4f} | err={err:+.4f} "
                f"| {dt:5.1f}ms | eq_N={n_eq:5.0f} (samp_RMSE={samp_rmse:.4f})"
            )
        print(f"  --> RMSE = {math.sqrt(float(np.mean(np.square(errs)))):.4f}")


if __name__ == "__main__":
    main()

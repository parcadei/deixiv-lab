"""Purely mechanistic (zero-input-sampling) accuracy estimator for ARC AlgZoo M_{16,10} (432 params).

Method: Order-Statistic Conditioned Analytical Moment Propagation (OSC-AMP).
"""
from __future__ import annotations

import math
import os
import pathlib
import time
import numpy as np
import torch

SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
ROOT = pathlib.Path(__file__).resolve().parent


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return INV_SQRT2PI * np.exp(-0.5 * x * x)


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + torch.erf(torch.from_numpy(x) / SQRT2).numpy())


def build_order_stat_quadrature(n_v2: int = 3, n_gap: int = 2):
    """Deterministic 2D quadrature over exact joint density of (v1, v2) for n=10 i.i.d. N(0,1)."""
    from numpy.polynomial.legendre import leggauss

    def gauss_beta(a: float, b: float, n: int):
        al, be = b - 1.0, a - 1.0
        diag = np.zeros(n)
        off = np.zeros(n - 1)
        for k in range(n):
            denom = (2 * k + al + be) * (2 * k + al + be + 2)
            diag[k] = (be * be - al * al) / denom if denom != 0 else 0.0
        for k in range(1, n):
            num = 4.0 * k * (k + al) * (k + be) * (k + al + be)
            den = (2 * k + al + be) ** 2 * ((2 * k + al + be) ** 2 - 1.0)
            off[k - 1] = math.sqrt(num / den)
        J = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        vals, vecs = np.linalg.eigh(J)
        nodes = 0.5 * (vals + 1.0)
        weights = vecs[0, :] ** 2
        return nodes, weights

    u_nodes, u_weights = gauss_beta(9.0, 2.0, n_v2)
    w_t, w_w = leggauss(n_gap)
    w_nodes = 0.5 * (w_t + 1.0)
    w_weights = 0.5 * w_w

    def norm_ppf(p: np.ndarray) -> np.ndarray:
        return SQRT2 * torch.erfinv(torch.from_numpy(2.0 * p - 1.0)).numpy()

    pts = []
    for u, wu in zip(u_nodes, u_weights):
        v2 = float(norm_ppf(np.array([u]))[0])
        phi_v2 = INV_SQRT2PI * math.exp(-0.5 * v2 * v2)
        lam = phi_v2 / u
        mu_lt = -lam
        var_lt = max(1e-8, 1.0 - v2 * lam - lam * lam)
        for w, ww in zip(w_nodes, w_weights):
            p1 = u + w * (1.0 - u)
            v1 = float(norm_ppf(np.array([p1]))[0])
            pts.append((wu * ww, v1, v2, mu_lt, var_lt))
    return pts


def clark_win_prob(mu: np.ndarray, cov: np.ndarray, target: int) -> float:
    """Analytical P(y_target > max_{k != target} y_k) via Clark's (1961) bivariate Gaussian max recursion."""
    n = len(mu)
    idx = [k for k in range(n) if k != target]
    m_d = mu[idx] - mu[target]
    c_tt = cov[target, target]
    c_it = cov[idx, target]
    C = cov[np.ix_(idx, idx)] - c_it[:, None] - c_it[None, :] + c_tt

    order = np.argsort(-m_d)
    m_d = m_d[order]
    C = C[np.ix_(order, order)]

    m_M = float(m_d[0])
    v_M = max(1e-12, float(C[0, 0]))
    cov_M_rem = C[0, 1:].copy()

    for step in range(1, len(idx)):
        m_b = float(m_d[step])
        v_b = max(1e-12, float(C[step, step]))
        rho_cov = float(cov_M_rem[0])
        a2 = max(1e-12, v_M + v_b - 2.0 * rho_cov)
        a = math.sqrt(a2)
        alpha = (m_M - m_b) / a
        phi_a = INV_SQRT2PI * math.exp(-0.5 * alpha * alpha)
        Phi_a = 0.5 * (1.0 + math.erf(alpha / SQRT2))

        m_new = m_M * Phi_a + m_b * (1.0 - Phi_a) + a * phi_a
        s2_new = (
            (m_M * m_M + v_M) * Phi_a
            + (m_b * m_b + v_b) * (1.0 - Phi_a)
            + (m_M + m_b) * a * phi_a
        )
        v_new = max(1e-12, s2_new - m_new * m_new)
        if step + 1 < len(idx):
            cov_b_rem = C[step, step + 1 :]
            cov_M_rem = Phi_a * cov_M_rem[1:] + (1.0 - Phi_a) * cov_b_rem
        m_M, v_M = m_new, v_new

    return 0.5 * (1.0 + math.erf(-m_M / math.sqrt(2.0 * v_M)))


def mechanistic_estimate_accuracy(
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    W_oh: np.ndarray,
    n_v2: int = 3,
    n_gap: int = 2,
) -> tuple[float, int]:
    d = W_hh.shape[0]
    seq_len = W_oh.shape[0]
    w_in = W_ih[:, 0]
    w_in_outer = np.outer(w_in, w_in)

    quad_pts = build_order_stat_quadrature(n_v2=n_v2, n_gap=n_gap)
    pairs = [(i1, i2) for i1 in range(seq_len) for i2 in range(seq_len) if i1 != i2]
    B = len(pairs) * len(quad_pts)

    in_mu = np.empty((B, seq_len), dtype=np.float64)
    in_var = np.empty((B, seq_len), dtype=np.float64)
    scen_w = np.empty(B, dtype=np.float64)
    targets = np.empty(B, dtype=np.int64)

    idx = 0
    inv90 = 1.0 / len(pairs)
    for i1, i2 in pairs:
        for qw, v1, v2, mu_lt, var_lt in quad_pts:
            in_mu[idx, :] = mu_lt
            in_var[idx, :] = var_lt
            in_mu[idx, i1] = v1
            in_var[idx, i1] = 0.0
            in_mu[idx, i2] = v2
            in_var[idx, i2] = 0.0
            scen_w[idx] = inv90 * qw
            targets[idx] = i2
            idx += 1

    mu_h = np.zeros((B, d), dtype=np.float64)
    cov_h = np.zeros((B, d, d), dtype=np.float64)
    W_hh_T = W_hh.T
    diag_idx = np.arange(d)

    for t in range(seq_len):
        mu_z = mu_h @ W_hh_T + in_mu[:, t : t + 1] * w_in[None, :]
        cov_z = np.einsum("ij,bjk,kl->bil", W_hh, cov_h, W_hh_T, optimize=True) + (
            in_var[:, t, None, None] * w_in_outer[None, :, :]
        )
        var_z = np.maximum(cov_z[:, diag_idx, diag_idx], 1e-12)
        std_z = np.sqrt(var_z)
        alpha = mu_z / std_z
        phi = norm_pdf(alpha)
        Phi = norm_cdf(alpha)

        mu_h = std_z * phi + mu_z * Phi
        m2_diag = (mu_z * mu_z + var_z) * Phi + mu_z * std_z * phi
        var_h = np.maximum(m2_diag - mu_h * mu_h, 1e-12)

        inv_std = 1.0 / std_z
        rho = np.clip(cov_z * inv_std[:, :, None] * inv_std[:, None, :], -0.999999, 0.999999)
        cov_h = (
            (Phi[:, :, None] * Phi[:, None, :]) * cov_z
            + 0.5 * (phi[:, :, None] * phi[:, None, :]) * (std_z[:, :, None] * std_z[:, None, :]) * (rho * rho)
        )
        cov_h[:, diag_idx, diag_idx] = var_h

    mu_y = mu_h @ W_oh.T
    cov_y = np.einsum("ij,bjk,kl->bil", W_oh, cov_h, W_oh.T, optimize=True)

    acc = 0.0
    for b in range(B):
        acc += scen_w[b] * clark_win_prob(mu_y[b], cov_y[b], int(targets[b]))

    flops_per_scen = seq_len * (4 * d**3 + 20 * d**2) + (2 * seq_len * d**2 + 2 * seq_len**2 * d + 500)
    total_flops = B * flops_per_scen
    return float(acc), int(total_flops)


@torch.no_grad()
def true_accuracy_mc(W_ih, W_hh, W_oh, n_samples: int = 200_000, seed: int = 0) -> float:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, W_oh.shape[0], generator=g)
    w_ih = torch.from_numpy(W_ih).float()
    w_hh = torch.from_numpy(W_hh).float()
    w_oh = torch.from_numpy(W_oh).float()
    h = torch.zeros(n_samples, W_hh.shape[0])
    for t in range(W_oh.shape[0]):
        h = torch.relu(h @ w_hh.T + x[:, t : t + 1] * w_ih.T)
    logits = h @ w_oh.T
    pred = logits.argmax(dim=-1)
    true_2nd = x.topk(2, dim=-1).indices[:, 1]
    return float((pred == true_2nd).float().mean().item())


def main():
    wdir = pathlib.Path(os.environ.get("ALGZOO_WEIGHTS_DIR", ROOT / "weights"))
    print("=== 1. ALL OFFICIAL ARC MODELS (n_v2=3, n_gap=2 -> Q=6, B=540) ===")
    for p in sorted(wdir.glob("*.pth")):
        sd = torch.load(p, weights_only=True, map_location="cpu")
        W_ih = sd["rnn.weight_ih_l0"].double().numpy()
        W_hh = sd["rnn.weight_hh_l0"].double().numpy()
        W_oh = sd["linear.weight"].double().numpy()
        t0 = time.perf_counter()
        est, flops = mechanistic_estimate_accuracy(W_ih, W_hh, W_oh, n_v2=3, n_gap=2)
        dt = (time.perf_counter() - t0) * 1000
        truth = true_accuracy_mc(W_ih, W_hh, W_oh, n_samples=200_000, seed=42)
        err = est - truth
        n_eq = flops / 5760.0
        samp_rmse = math.sqrt(truth * (1 - truth) / n_eq)
        print(
            f"{p.name:26s} | truth={truth:.4f} | mech={est:.4f} | err={err:+.4f} "
            f"| time={dt:5.1f}ms | eq_N={n_eq:6.0f} (samp_RMSE={samp_rmse:.4f})"
        )


if __name__ == "__main__":
    main()

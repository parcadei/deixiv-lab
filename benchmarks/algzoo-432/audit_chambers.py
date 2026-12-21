"""Independent diagnostics, never inputs to the estimator."""

import numpy as np
from scipy.special import ndtr


def conditional(W, rule, frozen=False, one_rival=False):
    """Recompute all local lines from scratch; no hinge updates or C CDF."""
    wi, wh, wo = W
    X, pairs, scale, _ = rule
    X = X * scale[:, None]
    w = wi[:, 0]
    h = np.zeros((len(X), len(w)))
    for x in X.T:
        h = np.maximum(0, h @ wh.T + x[:, None] * w)
    z = h @ wh.T
    r = np.arange(len(X))
    a, b = pairs.T
    top, second = X[r, a], X[r, b]
    root = np.divide(-z, w, out=np.full_like(z, np.inf), where=w != 0)
    cuts = np.sort(
        np.column_stack([second, top, root])
        if not frozen
        else np.column_stack([second, top]),
        axis=1,
    )
    bounds = np.column_stack([np.full(len(X), -np.inf), cuts, np.full(len(X), np.inf)])
    mass = np.zeros(len(X))
    for lo, hi in zip(bounds.T, bounds.T[1:]):
        # Only finite, distinct hinges are needed.
        if np.all(lo == hi):
            continue
        mid = (
            np.where(np.isfinite(lo), lo, hi - 2)
            + np.where(np.isfinite(hi), hi, lo + 2)
        ) / 2
        t = np.where(mid < second, b, np.where(mid < top, 9, a))
        mask = z + (0 if frozen else mid[:, None] * w) > 0
        # W_oh[t] - W_oh[j] is the output adjoint; contract only with active gates.
        adj = wo[t, None, :] - wo
        slope = np.einsum("bij,bj->bi", adj, mask * w)
        base = np.einsum("bij,bj->bi", adj, mask * z)
        if one_rival:
            y = (mask * z) @ wo.T
            y[r, t] = -np.inf
            rival = y.argmax(1)
            skip = np.arange(10) != rival[:, None]
            slope[skip] = 0
            base[skip] = 1
        intercept = np.divide(-base, slope, out=np.zeros_like(base), where=slope != 0)
        lower = np.maximum(lo, np.where(slope > 0, intercept, -np.inf).max(1))
        upper = np.minimum(hi, np.where(slope < 0, intercept, np.inf).min(1))
        loses = (base < 0) | ((base == 0) & (np.arange(10) < t[:, None]))
        valid = ~np.any((slope == 0) & loses, 1)
        mass += np.where(valid, np.maximum(ndtr(upper) - ndtr(lower), 0), 0)
    # Probability of changing the final gate relative to the x9=0 mask, given the prefix.
    flips = ndtr(-np.abs(root))
    return float(mass.mean()), flips.mean(0)


def diagnostics(W, rule, predict):
    estimate, _ = predict(W)
    split, flips = conditional(W, rule)
    assert abs(split - estimate) < 1e-10, (split, estimate)
    frozen, _ = conditional(W, rule, True)
    rival, _ = conditional(W, rule, True, True)
    return dict(
        independent_abs_diff=abs(estimate - split),
        frozen_final_gate=frozen,
        frozen_single_rival=rival,
        flip_probability_vs_zero=flips.tolist(),
        most_switching_gates=np.argsort(-flips)[:4].tolist(),
    )


def circuit(W, rule):
    keep = np.array([2, 4, 6, 7, 1])
    drop = np.setdiff1d(np.arange(16), keep)
    wi, wh, wo = W
    X = rule[0]
    h = np.zeros((len(X), 16))
    full = h.copy()
    for x in X.T:
        full = np.maximum(0, full @ wh.T + x[:, None] * wi.T)
        core = h[:, keep] @ wh[:, keep].T
        residual = h[:, drop] @ wh[:, drop].T
        h = np.maximum(0, core + residual + x[:, None] * wi.T)
    assert np.allclose(full, h)
    core_only = conditional((wi[keep], wh[np.ix_(keep, keep)], wo[:, keep]), rule)[0]
    return dict(
        neurons=keep.tolist(),
        isolated_accuracy=core_only,
        max_prefix_diff_restoring_residual=float(np.max(abs(full - h))),
    )


def gaussian_closure(W, plackett):
    """2x2 order-stat rule from baseline; isolate bivariate vs recurrent closure error."""
    from mechanistic_estimator import build_order_stat_quadrature, clark_win_prob

    wi, wh, wo = W
    a, b = np.where(~np.eye(10, dtype=bool))
    a, b = a.repeat(4), b.repeat(4)
    weights, first, second, mu, var = np.tile(
        build_order_stat_quadrature(2, 2), (90, 1)
    ).T
    X = np.tile(mu[:, None], (1, 10))
    V = np.tile(var[:, None], (1, 10))
    r = np.arange(len(X))
    X[r, a], X[r, b] = first, second
    V[r, a] = V[r, b] = 0
    h = np.zeros((len(X), len(wi)))
    cov = np.zeros((len(X), len(wi), len(wi)))
    diag = np.arange(len(wi))
    eig = []
    traces = []
    nodes, coeff = np.polynomial.legendre.leggauss(48)
    for x, v in zip(X.T, V.T):
        m = h @ wh.T + x[:, None] * wi.T
        S = wh @ cov @ wh.T + v[:, None, None] * (wi @ wi.T)
        sd = np.sqrt(np.maximum(S[:, diag, diag], 1e-12))
        alpha = m / sd
        d = sd[:, :, None] * sd[:, None, :]
        rho = np.clip(S / d, -0.999999, 0.999999)
        phi = np.exp(-(alpha**2) / 2) / np.sqrt(2 * np.pi)
        prob = ndtr(alpha)
        h = m * prob + sd * phi
        cov = (
            prob[:, :, None] * prob[:, None, :] * S
            + 0.5 * d * phi[:, :, None] * phi[:, None, :] * rho**2
        )
        if plackett:
            # Plackett dPhi2/drho = phi2; rho=sin(theta) cancels endpoint pole.
            A = alpha[:, :, None]
            B = alpha[:, None, :]
            # Price: Cov/d = integral_0^rho Phi2(A,B;t) dt. Swap the integrations.
            rho = np.clip(S / d, -1, 1)
            half = np.arcsin(rho) / 2
            joint = rho * prob[:, :, None] * prob[:, None, :]
            for node, w in zip(nodes, coeff):
                u = np.sin(half * (node + 1))
                joint += (
                    w
                    * half
                    * (rho - u)
                    * np.exp(-((A - u * B) ** 2 / (1 - u * u) + B * B) / 2)
                    / (2 * np.pi)
                )
            cov = d * joint
        cov[:, diag, diag] = (m * m + sd * sd) * prob + m * sd * phi - h * h
        eig.append(float(np.linalg.eigvalsh(cov).min()))
        traces.append(float(weights @ np.trace(cov, axis1=1, axis2=2) / 90))
    acc = (
        sum(
            w * clark_win_prob(y, C, int(t))
            for w, y, C, t in zip(weights, h @ wo.T, wo @ cov @ wo.T, b)
        )
        / 90
    )
    return dict(estimate=acc, min_eigenvalues=eig, mean_hidden_variance_trace=traces)


def check_reference(lib, weights_dir=None):
    """Check native counter, rotation orientation, readout and label against dense tensor."""
    from supercharged_estimator import models, reference

    angle = np.sqrt(7.0)
    values = reference(2, angle, lib, weights_dir=weights_dir)
    u = np.arange(1.0, 11.0)
    R = np.linalg.qr(np.sin(np.outer(u, u) * angle))[0]
    X = (2 * np.indices((2,) * 10).reshape(10, -1).T - 1) @ R
    labels = np.argsort(-X)[:, 1]

    # Compare with FP32 FMA order emulated using FP64 product + cast.
    def dense(h, matrix, acc):
        for k in range(h.shape[1]):
            acc = (acc + h[:, k, None].astype(np.float64) * matrix[:, k]).astype(
                np.float32
            )
        return acc

    diffs = []
    for name, W in models(weights_dir=weights_dir):
        wi, wh, wo = [v.astype(np.float32) for v in W]
        h = np.zeros((len(X), len(wi)))
        for x in X.T.astype(np.float32):
            h = np.maximum(dense(h, wh, x[:, None] * wi.T), 0)
        y = dense(h, wo, 0)
        diffs.append(abs(float((y.argmax(1) == labels).mean()) - values[name]))
    assert max(diffs) < 1e-12
    return max(diffs)

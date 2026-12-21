"""Deterministic AlgZoo rank cubature (Rao-Blackwellized Hybrid). RNG only for weight noise.

Run:
  python3 supercharged_estimator.py [--weights-dir PATH]

For predictions without labels use `predict = estimator(build(tmpdir), constants())`
then `predict((wi, wh, wo))` with float64 C-order matrices. `rank_rule.npz` is a cache
of universal nodes and CDF coefficients. `--rebuild-references` separately evaluates
the full 6^10 tensor rules (not part of prediction cost).
"""

import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SIGMAS = (0.005, 0.01, 0.02, 0.03, 0.05)


def resolve_weights_dir(weights_dir=None):
    return Path(weights_dir or os.environ.get("ALGZOO_WEIGHTS_DIR") or (ROOT / "weights"))


def models(seed=2026, weights_dir=None):
    wdir = resolve_weights_dir(weights_dir)
    names = [
        "example_2nd_argmax",
        *(f"zoo_16_10_seed{i}" for i in range(5)),
        "zoo_8_10_seed4",
    ]
    base = None
    for name in names:
        f = wdir / (name + ".pth")
        state = torch.load(f, weights_only=True, map_location="cpu")
        W = tuple(
            state[k].double().numpy()
            for k in ("rnn.weight_ih_l0", "rnn.weight_hh_l0", "linear.weight")
        )
        if f.stem.startswith("example"):
            base = W
        yield f.stem, W
    rng = np.random.default_rng(seed)
    for k in range(50):
        yield (
            f"noise{k}",
            tuple(x + rng.normal(0, SIGMAS[k % 5], x.shape) for x in base),
        )


def reference(order, angle, lib, seed=2026, weights_dir=None):
    import ctypes as ct
    from concurrent.futures import ThreadPoolExecutor

    f = ct.CDLL(str(lib)).reference
    f.argtypes = [ct.c_int, ct.c_int] + [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ] * 6
    f.restype = ct.c_double
    if order not in range(2, 7):
        raise ValueError("supported tensor orders: 2 through 6")
    x, w = np.polynomial.hermite_e.hermegauss(order)
    w /= w.sum()
    u = np.arange(1.0, 11.0)
    R = np.linalg.qr(np.sin(np.outer(u, u) * angle))[0].copy()
    assert np.allclose(R.T @ R, np.eye(10))

    def run(item):
        name, (wi, wh, wo) = item
        d = len(wi)
        assert (
            d in (8, 16)
            and wi.shape == (d, 1)
            and wh.shape == (d, d)
            and wo.shape == (10, d)
        )
        return name, f(order, d, x, w, R, wi, wh, wo)

    with ThreadPoolExecutor(10) as pool:
        return dict(pool.map(run, list(models(seed, weights_dir=weights_dir))))


def constants():
    """Ten vertices of a regular simplex per top-two prefix stratum.
    Pair-dependent DCT/shift basis; after rotation E[g]=0, E[gg']=I exactly.
    The discrete third slot is a cyclic approximation, NOT independent of g.
    """
    from scipy.fft import dct
    from scipy.special import ndtr, ndtri, eval_hermitenorm
    from math import factorial

    a, b = np.where(~np.eye(9, dtype=bool))
    simplex = np.linalg.qr(np.ones((10, 1)), mode="complete")[0][:, 1:] * np.sqrt(10)
    Q = dct(np.eye(9), norm="ortho")
    shift = np.stack([np.roll(np.eye(9), i, 0) for i in range(9)])
    g = simplex @ Q @ shift[a] @ Q.T @ shift[b] @ Q
    assert np.allclose(g.mean(1), 0) and np.allclose(
        g.transpose(0, 2, 1) @ g / 10, np.eye(9)
    )
    p = ndtr(g.reshape(-1, 9))
    u = p[:, 0] ** (1 / 9)
    v = u * p[:, 1] ** (1 / 8)
    z = v * p[:, 2] ** (1 / 7)
    a, b = a.repeat(10), b.repeat(10)
    r = np.arange(len(a))
    X = np.zeros((len(r), 9))
    X[r, a], X[r, b] = u, v
    third = np.where(X == 0)[1].reshape(-1, 7)[r, r % 7]
    X[r, third] = z
    X[X == 0] = (z[:, None] * p[:, 3:]).ravel()
    X = ndtri(X)
    scale = np.abs(X[r, b])
    assert np.all(scale > 0)
    X /= scale[:, None]
    assert np.array_equal(np.argsort(-X)[:, :3], np.c_[a, b, third])
    t = np.arange(-36, 37) / 4
    pdf = np.exp(-t * t / 2) / np.sqrt(2 * np.pi)
    coeff = [
        (-1) ** k * eval_hermitenorm(k, t) * pdf / factorial(k + 1) for k in range(12)
    ]
    return X, np.c_[a, b].astype(np.int32), scale, np.column_stack([t, ndtr(t), *coeff])


def build(directory):
    import shutil
    import subprocess

    cc = os.environ.get("CC", "clang")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib = Path(directory) / f"rank{ext}"
    cmd = [
        cc,
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O3",
        "-march=native",
        "-fPIC",
        "-shared",
        str(ROOT / "cubature.c"),
        "-lm",
        "-o",
        str(lib),
    ]
    subprocess.run(cmd, check=True)
    if sys.platform == "darwin" and shutil.which("codesign"):
        subprocess.run(["codesign", "-fs", "-", str(lib)], check=True)
    return lib


def estimator(lib, rule):
    import ctypes as ct

    f = ct.CDLL(str(lib)).estimate
    arr = np.ctypeslib.ndpointer
    fp = arr(dtype=np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [
        ct.c_int,
        ct.c_int,
        fp,
        arr(dtype=np.int32, flags="C_CONTIGUOUS"),
        fp,
        fp,
        fp,
        fp,
        fp,
        arr(dtype=np.int64, flags="C_CONTIGUOUS"),
    ]
    f.restype = ct.c_double
    X, pairs, scales, table = rule
    n = len(X)
    if not (
        X.shape == (n, 9)
        and pairs.shape == (n, 2)
        and scales.shape == (n,)
        and table.shape == (73, 14)
        and 0 < n < 2**31 // 9
        and pairs.min() >= 0
        and pairs.max() < 9
    ):
        raise ValueError("invalid quadrature array dimensions or rank indices")

    def predict(W):
        wi, wh, wo = W
        d = len(wi)
        if (
            d not in (8, 16)
            or wi.shape != (d, 1)
            or wh.shape != (d, d)
            or wo.shape != (10, d)
        ):
            raise ValueError("expected AlgZoo M_{8 or 16,10}")
        if not all(np.isfinite(x).all() for x in W):
            raise ValueError("nonfinite weights")
        cost = np.zeros(5, dtype=np.int64)
        value = f(n, d, *rule, *W, cost)
        assert 0 <= value <= 1
        return value, dict(
            zip(
                ("shared", "prefix", "gate_sweep", "margin", "integration"),
                map(int, cost),
            )
        )

    return predict


RADICANDS = (7, 11, 13)


def summary(rows, label="reference"):
    p = np.array([r[label] for r in rows])
    y = np.array([r["estimate"] for r in rows])
    inv = np.array([1 / r["N_eq"] for r in rows])
    mse = float(np.mean((p - y) ** 2))
    sampling = float(np.mean(p * (1 - p) * inv))
    t = 2 * np.sqrt(mse) + np.sqrt(np.mean(inv**2))
    radius = (
        max(0.0, (np.sqrt(t * t + 4 * (sampling - mse)) - t) / 2)
        if mse < sampling
        else 0.0
    )
    flops = np.mean([r["flops"] for r in rows])
    return dict(
        n=len(rows),
        mean_flops=flops,
        mean_N_eq=np.mean(1 / inv),
        MSE_mech=mse,
        MSE_equal_FLOP_sampling=sampling,
        MSE_ratio=mse / sampling,
        RMSE=np.sqrt(mse),
        sampling_RMSE=np.sqrt(sampling),
        rms_reference_error_tolerance=radius,
        individual_wins=int(np.sum((p - y) ** 2 <= p * (1 - p) * inv)),
    )


def benchmark(lib, rule, refs, weights_dir=None):
    import hashlib
    import json
    from audit_chambers import (
        diagnostics,
        conditional,
        check_reference,
        circuit,
        gaussian_closure,
    )
    from cone_jacobian_estimator import cone_jacobian_mechanistic_estimate

    predict = estimator(lib, rule)
    cases = []
    checks = {"native_reference_q2_max_abs_diff": check_reference(lib, weights_dir=weights_dir)}
    for seed in [2026, 2027]:
        for name, W in models(seed, weights_dir=weights_dir):
            noisy = name.startswith("noise")
            if not noisy and seed != 2026:
                continue
            pred, ledger = predict(W)
            flops = sum(ledger.values())
            d = len(W[0])
            forward = 20 * (d * d + 2 * d)
            upper = (
                3 * d * d
                + 20 * d
                + len(rule[0]) * (11 * d + 16 * d * d + 72 * d + (27 + 58) * (d + 3))
                + 1
            )
            assert flops <= upper
            labels = [refs[str(seed)][str(k)][name] for k in RADICANDS]
            p = float(np.mean(labels))
            row = dict(
                name=name,
                weights_sha256=hashlib.sha256(
                    b"".join(x.tobytes() for x in W)
                ).hexdigest(),
                estimate=pred,
                reference=p,
                rotated_GH6=labels,
                flops=flops,
                dense_upper=upper,
                ledger=ledger,
                forward=forward,
                N_eq=flops / forward,
                error=pred - p,
                sq_error=(pred - p) ** 2,
                sampling_mse=p * (1 - p) * forward / flops,
            )
            if noisy:
                k = int(name[5:])
                row.update(weight_seed=seed, sigma=SIGMAS[k % 5])
                row["independent_abs_diff"] = abs(conditional(W, rule)[0] - pred)
                assert row["independent_abs_diff"] < 1e-10
            else:
                checks[name] = diagnostics(W, rule, predict)
                if name.startswith("example"):
                    checks[name]["circuit"] = circuit(W, rule)
                if name.startswith("example") or name.endswith("seed0"):
                    for flag in [False, True]:
                        checks[name]["plackett48" if flag else "mehler2"] = (
                            gaussian_closure(W, flag)
                        )
            cases.append(row)

    archive = json.loads((ROOT / "algzoo_432_results.json").read_text())
    clean = cases[:6]
    holdout = cases[6:7]
    noisy = cases[7:57]
    blind = cases[57:]
    assert len(blind) == 50 and holdout[0]["forward"] == 1600
    for row, old in zip(clean, archive["models"], strict=True):
        assert old["file"] == row["name"] + ".pth"
        row.update(archived=old["truth"], old_clark=old["clark_acc"])
    for row, old, (_, W) in zip(
        noisy[:30], archive["perturbs"], list(models(weights_dir=weights_dir))[7:37], strict=True
    ):
        prior, cost = cone_jacobian_mechanistic_estimate(*W, 2, 2)
        assert abs(prior - old["est"]) < 1e-10 and old["sigma"] == row["sigma"]
        row.update(archived=old["truth"], old_clark=prior)
    archived = clean + noisy[:30]
    checks["archive_vs_GH6_RMSE"] = np.sqrt(
        np.mean([(r["archived"] - r["reference"]) ** 2 for r in archived])
    )
    checks["prefix_negative_v2_nodes"] = int(
        np.sum(rule[0][np.arange(len(rule[0])), rule[1][:, 1]] < 0)
    )
    checks["prefix_negative_v2_exact_mass"] = 10 / 512
    checks["baseline_reported_flops"] = cost
    checks["baseline_reported_ratio"] = archive["perturb_mse_ratio"]
    groups = {
        "official6": clean,
        "noisy50": noisy,
        "extension20": noisy[30:],
        "replication50": blind,
        "width8": holdout,
    }
    stats = {k: summary(rows) for k, rows in groups.items()}
    for k, rows in groups.items():
        stats[k]["ratio_at_dense_upper"] = summary(
            [dict(r, N_eq=r["dense_upper"] / r["forward"]) for r in rows]
        )["MSE_ratio"]
        stats[k]["ratios_by_rotation"] = [
            summary([dict(r, reference=r["rotated_GH6"][i]) for r in rows])["MSE_ratio"]
            for i in range(3)
        ]
        worst = sum(
            max((r["estimate"] - v) ** 2 for v in r["rotated_GH6"]) for r in rows
        )
        least = sum(
            min(v * (1 - v) for v in r["rotated_GH6"]) / r["N_eq"] for r in rows
        )
        stats[k]["ratio_upper_if_p_inside_rotation_range"] = worst / least
    stats["archived6"] = summary(clean, "archived")
    stats["archived30"] = summary(noisy[:30], "archived")
    stats["noisy50"]["by_sigma"] = {
        str(s): summary([r for r in noisy if r["sigma"] == s]) for s in SIGMAS
    }
    stats["noisy50"]["FLOP_reduction_vs_reported_baseline"] = (
        cost / stats["noisy50"]["mean_flops"]
    )
    return dict(
        method="9-prefix top-two strata x 10 Gaussian regular-simplex vertices; cyclic third ranks; exact last-coordinate rank + ReLU + margin sweep",
        scope="Finite deterministic cubature, not an exact 10-D integral or a proof of population dominance. No MC/QMC inputs, regression or model-specific quadrature constants.",
        protocol="ARC noisy-weight criterion, local extension, not an ARC-prescribed 50-vector list. NumPy default_rng, float64 additive iid Gaussian noise on example in ih,hh,oh order. Cycle sigmas 10 times.",
        selection="Exploratory: official six and first 30 archived scores seen during method development (rank transforms, rotations, quadrature orders, choice of integrated coordinate). No constants fitted to labels. Rule fixed before scoring extension and 2027 replication.",
        reference_method="Mean of three full 6^10 tensor Gauss-Hermite rules rotated by QR(sin(ij sqrt(k))) for i,j=1..10, k=7,11,13. FP64 weights of quadrature, FP32 network. Separate evaluation only. Archived labels are pre-existing MC estimates; no random inputs generated here.",
        accounting="Model-dependent FP arithmetic: FMA=2, abs/neg/div=1, CDF 27 interior (degree 12 Horner), 0 saturated. No charge for comparisons, integer/index, memory, universal pretabulated rule, model generation, diagnostic ablations or reference labels. Dense sample cost 20*(d^2+2d). Ratio of means with per-model N_eq, not mean of ratios.",
        tolerance="Sufficient (not measured) RMS label error for ratio < 1: (RMSE+e)^2 < sampling_MSE - e*RMS(1/N_eq). No certified label bounds.",
        ablation="Diagnostic only: frozen_final_gate holds the last ReLU mask at x9=0; frozen_single_rival also restricts to strongest rival there. Flip probabilities conditional on prefix cubature. Plackett uses 48-node Price integral, same recurrent Gaussian and Clark closure as Mehler. Dense upper assumes no active skipping or merged wins.",
        source_sha256={
            n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
            for n in [
                "supercharged_estimator.py",
                "cubature.c",
                "audit_chambers.py",
                "rank_rule.npz",
                "algzoo_432_results.json",
                "mechanistic_estimator.py",
                "cone_jacobian_estimator.py",
                "gh6_references.json",
            ]
        },
        summaries=stats,
        checks=checks,
        cases=cases,
    )


if __name__ == "__main__":
    import argparse
    import json
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Path to directory with ARC .pth weights (or set ALGZOO_WEIGHTS_DIR)",
    )
    parser.add_argument(
        "--rebuild-references",
        action="store_true",
        help="recompute expensive evaluation-only GH6 tables",
    )
    parser.add_argument(
        "--write-receipt",
        action="store_true",
        help="overwrite SUPERCHARGED_RECEIPT.json with fresh run output",
    )
    args = parser.parse_args()
    wdir = resolve_weights_dir(args.weights_dir)
    if not (wdir / "example_2nd_argmax.pth").exists():
        raise SystemExit(
            f"Weights not found in {wdir}. Run `python3 download_weights.py` or pass --weights-dir / ALGZOO_WEIGHTS_DIR."
        )
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        with np.load(ROOT / "rank_rule.npz") as data:
            rule = tuple(data.values())
        for stored, fresh in zip(rule, constants(), strict=True):
            np.testing.assert_allclose(stored, fresh, atol=1e-12)
        path = ROOT / "gh6_references.json"
        if args.rebuild_references:
            refs = {
                str(s): {
                    str(k): reference(6, np.sqrt(k), lib, s, weights_dir=wdir)
                    for k in RADICANDS
                }
                for s in (2026, 2027)
            }
            path.write_text(json.dumps(refs, indent=2, allow_nan=False))
        receipt = benchmark(lib, rule, json.loads(path.read_text()), weights_dir=wdir)
        if args.write_receipt:
            (ROOT / "SUPERCHARGED_RECEIPT.json").write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n"
            )
        else:
            stored_receipt = json.loads((ROOT / "SUPERCHARGED_RECEIPT.json").read_text())
            for suite in ("official6", "noisy50", "extension20", "replication50", "width8"):
                assert np.isclose(
                    receipt["summaries"][suite]["MSE_ratio"],
                    stored_receipt["summaries"][suite]["MSE_ratio"],
                    rtol=0,
                    atol=1e-12,
                ), f"Mismatch in {suite}"
        print(json.dumps(receipt["summaries"], indent=2))

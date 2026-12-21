"""Standalone Path A v1 estimator. Run: python3 -B orderstat_closure.py [--weights-dir PATH]."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import erf, ndtr, eval_hermitenorm
from scipy.stats import binom
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIGMAS = (0.005, 0.01, 0.02, 0.03, 0.05)
KEYS = ("rnn.weight_ih_l0", "rnn.weight_hh_l0", "linear.weight")
LEDGER = (
    "coefficient_map",
    "residual_map",
    "projection",
    "normal",
    "price",
    "margin",
    "aggregation",
)


def resolve_weights_dir(weights_dir=None):
    return Path(weights_dir or os.environ.get("ALGZOO_WEIGHTS_DIR") or (ROOT / "weights"))


def half_gaps(n):
    """First and raw second moments of ascending half-normal spacings from 0."""
    if not n:
        return np.empty(0), np.empty((0, 0))
    t, w = np.polynomial.legendre.leggauss(80)
    x, w = (t + 1) * 5, w * 5
    y = x[:, None] * x / 10
    F = erf(x / math.sqrt(2))
    H = erf(y / math.sqrt(2))
    dx = w * np.exp(-x * x / 2) * math.sqrt(2 / math.pi)
    dy = x[:, None] / 10 * w * np.exp(-y * y / 2) * math.sqrt(2 / math.pi)
    m, G = np.empty(n), np.empty((n, n))
    fac = math.factorial
    for i in range(n):
        px = dx * F**i * (1 - F) ** (n - i - 1) * n * math.comb(n - 1, i)
        m[i], G[i, i] = px @ x, px @ (x * x)
        for j in range(i):
            density = (
                H**j * (F[:, None] - H) ** (i - j - 1) * (1 - F[:, None]) ** (n - i - 1)
            )
            c = fac(n) / (fac(j) * fac(i - j - 1) * fac(n - i - 1))
            G[i, j] = G[j, i] = c * ((dx * x) @ ((dy * y * density).sum(1)))
    assert (
        abs(G.trace() - n) < 1e-10 and abs(m.sum() - n * math.sqrt(2 / math.pi)) < 1e-10
    )
    D = np.eye(n) - np.eye(n, k=-1)
    return D @ m, D @ G @ D.T


def moments():
    gaps = [half_gaps(n) for n in range(11)]
    tables = []
    for k in range(11):
        a, A = gaps[k]
        b, B = gaps[10 - k]
        M = np.outer(a, b)
        G = np.block([[A, M], [M.T, B]])
        m = np.r_[a, b]
        assert np.linalg.eigvalsh(G - np.outer(m, m)).min() > 0
        tables.append(np.vstack((m, np.linalg.cholesky(G))))
    return np.stack(tables)


def strata(full=False, rotations=1):
    a, b = np.where(~np.eye(10, dtype=bool))
    if full:
        a, b = a.repeat(11), b.repeat(11)
        k = np.tile(np.arange(11), 90)
        mass = binom.pmf(k, 10, 0.5) / 90
    else:
        j = a + 10 * ((b - (a < b) + a * 4) % 9)
        assert len(np.unique(j)) == 90
        k = binom.ppf((j + 0.5) / 90, 10, 0.5).astype(int)
        mass = np.full(90, 1 / 90)
    a, b, k = (x.repeat(rotations) for x in (a, b, k))
    mass = mass.repeat(rotations) / rotations
    rem = np.arange(10)
    tail = np.where((rem != a[:, None]) & (rem != b[:, None]))[1].reshape(-1, 8)
    shift = 3 * a + 5 * b + k + np.arange(len(k)) % rotations
    index = (np.array([0, 1, 7, 2, 6, 3, 5, 4]) + shift[:, None]) % 8
    order = np.column_stack((a, b, np.take_along_axis(tail, index, axis=1)))
    assert np.all(np.sort(order, axis=1) == rem)
    assert abs(math.fsum(mass) - 1) < 1e-14
    return np.column_stack((k, b, order.argsort(axis=1))).astype(np.int32), mass


def constants(q):
    x = np.arange(-36, 37) * 0.25
    pdf = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    normal = np.column_stack(
        [
            x,
            ndtr(x),
            *[
                (-1) ** i * pdf * eval_hermitenorm(i, x) / math.factorial(i + 1)
                for i in range(12)
            ],
        ]
    )
    z = np.arange(321) / 8
    ex = np.column_stack([z, *[np.exp(-z) / math.factorial(i) for i in range(9)]])
    t, w = np.polynomial.legendre.leggauss(q)
    u = 1 - ((1 - t) / 2) ** 2
    price = np.column_stack([u, (1 - u) * w * (1 - t) / (4 * math.pi)])
    return normal, ex, price


def build(directory):
    cc = os.environ.get("CC", "clang")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib = Path(directory) / f"closure{ext}"
    subprocess.run(
        [
            cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            str(HERE / "closure.c"),
            "-lm",
            "-o",
            str(lib),
        ],
        check=True,
    )
    if sys.platform == "darwin" and shutil.which("codesign"):
        subprocess.run(["codesign", "-fs", "-", str(lib)], check=True)
    f = ct.CDLL(str(lib)).estimate

    def arr(dtype):
        return np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")

    f.argtypes = (
        [ct.c_int] * 4 + [arr(np.int32)] + [arr(np.float64)] * 8 + [arr(np.int64)]
    )
    f.restype = ct.c_double
    return f


def predict(f, W, rule, table, coeff, mode=0):
    d = len(W[0])
    if (
        d not in (8, 16)
        or [x.shape for x in W] != [(d, 1), (d, d), (10, d)]
        or not all(np.isfinite(x).all() for x in W)
    ):
        raise ValueError("expected finite bias-free weights")
    ledger = np.zeros(len(LEDGER), np.int64)
    p = f(d, len(rule[0]), len(coeff[2]), mode, *rule, table, *coeff, *W, ledger)
    assert 0 <= p <= 1 and (ledger >= 0).all()
    return p, dict(zip(LEDGER, ledger.tolist()))


def models(weights_dir=None):
    wdir = resolve_weights_dir(weights_dir)
    base = None
    for name in [
        "example_2nd_argmax",
        *(f"zoo_16_10_seed{i}" for i in range(5)),
        "zoo_8_10_seed4",
    ]:
        state = torch.load(
            wdir / (name + ".pth"), weights_only=True, map_location="cpu"
        )
        W = tuple(state[key].double().contiguous().numpy() for key in KEYS)
        if name.startswith("example"):
            base = W
        yield "width8" if len(W[0]) == 8 else "official6", 2026, name, W
    for seed, suite in [(2026, "noisy50"), (2027, "replication50")]:
        rng = np.random.default_rng(seed)
        for i in range(50):
            yield suite, seed, f"noise{i}", tuple(
                x + rng.normal(0, SIGMAS[i % 5], x.shape) for x in base
            )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def self_check(f, table, rule, coeff, weights_dir=None):
    wi, wh, wo = np.zeros((8, 1)), np.zeros((8, 8)), np.zeros((10, 8))
    wi[:2, 0] = [1, -1]
    wo[0, :2] = 1
    fixed, ledger = predict(f, (wi, wh, wo), rule, table, coeff)
    assert abs(fixed - 0.1) < 1e-14 and ledger["price"] == ledger["residual_map"] == 0
    wo.fill(0)
    tie, _ = predict(f, (wi, wh, wo), rule, table, coeff)
    assert tie == 0
    _, _, _, W = next(models(weights_dir=weights_dir))
    p, counts = predict(f, W, rule, table, coeff)
    scaled, counts2 = predict(f, (2 * W[0], W[1], W[2]), rule, table, coeff)
    assert abs(p - scaled) < 1e-13 and counts == counts2 and counts["price"] > 0
    shifted, _ = predict(f, (W[0], W[1], W[2] + 1), rule, table, coeff)
    assert abs(p - shifted) < 1e-12
    return dict(
        fixed_class=fixed,
        strict_tie=tie,
        positive_scaling_delta=scaled - p,
        logit_translation_delta=shifted - p,
    )


def predictions(f, weights_dir=None):
    table = moments()
    fast, dense = strata(), strata(full=True)
    coeff, high = constants(8), constants(32)
    checks = self_check(f, table, fast, coeff, weights_dir=weights_dir)
    checks["positive_count_histogram"] = np.bincount(
        fast[0][:, 0], minlength=11
    ).tolist()
    cases = []
    for suite, seed, name, W in models(weights_dir=weights_dir):
        p, ledger = predict(f, W, fast, table, coeff)
        d = len(W[0])
        row = dict(
            suite=suite,
            name=name,
            weights_sha256=digest(b"".join(x.tobytes() for x in W)),
            estimate=p,
            ledger=ledger,
            flops=sum(ledger.values()),
            forward=20 * (d * d + 2 * d),
        )
        if name.startswith("noise"):
            row.update(weight_seed=seed, sigma=SIGMAS[int(name[5:]) % 5])
        alt = {}
        for key, rule, co, mode in [
            ("all_counts990", dense, coeff, 0),
            ("price32", fast, high, 0),
            ("shared_scale", fast, coeff, 1),
            ("raw_margin", fast, coeff, 2),
        ]:
            y, L = predict(f, W, rule, table, co, mode)
            alt[key] = dict(estimate=y, flops=sum(L.values()))
        if name == "example_2nd_argmax":
            y, L = predict(f, W, strata(True, 8), table, coeff)
            checks["example_all_counts_8_rotations"] = dict(
                estimate=y, flops=sum(L.values())
            )
        row["diagnostics"] = alt
        cases.append(row)
    return cases, checks


def score(cases):
    ref_file = ROOT / "gh6_references.json"
    baseline = json.loads((ROOT / "SUPERCHARGED_RECEIPT.json").read_text())
    assert digest(ref_file.read_bytes()) == baseline["source_sha256"][ref_file.name]
    refs = json.loads(ref_file.read_text())
    old = {(r.get("weight_seed", 2026), r["name"]): r for r in baseline["cases"]}
    assert len(cases) == len(old) == 107
    for r in cases:
        seed, name = r.get("weight_seed", 2026), r["name"]
        other = old.pop((seed, name))
        labels = [refs[str(seed)][str(k)][name] for k in (7, 11, 13)]
        assert (
            r["weights_sha256"] == other["weights_sha256"]
            and labels == other["rotated_GH6"]
        )
        p = sum(labels) / 3
        assert 0 < p < 1 and abs(p - other["reference"]) < 1e-14
        eq = r["flops"] / r["forward"]
        err = r["estimate"] - p
        samp = p * (1 - p) / eq
        r.update(
            reference=p,
            rotated_GH6=labels,
            N_eq=eq,
            error=err,
            sq_error=err**2,
            sampling_mse=samp,
            MSE_ratio=err**2 / samp,
        )
    assert not old


def summary(rows, key=None):
    p = np.array([r["reference"] for r in rows])
    vals = [r if key is None else r["diagnostics"][key] for r in rows]
    y = np.array([v["estimate"] for v in vals])
    flops = np.array([v["flops"] for v in vals])
    eq = flops / np.array([r["forward"] for r in rows])
    e = y - p
    s = p * (1 - p) / eq
    mse = np.mean(e**2)
    return dict(
        n=len(rows),
        mean_flops=flops.mean(),
        mean_N_eq=eq.mean(),
        bias=e.mean(),
        RMSE=np.sqrt(mse),
        MSE_mech=mse,
        sampling_RMSE=np.sqrt(s.mean()),
        MSE_equal_FLOP_sampling=s.mean(),
        MSE_ratio=mse / s.mean(),
        RMSE_gap=np.sqrt(mse) - np.sqrt(s.mean()),
        individual_wins=int(np.sum(e**2 <= s)),
        max_abs_change_from_primary=float(
            np.max(abs(y - [r["estimate"] for r in rows]))
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--write-receipt", action="store_true")
    args = parser.parse_args()
    wdir = resolve_weights_dir(args.weights_dir)
    if not (wdir / "example_2nd_argmax.pth").exists():
        raise SystemExit(
            f"Weights not found in {wdir}. Run `python3 ../download_weights.py` or pass --weights-dir / ALGZOO_WEIGHTS_DIR."
        )
    with tempfile.TemporaryDirectory() as td:
        cases, checks = predictions(build(td), weights_dir=wdir)
    score(cases)
    groups = {
        s: [r for r in cases if r["suite"] == s]
        for s in ("official6", "noisy50", "replication50", "width8")
    }
    summaries = {s: summary(rows) for s, rows in groups.items()}
    print(json.dumps(summaries, indent=2))
    if args.write_receipt:
        diagnostics = {
            key: {s: summary(rows, key) for s, rows in groups.items()}
            for key in cases[0]["diagnostics"]
        }
        receipt = dict(
            method="Signed order-gap cone projection + Gaussian residual Price/Plackett closure + sequential Gaussian margin truncation",
            prefix_input_evaluations=0,
            summaries=summaries,
            diagnostics=diagnostics,
            checks=checks,
            outcome=dict(beats_all=all(v["MSE_ratio"] < 1 for v in summaries.values())),
            cases=cases,
        )
        (HERE / "PATH_A_RECEIPT.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()

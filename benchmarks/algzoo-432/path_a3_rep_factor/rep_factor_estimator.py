"""Standalone Path A3 estimator (Zero-Input Representational Factorization).

Run:
  python3 -B rep_factor_estimator.py eval [--weights-dir PATH]
  python3 -B rep_factor_estimator.py check [--weights-dir PATH]
  python3 -B rep_factor_estimator.py verify
"""

import argparse
import ctypes as ct
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "path_a_orderstat"))
import orderstat_closure as old

LEDGER = (
    "coefficient_map",
    "factor_map",
    "diagonal",
    "projection",
    "normal",
    "margin",
    "refinement",
    "aggregation",
)
COUNTERS = ("nodes", "parent_maps", "refined", "zero_diagonal_skips", "one_sign")
PAIRS = list(itertools.permutations(range(10), 2))
PRIMARY = (4, 2, "gf16", False, 0, 0.5)
LOCK = HERE / "DESIGN_LOCK.json"
RECEIPT = HERE / "PATH_A3_RECEIPT.json"


def resolve_weights_dir(weights_dir=None):
    return Path(weights_dir or os.environ.get("ALGZOO_WEIGHTS_DIR") or (ROOT / "weights"))


def build(td):
    cc = os.environ.get("CC", "clang")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib = Path(td) / f"rep_factor{ext}"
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
            str(HERE / "rep_factor.c"),
            "-lm",
            "-o",
            str(lib),
        ],
        check=True,
    )
    if sys.platform == "darwin" and shutil.which("codesign"):
        subprocess.run(["codesign", "-fs", "-", str(lib)], check=True)

    def arr(t):
        return np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")

    f = ct.CDLL(str(lib)).estimate
    f.argtypes = (
        [ct.c_int] * 4
        + [ct.c_double, ct.c_int, arr(np.int32)]
        + [arr(np.float64)] * 5
        + [arr(np.int64), arr(np.float64)]
    )
    f.restype = ct.c_double
    if shutil.which("nm"):
        imports = subprocess.check_output(["nm", "-u", str(lib)], text=True)
        assert not any(x in imports for x in ["_erf", "_exp", "_log", "_cholesky"])
    return f


@cache
def cdf():
    x = np.arange(-1152, 1153) / 128
    y = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return np.column_stack([x, ndtr(x), y, -x * y / 2, (x * x - 1) * y / 6])


@cache
def gaps():
    return old.moments()


def basis(m, symmetric, inject):
    k = 5
    mu = gaps()[k, 0]
    C = gaps()[k, 1:]
    incidence = np.zeros((10, 10))
    for i in range(k):
        incidence[i, : k - i] = 1
    for i in range(k, 10):
        incidence[i, k : i + 1] = -1
    cuts = [0, *range(7 - m, 6), 10]
    groups = np.zeros((m, 10))
    for i, (a, b) in enumerate(itertools.pairwise(cuts)):
        groups[i, a:b] = 1
    groups = np.roll(groups, 1, axis=0)
    mean = groups @ mu
    cov = groups @ C @ C.T @ groups.T
    A = (incidence * mu) @ groups.T / mean
    if symmetric:
        A[2:] = A[2:].mean(0)
    diff = (incidence - A @ groups) @ C
    var = (diff * diff).sum(1)
    if symmetric:
        var[2:] = var[2:].mean()
    assert np.allclose(A[:2] @ groups, incidence[:2]) and np.allclose(groups.sum(0), 1)
    table = np.zeros((18, 5))
    table[0, :m] = mean
    table[1 : 1 + m, :m] = np.linalg.cholesky(cov)
    table[6:16, :m] = A
    if inject:
        table[16:].flat[:] = np.sqrt(np.where(var > 1e-18, var, 0))
    return table


@cache
def balanced(s):
    labels = {}
    for b in range(10):
        other = [j for j in range(10) if j != b]
        z = (b + s) % 8 + 1
        if s >= 8:
            other = other[::2] + other[1::2]
        for j, a in enumerate(other):
            row = [a, b]
            for l in (range(1, 9) if s < 16 else [1, 3, 4, 2, 6, 8, 5, 7]):
                real = (j % 3 + l % 3 * (z % 3) - l // 3 * (z // 3)) % 3
                imag = (j // 3 + l % 3 * (z // 3) + l // 3 * (z % 3)) % 3
                row.append(other[real + imag * 3])
            labels[a, b] = tuple(row.index(x) for x in range(10))
        for t in other:
            assert sorted(labels[a, b][t] for a in other) == [0, *range(2, 10)]
    assert all(sorted(r) == list(range(10)) for r in labels.values())
    return labels


@cache
def design(m, kind, inject, share=True):
    symmetric = kind == "pool"
    tables = basis(m, symmetric, inject)
    if not symmetric:
        roles = balanced(int(kind[2:]))
    edges = []
    layer = [(0, list(enumerate(PAIRS)))]
    for t in range(10):
        nxt = []
        for parent, cells in layer:
            children = {}
            for i, (a, b) in cells:
                h = (
                    (0 if a == t else 1 if b == t else 2)
                    if symmetric
                    else roles[a, b][t]
                )
                children.setdefault((h, 0 if share else i), []).append((i, (a, b)))
            for (h, _), group in children.items():
                a, b = group[0][1]
                edges.append((parent, h, 10 * a + b if t == 9 else -1))
                nxt.append((len(edges), group))
        layer = nxt
    assert len(layer) == 90 and (not symmetric or len(edges) == (428 if share else 900))
    assert sorted(t for _, _, t in edges if t >= 0) == [10 * a + b for a, b in PAIRS]
    return np.array(edges, np.int32), tables


def models(blind=False, weights_dir=None):
    wdir = resolve_weights_dir(weights_dir)
    names = ["example_2nd_argmax"] + [f"zoo_16_10_seed{i}" for i in range(5)]
    if blind:
        names = [names[0], "zoo_8_10_seed4"]
    base = None
    for name in names:
        state = torch.load(
            wdir / (name + ".pth"), weights_only=True, map_location="cpu"
        )
        W = tuple(state[key].double().contiguous().numpy() for key in old.KEYS)
        if name == names[0]:
            base = W
            if blind:
                continue
        yield "width8" if blind else "official6", 2026, name, W
    seed = 2027 if blind else 2026
    rng = np.random.default_rng(seed)
    for i in range(50):
        yield "replication50" if blind else "noisy50", seed, f"noise{i}", tuple(
            x + rng.normal(0, old.SIGMAS[i % 5], x.shape) for x in base
        )


def predict(f, W, m, rank, kind, inject, mode=0, threshold=0.5, share=True):
    d = len(W[0])
    assert (
        d in (8, 16)
        and [x.shape for x in W] == [(d, 1), (d, d), (10, d)]
        and all(np.isfinite(x).all() for x in W)
    )
    assert m in (3, 4, 5) and rank in (2, 3, 4)
    edges, tables = design(m, kind, inject, share)
    counts = np.zeros(len(LEDGER + COUNTERS), np.int64)
    leaves = np.zeros(200)
    y = f(
        d,
        m,
        rank,
        mode,
        threshold,
        len(edges),
        edges,
        tables,
        cdf(),
        *W,
        counts,
        leaves,
    )
    assert np.isfinite(leaves).all() and 0 <= y <= 1 and (counts >= 0).all()
    assert np.all((leaves >= 0) & (leaves <= 1))
    assert counts[len(LEDGER) + 2] == np.count_nonzero(
        (leaves[100:] > 0.02) & (leaves[100:] < threshold)
    )
    return (
        y,
        dict(zip(LEDGER, counts.tolist())),
        dict(zip(COUNTERS, counts[len(LEDGER) :].tolist())),
        leaves,
    )


def run(f, weights, cfg):
    design(cfg[0], cfg[2], cfg[3])
    cdf()
    cases = []
    for suite, seed, name, W in weights:
        y, L, counters, leaves = predict(f, W, *cfg)
        d = len(W[0])
        cases.append(
            dict(
                suite=suite,
                name=name,
                weight_seed=seed,
                weights_sha256=old.digest(b"".join(x.tobytes() for x in W)),
                estimate=y,
                ledger=L,
                flops=sum(L.values()),
                forward=20 * (d * d + 2 * d),
                counters=counters,
                prefix_input_evaluations=0,
                diagnostics={
                    "no_refinement": dict(
                        estimate=float(np.cumsum(leaves[100:])[-1]) / 90,
                        flops=sum(L.values()) - L["refinement"],
                    )
                },
            )
        )
        if name.startswith("noise"):
            cases[-1]["sigma"] = old.SIGMAS[int(name[5:]) % 5]
    return cases


def summarize(cases, key=None):
    return {
        s: old.summary([r for r in cases if r["suite"] == s], key)
        for s in dict.fromkeys(r["suite"] for r in cases)
    }


def score_all(cases):
    refs = json.loads((ROOT / "gh6_references.json").read_text())
    for r in cases:
        seed = str(r["weight_seed"])
        labels = [refs[seed][str(k)][r["name"]] for k in (7, 11, 13)]
        p = sum(labels) / 3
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


def test_symbolic(weights_dir=None):
    with tempfile.TemporaryDirectory() as td:
        f = build(td)
        W = next(models(weights_dir=weights_dir))[-1]
        checks = {}
        for kind, inject, n, parents in [
            ("pool", True, 428, 338),
            ("gf16", False, 820, 730),
        ]:
            cfg = 4, 2, kind, inject, 0, 0.5
            y, L, count, leaves = predict(f, W, *cfg)
            slow, full, c, full_leaves = predict(f, W, *cfg, share=False)
            assert (
                count["nodes"] == n
                and count["parent_maps"] == parents
                and c["nodes"] == 900
                and c["parent_maps"] == 810
            )
            assert (
                slow == y
                and np.array_equal(leaves, full_leaves)
                and sum(L.values()) < sum(full.values())
            )
            checks[kind] = dict(
                leaf_replay_max_delta=0,
                shared=count,
                shared_flops=sum(L.values()),
                unshared_flops=sum(full.values()),
            )
        scaled, L2, *_ = predict(f, (2 * W[0], W[1], W[2]), *PRIMARY)
        shifted = predict(f, (*W[:2], W[2] + 1), *PRIMARY)[0]
        assert abs(y - scaled) < 1e-13 and L2 == L and abs(y - shifted) < 1e-12
        wi, wh, wo = np.zeros((8, 1)), np.zeros((8, 8)), np.zeros((10, 8))
        wi[:2, 0] = [1, -1]
        tie, L, c, _ = predict(f, (wi, wh, wo), *PRIMARY)
        assert (
            tie == 0
            and L["factor_map"] == L["projection"] == L["diagonal"] == 0
            and c["one_sign"] == 8 * 820
        )
        assert L["aggregation"] == 91
        assert checks["gf16"]["shared_flops"] == 1874039
        wo[0, :2] = 1
        fixed = predict(f, (wi, wh, wo), *PRIMARY)[0]
        assert abs(fixed - 0.1) < 1e-14
        return dict(
            **checks,
            positive_scale_delta=scaled - y,
            logit_translation_delta=shifted - y,
            strict_tie=tie,
            fixed_winner=fixed,
        )


def eval_all(weights_dir=None):
    wdir = resolve_weights_dir(weights_dir)
    if not (wdir / "example_2nd_argmax.pth").exists():
        raise SystemExit(
            f"Weights not found in {wdir}. Run `python3 ../download_weights.py` or pass --weights-dir / ALGZOO_WEIGHTS_DIR."
        )
    with tempfile.TemporaryDirectory() as td:
        f = build(td)
        dev_cases = run(f, models(blind=False, weights_dir=wdir), PRIMARY)
        blind_cases = run(f, models(blind=True, weights_dir=wdir), PRIMARY)
    cases = dev_cases + blind_cases
    score_all(cases)
    summaries = summarize(cases)
    cheap = summarize(cases, "no_refinement")
    stored = json.loads(RECEIPT.read_text())
    for suite in ("official6", "noisy50", "replication50", "width8"):
        assert np.isclose(
            summaries[suite]["MSE_ratio"],
            stored["summaries"][suite]["MSE_ratio"],
            rtol=0,
            atol=1e-12,
        ), f"Mismatch in {suite}"
        assert summaries[suite]["individual_wins"] == stored["summaries"][suite]["individual_wins"]
        assert np.isclose(
            summaries[suite]["mean_flops"],
            stored["summaries"][suite]["mean_flops"],
            rtol=0,
            atol=1e-9,
        )
    print(json.dumps({"summaries": summaries, "no_refinement": cheap}, indent=2))
    return summaries


def verify():
    receipt = json.loads(RECEIPT.read_text())
    cases = receipt["cases"]
    primary = receipt["summaries"]
    cheap = receipt["no_refinement"]
    assert receipt["prefix_input_evaluations"] == 0
    for suite, s in primary.items():
        group = [r for r in cases if r["suite"] == suite]
        ratio = math.fsum(
            (r["estimate"] - r["reference"]) ** 2 for r in group
        ) / math.fsum(
            r["reference"]
            * (1 - r["reference"])
            * r["forward"]
            / sum(r["ledger"].values())
            for r in group
        )
        assert math.isclose(ratio, s["MSE_ratio"], rel_tol=1e-13)
        print(
            suite,
            s["n"],
            s["mean_flops"],
            s["RMSE"],
            ratio,
            "without refinement",
            cheap[suite]["MSE_ratio"],
        )
    print("verified", old.digest(RECEIPT.read_bytes()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmd",
        nargs="?",
        default="eval",
        choices=("eval", "check", "verify"),
        help="eval (compile + run all 107 models), check (compile + symbolic checks), verify (receipt audit)",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Path to directory with ARC .pth weights (or set ALGZOO_WEIGHTS_DIR)",
    )
    args = parser.parse_args()
    if args.cmd == "check":
        print(json.dumps(test_symbolic(weights_dir=args.weights_dir), indent=2))
    elif args.cmd == "eval":
        eval_all(weights_dir=args.weights_dir)
    elif args.cmd == "verify":
        verify()

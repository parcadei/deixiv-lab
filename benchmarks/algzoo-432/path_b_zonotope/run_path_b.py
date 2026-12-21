"""Standalone Path B runner: DeepZ zonotope branch-and-bound + Lean 4 check."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
NAMES = [
    "example_2nd_argmax",
    *(f"zoo_16_10_seed{i}" for i in range(5)),
    "zoo_8_10_seed4",
]
BUDGET = 6144


def resolve_weights_dir(weights_dir=None):
    return Path(weights_dir or os.environ.get("ALGZOO_WEIGHTS_DIR") or (DATA / "weights"))


def find_mpfr_flags():
    flags = []
    prefix = os.environ.get("MPFR_PREFIX")
    if prefix:
        flags += [f"-I{prefix}/include", f"-L{prefix}/lib"]
    elif sys.platform == "darwin":
        for p in ("/opt/homebrew", "/usr/local"):
            if Path(f"{p}/include/mpfr.h").exists():
                flags += [f"-I{p}/include", f"-L{p}/lib"]
                break
    return flags


def build(tmp):
    cc = os.environ.get("CC", "clang")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib = tmp / f"bnb{ext}"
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
        *find_mpfr_flags(),
        str(HERE / "zonotope_bnb.c"),
        "-lmpfr",
        "-lm",
        "-o",
        str(lib),
    ]
    if "clang" in Path(cc).name:
        cmd.insert(cmd.index("-fPIC"), "-ffp-model=strict")
    subprocess.run(cmd, check=True)
    if sys.platform == "darwin" and shutil.which("codesign"):
        subprocess.run(["codesign", "-fs", "-", str(lib)], check=True)
    f = ct.CDLL(str(lib)).solve
    f.argtypes = (
        [ct.c_int]
        + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 3
        + [ct.c_int, ct.c_char_p]
    )
    f.restype = ct.c_int
    return f


def weights(name, weights_dir=None):
    wdir = resolve_weights_dir(weights_dir)
    w = torch.load(wdir / f"{name}.pth", map_location="cpu", weights_only=True)
    keys = ("rnn.weight_ih_l0", "rnn.weight_hh_l0", "linear.weight")
    d = 8 if name == NAMES[-1] else 16
    assert set(w) == set(keys) and all(w[k].dtype == torch.float32 for k in keys)
    a = [w[k].double().contiguous().numpy() for k in keys]
    assert [v.shape for v in a] == [(d, 1), (d, d), (10, d)] and all(
        np.isfinite(v).all() for v in a
    )
    return a


def run(tmp, f, name, budget, weights_dir=None):
    w = weights(name, weights_dir=weights_dir)
    path = tmp / name
    start = time.perf_counter()
    rc = f(len(w[0]), *w, budget, bytes(path))
    if rc:
        raise RuntimeError((name, rc))
    sec = time.perf_counter() - start
    lines = path.read_text().splitlines()
    print(
        name,
        f"{sec:.2f}s",
        lines[0],
        [(s.split()[0], float.fromhex(s.split()[4])) for s in lines[4:8:2]],
        flush=True,
    )
    return lines, sec


def benchmark(weights_dir=None):
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        f = build(tmp)
        start = time.perf_counter()
        with ThreadPoolExecutor(7) as pool:
            out = dict(
                zip(
                    NAMES,
                    pool.map(
                        lambda name: run(tmp, f, name, BUDGET, weights_dir=weights_dir),
                        NAMES,
                    ),
                    strict=True,
                )
            )
        return out, time.perf_counter() - start


def exact_replay(w, box, win):
    """Independent integer DeepZ check on an entire witness box."""
    wi, wh, wo = [
        np.vectorize(lambda x: int(x * 2.0**149), otypes=[object])(a) for a in w
    ]
    d = len(wi)
    pivot = box.index([1, 1])
    h = np.zeros((d, 11 + 10 * d), dtype=object)
    shift = 23
    S = 1 << 64
    counts = [0, 0, 0]
    for t, (lo, hi) in enumerate(box):
        x = np.zeros((1, h.shape[1]), dtype=object)
        x[0, 0] = int((lo + hi) * (1 << 22)) << (shift - 23)
        x[0, t + 1] = int((hi - lo) * (1 << 22)) << (shift - 23)
        h = wh @ h + wi @ x
        shift += 149 + 65
        for j, row in enumerate(h):
            r = sum(abs(row[1:]))
            lower, upper = row[0] - r, row[0] + r
            if lower >= 0:
                counts[0] += 1
                row *= 2 * S
            elif upper <= 0:
                counts[1] += 1
                row[:] = 0
            else:
                counts[2] += 1
                slope = (S * upper) // (upper - lower)
                e = max(-slope * lower, (S - slope) * upper)
                row *= 2 * slope
                row[0] += e
                row[11 + t * d + j] = e
    y = wo @ h
    margins = [y[pivot] - row for k, row in enumerate(y) if k != pivot]
    if win:
        gap = min(row[0] - sum(abs(row[1:])) for row in margins)
    else:
        gap = max(-row[0] - sum(abs(row[1:])) for row in margins)
    assert gap > 0
    return dict(
        gates=counts, strict_gap_numerator=str(gap), denominator_pow2=shift + 149
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(name, lines, sec, weights_dir=None):
    wdir = resolve_weights_dir(weights_dir)
    w = weights(name, weights_dir=wdir)
    d = len(w[0])
    nodes, flops, depth, signs, rows, integration, table = map(int, lines[0].split())
    splits = list(map(int, lines[1].split()))
    groups = {}
    for i, key in enumerate(["UNRESOLVED", "CERTIFIED_WIN", "CERTIFIED_LOSS"]):
        fields = lines[2 + 2 * i].split()
        count, *gates = map(int, fields[:4])
        lower, largest, gap, upper = map(float.fromhex, fields[4:])
        assert sum(gates) == 10 * d * count and 0 < lower <= upper <= 1
        group = groups[key] = dict(leaves=count, gates=gates)
        mass = [math.nextafter(lower, 0), math.nextafter(upper, 1)]
        if not i:
            root_mass = mass
            continue
        group["mass"] = mass
        vals = [int(x) / 2**22 - 2 for x in lines[3 + 2 * i].split()]
        box = [vals[k : k + 2] for k in range(0, 20, 2)]
        assert 0 < largest <= lower and gap > 0
        group["largest_by_mass_lower"] = dict(
            ratio_box=box,
            mass_lower_hex=largest.hex(),
            strict_gap_lower_hex=gap.hex(),
            integer_replay=exact_replay(w, box, i == 1),
        )
    wins = groups["CERTIFIED_WIN"]["mass"]
    losses = groups["CERTIFIED_LOSS"]["mass"]
    lo, hi = wins[0], math.nextafter(1 - losses[0], 1)
    assert 0 < lo < hi < 1 and wins[1] + losses[1] < root_mass[0]
    return dict(
        sha256=sha(wdir / f"{name}.pth"),
        width=d,
        Acc_lo=lo,
        Acc_hi=hi,
        width_of_interval=hi - lo,
        root_union_mass=root_mass,
        groups=groups,
        tree=dict(
            nodes=nodes,
            max_depth=depth,
            splits_by_input=splits,
            first_step_sign_splits=signs,
        ),
        ledger=dict(
            seconds=sec,
            flops=flops,
            forward_flops=20 * (d * d + 2 * d),
            N_eq=flops / (20 * (d * d + 2 * d)),
        ),
    )


def compare(models):
    refs = json.loads((DATA / "gh6_references.json").read_text())
    for name, m in models.items():
        rotations = [refs["2026"][k][name] for k in ("7", "11", "13")]
        p = statistics.mean(rotations)
        mid = (m["Acc_lo"] + m["Acc_hi"]) / 2
        m["diagnostic"] = dict(
            gh6_rotations=rotations,
            gh6_mean=p,
            all_rotations_inside=m["Acc_lo"]
            <= min(rotations)
            <= max(rotations)
            <= m["Acc_hi"],
            midpoint=mid,
            squared_error=(mid - p) ** 2,
            equal_flop_sampling_mse=p * (1 - p) / m["ledger"]["N_eq"],
        )
    out = {}
    for key, names in [("official6", NAMES[:6]), ("width8", NAMES[6:])]:
        group = [models[n] for n in names]
        mse = statistics.mean(m["diagnostic"]["squared_error"] for m in group)
        base = statistics.mean(
            m["diagnostic"]["equal_flop_sampling_mse"] for m in group
        )
        out[key] = dict(
            n=len(group),
            all_rotations_inside=all(
                m["diagnostic"]["all_rotations_inside"] for m in group
            ),
            mean_interval_width=statistics.mean(m["width_of_interval"] for m in group),
            midpoint_mse=mse,
            equal_flop_sampling_mse=base,
            ratio=mse / base,
            total_flops=sum(m["ledger"]["flops"] for m in group),
        )
    return out


def check_proof():
    series = [Fraction(36**i, math.factorial(i)) for i in range(81)]
    assert Fraction(1452 * 125**2, 16 * 72 * 64**4) + sum(series[:5]) / sum(
        series
    ) < Fraction(1, 800)
    lean_bin = shutil.which("lean")
    if not lean_bin:
        return dict(skipped="lean binary not found on PATH")
    result = subprocess.check_output([lean_bin, str(HERE / "DeepZ.lean")], text=True)
    assert (
        result.count("[propext, Classical.choice, Quot.sound]") == 2
        and "sorry" not in result
    )
    return dict(
        version=subprocess.check_output([lean_bin, "--version"], text=True).strip(),
        output=result.strip().splitlines(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable certificate checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--check-proof-only", action="store_true")
    args = parser.parse_args()
    lean_info = check_proof()
    print("Lean 4 check:", json.dumps(lean_info, indent=2))
    if args.check_proof_only:
        raise SystemExit(0)
    wdir = resolve_weights_dir(args.weights_dir)
    if not (wdir / "example_2nd_argmax.pth").exists():
        raise SystemExit(
            f"Weights not found in {wdir}. Run `python3 ../download_weights.py` or pass --weights-dir / ALGZOO_WEIGHTS_DIR."
        )
    raw, seconds = benchmark(weights_dir=wdir)
    models = {n: parse(n, *raw[n], weights_dir=wdir) for n in NAMES}
    summary = compare(models)
    print(json.dumps({"wall_seconds": seconds, "summaries": summary}, indent=2))

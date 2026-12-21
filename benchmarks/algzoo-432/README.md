# AlgZoo-432: Mechanistic Accuracy Estimators & Formal DeepZ Proof

Mechanistic, zero-MC-sampling accuracy estimators and formal interval verification for the **Alignment Research Center (ARC) AlgZoo** 432-parameter `M_{16,10}` second-argmax RNN (`T=10`, `d=16`, bias-free ReLU RNN trained on `x ~ N(0, I_10)`).

- **Target models:** ARC's `example_2nd_argmax` + `zoo_16_10_seed0..4` (`official6`, 432 params each), 50 weight perturbations with `seed=2026` (`noisy50`: first 30 `archived30` + 20 `extension20`), 50 held-out perturbations with `seed=2027` (`replication50`, `sigma ∈ {0.005, 0.01, 0.02, 0.03, 0.05}` cycled 10×), and out-of-architecture `zoo_8_10_seed4` (`width8`, `d=8`, `n=1`).
- **Upstream ARC repository:** [`alignment-research-center/alg-zoo`](https://github.com/alignment-research-center/alg-zoo) (MIT-0). Checkpoints are fetched directly from ARC's public GCS bucket via [`download_weights.py`](download_weights.py) and SHA-256 verified.
- **Reference & FLOP criterion:** Reference accuracy `p` is the mean of three full `6^10` rotated Gauss-Hermite tensor rules (`QR(sin(ij sqrt(k)))`, `k ∈ {7, 11, 13}`). Equal-FLOP random sampling MSE is `mean(p(1-p) / N_eq)` with `N_eq = FLOPs / forward`, where a dense forward pass is `forward = 20 * (d^2 + 2d)` (`5,760` FLOPs for `d=16`; `1,600` FLOPs for `d=8`). `MSE_ratio = MSE_mech / MSE_sampling < 1.0x` beats equal-FLOP random sampling.

---

## Verified Results

| Method | Input Evals | `official6` (`n=6`) | `noisy50` (`n=50`) | `replication50` (`n=50`, blind) | `width8` (`n=1`, `d=8`) | FLOPs (`d=16` mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rao-Blackwellized Hybrid** ([`supercharged_estimator.py`](supercharged_estimator.py)) | 900 prefix cubature + exact Step 10 | **`0.289x`** (`6/6`, `0.59 pp`) | **`0.106x`** (`50/50`, `0.61 pp`) | **`0.210x`** (`47/50`, `0.87 pp`) | **`0.079x`** (`1/1`, `0.51 pp`) | `3.47M` (`official6`) / `3.19M` (`rep50`) |
| **Zero-Input Path A3** ([`path_a3_rep_factor/`](path_a3_rep_factor/)) | **0** | **`0.670x`** (`5/6`, `1.21 pp`) | **`0.491x`** (`40/50`, `1.67 pp`) | **`0.889x`** (`33/50`, `2.28 pp`) | `2.385x` (`0/1`, `3.45 pp`) | `1.954M` (`official6`) / `1.962M` (`rep50`) |
| **Zero-Input Path A v1** ([`path_a_orderstat/`](path_a_orderstat/)) | **0** | `2.575x` (`4/6`, `0.92 pp`) | `5.164x` (`16/50`, `2.05 pp`) | `5.253x` (`17/50`, `2.09 pp`) | `30.136x` (`0/1`, `5.10 pp`) | `12.95M` (`official6`) / `13.91M` (`rep50`) |
| **Path B Formal DeepZ + Lean 4** ([`path_b_zonotope/`](path_b_zonotope/)) | **0** | Width `0.988`, `6/6` GH6 covered | — | — | Width `0.997`, `1/1` GH6 covered | `3.79T` total (`official6`) |
| **Negative Control: Path C (GMM-EP, `K=1..8`)** | 0 | `221,622x–2,293,248x` (`55.9–59.9 pp`) | `25,509x–262,574x` (`30.7–32.9 pp`) | `25,096x–254,837x` (`30.6–33.0 pp`) | `3,716x–29,255x` | `264M–3.14B` |
| **Negative Control: Path A2 (Markov DAG, `M=2`)** | 0 | `33,556x` (`0/6`, `56.0 pp`) | `3,918x` (`0/50`, `30.9 pp`) | `3,827x` (`0/50`, `30.9 pp`) | `502x` (`0/1`, `13.9 pp`) | `45.8M–45.9M` |

- Rao-Blackwellized Hybrid also achieves `0.083x` (`20/20`, `0.53 pp`) on `extension20` (the 20 held-out 2026 perturbations).
- Lean 4 (`4.37.1`) verifies [`DeepZ.lean`](path_b_zonotope/DeepZ.lean) (`deepZ_relu` and `ten_steps`) with `0 sorry` and standard axioms only (`[propext, Classical.choice, Quot.sound]`).

---

## Honest Scope & Caveats

1. **Thin blind margin & rotation stability (Path A3):** On held-out `replication50`, Path A3 achieves `0.889x` (`33/50` individual wins, `2.28 pp` RMSE vs `2.42 pp` equal-FLOP sampling RMSE) with a 95% confidence interval of `[0.623, 1.186]`. Across all 24 balanced ordering rotations, the blind median is `0.909x` with `15/24 < 1.0x`, confirming it is not a single lucky ordering pick, though the ~11% margin is narrow.
2. **Development selection & refinement dependence:** Path A3's balanced GF(9) strata, `(m=4, rank=2)` basis, and selective joint-margin refinement (`0.02 < prob < 0.5`) were selected on `official6 + noisy50` prior to sealing [`DESIGN_LOCK.json`](path_a3_rep_factor/DESIGN_LOCK.json) and running `replication50` once. Without selective refinement (`no_refinement`), Path A3 fails on `noisy50` (`2.397x`) and `replication50` (`3.552x`), though `official6` remains `0.677x`. Similarly, the Rao-Blackwellized Hybrid used `official6` + `archived30` during development before locking for `extension20` and `replication50`.
3. **Independent FLOP sensitivity & operator-overload audit (`5,078` exact dense, `2,624` sparse-ReLU, `+26%` weighted `div/sqrt/cmp`):** Equal-FLOP sampling uses standard dense `forward = 20*(d^2 + 2d) = 5,760` FLOPs (`d=16`). Under harsher denominators on blind `replication50`:
   - **Exact dense `5,078` FLOPs** (skipping `h_0 = 0` and exact zero-cost ops): Path A3 rises to `1.01x` (dead tie), while the Rao-Blackwellized Hybrid stays at `0.24x`.
   - **`+26%` weighted `div/sqrt/cmp` stress test** (charging comparisons and weighting `div`/`sqrt` at `4x`): Path A3 moves to `1.124x`, whereas the Rao-Blackwellized Hybrid holds **`0.267x`**.
   - **50%-sparse ReLU dead-neuron skipping (`2,624` FLOPs):** Sampling wins against Path A3 (`1.95x`), while the Rao-Blackwellized Hybrid still wins decisively at **`0.461x`**.
   - **0-FLOP operator-overload audit:** Independent operator-overloaded execution matches our counted estimator FLOP budgets exactly.
4. **Out-of-architecture `width8` failure (Path A3):** On `zoo_8_10_seed4` (`d=8`, `n=1`), Zero-Input Path A3 loses (`2.385x`, `3.45 pp` RMSE), whereas the Rao-Blackwellized Hybrid wins (`0.079x`, `0.51 pp` RMSE).
5. **Why Path C & Path A2 failed:** Discarding the explicit positive-cone linear map `U_t D` destroys exact positive homogeneity `f(c x) = c f(x)`, exact one-sign ReLU gates, and radial scale cancellation between target and rival logits, causing `~30–60 pp` collapse.
6. **Finite numerical proxy & 500K-sample Monte Carlo cross-check:** `GH6` rotation means are finite `6^10` tensor quadrature proxies, not certified population bounds; a fresh 500K-sample Monte Carlo check confirms `GH6` proxy accuracy within `0.004–0.18 pp`. Path A3 evaluates only the central `k=5` positive-count stratum (`k=0, 10` omitted).

---

## Quick Reproduction

Requirements: Python 3.10+ (`numpy`, `scipy`, `torch`), a C99 compiler (`clang` or `gcc`), and optionally `mpfr` + `lean` (`4.37.1`) for Path B.

```bash
# 1. Fetch ARC's MIT-0 checkpoints into ./weights/ (with SHA-256 verification)
python3 download_weights.py

# 2. Run Rao-Blackwellized Hybrid (compiles cubature.c + verifies all 107 models)
python3 -B supercharged_estimator.py

# 3. Run Zero-Input Path A3 (compiles rep_factor.c + verifies all 107 models)
python3 -B path_a3_rep_factor/rep_factor_estimator.py eval

# 4. Run Zero-Input Path A v1 (compiles closure.c + verifies all 107 models)
python3 -B path_a_orderstat/orderstat_closure.py

# 5. Verify Path B Lean 4 proof (and optionally run DeepZ BnB if libmpfr is installed)
lean path_b_zonotope/DeepZ.lean
python3 -B path_b_zonotope/run_path_b.py --check-proof-only
```

To point any runner at an existing weights folder without downloading, pass `--weights-dir /path/to/weights` or set `ALGZOO_WEIGHTS_DIR=/path/to/weights`. Full cross-path numbers and file SHA-256 digests are recorded in [`RECEIPTS_SUMMARY.json`](RECEIPTS_SUMMARY.json).

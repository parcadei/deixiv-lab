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

## Honest Scope & Audit Boundaries

> **At a glance — where each level stands:**
> - **Level 1 — Rao-Blackwellized Hybrid (`supercharged_estimator.py`): Decisive win across every suite and every strict stress test** (`0.079x–0.289x` standard; **`0.24x`–`0.461x`** even under exact `5,078` dense FLOPs, `+26%` weighted `div`/`sqrt`/`cmp`, `+100%` overhead, and 50%-sparse ReLU skipping). Its sole architectural scope note is that it evaluates `720` deterministic 9-step prefixes + exact analytical Step 10 (a hybrid variance-reduced estimator, not pure zero-input).
> - **Level 2 — Zero-Input Path A3 (`path_a3_rep_factor/`): Genuine zero-input crossing under standard FLOPs (`0.670x` official6, `0.491x` noisy50, `0.889x` blind `replication50`), with thin blind margins under harsher counting rules** detailed below.
> - **Level 3 — Formal DeepZ + Lean 4 (`path_b_zonotope/`): Sound zero-sampling proof prototype (`0 sorry` in `DeepZ.lean`, `880,043` certified wins)**, with bounds too wide (`[1.1%, 99.998%]`) to compete on compute.

### Level 1 vs. Level 2 Under Strict Stress Tests (Blind `replication50`, `n=50`)

Independent C++20 operator-overload auditing confirmed an **exact `0`-FLOP mismatch** on both `cubature.c` and `rep_factor.c`. Equal-FLOP sampling uses standard dense `forward = 20*(d^2 + 2d) = 5,760` FLOPs (`d=16`). Under harsher accounting rules:

| Stress Test | Level 1 — Rao-Blackwellized Hybrid | Level 2 — Zero-Input Path A3 |
|---|---:|---:|
| Standard dense (`5,760` FLOPs) | **`0.210x`** (`4.8x` better) | **`0.889x`** (`1.12x` better; 95% CI `[0.623, 1.186]`) |
| Exact dense (`5,078` FLOPs, skipping `h_0 = 0`) | **`0.238x`** (`4.2x` better) | `1.009x` (dead tie) |
| `+26%` weighted `div`/`sqrt` (`4x`) + `cmp` (`1x`) | **`0.267x`** (`3.7x` better) | `1.124x` (slips slightly behind) |
| 50%-sparse ReLU dead-neuron skipping (`2,624` FLOPs) | **`0.461x`** (`2.2x` better) | `1.952x` (sampling wins) |
| Unseen smaller architecture (`width8`, `d=8`, `n=1`) | **`0.079x`** (`12.7x` better, `0.51 pp`) | `2.385x` (`3.45 pp`, misses) |

### Additional Methodological Disclosures

1. **Rotation stability & development selection (Level 2 Path A3):** Across all 24 balanced `GF(9)` ordering rotations, Path A3's blind median is **`0.909x`** (`15/24 < 1.0x`), confirming the zero-input gain is real and not a single lucky ordering pick, though the ~11% blind margin is narrow. Balanced strata, `(m=4, rank=2)` basis, and selective joint-margin refinement (`0.02 < prob < 0.5`) were selected on `official6 + noisy50` before sealing [`DESIGN_LOCK.json`](path_a3_rep_factor/DESIGN_LOCK.json) and scoring `replication50` once. Without selective refinement (`no_refinement`), Path A3 degrades to `2.397x` (`noisy50`) and `3.552x` (`replication50`), while `official6` stays `0.677x`. (Level 1 used `official6 + archived30` during development before locking for `extension20` and `replication50`.)
2. **Why the negative controls (Path C & Path A2) failed:** Discarding the explicit positive-cone linear map `U_t D` destroys exact positive homogeneity `f(c x) = c f(x)`, exact one-sign ReLU gates, and radial scale cancellation between target and rival logits, causing `~30–60 pp` collapse.
3. **Reference proxy & 500K-sample Monte Carlo cross-check:** `GH6` rotation means are finite `6^10` tensor quadrature proxies, not certified population bounds; a fresh 500K-sample Monte Carlo check confirms `GH6` accuracy within **`0.004–0.18 pp`** across all 7 official models. Path A3 evaluates the central `k=5` positive-count stratum (`k=0, 10` omitted).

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

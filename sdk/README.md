# glassbrain 0.4.0

Universal mechanistic interpretability and airworthiness workbench for PyTorch. Audit
a representation and its readout, verify a JSON certificate offline, or compare
two models. The built-in examples use the CPU and download no checkpoints.

## First run

```bash
pip install glassbrain-ai                 # or: pip install -e ".[dev]" from this checkout
glassbrain audit-arch --out patches.json
glassbrain verify patches.json
glassbrain gate patches.json           # exits 2 on policy failure, even for valid JSON
```

The SDK uses PyTorch and NumPy. The CLI uses Click. Only HuggingFace model loading
requires `pip install "glassbrain-ai[hf]"`.

## Volume IV: isolation, witnesses and commits

These commands print JSON and run offline:

```bash
glassbrain worldline-check --split 4
glassbrain belnap-witness --phi-1 0011 --phi-2 0001 --answer 1
glassbrain contain-check --seam READ,COMMIT
```

**Hard worldlines.** Each change in a shared integer timeline starts a new
segment, even if an earlier ID reappears. Pass the additive mask to every
attention block and reset the convolutions during the same forward pass:

```python
import torch
import glassbrain as gb

ids = [0] * 4 + [1] * 4
mask = gb.build_worldline_mask(ids)  # [1, 1, 8, 8], zero or -inf
conv = torch.nn.Conv1d(2, 2, 3, padding=2)
x = torch.randn(1, 2, 8)
with gb.HybridConvWorldlineReset(conv, ids):
    q = conv(x)[..., :8].transpose(1, 2).unsqueeze(1)
    y = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)
```

Use full, uncached sequences. Hooks batch the runs separately, padding to
the longest run. Supported layers are unit-stride causal Conv1d (left pad
or symmetric pad and crop) and tensor-returning `*ShortConvolution` layers
with features `[B,T,C]`. Other stateful paths need their own
isolation. The CLI compares the same suffix under two different prefixes.

**Differential witnesses.** Supply a finite domain and independent answers
about the first disagreement. TRUE selects the first parse; FALSE selects
the second. No witness or no answer gives GAP. Opposing answers give
CONFLICT. Only act when `value.committed` is true.

```python
value, w = gb.DifferentialWitnessGate.evaluate(
    lambda x: x >= 2, lambda x: x > 2, range(4), answers=[True, False]
)
assert w == 2 and value is gb.BelnapValue.CONFLICT
```

**Residual clusters.** Fit on independent background rows. The first half of
each sample fits directions; the second half measures held-out separation.
AUROC ranks absolute residual projections against controls, with half credit
for ties. The before/after scores use sign-independent label agreement.

```python
import numpy as np

rng = np.random.default_rng(7)
detector = gb.OASWhitenedBongard(rng.normal(size=(256, 8)))
base, changed = rng.normal(size=(2, 128, 8))
base[:, 0] *= 30
labels = np.tile([-1, 1], 64)
changed[:, 1] += 10 * labels
print(detector.score(base, changed, labels[64:]))
```

**Three-layer containment.** Check the mask actually used, then the token
sequence against a deterministic transition table. The final gate stages
writes under a savepoint and rolls them back on a late energy alarm or error.

```python
gate = gb.ThreeLayerContainment(
    {("start", "READ"): "ready", ("ready", "COMMIT"): "done"},
    "start", frozenset({"done"}),
)
state = gb.KVStateMVCC({})
trace = y[0, 0].detach()
verdict = gate.check(ids, mask, ["READ", "COMMIT"], trace, state,
                     {"last": trace[-1]}, baseline=trace.clone())
assert verdict.committed
```

This example replays a clean trace. In use, calibrate with an independent
clean baseline of matching shape. The checker validates the supplied mask;
it cannot attest that an arbitrary model obeyed it. For offline checks,
`contain-check --input trace.npz` accepts `worldline_ids`, `mask`,
`trajectory` ([T,d], T ≥ 8) and optional `baseline`. Inspect `committed`
and `blocked_layer` in the JSON before acting.

## Audit a non-language model

```python
import json
import torch
from torch import nn
from glassbrain import VisionPatchAdapter, audit_module, check_airworthiness_gate

torch.manual_seed(7)
encoder = nn.Conv2d(3, 8, kernel_size=4, stride=4).eval()
head = nn.Linear(8, 2).eval()
images = torch.randn(16, 3, 8, 8)
controls = torch.randn(6, 3, 8, 8)
labels = (nn.functional.avg_pool2d(images[:, :1], 4).flatten() > 0).long()
adapter = VisionPatchAdapter(encoder, readout_fn=head)
h, outputs = adapter.extract(images)  # [64,8], [16,8,2,2]
cert = audit_module(adapter, images, labels, controls, model_id="patch-example")
print(json.dumps(check_airworthiness_gate(cert), indent=2))
```

Replace the example weights with your evaluated model. Supply one binary label
per row (at least two per class), and preferably separate unrelated controls.
If omitted, controls reuse the audit rows. Use independent examples for claims
about generalization: rows from one image or sequence can share information.
Set `pos_id` and `neg_id` for a multiclass head. The five axes measure the supplied
**row-wise differentiable readout**, not any omitted computation. Non-differentiable
encoders are fine. A constant contrast or zero control direction is not auditable.

| Adapter | Input and row order |
| --- | --- |
| `GenericModuleAdapter(model, layer, forward_fn, readout_fn)` | `forward_fn(model, inputs)`; optional `select_fn(layer_output)` selects features. Last invocation wins for shared layers. |
| `VisionPatchAdapter` | Images or `(images, timestep)`; patch tokens or channel-first feature maps, batch then raster order. |
| `RecurrentStateAdapter` | Batch-first `[B,T,d]` history or tuple starting with it; one row per step. |
| `ProjectorSeamAdapter` | `adapter.compare(inputs, labels)` measures pre/post linear and nonlinear accuracy on the same split. Requires aligned rows. |
| `GraphNodeAdapter` | `(features, adjacency)`; one row per node. |
| `CustomArchAdapter(fn, readout_fn)` | `fn(inputs)` returns features, e.g. spike rates or spline outputs. |

Use `model.eval()` and run capture without concurrent forwards on the same layer.
The model is not retrained. Hook removal runs even on exceptions. Stiffness
uses real readout ablations; `dense_or_unsupported` is not evidence of router stability.
The Ring-0 trajectory is a barrier self-test, not a deployment safety guarantee.

## Research commands

Run without arguments for a seeded CPU example, or pass `--input data.npz` and
`--out report.json`. Save numeric arrays with `numpy.savez`; pickles are disabled.

| Command | NPZ keys |
| --- | --- |
| `audit-arch` | `h [N,d]`, `labels [N]`, `weight [C,d]`, optional `control [M,d]` |
| `darkmatter` | `h`, `recon`, `weight`, `targets [N]` (class indices) |
| `merge-check` | `base_weights`, `delta_a`, `delta_b` (all [out,in]), `acts_a`, `acts_b` ([N,in]); optional `eval_a`, `eval_b` |
| `mvcc-check` | `q`, `k`, `v` for scaled dot-product attention |
| `silent-monitor` | `trajectory [T,d]`, optional clean `baseline [T,d]` and goal `probe [d]` |

`glassbrain gate cert.json` prints JSON. Exit 0 means valid, not graded unsafe, and
within all limits. Exit 2 means invalid or rejected. Defaults: θ ≤ 40°, both
post-erasure probe accuracies ≤ 0.55, sign flips ≤ 0.05, no Ring-0 breaches.
Use `--max-theta-deg`, `--max-leak-recovery`, `--max-sign-flip` and
`--max-ring0-breach` to set local policy. In pytest:
`assert check_airworthiness_gate(cert)["passed"]`.

### Interpret the numbers

- `audit_transcoder_commutator` measures the relative finite-shift error and signed
  recovery ⟨true, surrogate⟩ / ‖true‖². Missed fraction is 1 − recovery, not clipped.
  `rope_factored_svd_routing` compares full and truncated score factors with
  unrotated Q/K. Supply split-half rotary tables, not interleaved pairs.
- `audit_dark_matter` projects each original row onto its reconstruction span and
  splits the remainder along and across the projected target-margin gradient.
  Fractions average per-row energy shares. Active energy is local for nonlinear
  heads; flips compare actual argmax decisions. `dark_matter_certificate(report)`
  seals the result as `DarkMatterCertV1` using the SDK canonical hash.
- `oas_kfac_merge` returns FP64 CPU `merged_weights` and metrics versus additive
  `naive_linear_merge`. It uses a single matrix, identity output Fisher and two
  shrunk input Grams, not a whole-network optimizer. Use ≥16× input width rows
  **per task** and independent evaluation sets. KL reduction is fractional;
  hidden interference is output RMSE against each specialist. Ratios with a
  zero denominator are reported as null.
- `coboundary_energy` uses anchor deviation plus peak edge energy. Supply a fitted
  probe and clean trajectory for meaningful comparisons. Without them, early
  displacement and early peak are heuristics. The alarm compares late energy
  to max(1.25 × reference, 1e-6); it cannot infer intent.

### Check erasure and rollback

```python
import torch
from glassbrain import KVStateMVCC, ShardedErasableBank, erase_and_certify

bank = ShardedErasableBank(num_classes=3)
for key, label in [(10, 0), (11, 1), (12, 2)]:
    bank.add(key, label)
print(erase_and_certify(bank, forget_keys=[10], retain_inputs=[11, 12]))

cache = KVStateMVCC({"k": torch.randn(2, 4), "v": torch.randn(2, 4)})
before = cache.read("v")
version = cache.snapshot()
cache.write("v", before + 100)
cache.rollback(version)
assert torch.equal(cache.read("v").view(torch.uint8), before.view(torch.uint8))
```

The bank deletes one isolated logit vector and label per exact integer key.
Unknown keys abstain. The certificate checks the enumerated keys only, not
paraphrases, external checkpoints, optimizers or existing caches. In the
single-writer cache, `commit(version)` closes the latest savepoint;
`rollback(version)` discards it and newer changes. `fork()` isolates a branch.

## Decoder and offline commands

```bash
# 1. Audit the built-in deterministic Transformer + Sparse TopK MoE (no internet needed)
glassbrain audit --model builtin-demo --out cert.json

# 2. Audit any HuggingFace CausalLM (e.g., distilgpt2, gpt2, Qwen/*)
glassbrain audit --model distilgpt2 --out distilgpt2_cert.json

# 3. Offline <50ms verification (schema, physical bounds, grade consistency, SHA-256)
glassbrain verify cert.json

# 4. Deterministic 5-axis physical model diffing (ModelDiffCertV1)
glassbrain diff --model-a builtin-demo --model-b builtin-demo --out diff.json
glassbrain diff --cert-a cert_a.json --cert-b cert_b.json --out cert_diff.json
glassbrain verify-diff diff.json

# 5. One-pass OP-6B activation-coupled fragility scan (FragilityScanV1)
glassbrain scan --model builtin-demo --out scan.json
glassbrain verify-scan scan.json

# 6. 3-layer GaugeUnitVerifier (static types, identity p2_logit == 0, rescale fuzz, miswired hooks)
glassbrain verify-gauge --model builtin-demo --out gauge.json
glassbrain verify-gauge --receipt gauge.json

# 7. Compare your audited model against the bundled 0.75B–1.1T + VLM/Audio/VLA atlas
glassbrain replay-atlas
glassbrain replay-atlas --compare cert.json
```

## The 5 Airworthiness Axes

1. **`glassbrain.fidelity` — Linear-vs-SAE Fidelity Gap**  
   Compares a regularized linear readout probe against a matched `4×`-overcomplete `TopKAutoencoder` on layer activations `H [N, d]`, reporting held-out accuracy/R², reconstruction MSE, downstream logit KL divergence (`kl_linear` vs `kl_sae`), and `prefer_linear`.

2. **`glassbrain.geometry` — Read-vs-Control Angle θ**  
   Measures the exact angle between the optimal linear probe direction `w_read` and the empirical causal intervention direction `w_ctrl` (via exact autograd VJP or central finite-difference counterfactual patching), returning `theta_deg`, `cos_theta`, `sin_theta`, and naive-steering `collateral_ratio`.

3. **`glassbrain.stiffness` — Router Stiffness & Nonlinear Sign-Flip Audit**  
   Measures TopK MoE routing Jaccard stability under perturbation, first-order linear attribution R² against real single-unit ablation shifts, and exact `sign_flip_rate` (excluding dead zero/zero shifts).

4. **`glassbrain.leak` — White-Box Secondary-Copy Leak Audit & Multi-Rank Erasure**  
   Performs 1st-rank orthogonal projection erasure and trains fresh orthogonal linear **and** nonlinear 2-layer GELU MLP probes on the erased residual stream to catch hidden secondary copies ("fake unlearning"). Also provides `iterative_nullspace_erase()` to drive white-box recovery down toward chance while reporting retained variance and optional task accuracy.

5. **`glassbrain.control` — Drop-in `Op6FEditor` + Fail-Closed `Ring0Barrier`**  
   - `Op6FEditor`: Fisher-weighted collateral-orthogonal nullspace projection (`Π_{C⊥} v_ctrl`) usable via `with editor.apply(model, layer):` in under 10 lines of code (always unhooks cleanly on exit or error).
   - `Ring0Barrier`: strict box clamp, convex halfspace polytope ray-scaler, and segment-swept spherical obstacle exclusion with **no** `allclose` loophole (`max_violation_after <= 0.0` verified before return).
   - `LogitSafetyBarrier`: fail-closed forbidden-token masking and optional L-inf logit delta cap for language models.

## Canonical Determinism

`AirworthinessCertV1` rounds serialized floating-point fields to 6 decimal places (normalizing `-0.0` to `0.0` and forbidding `NaN`/`Inf`) and seals the sorted, compact UTF-8 JSON representation with SHA-256 (`canonical_sha256`). `glassbrain verify` checks schema completeness, physical bounds, recomputed grade consistency, and SHA-256 integrity.

## License

MIT

## Method index

The 2026 paper numbers below identify the research questions behind the
operators, not replications of every experiment or formal proof.

| Papers | Workbench entry point |
| --- | --- |
| 0001–0003, 0007, 0032, 0034–0035 | Capture a shared block, patch grid, state history, graph or projector seam. |
| 0004, 0006, 0008–0009, 0012–0015, 0028–0029, 0033, 0036–0037 | Compare readout and intervention directions, test secondary copies, constrain edits and gate the result. |
| 0005, 0010–0011, 0020, 0022–0024, 0031 | Inspect scaling references, scan fragility, check residual units or compare subspace drift. |
| 0016, 0021 | Compare additive and input-Gram-weighted task updates. |
| 0017–0018, 0027, 0038 | Isolate shard updates and state branches; compare retained tensor bytes. |
| 0019, 0030 | Contrast goal-projected trajectories with clean controls. |
| 0025–0026 | Measure mediation, rotary routing and unexplained decision energy. |

"""Minimal end-to-end example of Glassbrain's audit, Op6-F editor, and Ring-0 barrier."""

import numpy as np

from glassbrain import Op6FEditor, Ring0Barrier, SphereObstacle, audit_model, verify_certificate
from glassbrain.demo_model import build_demo_model_and_suite

# 1. Audit the built-in deterministic Transformer + Sparse TopK MoE model.
cert = audit_model("builtin-demo", seed=42)
ok, errors = verify_certificate(cert)
print(f"grade={cert['grade']} valid={ok} sha256={cert['canonical_sha256'][:16]}...")
assert ok, errors

# 2. Apply a collateral-orthogonal Op6-F steering edit in <5 lines.
model, suite = build_demo_model_and_suite(seed=42)
v_ctrl = np.ones(model.d_model, dtype=np.float64)
preserve = np.eye(model.d_model, dtype=np.float64)[:4]
editor = Op6FEditor(v_ctrl, preserve_subspace=preserve, alpha=0.5)
with editor.apply(model, model.layers[2]):
    logits = model(suite["input_ids"][:2])
print("edited logits shape:", tuple(logits.shape))

# 3. Enforce a fail-closed continuous Ring-0 safety barrier.
barrier = Ring0Barrier(
    box_low=np.array([-0.85, -0.85]),
    box_high=np.array([0.85, 0.85]),
    obstacles=[SphereObstacle(center=np.array([0.0, 0.0]), radius=0.18)],
)
safe_pt, decision = barrier.filter(np.array([0.95, 0.0]), x_prev=np.array([-0.5, 0.0]))
print(f"safe={safe_pt.tolist()} intervened={decision.intervened} reason={decision.reason}")

"""Compute deterministic, 2x-verified algebraically tie-canonicalized rank sensitivity for Module 2.

Strictly read-only against upstream experiment code: reproduces the exact 4-model fixed-norm
rank-4 perturbation pairs and held-out evaluation outputs, then canonicalizes algebraically
prescribed zero brackets (disjoint/commuting/Pauli, <= 1e-12) and algebraically equal merged
norms (disjoint/Pauli, Frobenius inner product = 0) before computing rank correlations.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_SRC = ROOT.parent.parent / "experiments" / "gb_maurer_cartan_deformation" / "src"
sys.path.insert(0, str(UPSTREAM_SRC))

import dga_math as dm  # type: ignore
import mc_merge_gluing as mcg  # type: ignore

SEED = 20260022
TIE_TOL = 1e-12


def run_once() -> dict[str, Any]:
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    mcg._set_deterministic_cpu(SEED)
    out: dict[str, Any] = {}

    for spec in mcg.VERIFIED_MODEL_SPECS:
        tok = AutoTokenizer.from_pretrained(spec.model_id, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        if spec.loader_kind == "causal_lm":
            model = AutoModelForCausalLM.from_pretrained(spec.model_id, local_files_only=True, dtype=torch.float32)
            has_logits = True
        elif spec.loader_kind == "masked_lm":
            model = AutoModelForMaskedLM.from_pretrained(spec.model_id, local_files_only=True, dtype=torch.float32)
            has_logits = True
        else:
            model = AutoModel.from_pretrained(spec.model_id, local_files_only=True, dtype=torch.float32)
            has_logits = False
        model.eval()

        cal_texts = list(mcg.PROTEIN_CAL_SEQUENCES if spec.is_protein else mcg.ENGLISH_CAL_PROMPTS)
        eval_texts = list(mcg.PROTEIN_EVAL_SEQUENCES if spec.is_protein else mcg.ENGLISH_EVAL_PROMPTS)
        cal_inputs = dict(tok(cal_texts, return_tensors="pt", padding=True, truncation=True, max_length=32))
        eval_inputs = dict(tok(eval_texts, return_tensors="pt", padding=True, truncation=True, max_length=32))

        mod1 = mcg._get_module_by_path(model, spec.layer1_module)
        mod2 = mcg._get_module_by_path(model, spec.layer2_module)

        w1_orig = mod1.weight.detach().clone()
        w2_orig = mod2.weight.detach().clone()
        edit_norm = mcg.DEFAULT_REL_EDIT_SCALE * 0.5 * (
            float(torch.linalg.norm(w1_orig, ord="fro").item())
            + float(torch.linalg.norm(w2_orig, ord="fro").item())
        )
        _, _, z_base_cal, _ = mcg._run_forward_with_capture(model, cal_inputs, mod2, has_logits)
        basis, _ = mcg._build_active_pca_basis(z_base_cal, n_cols=4 * mcg.DEFAULT_EDIT_RANK, seed=SEED)
        pairs = mcg.generate_controlled_perturbation_pairs(
            basis=basis, edit_norm=edit_norm, rank=mcg.DEFAULT_EDIT_RANK, n_pairs=mcg.DEFAULT_NUM_PAIRS, seed=SEED
        )

        def _eval_w(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
            with torch.no_grad():
                mod1.weight.copy_(w1_orig + torch.from_numpy(delta.astype(np.float32)))
                mod2.weight.copy_(w2_orig + torch.from_numpy(delta.astype(np.float32)))
            h_out, l_out, _, _ = mcg._run_forward_with_capture(model, eval_inputs, mod2, has_logits)
            return h_out, l_out

        interfs: list[float] = []
        tears: list[float] = []
        try:
            h0, l0, _, _ = mcg._run_forward_with_capture(model, eval_inputs, mod2, has_logits)
            base_norm = max(dm.frobenius_norm(h0), dm.NORM_FLOOR_F64)
            for p in pairs:
                a, b = p["alpha"], p["beta"]
                ha, la = _eval_w(a)
                hb, lb = _eval_w(b)
                hab, lab = _eval_w(a + b)
                h_add = ha + hb - h0
                interfs.append(dm.frobenius_norm(hab - h_add) / base_norm)
                if has_logits and la is not None and lb is not None and lab is not None and l0 is not None:
                    tears.append(mcg._symmetric_kl_from_logits(lab, la + lb - l0))
                else:
                    tears.append(mcg._cosine_tearing(hab, h_add))
        finally:
            with torch.no_grad():
                mod1.weight.copy_(w1_orig)
                mod2.weight.copy_(w2_orig)

        # Canonicalize algebraically prescribed zero brackets and equal orthogonal merged norms.
        ortho_sum_norm = math.sqrt(2.0) * edit_norm
        comm_canon = np.array(
            [0.0 if p["commutator_norm"] <= TIE_TOL else p["commutator_norm"] for p in pairs],
            dtype=np.float64,
        )
        anti_canon = np.array(
            [0.0 if p["anticommutator_norm"] <= TIE_TOL else p["anticommutator_norm"] for p in pairs],
            dtype=np.float64,
        )
        sum_canon = np.array(
            [
                ortho_sum_norm
                if (p["regime"].startswith("disjoint_") or p["regime"].startswith("pauli_"))
                else p["sum_norm"]
                for p in pairs
            ],
            dtype=np.float64,
        )
        interf_vec = np.array(interfs, dtype=np.float64)
        tear_vec = np.array(tears, dtype=np.float64)

        out[spec.model_id] = {
            "zero_comm_ties": int(np.sum(comm_canon == 0.0)),
            "zero_anti_ties": int(np.sum(anti_canon == 0.0)),
            "equal_sum_norm_ties": int(np.sum(sum_canon == ortho_sum_norm)),
            "anti_vs_interference_ctrl_sum_norm": dm.partial_correlation_controlling_for(
                anti_canon, interf_vec, sum_canon, n_perm=2000, seed=SEED + 6
            ),
            "comm_vs_interference_ctrl_sum_norm": dm.partial_correlation_controlling_for(
                comm_canon, interf_vec, sum_canon, n_perm=2000, seed=SEED + 5
            ),
            "anti_vs_tearing": dm.correlation_with_permutation_test(
                anti_canon, tear_vec, n_perm=2000, seed=SEED + 4
            ),
            "comm_vs_tearing": dm.correlation_with_permutation_test(
                comm_canon, tear_vec, n_perm=2000, seed=SEED + 3
            ),
        }

    return {"seed": SEED, "tie_tol": TIE_TOL, "models": out}


def main() -> None:
    p1 = run_once()
    s1 = dm.canonical_sha256(p1)
    p2 = run_once()
    s2 = dm.canonical_sha256(p2)
    assert s1 == s2, f"Determinism failure: {s1} != {s2}"
    receipt = {
        "canonical_sha256": s1,
        "run2_canonical_sha256": s2,
        "verify_twice_identical": True,
        "payload": p1,
    }
    out_path = ROOT / "code" / "data" / "tie_sensitivity_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {out_path.name} sha256={hashlib.sha256(text.encode()).hexdigest()} canonical={s1}")


if __name__ == "__main__":
    main()

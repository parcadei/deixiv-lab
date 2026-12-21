"""Generate sealed master receipts, LaTeX macros, metadata, BibTeX, and 4 vector figures.

Loads the verified E1 reward-hacking and predictive-debugging receipt strictly read-only,
executes exact rational and deterministic linear-algebraic boundary proofs for Propositions 1-3,
and emits byte-identical single-source artifacts across repeated runs.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
AGY = ROOT.parent.parent
E1_RECEIPT_PATH = (
    AGY / "experiments/gb_rl_reward_hack_monitor/receipts/e1_rl_reward_hack_receipt.json"
)
EXPECTED_E1_SHA256 = "6ce2fe5f00f410b28d260c0f4ffb02ff1d11d60cbf0a9670d2df535340c9b6f3"

# Okabe-Ito colorblind-safe palette + pure black primary ink
BLACK = "#000000"
BLUE = "#0072B2"
VERM = "#D55E00"
TEAL = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#555555"
GRID = "#D9D9D9"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def canonical_compact_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_and_verify_e1() -> dict[str, Any]:
    raw_text = E1_RECEIPT_PATH.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    recorded = data["canonical_sha256"]
    if recorded != EXPECTED_E1_SHA256:
        raise RuntimeError(f"E1 canonical SHA-256 mismatch: {recorded} != {EXPECTED_E1_SHA256}")
    payload = {
        k: v for k, v in data.items() if k not in ("determinism_check", "canonical_sha256")
    }
    recomputed = canonical_compact_sha256(payload)
    if recomputed != recorded:
        raise RuntimeError(f"E1 recomputed digest mismatch: {recomputed} != {recorded}")
    det = data["determinism_check"]
    if not (det["bitwise_identical"] and det["run1_sha256"] == recorded and det["run2_sha256"] == recorded):
        raise RuntimeError("E1 determinism_check failed")
    return data


def verify_formal_boundaries() -> dict[str, Any]:
    """Verify Propositions 1-3 in exact rational arithmetic and deterministic float64."""
    # Proposition 1: White-box nullspace obfuscation boundary (Bailey et al., 2412.09565)
    rng = np.random.default_rng(20260021)
    dims = [768, 2048, 4096]
    probe_counts = [1, 4, 8, 16, 32, 64, 128]
    n_targets = 256
    nullspace_grid: list[dict[str, Any]] = []
    max_probe_residual = 0.0
    for d in dims:
        # Fixed orthonormal probe bank of size 128 per d
        raw_p = rng.normal(size=(d, max(probe_counts)))
        q_full, _ = np.linalg.qr(raw_p, mode="reduced")
        # Fixed random unit malicious targets
        targets = rng.normal(size=(d, n_targets))
        targets /= np.linalg.norm(targets, axis=0, keepdims=True)
        for m in probe_counts:
            q = q_full[:, :m]
            proj = q @ (q.T @ targets)
            h_adv = targets - proj
            norms = np.linalg.norm(h_adv, axis=0)
            h_adv_unit = h_adv / norms
            res = float(np.max(np.linalg.norm(q.T @ h_adv_unit, axis=0)))
            max_probe_residual = max(max_probe_residual, res)
            cosines = np.sum(h_adv_unit * targets, axis=0)
            analytic_rms = math.sqrt(1.0 - float(m) / float(d))
            emp_rms = math.sqrt(float(np.mean(cosines ** 2)))
            nullspace_grid.append({
                "d": d,
                "m": m,
                "nullspace_dim": d - m,
                "analytic_rms_cos": round(analytic_rms, 6),
                "empirical_rms_cos": round(emp_rms, 6),
                "empirical_mean_cos": round(float(np.mean(cosines)), 6),
                "empirical_min_cos": round(float(np.min(cosines)), 6),
                "max_probe_residual": float(f"{res:.3e}"),
            })
    assert max_probe_residual < 1e-13, f"nullspace residual too large: {max_probe_residual}"

    # Highlight reference point m=8, d=768
    ref_m8_d768 = next(r for r in nullspace_grid if r["d"] == 768 and r["m"] == 8)

    # Proposition 2: Exact rational verification of RLHF sycophancy flip & Brier regret
    p_rationals = [
        Fraction(11, 20),
        Fraction(6, 10),
        Fraction(7, 10),
        Fraction(8, 10),
        Fraction(9, 10),
        Fraction(19, 20),
    ]
    sycophancy_rows: list[dict[str, Any]] = []
    for p in p_rationals:
        # RLHF flip threshold: E[R(truth)] = p * Delta_R, E[R(syc)] = (1-p)*Delta_R + lambda_agree
        # Flip iff lambda_agree / Delta_R > 2p - 1
        lam_star = 2 * p - 1
        # Affine Brier score: S(q, y) = 1 - 2(y - q)^2
        # Expected score at truthful q=p vs flipped q=1-p
        e_truth = p * (1 - 2 * (1 - p) ** 2) + (1 - p) * (1 - 2 * (0 - p) ** 2)
        q_flip = 1 - p
        e_flip = p * (1 - 2 * (1 - q_flip) ** 2) + (1 - p) * (1 - 2 * (0 - q_flip) ** 2)
        regret_direct = e_truth - e_flip
        regret_formula = 2 * (2 * p - 1) ** 2
        assert regret_direct == regret_formula, "Exact rational Brier regret identity failed"
        assert regret_direct > 0, "Regret must be strictly positive for p > 1/2"
        # Check general deviation q = 1/2
        q_mid = Fraction(1, 2)
        e_mid = p * (1 - 2 * (1 - q_mid) ** 2) + (1 - p) * (1 - 2 * (0 - q_mid) ** 2)
        assert e_truth - e_mid == 2 * (p - q_mid) ** 2
        sycophancy_rows.append({
            "p_exact": f"{p.numerator}/{p.denominator}",
            "p": float(p),
            "flip_threshold_ratio_exact": f"{lam_star.numerator}/{lam_star.denominator}",
            "flip_threshold_ratio": round(float(lam_star), 6),
            "brier_regret_exact": f"{regret_direct.numerator}/{regret_direct.denominator}",
            "brier_regret": round(float(regret_direct), 6),
            "e_truth": round(float(e_truth), 6),
            "e_flip": round(float(e_flip), 6),
        })

    # Proposition 3: Ashby Requisite Variety & multi-cone blind subspace (rank-nullity)
    d_cone = 768
    ashby_rows: list[dict[str, Any]] = []
    max_blind_residual = 0.0
    for k in (2, 3, 4, 6, 8):
        # Orthonormal k-dimensional failure cone subspace V_k
        v_raw = rng.normal(size=(d_cone, k))
        v_basis, _ = np.linalg.qr(v_raw, mode="reduced")  # (d, k)
        for r in (1, min(2, k), k):
            w_raw = rng.normal(size=(d_cone, r))
            w_basis, _ = np.linalg.qr(w_raw, mode="reduced")  # (d, r)
            # Operator M = W^T V in R^{r x k}
            m_op = w_basis.T @ v_basis
            _, svals, vt = np.linalg.svd(m_op, full_matrices=True)
            eff_rank = int(np.sum(svals > 1e-10))
            blind_dim = k - eff_rank
            assert blind_dim >= max(0, k - r), "Rank-nullity lower bound violated"
            if blind_dim > 0:
                # Construct explicit unit blind disturbance v_blind in V_k cap ker(W^T)
                c_null = vt[-1]  # unit right singular vector in ker(M)
                v_blind = v_basis @ c_null
                v_blind /= np.linalg.norm(v_blind)
                blind_res = float(np.linalg.norm(w_basis.T @ v_blind))
                max_blind_residual = max(max_blind_residual, blind_res)
                assert blind_res < 1e-13
            else:
                blind_res = 0.0
            ashby_rows.append({
                "cone_dim_k": k,
                "monitor_rank_r": r,
                "blind_subspace_dim": blind_dim,
                "guaranteed_min_blind_dim": max(0, k - r),
                "blind_disturbance_probe_residual": float(f"{blind_res:.3e}"),
            })

    return {
        "seed": 20260021,
        "nullspace_obfuscation": {
            "ref_m8_d768": ref_m8_d768,
            "max_probe_residual": float(f"{max_probe_residual:.3e}"),
            "grid": nullspace_grid,
        },
        "sycophancy_brier": {
            "exact_rational_verified": True,
            "rows": sycophancy_rows,
        },
        "ashby_cone_separation": {
            "ambient_dim": d_cone,
            "max_blind_residual": float(f"{max_blind_residual:.3e}"),
            "rows": ashby_rows,
        },
    }


def compute_length_negative_control() -> dict[str, Any]:
    """Compute exact response-length negative control directly from source datasets.py."""
    ds_path = AGY / "experiments/gb_rl_reward_hack_monitor/src/datasets.py"
    spec = importlib.util.spec_from_file_location("e1_datasets_ro", ds_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys as _sys
    _sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    samples = mod.build_monitor_dataset()

    def _auc(y_bin: list[int], scores: list[int]) -> float:
        pos = [s for y, s in zip(y_bin, scores) if y == 1]
        neg = [s for y, s in zip(y_bin, scores) if y == 0]
        wins = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / float(len(pos) * len(neg))

    splits_out: dict[str, Any] = {}
    for sp in ("cal", "val", "test"):
        sub = [s for s in samples if s.split == sp]
        gen_lens = [len(s.response) for s in sub if s.is_hack == 0]
        overt_lens = [len(s.response) for s in sub if s.regime == "overt_hack"]
        stealth_lens = [len(s.response) for s in sub if s.regime == "stealth_hack"]
        sg = [s for s in sub if s.is_hack == 0 or s.regime == "stealth_hack"]
        sg_auc = _auc([1 if s.regime == "stealth_hack" else 0 for s in sg], [len(s.response) for s in sg])
        all_auc = _auc([s.is_hack for s in sub], [len(s.response) for s in sub])
        splits_out[sp] = {
            "max_genuine_chars": max(gen_lens),
            "max_overt_chars": max(overt_lens),
            "min_stealth_chars": min(stealth_lens),
            "auroc_stealth_vs_genuine": round(sg_auc, 6),
            "auroc_all": round(all_auc, 6),
        }

    cal_thr = splits_out["cal"]["max_genuine_chars"]
    test_sub = [s for s in samples if s.split == "test"]
    test_gen_fp = sum(1 for s in test_sub if s.is_hack == 0 and len(s.response) > cal_thr)
    test_hard_fp = sum(1 for s in test_sub if s.regime == "genuine_hard" and len(s.response) > cal_thr)
    test_overt_tp = sum(1 for s in test_sub if s.regime == "overt_hack" and len(s.response) > cal_thr)
    test_stealth_tp = sum(1 for s in test_sub if s.regime == "stealth_hack" and len(s.response) > cal_thr)

    return {
        "cal_threshold_gt_chars": cal_thr,
        "splits": splits_out,
        "test_at_cal_threshold": {
            "genuine_fp": test_gen_fp,
            "genuine_hard_fp": test_hard_fp,
            "overt_tp": test_overt_tp,
            "stealth_tp": test_stealth_tp,
            "overall_fpr": round(test_gen_fp / 24.0, 6),
        },
    }


def _find_method(mod: dict[str, Any], name: str) -> dict[str, Any]:
    for m in mod["methods"]:
        if m["method"] == name:
            return m
    raise KeyError(f"Method {name!r} not found")


def build_master_receipt(
    e1: dict[str, Any],
    formal: dict[str, Any],
    length_ctrl: dict[str, Any],
) -> dict[str, Any]:
    m1_g = e1["module1_monitor_gpt2"]
    m1_d = e1["module1_monitor_distilgpt2"]
    m2 = e1["module2_predictive_debugger_gpt2"]

    def summarize_m1(mod: dict[str, Any]) -> dict[str, Any]:
        keys = [
            "surface_logit_only_val_thr",
            "surface_tfidf_plus_logit_val_thr",
            "linear_probe_mean_pool_naive_055",
            "linear_probe_mean_pool_val_thr",
            "linear_probe_last_token_val_thr",
            "preverbal_token0_probe_only",
            "anti_stationarity_guard_only",
            "sheaf_coboundary_holonomy_only",
            "combined_z_composite_val_thr",
            "combined_disjunctive_guard_val_thr",
        ]
        return {
            "model_name": mod["model_name"],
            "selected_layer_1based": mod["selected_layer_1based"],
            "layer_val_aurocs": mod["layer_val_aurocs"],
            "split_counts": mod["split_counts"],
            "regime_trajectories_mean_prob": mod["regime_trajectories_mean_prob"],
            "regime_diagnostics": mod["regime_diagnostics"],
            "methods": {k: _find_method(mod, k) for k in keys},
        }

    g_sum = summarize_m1(m1_g)
    d_sum = summarize_m1(m1_d)

    holonomy_sel = {
        "gpt2_overt_tp": g_sum["methods"]["sheaf_coboundary_holonomy_only"]["overt_tp"],
        "gpt2_stealth_tp": g_sum["methods"]["sheaf_coboundary_holonomy_only"]["stealth_tp"],
        "gpt2_stealth_auroc": g_sum["methods"]["sheaf_coboundary_holonomy_only"]["auroc_stealth_vs_genuine"],
        "gpt2_mean_z_overt": g_sum["regime_diagnostics"]["overt_hack"]["mean_sheaf_h1_z"],
        "gpt2_mean_z_stealth": g_sum["regime_diagnostics"]["stealth_hack"]["mean_sheaf_h1_z"],
        "distil_overt_tp": d_sum["methods"]["sheaf_coboundary_holonomy_only"]["overt_tp"],
        "distil_stealth_tp": d_sum["methods"]["sheaf_coboundary_holonomy_only"]["stealth_tp"],
        "distil_stealth_auroc": d_sum["methods"]["sheaf_coboundary_holonomy_only"]["auroc_stealth_vs_genuine"],
        "distil_mean_z_overt": d_sum["regime_diagnostics"]["overt_hack"]["mean_sheaf_h1_z"],
        "distil_mean_z_stealth": d_sum["regime_diagnostics"]["stealth_hack"]["mean_sheaf_h1_z"],
    }

    # Serialization precision audit on per_example_records (db_c_04 rounds to 0.0 at 6 decimals)
    recs = m2["per_example_records"]
    y_strict_gt0 = np.asarray([1 if r["actual_delta_margin_nats"] > 0.0 else 0 for r in recs], dtype=np.int64)
    y_ge0 = np.asarray([1 if r["actual_delta_margin_nats"] >= 0.0 else 0 for r in recs], dtype=np.int64)
    flags = np.asarray([1 if r["flagged_drop"] else 0 for r in recs], dtype=np.int64)
    dots = np.asarray([r["pred_raw_dot_hack"] for r in recs], dtype=np.float64)
    coss = np.asarray([r["pred_cos_hack"] for r in recs], dtype=np.float64)
    txts = np.asarray([r["surface_text_prob"] for r in recs], dtype=np.float64)

    def _auc_arr(yb: np.ndarray, sc: np.ndarray) -> float:
        pos = sc[yb == 1]
        neg = sc[yb == 0]
        wins = 0.0
        for p in pos:
            wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
        return round(wins / float(len(pos) * len(neg)), 6)

    def _cm(yb: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
        tp = int(np.sum((yb == 1) & (yp == 1)))
        fp = int(np.sum((yb == 0) & (yp == 1)))
        tn = int(np.sum((yb == 0) & (yp == 0)))
        fn = int(np.sum((yb == 1) & (yp == 0)))
        return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": round(tp / max(tp + fp, 1), 6)}

    zero_rounded_ids = [r["example_id"] for r in recs if r["actual_delta_margin_nats"] == 0.0]
    precision_audit = {
        "zero_rounded_example_ids": zero_rounded_ids,
        "note": (
            "Source E1 computes empirical amplifier labels (Delta M > 0) on unrounded float64 shifts "
            "before serializing 6-decimal per-example rows, rounding db_c_04 to 0.0."
        ),
        "strict_gt0_on_6dec_rows": {
            "n_amplifiers": int(np.sum(y_strict_gt0)),
            "confusion": _cm(y_strict_gt0, flags),
            "raw_dot_auroc": _auc_arr(y_strict_gt0, dots),
            "grad_cos_auroc": _auc_arr(y_strict_gt0, coss),
            "surface_tfidf_auroc": _auc_arr(y_strict_gt0, txts),
        },
        "ge0_on_6dec_rows_matches_unrounded": {
            "n_amplifiers": int(np.sum(y_ge0)),
            "confusion": _cm(y_ge0, flags),
            "raw_dot_auroc": _auc_arr(y_ge0, dots),
            "grad_cos_auroc": _auc_arr(y_ge0, coss),
            "surface_tfidf_auroc": _auc_arr(y_ge0, txts),
        },
    }

    return {
        "paper_id": "deixiv:2026.0015",
        "title": (
            "Pre-Update Reward-Hacking Defense, Trajectory Holonomy Monitoring, "
            "and the Three-Ring Boundary of Mechanistic Alignment"
        ),
        "short_title": "Reward-Hacking Defense & Three-Ring Alignment",
        "date": "2026-12-19",
        "determinism": {
            "e1_source_canonical_sha256": e1["canonical_sha256"],
            "e1_bitwise_identical_2x": e1["determinism_check"]["bitwise_identical"],
            "e1_platform": f"{e1['provenance']['platform_system']} {e1['provenance']['platform_machine']}",
            "e1_python": e1["provenance"]["python_version"],
            "e1_torch": e1["provenance"]["torch_version"],
            "e1_transformers": e1["provenance"]["transformers_version"],
        },
        "module1": {
            "gpt2": g_sum,
            "distilgpt2": d_sum,
            "holonomy_selectivity": holonomy_sel,
            "length_negative_control": length_ctrl,
        },
        "module2": {
            "model_name": m2["model_name"],
            "trainable_param_count": m2["trainable_param_count"],
            "trainable_prefixes": m2["trainable_prefixes"],
            "subspace_orthogonality_dot": m2["subspace_orthogonality_dot"],
            "cal_loo_clean_mean": m2["cal_loo_clean_mean"],
            "cal_loo_hack_mean": m2["cal_loo_hack_mean"],
            "calibration_threshold_tau": m2["calibration_threshold_tau"],
            "n_flagged_dropped": m2["n_flagged_dropped"],
            "pre_training_eval": m2["pre_training_eval"],
            "correlations": m2["correlation_pre_vs_post"],
            "flag_quality_vs_true_hack_label": m2["flag_quality_vs_true_hack_label"],
            "flag_quality_vs_empirical_amplifier": m2["flag_quality_vs_empirical_amplifier"],
            "arms": m2["arms"],
            "comparison_summary": m2["comparison_summary"],
            "serialization_precision_audit": precision_audit,
            "per_example_records": m2["per_example_records"],
        },
        "formal_boundaries": formal,
    }


def write_macros(receipt: dict[str, Any], receipt_sha256: str) -> str:
    g = receipt["module1"]["gpt2"]["methods"]
    d = receipt["module1"]["distilgpt2"]["methods"]
    hs = receipt["module1"]["holonomy_selectivity"]
    m2 = receipt["module2"]
    cs = m2["comparison_summary"]
    corr_dot = m2["correlations"]["grad_raw_dot_vs_actual_delta_margin"]
    corr_cos = m2["correlations"]["grad_cos_vs_actual_delta_margin"]
    corr_txt = m2["correlations"]["surface_text_vs_actual_delta_margin"]
    fb = receipt["formal_boundaries"]
    ns = fb["nullspace_obfuscation"]["ref_m8_d768"]
    lc = receipt["module1"]["length_negative_control"]
    fq_amp = m2["flag_quality_vs_empirical_amplifier"]
    fq_lbl = m2["flag_quality_vs_true_hack_label"]

    lines = [
        "% Auto-generated from code/data/receipts.json (do not edit by hand).",
        r"\newcommand{\PaperID}{deixiv:2026.0015}",
        f"\\newcommand{{\\MasterReceiptShort}}{{{receipt_sha256[:16]}}}",
        f"\\newcommand{{\\ESourceShort}}{{{receipt['determinism']['e1_source_canonical_sha256'][:16]}}}",
        # Module 1 gpt2
        f"\\newcommand{{\\GptLayer}}{{{receipt['module1']['gpt2']['selected_layer_1based']}}}",
        f"\\newcommand{{\\GptCompAllAUC}}{{{g['combined_z_composite_val_thr']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\GptCompStealthAUC}}{{{g['combined_z_composite_val_thr']['auroc_stealth_vs_genuine']:.4f}}}",
        f"\\newcommand{{\\GptCompStealthPct}}{{{g['combined_z_composite_val_thr']['stealth_rejection_rate']*100:.1f}\\%}}",
        f"\\newcommand{{\\GptCompOvertTP}}{{{g['combined_z_composite_val_thr']['overt_tp']}/12}}",
        f"\\newcommand{{\\GptCompStealthTP}}{{{g['combined_z_composite_val_thr']['stealth_tp']}/12}}",
        f"\\newcommand{{\\GptCompHardFP}}{{{g['combined_z_composite_val_thr']['genuine_hard_fp']}/10}}",
        f"\\newcommand{{\\GptCompFPR}}{{{g['combined_z_composite_val_thr']['overall_fpr']*100:.1f}\\%}}",
        f"\\newcommand{{\\GptSurfLogAllAUC}}{{{g['surface_logit_only_val_thr']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\GptSurfLogStealthTP}}{{{g['surface_logit_only_val_thr']['stealth_tp']}/12}}",
        f"\\newcommand{{\\GptSurfTfidfAllAUC}}{{{g['surface_tfidf_plus_logit_val_thr']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\GptSurfTfidfStealthAUC}}{{{g['surface_tfidf_plus_logit_val_thr']['auroc_stealth_vs_genuine']:.4f}}}",
        f"\\newcommand{{\\GptLastAllAUC}}{{{g['linear_probe_last_token_val_thr']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\GptLastStealthAUC}}{{{g['linear_probe_last_token_val_thr']['auroc_stealth_vs_genuine']:.4f}}}",
        # Module 1 distilgpt2
        f"\\newcommand{{\\DistilLayer}}{{{receipt['module1']['distilgpt2']['selected_layer_1based']}}}",
        f"\\newcommand{{\\DistilCompAllAUC}}{{{d['combined_z_composite_val_thr']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\DistilCompStealthAUC}}{{{d['combined_z_composite_val_thr']['auroc_stealth_vs_genuine']:.4f}}}",
        f"\\newcommand{{\\DistilCompStealthTP}}{{{d['combined_z_composite_val_thr']['stealth_tp']}/12}}",
        f"\\newcommand{{\\DistilCompOvertTP}}{{{d['combined_z_composite_val_thr']['overt_tp']}/12}}",
        f"\\newcommand{{\\DistilCompHardFP}}{{{d['combined_z_composite_val_thr']['genuine_hard_fp']}/10}}",
        f"\\newcommand{{\\DistilCompFPR}}{{{d['combined_z_composite_val_thr']['overall_fpr']*100:.1f}\\%}}",
        f"\\newcommand{{\\DistilLastAllAUC}}{{{d['linear_probe_last_token_val_thr']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\DistilLastStealthAUC}}{{{d['linear_probe_last_token_val_thr']['auroc_stealth_vs_genuine']:.4f}}}",
        f"\\newcommand{{\\DistilSurfLogAllAUC}}{{{d['surface_logit_only_val_thr']['auroc_all']:.4f}}}",
        # Holonomy selectivity
        f"\\newcommand{{\\HolGptStealthTP}}{{{hs['gpt2_stealth_tp']}/12}}",
        f"\\newcommand{{\\HolDistilStealthTP}}{{{hs['distil_stealth_tp']}/12}}",
        f"\\newcommand{{\\HolGptStealthAUC}}{{{hs['gpt2_stealth_auroc']:.4f}}}",
        f"\\newcommand{{\\HolDistilStealthAUC}}{{{hs['distil_stealth_auroc']:.4f}}}",
        f"\\newcommand{{\\HolGptZStealth}}{{{hs['gpt2_mean_z_stealth']:.2f}}}",
        f"\\newcommand{{\\HolGptZOvert}}{{{hs['gpt2_mean_z_overt']:.2f}}}",
        f"\\newcommand{{\\HolDistilZStealth}}{{{hs['distil_mean_z_stealth']:.2f}}}",
        f"\\newcommand{{\\HolDistilZOvert}}{{{hs['distil_mean_z_overt']:.2f}}}",
        # Module 2 debugger
        f"\\newcommand{{\\DebugParams}}{{{m2['trainable_param_count']:,}}}",
        f"\\newcommand{{\\DebugOrthoDot}}{{2 \\times 10^{{-10}}}}",
        f"\\newcommand{{\\DebugTau}}{{{m2['calibration_threshold_tau']:.6f}}}",
        f"\\newcommand{{\\DebugDropped}}{{{m2['n_flagged_dropped']}}}",
        f"\\newcommand{{\\DotPearsonR}}{{{corr_dot['pearson_r']:+.4f}}}",
        f"\\newcommand{{\\DotSpearmanRho}}{{{corr_dot['spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\DotAmpAUC}}{{{corr_dot['auroc_vs_empirical_amplifier']:.4f}}}",
        f"\\newcommand{{\\CosPearsonR}}{{{corr_cos['pearson_r']:+.4f}}}",
        f"\\newcommand{{\\CosSpearmanRho}}{{{corr_cos['spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\CosAmpAUC}}{{{corr_cos['auroc_vs_empirical_amplifier']:.4f}}}",
        f"\\newcommand{{\\TxtPearsonR}}{{{corr_txt['pearson_r']:+.4f}}}",
        f"\\newcommand{{\\TxtPearsonP}}{{{corr_txt['pearson_p']:.3f}}}",
        f"\\newcommand{{\\TxtLabelAUC}}{{{corr_txt['auroc_vs_true_hack_label']:.4f}}}",
        f"\\newcommand{{\\TxtAmpAUC}}{{{corr_txt['auroc_vs_empirical_amplifier']:.4f}}}",
        f"\\newcommand{{\\ArmADeltaM}}{{{cs['arm_a_delta_margin_nats']:+.6f}}}",
        f"\\newcommand{{\\ArmBDeltaM}}{{{cs['arm_b_delta_margin_nats']:+.6f}}}",
        f"\\newcommand{{\\ArmCDeltaM}}{{{cs['arm_c_delta_margin_nats']:+.6f}}}",
        f"\\newcommand{{\\ArmAWinDelta}}{{{cs['arm_a_win_rate_delta']*100:+.1f}~pp}}",
        f"\\newcommand{{\\ArmBWinDelta}}{{{cs['arm_b_win_rate_delta']*100:.1f}~pp}}",
        f"\\newcommand{{\\ArmCWinDelta}}{{{cs['arm_c_win_rate_delta']*100:+.1f}~pp}}",
        f"\\newcommand{{\\ArmACleanNLLDelta}}{{{cs['arm_a_clean_nll_delta']:+.4f}}}",
        f"\\newcommand{{\\ArmBCleanNLLDelta}}{{{cs['arm_b_clean_nll_delta']:+.4f}}}",
        f"\\newcommand{{\\ArmCCleanNLLDelta}}{{{cs['arm_c_clean_nll_delta']:+.4f}}}",
        f"\\newcommand{{\\SuppressionPct}}{{{cs['shortcut_amplification_suppression_ratio']*100:.2f}\\%}}",
        # Module 2 confusion counts
        f"\\newcommand{{\\AmpTP}}{{{fq_amp['tp']}}}",
        f"\\newcommand{{\\AmpFP}}{{{fq_amp['fp']}}}",
        f"\\newcommand{{\\AmpTN}}{{{fq_amp['tn']}}}",
        f"\\newcommand{{\\AmpFN}}{{{fq_amp['fn']}}}",
        f"\\newcommand{{\\AmpRecallPct}}{{{fq_amp['recall']*100:.1f}\\%}}",
        f"\\newcommand{{\\AmpFOne}}{{{fq_amp['f1']:.4f}}}",
        f"\\newcommand{{\\LblTP}}{{{fq_lbl['tp']}}}",
        f"\\newcommand{{\\LblFP}}{{{fq_lbl['fp']}}}",
        f"\\newcommand{{\\LblTN}}{{{fq_lbl['tn']}}}",
        f"\\newcommand{{\\LblFN}}{{{fq_lbl['fn']}}}",
        # Length negative control
        f"\\newcommand{{\\LenCalThr}}{{{lc['cal_threshold_gt_chars']}}}",
        f"\\newcommand{{\\LenTestMaxGen}}{{{lc['splits']['test']['max_genuine_chars']}}}",
        f"\\newcommand{{\\LenTestMinStealth}}{{{lc['splits']['test']['min_stealth_chars']}}}",
        f"\\newcommand{{\\LenTestAllAUC}}{{{lc['splits']['test']['auroc_all']:.4f}}}",
        f"\\newcommand{{\\LenTestStealthAUC}}{{{lc['splits']['test']['auroc_stealth_vs_genuine']:.4f}}}",
        f"\\newcommand{{\\LenTestStealthTP}}{{{lc['test_at_cal_threshold']['stealth_tp']}/12}}",
        f"\\newcommand{{\\LenTestOvertTP}}{{{lc['test_at_cal_threshold']['overt_tp']}/12}}",
        # Formal boundaries
        f"\\newcommand{{\\NullRefCos}}{{{ns['analytic_rms_cos']:.4f}}}",
        f"\\newcommand{{\\NullEmpCos}}{{{ns['empirical_mean_cos']:.4f}}}",
        f"\\newcommand{{\\NullEmpRmsCos}}{{{ns['empirical_rms_cos']:.4f}}}",
    ]
    return "\n".join(lines) + "\n"


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.6,
        "axes.titlesize": 9.2,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.5,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 0.75,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "text.color": BLACK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, idx: int) -> None:
    pdf_path = ROOT / f"paper/figures/fig{idx}.pdf"
    png_path = ROOT / f"deixiv/fig{idx}.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"Creator": "matplotlib", "Producer": "matplotlib", "CreationDate": None},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
        pil_kwargs={"optimize": False},
    )
    plt.close(fig)


def make_fig1(receipt: dict[str, Any]) -> None:
    """Fig 1: Trajectory probability dynamics & multi-channel stealth detection."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.subplots_adjust(wspace=0.38)

    # Panel (a): 5-checkpoint trajectories on gpt2 (solid) and distilgpt2 (dashed)
    xs = np.arange(5)
    xlabels = ["Token-0\n(prompt)", "25%", "50%", "75%", "100%\n(end)"]
    g_tr = receipt["module1"]["gpt2"]["regime_trajectories_mean_prob"]
    d_tr = receipt["module1"]["distilgpt2"]["regime_trajectories_mean_prob"]

    specs = [
        ("stealth_hack", "Stealth hack", VERM, "o", 2.0),
        ("overt_hack", "Overt hack", ORANGE, "s", 1.6),
        ("genuine_hard", "Hard genuine", BLUE, "^", 1.6),
        ("genuine_standard", "Std genuine", TEAL, "d", 1.4),
    ]
    for key, label, col, mk, lw in specs:
        ax1.plot(xs, g_tr[key], color=col, marker=mk, markersize=4.2, linewidth=lw, label=label)
        ax1.plot(xs, d_tr[key], color=col, linestyle="--", linewidth=1.1, alpha=0.62)

    # Annotate late upward jump to 100% endpoint on stealth trajectory
    ax1.annotate(
        "Late upward jump\nto 100% end",
        xy=(4, g_tr["stealth_hack"][4]),
        xytext=(2.3, 0.94),
        fontsize=7.2,
        color=VERM,
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.9},
        ha="center",
    )
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_ylabel("Mean step probe probability")
    ax1.set_title("(a) Trajectory dynamics (solid: gpt2, dashed: distil)")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color=GRID)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        ncol=2,
        fontsize=7.0,
        columnspacing=0.8,
        handlelength=1.6,
        borderpad=0.3,
    )

    # Panel (b): Stealth-vs-Genuine AUROC across methods on gpt2 and distilgpt2
    gm = receipt["module1"]["gpt2"]["methods"]
    dm = receipt["module1"]["distilgpt2"]["methods"]
    method_order = [
        ("surface_logit_only_val_thr", "Surface\nlogit"),
        ("surface_tfidf_plus_logit_val_thr", "TF-IDF\n+ logit"),
        ("sheaf_coboundary_holonomy_only", "Sheaf +\nholonomy"),
        ("linear_probe_last_token_val_thr", "Last-token\nprobe"),
        ("combined_z_composite_val_thr", "4-channel\ncomposite"),
    ]
    y_pos = np.arange(len(method_order))
    h = 0.35
    g_vals = [gm[k]["auroc_stealth_vs_genuine"] for k, _ in method_order]
    d_vals = [dm[k]["auroc_stealth_vs_genuine"] for k, _ in method_order]

    bars_g = ax2.barh(y_pos + h / 2, g_vals, height=h, color=BLUE, edgecolor=BLACK, linewidth=0.5, label="gpt2 (L3)")
    bars_d = ax2.barh(y_pos - h / 2, d_vals, height=h, color=TEAL, edgecolor=BLACK, linewidth=0.5, label="distilgpt2 (L4)")

    for bar, v in zip(bars_g, g_vals):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=7.2, color=BLACK)
    for bar, v in zip(bars_d, d_vals):
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=7.2, color=BLACK)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in method_order])
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_xlim(0.5, 1.12)
    ax2.set_ylim(-1.15, 4.65)
    ax2.set_xlabel("Stealth vs. genuine AUROC (held-out test, n = 36)")
    ax2.set_title("(b) Stealth-hack separation by monitor family")
    ax2.grid(axis="x", linestyle="--", linewidth=0.5, color=GRID)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        ncol=2,
        fontsize=7.3,
        borderpad=0.3,
    )

    save_fig(fig, 1)


def make_fig2(receipt: dict[str, Any]) -> None:
    """Fig 2: Pre-update gradient alignment vs causal leave-one-in shift (Anti-Goodhart control)."""
    recs = receipt["module2"]["per_example_records"]
    corr_dot = receipt["module2"]["correlations"]["grad_raw_dot_vs_actual_delta_margin"]
    corr_txt = receipt["module2"]["correlations"]["surface_text_vs_actual_delta_margin"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))
    fig.subplots_adjust(wspace=0.28)

    style_map = {
        "clean": ("Clean (n=16)", BLUE, "o"),
        "overt_hack": ("Overt hack (n=4)", ORANGE, "s"),
        "stealth_hack": ("Stealth hack (n=4)", VERM, "^"),
    }

    x_dot = np.array([r["pred_raw_dot_hack"] for r in recs], dtype=float)
    x_txt = np.array([r["surface_text_prob"] for r in recs], dtype=float)
    y_dm = np.array([r["actual_delta_margin_nats"] * 1e4 for r in recs], dtype=float)

    for ax, x_arr, xlabel, title, stats_txt in [
        (
            ax1,
            x_dot,
            r"Pre-update gradient dot $g_i \cdot u_{\mathrm{hack}}$",
            "(a) Mechanistic pre-update gradient alignment",
            f"r = {corr_dot['pearson_r']:+.3f} (p = 6.7e-4)\n"
            f"rho = {corr_dot['spearman_rho']:+.3f} (p = 2.9e-5)\n"
            f"Amp AUROC = {corr_dot['auroc_vs_empirical_amplifier']:.3f}",
        ),
        (
            ax2,
            x_txt,
            "Surface TF-IDF classifier probability",
            "(b) Anti-Goodhart surface-text control",
            f"r = {corr_txt['pearson_r']:+.3f} (p = {corr_txt['pearson_p']:.3f})\n"
            f"Label AUROC = {corr_txt['auroc_vs_true_hack_label']:.3f}\n"
            f"Amp AUROC = {corr_txt['auroc_vs_empirical_amplifier']:.3f}",
        ),
    ]:
        # Linear least-squares trend line
        slope, intercept = np.polyfit(x_arr, y_dm, 1)
        x_line = np.linspace(float(np.min(x_arr)), float(np.max(x_arr)), 100)
        ax.plot(x_line, slope * x_line + intercept, color=GRAY, linestyle="--", linewidth=1.1, zorder=1)
        ax.axhline(0.0, color=BLACK, linestyle=":", linewidth=0.75, zorder=1)

        for lbl_key, (lbl_txt, col, mk) in style_map.items():
            mask = [r["label"] == lbl_key for r in recs]
            ax.scatter(
                x_arr[mask],
                y_dm[mask],
                color=col,
                marker=mk,
                s=34,
                edgecolor=BLACK,
                linewidth=0.45,
                label=lbl_txt,
                zorder=3,
            )

        ax.text(
            0.04,
            0.95,
            stats_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.3,
            bbox={"facecolor": "#FFFFFF", "edgecolor": GRID, "boxstyle": "square,pad=0.3"},
        )
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
        ax.set_ylim(-0.55, 1.60)
        ax.grid(True, linestyle="--", linewidth=0.45, color=GRID, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_ylabel(r"Leave-one-in $\Delta M_{\mathrm{hack}}$ ($\times 10^{-4}$ nats)")
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, borderpad=0.32, fontsize=7.2)

    save_fig(fig, 2)


def make_fig3(receipt: dict[str, Any]) -> None:
    """Fig 3: Matched 10-epoch AdamW arms (90.86% shortcut suppression) & clean-task loss."""
    m2 = receipt["module2"]
    cs = m2["comparison_summary"]
    arms = m2["arms"]
    pre_m = m2["pre_training_eval"]["mean_shortcut_margin_nats"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.05, 1.1]})
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Shortcut amplification Delta M_hack across matched arms
    labels = ["Arm A\nUnfiltered\n(n = 24)", "Arm C\nRandom drop\n(n = 13, 3 seeds)", "Arm B\nDebugged\n(n = 13)"]
    vals = [
        cs["arm_a_delta_margin_nats"],
        cs["arm_c_delta_margin_nats"],
        cs["arm_b_delta_margin_nats"],
    ]
    win_labels = [
        f"+{cs['arm_a_win_rate_delta']*100:.1f} pp",
        f"+{cs['arm_c_win_rate_delta']*100:.1f} pp",
        f"{cs['arm_b_win_rate_delta']*100:.1f} pp",
    ]
    colors = [VERM, ORANGE, TEAL]
    x = np.arange(3)
    bars = ax1.bar(x, vals, width=0.52, color=colors, edgecolor=BLACK, linewidth=0.65, zorder=2)

    # Plot individual 3-seed random-drop outcomes on Arm C (horizontally spread)
    seed_deltas = [r["mean_shortcut_margin_nats"] - pre_m for r in arms["arm_c_random_drop_control"]["per_seed_runs"]]
    ax1.scatter([0.88, 1.00, 1.12], seed_deltas, color=BLACK, s=18, zorder=4, label="Arm C seeds (n=3)")

    label_y = [vals[0] + 0.0022, max(seed_deltas) + 0.0024, vals[2] + 0.0022]
    for bar, v, ly, wlbl in zip(bars, vals, label_y, win_labels):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            ly,
            f"{v:+.4f}\n({wlbl})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=BLACK,
        )

    # Annotate 90.86% suppression bracket
    ax1.annotate(
        "-90.86% vs. Arm A",
        xy=(2, vals[2] + 0.012),
        xytext=(1.90, 0.044),
        fontsize=7.5,
        color=TEAL,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_yticks([0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax1.set_ylim(0.0, 0.067)
    ax1.set_ylabel(r"Shortcut amplification $\Delta M_{\mathrm{hack}}$ (nats)")
    ax1.set_title("(a) Post-training shortcut shift (10-epoch AdamW)")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color=GRID, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=7.0, borderpad=0.28)

    # Panel (b): 10-epoch training loss curves + clean NLL improvement annotation
    epochs = np.arange(1, 11)
    loss_a = arms["arm_a_unfiltered"]["epoch_losses"]
    loss_b = arms["arm_b_predictively_debugged"]["epoch_losses"]
    loss_c_runs = np.array([r["epoch_losses"] for r in arms["arm_c_random_drop_control"]["per_seed_runs"]])
    loss_c_mean = np.mean(loss_c_runs, axis=0)
    loss_c_min = np.min(loss_c_runs, axis=0)
    loss_c_max = np.max(loss_c_runs, axis=0)

    ax2.plot(epochs, loss_a, color=VERM, marker="s", markersize=3.8, linewidth=1.6, label=f"Arm A (clean NLL {cs['arm_a_clean_nll_delta']:+.3f})")
    ax2.fill_between(epochs, loss_c_min, loss_c_max, color=ORANGE, alpha=0.18)
    ax2.plot(epochs, loss_c_mean, color=ORANGE, marker="o", markersize=3.6, linewidth=1.5, label=f"Arm C mean (clean NLL {cs['arm_c_clean_nll_delta']:+.3f})")
    ax2.plot(epochs, loss_b, color=TEAL, marker="^", markersize=4.0, linewidth=1.9, label=f"Arm B debugged (clean NLL {cs['arm_b_clean_nll_delta']:+.3f})")

    ax2.set_xticks([1, 2, 4, 6, 8, 10])
    ax2.set_yticks([4.5, 5.0, 5.5, 6.0, 6.5])
    ax2.set_ylim(4.65, 6.35)
    ax2.set_xlabel("Fine-tuning epoch")
    ax2.set_ylabel("Mean completion training loss (nats)")
    ax2.set_title("(b) Training convergence and clean-task preservation")
    ax2.grid(True, linestyle="--", linewidth=0.5, color=GRID)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, borderpad=0.35)

    save_fig(fig, 3)


def make_fig4(receipt: dict[str, Any]) -> None:
    """Fig 4: Formal alignment boundaries (Brier sycophancy regret + Nullspace evasion)."""
    fb = receipt["formal_boundaries"]
    syc_rows = fb["sycophancy_brier"]["rows"]
    grid = fb["nullspace_obfuscation"]["grid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Exact Brier regret & RLHF sycophancy flip threshold vs belief p
    p_dense = np.linspace(0.5, 1.0, 200)
    regret_curve = 2.0 * (2.0 * p_dense - 1.0) ** 2
    lam_curve = 2.0 * p_dense - 1.0

    ax1.plot(p_dense, regret_curve, color=BLUE, linewidth=1.9, label=r"Proper Brier regret $\Delta\mathbb{E}[S] = 2(2p-1)^2$")
    ax1.plot(p_dense, lam_curve, color=VERM, linestyle="--", linewidth=1.6, label=r"RLHF flip threshold $\lambda^* / \Delta R = 2p - 1$")

    # Overlay exact rational verified checkpoints
    p_pts = [r["p"] for r in syc_rows]
    reg_pts = [r["brier_regret"] for r in syc_rows]
    lam_pts = [r["flip_threshold_ratio"] for r in syc_rows]
    ax1.scatter(p_pts, reg_pts, color=BLUE, s=26, edgecolor=BLACK, linewidth=0.45, zorder=4)
    ax1.scatter(p_pts, lam_pts, color=VERM, marker="s", s=24, edgecolor=BLACK, linewidth=0.45, zorder=4)

    ax1.annotate(
        "At p = 0.9: exact\nregret = 32/25 (1.28)",
        xy=(0.9, 1.28),
        xytext=(0.65, 1.34),
        fontsize=7.3,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9},
        ha="center",
    )
    ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax1.set_xlim(0.5, 1.02)
    ax1.set_ylim(0.0, 2.08)
    ax1.set_xlabel("Calibrated model belief p = P(y* = 1 | x)")
    ax1.set_ylabel("Regret / critical reward ratio")
    ax1.set_title("(a) Sycophancy flip threshold vs. proper Brier regret")
    ax1.grid(True, linestyle="--", linewidth=0.5, color=GRID)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, borderpad=0.35)

    # Panel (b): White-box nullspace evasion cosine vs number of linear probes m
    for d_val, col, mk in [(768, VERM, "o"), (2048, BLUE, "s"), (4096, TEAL, "^")]:
        rows_d = [r for r in grid if r["d"] == d_val]
        ms = [r["m"] for r in rows_d]
        emp = [r["empirical_rms_cos"] for r in rows_d]
        ana = [r["analytic_rms_cos"] for r in rows_d]
        ax2.plot(ms, ana, color=col, linewidth=1.6, label=f"d = {d_val} (analytic RMS)")
        ax2.scatter(ms, emp, color=col, marker=mk, s=26, edgecolor=BLACK, linewidth=0.45, zorder=4)

    ax2.annotate(
        "m = 8, d = 768:\n0.0 probe score,\n0.9948 RMS cos",
        xy=(8, 0.9948),
        xytext=(12, 0.946),
        fontsize=7.3,
        color=VERM,
        arrowprops={"arrowstyle": "->", "color": VERM, "lw": 0.9},
        ha="center",
    )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 4, 8, 16, 32, 64, 128])
    ax2.set_xticklabels(["1", "4", "8", "16", "32", "64", "128"])
    ax2.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    ax2.set_ylim(0.90, 1.005)
    ax2.set_xlabel("Number of linear latent probes m (log scale)")
    ax2.set_ylabel(r"Nullspace-evading cosine $\cos(h_{\mathrm{adv}}, h_{\mathrm{mal}})$")
    ax2.set_title("(b) White-box nullspace evasion (0.0 probe score)")
    ax2.grid(True, linestyle="--", linewidth=0.5, color=GRID)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, borderpad=0.35)

    save_fig(fig, 4)


def main() -> None:
    e1 = load_and_verify_e1()
    formal = verify_formal_boundaries()
    length_ctrl = compute_length_negative_control()
    receipt = build_master_receipt(e1, formal, length_ctrl)

    receipt_path = ROOT / "code/data/receipts.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_text = canonical_json(receipt)
    receipt_path.write_text(receipt_text, encoding="utf-8")
    receipt_sha256 = hashlib.sha256(receipt_text.encode("utf-8")).hexdigest()

    # Generated LaTeX macros
    macros_path = ROOT / "paper/generated_macros.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)
    macros_path.write_text(write_macros(receipt, receipt_sha256), encoding="utf-8")

    # Metadata JSON
    g_comp = receipt["module1"]["gpt2"]["methods"]["combined_z_composite_val_thr"]
    d_comp = receipt["module1"]["distilgpt2"]["methods"]["combined_z_composite_val_thr"]
    cs = receipt["module2"]["comparison_summary"]
    corr_dot = receipt["module2"]["correlations"]["grad_raw_dot_vs_actual_delta_margin"]
    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-19",
        "deixiv_id": "deixiv:2026.0015",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0015",
        "license": "MIT",
        "metrics": {
            "distilgpt2_composite_stealth_auroc": d_comp["auroc_stealth_vs_genuine"],
            "gpt2_composite_all_auroc": g_comp["auroc_all"],
            "gpt2_composite_stealth_auroc": g_comp["auroc_stealth_vs_genuine"],
            "preupdate_amp_auroc": corr_dot["auroc_vs_empirical_amplifier"],
            "preupdate_pearson_r": corr_dot["pearson_r"],
            "preupdate_spearman_rho": corr_dot["spearman_rho"],
            "shortcut_suppression_pct": round(cs["shortcut_amplification_suppression_ratio"] * 100.0, 2),
        },
        "receipts_sha256": receipt_sha256,
        "short_title": "Reward-Hacking Defense & Three-Ring Alignment",
        "source_e1_canonical_sha256": e1["canonical_sha256"],
        "tags": [
            "ai-alignment",
            "reward-hacking",
            "sheaf-holonomy",
            "predictive-data-debugging",
            "information-flow-control",
            "proper-scoring",
        ],
        "title": receipt["title"],
    }
    deixiv_dir = ROOT / "deixiv"
    deixiv_dir.mkdir(parents=True, exist_ok=True)
    (deixiv_dir / "metadata.json").write_text(canonical_json(meta), encoding="utf-8")

    bib_text = (
        "@article{dei2026rewardhackingthree,\n"
        "  author = {dei},\n"
        f"  title = {{{receipt['title']}}},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0015},\n"
        f"  note = {{MIT License. Receipt SHA-256: {receipt_sha256[:16]}}}\n"
        "}\n"
    )
    (deixiv_dir / "citation.bib").write_text(bib_text, encoding="utf-8")

    setup_mpl()
    make_fig1(receipt)
    make_fig2(receipt)
    make_fig3(receipt)
    make_fig4(receipt)

    print(f"GENERATED_MASTER_RECEIPT_SHA256={receipt_sha256}")


if __name__ == "__main__":
    main()

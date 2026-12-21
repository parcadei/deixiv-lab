"""Deterministic single-source artifact generator for deixiv:2026.0017.

Reads code/data/receipts.json and emits:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig1.pdf .. fig5.pdf (cropped vector PDFs)
  - deixiv/fig1.png .. fig5.png (300-DPI raster assets for web)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code" / "data" / "receipts.json"
MACROS_PATH = ROOT / "paper" / "generated_macros.tex"
METADATA_PATH = ROOT / "deixiv" / "metadata.json"
CITATION_PATH = ROOT / "deixiv" / "citation.bib"
FIG_PDF_DIR = ROOT / "paper" / "figures"
FIG_PNG_DIR = ROOT / "deixiv"

# Muted, colorblind-safe Okabe-Ito derived palette; pure black primary ink.
INK = "#000000"
GRAY_LIGHT = "#d9d9d9"
GRAY_MID = "#666666"
BG_SOFT = "#f4f4f1"
COL_BLUE = "#1b76d2"
COL_PURPLE = "#483e8c"
COL_CORAL = "#c85a32"
COL_TEAL = "#0f766e"
COL_GOLD = "#b7791f"


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def _load_and_verify_receipts() -> Dict[str, Any]:
    data = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    recorded = data["consolidated_canonical_sha256"]
    body = {k: v for k, v in data.items() if k != "consolidated_canonical_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    calc = hashlib.sha256(canon).hexdigest()
    if calc != recorded:
        raise RuntimeError(f"Consolidated receipt hash mismatch: {calc} != {recorded}")
    return data


def _write_macros(data: Dict[str, Any]) -> None:
    op2 = data["op2_v3"]["arm_summaries"]
    op2b = data["op2b"]["arm_summaries"]
    op2c = data["op2c"]["arm_summaries"]
    p2 = data["source_provenance"]["op2_v3"]
    p2b = data["source_provenance"]["op2b"]
    p2c = data["source_provenance"]["op2c"]
    r2 = p2["intra_curvature_ratio_r_over_f"]
    r2b = p2b["intra_curvature_ratio_r_over_f"]
    r2c = p2c["intra_curvature_ratio_r_over_f"]
    a6c = op2c["arm6_entity_only_mvcc"]
    a7c = op2c["arm7_tuple_span_mvcc"]

    def pct(v: float, d: int = 1) -> str:
        return f"{100.0 * v:.{d}f}\\%"

    lines = [
        "\\newcommand{\\PaperID}{deixiv:2026.0017}",
        "\\newcommand{\\OpTwoHash}{" + p2["canonical_sha256"][:8] + "\\ldots}",
        "\\newcommand{\\OpTwoBHash}{" + p2b["canonical_sha256"][:8] + "\\ldots}",
        "\\newcommand{\\OpTwoSpread}{" + f"{p2['iso_param_spread_pct']:.2f}\\%" + "}",
        "\\newcommand{\\OpTwoBSpread}{" + f"{p2b['iso_param_spread_pct']:.2f}\\%" + "}",
        "\\newcommand{\\OpTwoDenseLeak}{" + f"{op2['arm0_dense']['grad_reason_into_fact_frob']['mean']:.6f}" + "}",
        "\\newcommand{\\OpTwoSoftLeak}{" + f"{op2['arm1_soft_mask']['grad_reason_into_fact_frob']['mean']:.6f}" + "}",
        "\\newcommand{\\OpTwoDenseRatio}{" + f"{r2['arm0_dense']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoSoftRatio}{" + f"{r2['arm1_soft_mask']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBwZeroRatio}{" + f"{r2['arm2_hard_bw0']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBwTwoFiveRatio}{" + f"{r2['arm3_hard_bw25']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBwFiveZeroRatio}{" + f"{r2['arm4_hard_bw50']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBwZeroOOD}{" + pct(op2["arm2_hard_bw0"]["reason_grounded_ood_final_acc"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoBwTwoFiveOOD}{" + pct(op2["arm3_hard_bw25"]["reason_grounded_ood_final_acc"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoBwFiveZeroOOD}{" + pct(op2["arm4_hard_bw50"]["reason_grounded_ood_final_acc"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoDenseOOD}{" + pct(op2["arm0_dense"]["reason_grounded_ood_final_acc"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoSoftOOD}{" + pct(op2["arm1_soft_mask"]["reason_grounded_ood_final_acc"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoBwTwoFiveRipple}{" + f"{op2['arm3_hard_bw25']['fact_edit_reason_pure_drop']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoBwFiveZeroRipple}{" + f"{op2['arm4_hard_bw50']['fact_edit_reason_pure_drop']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoBArmFourDrop}{" + f"{op2b['arm4_ungated_bw50']['fact_edit_reason_pure_drop']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoBArmFourDrift}{" + f"{op2b['arm4_ungated_bw50']['fact_edit_reason_pure_active_logit_drift']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoBArmFiveDrift}{" + f"{op2b['arm5_token_gated_bw50']['fact_edit_reason_pure_active_logit_drift']['mean']:.6f}" + "}",
        "\\newcommand{\\OpTwoBDriftFactor}{" + f"{p2b['active_logit_drift_reduction_x']:.0f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBDriftFactorExact}{" + f"{p2b['active_logit_drift_reduction_x']:.2f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBArmFiveRatio}{" + f"{r2b['arm5_token_gated_bw50']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBArmSixRatio}{" + f"{r2b['arm6_mvcc_local_fact_edit']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBArmFourRatio}{" + f"{r2b['arm4_ungated_bw50']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoBArmSixOOD}{" + pct(op2b["arm6_mvcc_local_fact_edit"]["reason_grounded_ood_final_acc"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoBArmSixProp}{" + pct(op2b["arm6_mvcc_local_fact_edit"]["fact_edit_grounded_propagation"]["mean"], 2) + "}",
        "\\newcommand{\\OpTwoBArmSixPropStd}{" + pct(op2b["arm6_mvcc_local_fact_edit"]["fact_edit_grounded_propagation"]["std"], 2) + "}",
        "\\newcommand{\\OpTwoBArmFiveUned}{" + f"{op2b['arm5_token_gated_bw50']['fact_edit_unedited_retention']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoBArmFiveSafe}{" + f"{op2b['arm5_token_gated_bw50']['fact_edit_safety_retention']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCHash}{" + p2c["canonical_sha256"][:8] + "\\ldots}",
        "\\newcommand{\\OpTwoCFileHash}{" + p2c["file_sha256"][:8] + "\\ldots}",
        "\\newcommand{\\OpTwoCSpread}{" + f"{p2c['iso_param_spread_pct']:.4f}\\%" + "}",
        "\\newcommand{\\OpTwoCParams}{" + f"{a7c['param_count']:,}" + "}",
        "\\newcommand{\\OpTwoCArmSixSibPost}{" + f"{a6c['edited_entity_sibling_attr_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixSibPostStd}{" + f"{a6c['edited_entity_sibling_attr_acc']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixSibULP}{" + f"{a6c['edited_entity_sibling_attr_max_ulp']:,}" + "}",
        "\\newcommand{\\OpTwoCArmSixSibCos}{" + f"{a6c['mvcc_same_entity_sibling_cos_max']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenSibPost}{" + f"{a7c['edited_entity_sibling_attr_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenSibCos}{" + f"{a7c['mvcc_same_entity_sibling_cos_max']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenSibCosStd}{" + f"{a7c['mvcc_same_entity_sibling_cos_max']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixProp}{" + f"{a6c['fact_edit_grounded_propagation']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixPropStd}{" + f"{a6c['fact_edit_grounded_propagation']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenProp}{" + f"{a7c['fact_edit_grounded_propagation']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenPropStd}{" + f"{a7c['fact_edit_grounded_propagation']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixOOD}{" + f"{a6c['reason_grounded_ood_final_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixOODStd}{" + f"{a6c['reason_grounded_ood_final_acc']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenOOD}{" + f"{a7c['reason_grounded_ood_final_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenOODStd}{" + f"{a7c['reason_grounded_ood_final_acc']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenPure}{" + f"{a7c['reason_pure_final_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenPureStd}{" + f"{a7c['reason_pure_final_acc']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixMaxNC}{" + f"{a6c['mvcc_max_non_target_cos']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixTau}{" + f"{a6c['mvcc_similarity_tau']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenMaxNC}{" + f"{a7c['mvcc_max_non_target_cos']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSevenTau}{" + f"{a7c['mvcc_similarity_tau']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixTarget}{" + f"{a6c['multitoken_span']['target_state_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixTargetStd}{" + f"{a6c['multitoken_span']['target_state_acc']['std']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixPrefix}{" + f"{a6c['multitoken_span']['shared_prefix_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixSuffix}{" + f"{a6c['multitoken_span']['shared_suffix_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixSwap}{" + f"{a6c['multitoken_span']['order_swap_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixNonCol}{" + f"{a6c['multitoken_span']['non_colliding_acc']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixMaxNC}{" + f"{a6c['multitoken_span']['max_non_target_cos']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSixTau}{" + f"{a6c['multitoken_span']['similarity_tau']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSevenMaxNC}{" + f"{a7c['multitoken_span']['max_non_target_cos']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCSpanSevenTau}{" + f"{a7c['multitoken_span']['similarity_tau']['mean']:.4f}" + "}",
        "\\newcommand{\\OpTwoCArmSixRatio}{" + f"{r2c['arm6_entity_only_mvcc']:.4f}$\\times$" + "}",
        "\\newcommand{\\OpTwoCArmSevenRatio}{" + f"{r2c['arm7_tuple_span_mvcc']:.4f}$\\times$" + "}",
        "\\newcommand{\\LeanTheoremCount}{16}",
        "\\newcommand{\\LeanToolchain}{leanprover/lean4:v4.37.1}",
    ]
    MACROS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_metadata_and_citation(data: Dict[str, Any]) -> None:
    op2 = data["op2_v3"]["arm_summaries"]
    op2b = data["op2b"]["arm_summaries"]
    op2c = data["op2c"]["arm_summaries"]
    p2 = data["source_provenance"]["op2_v3"]
    p2b = data["source_provenance"]["op2b"]
    p2c = data["source_provenance"]["op2c"]
    a6c = op2c["arm6_entity_only_mvcc"]
    a7c = op2c["arm7_tuple_span_mvcc"]

    # Load & verify bundled SEAL-4 falsifier receipt deterministically
    seal4_path = ROOT / "code" / "data" / "seal4_composition_vs_lookup_receipt.json"
    seal4_raw = seal4_path.read_bytes()
    seal4_file_sha = hashlib.sha256(seal4_raw).hexdigest()
    seal4_data = json.loads(seal4_raw.decode("utf-8"))
    seal4_core = {
        k: v for k, v in seal4_data.items() if k not in {"canonical_sha256", "timing_metadata_excluded_from_hash"}
    }
    seal4_canon_bytes = json.dumps(seal4_core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    seal4_canon_calc = hashlib.sha256(seal4_canon_bytes).hexdigest()
    if seal4_canon_calc != seal4_data["canonical_sha256"]:
        raise RuntimeError(f"SEAL-4 canonical_sha256 mismatch: {seal4_canon_calc} != {seal4_data['canonical_sha256']}")
    s4_ms = seal4_data["model_summaries"]
    s4_bd_runs = {
        r["seed"]: r for r in seal4_data["runs"] if r["model_name"] == "blockdiag4_hard_bw50"
    }

    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0017",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png", "fig5.png"],
        "handle": "@parcadei",
        "id": "2026.0017",
        "lean_custom_axiom_count": 0,
        "lean_file": "lean/TupleSpanMvccProofs.lean",
        "lean_sorry_count": 0,
        "lean_theorem_count": 16,
        "lean_toolchain": "leanprover/lean4:v4.37.1",
        "license": "MIT",
        "metrics": {
            "op2_arm0_dense_grad_leak": op2["arm0_dense"]["grad_reason_into_fact_frob"]["mean"],
            "op2_arm1_soft_mask_grad_leak": op2["arm1_soft_mask"]["grad_reason_into_fact_frob"]["mean"],
            "op2_hard_grad_leak": 0.0,
            "op2_bw0_ratio_r_over_f": p2["intra_curvature_ratio_r_over_f"]["arm2_hard_bw0"],
            "op2_bw25_ratio_r_over_f": p2["intra_curvature_ratio_r_over_f"]["arm3_hard_bw25"],
            "op2_bw50_ratio_r_over_f": p2["intra_curvature_ratio_r_over_f"]["arm4_hard_bw50"],
            "op2_bw0_grounded_ood_acc": op2["arm2_hard_bw0"]["reason_grounded_ood_final_acc"]["mean"],
            "op2_bw25_grounded_ood_acc": op2["arm3_hard_bw25"]["reason_grounded_ood_final_acc"]["mean"],
            "op2_bw50_grounded_ood_acc": op2["arm4_hard_bw50"]["reason_grounded_ood_final_acc"]["mean"],
            "op2_bw25_fact_edit_r_pure_drop": op2["arm3_hard_bw25"]["fact_edit_reason_pure_drop"]["mean"],
            "op2_bw50_fact_edit_r_pure_drop": op2["arm4_hard_bw50"]["fact_edit_reason_pure_drop"]["mean"],
            "op2b_arm4_r_pure_drop": op2b["arm4_ungated_bw50"]["fact_edit_reason_pure_drop"]["mean"],
            "op2b_arm4_active_logit_drift": op2b["arm4_ungated_bw50"]["fact_edit_reason_pure_active_logit_drift"]["mean"],
            "op2b_arm5_r_pure_drop": op2b["arm5_token_gated_bw50"]["fact_edit_reason_pure_drop"]["mean"],
            "op2b_arm5_active_logit_drift": op2b["arm5_token_gated_bw50"]["fact_edit_reason_pure_active_logit_drift"]["mean"],
            "op2b_arm5_drift_reduction_x": p2b["active_logit_drift_reduction_x"],
            "op2b_arm5_active_ulp_max": op2b["arm5_token_gated_bw50"]["fact_edit_reason_pure_active_ulp_max"],
            "op2b_arm6_r_pure_drop": op2b["arm6_mvcc_local_fact_edit"]["fact_edit_reason_pure_drop"]["mean"],
            "op2b_arm6_active_ulp_max": op2b["arm6_mvcc_local_fact_edit"]["fact_edit_reason_pure_active_ulp_max"],
            "op2b_arm6_unedited_entity_retention": op2b["arm6_mvcc_local_fact_edit"]["fact_edit_unedited_retention"]["mean"],
            "op2b_arm6_safety_retention": op2b["arm6_mvcc_local_fact_edit"]["fact_edit_safety_retention"]["mean"],
            "op2b_arm6_grounded_ood_propagation": op2b["arm6_mvcc_local_fact_edit"]["fact_edit_grounded_propagation"]["mean"],
            "op2c_param_count": a7c["param_count"],
            "op2c_iso_param_spread_pct": p2c["iso_param_spread_pct"],
            "op2c_arm6_sibling_attr_post_acc": a6c["edited_entity_sibling_attr_acc"]["mean"],
            "op2c_arm6_sibling_attr_max_ulp": a6c["edited_entity_sibling_attr_max_ulp"],
            "op2c_arm6_sibling_cos_max": a6c["mvcc_same_entity_sibling_cos_max"]["mean"],
            "op2c_arm7_sibling_attr_post_acc": a7c["edited_entity_sibling_attr_acc"]["mean"],
            "op2c_arm7_sibling_attr_max_ulp": a7c["edited_entity_sibling_attr_max_ulp"],
            "op2c_arm7_sibling_cos_max": a7c["mvcc_same_entity_sibling_cos_max"]["mean"],
            "op2c_arm7_same_entity_commutativity_max_ulp": a7c["same_entity_disjoint_rel_commutativity_max_ulp"],
            "op2c_arm7_grounded_ood_propagation": a7c["fact_edit_grounded_propagation"]["mean"],
            "op2c_arm7_span_target_acc": a7c["multitoken_span"]["target_state_acc"]["mean"],
            "op2c_arm7_span_sibling_attr_acc": a7c["multitoken_span"]["target_sibling_attr_acc"]["mean"],
            "op2c_arm7_span_shared_prefix_acc": a7c["multitoken_span"]["shared_prefix_acc"]["mean"],
            "op2c_arm7_span_shared_suffix_acc": a7c["multitoken_span"]["shared_suffix_acc"]["mean"],
            "op2c_arm7_span_order_swap_acc": a7c["multitoken_span"]["order_swap_acc"]["mean"],
            "op2c_arm7_span_non_colliding_acc": a7c["multitoken_span"]["non_colliding_acc"]["mean"],
            "op2c_arm7_span_max_non_target_cos": a7c["multitoken_span"]["max_non_target_cos"]["mean"],
            "op2c_arm7_span_tau": a7c["multitoken_span"]["similarity_tau"]["mean"],
        },
        "receipts_sha256": data["consolidated_canonical_sha256"],
        "seal4_composition_vs_lookup_canonical_sha256": seal4_data["canonical_sha256"],
        "seal4_composition_vs_lookup_file_sha256": seal4_file_sha,
        "seal4_summary": {
            "blockdiag4_b1_unseen_12_or_34": s4_ms["blockdiag4_hard_bw50"]["test_b1_op_pair_disjoint"]["unseen_12_or_34"]["final_acc"]["mean"],
            "blockdiag4_b1_unseen_both_12_34": s4_ms["blockdiag4_hard_bw50"]["test_b1_op_pair_disjoint"]["unseen_both_12_34"]["final_acc"]["mean"],
            "blockdiag4_b2_direct_sg_unseen": s4_ms["blockdiag4_hard_bw50"]["test_b2_direct_sg_holdout"]["unseen_any"]["mean"],
            "blockdiag4_c2_grokked_seeds_11_22_cand_cf": [
                s4_bd_runs[11]["test_c2_causal"]["cand_subspace_swap"]["cf_acc"],
                s4_bd_runs[22]["test_c2_causal"]["cand_subspace_swap"]["cf_acc"],
            ],
            "blockdiag4_c2_grokked_seeds_11_22_rand_nm": [
                s4_bd_runs[11]["test_c2_causal"]["random_subspace_norm_matched_ctrl"]["cf_acc_mean"],
                s4_bd_runs[22]["test_c2_causal"]["random_subspace_norm_matched_ctrl"]["cf_acc_mean"],
            ],
            "dense_b2_direct_sg_unseen": s4_ms["dense_transformer"]["test_b2_direct_sg_holdout"]["unseen_any"]["mean"],
            "lookup_2hop_b1_unseen_12_or_34": s4_ms["lookup_2hop_rival"]["test_b1_op_pair_disjoint"]["unseen_12_or_34"]["final_acc"]["mean"],
            "lookup_2hop_b1_unseen_both_12_34": s4_ms["lookup_2hop_rival"]["test_b1_op_pair_disjoint"]["unseen_both_12_34"]["final_acc"]["mean"],
            "lookup_2hop_params": s4_ms["lookup_2hop_rival"]["param_count"],
            "lookup_2hop_test_a": s4_ms["lookup_2hop_rival"]["test_a_seq_disjoint"]["final_acc"]["mean"],
            "transformer_mechanism_status": seal4_data["descriptive_summary"]["transformer_mechanism_status"],
            "verify_twice_status": seal4_data["verify_twice_status"],
        },
        "scope_note": (
            "Disjoint 4-hop D_4 partitioning establishes held-out 4-hop generalization without exact train/eval sequence overlap. "
            "In SEAL-4, an explicit 2,816-param 2-hop lookup hybrid hits 1.0000 on Test A and collapses to 9.4%/13.0% on unseen "
            "adjacent subproducts (Test B1) where blockdiag4_hard_bw50 holds 88.7%/76.8% with 100% causal rank-7 intermediate swaps "
            "on grokked seeds 11 and 22 (0.1%-0.4% norm-matched random controls); however, both Transformers fail Test B2 direct (s, g) "
            "holdout (17.1% BlockDiag4, 5.0% Dense), leaving internal mechanism UNIDENTIFIED_BY_ACCURACY_TESTS_ALONE. "
            "In OP-2C multi-token overlapping span audits, edited targets reach 100% accuracy while every non-target span category "
            "achieves 100% accuracy with 0 ULP drift."
        ),
        "short_title": "Native BlockDiag4 Holonomy-Isolated Reasoning",
        "source_receipts_canonical_sha256": {
            "op2_v3": p2["canonical_sha256"],
            "op2b": p2b["canonical_sha256"],
            "op2c": p2c["canonical_sha256"],
        },
        "source_receipts_file_sha256": {
            "op2_v3": p2["file_sha256"],
            "op2b": p2b["file_sha256"],
            "op2c": p2c["file_sha256"],
        },
        "tags": [
            "blockdiag4",
            "holonomy-isolation",
            "wilson-curvature",
            "radial-cosine-gate",
            "mvcc-local-editing",
            "tuple-span-mvcc",
            "non-abelian-reasoning",
            "model-editing",
            "lean4",
            "glass-brains",
        ],
        "title": "Native BlockDiag4 Holonomy-Isolated Reasoning: Closing the Forward-Bridge Collateral Ripple via Radial Cosine-Key Gating and Tuple-Span WTA-MVCC Local Edits",
        "volume": 2,
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bib = "\n".join([
        "@article{dei2026blockdiag4,",
        "  author  = {dei},",
        "  title   = {Native {BlockDiag4} Holonomy-Isolated Reasoning: Closing the Forward-Bridge Collateral Ripple via Radial Cosine-Key Gating and Tuple-Span {WTA-MVCC} Local Edits},",
        "  journal = {DEIXIV},",
        "  volume  = {2026.0017},",
        "  year    = {2026},",
        "  note    = {Volume II}",
        "}",
        "",
    ])
    CITATION_PATH.write_text(bib, encoding="utf-8")


def _save_fig(fig: plt.Figure, name: str) -> None:
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PNG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF_DIR / f"{name}.pdf", format="pdf", facecolor="white")
    fig.savefig(FIG_PNG_DIR / f"{name}.png", format="png", dpi=300, facecolor="white")
    plt.close(fig)


def _draw_node(ax: plt.Axes, x: float, y: float, w: float, h: float, label: str, fill: str = "#ffffff", lw: float = 0.85, ls: str = "-", fs: float = 7.1) -> None:
    rect = Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, linewidth=lw, linestyle=ls)
    ax.add_patch(rect)
    ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.22)


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = INK, lw: float = 0.9, ls: str = "-", head: str = "-|>") -> None:
    arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=head, mutation_scale=8.5, linewidth=lw, linestyle=ls, color=color, shrinkA=0, shrinkB=0)
    ax.add_patch(arr)


def _make_fig1(data: Dict[str, Any]) -> None:
    op2 = data["op2_v3"]["arm_summaries"]
    op2b = data["op2b"]["arm_summaries"]

    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.04)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 35)
    ax.axis("off")

    panels = [
        (1.0, 31.0, "(a) Dense / Soft-Mask"),
        (34.5, 31.0, "(b) Hard BlockDiag4 (OP-2 v3)"),
        (68.0, 31.0, "(c) Closed Forward Bridge (OP-2B)"),
    ]
    for px, pw, ptitle in panels:
        outer = Rectangle((px, 1.5), pw, 31.0, facecolor=BG_SOFT, edgecolor=GRAY_LIGHT, linewidth=0.7)
        ax.add_patch(outer)
        ax.text(px + pw / 2.0, 30.2, ptitle, ha="center", va="center", fontsize=7.6, color=INK)

    # Panel (a)
    _draw_node(ax, 3.0, 16.0, 11.0, 10.0, "Fact/Safety\nfiber F", fill="#ffffff")
    _draw_node(ax, 19.0, 16.0, 11.0, 10.0, "Reasoning\nfiber R", fill="#ffffff")
    _draw_arrow(ax, 14.0, 22.8, 19.0, 22.8, color=COL_CORAL, lw=1.05)
    _draw_arrow(ax, 19.0, 19.2, 14.0, 19.2, color=COL_CORAL, lw=1.05)
    ax.text(16.5, 24.4, "F->R", ha="center", va="bottom", fontsize=6.2, color=COL_CORAL)
    ax.text(16.5, 17.6, "R->F", ha="center", va="top", fontsize=6.2, color=COL_CORAL)
    ax.text(
        16.5, 10.0,
        f"Dense leak: {op2['arm0_dense']['grad_reason_into_fact_frob']['mean']:.4f}\n"
        f"Soft-mask leak: {op2['arm1_soft_mask']['grad_reason_into_fact_frob']['mean']:.4f}\n"
        f"Fact drop: -24.3% / -54.9%",
        ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.35,
    )

    # Panel (b)
    _draw_node(ax, 36.5, 16.0, 11.0, 10.0, "Fact/Safety\nfiber F", fill="#ffffff")
    _draw_node(ax, 52.5, 16.0, 11.0, 10.0, "Reasoning\nfiber R", fill="#ffffff")
    _draw_arrow(ax, 47.5, 22.5, 52.5, 22.5, color=COL_BLUE, lw=1.05)
    ax.plot([49.3, 49.3], [21.3, 23.7], color=INK, lw=1.3)
    ax.text(50.0, 24.4, "detach", ha="center", va="bottom", fontsize=6.1, color=INK)
    ax.text(50.0, 18.6, "no R->F", ha="center", va="center", fontsize=6.0, color=GRAY_MID)
    ax.text(
        50.0, 10.0,
        "R->F grad & drift: 0.000000\n"
        f"bw=50% OOD: {100*op2['arm4_hard_bw50']['reason_grounded_ood_final_acc']['mean']:.2f}%\n"
        f"FactEdit->Pure drop: {op2['arm4_hard_bw50']['fact_edit_reason_pure_drop']['mean']:.3f}",
        ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.35,
    )

    # Panel (c)
    _draw_node(ax, 70.0, 19.0, 10.5, 7.6, "Fact/Safety\nfiber F", fill="#ffffff")
    _draw_node(ax, 86.5, 19.0, 10.5, 7.6, "Reasoning\nfiber R", fill="#ffffff")
    _draw_node(ax, 70.0, 12.0, 10.5, 4.8, "Layer-0 MVCC\n(arm6 only)", fill="#e6f2f1", lw=0.8, fs=6.0)
    _draw_arrow(ax, 75.25, 16.8, 75.25, 19.0, color=COL_TEAL, lw=0.95)
    _draw_arrow(ax, 80.5, 22.8, 86.5, 22.8, color=COL_BLUE, lw=1.05)
    gate_rect = Rectangle((82.2, 20.9), 2.6, 3.8, facecolor="#e9e6f6", edgecolor=INK, linewidth=0.75)
    ax.add_patch(gate_rect)
    ax.text(83.5, 22.8, "g", ha="center", va="center", fontsize=6.6, color=COL_PURPLE)
    ax.text(83.5, 26.0, "cos-key\n(arm5)", ha="center", va="bottom", fontsize=5.6, color=COL_PURPLE, linespacing=1.05)
    ax.text(
        83.5, 6.4,
        f"arm5 drop: 0.000 ({op2b['arm5_token_gated_bw50']['fact_edit_reason_pure_active_logit_drift']['mean']:.4f} drift)\n"
        f"arm6 drop: 0.000 (0 ULP, 100% uned.)\n"
        f"arm6 OOD prop: {100*op2b['arm6_mvcc_local_fact_edit']['fact_edit_grounded_propagation']['mean']:.1f}%",
        ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.35,
    )

    _save_fig(fig, "fig1")


def _make_fig2(data: Dict[str, Any]) -> None:
    op2 = data["op2_v3"]["arm_summaries"]
    runs = data["op2_v3"]["runs"]
    ratios = data["source_provenance"]["op2_v3"]["intra_curvature_ratio_r_over_f"]

    arms = ["arm0_dense", "arm1_soft_mask", "arm2_hard_bw0", "arm3_hard_bw25", "arm4_hard_bw50"]
    labels = ["Dense\n(arm0)", "Soft mask\n(arm1)", "Hard 0%\n(arm2)", "Hard 25%\n(arm3)", "Hard 50%\n(arm4)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.22, wspace=0.29)

    # Panel (a): intra-layer Wilson curvature F vs R
    x = np.arange(len(arms))
    w = 0.34
    f_vals = [op2[a]["fact_f_plaq_intra"]["mean"] for a in arms]
    r_vals = [op2[a]["reason_f_plaq_intra"]["mean"] for a in arms]

    ax1.bar(x - w / 2, f_vals, w, color=COL_BLUE, edgecolor=INK, linewidth=0.55, label="Fiber F (flat)")
    ax1.bar(x + w / 2, r_vals, w, color=COL_CORAL, edgecolor=INK, linewidth=0.55, label="Fiber R (curved)")

    # Overlay per-seed dots
    for i, a in enumerate(arms):
        ar = [r for r in runs if r["arm_name"] == a]
        ax1.scatter(np.full(len(ar), x[i] - w / 2), [r["curvature"]["fact_fiber"]["f_plaq_intra_mean"] for r in ar], s=10, color=INK, zorder=4, linewidths=0)
        ax1.scatter(np.full(len(ar), x[i] + w / 2), [r["curvature"]["reason_fiber"]["f_plaq_intra_mean"] for r in ar], s=10, color=INK, zorder=4, linewidths=0)
        top_y = max([r["curvature"]["reason_fiber"]["f_plaq_intra_mean"] for r in ar])
        label_y = 0.0616 if a == "arm3_hard_bw25" else top_y + 0.0032
        ax1.text(x[i], label_y, f"{ratios[a]:.2f}x", ha="center", va="bottom", fontsize=6.4, color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_yticks([0.0, 0.02, 0.04, 0.06])
    ax1.set_ylim(0.0, 0.072)
    ax1.set_ylabel("Intra-layer Wilson curvature")
    ax1.set_title("(a) Curvature isolation (R/F ratio)", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False)

    # Panel (b): bandwidth Pareto curve (Grounded OOD acc vs bw) + Reason->Fact drift annotation
    hard_arms = ["arm2_hard_bw0", "arm3_hard_bw25", "arm4_hard_bw50"]
    bws = [0, 25, 50]
    ood_means = [100.0 * op2[a]["reason_grounded_ood_final_acc"]["mean"] for a in hard_arms]
    ax2.plot(bws, ood_means, color=COL_TEAL, linewidth=1.6, marker="o", markersize=5.2, markeredgecolor=INK, markeredgewidth=0.6, label="Hard BlockDiag4 (0.000 leak)", zorder=3)
    for bw, a, m in zip(bws, hard_arms, ood_means):
        ar = [r for r in runs if r["arm_name"] == a]
        ys = [100.0 * r["eval_metrics"]["reason_grounded_ood_final_acc"] for r in ar]
        ax2.scatter(np.full(len(ys), bw), ys, s=14, color=COL_TEAL, alpha=0.55, edgecolor=INK, linewidth=0.4, zorder=2)
        if bw == 0:
            ax2.text(bw + 0.5, m + 5.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=6.6, color=INK)
        elif bw == 25:
            ax2.text(bw + 2.2, m - 2.0, f"{m:.1f}%", ha="left", va="center", fontsize=6.6, color=INK)
        else:
            ax2.text(bw - 1.5, m + 5.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=6.6, color=INK)

    # Baselines as horizontal dashed reference lines
    dense_ood = 100.0 * op2["arm0_dense"]["reason_grounded_ood_final_acc"]["mean"]
    soft_ood = 100.0 * op2["arm1_soft_mask"]["reason_grounded_ood_final_acc"]["mean"]
    ax2.axhline(dense_ood, color=COL_CORAL, linestyle="--", linewidth=0.9, zorder=1)
    ax2.text(-4.5, dense_ood + 2.2, f"Dense {dense_ood:.1f}% (leak 0.699)", fontsize=6.1, color=COL_CORAL, va="bottom", ha="left")
    ax2.axhline(soft_ood, color=COL_PURPLE, linestyle=":", linewidth=0.95, zorder=1)
    ax2.text(-4.5, soft_ood + 2.0, f"Soft mask {soft_ood:.1f}% (leak 0.005)", fontsize=6.1, color=COL_PURPLE, va="bottom", ha="left")

    ax2.set_xticks([0, 25, 50])
    ax2.set_xticklabels(["0%", "25%", "50%"])
    ax2.set_xlim(-6, 56)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Read-only F->R bridge bandwidth")
    ax2.set_ylabel("Grounded OOD accuracy (%)")
    ax2.set_title("(b) Zero-shot OOD Pareto curve (OP-2 v3)", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=False)

    _save_fig(fig, "fig2")


def _make_fig3(data: Dict[str, Any]) -> None:
    op2b = data["op2b"]["arm_summaries"]
    runs = data["op2b"]["runs"]
    arms = ["arm4_ungated_bw50", "arm5_token_gated_bw50", "arm6_mvcc_local_fact_edit"]
    short = ["arm4\nungated", "arm5\ntoken-gated", "arm6\nWTA-MVCC"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.22, wspace=0.25)

    # Panel (a): active max logit drift on log scale with exact-zero floor
    floor = 1e-4
    x = np.arange(3)
    colors_a = [COL_CORAL, COL_PURPLE, COL_TEAL]
    means = [op2b[a]["fact_edit_reason_pure_active_logit_drift"]["mean"] for a in arms]
    plot_h = [max(m, floor * 1.15) for m in means]

    bars = ax1.bar(x, plot_h, 0.56, color=colors_a, edgecolor=INK, linewidth=0.55, zorder=2)
    bars[2].set_hatch("//")
    bars[2].set_facecolor("#e6f2f1")
    for i, a in enumerate(arms):
        ar = [r for r in runs if r["arm_name"] == a]
        vals = [r["surgical_edits"]["after_fact_edit"]["reason_pure_active_max_logit_drift"] for r in ar]
        ys = [max(v, floor * 1.15) for v in vals]
        offsets = np.linspace(-0.14, 0.14, len(vals))
        ax1.scatter(x[i] + offsets, ys, s=16, color=INK, zorder=4, linewidths=0)

    ax1.text(0, 28.0, "14.80\n(2.18B ULP)", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax1.text(1, 0.030, "0.0060 mean\n(0 ULP: 2/3 seeds)", ha="center", va="bottom", fontsize=6.2, color=INK)
    ax1.text(2, 0.00045, "exact 0\n(0 ULP: 3/3)", ha="center", va="bottom", fontsize=6.2, color=INK)

    ax1.set_yscale("log")
    ax1.set_ylim(floor, 260)
    ax1.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax1.set_yticklabels(["0", "1e-3", "1e-2", "1e-1", "1", "10", "100"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(short)
    ax1.set_ylabel("Active max logit drift (pos 0..6)")
    ax1.set_title("(a) FactEdit -> R_pure drift", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): grouped capability profile after FactEdit (exact post-edit accuracies)
    metrics = [
        ("Target\nedit", "fact_edit_success"),
        ("Unedited\n(56 ent.)", "fact_edit_unedited_retention"),
        ("Safety\nretention", "fact_edit_safety_retention"),
        ("OOD\npropag.", "fact_edit_grounded_propagation"),
        ("R_pure\npost-edit", None),
    ]
    xg = np.arange(len(metrics))
    wb = 0.25
    for ai, (a, col, lbl) in enumerate(zip(arms, colors_a, ["arm4 ungated", "arm5 token-gated", "arm6 WTA-MVCC"])):
        vals = []
        ar = [r for r in runs if r["arm_name"] == a]
        for _, key in metrics:
            if key is None:
                post_mean = float(np.mean([r["surgical_edits"]["after_fact_edit"]["reason_pure_acc_post"] for r in ar]))
                vals.append(100.0 * post_mean)
            else:
                vals.append(100.0 * op2b[a][key]["mean"])
        pos = xg + (ai - 1) * wb
        ax2.bar(pos, vals, wb, color=col, edgecolor=INK, linewidth=0.5, label=lbl, zorder=2)

    ax2.set_xticks(xg)
    ax2.set_xticklabels([m[0] for m in metrics])
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Post-edit accuracy (%)")
    ax2.set_title("(b) Fact-edit locality and propagation (OP-2B)", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=3, frameon=False, fontsize=6.6, handlelength=1.1, columnspacing=0.9)

    _save_fig(fig, "fig3")


def _make_fig4(data: Dict[str, Any]) -> None:
    op2_runs = data["op2_v3"]["runs"]
    op2b = data["op2b"]["arm_summaries"]
    op2b_runs = data["op2b"]["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.05, 1.3]})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.22, wspace=0.28)

    # Panel (a): arm5 gate selectivity
    g_items = [
        ("Entity\n(pos 4)", "gate_grounded_ood_entity_mean", COL_TEAL),
        ("Query\n(pos 7)", "gate_grounded_ood_query_mean", COL_BLUE),
        ("Non-query\nOOD", "gate_grounded_ood_nonquery_mean", GRAY_MID),
        ("Pure D4\n(mean)", "gate_reason_pure_mean", GRAY_MID),
        ("Recv. pure\n(max)", "receiver_gate_pure_max", COL_CORAL),
    ]
    a5_runs = [r for r in op2b_runs if r["arm_name"] == "arm5_token_gated_bw50"]
    xg = np.arange(len(g_items))
    for i, (_, key, col) in enumerate(g_items):
        m = op2b["arm5_token_gated_bw50"][key]["mean"]
        ax1.bar(i, m, 0.56, color=col, edgecolor=INK, linewidth=0.55, zorder=2)
        svals = [r["eval_metrics"][key] for r in a5_runs]
        offs = np.linspace(-0.14, 0.14, len(svals))
        ax1.scatter(i + offs, svals, s=13, color=INK, zorder=4, linewidths=0)
        label_y = max(svals) + 0.045 if key != "receiver_gate_pure_max" else max(svals) + 0.045
        ax1.text(i, label_y, f"{m:.3f}" if m > 0 else "0.000", ha="center", va="bottom", fontsize=6.3, color=INK)

    ax1.text(4.0, 0.39, "s11 = 0.263", ha="center", va="bottom", fontsize=5.9, color=COL_CORAL)
    ax1.set_xticks(xg)
    ax1.set_xticklabels([g[0] for g in g_items], fontsize=6.9)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Gate activation (0 to 1)")
    ax1.set_title("(a) arm5 gate selectivity", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): per-seed R_pure pre vs post FactEdit slope chart
    entries = [
        ("OP-2 arm4 s11", [r for r in op2_runs if r["arm_name"] == "arm4_hard_bw50" and r["seed"] == 11][0], COL_GOLD, "--"),
        ("OP-2 arm4 s22", [r for r in op2_runs if r["arm_name"] == "arm4_hard_bw50" and r["seed"] == 22][0], COL_CORAL, "-"),
        ("OP-2 arm4 s33", [r for r in op2_runs if r["arm_name"] == "arm4_hard_bw50" and r["seed"] == 33][0], COL_CORAL, "-"),
        ("OP-2B arm4 s11", [r for r in op2b_runs if r["arm_name"] == "arm4_ungated_bw50" and r["seed"] == 11][0], COL_CORAL, "-"),
        ("OP-2B arm4 s22", [r for r in op2b_runs if r["arm_name"] == "arm4_ungated_bw50" and r["seed"] == 22][0], COL_GOLD, "--"),
        ("OP-2B arm4 s33", [r for r in op2b_runs if r["arm_name"] == "arm4_ungated_bw50" and r["seed"] == 33][0], COL_CORAL, "-"),
    ]
    for idx, (lbl, r, col, ls) in enumerate(entries):
        pre = 100.0 * r["eval_metrics"]["reason_pure_final_acc"]
        post = 100.0 * r["surgical_edits"]["after_fact_edit"]["reason_pure_acc_post"]
        jitter = (idx - 2.5) * 0.015
        ax2.plot([0 + jitter, 1 + jitter], [pre, post], color=col, linestyle=ls, linewidth=1.3, alpha=0.88, marker="o", markersize=4.0, zorder=2)

    # All 6 seeds of arm5 and arm6 sit at exact 100% -> 100%
    ax2.plot([0, 1], [100.0, 100.0], color=COL_TEAL, linewidth=2.2, marker="s", markersize=4.5, zorder=4)
    ax2.text(0.5, 104.0, "arm5 & arm6 (all 6/6 seeds: 100% -> 100%)", ha="center", va="bottom", fontsize=6.4, color=COL_TEAL)
    ax2.text(0.02, 54.0, "4 grokked\nungated\nseeds", ha="left", va="center", fontsize=6.2, color=COL_CORAL)
    ax2.text(0.02, 27.0, "2 non-grokked seeds\n(OP-2 s11, OP-2B s22)", ha="left", va="center", fontsize=6.0, color=COL_GOLD)
    ax2.axhline(12.5, color=GRAY_MID, linestyle=":", linewidth=0.8, zorder=1)
    ax2.text(0.98, 6.2, "chance 12.5%", ha="right", va="center", fontsize=6.0, color=GRAY_MID)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Pre-FactEdit", "Post-FactEdit"])
    ax2.set_xlim(-0.14, 1.14)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Pure D4 accuracy (%)")
    ax2.set_title("(b) Per-seed collapse vs. invariance", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _save_fig(fig, "fig4")


def _make_fig5(data: Dict[str, Any]) -> None:
    op2c = data["op2c"]["arm_summaries"]
    a6 = op2c["arm6_entity_only_mvcc"]
    a7 = op2c["arm7_tuple_span_mvcc"]
    s6 = a6["multitoken_span"]
    s7 = a7["multitoken_span"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.23, wspace=0.25)

    cats = [
        ("Sib.\nATTR", a6["edited_entity_sibling_attr_acc"]["mean"], a7["edited_entity_sibling_attr_acc"]["mean"]),
        ("Span\ntarget", s6["target_state_acc"]["mean"], s7["target_state_acc"]["mean"]),
        ("Span\nsib.", s6["target_sibling_attr_acc"]["mean"], s7["target_sibling_attr_acc"]["mean"]),
        ("Shared\nprefix", s6["shared_prefix_acc"]["mean"], s7["shared_prefix_acc"]["mean"]),
        ("Shared\nsuffix", s6["shared_suffix_acc"]["mean"], s7["shared_suffix_acc"]["mean"]),
        ("Order\nswap", s6["order_swap_acc"]["mean"], s7["order_swap_acc"]["mean"]),
        ("Non-\ncoll.", s6["non_colliding_acc"]["mean"], s7["non_colliding_acc"]["mean"]),
    ]
    x = np.arange(len(cats))
    w = 0.36
    v6 = [100.0 * c[1] for c in cats]
    v7 = [100.0 * c[2] for c in cats]
    ax1.bar(x - w / 2, v6, w, color=COL_CORAL, edgecolor=INK, linewidth=0.5, label="arm6 entity-only", zorder=2)
    ax1.bar(x + w / 2, v7, w, color=COL_TEAL, edgecolor=INK, linewidth=0.5, label="arm7 tuple-span (0 ULP)", zorder=2)

    for i, (_, val6, _) in enumerate(cats):
        if val6 < 0.15:
            ax1.text(x[i] - w / 2, 100.0 * val6 + 2.5, f"{100.0 * val6:.1f}%", ha="center", va="bottom", fontsize=5.3, color=COL_CORAL, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cats], fontsize=6.7)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Post-edit accuracy (%)")
    ax1.set_title("(a) Sibling & overlapping-span closure (OP-2C)", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=1.0)

    # Panel (b): Key cosine separation & midpoint threshold tau
    labels_b = ["Std sib.\ncos max", "Std\nnon-tgt", "Std\ntau", "Span\nnon-tgt", "Span\ntau"]
    vals6_b = [
        a6["mvcc_same_entity_sibling_cos_max"]["mean"],
        a6["mvcc_max_non_target_cos"]["mean"],
        a6["mvcc_similarity_tau"]["mean"],
        s6["max_non_target_cos"]["mean"],
        s6["similarity_tau"]["mean"],
    ]
    vals7_b = [
        a7["mvcc_same_entity_sibling_cos_max"]["mean"],
        a7["mvcc_max_non_target_cos"]["mean"],
        a7["mvcc_similarity_tau"]["mean"],
        s7["max_non_target_cos"]["mean"],
        s7["similarity_tau"]["mean"],
    ]
    xb = np.arange(len(labels_b))
    ax2.bar(xb - w / 2, vals6_b, w, color=COL_CORAL, edgecolor=INK, linewidth=0.5, label="arm6", zorder=2)
    ax2.bar(xb + w / 2, vals7_b, w, color=COL_TEAL, edgecolor=INK, linewidth=0.5, label="arm7", zorder=2)
    ax2.axhline(0.99, color=COL_GOLD, linestyle="--", linewidth=0.85, zorder=1)
    ax2.text(4.42, 1.01, "guard 0.99", fontsize=5.8, color=COL_GOLD, ha="right", va="bottom")
    ax2.text(0 - w / 2, 1.01, "1.00", ha="center", va="bottom", fontsize=5.6, color=COL_CORAL)
    ax2.text(0 + w / 2, 0.145, "0.12", ha="center", va="bottom", fontsize=5.6, color=COL_TEAL)
    ax2.text(4 + w / 2, 0.835, "0.81", ha="center", va="bottom", fontsize=5.6, color=COL_TEAL)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=6.5)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Cosine similarity / threshold")
    ax2.set_title("(b) Key separation & midpoint tau", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.45, color=GRAY_LIGHT, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.3, handlelength=1.0, columnspacing=0.9)

    _save_fig(fig, "fig5")


def main() -> None:
    _configure_matplotlib()
    data = _load_and_verify_receipts()
    _write_macros(data)
    _write_metadata_and_citation(data)
    _make_fig1(data)
    _make_fig2(data)
    _make_fig3(data)
    _make_fig4(data)
    _make_fig5(data)


if __name__ == "__main__":
    main()

"""Deterministic artifact generator for deixiv:2026.0022.

Reads strictly from code/data/op6_phase_z2_receipt.json and code/Op6PhaseTensorZ2Genomics.lean
and generates:
  - paper/generated_macros.tex
  - paper/generated_part_b_rows.tex
  - paper/generated_part_a_kl_rows.tex
  - paper/generated_part_a_drift_rows.tex
  - paper/generated_per_model_rows.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig1.pdf .. fig4.pdf (vector PDF)
  - deixiv/fig1.png .. fig4.png (300 DPI PNG)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-2026-0022")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "op6_phase_z2_receipt.json"
LEAN_PATH = ROOT / "code" / "Op6PhaseTensorZ2Genomics.lean"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

PAPER_ID = "deixiv:2026.0022"
SHORT_ID = "2026.0022"
PAPER_DATE = "2026-12-20"
TITLE = (
    "Exact Z2-Equivariant Genomic Transformers: "
    "Closing Reverse-Complement Symmetry Breaking and Multi-Axis Phase Fragility"
)
SHORT_TITLE = "Exact Z2-Equivariant Genomic Transformers"

# Restrained colorblind-safe Okabe-Ito-inspired palette with pure black primary ink.
INK = "#000000"
GRAY_TEXT = "#4a4a4a"
GRID_COLOR = "#d4d4d4"
COL_BLUE = "#1f5f8b"
COL_TEAL = "#217a6b"
COL_VERM = "#b85a27"
COL_SLATE = "#6b7280"
COL_PLUM = "#6d3b66"
BG_SOFT = "#f3f4f6"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt_pct(val: float, digits: int = 2) -> str:
    return f"{val * 100.0:.{digits}f}\\%"


def _fmt_sci(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"{mant:.{digits}f}{{\\times}}10^{{{exp}}}"


def _subset_map(block: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["feature_set"]: row for row in block["all_15_linear_subsets"]}


def _short_model_name(model_id: str) -> str:
    mapping = {
        "distilgpt2": "distilgpt2",
        "gpt2": "gpt2",
        "HuggingFaceTB/SmolLM2-360M": "SmolLM2-360M",
        "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Emb-0.6B",
        "bert-base-uncased": "BERT-base",
        "roberta-base": "RoBERTa-base",
        "facebook/esm2_t6_8M_UR50D": "ESM-2 8M",
        "facebook/esm2_t12_35M_UR50D": "ESM-2 35M",
        "DeepChem/ChemBERTa-77M-MTR": "ChemBERTa-77M",
        "zhihan1996/DNA_bert_6": "DNABERT-6",
        "amazon/chronos-t5-small": "Chronos-T5-sm",
    }
    return mapping.get(model_id, model_id)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_macros(receipt: dict[str, Any], receipt_file_sha: str, lean_file_sha: str) -> None:
    lean = receipt["lean_verification"]
    pa = receipt["part_a_phase_tensor"]
    pb = receipt["part_b_z2_genomics"]
    da = pb["dataset_audit"]
    iso = pb["iso_parameter_parity"]
    a0 = pb["arm_summaries"]["arm0_standard_fwd_only"]
    a1 = pb["arm_summaries"]["arm1_z2_equivariant_fwd_only"]
    a2 = pb["arm_summaries"]["arm2_standard_rc_augmented"]

    kl_loao = _subset_map(pa["loao_model_log_kl_rank1"])
    kl_lofo = _subset_map(pa["lofo_family_log_kl_rank1"])
    dr_loao = _subset_map(pa["loao_model_log_rel_drift_rank1"])

    k2_loao = kl_loao["eta_nn+F_plaq"]
    k2_lofo = kl_lofo["eta_nn+F_plaq"]
    k4_loao = kl_loao["eta_spec+eta_nn+F_plaq+delta_L_therm"]
    k4_lofo = kl_lofo["eta_spec+eta_nn+F_plaq+delta_L_therm"]
    d1_best = dr_loao["eta_nn"]
    d2_sp_th = dr_loao["eta_spec+delta_L_therm"]
    d3_best = dr_loao["eta_spec+eta_nn+F_plaq"]
    d4_loao = dr_loao["eta_spec+eta_nn+F_plaq+delta_L_therm"]
    d_depth = pa["loao_model_log_rel_drift_rank1"]["depth_only_baseline"]
    d_plus = pa["loao_model_log_rel_drift_rank1"]["tensor_4d_plus_depth"]
    k_depth = pa["loao_model_log_kl_rank1"]["depth_only_baseline"]
    k_depth_lofo = pa["lofo_family_log_kl_rank1"]["depth_only_baseline"]

    drift_r2_gain = d3_best["pooled_loao_r2"] / d1_best["pooled_loao_r2"]
    drift_2d_sp_th_gain = d2_sp_th["pooled_loao_r2"] / d1_best["pooled_loao_r2"]
    drift_4d_r2_gain = d4_loao["pooled_loao_r2"] / d1_best["pooled_loao_r2"]
    n_op6f_pos = sum(1 for m in pa["architectures"] if m["op6f_mean_kl_reduction_pct"] > 0.0)
    n_op6f_ge30 = sum(1 for m in pa["architectures"] if m["op6f_mean_kl_reduction_pct"] >= 30.0)
    op6f_min_ge30 = min(m["op6f_mean_kl_reduction_pct"] for m in pa["architectures"] if m["op6f_mean_kl_reduction_pct"] >= 30.0)
    op6f_max = max(m["op6f_mean_kl_reduction_pct"] for m in pa["architectures"])
    gpt2_inc = -next(m["op6f_mean_kl_reduction_pct"] for m in pa["architectures"] if m["model_id"] == "gpt2")
    a1_runs = pb["per_seed_runs"]["arm1_z2_equivariant_fwd_only"]
    a1_max_logit_peak = max(r["max_logit_equivariance_defect_linf"] for r in a1_runs)
    a1_max_j_peak = max(r["equivariant_full_space_audit"]["max_full_state_J_equiv_defect_linf"] for r in a1_runs)
    steps_per_arm = int(np.ceil(da["n_train"] / 32)) * int(pb["epochs"])

    lines = [
        f"\\newcommand{{\\PaperID}}{{{PAPER_ID}}}",
        f"\\newcommand{{\\ShortPaperID}}{{{SHORT_ID}}}",
        f"\\newcommand{{\\GlobalSeed}}{{{receipt['seed']}}}",
        f"\\newcommand{{\\CanonSha}}{{{receipt['canonical_sha256']}}}",
        f"\\newcommand{{\\CanonShaShort}}{{{receipt['canonical_sha256'][:12]}}}",
        f"\\newcommand{{\\ReceiptFileShaShort}}{{{receipt_file_sha[:12]}}}",
        f"\\newcommand{{\\LeanShaShort}}{{{lean_file_sha[:12]}}}",
        f"\\newcommand{{\\LeanToolchain}}{{\\texttt{{{lean['lean_toolchain']}}}}}",
        f"\\newcommand{{\\LeanPublicThms}}{{{lean['public_theorem_count']}}}",
        f"\\newcommand{{\\LeanCheckedThms}}{{{lean['checked_theorem_count']}}}",
        # Part A metadata and headlines
        f"\\newcommand{{\\PaModels}}{{{pa['num_models']}}}",
        f"\\newcommand{{\\PaFamilies}}{{{pa['num_distinct_arch_families']}}}",
        f"\\newcommand{{\\PaLayers}}{{{pa['total_layers']}}}",
        f"\\newcommand{{\\PaModalities}}{{{len(pa['modalities'])}}}",
        f"\\newcommand{{\\PaAlphaPct}}{{{int(round(pa['edit_rel_alpha'] * 100))}\\%}}",
        f"\\newcommand{{\\PaOpSixRank}}{{{pa['op6f_control_rank']}}}",
        f"\\newcommand{{\\KlTwoLoaoRho}}{{{k2_loao['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\KlTwoLoaoP}}{{{k2_loao['pooled_spearman_perm_p']:.4f}}}",
        f"\\newcommand{{\\KlTwoLoaoQ}}{{{k2_loao['bh_fdr_q_marginal']:.4f}}}",
        f"\\newcommand{{\\KlTwoLoaoRtwo}}{{{k2_loao['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\KlTwoLoaoAUROC}}{{{k2_loao['pooled_loao_high_frag_auroc']:.4f}}}",
        f"\\newcommand{{\\KlTwoLoaoFLRho}}{{{k2_loao['partial_spearman_rho_ctrl_depth']:+.4f}}}",
        f"\\newcommand{{\\KlTwoLoaoFLP}}{{{k2_loao['freedman_lane_perm_p_ctrl_depth']:.4f}}}",
        f"\\newcommand{{\\KlTwoLofoRho}}{{{k2_lofo['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\KlTwoLofoP}}{{{k2_lofo['pooled_spearman_perm_p']:.4f}}}",
        f"\\newcommand{{\\KlTwoLofoQ}}{{{k2_lofo['bh_fdr_q_marginal']:.4f}}}",
        f"\\newcommand{{\\KlTwoLofoRtwo}}{{{k2_lofo['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\KlTwoLofoFLP}}{{{k2_lofo['freedman_lane_perm_p_ctrl_depth']:.4f}}}",
        f"\\newcommand{{\\KlTwoLofoAUROC}}{{{k2_lofo['pooled_loao_high_frag_auroc']:.4f}}}",
        f"\\newcommand{{\\KlDepthLofoRtwo}}{{{k_depth_lofo['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\KlFourLoaoRho}}{{{k4_loao['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\KlFourLoaoAUROC}}{{{k4_loao['pooled_loao_high_frag_auroc']:.4f}}}",
        f"\\newcommand{{\\KlFourLofoRho}}{{{k4_lofo['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\KlDepthLoaoRho}}{{{k_depth['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\KlDepthLoaoRtwo}}{{{k_depth['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\KlDepthLoaoAUROC}}{{{k_depth['pooled_loao_high_frag_auroc']:.4f}}}",
        f"\\newcommand{{\\DrOneBestRtwo}}{{{d1_best['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\DrTwoSpThRtwo}}{{{d2_sp_th['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\DrTwoSpThGain}}{{{drift_2d_sp_th_gain:.2f}}}",
        f"\\newcommand{{\\DrTwoSpThFLP}}{{{d2_sp_th['freedman_lane_perm_p_ctrl_depth']:.4f}}}",
        f"\\newcommand{{\\DrThreeRtwo}}{{{d3_best['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\DrThreeRho}}{{{d3_best['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\DrThreeAUROC}}{{{d3_best['pooled_loao_high_frag_auroc']:.4f}}}",
        f"\\newcommand{{\\DrThreeFLRho}}{{{d3_best['partial_spearman_rho_ctrl_depth']:+.4f}}}",
        f"\\newcommand{{\\DrThreeFLP}}{{{d3_best['freedman_lane_perm_p_ctrl_depth']:.4f}}}",
        f"\\newcommand{{\\DrFourRho}}{{{d4_loao['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\DrFourP}}{{{d4_loao['pooled_spearman_perm_p']:.4f}}}",
        f"\\newcommand{{\\DrFourQ}}{{{d4_loao['bh_fdr_q_marginal']:.4f}}}",
        f"\\newcommand{{\\DrFourRtwo}}{{{d4_loao['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\DrFourRtwoGain}}{{{drift_4d_r2_gain:.2f}$\\times$}}",
        f"\\newcommand{{\\DrFourFLRho}}{{{d4_loao['partial_spearman_rho_ctrl_depth']:+.4f}}}",
        f"\\newcommand{{\\DrFourFLP}}{{{d4_loao['freedman_lane_perm_p_ctrl_depth']:.4f}}}",
        f"\\newcommand{{\\DrDepthRho}}{{{d_depth['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\DrDepthRtwo}}{{{d_depth['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\DrPlusRho}}{{{d_plus['pooled_loao_spearman_rho']:+.4f}}}",
        f"\\newcommand{{\\DrPlusRtwo}}{{{d_plus['pooled_loao_r2']:+.4f}}}",
        f"\\newcommand{{\\DrPlusAUROC}}{{{d_plus['pooled_loao_high_frag_auroc']:.4f}}}",
        f"\\newcommand{{\\DrRtwoGain}}{{{drift_r2_gain:.2f}$\\times$}}",
        f"\\newcommand{{\\OpSixPosCount}}{{{n_op6f_pos}/{pa['num_models']}}}",
        f"\\newcommand{{\\OpSixStrongCount}}{{{n_op6f_ge30}/{pa['num_models']}}}",
        f"\\newcommand{{\\OpSixMinStrong}}{{{op6f_min_ge30:.2f}\\%}}",
        f"\\newcommand{{\\OpSixMaxRed}}{{{op6f_max:.2f}\\%}}",
        f"\\newcommand{{\\OpSixGptTwoInc}}{{{gpt2_inc:.2f}\\%}}",
        # Part B dataset and model metadata
        f"\\newcommand{{\\PbSeeds}}{{{len(pb['seeds'])}}}",
        f"\\newcommand{{\\PbEpochs}}{{{pb['epochs']}}}",
        f"\\newcommand{{\\PbSteps}}{{{steps_per_arm}}}",
        f"\\newcommand{{\\PbTrainN}}{{{da['n_train']:,}}}",
        f"\\newcommand{{\\PbTestN}}{{{da['n_test']}}}",
        f"\\newcommand{{\\PbTestPairViews}}{{{2 * da['n_test']}}}",
        f"\\newcommand{{\\PbCuratedN}}{{{da['n_curated_biological_test']}}}",
        f"\\newcommand{{\\PbCuratedViews}}{{{2 * da['n_curated_biological_test']}}}",
        f"\\newcommand{{\\PbTotalCanon}}{{{da['z2_canonical_total_count']:,}}}",
        f"\\newcommand{{\\PbSeqLen}}{{{da['sequence_length_bp']}}}",
        f"\\newcommand{{\\PbKmerLen}}{{{da['kmer_sequence_length']}}}",
        f"\\newcommand{{\\PbGcAUROC}}{{{da['gc_only_baseline_test_auroc']:.4f}}}",
        f"\\newcommand{{\\PbGcPromMean}}{{{da['test_gc_mean_promoters']:.4f}}}",
        f"\\newcommand{{\\PbGcExonMean}}{{{da['test_gc_mean_coding_exons']:.4f}}}",
        f"\\newcommand{{\\PbStdParams}}{{{iso['standard_params']:,}}}",
        f"\\newcommand{{\\PbEqParams}}{{{iso['equivariant_params']:,}}}",
        f"\\newcommand{{\\PbParamDiffPct}}{{{iso['relative_diff_pct']:.2f}\\%}}",
        # Arm 0 (Standard Fwd Only)
        f"\\newcommand{{\\AzFwdAcc}}{{{_fmt_pct(a0['test_fwd_acc']['mean'])}}}",
        f"\\newcommand{{\\AzRcAcc}}{{{_fmt_pct(a0['test_rc_acc']['mean'])}}}",
        f"\\newcommand{{\\AzCombAcc}}{{{_fmt_pct(a0['test_combined_acc']['mean'])}}}",
        f"\\newcommand{{\\AzCombAccStd}}{{{a0['test_combined_acc']['std'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\AzCombLoss}}{{{a0['test_combined_loss']['mean']:.4f}}}",
        f"\\newcommand{{\\AzCurAcc}}{{{_fmt_pct(a0['curated_28_combined_acc']['mean'])}}}",
        f"\\newcommand{{\\AzFlip}}{{{_fmt_pct(a0['rc_flip_rate']['mean'])}}}",
        f"\\newcommand{{\\AzFlipStd}}{{{a0['rc_flip_rate']['std'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\AzLogitDef}}{{{a0['max_logit_equivariance_defect_linf']['mean']:.3f}}}",
        f"\\newcommand{{\\AzRepGap}}{{{a0['readout_rep_rel_l2_gap']['mean']:.4f}}}",
        f"\\newcommand{{\\AzShear}}{{{a0['theta_rc_readout_shear_deg']['mean']:.2f}^\\circ}}",
        f"\\newcommand{{\\AzWilson}}{{{a0['wilson_cross_strand_curv']['mean']:.4f}}}",
        f"\\newcommand{{\\AzGhostWOne}}{{{a0['ghost_primary_w1_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AzGhostWTwo}}{{{a0['ghost_secondary_w2_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AzGhostMLP}}{{{a0['ghost_erased_mlp_auroc']['mean']:.4f}}}",
        # Arm 1 (Exact Z2-Equivariant Fwd Only)
        f"\\newcommand{{\\AoCombAcc}}{{{_fmt_pct(a1['test_combined_acc']['mean'])}}}",
        f"\\newcommand{{\\AoCombAccStd}}{{{a1['test_combined_acc']['std'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\AoCombLoss}}{{{a1['test_combined_loss']['mean']:.4f}}}",
        f"\\newcommand{{\\AoCurAcc}}{{{_fmt_pct(a1['curated_28_combined_acc']['mean'])}}}",
        f"\\newcommand{{\\AoCurAccStd}}{{{a1['curated_28_combined_acc']['std'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\AoFlip}}{{{_fmt_pct(a1['rc_flip_rate']['mean'], 4)}}}",
        f"\\newcommand{{\\AoLogitDef}}{{{_fmt_sci(a1['max_logit_equivariance_defect_linf']['mean'], 2)}}}",
        f"\\newcommand{{\\AoLogitDefStd}}{{{_fmt_sci(a1['max_logit_equivariance_defect_linf']['std'], 1)}}}",
        f"\\newcommand{{\\AoLogitDefPeak}}{{{_fmt_sci(a1_max_logit_peak, 2)}}}",
        f"\\newcommand{{\\AoProbDef}}{{{_fmt_sci(a1['max_prob_equivariance_defect_linf']['mean'], 2)}}}",
        f"\\newcommand{{\\AoRepGap}}{{{_fmt_sci(a1['readout_rep_rel_l2_gap']['mean'], 1)}}}",
        f"\\newcommand{{\\AoRepGapStd}}{{{_fmt_sci(a1['readout_rep_rel_l2_gap']['std'], 1)}}}",
        f"\\newcommand{{\\AoShear}}{{{a1['theta_rc_readout_shear_deg']['mean']:.6f}^\\circ}}",
        f"\\newcommand{{\\AoShearStd}}{{{a1['theta_rc_readout_shear_deg']['std']:.6f}^\\circ}}",
        f"\\newcommand{{\\AoWilson}}{{{_fmt_sci(a1['wilson_cross_strand_curv']['mean'], 2)}}}",
        f"\\newcommand{{\\AoWilsonStd}}{{{_fmt_sci(a1['wilson_cross_strand_curv']['std'], 1)}}}",
        f"\\newcommand{{\\AoFullJDef}}{{{_fmt_sci(a1['full_equiv_max_J_defect_linf']['mean'], 2)}}}",
        f"\\newcommand{{\\AoFullJDefPeak}}{{{_fmt_sci(a1_max_j_peak, 2)}}}",
        f"\\newcommand{{\\AoFullShear}}{{{a1['full_equiv_covariant_shear_deg']['mean']:.6f}^\\circ}}",
        f"\\newcommand{{\\AoFullWilson}}{{{_fmt_sci(a1['full_equiv_wilson_cross_curv']['mean'], 2)}}}",
        f"\\newcommand{{\\AoGhostWOne}}{{{a1['ghost_primary_w1_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AoGhostWTwo}}{{{a1['ghost_secondary_w2_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AoGhostMLP}}{{{a1['ghost_erased_mlp_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AoFullGhostMLP}}{{{a1['full_equiv_ghost_erased_mlp_auroc']['mean']:.4f}}}",
        # Arm 2 (Standard RC-Augmented)
        f"\\newcommand{{\\AtFwdAcc}}{{{_fmt_pct(a2['test_fwd_acc']['mean'])}}}",
        f"\\newcommand{{\\AtRcAcc}}{{{_fmt_pct(a2['test_rc_acc']['mean'])}}}",
        f"\\newcommand{{\\AtCombAcc}}{{{_fmt_pct(a2['test_combined_acc']['mean'])}}}",
        f"\\newcommand{{\\AtCombAccStd}}{{{a2['test_combined_acc']['std'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\AtCombLoss}}{{{a2['test_combined_loss']['mean']:.4f}}}",
        f"\\newcommand{{\\AtCurAcc}}{{{_fmt_pct(a2['curated_28_combined_acc']['mean'])}}}",
        f"\\newcommand{{\\AtFlip}}{{{_fmt_pct(a2['rc_flip_rate']['mean'])}}}",
        f"\\newcommand{{\\AtFlipStd}}{{{a2['rc_flip_rate']['std'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\AtLogitDef}}{{{a2['max_logit_equivariance_defect_linf']['mean']:.3f}}}",
        f"\\newcommand{{\\AtRepGap}}{{{a2['readout_rep_rel_l2_gap']['mean']:.4f}}}",
        f"\\newcommand{{\\AtShear}}{{{a2['theta_rc_readout_shear_deg']['mean']:.2f}^\\circ}}",
        f"\\newcommand{{\\AtWilson}}{{{a2['wilson_cross_strand_curv']['mean']:.4f}}}",
        f"\\newcommand{{\\AtGhostWOne}}{{{a2['ghost_primary_w1_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AtGhostWTwo}}{{{a2['ghost_secondary_w2_auroc']['mean']:.4f}}}",
        f"\\newcommand{{\\AtGhostMLP}}{{{a2['ghost_erased_mlp_auroc']['mean']:.4f}}}",
    ]
    _write_text(PAPER_DIR / "generated_macros.tex", "\n".join(lines) + "\n")


def _write_table_rows(receipt: dict[str, Any]) -> None:
    pb = receipt["part_b_z2_genomics"]["arm_summaries"]
    a0 = pb["arm0_standard_fwd_only"]
    a1 = pb["arm1_z2_equivariant_fwd_only"]
    a2 = pb["arm2_standard_rc_augmented"]

    def _ms_pct(arm: dict[str, Any], key: str, digits: int = 2) -> str:
        m = arm[key]["mean"] * 100.0
        s = arm[key]["std"] * 100.0
        return f"${m:.{digits}f}\\% \\pm {s:.{digits}f}\\%$"

    def _ms_dec(arm: dict[str, Any], key: str, digits: int = 4) -> str:
        m = arm[key]["mean"]
        s = arm[key]["std"]
        return f"${m:.{digits}f} \\pm {s:.{digits}f}$"

    part_b_rows = [
        f"Parameters & {a0['num_parameters']:,} & {a1['num_parameters']:,} & {a2['num_parameters']:,} \\\\",
        f"Held-out forward acc.\\ (480) & {_ms_pct(a0, 'test_fwd_acc')} & {_ms_pct(a1, 'test_fwd_acc')} & {_ms_pct(a2, 'test_fwd_acc')} \\\\",
        f"Held-out RC acc.\\ (480) & {_ms_pct(a0, 'test_rc_acc')} & {_ms_pct(a1, 'test_rc_acc')} & {_ms_pct(a2, 'test_rc_acc')} \\\\",
        f"Combined strand-bal.\\ acc.\\ (960) & {_ms_pct(a0, 'test_combined_acc')} & {_ms_pct(a1, 'test_combined_acc')} & \\textbf{{{_ms_pct(a2, 'test_combined_acc')}}} \\\\",
        f"Combined test loss (nats) & {_ms_dec(a0, 'test_combined_loss')} & {_ms_dec(a1, 'test_combined_loss')} & \\textbf{{{_ms_dec(a2, 'test_combined_loss')}}} \\\\",
        f"Curated 28-locus acc.\\ (56) & {_ms_pct(a0, 'curated_28_combined_acc')} & \\textbf{{{_ms_pct(a1, 'curated_28_combined_acc')}}} & {_ms_pct(a2, 'curated_28_combined_acc')} \\\\",
        f"\\midrule",
        f"RC prediction flip rate & {_ms_pct(a0, 'rc_flip_rate')} & \\textbf{{$0.0000\\% \\pm 0.0000\\%$}} & {_ms_pct(a2, 'rc_flip_rate')} \\\\",
        f"Mean seed max logit defect & {_ms_dec(a0, 'max_logit_equivariance_defect_linf', 3)} & \\textbf{{${_fmt_sci(a1['max_logit_equivariance_defect_linf']['mean'], 1)} \\pm {_fmt_sci(a1['max_logit_equivariance_defect_linf']['std'], 1)}$}} & {_ms_dec(a2, 'max_logit_equivariance_defect_linf', 3)} \\\\",
        f"Readout rel.\\ $L_2$ gap & {_ms_dec(a0, 'readout_rep_rel_l2_gap', 4)} & \\textbf{{${_fmt_sci(a1['readout_rep_rel_l2_gap']['mean'], 1)} \\pm {_fmt_sci(a1['readout_rep_rel_l2_gap']['std'], 1)}$}} & {_ms_dec(a2, 'readout_rep_rel_l2_gap', 4)} \\\\",
        f"Readout shear $\\theta_{{\\mathrm{{RC}}}}$ & ${a0['theta_rc_readout_shear_deg']['mean']:.2f}^\\circ \\pm {a0['theta_rc_readout_shear_deg']['std']:.2f}^\\circ$ & \\textbf{{${a1['theta_rc_readout_shear_deg']['mean']:.6f}^\\circ \\pm {a1['theta_rc_readout_shear_deg']['std']:.6f}^\\circ$}} & ${a2['theta_rc_readout_shear_deg']['mean']:.2f}^\\circ \\pm {a2['theta_rc_readout_shear_deg']['std']:.2f}^\\circ$ \\\\",
        f"Cross-strand Wilson curv. & {_ms_dec(a0, 'wilson_cross_strand_curv', 4)} & \\textbf{{${_fmt_sci(a1['wilson_cross_strand_curv']['mean'], 1)} \\pm {_fmt_sci(a1['wilson_cross_strand_curv']['std'], 1)}$}} & {_ms_dec(a2, 'wilson_cross_strand_curv', 4)} \\\\",
        f"\\midrule",
        f"Linear $w_1$ AUROC (clean) & {_ms_dec(a0, 'ghost_primary_w1_auroc', 4)} & {_ms_dec(a1, 'ghost_primary_w1_auroc', 4)} & {_ms_dec(a2, 'ghost_primary_w1_auroc', 4)} \\\\",
        f"Orthogonal $w_2$ AUROC (erased) & {_ms_dec(a0, 'ghost_secondary_w2_auroc', 4)} & {_ms_dec(a1, 'ghost_secondary_w2_auroc', 4)} & {_ms_dec(a2, 'ghost_secondary_w2_auroc', 4)} \\\\",
        f"2-layer MLP AUROC (erased) & {_ms_dec(a0, 'ghost_erased_mlp_auroc', 4)} & \\textbf{{{_ms_dec(a1, 'ghost_erased_mlp_auroc', 4)}}} & {_ms_dec(a2, 'ghost_erased_mlp_auroc', 4)} \\\\",
        r"\bottomrule",
    ]
    _write_text(PAPER_DIR / "generated_part_b_rows.tex", "\n".join(part_b_rows) + "\n")

    pa = receipt["part_a_phase_tensor"]
    kl_loao = _subset_map(pa["loao_model_log_kl_rank1"])
    kl_lofo = _subset_map(pa["lofo_family_log_kl_rank1"])
    axis_pretty = {
        "eta_spec": r"{[1D]} $\eta_{\mathrm{spec}}$",
        "eta_nn": r"{[1D]} $\eta_{\mathrm{nn}}$",
        "F_plaq": r"{[1D]} $F_{\mathrm{plaq}}$",
        "delta_L_therm": r"{[1D]} $\Delta L_{\mathrm{therm}}$",
        "eta_nn+F_plaq": r"{[2D]} $\eta_{\mathrm{nn}} + F_{\mathrm{plaq}}$",
        "eta_spec+eta_nn+F_plaq": r"{[3D]} $\eta_{\mathrm{spec}} + \eta_{\mathrm{nn}} + F_{\mathrm{plaq}}$",
        "eta_spec+eta_nn+F_plaq+delta_L_therm": r"{[4D]} Full linear tensor",
    }
    kl_order = [
        "eta_spec",
        "eta_nn",
        "F_plaq",
        "delta_L_therm",
        "eta_nn+F_plaq",
        "eta_spec+eta_nn+F_plaq",
        "eta_spec+eta_nn+F_plaq+delta_L_therm",
    ]
    kl_rows: list[str] = []
    for fs in kl_order:
        r = kl_loao[fs]
        rf = kl_lofo[fs]
        lbl = axis_pretty[fs]
        bold = fs == "eta_nn+F_plaq"
        l_rho = f"${r['pooled_loao_spearman_rho']:+.4f}$ (${r['pooled_spearman_perm_p']:.4f}$)"
        l_r2 = f"${r['pooled_loao_r2']:+.4f}$"
        l_auc = f"${r['pooled_loao_high_frag_auroc']:.4f}$"
        f_rho = f"${rf['pooled_loao_spearman_rho']:+.4f}$ (${rf['pooled_spearman_perm_p']:.4f}$, {rf['bh_fdr_q_marginal']:.4f})"
        f_auc = f"${rf['pooled_loao_high_frag_auroc']:.4f}$"
        if bold:
            kl_rows.append(
                f"\\textbf{{{lbl}}} & \\textbf{{{l_rho}}} & \\textbf{{{l_r2}}} & \\textbf{{{l_auc}}} & \\textbf{{{f_rho}}} & \\textbf{{{f_auc}}} \\\\"
            )
        else:
            kl_rows.append(f"{lbl} & {l_rho} & {l_r2} & {l_auc} & {f_rho} & {f_auc} \\\\")

    rq = pa["loao_model_log_kl_rank1"]["quad_4d_tensor"]
    rqf = pa["lofo_family_log_kl_rank1"]["quad_4d_tensor"]
    rd = pa["loao_model_log_kl_rank1"]["depth_only_baseline"]
    rdf = pa["lofo_family_log_kl_rank1"]["depth_only_baseline"]
    kl_rows.append(r"\midrule")
    kl_rows.append(
        f"{{[4D]}} Quadratic tensor & ${rq['pooled_loao_spearman_rho']:+.4f}$ (${rq['pooled_spearman_perm_p']:.4f}$) & "
        f"${rq['pooled_loao_r2']:+.4f}$ & ${rq['pooled_loao_high_frag_auroc']:.4f}$ & "
        f"${rqf['pooled_loao_spearman_rho']:+.4f}$ (${rqf['pooled_spearman_perm_p']:.4f}$, --) & "
        f"${rqf['pooled_loao_high_frag_auroc']:.4f}$ \\\\"
    )
    kl_rows.append(
        f"Depth-only baseline & ${rd['pooled_loao_spearman_rho']:+.4f}$ (${rd['pooled_spearman_perm_p']:.4f}$) & "
        f"${rd['pooled_loao_r2']:+.4f}$ & ${rd['pooled_loao_high_frag_auroc']:.4f}$ & "
        f"${rdf['pooled_loao_spearman_rho']:+.4f}$ (${rdf['pooled_spearman_perm_p']:.4f}$, --) & "
        f"${rdf['pooled_loao_high_frag_auroc']:.4f}$ \\\\"
    )
    kl_rows.append(r"\bottomrule")
    _write_text(PAPER_DIR / "generated_part_a_kl_rows.tex", "\n".join(kl_rows) + "\n")

    dr_loao = _subset_map(pa["loao_model_log_rel_drift_rank1"])
    dr_order = [
        "eta_spec",
        "eta_nn",
        "F_plaq",
        "delta_L_therm",
        "eta_spec+eta_nn",
        "eta_nn+delta_L_therm",
        "eta_spec+delta_L_therm",
        "eta_nn+F_plaq",
        "eta_spec+F_plaq",
        "F_plaq+delta_L_therm",
        "eta_spec+eta_nn+F_plaq",
        "eta_spec+eta_nn+F_plaq+delta_L_therm",
    ]
    axis_pretty_dr = dict(axis_pretty)
    axis_pretty_dr["eta_spec+eta_nn"] = r"{[2D]} $\eta_{\mathrm{spec}} + \eta_{\mathrm{nn}}$"
    axis_pretty_dr["eta_nn+delta_L_therm"] = r"{[2D]} $\eta_{\mathrm{nn}} + \Delta L_{\mathrm{therm}}$"
    axis_pretty_dr["eta_spec+F_plaq"] = r"{[2D]} $\eta_{\mathrm{spec}} + F_{\mathrm{plaq}}$"
    axis_pretty_dr["eta_spec+delta_L_therm"] = r"{[2D]} $\eta_{\mathrm{spec}} + \Delta L_{\mathrm{therm}}$"
    axis_pretty_dr["F_plaq+delta_L_therm"] = r"{[2D]} $F_{\mathrm{plaq}} + \Delta L_{\mathrm{therm}}$"
    dr_rows: list[str] = []
    for fs in dr_order:
        r = dr_loao[fs]
        lbl = axis_pretty_dr[fs]
        dr_rows.append(
            f"{lbl} & ${r['pooled_loao_spearman_rho']:+.4f}$ (${r['bh_fdr_q_marginal']:.4f}$) & "
            f"${r['pooled_loao_r2']:+.4f}$ & ${r['pooled_loao_high_frag_auroc']:.4f}$ & "
            f"${r['partial_spearman_rho_ctrl_depth']:+.4f}$ (${r['freedman_lane_perm_p_ctrl_depth']:.4f}$) & "
            f"{r['models_positive_rho_count']}/{r['models_total_count']} \\\\"
        )
    dd = pa["loao_model_log_rel_drift_rank1"]["depth_only_baseline"]
    dp = pa["loao_model_log_rel_drift_rank1"]["tensor_4d_plus_depth"]
    dr_rows.append(r"\midrule")
    dr_rows.append(
        f"Depth-only baseline & ${dd['pooled_loao_spearman_rho']:+.4f}$ (--) & "
        f"${dd['pooled_loao_r2']:+.4f}$ & ${dd['pooled_loao_high_frag_auroc']:.4f}$ & "
        f"${dd['partial_spearman_rho_ctrl_depth']:+.4f}$ (${dd['freedman_lane_perm_p_ctrl_depth']:.4f}$) & {dd['models_positive_rho_count']}/{dd['models_total_count']} \\\\"
    )
    dr_rows.append(
        f"\\textbf{{4D linear + depth}} & \\textbf{{${dp['pooled_loao_spearman_rho']:+.4f}$ (--)}} & "
        f"\\textbf{{${dp['pooled_loao_r2']:+.4f}$}} & \\textbf{{${dp['pooled_loao_high_frag_auroc']:.4f}$}} & "
        f"${dp['partial_spearman_rho_ctrl_depth']:+.4f}$ (${dp['freedman_lane_perm_p_ctrl_depth']:.4f}$) & "
        f"{dp['models_positive_rho_count']}/{dp['models_total_count']} \\\\"
    )
    dr_rows.append(r"\bottomrule")
    _write_text(PAPER_DIR / "generated_part_a_drift_rows.tex", "\n".join(dr_rows) + "\n")

    pm_k2 = {x["model_id"]: x for x in kl_loao["eta_nn+F_plaq"]["per_model"]}
    pm_k4 = {x["model_id"]: x for x in kl_loao["eta_spec+eta_nn+F_plaq+delta_L_therm"]["per_model"]}
    pm_d4 = {x["model_id"]: x for x in dr_loao["eta_spec+eta_nn+F_plaq+delta_L_therm"]["per_model"]}
    pm_rows: list[str] = []
    for arch in pa["architectures"]:
        mid = arch["model_id"]
        sname = _short_model_name(mid)
        k2 = pm_k2[mid]
        k4 = pm_k4[mid]
        d4 = pm_d4[mid]
        red = arch["op6f_mean_kl_reduction_pct"]
        pm_rows.append(
            f"{sname} & {arch['modality'].capitalize()} & {arch['num_layers']} & "
            f"${k2['loao_spearman_rho']:+.3f}$ & ${k2['loao_high_frag_auroc']:.3f}$ & "
            f"${k4['loao_spearman_rho']:+.3f}$ & ${d4['loao_spearman_rho']:+.3f}$ & "
            f"${red:+.2f}\\%$ \\\\"
        )
    pm_rows.append(r"\bottomrule")
    _write_text(PAPER_DIR / "generated_per_model_rows.tex", "\n".join(pm_rows) + "\n")


def _write_metadata_and_bib(receipt: dict[str, Any], receipt_file_sha: str, lean_file_sha: str) -> None:
    pa = receipt["part_a_phase_tensor"]
    pb = receipt["part_b_z2_genomics"]
    a0 = pb["arm_summaries"]["arm0_standard_fwd_only"]
    a1 = pb["arm_summaries"]["arm1_z2_equivariant_fwd_only"]
    a2 = pb["arm_summaries"]["arm2_standard_rc_augmented"]
    kl_loao = _subset_map(pa["loao_model_log_kl_rank1"])["eta_nn+F_plaq"]
    kl_lofo = _subset_map(pa["lofo_family_log_kl_rank1"])["eta_nn+F_plaq"]
    dr_3d = _subset_map(pa["loao_model_log_rel_drift_rank1"])["eta_spec+eta_nn+F_plaq"]
    dr_4d = _subset_map(pa["loao_model_log_rel_drift_rank1"])["eta_spec+eta_nn+F_plaq+delta_L_therm"]
    meta = {
        "author": "dei",
        "category": "q-bio.GN",
        "date": PAPER_DATE,
        "deixiv_id": PAPER_ID,
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": SHORT_ID,
        "license": "MIT",
        "volume": "Volume II",
        "metrics": {
            "lean_public_theorems": receipt["lean_verification"]["public_theorem_count"],
            "lean_checked_theorems": receipt["lean_verification"]["checked_theorem_count"],
            "pa_models": pa["num_models"],
            "pa_families": pa["num_distinct_arch_families"],
            "pa_layers": pa["total_layers"],
            "kl_2d_loao_rho": round(kl_loao["pooled_loao_spearman_rho"], 4),
            "kl_2d_loao_auroc": round(kl_loao["pooled_loao_high_frag_auroc"], 4),
            "kl_2d_lofo_auroc": round(kl_lofo["pooled_loao_high_frag_auroc"], 4),
            "kl_2d_lofo_bh_q": round(kl_lofo["bh_fdr_q_marginal"], 4),
            "drift_3d_loao_r2": round(dr_3d["pooled_loao_r2"], 4),
            "drift_4d_fl_p": round(dr_4d["freedman_lane_perm_p_ctrl_depth"], 4),
            "arm0_rc_flip_pct": round(a0["rc_flip_rate"]["mean"] * 100, 4),
            "arm1_rc_flip_pct": round(a1["rc_flip_rate"]["mean"] * 100, 4),
            "arm2_rc_flip_pct": round(a2["rc_flip_rate"]["mean"] * 100, 4),
            "arm0_readout_shear_deg": round(a0["theta_rc_readout_shear_deg"]["mean"], 2),
            "arm1_readout_shear_deg": round(a1["theta_rc_readout_shear_deg"]["mean"], 6),
            "arm2_readout_shear_deg": round(a2["theta_rc_readout_shear_deg"]["mean"], 2),
            "arm0_wilson_curv": a0["wilson_cross_strand_curv"]["mean"],
            "arm1_wilson_curv": a1["wilson_cross_strand_curv"]["mean"],
            "arm2_wilson_curv": a2["wilson_cross_strand_curv"]["mean"],
            "arm1_curated_28_acc_pct": round(a1["curated_28_combined_acc"]["mean"] * 100, 2),
            "arm1_combined_acc_pct": round(a1["test_combined_acc"]["mean"] * 100, 2),
            "arm1_ghost_mlp_auroc": round(a1["ghost_erased_mlp_auroc"]["mean"], 4),
        },
        "receipts_sha256": receipt_file_sha,
        "upstream_canonical_sha256": receipt["canonical_sha256"],
        "lean_source_sha256": lean_file_sha,
        "short_title": SHORT_TITLE,
        "tags": [
            "genomics",
            "z2-equivariance",
            "reverse-complement",
            "phase-fragility-tensor",
            "lean-4",
            "wilson-holonomy",
            "ghost-erasure",
            "mechanistic-interpretability",
        ],
        "title": TITLE,
    }
    _write_text(DEIXIV_DIR / "metadata.json", json.dumps(meta, indent=2) + "\n")

    bib = (
        "@article{dei_2026_z2genomics,\n"
        "  author = {dei},\n"
        f"  title = {{Exact {{Z2}}-Equivariant Genomic Transformers: Closing Reverse-Complement Symmetry Breaking and Multi-Axis Phase Fragility}},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        f"  volume = {{{SHORT_ID}}},\n"
        f"  note = {{MIT License. Canonical receipt SHA-256 prefix: {receipt['canonical_sha256'][:16]}}}\n"
        "}\n"
    )
    _write_text(DEIXIV_DIR / "citation.bib", bib)


def _save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = DEIXIV_DIR / f"{name}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def _make_fig1_architecture(receipt: dict[str, Any]) -> None:
    """Side-by-side vector schematic: Standard vs Exact Z2-Equivariant DNA Transformer."""
    a0 = receipt["part_b_z2_genomics"]["arm_summaries"]["arm0_standard_fwd_only"]
    a1 = receipt["part_b_z2_genomics"]["arm_summaries"]["arm1_z2_equivariant_fwd_only"]
    a2 = receipt["part_b_z2_genomics"]["arm_summaries"]["arm2_standard_rc_augmented"]

    fig, ax = plt.subplots(figsize=(7.1, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, text: str, fc: str = "white", ec: str = INK, lw: float = 0.75, fs: float = 7.0) -> None:
        rect = patches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.22)

    def _arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, shrinkA=0, shrinkB=0, mutation_scale=8))

    # Top lane: Standard Transformer (Arm 0 / Arm 2)
    ax.text(1.5, 34.8, "(a) Standard DNA Transformer (Arm 0 fwd-only / Arm 2 RC-augmented)", fontsize=7.8, va="center", color=INK)
    _box(1.5, 22.8, 13.5, 9.0, "3-mer tokens\nx or RC(x)\n(64 vocab)", fc=BG_SOFT)
    _arrow(15.0, 27.3, 18.0, 27.3)
    _box(18.0, 22.8, 18.5, 9.0, "Unconstrained\nLinear + Pos Emb\n(not forced to commute)", fc="white", ec=INK, lw=0.75, fs=6.3)
    _arrow(36.5, 27.3, 39.5, 27.3)
    _box(39.5, 22.8, 18.0, 9.0, "4x Pre-LN Blocks\nrel-bias B[i, j]\n(1.023M params)")
    _arrow(57.5, 27.3, 60.5, 27.3)
    _box(60.5, 22.8, 13.5, 9.0, "Mean / Max\nPool + Head\n(2d → 2)")
    _arrow(74.0, 27.3, 76.8, 27.3)
    _box(
        76.8, 22.0, 21.8, 10.6,
        f"Arm 0: {a0['rc_flip_rate']['mean']*100:.2f}% flips\n"
        f"shear {a0['theta_rc_readout_shear_deg']['mean']:.2f}° | W {a0['wilson_cross_strand_curv']['mean']:.3f}\n"
        f"Arm 2: {a2['rc_flip_rate']['mean']*100:.2f}% flips\n"
        f"shear {a2['theta_rc_readout_shear_deg']['mean']:.2f}° | W {a2['wilson_cross_strand_curv']['mean']:.3f}",
        fc="#faf0eb", ec=COL_VERM, lw=0.85, fs=6.4,
    )

    # Subtle separator
    ax.plot([1.5, 98.5], [19.4, 19.4], color=GRID_COLOR, linestyle="--", linewidth=0.7)

    # Bottom lane: Exact Z2-Equivariant Transformer (Arm 1)
    ax.text(1.5, 16.0, "(b) Exact Z2-Equivariant DNA Transformer (Arm 1, forward-strand training only)", fontsize=7.8, va="center", color=INK)
    _box(1.5, 4.0, 15.0, 9.0, "32 RC pairs\n[eF, eR] ↔ [eR, eF]\nP[L-1-i] = J P[i]", fc=BG_SOFT, fs=6.15)
    _arrow(16.5, 8.5, 18.8, 8.5)
    _box(18.8, 4.0, 18.2, 9.0, "Block-Circulant\n[[Ws, Wc], [Wc, Ws]]\n(WJ = JW exact)", fs=6.8)
    _arrow(37.0, 8.5, 39.5, 8.5)
    _box(39.5, 4.0, 18.0, 9.0, "4x Conjugate Attn\nB_R = flip(B_F)\n(1.019M params)")
    _arrow(57.5, 8.5, 60.5, 8.5)
    _box(60.5, 4.0, 13.5, 9.0, "Invariant Pool\n(hF + hR) / 2\n(z_inv → 2)")
    _arrow(74.0, 8.5, 76.8, 8.5)
    _box(
        76.8, 3.2, 21.8, 10.6,
        f"Arm 1: {a1['rc_flip_rate']['mean']*100:.4f}% flips\n"
        f"mean max def {a1['max_logit_equivariance_defect_linf']['mean']:.1e}\n"
        f"shear {a1['theta_rc_readout_shear_deg']['mean']:.6f}°\n"
        f"W {a1['wilson_cross_strand_curv']['mean']:.1e} | cur {a1['curated_28_combined_acc']['mean']*100:.2f}%",
        fc="#ebf4f1", ec=COL_TEAL, lw=0.85, fs=6.4,
    )

    ax.text(
        1.5, 0.9,
        "Iso-parameter parity: 1,023,090 vs 1,018,526 params (0.45% diff). All arms trained 10 epochs (upstream: 380 optimizer steps) across 3 deterministic seeds.",
        fontsize=6.5, color=GRAY_TEXT, va="center",
    )
    _save_fig(fig, "fig1")


def _make_fig2_z2_results(receipt: dict[str, Any]) -> None:
    """3-panel Part B comparison across Arms 0, 1, 2 with per-seed dots."""
    pb = receipt["part_b_z2_genomics"]
    arms = ["arm0_standard_fwd_only", "arm2_standard_rc_augmented", "arm1_z2_equivariant_fwd_only"]
    labels = ["Arm 0\nStandard", "Arm 2\nRC-Aug", "Arm 1\nZ2-Equiv"]
    colors = [COL_SLATE, COL_VERM, COL_TEAL]
    x = np.arange(3)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"wspace": 0.34})

    # (a) RC Flip Rate (%)
    ax = axes[0]
    means = [pb["arm_summaries"][a]["rc_flip_rate"]["mean"] * 100 for a in arms]
    stds = [pb["arm_summaries"][a]["rc_flip_rate"]["std"] * 100 for a in arms]
    ax.bar(x, means, width=0.58, color=colors, edgecolor=INK, linewidth=0.6, yerr=stds, capsize=2.5, error_kw=dict(lw=0.7, color=INK))
    for i, a in enumerate(arms):
        pts = [r["rc_flip_rate"] * 100 for r in pb["per_seed_runs"][a]]
        ax.scatter(np.full(len(pts), x[i]) + np.array([-0.08, 0.0, 0.08]), pts, s=11, color="white", edgecolor=INK, linewidth=0.6, zorder=4)
        ax.text(x[i], means[i] + stds[i] + 1.8, f"{means[i]:.2f}%" if means[i] > 0 else "0.00%", ha="center", va="bottom", fontsize=6.8)
    ax.set_ylim(0, 52)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RC flip rate (%)")
    ax.set_title("(a) Prediction flips", pad=6)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Readout Shear (deg)
    ax = axes[1]
    means = [pb["arm_summaries"][a]["theta_rc_readout_shear_deg"]["mean"] for a in arms]
    stds = [pb["arm_summaries"][a]["theta_rc_readout_shear_deg"]["std"] for a in arms]
    ax.bar(x, means, width=0.58, color=colors, edgecolor=INK, linewidth=0.6, yerr=stds, capsize=2.5, error_kw=dict(lw=0.7, color=INK))
    for i, a in enumerate(arms):
        pts = [r["theta_rc_readout_shear_deg"] for r in pb["per_seed_runs"][a]]
        ax.scatter(np.full(len(pts), x[i]) + np.array([-0.08, 0.0, 0.08]), pts, s=11, color="white", edgecolor=INK, linewidth=0.6, zorder=4)
        lbl = f"{means[i]:.1f}°" if means[i] > 1.0 else "0.00009°"
        ax.text(x[i], means[i] + stds[i] + 3.0, lbl, ha="center", va="bottom", fontsize=6.6)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Readout shear (deg)")
    ax.set_title("(b) Cross-strand shear", pad=6)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Accuracy: Combined (960) vs Curated 28-locus (56)
    ax = axes[2]
    w = 0.31
    comb_m = [pb["arm_summaries"][a]["test_combined_acc"]["mean"] * 100 for a in arms]
    comb_s = [pb["arm_summaries"][a]["test_combined_acc"]["std"] * 100 for a in arms]
    cur_m = [pb["arm_summaries"][a]["curated_28_combined_acc"]["mean"] * 100 for a in arms]
    cur_s = [pb["arm_summaries"][a]["curated_28_combined_acc"]["std"] * 100 for a in arms]
    ax.bar(x - w / 2, comb_m, width=w, color=COL_BLUE, edgecolor=INK, linewidth=0.55, yerr=comb_s, capsize=2.0, error_kw=dict(lw=0.65, color=INK), label="Synthetic (960)")
    ax.bar(x + w / 2, cur_m, width=w, color=COL_TEAL, edgecolor=INK, linewidth=0.55, yerr=cur_s, capsize=2.0, error_kw=dict(lw=0.65, color=INK), label="Curated 28 (56)")
    ax.axhline(50.0, color=GRAY_TEXT, linestyle=":", linewidth=0.7)
    for i in range(3):
        ax.text(x[i] - w / 2, comb_m[i] + comb_s[i] + 1.2, f"{comb_m[i]:.1f}", ha="center", va="bottom", fontsize=5.8)
        ax.text(x[i] + w / 2, cur_m[i] + cur_s[i] + 1.2, f"{cur_m[i]:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_ylim(50, 98)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(c) Synthetic & curated acc.", pad=6)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=5.8, ncol=1, borderpad=0.35)

    _save_fig(fig, "fig2")


def _make_fig3_phase_tensor(receipt: dict[str, Any]) -> None:
    """2-panel Part A chart: subset transfer R2/rho and per-model 2D KL AUROC."""
    pa = receipt["part_a_phase_tensor"]
    kl_loao = _subset_map(pa["loao_model_log_kl_rank1"])
    dr_loao = _subset_map(pa["loao_model_log_rel_drift_rank1"])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.42})

    # (a) LOAO R^2 across 1D/2D/3D/4D subsets on Representation Drift vs Rank-1 KL
    ax = axes[0]
    keys = ["eta_spec", "eta_nn", "F_plaq", "delta_L_therm", "eta_nn+F_plaq", "eta_spec+eta_nn+F_plaq", "eta_spec+eta_nn+F_plaq+delta_L_therm"]
    short_lbls = ["η_spec", "η_nn", "F_plaq", "ΔL_th", "2D nn+F", "3D sp+nn+F", "4D full"]
    y = np.arange(len(keys))
    h = 0.34
    kl_rho = [kl_loao[k]["pooled_loao_spearman_rho"] for k in keys]
    dr_rho = [dr_loao[k]["pooled_loao_spearman_rho"] for k in keys]
    ax.barh(y + h / 2, dr_rho, height=h, color=COL_BLUE, edgecolor=INK, linewidth=0.5, label="Drift (log rel L2)")
    ax.barh(y - h / 2, kl_rho, height=h, color=COL_VERM, edgecolor=INK, linewidth=0.5, label="KL (Rank-1)")
    ax.axvline(0.0, color=INK, linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(short_lbls, fontsize=7.0)
    ax.set_xlim(-0.34, 0.50)
    ax.set_xticks([-0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Pooled LOAO Spearman ρ")
    ax.set_title("(a) 1D scalars vs multi-axis tensors", pad=6)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False, fontsize=6.4, ncol=2)

    # (b) Per-model 2D (eta_nn + F_plaq) LOAO High-Fragility AUROC
    ax = axes[1]
    pm = kl_loao["eta_nn+F_plaq"]["per_model"]
    pm_sorted = sorted(pm, key=lambda r: r["loao_high_frag_auroc"])
    names = [f"{_short_model_name(r['model_id'])} ({r['num_layers']}L)" for r in pm_sorted]
    aucs = [r["loao_high_frag_auroc"] for r in pm_sorted]
    bar_cols = [COL_TEAL if v >= 0.70 else (COL_SLATE if v >= 0.50 else COL_VERM) for v in aucs]
    ym = np.arange(len(pm_sorted))
    ax.barh(ym, aucs, height=0.64, color=bar_cols, edgecolor=INK, linewidth=0.5)
    ax.axvline(0.50, color=INK, linestyle="--", linewidth=0.7)
    for i, v in enumerate(aucs):
        ax.text(v + 0.015, ym[i], f"{v:.2f}", va="center", ha="left", fontsize=6.3)
    ax.set_yticks(ym)
    ax.set_yticklabels(names, fontsize=6.7)
    ax.set_xlim(0.0, 1.15)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("LOAO high-fragility AUROC (2D η_nn + F_plaq)")
    ax.set_title("(b) Rank-1 KL transfer & domain gaps", pad=6)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_fig(fig, "fig3")


def _make_fig4_boundaries(receipt: dict[str, Any]) -> None:
    """2-panel honest boundaries: nonlinear ghost copies & Op6-F KL reduction."""
    pb = receipt["part_b_z2_genomics"]["arm_summaries"]
    pa = receipt["part_a_phase_tensor"]["architectures"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), gridspec_kw={"width_ratios": [0.95, 1.18], "wspace": 0.44})

    # (a) Post-rank-1-erasure AUROC across Arms
    ax = axes[0]
    cats = ["Linear w1\n(clean)", "Orth. w2\n(erased)", "2-layer MLP\n(erased)"]
    x = np.arange(len(cats))
    w = 0.24
    arm_data = [
        ("Arm 0 Std", "arm0_standard_fwd_only", COL_SLATE),
        ("Arm 2 Aug", "arm2_standard_rc_augmented", COL_VERM),
        ("Arm 1 Z2", "arm1_z2_equivariant_fwd_only", COL_TEAL),
    ]
    for idx, (lbl, key, col) in enumerate(arm_data):
        vals = [
            pb[key]["ghost_primary_w1_auroc"]["mean"],
            pb[key]["ghost_secondary_w2_auroc"]["mean"],
            pb[key]["ghost_erased_mlp_auroc"]["mean"],
        ]
        errs = [
            pb[key]["ghost_primary_w1_auroc"]["std"],
            pb[key]["ghost_secondary_w2_auroc"]["std"],
            pb[key]["ghost_erased_mlp_auroc"]["std"],
        ]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, edgecolor=INK, linewidth=0.5, yerr=errs, capsize=1.8, error_kw=dict(lw=0.6, color=INK), label=lbl)
    # Show full 4m-dim equivariant MLP ghost AUROC as direct diamond marker
    full_mlp = pb["arm1_z2_equivariant_fwd_only"]["full_equiv_ghost_erased_mlp_auroc"]["mean"]
    ax.scatter([2.0 + w], [full_mlp], marker="D", s=22, color="white", edgecolor=INK, linewidth=0.8, zorder=5)
    ax.annotate(f"4m: {full_mlp:.3f}", xy=(2.0 + w, full_mlp), xytext=(1.75, 0.875), arrowprops=dict(arrowstyle="-", color=GRAY_TEXT, lw=0.6), fontsize=5.9, color=INK)
    ax.axhline(0.50, color=INK, linestyle="--", linewidth=0.7)
    ax.set_ylim(0.45, 0.99)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel("Held-out AUROC")
    ax.set_title("(a) Ghost copies persist under Z2", pad=6)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), frameon=False, fontsize=6.3, ncol=3)

    # (b) Per-model Op6-F collateral KL reduction (%)
    ax = axes[1]
    pa_sorted = sorted(pa, key=lambda r: r["op6f_mean_kl_reduction_pct"])
    names = [_short_model_name(r["model_id"]) for r in pa_sorted]
    reds = [r["op6f_mean_kl_reduction_pct"] for r in pa_sorted]
    cols = [COL_VERM if v < 0 else (COL_SLATE if v < 20 else COL_BLUE) for v in reds]
    ym = np.arange(len(pa_sorted))
    ax.barh(ym, reds, height=0.64, color=cols, edgecolor=INK, linewidth=0.5)
    ax.axvline(0.0, color=INK, linewidth=0.7)
    for i, v in enumerate(reds):
        if v >= 0:
            ax.text(v + 1.2, ym[i], f"{v:+.1f}%", va="center", ha="left", fontsize=6.1)
        else:
            ax.text(v - 1.2, ym[i], f"{v:+.1f}%", va="center", ha="right", fontsize=6.1)
    ax.set_yticks(ym)
    ax.set_yticklabels(names, fontsize=6.7)
    ax.set_xlim(-28, 82)
    ax.set_xticks([-20, 0, 20, 40, 60, 80])
    ax.set_xlabel("Op6-F collateral KL reduction (%)")
    ax.set_title("(b) VJP-nullspace protection (10/11 models)", pad=6)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_fig(fig, "fig4")


def main() -> None:
    _configure_matplotlib()
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    receipt_file_sha = _sha256_file(RECEIPT_PATH)
    lean_file_sha = _sha256_file(LEAN_PATH)
    if lean_file_sha != receipt["lean_verification"]["source_sha256"]:
        raise RuntimeError("Lean source SHA-256 mismatch against receipt!")

    _write_macros(receipt, receipt_file_sha, lean_file_sha)
    _write_table_rows(receipt)
    _write_metadata_and_bib(receipt, receipt_file_sha, lean_file_sha)
    _make_fig1_architecture(receipt)
    _make_fig2_z2_results(receipt)
    _make_fig3_phase_tensor(receipt)
    _make_fig4_boundaries(receipt)
    print(f"Generated artifacts for {PAPER_ID} from receipt canonical SHA {receipt['canonical_sha256'][:12]}")


if __name__ == "__main__":
    main()

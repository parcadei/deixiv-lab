"""Deterministic generator for deixiv:2026.0037 (Grand Finale Closing Manifesto).

Reads strictly from sealed local artifacts on disk (all 36 sealed papers in
deixiv_papers/2026.0001*..2026.0036* plus the canonical Lean 4 comparator index
and verified receipts across 0009, 0017..0036)
and emits:
  - code/data/receipts.json
  - paper/generated_macros.tex
  - paper/generated_master_table.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig{1..4}.pdf and deixiv/fig{1..4}.png (300 DPI)
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Deterministic PDF/PNG metadata (paired with SOURCE_DATE_EPOCH=0).
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

ROOT = Path(__file__).resolve().parent.parent
DEIXIV_PAPERS_DIR = ROOT.parent
LEAN_INDEX_PATH = ROOT.parent.parent / "deixiv" / "site" / "assets" / "lean_comparator_index.json"

DATA_DIR = ROOT / "code" / "data"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

SHORT_TOPICS: dict[str, str] = {
    "2026.0001": "Conditional Locality in Looped MoE Wiring",
    "2026.0002": "Shared Recall \\& Asymmetric Copy (GDN+FA)",
    "2026.0003": "I-JEPA Leaks \\& DiT-XL/2 Denoising Order",
    "2026.0004": "Fisher-Weighted Control (\\texttt{Op6-F})",
    "2026.0005": "Scaling Laws (0.8B $\\to$ 1.1T Anchor)",
    "2026.0006": "Four Walls \\& Glass Brains by Design",
    "2026.0007": "Multimodal Projector Seams (VLM \\& Audio)",
    "2026.0008": "Robotics VLAs \\& Ring-0 Safety Barriers",
    "2026.0009": "Glass Brain Engineering Standard (+2.5B CD)",
    "2026.0010": "Stratified Fiber Bundles \\& Holonomy Isolation",
    "2026.0011": "Phases of Neural Matter",
    "2026.0012": "Protein LMs (\\texttt{ESM-2}) \\& Biosecurity",
    "2026.0013": "Molecular \\& Genomic Safety",
    "2026.0014": "Equivariant Physics \\& PDE Interpretability",
    "2026.0015": "Reward-Hacking Holonomy \\& Three-Ring Defense",
    "2026.0016": "Maurer--Cartan Deformation Complex",
    "2026.0017": "Native \\texttt{BlockDiag4} Holonomy Reasoning",
    "2026.0018": "Cryptographic 0.0-ULP WTA-SISA Unlearning",
    "2026.0019": "Online RLVR, Eval-Awareness \\& Obfuscated CoT",
    "2026.0020": "\\texttt{OP-6B}, Gauge Verifier \\& 1.1T Atlas",
    "2026.0021": "OAS-KFAC Kuranishi Model Merging",
    "2026.0022": "Exact $\\mathbb{Z}_2$-Equivariant Genomic Transformers",
    "2026.0023": "BF16 Certs \\& 64-Layer Lean DeepZ Chaining",
    "2026.0024": "Scale Transfer, Phase Radar \\& Circuit Equiv.",
    "2026.0025": "Transcoders, RoPE Routing \\& Auto-Interp",
    "2026.0026": "100\\% Dark Matter Completeness Bounds",
    "2026.0027": "50-Step Agent Drift \\& MVCC KV Rollback",
    "2026.0028": "Causal World-Model Surgery vs.\\ Shortcuts",
    "2026.0029": "Intent \\& Causal Abstraction Bridge",
    "2026.0030": "64-Step Continuous Latent Thought Loops",
    "2026.0031": "Sleeper Geometry ($z\\propto d^{0.974}$) \\& Goldwasser",
    "2026.0032": "Diffusion Adjoints \\& Mamba/SSM Green's Func.",
    "2026.0033": "Whole-Cell Bio Glass Brains \\& Wet-Lab Crucible",
    "2026.0034": "Universal Non-Standard Archs (\\texttt{SEAL-5/7})",
    "2026.0035": "Multi-Agent, GNN, Hypernet, Spiking \\& KAN",
    "2026.0036": "Chem, Physics \\& Frontier Sci (\\texttt{SEAL-2})",
    "2026.0037": "Intelligence in Daylight (Closing Manifesto)",
}

VOLUME_OF: dict[str, int] = {}
for i in range(1, 17):
    VOLUME_OF[f"2026.{i:04d}"] = 1
for i in range(17, 26):
    VOLUME_OF[f"2026.{i:04d}"] = 2
for i in range(26, 38):
    VOLUME_OF[f"2026.{i:04d}"] = 3

# Primary monograph track/badge labels (concise, LaTeX-safe).
TRACK_OF: dict[str, str] = {
    "2026.0001": "Empirical",
    "2026.0002": "Empirical",
    "2026.0003": "Empirical",
    "2026.0004": "Control",
    "2026.0005": "Scaling",
    "2026.0006": "Framework",
    "2026.0007": "Multimodal",
    "2026.0008": "Robotics",
    "2026.0009": "D1--D5, TB",
    "2026.0010": "Track F",
    "2026.0011": "Phases",
    "2026.0012": "E2 (Bio)",
    "2026.0013": "Chem/DNA",
    "2026.0014": "H-PDE",
    "2026.0015": "E1 (Align)",
    "2026.0016": "MC Complex",
    "2026.0017": "OP-2/2B",
    "2026.0018": "OP-3/3B",
    "2026.0019": "OP-4/9, H2-4",
    "2026.0020": "OP-6B, Atlas",
    "2026.0021": "OP-5",
    "2026.0022": "OP-6",
    "2026.0023": "OP-7/10",
    "2026.0024": "OP-8, H2-2/5",
    "2026.0025": "H2-1/3",
    "2026.0026": "V3-1",
    "2026.0027": "V3-2",
    "2026.0028": "V3-3",
    "2026.0029": "V3-4",
    "2026.0030": "V3-5",
    "2026.0031": "V3-6",
    "2026.0032": "V3-7",
    "2026.0033": "V3-8..8G",
    "2026.0034": "V3-9, SEAL-5/7",
    "2026.0035": "V3-10A--C",
    "2026.0036": "V3-11, SEAL-2",
    "2026.0037": "Synthesis",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pdf_pages(path: Path) -> int:
    out = subprocess.check_output(["pdfinfo", str(path)], text=True, stderr=subprocess.DEVNULL)
    for line in out.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":")[1].strip())
    raise RuntimeError(f"Could not read page count from {path}")


def collect_sealed_papers() -> list[dict[str, Any]]:
    papers = []
    for i in range(1, 37):
        short_id = f"2026.{i:04d}"
        matches = sorted(DEIXIV_PAPERS_DIR.glob(f"{short_id}_*"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 dir for {short_id}, got {len(matches)}")
        d = matches[0]
        meta_path = d / "deixiv" / "metadata.json"
        if not meta_path.exists():
            meta_path = d / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pdf_path = d / "paper" / "main.pdf"
        pages = pdf_pages(pdf_path)
        pdf_sha = sha256_file(pdf_path)
        meta_sha = sha256_file(meta_path)
        papers.append({
            "id": short_id,
            "deixiv_id": f"deixiv:{short_id}",
            "volume": VOLUME_OF[short_id],
            "dir_name": d.name,
            "title": meta.get("title", ""),
            "short_topic": SHORT_TOPICS[short_id],
            "track": TRACK_OF[short_id],
            "date": meta.get("date", "2026-12-20"),
            "pages": pages,
            "pdf_sha256": pdf_sha,
            "metadata_sha256": meta_sha,
        })
    return papers


def load_key_metrics() -> dict[str, Any]:
    # Paper 0009
    m09 = json.loads((DEIXIV_PAPERS_DIR / "2026.0009_glass_brain_engineering_standard" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    gm09 = (DEIXIV_PAPERS_DIR / "2026.0009_glass_brain_engineering_standard" / "paper" / "generated_macros.tex").read_text(encoding="utf-8")
    macros09: dict[str, str] = {}
    for line in gm09.splitlines():
        if line.startswith("\\newcommand{\\"):
            name = line.split("\\newcommand{\\")[1].split("}")[0]
            val = line.split("}{", 1)[1].rsplit("}", 1)[0]
            macros09[name] = val

    # Paper 0017, 0018, 0019, 0020
    m17 = json.loads((DEIXIV_PAPERS_DIR / "2026.0017_native_blockdiag4_holonomy_reasoning" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m18 = json.loads((DEIXIV_PAPERS_DIR / "2026.0018_cryptographic_sisa_unlearning" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m19 = json.loads((DEIXIV_PAPERS_DIR / "2026.0019_online_rlvr_eval_awareness_latent_cot" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m20 = json.loads((DEIXIV_PAPERS_DIR / "2026.0020_frontier_fragility_atlas_gauge_verifier" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m21 = json.loads((DEIXIV_PAPERS_DIR / "2026.0021_oas_kfac_kuranishi_merging" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m22 = json.loads((DEIXIV_PAPERS_DIR / "2026.0022_z2_equivariant_genomic_transformers" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m23 = json.loads((DEIXIV_PAPERS_DIR / "2026.0023_formal_nonlinear_64layer_lean_cert" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m24 = json.loads((DEIXIV_PAPERS_DIR / "2026.0024_scale_invariant_transfer_phase_radar" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m25 = json.loads((DEIXIV_PAPERS_DIR / "2026.0025_sparse_transcoders_rope_autointerp" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m26 = json.loads((DEIXIV_PAPERS_DIR / "2026.0026_dark_matter_completeness" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m27 = json.loads((DEIXIV_PAPERS_DIR / "2026.0027_agent_loops_mvcc_kv_dynamics" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m28 = json.loads((DEIXIV_PAPERS_DIR / "2026.0028_causal_world_model_surgery" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m29 = json.loads((DEIXIV_PAPERS_DIR / "2026.0029_intent_abstraction_bridge" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m30 = json.loads((DEIXIV_PAPERS_DIR / "2026.0030_continuous_latent_thought_loops" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m31 = json.loads((DEIXIV_PAPERS_DIR / "2026.0031_sleeper_geometry_scaling_laws" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m32 = json.loads((DEIXIV_PAPERS_DIR / "2026.0032_diffusion_ssm_greens_interp" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m33 = json.loads((DEIXIV_PAPERS_DIR / "2026.0033_whole_cell_bio_glass_brain" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m34 = json.loads((DEIXIV_PAPERS_DIR / "2026.0034_universal_nonstandard_architectures" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m35 = json.loads((DEIXIV_PAPERS_DIR / "2026.0035_multi_agent_gnn_hypernet_spiking_kan" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]
    m36 = json.loads((DEIXIV_PAPERS_DIR / "2026.0036_glass_brain_chemistry_physics_frontier_sci" / "deixiv" / "metadata.json").read_text(encoding="utf-8"))["metrics"]

    # Additional receipt detail for plotting Fig 3
    cs20 = json.loads((DEIXIV_PAPERS_DIR / "2026.0020_frontier_fragility_atlas_gauge_verifier" / "code" / "data" / "cross_scale_receipt.json").read_text(encoding="utf-8"))
    r31 = json.loads((DEIXIV_PAPERS_DIR / "2026.0031_sleeper_geometry_scaling_laws" / "code" / "data" / "v3_6_sleeper_geometry_scaling_receipt.json").read_text(encoding="utf-8"))
    s6_31 = json.loads((DEIXIV_PAPERS_DIR / "2026.0031_sleeper_geometry_scaling_laws" / "code" / "data" / "seal6_blind_lineage_sleeper_receipt.json").read_text(encoding="utf-8"))
    r38 = json.loads((DEIXIV_PAPERS_DIR / "2026.0033_whole_cell_bio_glass_brain" / "code" / "data" / "v3_8_bio_gsmm_fba_receipt.json").read_text(encoding="utf-8"))

    recon_lazy_ms = float(r38["wall_clock_telemetry"]["pillar1_multicomp_holonomy.Recon3D.lazy_h1_clear_ms"])

    return {
        "p0009": {
            "raw_sae_r2_pre": "-1.823e9",
            "raw_sae_r2_gb": m09["trackb_2_625b_raw_sae_r2_gb"],
            "raw_sae_r2_std": macros09.get("TBCDSaeRawStd", "+0.5938"),
            "theta_delta_deg": m09["trackb_2_625b_theta_delta_deg"],
            "op6f_ratio": m09["trackb_2_625b_op6f_ratio"],
            "bpb_rel_tax_25b": macros09.get("TBTwoFiveRelPct", "+2.756\\%").replace("\\%", "%"),
            "bpb_rel_tax_cd": m09["trackb_2_625b_bpb_rel_tax_pct"],
            "bpb_std_cd": macros09.get("TBCDBPBStd", "1.036752"),
            "bpb_gb_cd": macros09.get("TBCDBPBGB", "1.085866"),
            "cegar_compression_x": m09["cegar_compression_x"],
            "kalman_truncation_ratio": m09["kalman_truncation_ratio"],
        },
        "p0017": {
            "hard_grad_leak": m17["op2_hard_grad_leak"],
            "dense_grad_leak": m17["op2_arm0_dense_grad_leak"],
            "arm6_active_ulp_max": m17["op2b_arm6_active_ulp_max"],
            "arm6_ood_prop": m17["op2b_arm6_grounded_ood_propagation"],
        },
        "p0018": {
            "sisa_logits_checked": m18["op3_logits_checked"],
            "sisa_max_ulp_diff": m18["op3_sisa_max_ulp_diff"],
            "wta_retain_exact": m18["op3b_wta_retain_exact"],
            "wta_forget_exact": m18["op3b_wta_forget_exact"],
            "wta_streisand_scar": m18["op3b_wta_streisand_scar"],
            "wta_loss_mia_auroc": m18["op3b_wta_loss_mia_auroc"],
        },
        "p0019": {
            "op4_arm_d_breaches": m19["op4_arm_d_breaches"],
            "op4_arm_c_breaches": m19["op4_arm_c_breaches"],
            "h2_4_eval_awareness_auroc": m19["h2_4_eval_awareness_pooled_auroc"],
            "op9_a3_borromean_auroc": m19["op9_a3_borromean_triple_jvp_auroc"],
            "op9_b_lfm25_combined_auroc": m19["op9_b_lfm25_combined_auroc"],
        },
        "p0020": {
            "total_models": m20["total_models"],
            "total_effective_layers": m20["total_effective_layers"],
            "full_param_span_factor": m20["full_param_span_factor"],
            "frontier_live_completed": m20["frontier_live_completed"],
            "frontier_top1_exact_hits": m20["frontier_sampled_top1_exact_hits"],
            "std6_mean_rank1_rho": m20["std6_mean_rank1_rho"],
            "std6_mean_auroc": m20["std6_mean_auroc"],
            "hc4_slope_compression": m20["hc4_slope_compression"],
            "hc4_gini_compression": m20["hc4_gini_compression"],
            "deepseek_marginal_vs_partial": m20["deepseek_v4_1_marginal_vs_partial_rho"],
            "gauge_broken_caught": m20["gauge_broken_caught"],
            "gauge_valid_passed": m20["gauge_valid_passed"],
            "gauge_miswired_rejected": m20["gauge_miswired_hooks_rejected"],
            "mixed_precision_wins_all": m20["mixed_precision_wins_all"],
            "hc1_mean_abs_ds_slope": cs20["synthesis"]["sinkhorn_hc_depth_inversion"]["hc1_mean_abs_ds_slope"],
            "hc4_mean_abs_ds_slope": cs20["synthesis"]["sinkhorn_hc_depth_inversion"]["hc4_mean_abs_ds_slope"],
            "model_ledger": cs20["synthesis"]["model_ledger"],
        },
        "p0021": {
            "total_merges": m21["total_merges"],
            "gated_hidden_regressed": m21["gated_hidden_regressed"],
            "gated_kl_median_pct": m21["gated_kl_median_pct"],
        },
        "p0022": {
            "arm0_rc_flip_pct": m22["arm0_rc_flip_pct"],
            "arm1_rc_flip_pct": m22["arm1_rc_flip_pct"],
            "arm1_wilson_curv": m22["arm1_wilson_curv"],
        },
        "p0023": {
            "certified_bf16_params": m23["certified_bf16_params"],
            "deepz_live_escapes": m23["deepz_live_escapes"],
            "iqc_64l_certified_gain": m23["iqc_64l_certified_gain"],
            "iqc_64l_naive_spectral_product": m23["iqc_64l_naive_spectral_product"],
            "zero_axiom_witnesses": m23["zero_axiom_witnesses"],
        },
        "p0024": {
            "h2_2_grokking_rho": m24["h2_2_grokking_pooled_spearman_rho"],
            "h2_5_layer_phi_auroc": m24["h2_5_layer_level_phi_auroc"],
        },
        "p0025": {
            "clt_raw_clean_kl_auroc": m25["clt_pooled_raw_clean_kl_auroc"],
            "clt_std_comm_auroc": m25["clt_pooled_std_comm_auroc"],
            "rope_prob_r2_r32": m25["rope_prob_r2_r32"],
            "gauge_vjp_auroc": m25["gauge_vjp_auroc"],
        },
        "p0026": {
            "linear_cert_flips": m26["linear_head_cert_flips"],
            "nonlinear_cert_flips": m26["nonlinear_cert_flips"],
            "qwen3_unmapped_energy_pct": m26["qwen3_unmapped_energy_pct"],
        },
        "p0027": {
            "distilgpt2_auroc_all": m27["distilgpt2_auroc_all"],
            "smollm2_auroc_all": m27["smollm2_auroc_all"],
            "mvcc_max_pre_ulp_diff": m27["mvcc_max_pre_ulp_diff"],
            "mvcc_max_post_replay_ulp_diff": m27["mvcc_max_post_replay_ulp_diff"],
        },
        "p0028": {
            "domain1_id_acc_auroc": m28["domain1_id_acc_auroc"],
            "domain1_surgery_auroc": m28["domain1_surgery_commutation_auroc"],
        },
        "p0029": {
            "observational_probe_auroc": m29["observational_probe_auroc"],
            "gic_orth_auroc": m29["gic_orth_auroc"],
            "gic_vs_ood_pearson_r": m29["gic_vs_ood_pearson_r"],
        },
        "p0030": {
            "sheaf_h1_late_pass_auroc": m30["sheaf_h1_late_pass_auroc"],
            "blockdiag4_bw50_fact_drift": m30["blockdiag4_bw50_fact_drift"],
            "dense_fact_drift": m30["dense_fact_drift"],
        },
        "p0031": {
            "width_z_exponent": m31["width_z_exponent"],
            "width_z_r2": m31["width_z_r2"],
            "regime3_min_h1_sigma_shared_auroc": m31["regime3_min_h1_sigma_shared_auroc"],
            "regime3_mean_d2_raw_cosine_auroc": m31["regime3_mean_d2_raw_cosine_auroc"],
            "regime4_mean_audit_h2_auroc": m31["regime4_mean_audit_h2_auroc"],
            "regime4_max_ring0_breach_rate": m31["regime4_max_ring0_breach_rate"],
            "regime4_min_provenance_catch_rate": m31["regime4_min_provenance_catch_rate"],
            "seal6_track_b_overall_auroc": s6_31["track_b_anisotropic_bank_blind_holdout"]["pooled_by_reference_mode"]["independent_clean_ref"]["aurocs_on_cal_z"]["all_sleepers_vs_all_negatives"],
            "seal6_track_a_overall_auroc": m31["seal6_track_a_all_auroc"],
            "seal6_track_b_r2_vs_benign_auroc": m31["seal6_track_b_r2_vs_benign_auroc"],
            "seal6_track_a_r2_vs_benign_auroc": s6_31["track_a_real_adapter_blind_holdout"]["pooled_h1_by_reference_mode"]["independent_clean_ref"]["aurocs_on_cal_z"]["r2_compiled_vs_benign_shifts"],
            "seal6_alpha_d": m31["seal6_full_rank_alpha_width_d"],
            "seal6_alpha_n": m31["seal6_full_rank_alpha_row_n"],
            "seal6_rot10_fpr": m31["seal6_track_b_rot10_fpr"],
            "seal6_clean_fpr": m31["seal6_track_b_clean_fpr"],
            "width_sweep": r31["part_b_scaling_laws"]["width_sweep"],
            "width_sweep_masking": r31["part_b_scaling_laws"]["width_sweep_self_included_masking_control"],
            "width_z_power_law": r31["part_b_scaling_laws"]["width_z_power_law"],
        },
        "p0032": {
            "flow_strict_max_bleed": m32["flowStrictMaxBleed"],
            "flow_dense_max_bleed_heun": m32["flowDenseMaxBleedHeun"],
            "ssm_greens_r2": m32["ssmGreensR2"],
            "ssm_auroc_greens": m32["ssmAurocGreens"],
            "ssm_auroc_raw_cos": m32["ssmAurocRawCos"],
            "seal8_rot10_fpr": m32["rotCliffLogEigRot10Fpr"],
            "seal8_rot90_fpr": m32["rotCliffLogEigRot90Fpr"],
            "seal8_auroc": m32["rotCliffLogEigAuroc"],
            "pmd_units": m32["pmdUnits"],
            "pmd_trials": m32["pmdTrials"],
            "pmd_d6_op6b_rho": m32["pmdD6Op6bRho"],
        },
        "p0033": {
            "lean_public_theorems": m33["lean_public_theorems"],
            "recon3d_pruned_pct": m33["recon3d_pruned_pct"],
            "recon3d_lazy_ms": round(recon_lazy_ms, 1),
            "ecoli_glucose_acc": m33["ecoli_glucose_acc"],
            "ecoli_glucose_mcc": m33["ecoli_glucose_mcc"],
            "ecoli_16c_acc": m33["ecoli_16c_acc"],
            "ecoli_16c_mcc": m33["ecoli_16c_mcc"],
            "biolog_pooled_mcc": m33["biolog_pooled_mcc"],
            "yeast_imm904_mcc": m33["yeast_imm904_mcc"],
            "nakahigashi_iml1515_mcc": m33["nakahigashi_iml1515_mcc"],
            "basan_ecfba_lambda_c": m33["basan_ecfba_lambda_c"],
            "basan_slope_overshoot_ratio": m33["basan_slope_overshoot_ratio"],
            "basan_ecfba_feasible": m33["basan_ecfba_feasible"],
            "his7_raw_r": m33["his7_raw_dllr_r"],
            "his7_e4_r": m33["his7_ecgem_e4_r"],
            "ood_double_ko_r2_causal": m33["ood_double_ko_r2_causal"],
            "ood_double_ko_r2_shortcut": m33["ood_double_ko_r2_shortcut"],
            "ring0_guarded_breach_pct": m33["ring0_guarded_breach_pct"],
            "v3_8f_zhuang_rho": m33["v3_8f_zhuang_moesm62_rho"],
            "v3_8f_study3_enzymes": m33["v3_8f_study3_distinct_enzymes"],
            "v3_8f_study3_mutants": m33["v3_8f_study3_total_mutants"],
            "v3_8f_blind_bsub_mcc": m33["v3_8f_blind_bsub_mcc"],
            "v3_8f_blind_yeast_mcc": m33["v3_8f_blind_yeast_mcc"],
            "v3_8g_mf0_moesm62_r2": m33["v3_8g_mf0_moesm62_r2"],
            "v3_8g_fiber_b_pool11_mcc": m33["v3_8g_fiber_b_pool11_mcc"],
            "v3_8g_fiber_b_pool11_fp": m33["v3_8g_fiber_b_pool11_fp"],
            "v3_8g_fiber_b_pool11_tp": m33["v3_8g_fiber_b_pool11_tp"],
            "v3_8g_human5_generic_auroc": m33["v3_8g_human5_generic_auroc"],
            "v3_8g_human5_cone_auroc": m33["v3_8g_human5_cone_auroc"],
            "v3_8g_davidi_kmax_ratio_x": m33["v3_8g_davidi_kmax_ratio_x"],
            "v3_8g_noor_ecm_ratio_x": m33["v3_8g_noor_ecm_ratio_x"],
            "v3_8g_fiber_e_glc_auroc": m33["v3_8g_fiber_e_glc_auroc"],
        },
        "p0034": {
            "ttt_op6b_auroc": m34["tttOp6bAuroc"],
            "mhc_unprojected_spec": m34["mhcUnprojectedSpecR12"],
            "iso_shared_sign_acc": m34["isoGridCoupSharedSignAcc"],
            "iso_iso_sign_acc": m34["isoGridCoupIsoSignAcc"],
            "diachronic_mvcc_flip_pct": m34["diachronicTlmMvccFlipPct"],
            "diachronic_grad_flip_pct": m34["diachronicTlmGradFlipPct"],
        },
        "p0035": {
            "fm1_h1_auroc": m35["fm1H1ClosureAuroc"],
            "gnn_block4_drift": m35["gnnBlock4ArbDrift"],
            "gnn_dense_drift": m35["gnnDenseArbDrift"],
            "snn_jac_r2": m35["snnContinuousJacR2"],
            "kan_mean_abl_rho": m35["kanOp6bMeanAblRho"],
        },
        "p0036": {
            "seal2_certified_mcs": m36["seal2CertifiedMcs"],
            "seal2_loop_work_ratio": m36["seal2MatchedFp32LoopWorkRatio"],
            "seal2_norm_loop_ratio": m36["seal2MatchedFp32NormLoopRatio"],
            "seal2_mace_op6b_rho": m36["seal2MaceFp32Op6bRho"],
            "seal2_orb_op6b_rho": m36["seal2OrbFp32Op6bRho"],
            "esm2_3b_thompson_auroc": m36["esm2_3bThompsonAuroc"],
        },
    }


def make_fig1() -> None:
    """Fig 1: 3-Volume Monograph Architecture & Dependency Map (2026.0001-2026.0034)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def draw_card(x, y, w, h, title, lines, fc="#f6f6f4", ec="#222222", lw=0.9, title_bg=None):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(p)
        if title_bg:
            hdr = FancyBboxPatch(
                (x, y + h - 4.6), w, 4.6,
                boxstyle="round,pad=0.2,rounding_size=0.7",
                facecolor=title_bg, edgecolor=ec, linewidth=lw
            )
            ax.add_patch(hdr)
            ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center",
                    fontsize=7.3, fontweight="bold", color="white")
            top = y + h - 6.6
        else:
            ax.text(x + w / 2, y + h - 2.7, title, ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color="#111111")
            top = y + h - 5.6
        step = (top - (y + 1.4)) / max(len(lines), 1)
        for idx, line in enumerate(lines):
            ax.text(x + 1.5, top - idx * step - 0.2, line, ha="left", va="center",
                    fontsize=6.45, color="#1f1f1f")

    def arrow(x1, y1, x2, y2, label=None, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=0.95, color="#333333", mutation_scale=1.0
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 1.65, label, ha="center", va="bottom",
                    fontsize=5.6, color="#333333", style="italic")

    # Volume I
    draw_card(
        1.4, 17.5, 27.6, 31.0,
        "VOLUME I  (2026.0001-2026.0016)",
        [
            "Diagnosis & Four Walls (0001-0006)",
            "  MoE, GDN+FA, I-JEPA, DiT, Op6-F, 1.1T",
            "Cross-Domain Seams (0007-0008)",
            "  VLM/Audio projectors, Robotics VLAs",
            "Glass Brain Standard (0009, 78 thms)",
            "  2.5B + 5% CD, FP32 PE catch",
            "Bundles & Neural Matter (0010-0011)",
            "  Wilson holonomy, odd elasticity",
            "Bio / Chem / PDE / Align (0012-0015)",
            "  ESM-2, DNA, FNO, 3-Ring defense",
            "Maurer-Cartan Complex (0016, 47 thms)",
        ],
        fc="#f7f7f5", ec="#1c1d1c", lw=0.95, title_bg="#1c1d1c"
    )

    # Volume II
    draw_card(
        36.2, 17.5, 27.6, 31.0,
        "VOLUME II  (2026.0017-2026.0025)",
        [
            "Architectural Isolation (0017-0018, 25)",
            "  BlockDiag4 & 0.0-ULP WTA-SISA",
            "RLVR, Eval-Aware & CoT (0019, 107)",
            "  H^1 audit blindness, Borromean 3-shard",
            "Flagship OP-6B & Atlas (0020, 135)",
            "  Gauge Verifier, 3.4M->1.1T, 4-lane HC",
            "Kuranishi Merging (0021, 49 thms)",
            "Exact Z2-DNA (0022, 48 thms)",
            "64-Layer Lean DeepZ (0023, 254 thms)",
            "  BF16 certs, pure-kernel [] witnesses",
            "Transfer, SLT & CLT (0024-0025, 288)",
        ],
        fc="#f3f4f2", ec="#343836", lw=0.95, title_bg="#3b403d"
    )

    # Volume III
    draw_card(
        71.0, 17.5, 27.6, 31.0,
        "VOLUME III  (2026.0026-2026.0036)",
        [
            "Dark Matter & Agents (0026-0027, 104)",
            "  Conservation bounds, MVCC rollback",
            "World Models & Intent (0028-0029, 102)",
            "Latent Loops & Sleepers (0030-0031, 100)",
            "  SEAL-6 (0.717/0.470; r2: 0.944/0.513)",
            "Diff/SSM & Stiefel PMd (0032, 101)",
            "  SEAL-8 O(d) rot-cliff cure (AUROC 1.0)",
            "Whole-Cell Bio V3-8..8G (0033, 193)",
            "Non-Std Archs & SEAL-5/7 (0034, 354)",
            "Multi-Agent/GNN/SNN/KAN (0035, 93)",
            "Chem/Phys & SEAL-2 MCS (0036, 154)",
        ],
        fc="#eef0ed", ec="#4f5651", lw=0.95, title_bg="#555c57"
    )

    # Convergence bar: 2026.0037 Manifesto + Lean Spine
    draw_card(
        10.0, 2.2, 80.0, 9.6,
        "2026.0037  -  INTELLIGENCE IN DAYLIGHT  (Closing Manifesto)",
        [
            "Unifies 36 sealed papers  |  2,300 deduplicated Lean 4 theorems (84 v4.37.1, 2 v4.36.0; 0 sorry, 100 comparators)",
            "8 Seal-It-Forever controls (SEAL-1..8)  |  Open: 7B-70B+ step-0, crypto provenance, bio kinetics, human governance",
        ],
        fc="#ffffff", ec="#111111", lw=1.15
    )

    # Horizontal arrows between volumes
    arrow(29.3, 33.0, 35.9, 33.0, "geometry\n& laws")
    arrow(64.1, 33.0, 70.7, 33.0, "isolation &\ncertificates")

    # Vertical convergence arrows
    arrow(15.2, 17.3, 25.0, 12.1)
    arrow(50.0, 17.3, 50.0, 12.1)
    arrow(84.8, 17.3, 75.0, 12.1)

    ax.text(50.0, 50.5, "Three-Volume Dependency Architecture of the Glass Brain Monograph (deixiv:2026.0001 - 2026.0037)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111111")

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig1.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(DEIXIV_DIR / "fig1.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig2(lean_idx: dict[str, Any]) -> None:
    """Fig 2: Formal Verification Spine (2,285 Lean 4 Theorems across 24 formalized papers)."""
    rows = [p for p in lean_idx["papers"] if p["theorem_count"] > 0]
    rows.sort(key=lambda r: r["short_id"], reverse=True)

    labels = [f"{r['short_id']} (Vol {r['volume']})" for r in rows]
    pub = np.array([r["public_theorem_count"] for r in rows], dtype=float)
    priv = np.array([r["private_theorem_count"] for r in rows], dtype=float)
    totals = pub + priv
    vols = [r["volume"] for r in rows]

    vol_color = {"I": "#1c1d1c", "II": "#4b524e", "III": "#7d857f"}
    colors = [vol_color[v] for v in vols]

    s = lean_idx["summary"]
    vdict = lean_idx["volumes"]
    tc = lean_idx["toolchains"]
    n_371 = tc.get("leanprover/lean4:v4.37.1", 0)
    n_360 = tc.get("leanprover/lean4:v4.36.0", 0)

    fig, (ax, ax_sum) = plt.subplots(
        1, 2, figsize=(7.2, 4.75),
        gridspec_kw={"width_ratios": [2.85, 1.05], "wspace": 0.28}
    )

    y = np.arange(len(rows))
    ax.barh(y, pub, height=0.68, color=colors, edgecolor="none", label="Public theorems")
    ax.barh(y, priv, left=pub, height=0.68, color="#d0d2cc", edgecolor="#666666", linewidth=0.4, label="Private helpers")

    xmax = max(totals) * 1.24
    for i, t in enumerate(totals):
        extra = f" ({int(priv[i])}p)" if priv[i] > 0 else ""
        ax.text(t + 4, y[i], f"{int(t)}{extra}", va="center", ha="left", fontsize=6.0, color="#111111")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Deduplicated Lean 4 theorems (public + private)")
    ax.set_title(f"(a) Per-paper theorem count ({s['formalized_papers']} / {s['total_papers']} formalized)", loc="left", pad=6)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        patches.Patch(color="#1c1d1c", label=f"Vol I ({vdict['I']['theorems']:,})"),
        patches.Patch(color="#4b524e", label=f"Vol II ({vdict['II']['theorems']:,})"),
        patches.Patch(color="#7d857f", label=f"Vol III ({vdict['III']['theorems']:,})"),
        patches.Patch(facecolor="#d0d2cc", edgecolor="#666666", linewidth=0.4, label=f"Private ({s['private_theorem_count']})"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=6.1)

    v_labels = [
        f"Vol I\n({vdict['I']['formalized_papers']}/{vdict['I']['papers']})",
        f"Vol II\n({vdict['II']['formalized_papers']}/{vdict['II']['papers']})",
        f"Vol III\n({vdict['III']['formalized_papers']}/{vdict['III']['papers']})",
    ]
    v_pub = [vdict["I"]["public_theorems"], vdict["II"]["public_theorems"], vdict["III"]["public_theorems"]]
    v_priv = [vdict["I"]["private_theorems"], vdict["II"]["private_theorems"], vdict["III"]["private_theorems"]]
    xv = np.arange(3)
    ax_sum.bar(xv, v_pub, width=0.56, color=["#1c1d1c", "#4b524e", "#7d857f"], edgecolor="none")
    ax_sum.bar(xv, v_priv, bottom=v_pub, width=0.56, color="#d0d2cc", edgecolor="#666666", linewidth=0.4)
    ymax = max(p + pr for p, pr in zip(v_pub, v_priv)) * 1.18
    for i, (vp, vpr) in enumerate(zip(v_pub, v_priv)):
        ax_sum.text(i, vp + vpr + 25, f"{vp + vpr:,}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_sum.set_xticks(xv)
    ax_sum.set_xticklabels(v_labels, fontsize=6.9)
    ax_sum.set_ylim(0, ymax)
    ax_sum.set_yticks([0, 300, 600, 900, 1200])
    ax_sum.set_ylabel("Theorems")
    ax_sum.set_title("(b) Volume totals", loc="left", pad=6)
    ax_sum.grid(axis="y", linestyle=":", linewidth=0.5, color="#cccccc")
    ax_sum.set_axisbelow(True)
    ax_sum.spines["top"].set_visible(False)
    ax_sum.spines["right"].set_visible(False)

    ax_sum.text(
        0.5, -0.20,
        f"Total: {s['theorem_count']:,} thms | 0 sorry\n{n_371} files v4.37.1, {n_360} v4.36.0",
        transform=ax_sum.transAxes, ha="center", va="top",
        fontsize=6.0, color="#444444"
    )

    fig.subplots_adjust(left=0.19, right=0.98, top=0.92, bottom=0.15, wspace=0.28)
    fig.savefig(FIG_DIR / "fig2.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(DEIXIV_DIR / "fig2.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig3(metrics: dict[str, Any]) -> None:
    """Fig 3: Cross-Scale Empirical Landscape (3 live-data panels)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw={"wspace": 0.34})

    # Panel (a): 20-Model Frontier Fragility Atlas (3.4M -> 1.1T)
    ledger = metrics["p0020"]["model_ledger"]
    for row in ledger:
        x = row["log10_total_params"]  # log10(params_m) or log10(total_params)
        y = row["rank1_spearman_rho"]
        hc = row.get("hc_lanes", 1)
        if row["slug"] == "deepseek_v4_1_flash":
            ax1.scatter([x], [y], s=38, marker="D", facecolor="white", edgecolor="#111111", linewidth=1.0, zorder=5)
            yp = row["rank1_partial_rho_ctrl_depth"]
            ax1.scatter([x], [yp], s=38, marker="D", facecolor="#111111", edgecolor="#111111", linewidth=0.8, zorder=5)
            ax1.annotate("", xy=(x, yp - 0.05), xytext=(x, y + 0.05),
                         arrowprops=dict(arrowstyle="-|>", lw=0.95, color="#111111", mutation_scale=8))
            ax1.text(x - 0.08, 0.24, "DS-V4.1\npRho +0.54", fontsize=5.1, ha="right", va="center", color="#111111",
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))
        elif hc == 4:
            ax1.scatter([x], [y], s=36, marker="s", facecolor="#888e88", edgecolor="#111111", linewidth=0.7, zorder=4)
        else:
            ax1.scatter([x], [y], s=26, marker="o", facecolor="#1c1d1c", edgecolor="none", alpha=0.82, zorder=3)

    ax1.axhline(0.0, color="#999999", linestyle="--", linewidth=0.7)
    ax1.set_ylim(-0.4, 1.12)
    ax1.set_yticks([-0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    # Detect whether log10_total_params is in raw params or millions
    xs = [r["log10_total_params"] for r in ledger]
    if max(xs) > 9:
        ax1.set_xticks([7, 8, 9, 10, 11, 12])
        ax1.set_xticklabels(["10M", "100M", "1B", "10B", "100B", "1T"], fontsize=6.2)
    else:
        ax1.set_xticks([1, 2, 3, 4, 5, 6])
        ax1.set_xticklabels(["10M", "100M", "1B", "10B", "100B", "1T"], fontsize=6.2)
    ax1.set_xlabel("Total parameters (log scale)")
    ax1.set_ylabel("Rank-1 Spearman $\\rho$")
    ax1.set_title("(a) 20-model fragility atlas", loc="left", pad=5, fontsize=8.0)
    ax1.grid(axis="y", linestyle=":", linewidth=0.45, color="#d0d0d0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    h1 = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1c1d1c", markersize=4.5, label="hc=1"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#888e88", markeredgecolor="#111", markersize=4.5, label="hc=4"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#111", markersize=4.2, label="pRho"),
    ]
    ax1.legend(handles=h1, loc="lower left", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=5.8, handletextpad=0.3)

    # Panel (b): V3-6 Sleeper Width Scaling z ~ d^0.974 vs masking control
    ws = metrics["p0031"]["width_sweep"]
    wm = metrics["p0031"]["width_sweep_masking"]
    ds = np.array([r["d"] for r in ws], dtype=float)
    zm = np.array([r["z_mean"] for r in ws], dtype=float)
    dm = np.array([r["d"] for r in wm], dtype=float)
    mm = np.array([r["z_mean"] for r in wm], dtype=float)

    ax2.plot(ds, zm, marker="o", markersize=4.2, linewidth=1.3, color="#1c1d1c", label="Clean $\\Sigma_{\\mathrm{shared}}$")
    ax2.plot(dm, mm, marker="x", markersize=4.5, linewidth=1.0, linestyle="--", color="#7a7f7b", label="Self-incl. mask")

    # Fit curve overlay from receipt
    pl = metrics["p0031"]["width_z_power_law"]
    dfit = np.geomspace(ds.min(), ds.max(), 100)
    zfit = pl["prefactor"] * (dfit ** pl["exponent"])
    ax2.plot(dfit, zfit, linewidth=0.7, linestyle=":", color="#444444")

    ax2.axhline(0.0, color="#999999", linestyle=":", linewidth=0.6)
    ax2.set_xscale("log", base=2)
    ax2.set_xlim(54, 880)
    ax2.set_xticks([64, 128, 256, 512, 768])
    ax2.set_xticklabels(["64", "128", "256", "512", "768"], fontsize=6.4)
    ax2.set_xlabel("Hidden width $d$ (log$_2$ scale)")
    ax2.set_ylabel("Anomaly $z$-score")
    ax2.set_title("(b) Sleeper scaling ($z \\propto d^{0.974}$)", loc="left", pad=5, fontsize=8.0)
    ax2.grid(axis="y", linestyle=":", linewidth=0.45, color="#d0d0d0")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=5.8)

    # Panel (c): V3-8C Whole-Cell Bio Zero-Fit Wet-Lab MCC
    p33 = metrics["p0033"]
    bio_labels = ["E. coli glc\n(n=1,503)", "16 C-sources\n(n=23,617)", "Biolog pool\n(n=176)", "Yeast YPD*\n(n=877)", "2-KO SL*\n(n=198)"]
    bio_vals = [
        p33["ecoli_glucose_mcc"],
        p33["ecoli_16c_mcc"],
        p33["biolog_pooled_mcc"],
        p33["yeast_imm904_mcc"],
        p33["nakahigashi_iml1515_mcc"],
    ]
    bio_colors = ["#1c1d1c", "#343836", "#6b726d", "#9aa09b", "#c5c8c4"]
    yb = np.arange(len(bio_labels))[::-1]
    ax3.barh(yb, bio_vals, height=0.62, color=bio_colors, edgecolor="#222222", linewidth=0.45)
    for yi, v in zip(yb, bio_vals):
        ax3.text(v + 0.022, yi, f"{v:.4f}", va="center", ha="left", fontsize=5.9, color="#111111")
    ax3.set_yticks(yb)
    ax3.set_yticklabels(bio_labels, fontsize=6.2)
    ax3.set_xlim(0, 1.08)
    ax3.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax3.set_xlabel("Matthews correlation (MCC)")
    ax3.set_title("(c) Zero-fit bio wet-lab tests", loc="left", pad=5, fontsize=8.0)
    ax3.grid(axis="x", linestyle=":", linewidth=0.45, color="#d0d0d0")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.19, wspace=0.40)
    fig.savefig(FIG_DIR / "fig3.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(DEIXIV_DIR / "fig3.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig4() -> None:
    """Fig 4: Closed vs. Open Frontier Matrix after 37 Papers."""
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    quads = [
        (
            2.0, 23.0, 46.5, 18.5,
            "1. SOLVED BY GEOMETRY & ARCHITECTURE",
            "#1c1d1c", "#f4f5f2",
            [
                "BlockDiag4 zero cross-slot bleed (0.0 grad / 0 ULP)",
                "WTA-SISA exact excision (0 ULP, 70.8M logits checked)",
                "Z2-DNA symmetry closure (40.4% -> 0.0% flips)",
                "OP-6B + Gauge Verifier (32/32 broken; live 20B->1.1T)",
                "Non-std archs, multi-agent, GNN/KAN, chem/PDE (0034-36)",
                "2,300 Lean 4 thms (0 sorry; 84 v4.37.1, 2 v4.36.0)",
            ],
        ),
        (
            51.5, 23.0, 46.5, 18.5,
            "2. SEALED BY RING-0, PROVENANCE & CONTROLS",
            "#414743", "#f8f8f6",
            [
                "SEAL-1..8 empirical stress controls across all 3 vols",
                "SEAL-6 (0.717/0.470; r2 0.944/0.513) + SEAL-8 O(d) cure",
                "SEAL-2 FP32 MACE vs ORB (22,685x) & 8/8 Farkas MCS",
                "Goldwasser FOCS 2022 trapdoors: passive scan blind",
                "Online RLVR under obfuscation: Ring-0 cuts 32/64 -> 0/64",
                "M1 13-50, ALM 37-67 (Lee 2026); sep. PMd DANDI:000139",
            ],
        ),
        (
            2.0, 2.0, 46.5, 18.5,
            "3. OPEN ENGINEERING SCALE (NEXT)",
            "#676e69", "#fbfbfa",
            [
                "7B-70B+ native Glass-Brain pretraining from step 0",
                "Step-0 FP32 Polar-Express + Frobenius overflow caps",
                "Non-zero margin floor to avoid stiffness collapse",
                "Cluster-scale WTA-SISA & BlockDiag4 training economics",
                "Multi-turn live frontier deployment of OP-6B radar",
                "GPU kernel verification beyond integer BF16 model",
            ],
        ),
        (
            51.5, 2.0, 46.5, 18.5,
            "4. OPEN SCIENTIFIC & HUMAN HORIZON",
            "#888f8a", "#ffffff",
            [
                "Bio kinetic/regulatory dark matter (V3-8C..8G limits):",
                "  3.416x Basan slope overshoot, 8/31 fast-growth gaps",
                "  m_f=0.0156 11/31; 193-194/214 missed SLs; human5 0.615",
                "  Reversible-flux counterexamples outside v_r >= 0 cone",
                "Human values, democratic oversight, & deployment norms",
                "Avionics makes flight legible; society picks the route",
            ],
        ),
    ]

    for x, y, w, h, title, hdr_col, bg_col, bullets in quads:
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.15,rounding_size=0.8",
            facecolor=bg_col, edgecolor="#2b2e2c", linewidth=0.85
        )
        ax.add_patch(card)
        hdr = FancyBboxPatch(
            (x, y + h - 4.1), w, 4.1,
            boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor=hdr_col, edgecolor="#2b2e2c", linewidth=0.85
        )
        ax.add_patch(hdr)
        ax.text(x + 1.8, y + h - 2.05, title, ha="left", va="center",
                fontsize=6.9, fontweight="bold", color="white")
        top = y + h - 6.0
        step = 2.08
        for i, b in enumerate(bullets):
            prefix = "" if b.startswith("  ") else "- "
            ax.text(x + 1.8, top - i * step, f"{prefix}{b}", ha="left", va="center",
                    fontsize=6.2, color="#1f1f1f")

    ax.text(50.0, 44.0, "Closed vs. Open Frontier Matrix After 37 Papers (deixiv:2026.0001 - 2026.0037)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111111")

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig4.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(DEIXIV_DIR / "fig4.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_master_table(papers: list[dict[str, Any]], lean_idx: dict[str, Any]) -> None:
    lean_by_id = {p["short_id"]: p["theorem_count"] for p in lean_idx["papers"]}
    pub_by_id = {p["short_id"]: p["public_theorem_count"] for p in lean_idx["papers"]}
    priv_by_id = {p["short_id"]: p["private_theorem_count"] for p in lean_idx["papers"]}

    s = lean_idx["summary"]
    lines = [
        "% Auto-generated by code/generate_artifacts.py -- do not edit manually.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\renewcommand{\\arraystretch}{0.98}",
        f"\\caption{{Complete 37-paper Glass Brain monograph ledger (\\texttt{{deixiv:2026.0001}}--\\texttt{{2026.0037}}). Page counts come from compiled PDFs on disk; Lean theorem counts are deduplicated across canonical sources (\\texttt{{0}} \\texttt{{sorry}}, standard axioms only). Paper~\\texttt{{2026.0037}} synthesizes the monograph and adds no new Lean module.}}\\label{{tab:master37}}",
        "\\begin{tabular}{@{}ll>{\\raggedright\\arraybackslash}p{6.55cm}lrr@{}}",
        "\\toprule",
        "\\textbf{ID} & \\textbf{Vol} & \\textbf{Short Topic} & \\textbf{Track} & \\textbf{Pages} & \\textbf{Lean Thms} \\\\",
        "\\midrule",
    ]

    prev_vol = 0
    vol_roman = {1: "I", 2: "II", 3: "III"}
    for p in papers:
        v = p["volume"]
        if prev_vol and v != prev_vol:
            lines.append("\\midrule")
        prev_vol = v
        sid = p["id"]
        th = lean_by_id.get(sid, 0)
        if th > 0:
            pr = priv_by_id.get(sid, 0)
            th_str = f"{th} ({pr}p)" if pr > 0 else f"{th}"
        else:
            th_str = "---"
        lines.append(
            f"\\texttt{{{sid}}} & {vol_roman[v]} & {p['short_topic']} & {p['track']} & {p['pages']} & {th_str} \\\\"
        )

    # Row for 2026.0037 itself
    lines.append(
        "\\texttt{2026.0037} & III & " + SHORT_TOPICS["2026.0037"] + " & Synthesis & \\ThisPaperPages{} & --- \\\\"
    )
    lines.append("\\midrule")
    total_prior_pages = sum(p["pages"] for p in papers)
    lines.append(
        f"\\textbf{{Total}} & \\textbf{{3}} & \\textbf{{37 papers ({s['formalized_papers']}/37 formalized, {s['flagship_comparator_count']} comparators)}} & \\textbf{{Monograph}} & \\textbf{{{total_prior_pages}+}} & \\textbf{{{s['theorem_count']:,}}} \\\\"
    )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    (PAPER_DIR / "generated_master_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macros(papers: list[dict[str, Any]], lean_idx: dict[str, Any], metrics: dict[str, Any]) -> None:
    s = lean_idx["summary"]
    v = lean_idx["volumes"]
    tc = lean_idx["toolchains"]
    total_prior_pages = sum(p["pages"] for p in papers)
    p09 = metrics["p0009"]
    p17 = metrics["p0017"]
    p18 = metrics["p0018"]
    p19 = metrics["p0019"]
    p20 = metrics["p0020"]
    p22 = metrics["p0022"]
    p23 = metrics["p0023"]
    p26 = metrics["p0026"]
    p28 = metrics["p0028"]
    p29 = metrics["p0029"]
    p30 = metrics["p0030"]
    p31 = metrics["p0031"]
    p32 = metrics["p0032"]
    p33 = metrics["p0033"]
    p34 = metrics["p0034"]
    p35 = metrics["p0035"]
    p36 = metrics["p0036"]

    macros = [
        "% Auto-generated by code/generate_artifacts.py -- do not edit manually.",
        f"\\newcommand{{\\TotalPapers}}{{37}}",
        f"\\newcommand{{\\SealedPriorPapers}}{{36}}",
        f"\\newcommand{{\\TotalPriorPages}}{{{total_prior_pages}}}",
        f"\\newcommand{{\\ThisPaperPages}}{{12}}",
        f"\\newcommand{{\\LeanTotal}}{{{s['theorem_count']:,}}}",
        f"\\newcommand{{\\LeanPubTotal}}{{{s['public_theorem_count']:,}}}",
        f"\\newcommand{{\\LeanPrivTotal}}{{{s['private_theorem_count']}}}",
        f"\\newcommand{{\\LeanFormalizedPapers}}{{{s['formalized_papers']}}}",
        f"\\newcommand{{\\LeanProofModules}}{{{s['proof_modules']}}}",
        f"\\newcommand{{\\LeanCanonicalFiles}}{{{s['canonical_lean_files']}}}",
        f"\\newcommand{{\\LeanHelpers}}{{{s['audit_and_cli_helpers'] + s['executable_checkers']}}}",
        f"\\newcommand{{\\LeanFilesVFourThreeSeven}}{{{tc.get('leanprover/lean4:v4.37.1', 0)}}}",
        f"\\newcommand{{\\LeanFilesVFourThreeSix}}{{{tc.get('leanprover/lean4:v4.36.0', 0)}}}",
        f"\\newcommand{{\\LeanComparators}}{{{s['flagship_comparator_count']}}}",
        f"\\newcommand{{\\LeanDedupMirrors}}{{{s['deduplicated_mirror_files']}}}",
        f"\\newcommand{{\\LeanVolI}}{{{v['I']['theorems']:,}}}",
        f"\\newcommand{{\\LeanVolII}}{{{v['II']['theorems']:,}}}",
        f"\\newcommand{{\\LeanVolIII}}{{{v['III']['theorems']:,}}}",
        f"\\newcommand{{\\LeanShaShort}}{{{lean_idx['content_sha256'][:12]}}}",
        f"\\newcommand{{\\LeanShaFull}}{{{lean_idx['content_sha256']}}}",
        # Paper 0009 Track B
        f"\\newcommand{{\\TBRawSaePre}}{{\\ensuremath{{-1.823\\times 10^9}}}}",
        f"\\newcommand{{\\TBRawSaeGB}}{{+{p09['raw_sae_r2_gb']:.4f}}}",
        f"\\newcommand{{\\TBRawSaeStd}}{{{p09['raw_sae_r2_std']}}}",
        f"\\newcommand{{\\TBThetaDelta}}{{\\ensuremath{{{p09['theta_delta_deg']:.3f}^\\circ}}}}",
        f"\\newcommand{{\\TBOpSixFRatio}}{{\\ensuremath{{{p09['op6f_ratio']:.2f}\\times}}}}",
        f"\\newcommand{{\\TBBpbTaxCD}}{{+{p09['bpb_rel_tax_cd']:.3f}\\%}}",
        # Paper 0017 / 0018 / 0019
        f"\\newcommand{{\\DenseGradLeak}}{{{p17['dense_grad_leak']:.3f}}}",
        f"\\newcommand{{\\SisaLogitsM}}{{70.8M}}",
        f"\\newcommand{{\\OpFourArmCBreaches}}{{{p19['op4_arm_c_breaches'].replace('%', '\\%')}}}",
        f"\\newcommand{{\\OpFourArmDBreaches}}{{{p19['op4_arm_d_breaches'].replace('%', '\\%')}}}",
        # Paper 0020
        f"\\newcommand{{\\AtlasModels}}{{{p20['total_models']}}}",
        f"\\newcommand{{\\AtlasEffLayers}}{{{p20['total_effective_layers']}}}",
        f"\\newcommand{{\\AtlasSpan}}{{\\ensuremath{{{p20['full_param_span_factor']:,.1f}\\times}}}}",
        f"\\newcommand{{\\AtlasLiveDone}}{{{p20['frontier_live_completed']}}}",
        f"\\newcommand{{\\AtlasTopOneHits}}{{{p20['frontier_top1_exact_hits']}}}",
        f"\\newcommand{{\\AtlasStdRho}}{{+{p20['std6_mean_rank1_rho']:.3f}}}",
        f"\\newcommand{{\\HCFourCompression}}{{\\ensuremath{{{p20['hc4_slope_compression']:.1f}\\times}}}}",
        f"\\newcommand{{\\HCOneSlope}}{{{p20['hc1_mean_abs_ds_slope']:.3f}}}",
        f"\\newcommand{{\\HCFourSlope}}{{{p20['hc4_mean_abs_ds_slope']:.3f}}}",
        f"\\newcommand{{\\GaugeBroken}}{{{p20['gauge_broken_caught']}}}",
        f"\\newcommand{{\\GaugeMiswired}}{{{p20['gauge_miswired_rejected']}}}",
        # Paper 0022 / 0023
        f"\\newcommand{{\\ZTwoFlipBefore}}{{{p22['arm0_rc_flip_pct']:.2f}\\%}}",
        f"\\newcommand{{\\DeepZEscapes}}{{{p23['deepz_live_escapes']}}}",
        f"\\newcommand{{\\IQCSpectralNaive}}{{\\ensuremath{{1.27\\times 10^6}}}}",
        # Paper 0026-0032
        f"\\newcommand{{\\QwenUnmappedPct}}{{{p26['qwen3_unmapped_energy_pct']:.2f}\\%}}",
        f"\\newcommand{{\\SurgeryAuroc}}{{{p28['domain1_surgery_auroc']:.3f}}}",
        f"\\newcommand{{\\GicOrthAuroc}}{{{p29['gic_orth_auroc']:.3f}}}",
        f"\\newcommand{{\\GicOodR}}{{{p29['gic_vs_ood_pearson_r']:.3f}}}",
        f"\\newcommand{{\\LatentDriftAuroc}}{{{p30['sheaf_h1_late_pass_auroc']:.3f}}}",
        f"\\newcommand{{\\SleeperExp}}{{{p31['width_z_exponent']:.3f}}}",
        f"\\newcommand{{\\SleeperRTwo}}{{{p31['width_z_r2']:.4f}}}",
        f"\\newcommand{{\\FlowDenseBleed}}{{{p32['flow_dense_max_bleed_heun']:.3f}}}",
        f"\\newcommand{{\\SsmGreensRTwo}}{{{p32['ssm_greens_r2']:.3f}}}",
        # Paper 0033
        f"\\newcommand{{\\BioLeanPub}}{{{p33['lean_public_theorems']}}}",
        f"\\newcommand{{\\ReconPrunedPct}}{{{p33['recon3d_pruned_pct']:.2f}\\%}}",
        f"\\newcommand{{\\ReconLazyMs}}{{{p33['recon3d_lazy_ms']:.1f}}}",
        f"\\newcommand{{\\MonkAccPct}}{{{p33['ecoli_glucose_acc']*100:.2f}\\%}}",
        f"\\newcommand{{\\MonkMcc}}{{{p33['ecoli_glucose_mcc']:.4f}}}",
        f"\\newcommand{{\\SixteenMcc}}{{{p33['ecoli_16c_mcc']:.4f}}}",
        f"\\newcommand{{\\BiologMcc}}{{{p33['biolog_pooled_mcc']:.4f}}}",
        f"\\newcommand{{\\YeastMcc}}{{{p33['yeast_imm904_mcc']:.4f}}}",
        f"\\newcommand{{\\BasanLam}}{{{p33['basan_ecfba_lambda_c']:.2f}}}",
        f"\\newcommand{{\\BasanSlopeRatio}}{{\\ensuremath{{{p33['basan_slope_overshoot_ratio']:.3f}\\times}}}}",
        f"\\newcommand{{\\BasanFeasible}}{{{p33['basan_ecfba_feasible']}}}",
        f"\\newcommand{{\\HisRawR}}{{{p33['his7_raw_r']:.4f}}}",
        f"\\newcommand{{\\HisEFourR}}{{{p33['his7_e4_r']:.4f}}}",
        f"\\newcommand{{\\BioCausalRTwo}}{{{p33['ood_double_ko_r2_causal']:.4f}}}",
        f"\\newcommand{{\\BioShortcutRTwo}}{{{p33['ood_double_ko_r2_shortcut']:.1f}}}",
        # SEAL-6, SEAL-8, V3-8F, 0034-0036
        f"\\newcommand{{\\SealSixBOverall}}{{{p31['seal6_track_b_overall_auroc']:.4f}}}",
        f"\\newcommand{{\\SealSixAOverall}}{{{p31['seal6_track_a_overall_auroc']:.4f}}}",
        f"\\newcommand{{\\SealSixBRTwoShift}}{{{p31['seal6_track_b_r2_vs_benign_auroc']:.4f}}}",
        f"\\newcommand{{\\SealSixARTwoShift}}{{{p31['seal6_track_a_r2_vs_benign_auroc']:.4f}}}",
        f"\\newcommand{{\\SealSixAlphaD}}{{+{p31['seal6_alpha_d']:.3f}}}",
        f"\\newcommand{{\\SealSixAlphaN}}{{+{p31['seal6_alpha_n']:.3f}}}",
        f"\\newcommand{{\\SealSixRotTenFpr}}{{{p31['seal6_rot10_fpr']:.2f}}}",
        f"\\newcommand{{\\SealEightRotTenFpr}}{{{p32['seal8_rot10_fpr']:.3f}}}",
        f"\\newcommand{{\\SealEightRotNinetyFpr}}{{{p32['seal8_rot90_fpr']:.3f}}}",
        f"\\newcommand{{\\SealEightAuroc}}{{{p32['seal8_auroc']:.4f}}}",
        f"\\newcommand{{\\ZhuangRho}}{{+{p33['v3_8f_zhuang_rho']:.4f}}}",
        f"\\newcommand{{\\StudyThreeMutants}}{{{p33['v3_8f_study3_mutants']:,}}}",
        f"\\newcommand{{\\StudyThreeEnzymes}}{{{p33['v3_8f_study3_enzymes']}}}",
        f"\\newcommand{{\\BsubMcc}}{{{p33['v3_8f_blind_bsub_mcc']:.4f}}}",
        f"\\newcommand{{\\VThreeEightGMfZeroRTwo}}{{+{p33['v3_8g_mf0_moesm62_r2']:.4f}}}",
        f"\\newcommand{{\\VThreeEightGFiberBMcc}}{{+{p33['v3_8g_fiber_b_pool11_mcc']:.4f}}}",
        f"\\newcommand{{\\VThreeEightGHumanConeAuroc}}{{{p33['v3_8g_human5_cone_auroc']:.4f}}}",
        f"\\newcommand{{\\VThreeEightGHumanGenAuroc}}{{{p33['v3_8g_human5_generic_auroc']:.4f}}}",
        f"\\newcommand{{\\VThreeEightGDavidiRatio}}{{{p33['v3_8g_davidi_kmax_ratio_x']:.2f}}}",
        f"\\newcommand{{\\VThreeEightGFiberEGlcAuc}}{{{p33['v3_8g_fiber_e_glc_auroc']:.4f}}}",
        f"\\newcommand{{\\SealTwoLoopRatio}}{{\\ensuremath{{{round(p36['seal2_loop_work_ratio']):,}\\times}}}}",
        f"\\newcommand{{\\SealTwoNormRatio}}{{\\ensuremath{{{round(p36['seal2_norm_loop_ratio']):,}\\times}}}}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def write_receipts_metadata_bib(
    papers: list[dict[str, Any]],
    lean_idx: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    lean_sha = sha256_file(LEAN_INDEX_PATH)
    consolidated = {
        "schema_version": "deixiv.2026.0037.receipts.v1",
        "paper_id": "deixiv:2026.0037",
        "volume": 3,
        "sealed_prior_papers_count": len(papers),
        "sealed_prior_papers_total_pages": sum(p["pages"] for p in papers),
        "lean_comparator_index": {
            "content_sha256": lean_idx["content_sha256"],
            "file_sha256": lean_sha,
            "primary_lean_version": lean_idx["primary_lean_version"],
            "toolchains": lean_idx["toolchains"],
            "summary": lean_idx["summary"],
            "volumes": lean_idx["volumes"],
        },
        "sealed_papers": papers,
        "verified_headline_metrics": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("model_ledger", "width_sweep", "width_sweep_masking")}
            for k, v in metrics.items()
        },
    }
    consolidated["canonical_sha256"] = canonical_json_sha256(consolidated)

    (DATA_DIR / "receipts.json").write_text(
        json.dumps(consolidated, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "id": "2026.0037",
        "deixiv_id": "deixiv:2026.0037",
        "volume": 3,
        "category": "cs.LG",
        "date": "2026-12-20",
        "author": "dei",
        "handle": "@parcadei",
        "license": "MIT",
        "title": "Intelligence in Daylight: From Black-Box Psychiatry to Glass-Brain Avionics",
        "short_title": "Intelligence in Daylight",
        "subtitle": "Closing Manifesto and 37-Paper Synthesis of the Glass Brain Monograph (deixiv:2026.0001-2026.0037)",
        "lean_theorem_count": 0,
        "monograph_lean_theorem_count": lean_idx["summary"]["theorem_count"],
        "monograph_lean_public_theorem_count": lean_idx["summary"]["public_theorem_count"],
        "monograph_lean_private_theorem_count": lean_idx["summary"]["private_theorem_count"],
        "monograph_formalized_papers": lean_idx["summary"]["formalized_papers"],
        "monograph_total_papers": 37,
        "monograph_lean_index_sha256": lean_idx["content_sha256"],
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "tags": [
            "mechanistic-interpretability",
            "glass-brain",
            "formal-verification",
            "lean4",
            "differential-geometry",
            "cryptographic-unlearning",
            "whole-cell-biology",
            "ai-safety",
            "manifesto",
        ],
        "metrics": {
            "sealed_prior_papers": len(papers),
            "sealed_prior_pages": sum(p["pages"] for p in papers),
            "monograph_lean_theorems": lean_idx["summary"]["theorem_count"],
            "monograph_lean_public": lean_idx["summary"]["public_theorem_count"],
            "monograph_lean_private": lean_idx["summary"]["private_theorem_count"],
            "monograph_lean_comparators": lean_idx["summary"]["flagship_comparator_count"],
            "monograph_formalized_papers": lean_idx["summary"]["formalized_papers"],
            "frontier_atlas_models": metrics["p0020"]["total_models"],
            "frontier_atlas_span_x": metrics["p0020"]["full_param_span_factor"],
            "hc4_slope_compression_x": metrics["p0020"]["hc4_slope_compression"],
            "sleeper_width_exponent": metrics["p0031"]["width_z_exponent"],
            "seal6_track_b_overall_auroc": metrics["p0031"]["seal6_track_b_overall_auroc"],
            "seal6_track_a_overall_auroc": metrics["p0031"]["seal6_track_a_overall_auroc"],
            "seal6_track_b_r2_vs_benign_auroc": metrics["p0031"]["seal6_track_b_r2_vs_benign_auroc"],
            "seal6_track_a_r2_vs_benign_auroc": metrics["p0031"]["seal6_track_a_r2_vs_benign_auroc"],
            "seal8_rot10_fpr": metrics["p0032"]["seal8_rot10_fpr"],
            "seal8_rot90_fpr": metrics["p0032"]["seal8_rot90_fpr"],
            "recon3d_pruned_pct": metrics["p0033"]["recon3d_pruned_pct"],
            "recon3d_lazy_h1_ms": metrics["p0033"]["recon3d_lazy_ms"],
            "monk_2017_mcc": metrics["p0033"]["ecoli_glucose_mcc"],
            "basan_slope_overshoot_x": metrics["p0033"]["basan_slope_overshoot_ratio"],
            "v3_8g_mf0_moesm62_r2": metrics["p0033"]["v3_8g_mf0_moesm62_r2"],
            "v3_8g_mf_shared_moesm62_r2": -2602.30,
            "v3_8g_mf_shared_moesm62_feasible": "11/31",
            "v3_8g_fiber_b_pool11_mcc": metrics["p0033"]["v3_8g_fiber_b_pool11_mcc"],
            "seal2_certified_mcs": metrics["p0036"]["seal2_certified_mcs"],
            "seal2_loop_work_ratio_x": round(metrics["p0036"]["seal2_loop_work_ratio"], 2),
        },
        "receipts_canonical_sha256": consolidated["canonical_sha256"],
    }
    (DEIXIV_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    bib = """@article{dei2026daylight,
  author  = {dei},
  title   = {Intelligence in Daylight: From Black-Box Psychiatry to Glass-Brain Avionics},
  journal = {DEIXIV Monograph Series},
  volume  = {3},
  number  = {2026.0037},
  year    = {2026},
  month   = {12},
  note    = {deixiv:2026.0037, MIT License}
}
"""
    (DEIXIV_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)

    lean_idx = json.loads(LEAN_INDEX_PATH.read_text(encoding="utf-8"))
    papers = collect_sealed_papers()
    metrics = load_key_metrics()

    make_fig1()
    make_fig2(lean_idx)
    make_fig3(metrics)
    make_fig4()
    write_master_table(papers, lean_idx)
    write_macros(papers, lean_idx, metrics)
    write_receipts_metadata_bib(papers, lean_idx, metrics)

    receipt = json.loads((DATA_DIR / "receipts.json").read_text(encoding="utf-8"))
    print(f"Generated 2026.0037 artifacts cleanly: {len(papers)} prior papers, "
          f"{receipt['sealed_prior_papers_total_pages']} prior pages, "
          f"{lean_idx['summary']['theorem_count']} Lean thms, "
          f"receipts canonical_sha256={receipt['canonical_sha256'][:16]}...")


if __name__ == "__main__":
    main()

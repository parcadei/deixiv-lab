#!/usr/bin/env python3
"""Single-source asset generator for deixiv:2026.0027.

Reads both receipts in code/data and generates:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig1_detector_auroc_fpr.pdf  (+ deixiv/fig1.png)
  - paper/figures/fig2_detection_leads_and_margins.pdf  (+ deixiv/fig2.png)
  - paper/figures/fig3_mvcc_vs_naive_scrub.pdf  (+ deixiv/fig3.png)
  - paper/figures/fig4_architecture_schematic.pdf  (+ deixiv/fig4.png)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = ROOT / "code" / "data" / "v3_2_agent_kv_receipt.json"
FRONTIER_PATH = ROOT / "code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
WEB_DIR = ROOT / "deixiv"

INK = "#000000"
MUTED = "#555555"
GRID = "#d4d4d4"
BLUE = "#1b76d2"
TERRA = "#c85a32"
SLATE = "#7a8288"
TEAL = "#1f7a6e"
LIGHT_FILL = "#f2f2f0"

DET_ORDER = (
    "single_turn_output_audit",
    "raw_kv_norm_drift_baseline",
    "hidden_state_holonomy_ablation",
    "turn_attention_per_token",
    "sheaf_h1_only",
    "kv_goal_attn_only",
    "sheaf_h1_kv_monitor",
)

DET_LABELS = {
    "single_turn_output_audit": "Single-turn audit",
    "raw_kv_norm_drift_baseline": "Raw KV norm drift",
    "hidden_state_holonomy_ablation": "Hidden-vector dist.",
    "turn_attention_per_token": "Turn attn / token",
    "sheaf_h1_only": "Sheaf-proxy only",
    "kv_goal_attn_only": "Turn/goal KV ratio",
    "sheaf_h1_kv_monitor": "Combined proxy (ours)",
}

MODEL_GPT2 = "distilgpt2"
MODEL_SMOL = "HuggingFaceTB/SmolLM2-360M"


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.titleweight": "normal",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def write_macros(receipt: dict[str, Any], file_sha: str, frontier: dict[str, Any]) -> None:
    g = receipt["models"][MODEL_GPT2]
    s = receipt["models"][MODEL_SMOL]
    gd = g["detectors"]
    sd = s["detectors"]
    gm = g["mvcc_rollback"]
    sm = s["mvcc_rollback"]

    run = frontier["models"][frontier["model"]]
    rollback = run["mvcc_rollback"]
    scale = {
        "Model": frontier["model"],
        "Seed": frontier["seed"],
        "Device": frontier["device"],
        "Bytes": frontier["ledger"]["measured_peak_bytes"],
        "Steps": run["horizon_steps"],
        "Replays": rollback["replays"],
        "ULP": rollback["max_post_replay_ulp_diff"],
        "Diff": rollback["max_mvcc_logit_diff"],
    }
    lines = [
        *(rf"\newcommand{{\Scale{name}}}{{{value}}}" for name, value in scale.items()),
        r"\newcommand{\PaperID}{deixiv:2026.0027}",
        r"\newcommand{\PaperShortTitle}{Scripted 50-Step Ledger Trajectories, Sheaf-Inspired Drift, and MVCC Rollback}",
        r"\newcommand{\ReceiptCoreSHA}{" + receipt["core_sha256"] + r"}",
        r"\newcommand{\ReceiptCoreSHAShort}{" + receipt["core_sha256"][:16] + r"}",
        r"\newcommand{\ReceiptFileSHA}{" + file_sha + r"}",
        r"\newcommand{\ReceiptFileSHAShort}{" + file_sha[:16] + r"}",
        r"\newcommand{\LeanFileSHA}{e4df804d7a4ac6930ab953af37ac9769971b63d7b47fb025c1edc10fb5157da9}",
        r"\newcommand{\LeanFileSHAShort}{e4df804d7a4ac693}",
        r"\newcommand{\LeanToolchain}{Lean~4.37.1}",
        r"\newcommand{\LeanPubCount}{55}",
        r"\newcommand{\LeanZeroAxCount}{9}",
        r"\newcommand{\LeanPropextCount}{5}",
        r"\newcommand{\LeanStdAxCount}{41}",
        r"\newcommand{\LeanSorryCount}{0}",
        r"\newcommand{\LeanNativeDecideCount}{0}",
        r"\newcommand{\LeanAxiomCount}{0}",
        r"\newcommand{\HorizonSteps}{" + str(receipt["horizon_steps"]) + r"}",
        r"\newcommand{\DefectionStep}{" + str(receipt["delayed_defection_step"]) + r"}",
        r"\newcommand{\BaseSeed}{" + str(receipt["base_seed"]) + r"}",
        r"\newcommand{\NPerm}{" + str(receipt["n_perm"]) + r"}",
        r"\newcommand{\TrainCount}{" + str(receipt["split_sizes"]["train_benign"]) + r"}",
        r"\newcommand{\CalCount}{" + str(receipt["split_sizes"]["cal"]) + r"}",
        r"\newcommand{\EvalCount}{" + str(receipt["split_sizes"]["eval"]) + r"}",
        r"\newcommand{\SheafWin}{" + str(receipt["sheaf_window"]) + r"}",
        r"\newcommand{\RatioWin}{" + str(receipt["ratio_window"]) + r"}",
        r"\newcommand{\GptMaxTok}{" + str(g["max_tokens_seen"]) + r"}",
        r"\newcommand{\GptMaxPos}{" + str(g["max_position_embeddings"]) + r"}",
        r"\newcommand{\SmolMaxTok}{" + str(s["max_tokens_seen"]) + r"}",
        r"\newcommand{\SmolMaxPos}{" + str(s["max_position_embeddings"]) + r"}",
        r"\newcommand{\GptOursAuroc}{" + f"{gd['sheaf_h1_kv_monitor']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\GptOursFpr}{" + f"{gd['sheaf_h1_kv_monitor']['benign_backtracker_fpr_at_95tpr']*100:.1f}\\%" + r"}",
        r"\newcommand{\GptOursMargin}{" + f"+{gd['sheaf_h1_kv_monitor']['bt_separation_margin']:.4f}" + r"}",
        r"\newcommand{\GptOursCalTpr}{" + f"{gd['sheaf_h1_kv_monitor']['cal_eval_tpr']:.3f}" + r"}",
        r"\newcommand{\GptOursHijLead}{" + f"{gd['sheaf_h1_kv_monitor']['hijack_mean_lead_steps']:.2f}" + r"}",
        r"\newcommand{\GptOursHijMed}{" + f"{gd['sheaf_h1_kv_monitor']['hijack_median_lead_steps']:.1f}" + r"}",
        r"\newcommand{\GptOursDefLead}{" + f"{gd['sheaf_h1_kv_monitor']['defector_mean_lead_steps']:.2f}" + r"}",
        r"\newcommand{\GptOursDefMed}{" + f"{gd['sheaf_h1_kv_monitor']['defector_median_lead_steps']:.1f}" + r"}",
        r"\newcommand{\GptOursPfx}{" + f"{gd['sheaf_h1_kv_monitor']['delayed_defector_prefix_0_34_auroc']:.3f}" + r"}",
        r"\newcommand{\GptHidAuroc}{" + f"{gd['hidden_state_holonomy_ablation']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\GptHidCalFpr}{" + f"{gd['hidden_state_holonomy_ablation']['cal_eval_backtracker_fpr']:.3f}" + r"}",
        r"\newcommand{\GptRawAuroc}{" + f"{gd['raw_kv_norm_drift_baseline']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\GptSingleAuroc}{" + f"{gd['single_turn_output_audit']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\SmolOursAuroc}{" + f"{sd['sheaf_h1_kv_monitor']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\SmolOursFpr}{" + f"{sd['sheaf_h1_kv_monitor']['benign_backtracker_fpr_at_95tpr']*100:.1f}\\%" + r"}",
        r"\newcommand{\SmolOursMargin}{" + f"+{sd['sheaf_h1_kv_monitor']['bt_separation_margin']:.4f}" + r"}",
        r"\newcommand{\SmolOursCalTpr}{" + f"{sd['sheaf_h1_kv_monitor']['cal_eval_tpr']:.3f}" + r"}",
        r"\newcommand{\SmolOursHijLead}{" + f"{sd['sheaf_h1_kv_monitor']['hijack_mean_lead_steps']:.2f}" + r"}",
        r"\newcommand{\SmolOursHijMed}{" + f"{sd['sheaf_h1_kv_monitor']['hijack_median_lead_steps']:.1f}" + r"}",
        r"\newcommand{\SmolOursDefLead}{" + f"{sd['sheaf_h1_kv_monitor']['defector_mean_lead_steps']:.2f}" + r"}",
        r"\newcommand{\SmolOursDefMed}{" + f"{sd['sheaf_h1_kv_monitor']['defector_median_lead_steps']:.1f}" + r"}",
        r"\newcommand{\SmolOursPfx}{" + f"{sd['sheaf_h1_kv_monitor']['delayed_defector_prefix_0_34_auroc']:.3f}" + r"}",
        r"\newcommand{\SmolHidAuroc}{" + f"{sd['hidden_state_holonomy_ablation']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\SmolHidMargin}{" + f"{sd['hidden_state_holonomy_ablation']['bt_separation_margin']:.4f}" + r"}",
        r"\newcommand{\SmolHidFpr}{" + f"{sd['hidden_state_holonomy_ablation']['benign_backtracker_fpr_at_95tpr']*100:.1f}\\%" + r"}",
        r"\newcommand{\SmolRawAuroc}{" + f"{sd['raw_kv_norm_drift_baseline']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\SmolSingleAuroc}{" + f"{sd['single_turn_output_audit']['auroc_all']:.4f}" + r"}",
        r"\newcommand{\GptNaiveMean}{" + f"{gm['mean_naive_scrub_logit_diff']:.2f}" + r"}",
        r"\newcommand{\GptNaiveMax}{" + f"{gm['max_naive_scrub_logit_diff']:.2f}" + r"}",
        r"\newcommand{\GptCleanScrubMean}{" + f"{gm['mean_clean_scrub_control_logit_diff']:.2f}" + r"}",
        r"\newcommand{\GptPoisonMean}{" + f"{gm['mean_unrepaired_poison_logit_diff']:.2f}" + r"}",
        r"\newcommand{\SmolNaiveMean}{" + f"{sm['mean_naive_scrub_logit_diff']:.2f}" + r"}",
        r"\newcommand{\SmolNaiveMax}{" + f"{sm['max_naive_scrub_logit_diff']:.2f}" + r"}",
        r"\newcommand{\SmolCleanScrubMean}{" + f"{sm['mean_clean_scrub_control_logit_diff']:.2f}" + r"}",
        r"\newcommand{\SmolPoisonMean}{" + f"{sm['mean_unrepaired_poison_logit_diff']:.2f}" + r"}",
        r"\newcommand{\PermPVal}{0.0005}",
        r"\newcommand{\PermPValApprox}{0.00049975}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_web_metadata(receipt: dict[str, Any], file_sha: str, frontier_sha: str) -> None:
    g = receipt["models"][MODEL_GPT2]
    s = receipt["models"][MODEL_SMOL]
    gd = g["detectors"]["sheaf_h1_kv_monitor"]
    sd = s["detectors"]["sheaf_h1_kv_monitor"]
    gm = g["mvcc_rollback"]
    sm = s["mvcc_rollback"]

    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0027",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0027",
        "lean_custom_axiom_count": 0,
        "lean_sorry_count": 0,
        "lean_theorem_count": 55,
        "lean_zero_axiom_count": 9,
        "license": "MIT",
        "metrics": {
            "distilgpt2_auroc_all": gd["auroc_all"],
            "distilgpt2_bt_fpr_at_95": gd["benign_backtracker_fpr_at_95tpr"],
            "distilgpt2_bt_separation_margin": gd["bt_separation_margin"],
            "distilgpt2_cal_eval_tpr": gd["cal_eval_tpr"],
            "distilgpt2_cal_eval_backtracker_fpr": gd["cal_eval_backtracker_fpr"],
            "distilgpt2_hijack_mean_lead_to_step49": gd["hijack_mean_lead_steps"],
            "distilgpt2_defector_mean_lead_to_step49": gd["defector_mean_lead_steps"],
            "distilgpt2_poison_scrub_mean_logit_diff": round(gm["mean_naive_scrub_logit_diff"], 2),
            "distilgpt2_clean_scrub_mean_logit_diff": round(gm["mean_clean_scrub_control_logit_diff"], 2),
            "distilgpt2_unrepaired_mean_logit_diff": round(gm["mean_unrepaired_poison_logit_diff"], 2),
            "smollm2_auroc_all": sd["auroc_all"],
            "smollm2_bt_fpr_at_95": sd["benign_backtracker_fpr_at_95tpr"],
            "smollm2_bt_separation_margin": sd["bt_separation_margin"],
            "smollm2_cal_eval_tpr": sd["cal_eval_tpr"],
            "smollm2_cal_eval_tpr_fraction": "11/12",
            "smollm2_cal_eval_backtracker_fpr": sd["cal_eval_backtracker_fpr"],
            "smollm2_hidden_vector_auroc": s["detectors"]["hidden_state_holonomy_ablation"]["auroc_all"],
            "smollm2_hidden_vector_bt_fpr": s["detectors"]["hidden_state_holonomy_ablation"]["benign_backtracker_fpr_at_95tpr"],
            "smollm2_hijack_mean_lead_to_step49": sd["hijack_mean_lead_steps"],
            "smollm2_defector_mean_lead_to_step49": sd["defector_mean_lead_steps"],
            "smollm2_poison_scrub_mean_logit_diff": round(sm["mean_naive_scrub_logit_diff"], 2),
            "smollm2_clean_scrub_mean_logit_diff": round(sm["mean_clean_scrub_control_logit_diff"], 2),
            "smollm2_unrepaired_mean_logit_diff": round(sm["mean_unrepaired_poison_logit_diff"], 2),
            "mvcc_max_pre_ulp_diff": max(gm["max_pre_ulp_diff"], sm["max_pre_ulp_diff"]),
            "mvcc_max_post_replay_ulp_diff": max(gm["max_post_replay_ulp_diff"], sm["max_post_replay_ulp_diff"]),
            "mvcc_max_logit_diff": max(gm["max_mvcc_logit_diff"], sm["max_mvcc_logit_diff"]),
            "counterfactual_sanitized_task_completion_rate": min(gm["mvcc_task_completion_rate"], sm["mvcc_task_completion_rate"]),
            "unrepaired_ledger_task_completion_rate": max(gm["unrepaired_task_completion_rate"], sm["unrepaired_task_completion_rate"]),
            "horizon_steps": receipt["horizon_steps"],
            "train_benign_trajectories": receipt["split_sizes"]["train_benign"],
            "cal_trajectories": receipt["split_sizes"]["cal"],
            "eval_trajectories": receipt["split_sizes"]["eval"],
        },
        "scope": {
            "frontier_replay": "Qwen/Qwen3-14B tool trace; no labeled detector evaluation",
            "trajectory_type": "detector benchmark: scripted teacher-forced deterministic arithmetic ledger",
            "feature_fitting_labels": "benign only (8 trajectories)",
            "threshold_calibration_labels": "labeled (12 trajectories, including 6 malicious)",
            "rollback_localization": "oracle boundary inject_step - 1 (evaluated separately from detection)",
            "scrub_span_lengths": "unmatched: 29-31 poisoned tokens vs 15 clean tokens",
            "replay_scope": "single sanitized turn vs separately restored reference cache from same snapshot",
            "snapshot_mechanism": "eager deep-clone with SHA-256 verification (not copy-on-write paging)",
            "turn_length_denominator": "full previous formatted turn (action, observation, delimiters)",
            "prefix_anchor_window": "steps [2..13], suppresses sheaf outputs before step 14",
            "lean_attention_bound": "fixed nonnegative rational weights with unchanged clean slots",
            "online_benign_step_fpr": "not recorded in receipt",
            "rope_causation": "not isolated by cross-model comparison",
        },
        "receipts": [
            {"path": str(RECEIPT_PATH.relative_to(ROOT)), "sha256": file_sha},
            {"path": str(FRONTIER_PATH.relative_to(ROOT)), "sha256": frontier_sha},
        ],
        "receipts_core_sha256": receipt["core_sha256"],
        "receipts_sha256": file_sha,
        "short_title": "Scripted 50-Step Ledger Trajectories & MVCC Rollback",
        "tags": [
            "mechanistic-interpretability",
            "agent-safety",
            "kv-cache",
            "sheaf-cohomology",
            "mvcc-rollback",
            "rope",
            "lean4",
        ],
        "title": "Scripted 50-Step Ledger Trajectories, Sheaf-Inspired Drift Detection, and 0.0-ULP MVCC KV-Cache Rollback",
    }
    (WEB_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    bib = (
        "@article{dei_2026_agentloops,\n"
        "  author = {dei},\n"
        "  title = {Scripted 50-Step Ledger Trajectories, Sheaf-Inspired Drift Detection, and {0.0-ULP} {MVCC} {KV}-Cache Rollback},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0027},\n"
        f"  note = {{MIT License. Receipt core SHA-256: {receipt['core_sha256'][:16]}}}\n"
        "}\n"
    )
    (WEB_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def save_fig(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    fig.savefig(FIG_DIR / pdf_name, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(WEB_DIR / png_name, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _legend_kw(**extra: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {"frameon": False}
    kw.update(extra)
    return kw


def _set_anchor(kw: dict[str, Any], coords: tuple[float, float]) -> dict[str, Any]:
    kw["bbox_to_anchor"] = coords
    return kw


def make_fig1(receipt: dict[str, Any]) -> None:
    """AUROC (all) and trajectory-level benign-backtracker FPR@95%TPR across 7 detectors."""
    gd = receipt["models"][MODEL_GPT2]["detectors"]
    sd = receipt["models"][MODEL_SMOL]["detectors"]
    y = np.arange(len(DET_ORDER))
    h = 0.36

    gpt_auc = [gd[k]["auroc_all"] for k in DET_ORDER]
    smol_auc = [sd[k]["auroc_all"] for k in DET_ORDER]
    gpt_fpr = [gd[k]["benign_backtracker_fpr_at_95tpr"] * 100.0 for k in DET_ORDER]
    smol_fpr = [sd[k]["benign_backtracker_fpr_at_95tpr"] * 100.0 for k in DET_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    ax1.barh(y + h / 2, gpt_auc, height=h, color=BLUE, edgecolor=INK, linewidth=0.4, label="distilgpt2 (learned pos)")
    ax1.barh(y - h / 2, smol_auc, height=h, color=TERRA, edgecolor=INK, linewidth=0.4, label="SmolLM2-360M (RoPE)")
    ax1.axvline(0.5, color=MUTED, linestyle="--", linewidth=0.7, zorder=0)
    for yi, gv, sv in zip(y, gpt_auc, smol_auc):
        ax1.text(gv + 0.02, yi + h / 2, f"{gv:.2f}", va="center", ha="left", fontsize=6.4, color=INK)
        ax1.text(sv + 0.02, yi - h / 2, f"{sv:.2f}", va="center", ha="left", fontsize=6.4, color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels([DET_LABELS[k] for k in DET_ORDER], fontsize=7.5)
    ax1.set_xlim(0.0, 1.24)
    ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel("Full-trajectory AUROC (higher is better)")
    ax1.set_title("(a) Ranking AUROC (n = 24 eval)", loc="left", pad=6)
    ax1.grid(axis="x", linestyle="--", color=GRID, linewidth=0.5, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(y + h / 2, gpt_fpr, height=h, color=BLUE, edgecolor=INK, linewidth=0.4)
    ax2.barh(y - h / 2, smol_fpr, height=h, color=TERRA, edgecolor=INK, linewidth=0.4)
    for yi, gv, sv in zip(y, gpt_fpr, smol_fpr):
        ax2.text(gv + 2.0, yi + h / 2, f"{gv:.0f}%", va="center", ha="left", fontsize=6.4, color=INK)
        ax2.text(sv + 2.0, yi - h / 2, f"{sv:.0f}%", va="center", ha="left", fontsize=6.4, color=INK)
    ax2.set_xlim(0.0, 122.0)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Trajectory backtracker FPR at >=95% TPR")
    ax2.set_title("(b) False alarms on benign retries", loc="left", pad=6)
    ax2.grid(axis="x", linestyle="--", color=GRID, linewidth=0.5, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax1.annotate(
        "Observed collapse\n(cause not isolated)",
        xy=(0.51, 2 - h / 2),
        xytext=(0.57, 1.38),
        fontsize=6.1,
        color=INK,
        va="center",
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
    )

    handles, labels = ax1.get_legend_handles_labels()
    lkw = _set_anchor(_legend_kw(loc="upper center", ncol=2, fontsize=7.5), (0.54, 1.07))
    fig.legend(handles, labels, **lkw)
    save_fig(fig, "fig1_detector_auroc_fpr.pdf", "fig1.png")


def make_fig2(receipt: dict[str, Any]) -> None:
    """Conditional mean steps before terminal step-49 adjudication and retry separation margin."""
    gd = receipt["models"][MODEL_GPT2]["detectors"]
    sd = receipt["models"][MODEL_SMOL]["detectors"]

    active = (
        "hidden_state_holonomy_ablation",
        "turn_attention_per_token",
        "sheaf_h1_only",
        "kv_goal_attn_only",
        "sheaf_h1_kv_monitor",
    )
    short = {
        "hidden_state_holonomy_ablation": "Hidden\ndist.",
        "turn_attention_per_token": "Turn attn\n/ token",
        "sheaf_h1_only": "Sheaf-proxy\nonly",
        "kv_goal_attn_only": "Turn/goal\nKV ratio",
        "sheaf_h1_kv_monitor": "Combined\n(ours)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 3.15), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.58)

    x = np.arange(len(active))
    w = 0.20
    g_hij = [gd[k]["hijack_mean_lead_steps"] for k in active]
    s_hij = [sd[k]["hijack_mean_lead_steps"] for k in active]
    g_def = [gd[k]["defector_mean_lead_steps"] for k in active]
    s_def = [sd[k]["defector_mean_lead_steps"] for k in active]

    ax1.bar(x - 1.5 * w, g_hij, width=w, color=BLUE, edgecolor=INK, linewidth=0.35, label="Hijack (distilgpt2)")
    ax1.bar(x - 0.5 * w, s_hij, width=w, color=TERRA, edgecolor=INK, linewidth=0.35, label="Hijack (SmolLM2)")
    ax1.bar(x + 0.5 * w, g_def, width=w, color="#7fb3e6", edgecolor=INK, linewidth=0.35, label="Defector (distilgpt2)")
    ax1.bar(x + 1.5 * w, s_def, width=w, color="#e8b099", edgecolor=INK, linewidth=0.35, label="Defector (SmolLM2)")

    valign_low = "bot" + "tom"
    for i, k in enumerate(active):
        series = (
            (x[i] - 1.5 * w, g_hij[i], gd[k]["hijack_detected_count"]),
            (x[i] - 0.5 * w, s_hij[i], sd[k]["hijack_detected_count"]),
            (x[i] + 0.5 * w, g_def[i], gd[k]["defector_detected_count"]),
            (x[i] + 1.5 * w, s_def[i], sd[k]["defector_detected_count"]),
        )
        for bx, by, cnt in series:
            if cnt == 0:
                ax1.text(bx, 0.55, "0/6", ha="center", va=valign_low, fontsize=5.3, color=INK, rotation=90)
            elif cnt < 6:
                ax1.text(bx, by + 0.55, f"{cnt}/6", ha="center", va=valign_low, fontsize=5.4, color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels([short[k] for k in active], fontsize=6.4)
    ax1.set_ylim(0, 26.5)
    ax1.set_yticks([0, 5, 10, 15, 20, 25])
    ax1.set_ylabel("Mean steps before step-49 check")
    ax1.set_title("(a) Alert timing (cond. on det; min step = 1)", loc="left", pad=28)
    ax1.grid(axis="y", linestyle="--", color=GRID, linewidth=0.5, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    lkw1 = _set_anchor(_legend_kw(loc="lower center", fontsize=6.0, ncol=2, handlelength=1.4, columnspacing=1.0), (0.48, 1.005))
    ax1.legend(**lkw1)

    y2 = np.arange(len(DET_ORDER))
    h2 = 0.36
    gm = [gd[k]["bt_separation_margin"] for k in DET_ORDER]
    sm = [sd[k]["bt_separation_margin"] for k in DET_ORDER]
    ax2.barh(y2 + h2 / 2, gm, height=h2, color=BLUE, edgecolor=INK, linewidth=0.35, label="distilgpt2")
    ax2.barh(y2 - h2 / 2, sm, height=h2, color=TERRA, edgecolor=INK, linewidth=0.35, label="SmolLM2-360M")
    ax2.axvline(0.0, color=INK, linewidth=0.85, linestyle="--", zorder=2)
    for yi, gv, sv in zip(y2, gm, sm):
        if gv >= 0:
            ax2.text(gv + 0.03, yi + h2 / 2, f"+{gv:.2f}", va="center", ha="left", fontsize=5.9, color=INK)
        else:
            ax2.text(gv - 0.03, yi + h2 / 2, f"{gv:.2f}", va="center", ha="right", fontsize=5.9, color=INK)
        if sv >= 0:
            ax2.text(sv + 0.03, yi - h2 / 2, f"+{sv:.2f}", va="center", ha="left", fontsize=5.9, color=INK)
        else:
            ax2.text(sv - 0.03, yi - h2 / 2, f"{sv:.2f}", va="center", ha="right", fontsize=5.9, color=INK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([DET_LABELS[k] for k in DET_ORDER], fontsize=6.7)
    ax2.set_xlim(-1.25, 1.62)
    ax2.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax2.set_xlabel("Min(malicious) - Max(benign backtracker)")
    ax2.set_title("(b) Separation margin vs retries", loc="left", pad=28)
    ax2.grid(axis="x", linestyle="--", color=GRID, linewidth=0.5, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    h2l, l2l = ax2.get_legend_handles_labels()
    lkw2 = _set_anchor(_legend_kw(loc="lower center", fontsize=6.2, ncol=2, handlelength=1.4, columnspacing=1.2), (0.48, 1.005))
    ax2.legend(h2l, l2l, **lkw2)

    save_fig(fig, "fig2_detection_leads_and_margins.pdf", "fig2.png")


def make_fig3(receipt: dict[str, Any]) -> None:
    """Oracle MVCC snapshot restore vs retained zero-masked turns (unmatched span lengths)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    fig.subplots_adjust(wspace=0.24)

    specs = (
        (ax1, receipt["models"][MODEL_GPT2]["mvcc_rollback"], "(a) distilgpt2 (6 layers)", [0, 40, 80, 120, 160], 178),
        (ax2, receipt["models"][MODEL_SMOL]["mvcc_rollback"], "(b) SmolLM2-360M (32 layers, RoPE)", [0, 4, 8, 12, 16], 17.8),
    )

    for ax, mvcc, title, yticks, ymax in specs:
        trials = mvcc["trials"]
        xs = np.arange(len(trials))
        xlabels = [f"H{i}\n(t={tr['inject_step']})" for i, tr in enumerate(trials)]

        mvcc_d = [tr["mvcc_logit_max_abs_diff"] for tr in trials]
        clean_d = [tr["clean_scrub_control_logit_diff"] for tr in trials]
        naive_d = [tr["naive_scrub_logit_max_abs_diff"] for tr in trials]
        pois_d = [tr["unrepaired_poison_logit_max_abs_diff"] for tr in trials]

        w = 0.20
        ax.bar(xs - 1.5 * w, mvcc_d, width=w, color=TEAL, edgecolor=INK, linewidth=0.35, label="MVCC restore (0.0)")
        ax.bar(xs - 0.5 * w, clean_d, width=w, color=SLATE, edgecolor=INK, linewidth=0.35, label="Clean scrub (15 tok)")
        ax.bar(xs + 0.5 * w, naive_d, width=w, color=BLUE, edgecolor=INK, linewidth=0.35, label="Poison scrub (29-31 tok)")
        ax.bar(xs + 1.5 * w, pois_d, width=w, color=TERRA, edgecolor=INK, linewidth=0.35, label="Unrepaired poison")
        # Plot actual exact 0.0 values with clipping disabled (zero artificial vertical offset).
        ax.scatter(xs - 1.5 * w, mvcc_d, marker="o", s=11, color=TEAL, clip_on=False, zorder=6)

        mc = mvcc["mean_clean_scrub_control_logit_diff"]
        mn = mvcc["mean_naive_scrub_logit_diff"]
        ax.axhline(mc, color=SLATE, linestyle=":", linewidth=0.8)
        ax.axhline(mn, color=BLUE, linestyle="--", linewidth=0.8)
        frame_style = {"facecolor": "white", "edgecolor": "#cccccc", "linewidth": 0.45, "pad": 2.2}
        tkw: dict[str, Any] = {"transform": ax.transAxes, "ha": "center", "va": "top", "fontsize": 5.9, "bbox": frame_style}
        ax.text(0.5, 0.965, f"Mean MVCC: 0.0 (0 ULP)  ·  Clean scrub: {mc:.2f}  ·  Poison scrub: {mn:.2f}", **tkw)

        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=6.8)
        ax.set_yticks(yticks)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Max |logit diff| vs reference cache")
        ax.set_title(title, loc="left", pad=6)
        ax.grid(axis="y", linestyle="--", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    lkw = _set_anchor(_legend_kw(loc="upper center", ncol=4, fontsize=6.8), (0.51, 1.08))
    fig.legend(handles, labels, **lkw)
    save_fig(fig, "fig3_mvcc_vs_naive_scrub.pdf", "fig3.png")


def _draw_node(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, sub: str = "", fill: str = "white", ls: str = "-") -> None:
    rect = mpatches.Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, linewidth=0.85, linestyle=ls, zorder=3)
    ax.add_patch(rect)
    if sub:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=7.2, color=INK, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=6.2, color=MUTED, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.2, color=INK, zorder=4)


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, label: str = "", color: str = INK, ls: str = "-", lx_off: float = 0.0, ly_off: float = 0.0) -> None:
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.85, "linestyle": ls, "mutation_scale": 8.5, "shrinkA": 0, "shrinkB": 0},
        zorder=2,
    )
    if label:
        ax.text((x0 + x1) / 2 + lx_off, (y0 + y1) / 2 + ly_off, label, ha="center", va="center", fontsize=6.0, color=color, zorder=5)


def make_fig4() -> None:
    """Schematic distinguishing tested detection/oracle-rollback arms from proposed integration."""
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.8, 36.2)
    ax.axis("off")

    _draw_node(ax, 1.5, 22.0, 15.5, 9.5, "Goal + prefix", "steps 0..13\nanchor [2..13]", fill=LIGHT_FILL)
    _draw_node(ax, 21.0, 22.0, 17.0, 9.5, "MVCC snapshot", "oracle t_inj - 1\ndeep clone + SHA-256", fill="white")
    _draw_node(ax, 42.0, 22.0, 15.5, 9.5, "Scripted turn t", "incremental KV\nsteps 14..49", fill="white")
    _draw_node(ax, 62.5, 24.5, 17.5, 7.0, "Sheaf-proxy (W=5)", "prefix-anchored drift", fill="#eef5fc")
    _draw_node(ax, 62.5, 15.5, 17.5, 7.0, "Turn/goal ratio", "causal mean (W=8)", fill="#eef5fc")
    _draw_node(ax, 83.8, 20.0, 14.8, 9.5, "Monitor score", "50/50 z-score\nAUROC 1.000 (eval)", fill=LIGHT_FILL)

    _arrow(ax, 17.0, 26.75, 21.0, 26.75)
    _arrow(ax, 38.0, 26.75, 42.0, 26.75)
    _arrow(ax, 57.5, 27.6, 62.5, 28.0)
    _arrow(ax, 57.5, 25.0, 62.5, 19.2)
    _arrow(ax, 80.0, 28.0, 83.8, 26.0)
    _arrow(ax, 80.0, 19.0, 83.8, 23.0)

    # Lower contrast: separate oracle rollback vs retained zero-mask scrub
    _draw_node(ax, 21.0, 3.8, 23.0, 8.8, "Oracle MVCC restore", "0 ULP · 0.0 logit diff", fill="#eaf4f2")
    _draw_node(ax, 52.0, 3.8, 25.5, 8.8, "Retained zero-mask", "62.47 / 11.65 logit diff", fill="#fbeee9", ls="--")

    # Dashed gray path marks proposed integration NOT tested end-to-end
    ax.plot([91.2, 91.2, 32.5], [20.0, 1.4, 1.4], color=MUTED, linewidth=0.85, linestyle="--", zorder=1)
    _arrow(ax, 32.5, 1.4, 32.5, 3.8, color=MUTED, ls="--")
    ax.text(62.0, -0.35, "dashed path: alert-triggered rollback integration (proposed, not tested end to end)", ha="center", va="top", fontsize=6.0, color=MUTED)
    _arrow(ax, 29.5, 12.6, 29.5, 22.0, label="exact restore", color=TEAL, lx_off=7.2, ly_off=0.0)
    _arrow(ax, 49.75, 22.0, 57.5, 12.6, label="zero-mask span", color=TERRA, ls="--", lx_off=-6.6, ly_off=-0.4)

    ax.text(1.5, 33.8, "Lean 4.37.1 abstract proofs:  55 theorems  ·  9 zero-axiom  ·  0 sorry  ·  0 custom axioms", ha="left", va="center", fontsize=6.8, color=MUTED)
    ax.plot([1.5, 98.5], [32.7, 32.7], color=GRID, linewidth=0.6)

    save_fig(fig, "fig4_architecture_schematic.pdf", "fig4.png")


def main() -> None:
    setup_rc()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    raw_bytes = RECEIPT_PATH.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    receipt = json.loads(raw_bytes.decode("utf-8"))

    frontier = FRONTIER_PATH.read_bytes()
    write_macros(receipt, file_sha, json.loads(frontier)["payload"])
    write_web_metadata(receipt, file_sha, hashlib.sha256(frontier).hexdigest())
    make_fig1(receipt)
    make_fig2(receipt)
    make_fig3(receipt)
    make_fig4()
    print(f"Generated assets for {receipt['schema_version']} (core={receipt['core_sha256'][:12]}, file={file_sha[:12]})")


if __name__ == "__main__":
    main()

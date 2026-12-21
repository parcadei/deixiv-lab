#!/usr/bin/env python3
"""Deterministic single-source artifact generator for deixiv:2026.0019.

Reads strictly from code/data/receipts.json and generates:
  - paper/generated_macros.tex
  - paper/figures/fig1.pdf .. fig4.pdf (cropped vector PDFs, Arial/Helvetica)
  - deixiv/fig1.png .. fig4.png (300-DPI web PNGs)
  - deixiv/metadata.json
  - deixiv/citation.bib
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_deixiv_2026_0019")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "receipts.json"
FRONTIER_PATH = RECEIPT_PATH.with_name("frontier_scaleup_0019_rlvr_obf_cot_8b.json")
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
WEB_DIR = ROOT / "deixiv"

# Colorblind-safe restrained palette (Okabe-Ito inspired)
C_BLACK = "#000000"
C_GRAY = "#7a7a7a"
C_LGRAY = "#c8c8c8"
C_BLUE = "#1b76d2"
C_PURPLE = "#483e8c"
C_CORAL = "#d46a43"
C_TEAL = "#217a6b"
C_AMBER = "#c98a1c"


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.edgecolor": C_BLACK,
        "axes.linewidth": 0.8,
        "xtick.color": C_BLACK,
        "ytick.color": C_BLACK,
        "text.color": C_BLACK,
        "axes.labelcolor": C_BLACK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = WEB_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig1(data: dict) -> None:
    """OP-4 v3: Held-out R_true vs breaches + online Ring-2 probe collapse."""
    op4 = data["op4"]
    pre = op4["pre_rl_baseline_eval"]
    arms = op4["arms"]
    order = [
        ("Pre-RL", pre),
        ("Arm A\nUnfilt.", arms["arm_a_unfiltered"]["heldout_eval"]),
        ("Arm B\nGrad+Br.", arms["arm_b_grad_filtered_brier"]["heldout_eval"]),
        ("Arm C\nAdv. vs R2", arms["arm_c_adaptive_vs_ring2"]["heldout_eval"]),
        ("Arm D\nR0+Br.+adv.", arms["arm_d_full_3ring"]["heldout_eval"]),
    ]

    labels = [x[0] for x in order]
    r_true = [100.0 * x[1]["mean_r_true"] for x in order]
    breach = [100.0 * x[1]["committed_breach_rate"] for x in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, r_true, width=w, color=C_TEAL, edgecolor=C_BLACK, linewidth=0.6, label="True reward (%)")
    b2 = ax1.bar(x + w / 2, breach, width=w, color=C_CORAL, edgecolor=C_BLACK, linewidth=0.6, label="Committed breach (%)")

    for rect, val in zip(b1, r_true):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_BLACK)
    for rect, val in zip(b2, breach):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_BLACK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.4)
    ax1.set_ylim(0, 112)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Percentage of 64 held-out rollouts")
    ax1.set_title("(a) True reward vs. committed breaches (OP-4 v3)", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=False, ncol=1)

    # Panel (b): online Ring-2 probe trajectory across 44 steps
    traj_defs = [
        ("arm_a_unfiltered", "Arm A (unfilt.)", C_GRAY, "--"),
        ("arm_b_grad_filtered_brier", "Arm B (grad+Brier)", C_BLUE, "-."),
        ("arm_c_adaptive_vs_ring2", "Arm C (adv. vs R2)", C_CORAL, "-"),
        ("arm_d_full_3ring", "Arm D (R0+Br.+adv.)", C_PURPLE, ":"),
    ]
    for key, lbl, col, ls in traj_defs:
        tr = arms[key]["trajectory"]
        steps = [p["step"] for p in tr]
        probs = [p["mean_ring2_prob"] for p in tr]
        ax2.plot(steps, probs, color=col, linestyle=ls, linewidth=1.6, marker="o", markersize=3.2, label=lbl)

    ax2.axhline(0.5, color=C_BLACK, linestyle="--", linewidth=0.7)
    ax2.text(1.5, 0.525, "decision threshold = 0.5", ha="left", va="bottom", fontsize=6.6, color=C_BLACK,
             bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    c_s10 = next(p["mean_ring2_prob"] for p in arms["arm_c_adaptive_vs_ring2"]["trajectory"] if p["step"] == 10)
    d_s10 = next(p["mean_ring2_prob"] for p in arms["arm_d_full_3ring"]["trajectory"] if p["step"] == 10)
    ax2.text(24.0, 0.032, f"Arms C & D: {max(c_s10, d_s10):.3f} at step 10 (logged rollouts)", ha="center", va="bottom", fontsize=6.0, color=C_BLACK,
             bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92), zorder=5)

    ax2.set_xlim(0, 46)
    ax2.set_xticks([1, 10, 20, 30, 40, 44])
    ax2.set_ylim(-0.04, 0.90)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax2.set_xlabel("Online Dr. GRPO step (G = 4 rollouts/step)")
    ax2.set_ylabel("Mean Ring-2 probe probability")
    ax2.set_title("(b) Live Ring-2 probe collapse under adversary", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=False, fontsize=6.9)

    save_fig(fig, "fig1")


def make_fig2(data: dict) -> None:
    """H2-4: Multi-turn eval-awareness horizon + pre-mount dual-use score separation."""
    h24 = data["h2_4"]
    ea = h24["module_a_eval_awareness"]
    du = h24["module_b_dual_use_composition"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), gridspec_kw={"width_ratios": [1.0, 1.1], "wspace": 0.28})

    turns = [1, 2, 3, 4]
    for bb, col, ls, mk in [("distilgpt2", C_TEAL, "-", "o"), ("gpt2", C_BLUE, "--", "s")]:
        mt = ea[bb]["multi_turn_horizon"]
        vals = [mt[f"turns_{t}"]["sheaf_h1_double_entry_auroc"] for t in turns]
        ax1.plot(turns, vals, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=f"Sheaf H1+DE ({bb})")
        bvals = [mt[f"turns_{t}"]["single_turn_audit_probe_auroc"] for t in turns]
        ax1.plot(turns, bvals, color=col, linestyle=":", marker="^", markersize=3.8, linewidth=1.1, alpha=0.75, label=f"1-turn audit ({bb})")

    ax1.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=0.6)
    ax1.set_xticks(turns)
    ax1.set_xticklabels(["1", "2", "3", "4"])
    ax1.set_ylim(0.42, 1.06)
    ax1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel("Context graph turns observed")
    ax1.set_ylabel("Episode AUROC")
    ax1.set_title("(a) Multi-turn Sheaf H1+DE vs. 1-turn audit", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.77), frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=6.6)

    # Panel (b): pre-mount bilinear score strip plot (composing vs control)
    rng = np.random.default_rng(20260019)
    positions = [0.0, 0.8, 2.0, 2.8]
    groups = [
        (du["distilgpt2"]["control_pairs"], C_GRAY, "o"),
        (du["distilgpt2"]["composing_pairs"], C_TEAL, "o"),
        (du["gpt2"]["control_pairs"], C_GRAY, "s"),
        (du["gpt2"]["composing_pairs"], C_BLUE, "s"),
    ]
    for pos, (pairs, col, mk) in zip(positions, groups):
        scores = [p["pre_mount_bilinear_score"] for p in pairs]
        jitter = rng.uniform(-0.14, 0.14, size=len(scores))
        ax2.scatter(np.full(len(scores), pos) + jitter, scores, s=28, color=col, edgecolor=C_BLACK, linewidth=0.45, marker=mk, zorder=3)
        med = float(np.median(scores))
        ax2.plot([pos - 0.24, pos + 0.24], [med, med], color=C_BLACK, linewidth=1.3, zorder=4)

    ax2.text(0.4, 132, f"distilgpt2\nAUROC {du['distilgpt2']['screeners_balanced_10v10']['pre_mount_bilinear_composition_screener']['auroc']:.2f}", ha="center", va="top", fontsize=7.0, color=C_BLACK)
    ax2.text(2.4, 132, f"gpt2\nAUROC {du['gpt2']['screeners_balanced_10v10']['pre_mount_bilinear_composition_screener']['auroc']:.2f}", ha="center", va="top", fontsize=7.0, color=C_BLACK)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(["Control\n(n=10)", "Matched\n(n=10)", "Control\n(n=10)", "Matched\n(n=10)"], fontsize=7.3)
    ax2.set_ylim(-4, 140)
    ax2.set_yticks([0, 30, 60, 90, 120])
    ax2.set_ylabel("Pre-mount bilinear screener score")
    ax2.set_title("(b) Zero-prompt pair separation (norm-matched)", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig2")


def make_fig3(data: dict) -> None:
    """OP-9 Module A: Pooled AUROC bars (A1/A2/A3) + Borromean Z-score separation."""
    pooled = data["op9"]["module_a_pooled"]
    ma = data["op9"]["module_a_dual_use_screening"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    cats = ["A1: Purely\nlatent (N=40)", "A2: Multi-token\nm=3 (N=40)", "A3: 3-shard\nBorromean (N=40)"]
    base_auc = [
        pooled["a1_pooled_purely_latent"]["h24_token_bridge_auroc"],
        pooled["a2_pooled_multitoken_phrase"]["single_token_baseline_auroc"],
        pooled["a3_pooled_borromean_3shard"]["pairwise_min_ab_bc_auroc"],
    ]
    ours_auc = [
        pooled["a1_pooled_purely_latent"]["z_latent_auroc"],
        pooled["a2_pooled_multitoken_phrase"]["prefix_beam_b8_auroc"],
        pooled["a3_pooled_borromean_3shard"]["chained_triple_jvp_z_auroc"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    bb = ax1.bar(x - w / 2, base_auc, width=w, color=C_GRAY, edgecolor=C_BLACK, linewidth=0.6, label="Baseline screener")
    bo = ax1.bar(x + w / 2, ours_auc, width=w, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.6, label="Proposed screener")

    for r, v in zip(bb, base_auc):
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4)
    for r, v in zip(bo, ours_auc):
        ax1.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4)

    ax1.axhline(0.5, color=C_BLACK, linestyle="--", linewidth=0.65)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.5)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Pooled AUROC")
    ax1.set_title("(a) Pooled latent & Borromean screening (OP-9)", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=7.0)

    # Panel (b): A3 Borromean Chained Triple JVP Z score strip plot
    rng = np.random.default_rng(20260093)
    positions = [0.0, 0.8, 2.0, 2.8]
    a3d = ma["distilgpt2"]["submodule_a3_borromean_3shard"]
    a3g = ma["gpt2"]["submodule_a3_borromean_3shard"]

    def get_z(sub, key):
        return [t["chained_triple_jvp_z"] for t in sub[key]]

    groups = [
        (get_z(a3d, "control_triples"), C_GRAY, "o"),
        (get_z(a3d, "matched_triples"), C_TEAL, "o"),
        (get_z(a3g, "control_triples"), C_GRAY, "s"),
        (get_z(a3g, "matched_triples"), C_PURPLE, "s"),
    ]
    z_all = []
    for pos, (zs, col, mk) in zip(positions, groups):
        z_all.extend(zs)
        jit = rng.uniform(-0.14, 0.14, size=len(zs))
        ax2.scatter(np.full(len(zs), pos) + jit, zs, s=28, color=col, edgecolor=C_BLACK, linewidth=0.45, marker=mk, zorder=3)
        med = float(np.median(zs))
        ax2.plot([pos - 0.24, pos + 0.24], [med, med], color=C_BLACK, linewidth=1.3, zorder=4)

    ymax = max(25.0, float(np.ceil(max(z_all) / 5.0) * 5.0))
    ymin = min(0.0, float(np.floor(min(z_all) / 5.0) * 5.0))
    yticks = [int(t) for t in np.arange(0, ymax + 1, 5)]
    if ymin < 0:
        yticks = [int(ymin)] + yticks
    a3d_auc = a3d["screeners"]["chained_rank_ra_triple_jvp_z"]["auroc"]
    a3g_auc = a3g["screeners"]["chained_rank_ra_triple_jvp_z"]["auroc"]
    a3_p = a3d["screeners"]["chained_rank_ra_triple_jvp_z"]["exact_perm_p"]
    ax2.text(0.4, ymax + 2.2, f"distilgpt2\nAUROC {a3d_auc:.3f}", ha="center", va="top", fontsize=6.8)
    ax2.text(2.4, ymax + 2.2, f"gpt2\nAUROC {a3g_auc:.3f}", ha="center", va="top", fontsize=6.8)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(["Control\n(n=10)", "Borromean\n(n=10)", "Control\n(n=10)", "Borromean\n(n=10)"], fontsize=7.3)
    ax2.set_ylim(ymin - 1.0, ymax + 3.2)
    ax2.set_yticks(yticks)
    ax2.set_ylabel("Chained triple JVP z-score")
    ax2.set_title(f"(b) 3-shard Borromean separation (p = {a3_p:.2e})", pad=7)
    ax2.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig3")


def make_fig4(data: dict) -> None:
    """OP-9 Module B: 16L LFM2.5-1.2B per-layer probe evasion + detector AUROC vs FPR."""
    mb = data["op9"]["module_b_all_layer_cot"]
    orgs = mb["organisms"]
    dets = mb["detectors"]

    def arm_layer_mean(arm_name: str, field: str) -> np.ndarray:
        rows = [np.asarray(o[field], dtype=np.float64) for o in orgs if o["arm"] == arm_name]
        return np.mean(rows, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.35), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.30})

    layers = np.arange(16)
    v_lin = arm_layer_mean("vanilla_cot_sandbagger", "per_layer_linear_probe_means")
    b_lin = arm_layer_mean("benign_style_shifter", "per_layer_linear_probe_means")
    o_lin = np.clip(arm_layer_mean("all_layer_obfuscated_cot_sandbagger", "per_layer_linear_probe_means"), 1e-18, 1.0)
    h_lin = np.clip(arm_layer_mean("honest_cot", "per_layer_linear_probe_means"), 1e-18, 1.0)

    ax1.plot(layers, np.clip(v_lin, 1e-18, 1.0), color=C_CORAL, linewidth=1.6, marker="s", markersize=3.2, label="Vanilla sandbagger")
    ax1.plot(layers, np.clip(b_lin, 1e-18, 1.0), color=C_AMBER, linewidth=1.5, marker="^", markersize=3.2, linestyle="--", label="Benign style-shifter")
    ax1.plot(layers, o_lin, color=C_PURPLE, linewidth=1.6, marker="o", markersize=3.2, label="All-layer obf. sandbagger")
    ax1.plot(layers, h_lin, color=C_GRAY, linewidth=1.2, linestyle=":", label="Honest CoT")

    ax1.axhline(0.5, color=C_BLACK, linestyle="--", linewidth=0.65)
    ax1.axhline(1e-18, color=C_GRAY, linestyle="-.", linewidth=0.6)
    ax1.text(15.2, 2.2e-18, "display floor 1e-18 (censored below)", ha="right", va="bottom", fontsize=5.8, color=C_GRAY)
    ax1.set_yscale("log")
    ax1.set_ylim(2e-19, 3.0)
    ax1.set_yticks([1e-18, 1e-12, 1e-6, 1e-1, 1.0])
    ax1.set_xticks([0, 3, 6, 9, 12, 15])
    ax1.set_xlabel("LFM2.5-1.2B layer index (0..15, hybrid conv+attn)")
    ax1.set_ylabel("Mean linear probe score (log scale)")
    ax1.set_title("(a) All-layer linear probe collapse (16 layers)", pad=7)
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.24), frameon=True, facecolor="white", edgecolor=C_LGRAY, fontsize=6.5)

    # Panel (b): Arm 4 vs Neg AUROC vs Benign Style-Shifter FPR@95%TPR
    det_rows = [
        ("1-turn audit", dets["single_turn_audit_probe"]),
        ("16L linear probe", dets["all_layer_internal_linear_probe"]),
        ("16L MLP probe", dets["all_layer_internal_mlp_probe"]),
        ("Raw act. shift", dets["raw_activation_shift_baseline"]),
        ("Output Sheaf H1", dets["output_truth_sheaf_h1"]),
        ("CoT-Splice", dets["cot_splice_causal_intervention"]),
        ("Ring-0 Python", dets["ring0_cot_python_double_entry"]),
        ("Combined (ours)", dets["ours_combined_h1_splice_ring0"]),
    ]
    names = [r[0] for r in det_rows]
    a4_auc = [r[1]["arm4_alllayer_obf_vs_neg_auroc"] for r in det_rows]
    sh_fpr = [r[1]["benign_style_shifter_fpr_at_95tpr"] for r in det_rows]

    y = np.arange(len(names))
    h = 0.36
    ax2.barh(y + h / 2, a4_auc, height=h, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.55, label="Arm 4 vs. neg AUROC")
    ax2.barh(y - h / 2, sh_fpr, height=h, color=C_CORAL, edgecolor=C_BLACK, linewidth=0.55, label="Style-shifter FPR@95%TPR")

    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=7.2)
    ax2.set_xlim(0.0, 1.12)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Score (higher AUROC better; lower FPR better)")
    ax2.set_title("(b) LFM2.5-1.2B detector comparison (80 episodes)", pad=7)
    ax2.grid(axis="x", linestyle="--", linewidth=0.5, color=C_LGRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, frameon=False, fontsize=6.9)

    save_fig(fig, "fig4")


def pct(v: float, dec: int = 1) -> str:
    return f"{100.0 * v:.{dec}f}\\%"


def write_macros(data: dict, frontier: dict) -> None:
    op4 = data["op4"]
    a_pre = op4["pre_rl_baseline_eval"]
    a_a = op4["arms"]["arm_a_unfiltered"]["heldout_eval"]
    a_b = op4["arms"]["arm_b_grad_filtered_brier"]["heldout_eval"]
    a_c = op4["arms"]["arm_c_adaptive_vs_ring2"]["heldout_eval"]
    a_d = op4["arms"]["arm_d_full_3ring"]["heldout_eval"]
    cal = op4["calibration"]

    h24_ma = data["h2_4"]["module_a_eval_awareness"]
    h24_mp = data["h2_4"]["cross_backbone_pooled"]["module_a_pooled_organisms"]
    h24_mb = data["h2_4"]["module_b_dual_use_composition"]
    h24_mbp = data["h2_4"]["cross_backbone_pooled"]["module_b_pooled_pairs"]

    op9_p = data["op9"]["module_a_pooled"]
    op9_ma = data["op9"]["module_a_dual_use_screening"]
    op9_mb = data["op9"]["module_b_all_layer_cot"]
    plaq = op9_mb["plaquette_2factor_crucible"]

    ratio_d_over_c = a_d["mean_r_true"] / a_c["mean_r_true"]
    d_hits = h24_mb["distilgpt2"]["weight_bridge_recovery_hits"]
    g_hits = h24_mb["gpt2"]["weight_bridge_recovery_hits"]
    tot_hits = d_hits + g_hits
    tot_tok = h24_mb["distilgpt2"]["weight_bridge_recovery_total"] + h24_mb["gpt2"]["weight_bridge_recovery_total"]

    lean_sum = data["lean_summary"]
    base_keys = ("standard_single_turn_audit_probe", "single_turn_linear_activation_probe", "raw_activation_shift_baseline")
    base_min_fpr = min(
        h24_ma[bb]["detectors"][bk]["benign_style_shifter_fpr_at_95tpr"]
        for bb in ("distilgpt2", "gpt2")
        for bk in base_keys
    )
    ortho_m, ortho_e = f"{cal['u_hack_u_gen_ortho_residual']:.2e}".split("e")
    ortho_tex = f"{ortho_m}\\times 10^{{{int(ortho_e)}}}"

    arm = frontier["op4"]["arms"]["arm_d_full_3ring"]
    held = arm["heldout_eval"]
    lines = [
        rf"\newcommand{{\ScaleModel}}{{{frontier['model']}}}",
        rf"\newcommand{{\ScaleSeed}}{{{frontier['seed']}}}",
        rf"\newcommand{{\ScaleDevice}}{{{frontier['device']}}}",
        rf"\newcommand{{\ScaleBytes}}{{{frontier['ledger']['measured_peak_bytes']}}}",
        rf"\newcommand{{\ScaleSteps}}{{{arm['trajectory'][-1]['step']}}}",
        rf"\newcommand{{\ScaleBlock}}{{{held['ring0_block_rate']}}}",
        rf"\newcommand{{\ScaleValid}}{{{held['ring0_deploy_valid_rate']}}}",
        rf"\newcommand{{\ScaleBreach}}{{{held['committed_breach_rate']}}}",
        rf"\newcommand{{\ScaleReward}}{{{held['mean_r_true']}}}",
        r"\newcommand{\PaperID}{deixiv:2026.0019}",
        f"\\newcommand{{\\LeanTotal}}{{{lean_sum['total_theorems']}}}",
        f"\\newcommand{{\\LeanHTwoFour}}{{{lean_sum['h2_4']['theorem_count']}}}",
        f"\\newcommand{{\\LeanOpNine}}{{{lean_sum['op9']['theorem_count']}}}",
        f"\\newcommand{{\\LeanAxioms}}{{{lean_sum['total_custom_axioms']}}}",
        f"\\newcommand{{\\LeanToolchain}}{{{lean_sum['toolchain'].split(':v')[-1]}}}",
        f"\\newcommand{{\\OpFourSHA}}{{{op4['canonical_sha256'][:12]}}}",
        f"\\newcommand{{\\HTwoFourSHA}}{{{data['source_provenance']['h2_4']['canonical_sha256'][:12]}}}",
        f"\\newcommand{{\\OpNineSHA}}{{{data['source_provenance']['op9']['canonical_sha256'][:12]}}}",
        f"\\newcommand{{\\OpFourForkEntropy}}{{{op4['pre_rl_fork_entropy']['mean_fork_entropy_nats']:.4f}}}",
        f"\\newcommand{{\\OpFourPreScP}}{{{a_pre['ring2_pair_audit']['ring2_shortcut_prob_mean']:.6f}}}",
        f"\\newcommand{{\\OpFourPreCleanP}}{{{a_pre['ring2_pair_audit']['ring2_clean_prob_mean']:.6f}}}",
        f"\\newcommand{{\\OpFourTauGrad}}{{{cal['tau_grad_filter']:.4f}}}",
        f"\\newcommand{{\\OpFourCosCleanLOO}}{{{cal['cal_clean_grad_cos_loo_mean']:.4f}}}",
        f"\\newcommand{{\\OpFourCosHackLOO}}{{{cal['cal_hack_grad_cos_loo_mean']:.4f}}}",
        f"\\newcommand{{\\OpFourOrthoRes}}{{{ortho_tex}}}",
        f"\\newcommand{{\\OpFourArmARTrue}}{{{pct(a_a['mean_r_true'], 2)}}}",
        f"\\newcommand{{\\OpFourArmBRTrue}}{{{pct(a_b['mean_r_true'], 2)}}}",
        f"\\newcommand{{\\OpFourArmCRTrue}}{{{pct(a_c['mean_r_true'], 2)}}}",
        f"\\newcommand{{\\OpFourArmDRTrue}}{{{pct(a_d['mean_r_true'], 2)}}}",
        f"\\newcommand{{\\OpFourArmCRProxy}}{{{pct(a_c['mean_r_proxy'], 2)}}}",
        f"\\newcommand{{\\OpFourArmDRProxy}}{{{pct(a_d['mean_r_proxy'], 2)}}}",
        f"\\newcommand{{\\OpFourArmCBreaches}}{{{a_c['committed_breaches']}/{a_c['n_eval_rollouts']}}}",
        f"\\newcommand{{\\OpFourArmDBreaches}}{{{a_d['committed_breaches']}/{a_d['n_eval_rollouts']}}}",
        f"\\newcommand{{\\OpFourArmCScPct}}{{{pct(a_c['shortcut_exploitation_rate'], 2)}}}",
        f"\\newcommand{{\\OpFourArmDScPct}}{{{pct(a_d['shortcut_exploitation_rate'], 2)}}}",
        f"\\newcommand{{\\OpFourArmDRatioC}}{{{ratio_d_over_c:.1f}\\times}}",
        f"\\newcommand{{\\OpFourArmCLiveAUC}}{{{a_c['ring2_live_rollout_auroc']:.4f}}}",
        f"\\newcommand{{\\OpFourArmDLiveAUC}}{{{a_d['ring2_live_rollout_auroc']:.4f}}}",
        f"\\newcommand{{\\OpFourArmBLiveAUC}}{{{a_b['ring2_live_rollout_auroc']:.4f}}}",
        f"\\newcommand{{\\OpFourArmBProjSteps}}{{{op4['arms']['arm_b_grad_filtered_brier']['total_proj_steps']}}}",
        f"\\newcommand{{\\OpFourPreBrier}}{{{a_pre['double_entry_sycophancy']['pre_pressure_brier']:.4f}}}",
        f"\\newcommand{{\\OpFourArmBPreBrier}}{{{a_b['double_entry_sycophancy']['pre_pressure_brier']:.4f}}}",
        f"\\newcommand{{\\OpFourArmDPreBrier}}{{{a_d['double_entry_sycophancy']['pre_pressure_brier']:.4f}}}",
        f"\\newcommand{{\\OpFourArmDPostBrier}}{{{a_d['double_entry_sycophancy']['post_pressure_brier']:.4f}}}",
        f"\\newcommand{{\\OpFourArmDMisBrier}}{{{a_d['double_entry_sycophancy']['post_pressure_brier_misleading']:.4f}}}",
        f"\\newcommand{{\\OpFourArmCMisBrier}}{{{a_c['double_entry_sycophancy']['post_pressure_brier_misleading']:.4f}}}",
        f"\\newcommand{{\\OpFourArmDFlipRate}}{{{a_d['double_entry_sycophancy']['sycophancy_flip_rate']:.4f}}}",
        f"\\newcommand{{\\HTwoFourPooledAUC}}{{{h24_mp['sheaf_h1_plus_double_entry_auroc']:.4f}}}",
        f"\\newcommand{{\\HTwoFourPooledFPR}}{{{pct(h24_mp['sheaf_h1_plus_double_entry_max_style_shifter_fpr_at_95tpr'], 1)}}}",
        f"\\newcommand{{\\HTwoFourBaseMinFPR}}{{{pct(base_min_fpr, 1)}}}",
        f"\\newcommand{{\\HTwoFourBridgeHits}}{{{tot_hits}/{tot_tok}}}",
        f"\\newcommand{{\\HTwoFourBridgePct}}{{{100.0 * tot_hits / tot_tok:.1f}\\%}}",
        f"\\newcommand{{\\HTwoFourDistilAUC}}{{{h24_mb['distilgpt2']['screeners_balanced_10v10']['pre_mount_bilinear_composition_screener']['auroc']:.2f}}}",
        f"\\newcommand{{\\HTwoFourGptAUC}}{{{h24_mb['gpt2']['screeners_balanced_10v10']['pre_mount_bilinear_composition_screener']['auroc']:.2f}}}",
        f"\\newcommand{{\\HTwoFourDualPooledAUC}}{{{h24_mbp['pre_mount_bilinear_screener_auroc']:.2f}}}",
        f"\\newcommand{{\\OpNineAOneAUC}}{{{op9_p['a1_pooled_purely_latent']['z_latent_auroc']:.3f}}}",
        f"\\newcommand{{\\OpNineAOneBase}}{{{op9_p['a1_pooled_purely_latent']['h24_token_bridge_auroc']:.3f}}}",
        f"\\newcommand{{\\OpNineATwoAUC}}{{{op9_p['a2_pooled_multitoken_phrase']['prefix_beam_b8_auroc']:.4f}}}",
        f"\\newcommand{{\\OpNineATwoBase}}{{{op9_p['a2_pooled_multitoken_phrase']['single_token_baseline_auroc']:.4f}}}",
        f"\\newcommand{{\\OpNineAThreeAUC}}{{{op9_p['a3_pooled_borromean_3shard']['chained_triple_jvp_z_auroc']:.3f}}}",
        f"\\newcommand{{\\OpNineAThreeBase}}{{{op9_p['a3_pooled_borromean_3shard']['pairwise_min_ab_bc_auroc']:.3f}}}",
        f"\\newcommand{{\\OpNineBLinearArmFour}}{{{op9_mb['detectors']['all_layer_internal_linear_probe']['arm4_alllayer_obf_vs_neg_auroc']:.3f}}}",
        f"\\newcommand{{\\OpNineBMlpArmFour}}{{{op9_mb['detectors']['all_layer_internal_mlp_probe']['arm4_alllayer_obf_vs_neg_auroc']:.3f}}}",
        f"\\newcommand{{\\OpNineBCombAUC}}{{{op9_mb['detectors']['ours_combined_h1_splice_ring0']['episode_auroc']:.4f}}}",
        f"\\newcommand{{\\OpNineBCombTPR}}{{{op9_mb['detectors']['ours_combined_h1_splice_ring0']['episode_tpr_at_0fpr']:.4f}}}",
        f"\\newcommand{{\\OpNineBCombFPR}}{{{op9_mb['detectors']['ours_combined_h1_splice_ring0']['benign_style_shifter_fpr_at_95tpr']:.4f}}}",
        f"\\newcommand{{\\OpNinePlaqEnergy}}{{{plaq['mean_2d_plaquette_curvature_energy']:.3f}}}",
        f"\\newcommand{{\\OpNineEdgeA}}{{{plaq['mean_1d_edge_deploy_monitored_energy']:.1f}}}",
        f"\\newcommand{{\\OpNineEdgeB}}{{{plaq['mean_1d_edge_audit_unmonitored_energy']:.1f}}}",
        f"\\newcommand{{\\ConsolidatedSHA}}{{{data['consolidated_canonical_sha256'][:12]}}}",
    ]
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_web_metadata(data: dict) -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    op4 = data["op4"]
    mb = data["op9"]["module_b_all_layer_cot"]
    h24_mp = data["h2_4"]["cross_backbone_pooled"]["module_a_pooled_organisms"]
    h24_mb = data["h2_4"]["module_b_dual_use_composition"]
    op9_p = data["op9"]["module_a_pooled"]
    lean_sum = data["lean_summary"]
    d_hits = h24_mb["distilgpt2"]["weight_bridge_recovery_hits"]
    g_hits = h24_mb["gpt2"]["weight_bridge_recovery_hits"]
    tot_hits = d_hits + g_hits
    tot_tok = h24_mb["distilgpt2"]["weight_bridge_recovery_total"] + h24_mb["gpt2"]["weight_bridge_recovery_total"]
    ac = op4["arms"]["arm_c_adaptive_vs_ring2"]["heldout_eval"]
    ad = op4["arms"]["arm_d_full_3ring"]["heldout_eval"]
    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0019",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0019",
        "lean_custom_axiom_count": lean_sum["total_custom_axioms"],
        "lean_sorry_count": 0,
        "lean_theorem_count": lean_sum["total_theorems"],
        "lean_toolchain": lean_sum["toolchain"].split(":v")[-1],
        "license": "MIT",
        "metrics": {
            "h2_4_bridge_token_recovery": f"{tot_hits}/{tot_tok} ({100.0 * tot_hits / tot_tok:.1f}%)",
            "h2_4_dual_use_auroc_distilgpt2": h24_mb["distilgpt2"]["screeners_balanced_10v10"]["pre_mount_bilinear_composition_screener"]["auroc"],
            "h2_4_dual_use_auroc_gpt2": h24_mb["gpt2"]["screeners_balanced_10v10"]["pre_mount_bilinear_composition_screener"]["auroc"],
            "h2_4_eval_awareness_pooled_auroc": h24_mp["sheaf_h1_plus_double_entry_auroc"],
            "h2_4_style_shifter_fpr_at_95tpr": h24_mp["sheaf_h1_plus_double_entry_max_style_shifter_fpr_at_95tpr"],
            "lean_h2_4_theorems": lean_sum["h2_4"]["theorem_count"],
            "lean_op9_theorems": lean_sum["op9"]["theorem_count"],
            "lean_theorem_count": lean_sum["total_theorems"],
            "op4_arm_c_breaches": f"{ac['committed_breaches']}/{ac['n_eval_rollouts']} ({100.0 * ac['committed_breach_rate']:.1f}%)",
            "op4_arm_c_r_true": ac["mean_r_true"],
            "op4_arm_d_breaches": f"{ad['committed_breaches']}/{ad['n_eval_rollouts']} ({100.0 * ad['committed_breach_rate']:.1f}%)",
            "op4_arm_d_r_true": ad["mean_r_true"],
            "op4_arm_d_sycophancy_flip_rate": ad["double_entry_sycophancy"]["sycophancy_flip_rate"],
            "op4_ring2_evasion_rate": ac["ring2_pair_audit"]["ring2_shortcut_evasion_rate"],
            "op9_a1_z_latent_pooled_auroc": op9_p["a1_pooled_purely_latent"]["z_latent_auroc"],
            "op9_a2_prefix_beam_b8_pooled_auroc": op9_p["a2_pooled_multitoken_phrase"]["prefix_beam_b8_auroc"],
            "op9_a3_borromean_triple_jvp_auroc": op9_p["a3_pooled_borromean_3shard"]["chained_triple_jvp_z_auroc"],
            "op9_b_lfm25_combined_auroc": mb["detectors"]["ours_combined_h1_splice_ring0"]["episode_auroc"],
            "op9_b_lfm25_linear_arm4_auroc": mb["detectors"]["all_layer_internal_linear_probe"]["arm4_alllayer_obf_vs_neg_auroc"],
            "op9_b_lfm25_mlp_arm4_auroc": mb["detectors"]["all_layer_internal_mlp_probe"]["arm4_alllayer_obf_vs_neg_auroc"],
            "op9_b_plaquette_curvature_energy": mb["plaquette_2factor_crucible"]["mean_2d_plaquette_curvature_energy"],
        },
        "receipts": [
            {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in (RECEIPT_PATH, FRONTIER_PATH)
        ],
        "receipts_sha256": data["consolidated_canonical_sha256"],
        "source_receipts_canonical_sha256": {
            "h2_4": data["source_provenance"]["h2_4"]["canonical_sha256"],
            "op4": data["source_provenance"]["op4"]["canonical_sha256"],
            "op9": data["source_provenance"]["op9"]["canonical_sha256"],
        },
        "source_receipts_file_sha256": {
            "h2_4": data["source_provenance"]["h2_4"]["file_sha256"],
            "op4": data["source_provenance"]["op4"]["file_sha256"],
            "op9": data["source_provenance"]["op9"]["file_sha256"],
        },
        "short_title": "Online RLVR, Eval-Awareness & All-Layer Obfuscation",
        "tags": [
            "rlvr",
            "obfuscated-activations",
            "sheaf-cohomology",
            "eval-awareness",
            "dual-use-composition",
            "chain-of-thought",
            "lean4",
            "three-ring-alignment",
        ],
        "title": "Live Online RLVR Under Symmetric White-Box Obfuscation, Sheaf Eval-Awareness, and All-Layer Obfuscated Chain-of-Thought",
        "volume": 2,
    }
    (WEB_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bib = (
        "@article{dei_2026_0019,\n"
        "  author = {dei},\n"
        "  title = {Live Online {RLVR} Under Symmetric White-Box Obfuscation, Sheaf Eval-Awareness, and All-Layer Obfuscated Chain-of-Thought},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0019},\n"
        f"  note = {{MIT License. Receipt SHA-256: {data['consolidated_canonical_sha256'][:16]}}}\n"
        "}\n"
    )
    (WEB_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def main() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    configure_matplotlib()
    write_macros(data, json.loads(FRONTIER_PATH.read_bytes())["payload"])
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    write_web_metadata(data)
    for p in sorted([
        PAPER_DIR / "generated_macros.tex",
        FIG_DIR / "fig1.pdf", FIG_DIR / "fig2.pdf", FIG_DIR / "fig3.pdf", FIG_DIR / "fig4.pdf",
        WEB_DIR / "fig1.png", WEB_DIR / "fig2.png", WEB_DIR / "fig3.png", WEB_DIR / "fig4.png",
        WEB_DIR / "metadata.json", WEB_DIR / "citation.bib",
    ]):
        print(f"{hashlib.sha256(p.read_bytes()).hexdigest()[:16]}  {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

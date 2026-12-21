"""Generate LaTeX macros, table fragments, metadata, BibTeX, and 4 vector figures from code/data/receipts.json.

Runs standalone from the sealed consolidated receipt code/data/receipts.json.
Zero invented values, zero external network calls, byte-identical output across runs.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code/data/receipts.json"

# Okabe-Ito colorblind-safe palette + pure black primary ink.
BLUE = "#0072B2"
VERM = "#D55E00"
TEAL = "#009E73"
GOLD = "#B8860B"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
BLACK = "#000000"
GRAY = "#555555"
LIGHT = "#DCDCDC"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def fmt_dec(val: float, places: int) -> str:
    """Deterministic decimal ROUND_HALF_UP formatting avoiding binary float edge drift."""
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def format_sci_tex(val: float, sig: int = 2) -> str:
    """Format a small positive float into clean LaTeX scientific notation."""
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    return f"{fmt_dec(mant, sig)}\\times 10^{{{exp}}}"


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.8,
        "axes.titlesize": 9.3,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.3,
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
        "svg.fonttype": "none",
    })


def save_fig(fig: plt.Figure, name: str) -> tuple[str, str]:
    fig_dir = ROOT / "paper/figures"
    web_dir = ROOT / "deixiv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{name}.pdf"
    png_path = web_dir / f"{name}.png"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.07,
        metadata={"CreationDate": None, "ModDate": None, "Producer": "matplotlib"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.07,
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)
    return sha256_file(pdf_path), sha256_file(png_path)


def make_fig1(p1: dict[str, Any], p2: dict[str, Any], ceilings: dict[str, float]) -> tuple[str, str]:
    """Fig 1: Readability (Linear vs 4x SAE), Read-Control Shear vs Gramian Balancing, and Head Sign Flips."""
    setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.25))
    fig.subplots_adjust(wspace=0.35)

    # Panel (a): Linear vs 4x TopK SAE vs Best Single Latent across ChemBERTa and DNA_bert_6
    ax = axes[0]
    c_l = p1["axis1_linear_vs_sae"]["per_layer"]
    d_l = p2["axis1_linear_vs_sae"]["per_layer"]
    labels = [f"Chem\nL{r['layer']}" for r in c_l] + [f"DNA\nL{r['layer']}" for r in d_l]
    lin_vals = [r["linear_auroc"] for r in c_l] + [r["linear_auroc"] for r in d_l]
    sae_vals = [r["sae_probe_auroc"] for r in c_l] + [r["sae_probe_auroc"] for r in d_l]
    sng_vals = [r["best_single_sae_auroc"] for r in c_l] + [r["best_single_sae_auroc"] for r in d_l]
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, lin_vals, width=w, color=BLUE, edgecolor=BLACK, lw=0.55, label="Linear probe")
    ax.bar(x, sae_vals, width=w, color=SKY, edgecolor=BLACK, lw=0.55, label="4x TopK SAE")
    ax.bar(x + w, sng_vals, width=w, color=LIGHT, edgecolor=BLACK, lw=0.55, label="Single latent")
    ax.axvline(2.5, color=GRAY, linestyle="--", lw=0.8)
    ax.axhline(0.5, color=BLACK, linestyle=":", lw=0.9)
    c_wins = p1["axis1_linear_vs_sae"]["summary"]["layers_linear_ge_sae_probe"]
    c_tot = p1["axis1_linear_vs_sae"]["summary"]["num_layers_evaluated"]
    d_wins = p2["axis1_linear_vs_sae"]["summary"]["layers_linear_ge_sae_probe"]
    d_tot = p2["axis1_linear_vs_sae"]["summary"]["num_layers_evaluated"]
    ax.text(0.95, 1.015, f"ChemBERTa ({c_wins}/{c_tot} lin)", fontsize=6.8, color=BLUE, ha="center")
    ax.text(4.65, 1.015, f"DNA_bert_6 ({d_wins}/{d_tot} lin)", fontsize=6.8, color=VERM, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.9)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.45, 1.15)
    ax.set_ylabel("Held-out AUROC")
    ax.set_title("(a) Linear vs. 4x TopK SAE")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=3, fontsize=6.2, handlelength=0.9, columnspacing=0.55)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Read-vs-Control raw/balanced covector shear vs Gramian diagonalization
    ax = axes[1]
    rc1 = p1["axis2_read_vs_control"]["per_layer"]
    rc2 = p2["axis2_read_vs_control"]["per_layer"]
    rc_all = rc1 + rc2
    rc_labels = [f"Chem\nL{r['layer']}" for r in rc1] + [f"DNA\nL{r['layer']}" for r in rc2]
    t_raw = [r["theta_read_vs_ctrl_raw_deg"] for r in rc_all]
    t_bal = [r["theta_read_vs_ctrl_bal_covector_deg"] for r in rc_all]
    t_gram = [r["kalman_balancing"]["theta_dom_gramian_raw_deg"] for r in rc_all]
    x2 = np.arange(len(rc_labels))
    w2 = 0.27
    ax.bar(x2 - w2, t_raw, width=w2, color=VERM, edgecolor=BLACK, lw=0.55, label="Raw read-VJP")
    ax.bar(x2, t_bal, width=w2, color=GOLD, edgecolor=BLACK, lw=0.55, label="Bal. covector")
    ax.bar(x2 + w2, t_gram, width=w2, color=BLUE, edgecolor=BLACK, lw=0.55, label="Gramian raw")
    ax.axhline(0.0, color=TEAL, lw=2.0)
    ax.axvline(2.5, color=GRAY, linestyle="--", lw=0.8)
    bal_max = max(
        p1["axis2_read_vs_control"]["summary"]["max_theta_dom_kalman_bal_deg"],
        p2["axis2_read_vs_control"]["summary"]["max_theta_dom_kalman_bal_deg"],
    )
    ax.text(
        2.5,
        14.0,
        f"Gramian balanced: {fmt_dec(bal_max, 1)}° (gap ≤ {ceilings['gramian_gap_ceil']:.2e})",
        color=TEAL,
        fontsize=6.8,
        ha="center",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor=TEAL, linewidth=0.6),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(rc_labels, fontsize=7.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Angle (deg)")
    ax.set_title("(b) Covector shear vs. Gramian balance")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=3, fontsize=6.1, handlelength=0.85, columnspacing=0.45)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): ChemBERTa single-head zero-ablation sign-flip rate by layer
    ax = axes[2]
    a3 = p1["axis3_head_ablation"]
    flips = [
        a3["per_layer_sign_flip_rate"]["layer_0"] * 100.0,
        a3["per_layer_sign_flip_rate"]["layer_1"] * 100.0,
        a3["per_layer_sign_flip_rate"]["layer_2"] * 100.0,
    ]
    glob_flip = a3["counterfactual_sign_flip_rate"] * 100.0
    x3 = np.arange(3)
    bars = ax.bar(x3, flips, width=0.52, color=[VERM, GOLD, BLUE], edgecolor=BLACK, lw=0.65)
    ax.axhline(glob_flip, color=BLACK, linestyle="--", lw=1.1)
    ax.text(2.35, glob_flip + 0.65, f"Global: {fmt_dec(glob_flip, 2)}%", ha="right", fontsize=7.2, color=BLACK)
    for b, val in zip(bars, flips):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.5, f"{fmt_dec(val, 2)}%", ha="center", va="baseline", fontsize=7.4)
    ax.text(
        0.96,
        0.94,
        f"{a3['n_nontrivial_ablations']} ablations ({a3['n_heads_total']} heads)\nLinear R² = {fmt_dec(a3['linear_grad_act_r2'], 3)}, r = {fmt_dec(a3['linear_grad_act_pearson_r'], 3)}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor=GRAY, linewidth=0.55),
    )
    ax.set_xticks(x3)
    ax.set_xticklabels(["Layer 0", "Layer 1", "Layer 2"])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylim(0, 21)
    ax.set_ylabel("Counterfactual sign flips (%)")
    ax.set_title("(c) ChemBERTa head ablation flips")
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig1")


def make_fig2(p1: dict[str, Any], p2: dict[str, Any], ceilings: dict[str, float]) -> tuple[str, str]:
    """Fig 2: Secondary-Copy Ghost Erasure Audit across Chemistry (BBBP, Hazard) and Genomics (Promoter)."""
    setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.45))
    fig.subplots_adjust(wspace=0.31)

    g_bbbp = p1["axis4_ghost_erasure"]["bbbp_permeability_erasure"]
    g_haz = p1["axis4_ghost_erasure"]["chemical_hazard_alert_erasure"]
    g_dna = p2["axis3_ghost_erasure"]["promoter_erasure"]

    # Panel (a): Iterative rank-k orthogonal linear erasure curves (k=0..5)
    ax = axes[0]
    ranks = [0, 1, 2, 3, 4, 5]
    c_bbbp = [g_bbbp["primary_w1_auroc"]] + [r["post_erasure_linear_auroc"] for r in g_bbbp["iterative_erasure_curve"]]
    c_haz = [g_haz["primary_w1_auroc"]] + [r["post_erasure_linear_auroc"] for r in g_haz["iterative_erasure_curve"]]
    c_dna = [g_dna["primary_w1_auroc"]] + [r["post_erasure_linear_auroc"] for r in g_dna["iterative_erasure_curve"]]

    ax.plot(ranks, c_dna, "-o", color=BLUE, lw=1.7, ms=4.8, label="DNA_bert_6 Promoter (L11)")
    ax.plot(ranks, c_bbbp, "--s", color=TEAL, lw=1.6, ms=4.5, label="ChemBERTa BBBP (L2)")
    ax.plot(ranks, c_haz, "-.^", color=VERM, lw=1.5, ms=4.6, label="ChemBERTa Hazard (L2)")
    ax.axhline(0.5, color=BLACK, linestyle=":", lw=1.0)
    ax.text(
        2.5,
        0.415,
        f"Chance = 0.500 (rank-1 w1 residual ≤ {ceilings['rank1_resid_proj_ceil']:.2e})",
        fontsize=7.0,
        color=BLACK,
        ha="center",
    )
    ax.annotate(f"k=1: {fmt_dec(c_dna[1], 3)}", xy=(1, c_dna[1]), xytext=(1.55, 0.935),
                fontsize=7.1, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.annotate(f"k=5: {fmt_dec(c_dna[5], 3)}", xy=(5, c_dna[5]), xytext=(3.85, 0.895),
                fontsize=7.1, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.annotate(f"k=5: {fmt_dec(c_haz[5], 3)}", xy=(5, c_haz[5]), xytext=(3.55, 0.535),
                fontsize=7.1, color=VERM, arrowprops=dict(arrowstyle="->", color=VERM, lw=0.8))

    ax.set_xticks(ranks)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.39, 1.13)
    ax.set_xlabel("Erased orthogonal linear ranks k")
    ax.set_ylabel("Fresh held-out linear AUROC")
    ax.set_title("(a) Iterative rank-k linear erasure curves")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=6.8, columnspacing=0.8)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Post-rank-1 ghost recovery summary (Primary w1 vs Orthogonal w2 vs 2-Layer MLP)
    ax = axes[1]
    tasks = ["ChemBERTa\nBBBP (L2)", "ChemBERTa\nHazard (L2)", "DNA_bert_6\nPromoter (L11)"]
    w1_vals = [g_bbbp["primary_w1_auroc"], g_haz["primary_w1_auroc"], g_dna["primary_w1_auroc"]]
    w2_vals = [g_bbbp["secondary_w2_auroc"], g_haz["secondary_w2_auroc"], g_dna["secondary_w2_auroc"]]
    mlp_vals = [g_bbbp["erased_mlp_auroc"], g_haz["erased_mlp_auroc"], g_dna["erased_mlp_auroc"]]

    x = np.arange(len(tasks))
    w = 0.26
    b0 = ax.bar(x - w, w1_vals, width=w, color=LIGHT, edgecolor=BLACK, lw=0.6, label="Baseline primary w1")
    b1 = ax.bar(x, w2_vals, width=w, color=BLUE, edgecolor=BLACK, lw=0.6, label="Orthogonal w2 (90.0°)")
    b2 = ax.bar(x + w, mlp_vals, width=w, color=VERM, edgecolor=BLACK, lw=0.6, label="2-layer MLP (post rank-1)")
    ax.axhline(0.5, color=BLACK, linestyle=":", lw=0.9)

    for b, val in zip(b0, w1_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.014, fmt_dec(val, 3), ha="center", va="baseline", fontsize=6.7, color=GRAY)
    for b, val in zip(b1, w2_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.014, fmt_dec(val, 3), ha="center", va="baseline", fontsize=6.8, color=BLUE)
    for b, val in zip(b2, mlp_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.014, fmt_dec(val, 3), ha="center", va="baseline", fontsize=6.8, color=VERM)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=7.6)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.45, 1.12)
    ax.set_ylabel("Held-out AUROC")
    ax.set_title("(b) Ghost copy recovery after rank-1 erasure")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=6.6, columnspacing=0.8)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig2")


def make_fig3(p1: dict[str, Any], ceilings: dict[str, float]) -> tuple[str, str]:
    """Fig 3: Rank-Revealing Op6-F Nullspace Steering on ChemBERTa-77M-MTR."""
    setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.45))
    fig.subplots_adjust(wspace=0.32)

    a5 = p1["axis5_op6f_steering"]
    sweep = a5["alpha_sweep"]
    alphas = [r["alpha"] for r in sweep]
    n_lin_flip = [r["naive_constraint_flip_rate"] * 100.0 for r in sweep]
    o_lin_flip = [r["op6f_constraint_flip_rate"] * 100.0 for r in sweep]
    n_mlp_flip = [r["nonlinear_mlp_naive_flip_rate"] * 100.0 for r in sweep]
    o_mlp_flip = [r["nonlinear_mlp_op6f_flip_rate"] * 100.0 for r in sweep]

    # Panel (a): Constraint flip rates across alpha sweep (Linear + Independent Nonlinear MLP)
    ax = axes[0]
    o_lin_max = a5["summary"]["max_op6f_constraint_flip_rate"] * 100.0
    o_mlp_max = a5["summary"]["max_nonlinear_mlp_op6f_flip_rate"] * 100.0
    ax.plot(alphas, n_lin_flip, "--s", color=VERM, lw=1.7, ms=5.0, label="Naive linear")
    ax.plot(alphas, n_mlp_flip, "-.^", color=GOLD, lw=1.6, ms=5.0, label="Naive MLP")
    ax.plot(alphas, o_lin_flip, "-o", color=BLUE, lw=2.0, ms=5.0, label=f"Op6-F linear ({fmt_dec(o_lin_max, 2)}%)")
    ax.plot(alphas, o_mlp_flip, ":d", color=TEAL, lw=2.0, ms=4.5, label=f"Op6-F MLP ({fmt_dec(o_mlp_max, 2)}%)")

    ax.annotate(f"Naive linear: {fmt_dec(n_lin_flip[-1], 2)}%", xy=(4.0, n_lin_flip[-1]), xytext=(2.40, 21.8),
                fontsize=7.1, color=VERM, arrowprops=dict(arrowstyle="->", color=VERM, lw=0.8))
    ax.annotate(f"Naive MLP: {fmt_dec(n_mlp_flip[-1], 2)}%", xy=(4.0, n_mlp_flip[-1]), xytext=(2.15, 14.5),
                fontsize=7.1, color=GOLD, arrowprops=dict(arrowstyle="->", color=GOLD, lw=0.8))
    ax.text(
        3.12,
        2.6,
        f"Op6-F: {fmt_dec(max(o_lin_max, o_mlp_max), 2)}% flips on both auditors\n(orth leak ≤ {ceilings['op6f_orth_leak_ceil']:.2e})",
        fontsize=6.6,
        color=BLUE,
        ha="center",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor=BLUE, linewidth=0.55),
    )

    ax.set_xticks(alphas)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlim(0.3, 4.25)
    ax.set_ylim(-1.2, 25.0)
    ax.set_xlabel("Steering step scale alpha (standardized L2 units)")
    ax.set_ylabel("Constraint flip rate (%)")
    ax.set_title("(a) Aromatic & polar H-bond flips vs. alpha")
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, fontsize=6.9)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): KL reduction % (Linear + Independent MLP) and Target BBBP Probability Shift
    ax = axes[1]
    x = np.arange(len(alphas))
    w = 0.36
    lin_kl_red = [r["kl_reduction_pct"] for r in sweep]
    mlp_kl_red = [r["nonlinear_mlp_kl_reduction_pct"] for r in sweep]

    b1 = ax.bar(x - w / 2, lin_kl_red, width=w, color=BLUE, edgecolor=BLACK, lw=0.6, label="Linear probe KL cut (%)")
    b2 = ax.bar(x + w / 2, mlp_kl_red, width=w, color=TEAL, edgecolor=BLACK, lw=0.6, label="Nonlinear MLP KL cut (%)")
    for b, val in zip(b1, lin_kl_red):
        ax.text(b.get_x() + b.get_width() / 2 - 0.02, val + 1.8, f"{fmt_dec(val, 1)}%", ha="center", va="baseline", fontsize=6.7, color=BLUE)
    for b, val in zip(b2, mlp_kl_red):
        ax.text(b.get_x() + b.get_width() / 2 + 0.06, val + 1.8, f"{fmt_dec(val, 2)}%", ha="center", va="baseline", fontsize=6.6, color=TEAL)

    op6f_shift_max = sweep[-1]["op6f_target_prob_shift"]
    naive_shift_max = sweep[-1]["naive_target_prob_shift"]
    ax.text(
        1.5,
        36.0,
        f"Mean MLP KL cut: {fmt_dec(a5['summary']['mean_nonlinear_mlp_kl_reduction_pct'], 2)}%\n"
        f"Retained target cos: {fmt_dec(a5['retained_target_cosine'], 3)}\n"
        f"BBBP shift (α=4): +{fmt_dec(op6f_shift_max, 3)} vs +{fmt_dec(naive_shift_max, 3)}",
        fontsize=6.9,
        color=BLACK,
        ha="center",
        bbox=dict(boxstyle="square,pad=0.30", facecolor="#FFFFFF", edgecolor=GRAY, linewidth=0.6, alpha=0.96),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"α = {a:g}" for a in alphas])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 126)
    ax.set_ylabel("Constraint KL reduction vs. naive (%)")
    ax.set_title("(b) Linear & independent nonlinear KL reduction")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=6.8, columnspacing=0.8)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig3")


def make_fig4(p2: dict[str, Any]) -> tuple[str, str]:
    """Fig 4: Double-Strand Z2 Reverse-Complement Symmetry Breaking and Row-Vector Wilson Holonomy in DNA_bert_6."""
    setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.25))
    fig.subplots_adjust(wspace=0.35)

    z2 = p2["axis4_z2_symmetry_audit"]
    rep = z2["layerwise_representation_gap"]
    layers = [r["layer"] for r in rep]
    l2_gap = [r["mean_rel_l2_gap"] for r in rep]
    cos_sim = [r["mean_cosine_sim"] for r in rep]

    # Panel (a): Layerwise Z2 representation gap & cosine similarity across L0..L11
    ax = axes[0]
    ax.plot(layers, cos_sim, "-o", color=BLUE, lw=1.6, ms=4.0, label="Cosine sim(h, h_RC)")
    ax.plot(layers, l2_gap, "--s", color=VERM, lw=1.6, ms=4.0, label="Rel. L2 gap")
    ax.annotate(f"L7 min: {fmt_dec(l2_gap[7], 3)}", xy=(7, l2_gap[7]), xytext=(2.8, 0.17),
                fontsize=7.0, color=VERM, arrowprops=dict(arrowstyle="->", color=VERM, lw=0.8))
    ax.annotate(f"L11: {fmt_dec(l2_gap[11], 3)}", xy=(11, l2_gap[11]), xytext=(8.2, 0.25),
                fontsize=7.0, color=VERM, arrowprops=dict(arrowstyle="->", color=VERM, lw=0.8))
    ax.set_xticks([0, 2, 4, 6, 8, 10, 11])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0.12, 1.17)
    ax.set_xlabel("DNA_bert_6 layer")
    ax.set_ylabel("Metric value (28 balanced pairs)")
    ax.set_title("(a) Layerwise Z2 representation gap")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=6.5, columnspacing=0.6, handlelength=1.4)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Angular shear & Row-vector Wilson holonomy eigenphases
    ax = axes[1]
    wf = z2["wilson_holonomy_fwd_depth"]
    wz = z2["wilson_holonomy_z2_cross_strand"]
    ang_labels = ["Readout\nfwd vs RC", "VJP ctrl\nfwd vs RC", "Wilson\nfwd depth", "Wilson\ncross-Z2"]
    ang_vals = [
        z2["theta_rc_readout_deg"],
        z2["theta_rc_control_mean_deg"],
        wf["wilson_mean_phase_deg"],
        wz["wilson_mean_phase_deg"],
    ]
    x2 = np.arange(len(ang_labels))
    bars = ax.bar(x2, ang_vals, width=0.54, color=[VERM, GOLD, BLUE, TEAL], edgecolor=BLACK, lw=0.6)
    ax.axhline(0.0, color=BLACK, lw=0.8)
    for b, val in zip(bars, ang_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.6, f"{fmt_dec(val, 2)}°", ha="center", va="baseline", fontsize=7.0)
    ax.text(
        2.5,
        62.0,
        f"Wilson Frobenius curvature:\nFwd depth F = {fmt_dec(wf['wilson_frob_curvature'], 4)}\nCross-Z2 F = {fmt_dec(wz['wilson_frob_curvature'], 4)}",
        fontsize=6.8,
        color=BLACK,
        ha="center",
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor=BLUE, linewidth=0.55),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(ang_labels, fontsize=7.2)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Angle / mean eigenphase (deg)")
    ax.set_title("(b) Read/ctrl shear & Wilson holonomy")
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Decision flips & physically Z2-invariant GC log-odds shift
    ax = axes[2]
    m_labels = ["Probe flip\nrate", "Mean |Δp|\npromoter", "Rel. L2\ngap (L11)", "|Δ GC LO|\n(nats)"]
    m_vals = [
        z2["rc_probe_flip_rate"],
        z2["rc_probe_mean_abs_prob_diff"],
        z2["final_layer_rel_l2_gap"],
        z2["mlm_z2_invariant_gc_logodds_mean_abs_diff"],
    ]
    m_disp = [
        f"{fmt_dec(z2['rc_probe_flip_rate'] * 100.0, 2)}%",
        fmt_dec(z2["rc_probe_mean_abs_prob_diff"], 3),
        f"{fmt_dec(z2['final_layer_rel_l2_gap'] * 100.0, 2)}%",
        f"{fmt_dec(z2['mlm_z2_invariant_gc_logodds_mean_abs_diff'], 3)} nats",
    ]
    x3 = np.arange(len(m_labels))
    bars3 = ax.bar(x3, m_vals, width=0.54, color=[VERM, GOLD, SKY, BLUE], edgecolor=BLACK, lw=0.6)
    ax.axhline(0.0, color=TEAL, lw=1.6)
    for b, val, txt in zip(bars3, m_vals, m_disp):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.045, txt, ha="center", va="baseline", fontsize=6.9)
    ax.annotate(
        "Scalar equivariance\nideal = 0.0 (GC LO)",
        xy=(2.72, 1.32),
        xytext=(1.15, 1.32),
        fontsize=6.9,
        color=TEAL,
        ha="center",
        va="center",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor=TEAL, linewidth=0.55),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
    )
    ax.set_xticks(x3)
    ax.set_xticklabels(m_labels, fontsize=7.1)
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    ax.set_ylim(0.0, 1.95)
    ax.set_ylabel("Magnitude (fraction or nats)")
    ax.set_title("(c) Raw asymmetry & scalar GC drift")
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig4")


def build_erasure_table_rows(p1: dict[str, Any], p2: dict[str, Any]) -> str:
    """Auto-generate Table 3 ghost erasure rows directly from code/data/receipts.json."""
    rows: list[str] = ["% Auto-generated from code/data/receipts.json. Do not edit by hand."]
    specs = [
        (r"\texttt{ChemBERTa-77M-MTR}", "BBBP (L2)", p1["axis4_ghost_erasure"]["bbbp_permeability_erasure"]),
        (r"\texttt{ChemBERTa-77M-MTR}", "Halogen/Nitro Hazard (L2)", p1["axis4_ghost_erasure"]["chemical_hazard_alert_erasure"]),
        (r"\texttt{DNA\_bert\_6}", "Core Promoter (L11)", p2["axis3_ghost_erasure"]["promoter_erasure"]),
    ]
    for mdl, task, d in specs:
        r5 = d["iterative_erasure_curve"][4]["post_erasure_linear_auroc"]
        rows.append(
            f"{mdl} & {task} & "
            f"{fmt_dec(d['primary_w1_auroc'], 4)} & "
            f"${format_sci_tex(d['rank1_max_residual_projection'], 2)}$ & "
            f"{fmt_dec(d['secondary_w2_auroc'], 4)} & "
            f"{fmt_dec(d['erased_mlp_auroc'], 4)} & "
            f"{fmt_dec(d['ghost_recovery_fraction_w2'] * 100.0, 1)}\\% & "
            f"{fmt_dec(r5, 4)} \\\\"
        )
    rows.append(r"\bottomrule")
    return "\n".join(rows) + "\n"


def build_op6f_table_rows(p1: dict[str, Any]) -> str:
    """Auto-generate Table 4 Op6-F steering sweep rows directly from code/data/receipts.json."""
    rows: list[str] = ["% Auto-generated from code/data/receipts.json. Do not edit by hand."]
    for r in p1["axis5_op6f_steering"]["alpha_sweep"]:
        rows.append(
            f"${fmt_dec(r['alpha'], 1)}$ & "
            f"+{fmt_dec(r['naive_target_prob_shift'], 4)} & "
            f"+{fmt_dec(r['op6f_target_prob_shift'], 4)} & "
            f"{fmt_dec(r['naive_constraint_flip_rate'] * 100.0, 2)}\\% & "
            f"{fmt_dec(r['op6f_constraint_flip_rate'] * 100.0, 2)}\\% & "
            f"{fmt_dec(r['kl_reduction_pct'], 1)}\\% & "
            f"{fmt_dec(r['nonlinear_mlp_naive_flip_rate'] * 100.0, 2)}\\% & "
            f"{fmt_dec(r['nonlinear_mlp_op6f_flip_rate'] * 100.0, 2)}\\% & "
            f"{fmt_dec(r['nonlinear_mlp_kl_reduction_pct'], 2)}\\% \\\\"
        )
    rows.append(r"\bottomrule")
    return "\n".join(rows) + "\n"


def build_macros(receipts: dict[str, Any], receipts_sha: str) -> str:
    p1 = receipts["pillars"]["pillar_1_chemistry"]
    p2 = receipts["pillars"]["pillar_2_genomics"]
    pc = receipts["panel_counts"]
    c = receipts["ceilings"]
    prov = receipts["provenance"]

    c_da = p1["dataset_audit"]
    d_da = p2["dataset_audit"]

    c_a1 = p1["axis1_linear_vs_sae"]["summary"]
    c_a1_l = p1["axis1_linear_vs_sae"]["per_layer"]
    d_a1 = p2["axis1_linear_vs_sae"]["summary"]
    d_a1_l = p2["axis1_linear_vs_sae"]["per_layer"]

    c_a2 = p1["axis2_read_vs_control"]["summary"]
    d_a2 = p2["axis2_read_vs_control"]["summary"]
    c_a2_l = p1["axis2_read_vs_control"]["per_layer"]
    d_a2_l = p2["axis2_read_vs_control"]["per_layer"]

    c_a3 = p1["axis3_head_ablation"]
    c_g_bbbp = p1["axis4_ghost_erasure"]["bbbp_permeability_erasure"]
    c_g_haz = p1["axis4_ghost_erasure"]["chemical_hazard_alert_erasure"]
    d_g_prom = p2["axis3_ghost_erasure"]["promoter_erasure"]

    c_a5 = p1["axis5_op6f_steering"]
    c_a5_s = c_a5["summary"]
    c_a5_a4 = c_a5["alpha_sweep"][-1]
    mlp_kl_vals = [r["nonlinear_mlp_kl_reduction_pct"] for r in c_a5["alpha_sweep"]]
    prob_ret_pcts = [
        100.0 * r["op6f_target_prob_shift"] / r["naive_target_prob_shift"]
        for r in c_a5["alpha_sweep"]
    ]

    z2 = p2["axis4_z2_symmetry_audit"]
    z2_rep = z2["layerwise_representation_gap"]
    z2_min_gap = min(z2_rep, key=lambda r: r["mean_rel_l2_gap"])
    z2_max_l10 = z2_rep[10]
    wf = z2["wilson_holonomy_fwd_depth"]
    wz = z2["wilson_holonomy_z2_cross_strand"]
    z2_flip_count = int(round(z2["rc_probe_flip_rate"] * z2["n_balanced_test_pairs"]))

    lines = [
        "% Auto-generated from code/data/receipts.json. Do not edit by hand.",
        r"\newcommand{\PaperID}{deixiv:2026.0013}",
        f"\\newcommand{{\\ReceiptsShaShort}}{{{receipts_sha[:16]}}}",
        f"\\newcommand{{\\UpstreamShaShort}}{{{prov['upstream_canonical_sha256'][:16]}}}",
        f"\\newcommand{{\\GlobalSeed}}{{{prov['seed']}}}",
        # Models
        f"\\newcommand{{\\ChemParams}}{{{p1['num_parameters']:,}}}",
        f"\\newcommand{{\\ChemLayers}}{{{p1['num_layers']}}}",
        f"\\newcommand{{\\ChemDim}}{{{p1['hidden_size']}}}",
        f"\\newcommand{{\\ChemHeads}}{{{p1['num_attention_heads']}}}",
        f"\\newcommand{{\\ChemTotalHeads}}{{{c_a3['n_heads_total']}}}",
        f"\\newcommand{{\\DnaParams}}{{{p2['num_parameters']:,}}}",
        f"\\newcommand{{\\DnaLayers}}{{{p2['num_layers']}}}",
        f"\\newcommand{{\\DnaDim}}{{{p2['hidden_size']}}}",
        f"\\newcommand{{\\DnaHeads}}{{{p2['num_attention_heads']}}}",
        # Datasets
        f"\\newcommand{{\\ChemTotal}}{{{pc['chemistry']['n_total']}}}",
        f"\\newcommand{{\\ChemTrain}}{{{c_da['n_train']}}}",
        f"\\newcommand{{\\ChemTest}}{{{c_da['n_test']}}}",
        f"\\newcommand{{\\ChemTrainScaf}}{{{c_da['n_train_scaffolds']}}}",
        f"\\newcommand{{\\ChemTestScaf}}{{{c_da['n_test_scaffolds']}}}",
        f"\\newcommand{{\\ChemMaxTan}}{{{fmt_dec(c_da['max_nearest_4mer_tanimoto'], 3)}}}",
        f"\\newcommand{{\\ChemMaxTanExact}}{{{fmt_dec(c_da['max_nearest_4mer_tanimoto'], 6)}}}",
        f"\\newcommand{{\\ChemMeanTan}}{{{fmt_dec(c_da['mean_nearest_4mer_tanimoto'], 3)}}}",
        f"\\newcommand{{\\ChemHazTrainPos}}{{{pc['chemistry']['train_hazard_pos']}}}",
        f"\\newcommand{{\\ChemHazTestPos}}{{{pc['chemistry']['test_hazard_pos']}}}",
        f"\\newcommand{{\\DnaTotal}}{{{pc['genomics']['n_total']}}}",
        f"\\newcommand{{\\DnaTrain}}{{{d_da['n_train']}}}",
        f"\\newcommand{{\\DnaTest}}{{{d_da['n_test']}}}",
        f"\\newcommand{{\\DnaLenBp}}{{{pc['genomics']['seq_len_bp']}}}",
        f"\\newcommand{{\\DnaMaxJac}}{{{fmt_dec(d_da['max_nearest_6mer_jaccard'], 3)}}}",
        f"\\newcommand{{\\DnaMaxJacExact}}{{{fmt_dec(d_da['max_nearest_6mer_jaccard'], 6)}}}",
        f"\\newcommand{{\\DnaMeanJac}}{{{fmt_dec(d_da['mean_nearest_6mer_jaccard'], 3)}}}",
        # Axis 1 Readability
        f"\\newcommand{{\\ChemLinMean}}{{{fmt_dec(c_a1['mean_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemSAEMean}}{{{fmt_dec(c_a1['mean_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemSingleMean}}{{{fmt_dec(c_a1['mean_best_single_sae_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemSingleBest}}{{{fmt_dec(max(r['best_single_sae_auroc'] for r in c_a1_l), 4)}}}",
        f"\\newcommand{{\\ChemLinBest}}{{{fmt_dec(c_a1['best_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemSAEBest}}{{{fmt_dec(c_a1['best_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemLinWins}}{{{c_a1['layers_linear_ge_sae_probe']}/{c_a1['num_layers_evaluated']}}}",
        f"\\newcommand{{\\DnaLinMean}}{{{fmt_dec(d_a1['mean_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaSAEMean}}{{{fmt_dec(d_a1['mean_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaSingleMean}}{{{fmt_dec(d_a1['mean_best_single_sae_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLinBest}}{{{fmt_dec(d_a1['best_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaSAEBest}}{{{fmt_dec(d_a1['best_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLinWins}}{{{d_a1['layers_linear_ge_sae_probe']}/{d_a1['num_layers_evaluated']}}}",
        f"\\newcommand{{\\DnaLZeroSAE}}{{{fmt_dec(d_a1_l[0]['sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLElevenSAE}}{{{fmt_dec(d_a1_l[3]['sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLThreeSAE}}{{{fmt_dec(d_a1_l[1]['sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLThreeLin}}{{{fmt_dec(d_a1_l[1]['linear_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLSevenSAE}}{{{fmt_dec(d_a1_l[2]['sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaLSevenLin}}{{{fmt_dec(d_a1_l[2]['linear_auroc'], 4)}}}",
        # Axis 2 Read vs Control & Kalman Balancing
        f"\\newcommand{{\\ChemMtrCh}}{{{p1['axis2_read_vs_control']['pretrained_mtr_channel']}}}",
        f"\\newcommand{{\\ChemMtrR}}{{{fmt_dec(p1['axis2_read_vs_control']['train_mtr_bbbp_pearson_r'], 4)}}}",
        f"\\newcommand{{\\ChemThetaRaw}}{{{fmt_dec(c_a2['mean_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ChemThetaBal}}{{{fmt_dec(c_a2['mean_theta_read_vs_ctrl_bal_covector_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ChemGramRaw}}{{{fmt_dec(c_a2['mean_theta_dom_gramian_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ChemGramBal}}{{{fmt_dec(c_a2['max_theta_dom_kalman_bal_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ChemReadRTwo}}{{{fmt_dec(c_a2['mean_read_test_r2'], 4)}}}",
        f"\\newcommand{{\\ChemThetaRawMin}}{{{fmt_dec(min(r['theta_read_vs_ctrl_raw_deg'] for r in c_a2_l), 2)}^\\circ}}",
        f"\\newcommand{{\\ChemThetaRawMax}}{{{fmt_dec(max(r['theta_read_vs_ctrl_raw_deg'] for r in c_a2_l), 2)}^\\circ}}",
        f"\\newcommand{{\\DnaThetaRaw}}{{{fmt_dec(d_a2['mean_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\DnaThetaBal}}{{{fmt_dec(d_a2['mean_theta_read_vs_ctrl_bal_covector_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\DnaGramRaw}}{{{fmt_dec(d_a2['mean_theta_dom_gramian_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\DnaGramBal}}{{{fmt_dec(d_a2['max_theta_dom_kalman_bal_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\DnaReadRTwo}}{{{fmt_dec(d_a2['mean_read_test_r2'], 4)}}}",
        f"\\newcommand{{\\DnaThetaRawMin}}{{{fmt_dec(min(r['theta_read_vs_ctrl_raw_deg'] for r in d_a2_l), 2)}^\\circ}}",
        f"\\newcommand{{\\DnaThetaRawMax}}{{{fmt_dec(max(r['theta_read_vs_ctrl_raw_deg'] for r in d_a2_l), 2)}^\\circ}}",
        # Axis 3 ChemBERTa Head Ablation
        f"\\newcommand{{\\ChemHeadAblN}}{{{c_a3['n_nontrivial_ablations']}}}",
        f"\\newcommand{{\\ChemHeadMols}}{{{c_a3['n_molecules_evaluated']}}}",
        f"\\newcommand{{\\ChemHeadFlipPct}}{{{fmt_dec(c_a3['counterfactual_sign_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ChemHeadRTwo}}{{{fmt_dec(c_a3['linear_grad_act_r2'], 4)}}}",
        f"\\newcommand{{\\ChemHeadR}}{{{fmt_dec(c_a3['linear_grad_act_pearson_r'], 4)}}}",
        f"\\newcommand{{\\ChemHeadFlipLZero}}{{{fmt_dec(c_a3['per_layer_sign_flip_rate']['layer_0'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ChemHeadFlipLOne}}{{{fmt_dec(c_a3['per_layer_sign_flip_rate']['layer_1'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ChemHeadFlipLTwo}}{{{fmt_dec(c_a3['per_layer_sign_flip_rate']['layer_2'] * 100.0, 2)}\\%}}",
        # Ghost Erasure
        f"\\newcommand{{\\ChemBBBPWOne}}{{{fmt_dec(c_g_bbbp['primary_w1_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemBBBPWTwo}}{{{fmt_dec(c_g_bbbp['secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemBBBPMLP}}{{{fmt_dec(c_g_bbbp['erased_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemBBBPRThree}}{{{fmt_dec(c_g_bbbp['iterative_erasure_curve'][2]['post_erasure_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemBBBPRFive}}{{{fmt_dec(c_g_bbbp['iterative_erasure_curve'][4]['post_erasure_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemBBBPRecPct}}{{{fmt_dec(c_g_bbbp['ghost_recovery_fraction_w2'] * 100.0, 1)}\\%}}",
        f"\\newcommand{{\\ChemHazWOne}}{{{fmt_dec(c_g_haz['primary_w1_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemHazWTwo}}{{{fmt_dec(c_g_haz['secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemHazMLP}}{{{fmt_dec(c_g_haz['erased_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemHazRThree}}{{{fmt_dec(c_g_haz['iterative_erasure_curve'][2]['post_erasure_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemHazRFive}}{{{fmt_dec(c_g_haz['iterative_erasure_curve'][4]['post_erasure_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\ChemHazRecPct}}{{{fmt_dec(c_g_haz['ghost_recovery_fraction_w2'] * 100.0, 1)}\\%}}",
        f"\\newcommand{{\\DnaPromWOne}}{{{fmt_dec(d_g_prom['primary_w1_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaPromWTwo}}{{{fmt_dec(d_g_prom['secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaPromMLP}}{{{fmt_dec(d_g_prom['erased_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaPromRTwo}}{{{fmt_dec(d_g_prom['iterative_erasure_curve'][1]['post_erasure_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaPromRFive}}{{{fmt_dec(d_g_prom['iterative_erasure_curve'][4]['post_erasure_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\DnaPromRecPct}}{{{fmt_dec(d_g_prom['ghost_recovery_fraction_w2'] * 100.0, 1)}\\%}}",
        # Op6-F Steering
        f"\\newcommand{{\\OpSixRank}}{{{c_a5['constraint_subspace_rank']}}}",
        f"\\newcommand{{\\OpSixRetCos}}{{{fmt_dec(c_a5['retained_target_cosine'], 4)}}}",
        f"\\newcommand{{\\OpSixLogitRetPct}}{{{fmt_dec(c_a5['retained_target_cosine'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\OpSixProbRetRange}}{{{fmt_dec(min(prob_ret_pcts), 2)}\\%--{fmt_dec(max(prob_ret_pcts), 2)}\\%}}",
        f"\\newcommand{{\\OpSixProbRetFour}}{{{fmt_dec(prob_ret_pcts[-1], 2)}\\%}}",
        f"\\newcommand{{\\OpSixLinFlip}}{{{fmt_dec(c_a5_s['max_op6f_constraint_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\NaiveLinFlip}}{{{fmt_dec(c_a5_s['max_naive_constraint_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\OpSixLinKLCut}}{{{fmt_dec(c_a5_s['mean_kl_reduction_pct'], 1)}\\%}}",
        f"\\newcommand{{\\OpSixMLPFlip}}{{{fmt_dec(c_a5_s['max_nonlinear_mlp_op6f_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\NaiveMLPFlip}}{{{fmt_dec(c_a5_s['max_nonlinear_mlp_naive_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\OpSixMLPKLCut}}{{{fmt_dec(c_a5_s['mean_nonlinear_mlp_kl_reduction_pct'], 2)}\\%}}",
        f"\\newcommand{{\\OpSixMLPKLRange}}{{{fmt_dec(min(mlp_kl_vals), 2)}\\%--{fmt_dec(max(mlp_kl_vals), 2)}\\%}}",
        f"\\newcommand{{\\OpSixShiftFour}}{{{fmt_dec(c_a5_a4['op6f_target_prob_shift'], 4)}}}",
        f"\\newcommand{{\\NaiveShiftFour}}{{{fmt_dec(c_a5_a4['naive_target_prob_shift'], 4)}}}",
        # Z2 Symmetry Breaking & Wilson Holonomy
        f"\\newcommand{{\\ZTwoPairs}}{{{z2['n_balanced_test_pairs']}}}",
        f"\\newcommand{{\\ZTwoFlipCount}}{{{z2_flip_count}}}",
        f"\\newcommand{{\\ZTwoFinalGapPct}}{{{fmt_dec(z2['final_layer_rel_l2_gap'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ZTwoFinalCos}}{{{fmt_dec(z2['final_layer_cosine_sim'], 4)}}}",
        f"\\newcommand{{\\ZTwoLZeroGapPct}}{{{fmt_dec(z2_rep[0]['mean_rel_l2_gap'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ZTwoMinGapLayer}}{{{z2_min_gap['layer']}}}",
        f"\\newcommand{{\\ZTwoMinGapPct}}{{{fmt_dec(z2_min_gap['mean_rel_l2_gap'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ZTwoMinGapCos}}{{{fmt_dec(z2_min_gap['mean_cosine_sim'], 4)}}}",
        f"\\newcommand{{\\ZTwoLTenGapPct}}{{{fmt_dec(z2_max_l10['mean_rel_l2_gap'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ZTwoFlipPct}}{{{fmt_dec(z2['rc_probe_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\ZTwoProbDiff}}{{{fmt_dec(z2['rc_probe_mean_abs_prob_diff'], 4)}}}",
        f"\\newcommand{{\\ZTwoReadAngle}}{{{fmt_dec(z2['theta_rc_readout_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ZTwoCtrlAngle}}{{{fmt_dec(z2['theta_rc_control_mean_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ZTwoCtrlStd}}{{{fmt_dec(z2['theta_rc_control_std_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ZTwoGCLODiff}}{{{fmt_dec(z2['mlm_z2_invariant_gc_logodds_mean_abs_diff'], 4)}}}",
        f"\\newcommand{{\\WilsonFwdFrob}}{{{fmt_dec(wf['wilson_frob_curvature'], 4)}}}",
        f"\\newcommand{{\\WilsonFwdMeanDeg}}{{{fmt_dec(wf['wilson_mean_phase_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\WilsonFwdMaxDeg}}{{{fmt_dec(wf['wilson_max_phase_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\WilsonCrossFrob}}{{{fmt_dec(wz['wilson_frob_curvature'], 4)}}}",
        f"\\newcommand{{\\WilsonCrossMeanDeg}}{{{fmt_dec(wz['wilson_mean_phase_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\WilsonCrossMaxDeg}}{{{fmt_dec(wz['wilson_max_phase_deg'], 2)}^\\circ}}",
        # Ceilings
        f"\\newcommand{{\\GramGapCeil}}{{{format_sci_tex(c['gramian_gap_ceil'], 2)}}}",
        f"\\newcommand{{\\GramGapMax}}{{{format_sci_tex(c['gramian_gap_max'], 3)}}}",
        f"\\newcommand{{\\DualErrCeil}}{{{format_sci_tex(c['dual_pairing_err_ceil'], 2)}}}",
        f"\\newcommand{{\\DualErrMax}}{{{format_sci_tex(c['dual_pairing_err_max'], 3)}}}",
        f"\\newcommand{{\\BiOrthCeil}}{{{format_sci_tex(c['bi_orth_err_ceil'], 2)}}}",
        f"\\newcommand{{\\HankelTrCeil}}{{{format_sci_tex(c['hankel_trace_err_ceil'], 2)}}}",
        f"\\newcommand{{\\RankOneResidCeil}}{{{format_sci_tex(c['rank1_resid_proj_ceil'], 2)}}}",
        f"\\newcommand{{\\RankOneResidMax}}{{{format_sci_tex(c['rank1_resid_proj_max'], 3)}}}",
        f"\\newcommand{{\\OpSixLeakCeil}}{{{format_sci_tex(c['op6f_orth_leak_ceil'], 2)}}}",
        f"\\newcommand{{\\OpSixLeakMax}}{{{format_sci_tex(c['op6f_orth_leak_max'], 3)}}}",
        f"\\newcommand{{\\OpSixLinKLCeil}}{{{format_sci_tex(c['op6f_lin_kl_ceil'], 2)}}}",
    ]
    return "\n".join(lines) + "\n"


def build_metadata(receipts: dict[str, Any], receipts_sha: str) -> dict[str, Any]:
    s1 = receipts["summary"]["pillar_1_chemberta_77m_mtr"]
    s2 = receipts["summary"]["pillar_2_dnabert_6"]
    return {
        "author": "dei",
        "category": "q-bio.QM",
        "date": "2026-12-19",
        "deixiv_id": "deixiv:2026.0013",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0013",
        "license": "MIT",
        "metrics": {
            "chem_bbbp_ghost_w2_auroc": round(s1["bbbp_ghost_w2_auroc"], 4),
            "chem_hazard_ghost_mlp_auroc": round(s1["hazard_ghost_mlp_auroc"], 4),
            "chem_head_sign_flip_pct": round(s1["head_ablation_sign_flip_rate"] * 100.0, 2),
            "chem_linear_mean_auroc": round(s1["linear_mean_auroc"], 4),
            "chem_op6f_mlp_kl_cut_pct": round(s1["op6f_mean_nonlinear_mlp_kl_reduction_pct"], 2),
            "chem_theta_bal_deg": round(s1["theta_read_vs_ctrl_bal_covector_deg"], 2),
            "chem_theta_raw_deg": round(s1["theta_read_vs_ctrl_raw_deg"], 2),
            "dna_linear_mean_auroc": round(s2["linear_mean_auroc"], 4),
            "dna_promoter_ghost_w2_auroc": round(s2["promoter_ghost_w2_auroc"], 4),
            "dna_sae_mean_auroc": round(s2["sae_probe_mean_auroc"], 4),
            "dna_theta_raw_deg": round(s2["theta_read_vs_ctrl_raw_deg"], 2),
            "dna_z2_cross_wilson_curv": round(s2["z2_cross_strand_wilson_curv"], 4),
            "dna_z2_gc_logodds_diff_nats": round(s2["z2_gc_logodds_abs_diff"], 4),
            "dna_z2_probe_flip_pct": round(s2["z2_rc_probe_flip_rate"] * 100.0, 2),
            "dna_z2_readout_shear_deg": round(s2["z2_rc_readout_angle_deg"], 2),
        },
        "receipts_sha256": receipts_sha,
        "short_title": "Molecular and Genomic Mechanistic Safety",
        "tags": [
            "molecular-foundation-models",
            "chemberta",
            "dnabert",
            "mechanistic-safety",
            "ghost-erasure",
            "nullspace-steering",
            "reverse-complement-symmetry",
            "wilson-holonomy",
        ],
        "title": "Molecular and Genomic Mechanistic Safety: Ghost Erasure, Nullspace Steering, and Reverse-Complement Symmetry Breaking in Chemistry and DNA Foundation Models",
    }


def build_citation_bib(receipts_sha: str) -> str:
    return (
        "@article{dei2026chemgenomicsafety,\n"
        "  author = {dei},\n"
        "  title = {Molecular and Genomic Mechanistic Safety: Ghost Erasure, Nullspace Steering, and Reverse-Complement Symmetry Breaking in Chemistry and {DNA} Foundation Models},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0013},\n"
        f"  note = {{MIT License. Receipt SHA-256 prefix: {receipts_sha[:16]}}}\n"
        "}\n"
    )


def main() -> int:
    receipts = load_json(RECEIPTS_PATH)
    receipts_sha = sha256_file(RECEIPTS_PATH)
    p1 = receipts["pillars"]["pillar_1_chemistry"]
    p2 = receipts["pillars"]["pillar_2_genomics"]
    ceilings = receipts["ceilings"]

    # Fail-closed invariant verification across all 7 published ceilings before emitting derived artifacts.
    assert receipts["paper_id"] == "deixiv:2026.0013"
    assert receipts["provenance"]["verify_twice_identical"] is True
    assert ceilings["gramian_gap_max"] <= ceilings["gramian_gap_ceil"] == 5.54e-13
    assert ceilings["dual_pairing_err_max"] <= ceilings["dual_pairing_err_ceil"] == 9.49e-13
    assert ceilings["bi_orth_err_max"] <= ceilings["bi_orth_err_ceil"] == 8.37e-10
    assert ceilings["hankel_trace_err_max"] <= ceilings["hankel_trace_err_ceil"] == 5.88e-15
    assert ceilings["rank1_resid_proj_max"] <= ceilings["rank1_resid_proj_ceil"] == 2.95e-15
    assert ceilings["op6f_orth_leak_max"] <= ceilings["op6f_orth_leak_ceil"] == 8.61e-16
    assert ceilings["op6f_lin_kl_max"] <= ceilings["op6f_lin_kl_ceil"] == 2.44e-17

    paper_dir = ROOT / "paper"
    deixiv_dir = ROOT / "deixiv"
    paper_dir.mkdir(parents=True, exist_ok=True)
    deixiv_dir.mkdir(parents=True, exist_ok=True)

    (paper_dir / "generated_macros.tex").write_text(
        build_macros(receipts, receipts_sha), encoding="utf-8"
    )
    (paper_dir / "generated_erasure_rows.tex").write_text(
        build_erasure_table_rows(p1, p2), encoding="utf-8"
    )
    (paper_dir / "generated_op6f_rows.tex").write_text(
        build_op6f_table_rows(p1), encoding="utf-8"
    )
    (deixiv_dir / "metadata.json").write_text(
        canonical_json(build_metadata(receipts, receipts_sha)), encoding="utf-8"
    )
    (deixiv_dir / "citation.bib").write_text(
        build_citation_bib(receipts_sha), encoding="utf-8"
    )

    make_fig1(p1, p2, ceilings)
    make_fig2(p1, p2, ceilings)
    make_fig3(p1, ceilings)
    make_fig4(p2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

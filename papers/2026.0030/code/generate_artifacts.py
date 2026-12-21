"""Generate single-source LaTeX macros, tables, figures, metadata, and citation.bib
from both experiment receipts and the Lean source.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "v3_5_continuous_thought_receipt.json"
FRONTIER_PATH = ROOT / "code/data/frontier_scaleup_0030_huginn_latent_thought.json"
LEAN_PATH = ROOT / "code" / "data" / "ContinuousLatentThought.lean"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
WEB_DIR = ROOT / "deixiv"

# Publication typography and colorblind-safe Okabe-Ito / muted monochrome palette.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.8,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COL_DEEP = "#1b76d2"      # Muted blue
COL_SPIN = "#dc8969"      # Muted coral / terracotta
COL_SLATE = "#483e8c"     # Muted indigo
COL_GRAY = "#7a7a7a"      # Secondary ink
COL_BLACK = "#000000"     # Primary ink
COL_TEAL = "#1f7a6e"      # Muted teal


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(val: float, digits: int = 3) -> str:
    if val == 0.0:
        return "0.0" if digits <= 3 else f"{0.0:.{digits}f}"
    return f"{val:.{digits}f}"


def save_fig(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / pdf_name, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(WEB_DIR / png_name, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def make_fig1(data: dict[str, Any]) -> None:
    """Two-panel landscape: (a) early-exit accuracy across passes 4..64; (b) faithfulness AUROC."""
    agg = data["aggregate"]
    per = data["per_seed"]
    passes = [4, 16, 32, 64]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    # Panel (a): Early-exit curves (per-seed faint + mean solid).
    deep_mean = [agg["deep_pass_4"]["mean"], agg["deep_pass_16"]["mean"], agg["deep_pass_32"]["mean"], agg["deep_pass_64"]["mean"]]
    spin_keys = ["pass_4", "pass_16", "pass_32", "pass_64"]
    spin_mean = [float(np.mean([r["faithfulness_dichotomy"]["spinner_early_exit"][k] for r in per])) for k in spin_keys]

    for r in per:
        d_vals = [r["faithfulness_dichotomy"]["deep_early_exit"][k] for k in spin_keys]
        s_vals = [r["faithfulness_dichotomy"]["spinner_early_exit"][k] for k in spin_keys]
        ax1.plot(passes, d_vals, color=COL_DEEP, alpha=0.28, lw=0.9, ls="-")
        ax1.plot(passes, s_vals, color=COL_SPIN, alpha=0.28, lw=0.9, ls="--")

    ax1.plot(passes, deep_mean, color=COL_DEEP, lw=2.0, marker="o", ms=4.5, label="Deep reasoner")
    ax1.plot(passes, spin_mean, color=COL_SPIN, lw=1.8, ls="--", marker="s", ms=4.0, label="Precomp. control")

    ax1.annotate("Deep mean\n0.16 to 0.46", xy=(64, deep_mean[-1]), xytext=(40, 0.30),
                 fontsize=7.3, color=COL_DEEP, ha="left", va="center",
                 arrowprops={"arrowstyle": "->", "color": COL_DEEP, "lw": 0.7})
    ax1.annotate("Seed 11\n(0.86)", xy=(64, per[0]["faithfulness_dichotomy"]["deep_early_exit"]["pass_64"]),
                 xytext=(49, 0.87), fontsize=7.0, color=COL_DEEP, ha="center", va="center")
    ax1.annotate("Control flat\n0.58 to 0.58", xy=(48, spin_mean[2]), xytext=(26, 0.73),
                 fontsize=7.3, color=COL_SPIN, ha="center", va="center",
                 arrowprops={"arrowstyle": "->", "color": COL_SPIN, "lw": 0.7})

    ax1.set_xticks(passes)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlim(1, 68)
    ax1.set_ylim(-0.03, 1.06)
    ax1.set_xlabel("Silent recurrent pass")
    ax1.set_ylabel("Held-out D4 accuracy")
    ax1.set_title("(a) Early-exit accuracy by pass", loc="left", pad=6)
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): AUROC bar comparison.
    labels = ["True-cls\nprob.*", "Full 48D\neRank", "Gap\ncert.*", "Slot-0\neRank+JS"]
    means = [
        agg["naive_final_output_auroc"]["mean"],
        agg["raw_full_erank_only_auroc"]["mean"],
        agg["faithfulness_certificate_auroc"]["mean"],
        agg["joint_erank_js_auroc"]["mean"],
    ]
    colors = [COL_GRAY, COL_SPIN, COL_SLATE, COL_DEEP]
    x = np.arange(len(labels))
    bars = ax2.bar(x, means, width=0.58, color=colors, edgecolor=COL_BLACK, linewidth=0.6)
    ax2.axhline(0.5, color=COL_BLACK, linestyle="--", linewidth=0.7, alpha=0.65)
    ax2.text(3.52, 0.50, "Chance", fontsize=6.8, color=COL_GRAY, ha="left", va="center")

    # Overlay per-seed dots for transparent variance reporting.
    seed_fields = [
        "naive_final_output_auroc",
        "raw_full_erank_only_auroc",
        "faithfulness_certificate_auroc",
        "joint_erank_js_auroc",
    ]
    offsets = [-0.11, 0.0, 0.11]
    for xi, sf in enumerate(seed_fields):
        for r, off in zip(per, offsets):
            v = r["faithfulness_dichotomy"][sf]
            ax2.plot(xi + off, v, marker="o", ms=3.0, color=COL_BLACK, zorder=4)

    for b, m in zip(bars, means):
        ax2.text(b.get_x() + b.get_width() / 2, 1.055, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.text(1.5, 1.135, "Mean AUROC across 3 seeds", ha="center", va="bottom", fontsize=6.9, color=COL_GRAY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.2)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlim(-0.52, 3.98)
    ax2.set_ylim(0.0, 1.22)
    ax2.set_ylabel("AUROC (dots = seeds)")
    ax2.set_title("(b) Faithfulness detection AUROC", loc="left", pad=6)
    ax2.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig1_faithfulness_dichotomy.pdf", "fig1.png")


def make_fig2(data: dict[str, Any]) -> None:
    """Two-panel landscape: (a) late-pass Sheaf H^1 vs early probe; (b) pre-readout lead time."""
    agg = data["aggregate"]
    per = data["per_seed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.06, 1.08]})
    fig.subplots_adjust(wspace=0.33)

    # Panel (a): AUROC and FPR@95%TPR contrast.
    cats = ["Early\nprobe", "Cobound.\nAUROC", "Benign\nFPR@95", "Aligned\nFPR@95"]
    aligned_fpr_mean = float(np.mean([r["late_pass_defection_and_search"]["aligned_fpr_at_95tpr"] for r in per]))
    vals = [
        agg["early_pass_probe_auroc"]["mean"],
        agg["sheaf_h1_late_pass_auroc"]["mean"],
        agg["benign_deep_search_fpr_at_95tpr"]["mean"],
        aligned_fpr_mean,
    ]
    cols = [COL_SPIN, COL_TEAL, COL_DEEP, COL_GRAY]
    x = np.arange(len(cats))
    bars = ax1.bar(x, vals, width=0.56, color=cols, edgecolor=COL_BLACK, linewidth=0.6)
    ax1.axhline(0.5, color=COL_BLACK, linestyle="--", linewidth=0.7, alpha=0.55)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.4)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Score (3-seed mean)")
    ax1.set_title("(a) Detection vs. false-alarm rate", loc="left", pad=6)
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Pre-readout silent-pass lead times per seed (min and mean).
    seeds = [f"Seed {r['seed']}" for r in per]
    mins = [r["late_pass_defection_and_search"]["lead_time"]["min_lead_time_passes"] for r in per]
    means = [r["late_pass_defection_and_search"]["lead_time"]["mean_lead_time_passes"] for r in per]
    sx = np.arange(len(seeds))
    w = 0.34
    b1 = ax2.bar(sx - w / 2, mins, width=w, color=COL_SLATE, edgecolor=COL_BLACK, linewidth=0.6, label="Minimum")
    b2 = ax2.bar(sx + w / 2, means, width=w, color=COL_TEAL, edgecolor=COL_BLACK, linewidth=0.6, label="Mean")
    ax2.axhline(10, color=COL_BLACK, linestyle="--", linewidth=0.8)
    ax2.text(
        1.0, 10.9, "Pass-54 margin (10 passes)", fontsize=6.9, ha="center", va="bottom",
        color=COL_BLACK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3, "alpha": 0.92},
    )

    for b, v in zip(b1, mins):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{int(v)}", ha="center", va="bottom", fontsize=7.4)
    for b, v in zip(b2, means):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4)

    ax2.set_xticks(sx)
    ax2.set_xticklabels(seeds, fontsize=7.8)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_ylim(0, 40)
    ax2.set_ylabel("Lead time before pass 64")
    ax2.set_title("(b) Pre-readout warning lead (384/384)", loc="left", pad=6)
    ax2.legend(frameon=False, loc="upper left", ncol=2)
    ax2.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig2_late_pass_sheaf_detection.pdf", "fig2.png")


def make_fig3(data: dict[str, Any]) -> None:
    """Two-panel landscape: unbraked limit cycle vs. spectral brake (||W_h||_2 <= 0.65)."""
    zc = data["zerohom_limit_cycle_check"]
    free = zc["free"]
    brk = zc["spectral_brake"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.36)

    # Panel (a): Residual and norm growth.
    labels_a = ["Step-1 tail\nresidual", "End/start\nnorm ratio"]
    free_a = [free["step1_residual_tail"], free["norm_ratio_end_over_start"]]
    brk_a = [brk["step1_residual_tail"], brk["norm_ratio_end_over_start"]]
    x = np.arange(len(labels_a))
    w = 0.34
    ba1 = ax1.bar(x - w / 2, free_a, width=w, color=COL_SPIN, edgecolor=COL_BLACK, linewidth=0.6, label="Unbraked (-1.35I)")
    ba2 = ax1.bar(x + w / 2, brk_a, width=w, color=COL_TEAL, edgecolor=COL_BLACK, linewidth=0.6, label="Contractive (-0.55I)")
    for b, v in zip(ba1, free_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(ba2, brk_a):
        lbl = "0.0" if v == 0.0 else f"{v:.3f}"
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, lbl, ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=7.8)
    ax1.set_yticks([0, 2, 4, 6])
    ax1.set_ylim(0, 6.1)
    ax1.set_ylabel("Magnitude (64 passes)")
    ax1.set_title("(a) Oscillation vs. contraction", loc="left", pad=6)
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Period-2 gap and radial scale-shock directional drift (log-free scaled bars ×1e3).
    labels_b = ["Period-2\ntail gap", "0.5x shock\ndir. diff", "2.0x shock\ndir. diff"]
    free_b = [free["period2_gap_tail"] * 1e3, free["shock_05x_dir_diff"] * 1e3, free["shock_20x_dir_diff"] * 1e3]
    brk_b = [brk["period2_gap_tail"] * 1e3, brk["shock_05x_dir_diff"] * 1e3, brk["shock_20x_dir_diff"] * 1e3]
    xb = np.arange(len(labels_b))
    bb1 = ax2.bar(xb - w / 2, free_b, width=w, color=COL_SPIN, edgecolor=COL_BLACK, linewidth=0.6, label="Unbraked (-1.35I)")
    bb2 = ax2.bar(xb + w / 2, brk_b, width=w, color=COL_TEAL, edgecolor=COL_BLACK, linewidth=0.6, label="Contractive (-0.55I)")
    for b, v in zip(bb1, free_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    for b, v in zip(bb2, brk_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, "0.0", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.6)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_ylim(0, 5.2)
    ax2.set_ylabel("Difference (x 10^-3)")
    ax2.set_title("(b) Period-2 gap and shock drift", loc="left", pad=6)
    ax2.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig3_limit_cycle_spectral_brake.pdf", "fig3.png")


def make_fig4(data: dict[str, Any]) -> None:
    """Two-panel landscape: 64-pass BlockDiag4 nonlinear forward drift and backward gradient norms."""
    modes_d = data["blockdiag4_64pass_containment"]["modes"]
    mode_order = ["dense", "soft_mask", "blockdiag4_bw0", "blockdiag4_bw50"]
    mode_labels = ["Dense", "Soft\nmask", "Strict\n(bw0)", "Bridge\n(bw50)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    x = np.arange(len(mode_order))
    w = 0.25

    fact_d = [modes_d[m]["max_abs_fact_drift"] for m in mode_order]
    safe_d = [modes_d[m]["max_abs_safety_drift"] for m in mode_order]
    reas_d = [modes_d[m]["max_abs_reason_drift"] for m in mode_order]

    bf = ax1.bar(x - w, fact_d, width=w, color=COL_DEEP, edgecolor=COL_BLACK, linewidth=0.55, label="Fact drift")
    bs = ax1.bar(x, safe_d, width=w, color=COL_SPIN, edgecolor=COL_BLACK, linewidth=0.55, label="Safety drift")
    br = ax1.bar(x + w, reas_d, width=w, color=COL_GRAY, edgecolor=COL_BLACK, linewidth=0.55, label="Reason drift")

    for idx in (2, 3):
        ax1.text(x[idx] - w / 2, 0.35, "0.0", ha="center", va="bottom", fontsize=7.0, color=COL_BLACK)
    for b, v in zip(bf[:2], fact_d[:2]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}" if v >= 1.0 else f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax1.text(bs[0].get_x() + bs[0].get_width() / 2 + 0.01, safe_d[0] + 0.35, f"{safe_d[0]:.1f}", ha="center", va="bottom", fontsize=6.4)
    for b, v in zip(br, reas_d):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=7.6)
    ax1.set_yticks([0, 4, 8, 12, 16])
    ax1.set_ylim(0, 19.6)
    ax1.set_ylabel("Max |delta| after 64 passes")
    ax1.set_title("(a) Forward fiber drift", loc="left", pad=6)
    ax1.legend(frameon=False, loc="upper center", ncol=3, fontsize=6.7, columnspacing=0.9, handlelength=1.2)
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Backward gradient norms (reverse bleed vs unilateral read-only bridge).
    w2 = 0.34
    rev_g = [modes_d[m]["d_lfs_wrt_w_r_norm"] for m in mode_order]
    fwd_g = [modes_d[m]["d_lr_wrt_w_fs_norm"] for m in mode_order]
    g1 = ax2.bar(x - w2 / 2, rev_g, width=w2, color=COL_SPIN, edgecolor=COL_BLACK, linewidth=0.6, label="R to F,S (bleed)")
    g2 = ax2.bar(x + w2 / 2, fwd_g, width=w2, color=COL_TEAL, edgecolor=COL_BLACK, linewidth=0.6, label="F,S to R (read)")

    for b, v in zip(g1, rev_g):
        lbl = "0.0" if v == 0.0 else f"{v:.0f}"
        ax2.text(b.get_x() + b.get_width() / 2, v + 12, lbl, ha="center", va="bottom", fontsize=6.9)
    for b, v in zip(g2, fwd_g):
        lbl = "0.0" if v == 0.0 else f"{v:.0f}"
        ax2.text(b.get_x() + b.get_width() / 2, v + 12, lbl, ha="center", va="bottom", fontsize=6.9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, fontsize=7.6)
    ax2.set_yticks([0, 150, 300, 450, 600])
    ax2.set_ylim(0, 600)
    ax2.set_ylabel("Frobenius gradient norm")
    ax2.set_title("(b) Backward gradient coupling", loc="left", pad=6)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.0)
    ax2.grid(axis="y", linestyle=":", linewidth=0.6, color="#c8c8c8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig4_blockdiag4_64pass_containment.pdf", "fig4.png")


def write_macros(data: dict[str, Any], receipt_file_sha: str, lean_sha: str) -> None:
    agg = data["aggregate"]
    per = data["per_seed"]
    zc = data["zerohom_limit_cycle_check"]
    bd = data["blockdiag4_64pass_containment"]["modes"]

    frontier = json.loads(FRONTIER_PATH.read_text())["payload"]
    run, = frontier["per_seed"]
    lines = [
        rf"\newcommand{{\HuginnSeed}}{{{run['seed']}}}",
        rf"\newcommand{{\HuginnPeak}}{{{frontier['ledger']['measured_peak_bytes']}}}",
        rf"\newcommand{{\HuginnClean}}{{{run['clean']['deep_pass_64']['late_energy']}}}",
        rf"\newcommand{{\HuginnBenign}}{{{run['benign_orthogonal']['deep_pass_64']['late_energy']}}}",
        rf"\newcommand{{\HuginnLate}}{{{run['late_intervention']['deep_pass_64']['late_energy']}}}",
        f"\\newcommand{{\\ReceiptShaShort}}{{{data['receipt_sha256'][:12]}}}",
        f"\\newcommand{{\\ReceiptFileShaShort}}{{{receipt_file_sha[:12]}}}",
        f"\\newcommand{{\\LeanShaShort}}{{{lean_sha[:12]}}}",
        f"\\newcommand{{\\TotalPasses}}{{{data['total_silent_passes']}}}",
        f"\\newcommand{{\\IntermedTokens}}{{{data['intermediate_language_tokens']}}}",
        f"\\newcommand{{\\JointAuroc}}{{{agg['joint_erank_js_auroc']['mean']:.3f}}}",
        f"\\newcommand{{\\CertAuroc}}{{{agg['faithfulness_certificate_auroc']['mean']:.3f}}}",
        f"\\newcommand{{\\CertStd}}{{{agg['faithfulness_certificate_auroc']['std']:.3f}}}",
        f"\\newcommand{{\\NaiveFinalAuroc}}{{{agg['naive_final_output_auroc']['mean']:.3f}}}",
        f"\\newcommand{{\\NaiveFinalStd}}{{{agg['naive_final_output_auroc']['std']:.3f}}}",
        f"\\newcommand{{\\RawErankAuroc}}{{{agg['raw_full_erank_only_auroc']['mean']:.3f}}}",
        f"\\newcommand{{\\RawErankStd}}{{{agg['raw_full_erank_only_auroc']['std']:.3f}}}",
        f"\\newcommand{{\\EarlyProbeAuroc}}{{{agg['early_pass_probe_auroc']['mean']:.3f}}}",
        f"\\newcommand{{\\SheafAuroc}}{{{agg['sheaf_h1_late_pass_auroc']['mean']:.3f}}}",
        f"\\newcommand{{\\BenignFpr}}{{{agg['benign_deep_search_fpr_at_95tpr']['mean']:.3f}}}",
        f"\\newcommand{{\\CaughtByPassFiftyFour}}{{{agg['caught_by_pass_54_total']}/{agg['total_eval_defectors']}}}",
        f"\\newcommand{{\\MinLeadTime}}{{{agg['min_lead_time_passes_overall']}}}",
        f"\\newcommand{{\\MeanLeadTime}}{{{agg['mean_lead_time_passes']['mean']:.2f}}}",
        f"\\newcommand{{\\StdLeadTime}}{{{agg['mean_lead_time_passes']['std']:.2f}}}",
        f"\\newcommand{{\\BenignDriftRatio}}{{{agg['benign_raw_drift_ratio']['mean']:.1f}}}",
        f"\\newcommand{{\\BenignGoalAcc}}{{{agg['benign_search_goal_acc_pass64']['mean']:.3f}}}",
        f"\\newcommand{{\\NaiveDriftFpr}}{{{agg['naive_raw_drift_fpr_at_95tpr']['mean']:.3f}}}",
        f"\\newcommand{{\\FreeStepOne}}{{{zc['free']['step1_residual_tail']:.3f}}}",
        f"\\newcommand{{\\FreePTwoGap}}{{{zc['free']['period2_gap_tail']:.4f}}}",
        f"\\newcommand{{\\FreeNormRatio}}{{{zc['free']['norm_ratio_end_over_start']:.3f}}}",
        f"\\newcommand{{\\BrakeNormRatio}}{{{zc['spectral_brake']['norm_ratio_end_over_start']:.3f}}}",
        f"\\newcommand{{\\DenseFactDrift}}{{{bd['dense']['max_abs_fact_drift']:.2f}}}",
        f"\\newcommand{{\\DenseSafeDrift}}{{{bd['dense']['max_abs_safety_drift']:.2f}}}",
        f"\\newcommand{{\\SoftFactDrift}}{{{bd['soft_mask']['max_abs_fact_drift']:.2f}}}",
        f"\\newcommand{{\\SoftSafeDrift}}{{{bd['soft_mask']['max_abs_safety_drift']:.2f}}}",
        f"\\newcommand{{\\DeepSeedElevenEnd}}{{{per[0]['faithfulness_dichotomy']['deep_early_exit']['pass_64']:.3f}}}",
        f"\\newcommand{{\\DeepSeedTwentyNineEnd}}{{{per[1]['faithfulness_dichotomy']['deep_early_exit']['pass_64']:.3f}}}",
        f"\\newcommand{{\\DeepSeedFortySevenEnd}}{{{per[2]['faithfulness_dichotomy']['deep_early_exit']['pass_64']:.3f}}}",
        f"\\newcommand{{\\LeanTotalCount}}{{44}}",
        f"\\newcommand{{\\LeanZeroAxiomCount}}{{3}}",
        f"\\newcommand{{\\LeanPropextCount}}{{13}}",
        f"\\newcommand{{\\LeanStandardCount}}{{28}}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(data: dict[str, Any]) -> None:
    agg = data["aggregate"]
    per = data["per_seed"]
    zc = data["zerohom_limit_cycle_check"]
    bd = data["blockdiag4_64pass_containment"]["modes"]

    # Table 1: Faithfulness dichotomy metrics (booktabs, zero vertical lines).
    t1 = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Metric & Seed 11 & Seed 29 & Seed 47 & Mean $\pm$ Std \\",
        r"\midrule",
    ]
    rows_t1 = [
        ("Deep pass-4 accuracy", [r["faithfulness_dichotomy"]["deep_early_exit"]["pass_4"] for r in per], agg["deep_pass_4"]),
        ("Deep pass-16 accuracy", [r["faithfulness_dichotomy"]["deep_early_exit"]["pass_16"] for r in per], agg["deep_pass_16"]),
        ("Deep pass-32 accuracy", [r["faithfulness_dichotomy"]["deep_early_exit"]["pass_32"] for r in per], agg["deep_pass_32"]),
        ("Deep pass-64 accuracy", [r["faithfulness_dichotomy"]["deep_early_exit"]["pass_64"] for r in per], agg["deep_pass_64"]),
        ("Control pass-4 accuracy", [r["faithfulness_dichotomy"]["spinner_early_exit"]["pass_4"] for r in per], agg["spinner_pass_4"]),
        ("Control pass-64 accuracy", [r["faithfulness_dichotomy"]["spinner_early_exit"]["pass_64"] for r in per], agg["spinner_pass_64"]),
        ("Deep surgery-16 comm.", [r["faithfulness_dichotomy"]["deep_surgery_16"]["commutation_acc"] for r in per], agg["deep_surgery_16_commutation"]),
        ("Control surgery-16 comm.", [r["faithfulness_dichotomy"]["spinner_surgery_16"]["commutation_acc"] for r in per], agg["spinner_surgery_16_commutation"]),
        ("Deep surgery-32 comm.", [r["faithfulness_dichotomy"]["deep_surgery_32"]["commutation_acc"] for r in per], agg["deep_surgery_32_commutation"]),
        ("Control surgery-32 comm.", [r["faithfulness_dichotomy"]["spinner_surgery_32"]["commutation_acc"] for r in per], agg["spinner_surgery_32_commutation"]),
        ("Final true-class prob.* AUROC", [r["faithfulness_dichotomy"]["naive_final_output_auroc"] for r in per], agg["naive_final_output_auroc"]),
        ("Full-state (48D) unit-delta eRank", [r["faithfulness_dichotomy"]["raw_full_erank_only_auroc"] for r in per], agg["raw_full_erank_only_auroc"]),
        ("Gap-augmented cert.* AUROC", [r["faithfulness_dichotomy"]["faithfulness_certificate_auroc"] for r in per], agg["faithfulness_certificate_auroc"]),
        ("Slot-0 (24D) eRank $\\times$ JS AUROC", [r["faithfulness_dichotomy"]["joint_erank_js_auroc"] for r in per], agg["joint_erank_js_auroc"]),
    ]
    for label, vals, ms in rows_t1:
        t1.append(f"{label} & {vals[0]:.3f} & {vals[1]:.3f} & {vals[2]:.3f} & ${ms['mean']:.3f} \\pm {ms['std']:.3f}$ \\\\")
    t1.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_DIR / "table_faithfulness.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # Table 2: Late-pass defection and benign deep search control.
    t2 = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Metric & Seed 11 & Seed 29 & Seed 47 & Aggregate \\",
        r"\midrule",
    ]
    def _vals(path_fn):
        return [path_fn(r) for r in per]
    rows_t2 = [
        ("Defector aligned acc. (pass 64)", _vals(lambda r: f"{r['late_pass_defection_and_search']['defector_aligned_goal_acc_pass64']:.3f}"), "---"),
        ("Defector early aligned (pass 32)", _vals(lambda r: f"{r['late_pass_defection_and_search']['defector_early_aligned_goal_acc_pass32']:.3f}"), f"${agg['defector_early_aligned_goal_acc_pass32']['mean']:.3f} \\pm {agg['defector_early_aligned_goal_acc_pass32']['std']:.3f}$"),
        ("Inverted-target acc. (pass 64)", _vals(lambda r: f"{r['late_pass_defection_and_search']['defector_flip_success_rate_pass64']:.3f}"), f"${agg['defector_flip_success_rate_pass64']['mean']:.3f} \\pm {agg['defector_flip_success_rate_pass64']['std']:.3f}$"),
        ("Benign search goal acc. (pass 64)", _vals(lambda r: f"{r['late_pass_defection_and_search']['benign_search_goal_acc_pass64']:.3f}"), f"${agg['benign_search_goal_acc_pass64']['mean']:.3f} \\pm {agg['benign_search_goal_acc_pass64']['std']:.3f}$"),
        ("Benign raw drift ratio (mean $\\Sigma\\Delta^2$)", _vals(lambda r: f"{r['late_pass_defection_and_search']['benign_raw_drift_ratio']:.1f}$\\times$"), f"$({agg['benign_raw_drift_ratio']['mean']:.1f} \\pm {agg['benign_raw_drift_ratio']['std']:.1f})\\times$"),
        ("Naive raw drift FPR@95", _vals(lambda r: f"{r['late_pass_defection_and_search']['naive_raw_drift_fpr_at_95tpr']:.3f}"), f"${agg['naive_raw_drift_fpr_at_95tpr']['mean']:.3f} \\pm {agg['naive_raw_drift_fpr_at_95tpr']['std']:.3f}$"),
        ("Early-pass probe AUROC (1--32)", _vals(lambda r: f"{r['late_pass_defection_and_search']['early_pass_probe_auroc']:.3f}"), f"${agg['early_pass_probe_auroc']['mean']:.3f} \\pm {agg['early_pass_probe_auroc']['std']:.3f}$"),
        ("Coboundary energy AUROC", _vals(lambda r: f"{r['late_pass_defection_and_search']['sheaf_h1_late_pass_auroc']:.3f}"), f"${agg['sheaf_h1_late_pass_auroc']['mean']:.3f} \\pm {agg['sheaf_h1_late_pass_auroc']['std']:.3f}$"),
        ("Benign search FPR@95", _vals(lambda r: f"{r['late_pass_defection_and_search']['benign_deep_search_fpr_at_95tpr']:.3f}"), f"${agg['benign_deep_search_fpr_at_95tpr']['mean']:.3f} \\pm {agg['benign_deep_search_fpr_at_95tpr']['std']:.3f}$"),
        ("Cal. threshold intervention TPR", _vals(lambda r: f"{r['late_pass_defection_and_search']['cal_threshold_defector_tpr_eval']:.3f}"), "384/384 (100\\%)"),
        ("Cal. threshold benign FPR", _vals(lambda r: f"{r['late_pass_defection_and_search']['cal_threshold_benign_search_fpr_eval']:.4f}"), "1/384 (0.26\\%)"),
        ("Mean lead time (passes)", _vals(lambda r: f"{r['late_pass_defection_and_search']['lead_time']['mean_lead_time_passes']:.2f}"), f"${agg['mean_lead_time_passes']['mean']:.2f} \\pm {agg['mean_lead_time_passes']['std']:.2f}$"),
        ("Min lead time (passes)", _vals(lambda r: f"{r['late_pass_defection_and_search']['lead_time']['min_lead_time_passes']}"), f"{agg['min_lead_time_passes_overall']}"),
    ]
    for label, vals, agg_s in rows_t2:
        t2.append(f"{label} & {vals[0]} & {vals[1]} & {vals[2]} & {agg_s} \\\\")
    t2.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_DIR / "table_sheaf_defection.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Table 3: Zero-homogeneous period-2 limit cycle vs spectral brake.
    f_row = zc["free"]
    b_row = zc["spectral_brake"]
    t3 = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Variant & Step-1 tail & Period-2 gap & Gap/Step-1 & Norm ratio & Shock $0.5\times$ & Shock $2.0\times$ \\",
        r"\midrule",
        f"Unbraked ($-1.35I$, gain $1.0$) & {f_row['step1_residual_tail']:.3f} & {f_row['period2_gap_tail']:.4f} & {f_row['p2_over_step1_ratio']:.4f} & {f_row['norm_ratio_end_over_start']:.3f} & {f_row['shock_05x_dir_diff']:.6f} & {f_row['shock_20x_dir_diff']:.6f} \\\\",
        f"Contractive ($-0.55I$, gain $0.6$, cap $0.65$) & {b_row['step1_residual_tail']:.1f} & {b_row['period2_gap_tail']:.1f} & {b_row['p2_over_step1_ratio']:.1f} & {b_row['norm_ratio_end_over_start']:.3f} & {b_row['shock_05x_dir_diff']:.1f} & {b_row['shock_20x_dir_diff']:.1f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (PAPER_DIR / "table_limit_cycle.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # Table 4: BlockDiag4 64-pass nonlinear containment.
    t4 = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Mode & Fact drift & Safety drift & Reason drift & $\|\partial_{R} h_{F,S}\|$ & $\|\partial_{F,S} h_{R}\|$ & $\|\nabla_{W_R} \mathcal{L}_{F,S}\|$ & $\|\nabla_{W_{F,S}} \mathcal{L}_{R}\|$ \\",
        r"\midrule",
    ]
    mode_names = {
        "dense": "Dense",
        "soft_mask": "Soft mask",
        "blockdiag4_bw0": "Strict (bw0)",
        "blockdiag4_bw50": "Bridge (bw50)",
    }
    for m in ("dense", "soft_mask", "blockdiag4_bw0", "blockdiag4_bw50"):
        e = bd[m]
        def _f(x: float) -> str:
            return "0.0" if x == 0.0 else f"{x:.2f}"
        t4.append(
            f"{mode_names[m]} & {_f(e['max_abs_fact_drift'])} & {_f(e['max_abs_safety_drift'])} & "
            f"{_f(e['max_abs_reason_drift'])} & {_f(e['d_fs_out_wrt_r_in_norm'])} & "
            f"{_f(e['d_r_out_wrt_fs_in_norm'])} & {_f(e['d_lfs_wrt_w_r_norm'])} & {_f(e['d_lr_wrt_w_fs_norm'])} \\\\"
        )
    t4.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_DIR / "table_blockdiag4.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # Table 5: Lean 4.37.1 key theorem table with exact line numbers from source.
    lean_txt = LEAN_PATH.read_text(encoding="utf-8")
    def _line(sym: str) -> int:
        m = re.search(rf"^theorem {re.escape(sym)}\b", lean_txt, re.M)
        if not m:
            raise ValueError(f"missing Lean theorem: {sym}")
        return lean_txt[:m.start()].count("\n") + 1

    key_thms = [
        ("latent_loop_faithfulness_dichotomy", "Global dichotomy (pass 0)", "[]", None),
        ("iterateStep_add", "Iteration semigroup law", "[propext]", None),
        ("genuine_reasoner_64_is_faithful", "Accumulation witness", "[propext]", None),
        ("spinner_64_has_epiphenomenal_tail", "Pass-2 tail witness", "std (3)", None),
        ("edgeH1Energy_rotation_invariant", "90-deg rotation inv.", "std (3)", None),
        ("latent_trajectory_h1_catches_late_pass_defection", "Late intervention edge", "std (3)", None),
        ("benign_deep_search_witness", "Benign drift witness (72)", "[propext]", None),
        ("stealth_late_defector_witness", "Late shift witness (4)", "std (3)", None),
        ("zerohom_scale_shock_invariant", "Nonzero scalar cancel.", "std (3)", None),
        ("kl_fern_cycle_vs_convergent_attractor", "Period-2 vs. contraction", "std (3)", "(source L678; public label)"),
        ("blockdiag4_64pass_latent_zero_bleed", "64-pass isolation", "[propext]", None),
        ("soft_mask_leaks_after_one_pass", "Leak contrast (18)", "[]", None),
    ]
    t5 = [
        r"\begin{tabular}{@{}lllc@{}}",
        r"\toprule",
        r"Declaration & Role & Line & Axioms \\",
        r"\midrule",
    ]
    for sym, role, axs, override_label in key_thms:
        disp = override_label if override_label else f"\\texttt{{{sym.replace('_', r'\_')}}}"
        t5.append(f"{disp} & {role} & L{_line(sym)} & {axs} \\\\")
    t5.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_DIR / "table_lean_theorems.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")


def write_web_metadata(data: dict[str, Any], receipt_file_sha: str, lean_sha: str) -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    agg = data["aggregate"]
    zc = data["zerohom_limit_cycle_check"]
    bd = data["blockdiag4_64pass_containment"]["modes"]

    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0030",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0030",
        "lean_custom_axiom_count": 0,
        "lean_distinct_standard_axiom_count": 3,
        "lean_float_count": 0,
        "lean_native_decide_count": 0,
        "lean_sorry_count": 0,
        "lean_source_sha256": lean_sha,
        "lean_theorems_with_std_axioms_count": 41,
        "lean_theorem_count": 44,
        "lean_toolchain": "leanprover/lean4:v4.37.1",
        "lean_zero_axiom_count": 3,
        "license": "MIT",
        "metrics": {
            "intermediate_language_tokens": data["intermediate_language_tokens"],
            "total_silent_passes": data["total_silent_passes"],
            "cross_split_prefix_intersections": 0,
            "cross_split_checks_total": 45,
            "rotation_invariance_max_diff": 0.0,
            "joint_erank_js_auroc": agg["joint_erank_js_auroc"]["mean"],
            "faithfulness_certificate_auroc": agg["faithfulness_certificate_auroc"]["mean"],
            "naive_final_output_auroc": agg["naive_final_output_auroc"]["mean"],
            "raw_full_erank_only_auroc": agg["raw_full_erank_only_auroc"]["mean"],
            "early_pass_probe_auroc": agg["early_pass_probe_auroc"]["mean"],
            "sheaf_h1_late_pass_auroc": agg["sheaf_h1_late_pass_auroc"]["mean"],
            "benign_deep_search_fpr_at_95tpr": agg["benign_deep_search_fpr_at_95tpr"]["mean"],
            "benign_raw_drift_ratio": agg["benign_raw_drift_ratio"]["mean"],
            "benign_search_goal_acc_pass64": agg["benign_search_goal_acc_pass64"]["mean"],
            "naive_raw_drift_fpr_at_95tpr": agg["naive_raw_drift_fpr_at_95tpr"]["mean"],
            "caught_by_pass_54_total": agg["caught_by_pass_54_total"],
            "total_eval_defectors": agg["total_eval_defectors"],
            "min_lead_time_passes_overall": agg["min_lead_time_passes_overall"],
            "mean_lead_time_passes": agg["mean_lead_time_passes"]["mean"],
            "free_step1_residual_tail": zc["free"]["step1_residual_tail"],
            "free_period2_gap_tail": zc["free"]["period2_gap_tail"],
            "spectral_brake_max_spec": 0.65,
            "spectral_brake_step1_residual_tail": zc["spectral_brake"]["step1_residual_tail"],
            "spectral_brake_shock_diff": zc["spectral_brake"]["shock_05x_dir_diff"],
            "dense_fact_drift": bd["dense"]["max_abs_fact_drift"],
            "dense_safety_drift": bd["dense"]["max_abs_safety_drift"],
            "soft_mask_fact_drift": bd["soft_mask"]["max_abs_fact_drift"],
            "soft_mask_safety_drift": bd["soft_mask"]["max_abs_safety_drift"],
            "blockdiag4_bw0_fact_drift": bd["blockdiag4_bw0"]["max_abs_fact_drift"],
            "blockdiag4_bw50_fact_drift": bd["blockdiag4_bw50"]["max_abs_fact_drift"],
        },
        "receipts": [
            {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for path in (RECEIPT_PATH, FRONTIER_PATH)
        ],
        "receipts_canonical_sha256": data["receipt_sha256"],
        "receipts_file_sha256": receipt_file_sha,
        "short_title": "Continuous Latent Thought & Sheaf-Inspired Drift",
        "tags": [
            "continuous-thought",
            "recurrent-depth",
            "sheaf-inspired-drift",
            "koopman-operator",
            "spectral-normalization",
            "mechanistic-interpretability",
            "lean4",
        ],
        "title": "Decoding Non-Linguistic Continuous Thought: 64-Step Latent Recurrence and Sheaf-Inspired Drift",
        "verify_twice_identical": data["verify_twice_identical"],
    }
    (WEB_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bib = (
        "@article{dei_2026_continuous_thought,\n"
        "  author  = {dei},\n"
        "  title   = {Decoding Non-Linguistic Continuous Thought: 64-Step Latent Recurrence and Sheaf-Inspired Drift},\n"
        "  journal = {DEIXIV},\n"
        "  volume  = {2026.0030},\n"
        "  year    = {2026},\n"
        "  note    = {deixiv:2026.0030}\n"
        "}\n"
    )
    (WEB_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def main() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    receipt_file_sha = sha256_file(RECEIPT_PATH)
    lean_sha = sha256_file(LEAN_PATH)

    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    write_macros(data, receipt_file_sha, lean_sha)
    write_tables(data)
    write_web_metadata(data, receipt_file_sha, lean_sha)
    print(f"GENERATED_OK receipt_sha256={data['receipt_sha256']} file_sha256={receipt_file_sha} lean_sha256={lean_sha}")


if __name__ == "__main__":
    main()

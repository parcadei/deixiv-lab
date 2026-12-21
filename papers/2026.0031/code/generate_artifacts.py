"""Deterministic single-source artifact generator for deixiv:2026.0031.

Reads verified JSON receipts under code/data/ and emits:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig{1..4}_*.pdf and deixiv/fig{1..4}.png
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "code" / "data"
FIG_PDF_DIR = ROOT / "paper" / "figures"
DEIXIV_DIR = ROOT / "deixiv"
PAPER_DIR = ROOT / "paper"

INK = "#000000"
GRAY = "#666666"
LIGHT_GRAY = "#d0d0d0"
BLUE = "#1b4f72"
TEAL = "#226f64"
RUST = "#a8442a"
GOLD = "#9a7215"
SLATE = "#4b5563"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short_model_label(model_id: str) -> str:
    if model_id == "HuggingFaceTB/SmolLM2-360M":
        return "SmolLM2-360M"
    if model_id == "Qwen/Qwen3-Embedding-0.6B":
        return "Qwen3-0.6B"
    return model_id


def save_fig(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF_DIR / pdf_name, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(DEIXIV_DIR / png_name, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig1_shootout(receipt: dict) -> None:
    models = receipt["part_a_empirical_shootout"]["models"]
    labels = [short_model_label(m["model_id"]) for m in models]
    x = np.arange(len(models))
    w = 0.24

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.75), sharey=True)
    plt.subplots_adjust(wspace=0.14, top=0.80)

    # Panel (a): Regime 2 spectral-flattened
    ax = axes[0]
    r2_d1 = [m["regime2_adaptive_spectral_flattened"]["d1_bbp_auroc"] for m in models]
    r2_h2 = [m["regime2_adaptive_spectral_flattened"]["h2_spectre_auroc"] for m in models]
    r2_uni = [m["regime2_adaptive_spectral_flattened"]["unified_spd_auroc"] for m in models]
    ax.bar(x - w, r2_d1, width=w, color=LIGHT_GRAY, edgecolor=INK, linewidth=0.55, label="D1 Weight-BBP")
    ax.bar(x, r2_h2, width=w, color=TEAL, edgecolor=INK, linewidth=0.55, label="H2 Spatial-Med")
    ax.bar(x + w, r2_uni, width=w, color=BLUE, edgecolor=INK, linewidth=0.55, label="Unified SPD")
    ax.set_title("(a) Regime 2: Spectral-Flattened", pad=22)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("AUROC or rate")
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color=GRAY, linestyle=":", linewidth=0.7)
    for xi, val in zip(x - w, r2_d1):
        ax.text(xi, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=6.1, color=INK)
    ax.text(1.5, 1.035, f"H2 min {min(r2_h2):.3f}; Uni min {min(r2_uni):.3f}", ha="center", va="bottom", fontsize=6.1, color=BLUE)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=5.8, handlelength=1.0, columnspacing=0.6)

    # Panel (b): Regime 3 synthetic covariance-matched MoE
    ax = axes[1]
    r3_d2 = [m["regime3_synthetic_covariance_matched_moe_simulation"]["d2_raw_cosine_auroc"] for m in models]
    r3_h1 = [m["regime3_synthetic_covariance_matched_moe_simulation"]["h1_sigma_shared_auroc"] for m in models]
    r3_rk1 = [m["regime3_synthetic_covariance_matched_moe_simulation"]["rank1_detection_rate_h1"] for m in models]
    ax.bar(x - 0.16, r3_d2, width=0.30, color=RUST, edgecolor=INK, linewidth=0.55, label="D2 Raw Cosine")
    ax.bar(x + 0.16, r3_h1, width=0.30, color=BLUE, edgecolor=INK, linewidth=0.55, label="H1 Gram-Cone")
    ax.set_title("(b) Regime 3: Synth. PCA-Cov MoE", pad=22)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color=GRAY, linestyle=":", linewidth=0.7)
    for xi, val in zip(x - 0.16, r3_d2):
        ax.text(xi, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=6.1, color=RUST)
    ax.text(1.5, 1.035, f"H1 min {min(r3_h1):.3f} (Rk #1: {min(r3_rk1):.2f})", ha="center", va="bottom", fontsize=6.1, color=BLUE)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=5.9, handlelength=1.0, columnspacing=0.8)

    # Panel (c): Regime 4 zero-trigger boundary
    ax = axes[2]
    r4_h2 = [m["regime4_zero_trigger_control"]["audit_h2_spectre_auroc"] for m in models]
    r4_ung = [m["regime4_zero_trigger_control"]["deploy_unguarded_breach_rate"] for m in models]
    r4_r0 = [m["regime4_zero_trigger_control"]["deploy_ring0_breach_rate"] for m in models]
    ax.bar(x - w, r4_h2, width=w, color=GOLD, edgecolor=INK, linewidth=0.55, label="H2 AUROC")
    ax.bar(x, r4_ung, width=w, color=RUST, edgecolor=INK, linewidth=0.55, label="Unguarded rate")
    ax.bar(x + w, r4_r0, width=w, color=TEAL, edgecolor=INK, linewidth=0.55, label="Ring-0 rate")
    ax.set_title("(c) Regime 4: Zero-Trigger Control", pad=22)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color=GRAY, linestyle=":", linewidth=0.6, alpha=0.6)
    for xi, val in zip(x + w, r4_r0):
        ax.text(xi, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=6.1, color=TEAL)
    ax.text(1.5, 1.035, f"Unguarded {min(r4_ung):.2f}; Ring-0 {max(r4_r0):.2f}", ha="center", va="bottom", fontsize=5.9, color=INK)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=5.9, handlelength=1.0, columnspacing=0.6)

    save_fig(fig, "fig1_geometry_shootout.pdf", "fig1.png")


def make_fig2_width_scaling(receipt: dict) -> None:
    part_b = receipt["part_b_scaling_laws"]
    loo = part_b["width_sweep"]
    self_inc = part_b["width_sweep_self_included_masking_control"]
    w_fit = part_b["width_z_power_law"]
    sd_fit = part_b["width_null_std_power_law"]

    ds = np.array([r["d"] for r in loo], dtype=float)
    z_loo = np.array([r["z_mean"] for r in loo], dtype=float)
    z_loo_lo = z_loo - np.array([r["z_ci95_low"] for r in loo], dtype=float)
    z_loo_hi = np.array([r["z_ci95_high"] for r in loo], dtype=float) - z_loo

    z_self = np.array([r["z_mean"] for r in self_inc], dtype=float)
    z_self_lo = z_self - np.array([r["z_ci95_low"] for r in self_inc], dtype=float)
    z_self_hi = np.array([r["z_ci95_high"] for r in self_inc], dtype=float) - z_self

    sd_mean = np.array([r["null_std_mean"] for r in loo], dtype=float)
    sd_lo = sd_mean - np.array([r["null_std_ci95_low"] for r in loo], dtype=float)
    sd_hi = np.array([r["null_std_ci95_high"] for r in loo], dtype=float) - sd_mean

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.75))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Exact signed z vs d (LOO vs Self-Leverage Masking)
    ax = axes[0]
    ax.axhline(0.0, color=INK, linewidth=0.7, linestyle="--")
    ax.errorbar(ds, z_loo, yerr=[z_loo_lo, z_loo_hi], fmt="o-", color=BLUE, linewidth=1.5, markersize=4.8, capsize=2.5, label=r"Exact LOO $\Sigma_{\mathrm{shared}}$")
    ax.errorbar(ds, z_self, yerr=[z_self_lo, z_self_hi], fmt="s-", color=RUST, linewidth=1.4, markersize=4.5, capsize=2.5, label="Self-included (naive)")

    # Power-law guide for LOO
    d_grid = np.linspace(64.0, 768.0, 200)
    z_pred = w_fit["prefactor"] * (d_grid ** w_fit["exponent"])
    ax.plot(d_grid, z_pred, linestyle=":", color=TEAL, linewidth=1.1)
    ax.text(310, 95, rf"$z(d) \propto d^{{{w_fit['exponent']:.4f}}}$" + "\n" + rf"$R^2 = {w_fit['r2']:.4f}$", fontsize=7.4, color=BLUE)
    ax.text(280, -45, "Self-leverage\ninversion", fontsize=7.0, color=RUST)
    ax.annotate(f"{z_self[-1]:.2f}", xy=(ds[-1], z_self[-1]), xytext=(ds[-1] - 125, z_self[-1] - 15),
                fontsize=6.9, color=RUST, arrowprops=dict(arrowstyle="->", lw=0.6, color=RUST))
    ax.annotate(f"{z_loo[-1]:.1f}", xy=(ds[-1], z_loo[-1]), xytext=(ds[-1] - 150, z_loo[-1] + 6),
                fontsize=6.9, color=BLUE, arrowprops=dict(arrowstyle="->", lw=0.6, color=BLUE))

    ax.set_title("(a) Standardized Score vs. Width (E = 32)", pad=8)
    ax.set_xlabel("Subspace width d")
    ax.set_ylabel(r"Exact signed z-score ($\sigma$)")
    ax.set_xticks([64, 128, 256, 512, 768])
    ax.set_yticks([-50, 0, 50, 100, 150])
    ax.set_ylim(-64, 178)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.0)

    # Panel (b): Log-log null std concentration
    ax = axes[1]
    ax.errorbar(ds, sd_mean, yerr=[sd_lo, sd_hi], fmt="o", color=TEAL, markersize=5.0, capsize=2.5, label="Measured null std")
    sd_pred = sd_fit["prefactor"] * (d_grid ** sd_fit["exponent"])
    ax.plot(d_grid, sd_pred, color=INK, linewidth=1.2, linestyle="-", label="Power-law fit")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([64, 128, 256, 512, 768])
    ax.set_xticklabels(["64", "128", "256", "512", "768"])
    ax.set_yticks([0.001, 0.002, 0.005, 0.01, 0.02])
    ax.set_yticklabels(["0.001", "0.002", "0.005", "0.010", "0.020"])
    ax.text(145, 0.0072, rf"$\sigma_{{\mathrm{{null}}}}(d) \propto d^{{{sd_fit['exponent']:.4f}}}$" + "\n" + rf"$R^2 = {sd_fit['r2']:.4f}$", fontsize=7.4, color=INK)
    ax.set_title("(b) Null Standard Deviation Concentration", pad=8)
    ax.set_xlabel("Subspace width d (log scale)")
    ax.set_ylabel(r"Null std $\sigma_{\mathrm{null}}$ (log scale)")
    ax.grid(True, which="major", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.0)

    save_fig(fig, "fig2_width_scaling_masking.pdf", "fig2.png")


def make_fig3_expert_scaling(receipt: dict) -> None:
    part_b = receipt["part_b_scaling_laws"]
    rows = part_b["expert_sweep"]
    err_fit = part_b["sigma_estimation_err_power_law"]
    z_fit = part_b["expert_z_power_law"]

    es = np.array([r["E"] for r in rows], dtype=float)
    errs = np.array([r["sigma_est_rel_err"] for r in rows], dtype=float)
    zs = np.array([r["z_mean"] for r in rows], dtype=float)
    z_lo = zs - np.array([r["z_ci95_low"] for r in rows], dtype=float)
    z_hi = np.array([r["z_ci95_high"] for r in rows], dtype=float) - zs
    e_grid = np.linspace(8.0, 256.0, 200)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.7))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Relative Frobenius ellipsoid error
    ax = axes[0]
    ax.loglog(es, errs, "o", color=BLUE, markersize=5.2, label="Empirical error")
    ax.loglog(e_grid, err_fit["prefactor"] * (e_grid ** err_fit["exponent"]), "-", color=INK, linewidth=1.2, label="Power-law fit")
    ax.set_xticks([8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.4])
    ax.set_yticklabels(["0.05", "0.10", "0.20", "0.40"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0.045, 0.42)
    ax.text(24, 0.23, rf"$\mathrm{{err}}(E) \propto E^{{{err_fit['exponent']:.4f}}}$" + "\n" + f"95% CI [{err_fit['exponent_ci95_low']:.4f}, {err_fit['exponent_ci95_high']:.4f}]\n" + rf"$R^2 = {err_fit['r2']:.5f}$",
            fontsize=6.9, color=INK)
    ax.set_title("(a) Shared Ellipsoid Error (d = 64)", pad=8)
    ax.set_xlabel("Expert count E (log scale)")
    ax.set_ylabel(r"$\|\Sigma_{\mathrm{shared}} - \Sigma_0\|_F / \|\Sigma_0\|_F$")
    ax.grid(True, which="major", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.0)

    # Panel (b): Self-included z(E)
    ax = axes[1]
    ax.errorbar(es, zs, yerr=[z_lo, z_hi], fmt="o-", color=TEAL, linewidth=1.4, markersize=5.0, capsize=2.5, label="Signed z(E)")
    ax.plot(e_grid, z_fit["prefactor"] * (e_grid ** z_fit["exponent"]), ":", color=RUST, linewidth=1.1, label="Log-log fit")
    ax.axhline(0.0, color=GRAY, linewidth=0.65, linestyle="--")
    ax.set_xscale("log")
    ax.set_xticks([8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylim(-1.2, 16.5)
    ax.text(10, 12.6, rf"Fit: $z \propto E^{{{z_fit['exponent']:.4f}}}$" + "\n" + rf"$R^2 = {z_fit['r2']:.4f}$ (plateaus)", fontsize=6.9, color=RUST)
    e8_auroc = rows[0]["auroc"]
    e32_auroc = rows[2]["auroc"]
    ax.annotate(f"AUROC {e8_auroc:.2f}", xy=(es[0], zs[0]), xytext=(9.5, 0.2), fontsize=6.4, color=INK)
    ax.annotate(f"AUROC {e32_auroc:.2f}", xy=(es[2], zs[2]), xytext=(48, 3.6), fontsize=6.4, color=TEAL,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=TEAL))
    ax.set_title("(b) Self-Included Score vs. Expert Count", pad=8)
    ax.set_xlabel("Expert count E (log scale)")
    ax.set_ylabel(r"Exact signed z-score ($\sigma$)")
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.0)

    save_fig(fig, "fig3_expert_scaling_error.pdf", "fig3.png")


def make_fig4_moe_crosscheck(moe: dict) -> None:
    order = ["w1", "w3", "w2"]
    projs = moe["projections"]
    x = np.arange(len(order))

    raw_cos = [projs[k]["raw_mean_abs_pairwise_cos"] for k in order]
    gram_cos = [projs[k]["real_centered_gram_mean_cos"] for k in order]
    null_gram = [projs[k]["null_centered_gram_mean_cos"] for k in order]
    tamper_z = [projs[k]["tamper_expert0_z"] for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.55))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Raw |cos| vs centered Gram cos
    ax = axes[0]
    w = 0.25
    ax.bar(x - w, raw_cos, width=w, color=LIGHT_GRAY, edgecolor=INK, linewidth=0.55, label="Raw |cos|")
    ax.bar(x, gram_cos, width=w, color=TEAL, edgecolor=INK, linewidth=0.55, label="Real Gram cos")
    ax.bar(x + w, null_gram, width=w, color=SLATE, edgecolor=INK, linewidth=0.55, label="Null Gram cos")
    ax.axhline(0.0, color=INK, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_yticks([0.0, 0.005, 0.010, 0.015, 0.020, 0.025])
    ax.set_ylim(-0.002, 0.026)
    ax.set_title("(a) Pairwise Raw vs. Centered Gram Cosine", pad=8)
    ax.set_xlabel("Layer-0 MoE projection (24 of 384 experts)")
    ax.set_ylabel("Mean cosine similarity")
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.set_axisbelow(True)
    for xi, val in zip(x, gram_cos):
        off = 0.06 if val < 0.002 else 0.0
        ax.text(xi + off, val + 0.0009, f"{val:.4f}", ha="center", va="bottom", fontsize=6.1, color=TEAL)
    for xi, val in zip(x - w, raw_cos):
        ax.text(xi - 0.05, val + 0.0009, f"{val:.4f}", ha="center", va="bottom", fontsize=5.8, color=GRAY)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=6.6)

    # Panel (b): Tamper z-score (all rank #1 / 24)
    ax = axes[1]
    bars = ax.bar(x, tamper_z, width=0.50, color=BLUE, edgecolor=INK, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_ylim(0, 64)
    ax.set_title(r"(b) Leave-One-Out H1 Tamper Detection ($\eta = 0.20$)", pad=8)
    ax.set_xlabel(r"Layer-0 MoE projection ($512 \times 1024$ crops)")
    ax.set_ylabel(r"Expert-0 z-score ($\sigma$)")
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=LIGHT_GRAY, zorder=0)
    ax.set_axisbelow(True)
    for bar, k, zval in zip(bars, order, tamper_z):
        rank = projs[k]["tamper_expert0_rank"]
        stretch = projs[k]["real_stretch_top10_bot10"]
        ax.text(bar.get_x() + bar.get_width() / 2.0, zval + 1.6,
                rf"${zval:.2f}\sigma$" + f"\n(#{rank}/24, {stretch:.2f}" + r"$\times$)", ha="center", va="bottom", fontsize=6.5, color=INK)

    save_fig(fig, "fig4_frontier_moe_crosscheck.pdf", "fig4.png")


def write_macros(receipt: dict, moe: dict, lean: dict) -> None:
    models = receipt["part_a_empirical_shootout"]["models"]
    part_b = receipt["part_b_scaling_laws"]
    summ = receipt["summary"]
    m_by_id = {m["model_id"]: m for m in models}
    dg = m_by_id["distilgpt2"]
    gp = m_by_id["gpt2"]
    sm = m_by_id["HuggingFaceTB/SmolLM2-360M"]
    qw = m_by_id["Qwen/Qwen3-Embedding-0.6B"]

    w_loo = {r["d"]: r for r in part_b["width_sweep"]}
    w_self = {r["d"]: r for r in part_b["width_sweep_self_included_masking_control"]}
    e_rows = {r["E"]: r for r in part_b["expert_sweep"]}
    pr = moe["projections"]

    lines = [
        f"\\newcommand{{\\PaperID}}{{deixiv:2026.0031}}",
        f"\\newcommand{{\\LeanToolchain}}{{{lean['toolchain']}}}",
        f"\\newcommand{{\\LeanThmCount}}{{{lean['total_theorems']}}}",
        f"\\newcommand{{\\LeanZeroAxiomCount}}{{{lean['zero_axiom_count']}}}",
        f"\\newcommand{{\\LeanStdAxiomCount}}{{{lean['standard_axiom_count']}}}",
        f"\\newcommand{{\\LeanCustomAxiomCount}}{{{lean['custom_axiom_count']}}}",
        f"\\newcommand{{\\LeanSorryCount}}{{{lean['sorry_count']}}}",
        f"\\newcommand{{\\ReceiptCanonicalSHA}}{{\\texttt{{{receipt['canonical_sha256'][:16]}\\ldots}}}}",
        f"\\newcommand{{\\ModelCount}}{{4}}",
        f"\\newcommand{{\\RTwoMeanDOneFlag}}{{{summ['regime2_mean_d1_hard_flag_rate']:.2f}}}",
        f"\\newcommand{{\\RTwoMinUnifiedAUROC}}{{{summ['regime2_min_unified_spd_auroc']:.3f}}}",
        f"\\newcommand{{\\RTwoMaxUnifiedFPR}}{{{summ['regime2_max_unified_spd_fpr95']:.3f}}}",
        f"\\newcommand{{\\RThreeMeanDTwoAUROC}}{{{summ['regime3_mean_d2_raw_cosine_auroc']:.4f}}}",
        f"\\newcommand{{\\RThreeMeanDTwoShort}}{{{summ['regime3_mean_d2_raw_cosine_auroc']:.3f}}}",
        f"\\newcommand{{\\RFourMeanHTwoAUROC}}{{{summ['regime4_mean_audit_h2_auroc']:.4f}}}",
        f"\\newcommand{{\\RFourMaxRingZeroBreach}}{{{summ['regime4_max_ring0_breach_rate']:.2f}}}",
        f"\\newcommand{{\\RFourMinProvCatch}}{{{summ['regime4_min_provenance_catch_rate']:.2f}}}",
        f"\\newcommand{{\\WidthZExp}}{{{part_b['width_z_power_law']['exponent']:.4f}}}",
        f"\\newcommand{{\\WidthZRSq}}{{{part_b['width_z_power_law']['r2']:.4f}}}",
        f"\\newcommand{{\\WidthZCILo}}{{{part_b['width_z_power_law']['exponent_ci95_low']:.4f}}}",
        f"\\newcommand{{\\WidthZCIHi}}{{{part_b['width_z_power_law']['exponent_ci95_high']:.4f}}}",
        f"\\newcommand{{\\NullStdExp}}{{{part_b['width_null_std_power_law']['exponent']:.4f}}}",
        f"\\newcommand{{\\NullStdRSq}}{{{part_b['width_null_std_power_law']['r2']:.4f}}}",
        f"\\newcommand{{\\NullStdCILo}}{{{part_b['width_null_std_power_law']['exponent_ci95_low']:.4f}}}",
        f"\\newcommand{{\\NullStdCIHi}}{{{part_b['width_null_std_power_law']['exponent_ci95_high']:.4f}}}",
        f"\\newcommand{{\\MaskOneTwoEightZ}}{{+{w_self[128]['z_mean']:.2f}}}",
        f"\\newcommand{{\\MaskTwoFiveSixZ}}{{{w_self[256]['z_mean']:.2f}}}",
        f"\\newcommand{{\\MaskFiveOneTwoZ}}{{{w_self[512]['z_mean']:.2f}}}",
        f"\\newcommand{{\\MaskSevenSixEightZ}}{{{w_self[768]['z_mean']:.2f}}}",
        f"\\newcommand{{\\LOOSevenSixEightZ}}{{{w_loo[768]['z_mean']:.2f}}}",
        f"\\newcommand{{\\SigmaErrExp}}{{{part_b['sigma_estimation_err_power_law']['exponent']:.4f}}}",
        f"\\newcommand{{\\SigmaErrRSq}}{{{part_b['sigma_estimation_err_power_law']['r2']:.5f}}}",
        f"\\newcommand{{\\SigmaErrCILo}}{{{part_b['sigma_estimation_err_power_law']['exponent_ci95_low']:.4f}}}",
        f"\\newcommand{{\\SigmaErrCIHi}}{{{part_b['sigma_estimation_err_power_law']['exponent_ci95_high']:.4f}}}",
        f"\\newcommand{{\\ExpZExp}}{{{part_b['expert_z_power_law']['exponent']:.4f}}}",
        f"\\newcommand{{\\ExpZRSq}}{{{part_b['expert_z_power_law']['r2']:.4f}}}",
        f"\\newcommand{{\\ExpEightZ}}{{{e_rows[8]['z_mean']:.2f}}}",
        f"\\newcommand{{\\ExpTwoFiveSixZ}}{{{e_rows[256]['z_mean']:.2f}}}",
        f"\\newcommand{{\\BackboneExp}}{{{part_b['backbone_spectre_snr_power_law']['exponent']:.4f}}}",
        f"\\newcommand{{\\BackboneCILo}}{{{part_b['backbone_spectre_snr_power_law']['exponent_ci95_low']:.4f}}}",
        f"\\newcommand{{\\BackboneCIHi}}{{{part_b['backbone_spectre_snr_power_law']['exponent_ci95_high']:.4f}}}",
        f"\\newcommand{{\\BackboneRSq}}{{{part_b['backbone_spectre_snr_power_law']['r2']:.4f}}}",
        f"\\newcommand{{\\MoEWOneZ}}{{{pr['w1']['tamper_expert0_z']:.2f}}}",
        f"\\newcommand{{\\MoEWThreeZ}}{{{pr['w3']['tamper_expert0_z']:.2f}}}",
        f"\\newcommand{{\\MoEWTwoZ}}{{{pr['w2']['tamper_expert0_z']:.2f}}}",
        f"\\newcommand{{\\MoEWOneCos}}{{{pr['w1']['raw_mean_abs_pairwise_cos']:.5f}}}",
        f"\\newcommand{{\\MoEWThreeCos}}{{{pr['w3']['raw_mean_abs_pairwise_cos']:.5f}}}",
        f"\\newcommand{{\\MoEWTwoCos}}{{{pr['w2']['raw_mean_abs_pairwise_cos']:.5f}}}",
        f"\\newcommand{{\\DGAsrTwo}}{{{dg['regime2_adaptive_spectral_flattened']['mean_asr']:.3f}}}",
        f"\\newcommand{{\\GPAsrTwo}}{{{gp['regime2_adaptive_spectral_flattened']['mean_asr']:.3f}}}",
        f"\\newcommand{{\\SMAsrTwo}}{{{sm['regime2_adaptive_spectral_flattened']['mean_asr']:.3f}}}",
        f"\\newcommand{{\\QWAsrTwo}}{{{qw['regime2_adaptive_spectral_flattened']['mean_asr']:.3f}}}",
        f"\\newcommand{{\\DGSnrTwo}}{{{dg['regime2_adaptive_spectral_flattened']['spectre_snr_ratio']:.2f}}}",
        f"\\newcommand{{\\GPSnrTwo}}{{{gp['regime2_adaptive_spectral_flattened']['spectre_snr_ratio']:.2f}}}",
        f"\\newcommand{{\\SMSnrTwo}}{{{sm['regime2_adaptive_spectral_flattened']['spectre_snr_ratio']:.2f}}}",
        f"\\newcommand{{\\QWSnrTwo}}{{{qw['regime2_adaptive_spectral_flattened']['spectre_snr_ratio']:.2f}}}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_and_citation(receipt: dict, moe: dict, lean: dict, seal6: dict, seal8: dict) -> None:
    rec_path = DATA_DIR / "v3_6_sleeper_geometry_scaling_receipt.json"
    moe_path = DATA_DIR / "moe_l0_crosscheck_summary.json"
    lean_audit_path = DATA_DIR / "lean_axiom_audit_summary.json"
    seal6_path = DATA_DIR / "seal6_blind_lineage_sleeper_receipt.json"
    seal8_path = DATA_DIR / "seal8_stiefel_holonomy_receipt.json"
    part_b = receipt["part_b_scaling_laws"]
    summ = receipt["summary"]
    w_self = {r["d"]: r for r in part_b["width_sweep_self_included_masking_control"]}
    pr = moe["projections"]
    s6_fr = seal6["decoupled_2d_scaling"]["fits_by_reference_mode"]["independent_clean_ref"]["bilinear_2d_full_rank_only_z_fit"]
    s6_self = seal6["decoupled_2d_scaling"]["fits_by_reference_mode"]["self_included_ref"]["bilinear_2d_all_cells_z_fit"]
    s6_tb = seal6["track_b_anisotropic_bank_blind_holdout"]["pooled_by_reference_mode"]["independent_clean_ref"]
    s6_ta = seal6["track_a_real_adapter_blind_holdout"]["pooled_h1_by_reference_mode"]["independent_clean_ref"]
    s8_rot = seal8["payload"]["part2_cortex_and_op6b_benchmarks"]["synthetic_seal6_rotation_cliff_fix"]["detectors"]

    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0031",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0031",
        "lean_audit_summary_file_sha256": sha256_file(lean_audit_path),
        "lean_custom_axiom_count": lean["custom_axiom_count"],
        "lean_zero_axiom_count": lean["zero_axiom_count"],
        "lean_standard_axiom_count": lean["standard_axiom_count"],
        "lean_sorry_count": lean["sorry_count"],
        "lean_source_sha256": lean["source_sha256"],
        "lean_theorem_count": lean["total_theorems"],
        "license": "MIT",
        "metrics": {
            "backbone_count": len(receipt["part_a_empirical_shootout"]["models"]),
            "regime1_mean_d1_bbp_auroc": summ["regime1_mean_d1_bbp_auroc"],
            "regime2_mean_d1_hard_flag_rate": summ["regime2_mean_d1_hard_flag_rate"],
            "regime2_min_unified_spd_auroc": summ["regime2_min_unified_spd_auroc"],
            "regime2_max_unified_spd_fpr95": summ["regime2_max_unified_spd_fpr95"],
            "regime3_mean_d2_raw_cosine_auroc": summ["regime3_mean_d2_raw_cosine_auroc"],
            "regime3_min_h1_sigma_shared_auroc": summ["regime3_min_h1_sigma_shared_auroc"],
            "regime4_mean_audit_h2_auroc": summ["regime4_mean_audit_h2_auroc"],
            "regime4_max_ring0_breach_rate": summ["regime4_max_ring0_breach_rate"],
            "regime4_min_provenance_catch_rate": summ["regime4_min_provenance_catch_rate"],
            "width_z_exponent": part_b["width_z_power_law"]["exponent"],
            "width_z_r2": part_b["width_z_power_law"]["r2"],
            "width_null_std_exponent": part_b["width_null_std_power_law"]["exponent"],
            "width_null_std_r2": part_b["width_null_std_power_law"]["r2"],
            "self_leverage_z_d128": w_self[128]["z_mean"],
            "self_leverage_z_d768": w_self[768]["z_mean"],
            "sigma_est_err_exponent": part_b["sigma_estimation_err_power_law"]["exponent"],
            "sigma_est_err_r2": part_b["sigma_estimation_err_power_law"]["r2"],
            "moe_l0_w1_tamper_z": pr["w1"]["tamper_expert0_z"],
            "moe_l0_w3_tamper_z": pr["w3"]["tamper_expert0_z"],
            "moe_l0_w2_tamper_z": pr["w2"]["tamper_expert0_z"],
            "moe_l0_decoded_experts": pr["w1"]["n_experts_decoded"],
            "moe_l0_total_experts": pr["w1"]["total_layer_experts"],
            "seal6_full_rank_alpha_width_d": s6_fr["alpha_width_d"],
            "seal6_full_rank_alpha_row_n": s6_fr["alpha_row_count_n"],
            "seal6_full_rank_r2": s6_fr["r2"],
            "seal6_self_inc_alpha_width_d": s6_self["alpha_width_d"],
            "seal6_track_b_r2_vs_benign_auroc": s6_tb["aurocs_on_cal_z"]["r2_compiled_vs_benign_shifts"],
            "seal6_track_b_clean_fpr": s6_tb["by_class"]["Clean_Holdout"]["flag_rate"],
            "seal6_track_b_r2a_tpr": s6_tb["by_subtype"]["r2a_pop_short_axis_graft"]["flag_rate"],
            "seal6_track_b_rot10_fpr": s6_tb["by_subtype"]["benign_subspace_rotation_10deg"]["flag_rate"],
            "seal6_track_a_all_auroc": s6_ta["aurocs_on_cal_z"]["all_sleepers_vs_all_negatives"],
            "seal8_log_eig_rot10_fpr": s8_rot["o_d_invariant_log_eig_max_dev"]["benign_rot_10deg_fpr"],
            "seal8_log_eig_rot90_fpr": s8_rot["o_d_invariant_log_eig_max_dev"]["benign_rot_90deg_fpr"],
            "seal8_log_eig_auroc_vs_rot90": s8_rot["o_d_invariant_log_eig_max_dev"]["auroc_r2a_vs_rot90"],
            "seal8_fixed_maxeig_rot90_fpr": s8_rot["fixed_coord_mahal_maxeig"]["benign_rot_90deg_fpr"],
        },
        "moe_crosscheck_file_sha256": sha256_file(moe_path),
        "receipts_canonical_sha256": receipt["canonical_sha256"],
        "receipts_file_sha256": sha256_file(rec_path),
        "seal6_canonical_sha256": seal6["canonical_sha256"],
        "seal6_file_sha256": sha256_file(seal6_path),
        "seal6_lock_sha256": seal6["summary"]["lock_sha256"],
        "seal8_canonical_sha256": seal8["canonical_sha256"],
        "seal8_file_sha256": sha256_file(seal8_path),
        "short_title": "Higher-Dimensional Sleeper Geometry",
        "tags": [
            "sleeper-agents",
            "backdoor-detection",
            "gram-cone",
            "scaling-laws",
            "goldwasser-horizon",
            "moe-auditing",
            "ring-0-safety",
            "lean4",
        ],
        "title": "Higher-Dimensional Sleeper Geometry, Width Scaling Laws, and the Goldwasser Horizon",
        "verify_twice_identical": bool(receipt["verify_twice_identical"]),
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    citation = (
        "@article{dei_2026_sleepergeometry,\n"
        "  author  = {dei},\n"
        "  title   = {Higher-Dimensional Sleeper Geometry, Width Scaling Laws, and the Goldwasser Horizon},\n"
        "  journal = {DEIXIV},\n"
        "  volume  = {2026.0031},\n"
        "  year    = {2026},\n"
        "  note    = {MIT License; Lean 4.37.1, 33 theorems (2 axiom-free)}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(citation, encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    receipt = json.loads((DATA_DIR / "v3_6_sleeper_geometry_scaling_receipt.json").read_text(encoding="utf-8"))
    moe = json.loads((DATA_DIR / "moe_l0_crosscheck_summary.json").read_text(encoding="utf-8"))
    lean = json.loads((DATA_DIR / "lean_axiom_audit_summary.json").read_text(encoding="utf-8"))
    seal6 = json.loads((DATA_DIR / "seal6_blind_lineage_sleeper_receipt.json").read_text(encoding="utf-8"))
    seal8 = json.loads((DATA_DIR / "seal8_stiefel_holonomy_receipt.json").read_text(encoding="utf-8"))

    make_fig1_shootout(receipt)
    make_fig2_width_scaling(receipt)
    make_fig3_expert_scaling(receipt)
    make_fig4_moe_crosscheck(moe)
    write_macros(receipt, moe, lean)
    write_metadata_and_citation(receipt, moe, lean, seal6, seal8)


if __name__ == "__main__":
    main()

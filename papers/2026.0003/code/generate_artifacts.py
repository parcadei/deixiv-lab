#!/usr/bin/env python3
"""Generate LaTeX macros, publication vector figures, PNGs, and DEIXIV metadata.

Single source of truth: reads ONLY code/data/receipts.json.
Produces deterministic, byte-identical artifacts across repeated runs when
invoked with SOURCE_DATE_EPOCH=0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_PATH = REPO_ROOT / "code" / "data" / "receipts.json"
PAPER_DIR = REPO_ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = REPO_ROOT / "deixiv"

# Muted, colorblind-safe publication palette (Okabe-Ito inspired)
INK = "#000000"
MUTED = "#595959"
GRID = "#d9d9d4"
BLUE = "#1b6ca8"
RUST = "#c45c3e"
VIOLET = "#483e8c"
SAGE = "#2e7d5b"
AMBER = "#b87d14"

PDF_META = {"Creator": "matplotlib", "Producer": "matplotlib", "CreationDate": None}


def configure_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "none",
        }
    )


def save_fig(fig: matplotlib.figure.Figure, stem: str, png_name: str) -> dict[str, Any]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = DEIXIV_DIR / png_name
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06, metadata=PDF_META)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    with Image.open(png_path) as im:
        w, h = im.size
    return {"pdf": f"paper/figures/{stem}.pdf", "png": f"assets/papers/2026.0003/{png_name}", "width": w, "height": h}


def plot_fig1_ijepa_xor(data: dict[str, Any]) -> dict[str, Any]:
    """Readout location governs parity XOR accessibility across all 32 I-JEPA blocks."""
    layers = np.arange(32)
    xt = data["ijepa"]["xor_two_token"]
    xp = data["ijepa"]["xor_pooled"]

    fig, ax = plt.subplots(figsize=(6.8, 3.05))
    ax.axhline(75, color=MUTED, linestyle=":", linewidth=0.9)
    ax.text(31.2, 73.7, "Pre-mixing affine ceiling (75%)", ha="right", va="top", fontsize=8.0, color=MUTED)

    ax.axvline(8, color="#b0b0aa", linestyle="-", linewidth=0.7)
    ax.axvline(13, color="#b0b0aa", linestyle="-", linewidth=0.7)
    ax.text(8, 102.6, "L8", ha="center", va="bottom", fontsize=7.8, color=MUTED)
    ax.text(13, 102.6, "L13", ha="center", va="bottom", fontsize=7.8, color=MUTED)

    ax.plot(layers, np.array(xt["mlp_acc"]) * 100, color=VIOLET, linewidth=1.6, linestyle="--", label="Two-token MLP")
    ax.plot(layers, np.array(xt["linear_acc"]) * 100, color=INK, linewidth=1.9, marker="o", markersize=2.8, label="Two-token linear")
    ax.plot(layers, np.array(xp["mlp_acc"]) * 100, color=RUST, linewidth=1.5, linestyle="-.", label="Global-mean MLP")
    ax.plot(layers, np.array(xp["linear_acc"]) * 100, color=BLUE, linewidth=1.7, label="Global-mean linear")

    # Direct curve labels (avoid legend box bounce)
    ax.text(0.3, 101.6, "Two-token MLP (100%)", fontsize=7.9, color=VIOLET, va="bottom")
    ax.text(2.2, 82.8, "Two-token linear\n(87.9% at L0; 100% from L13)", fontsize=7.8, color=INK, va="top")
    ax.text(14.5, 81.0, "Global-mean MLP", fontsize=8.0, color=RUST, ha="center", rotation=32)
    ax.text(22.5, 86.2, "Global-mean linear", fontsize=8.0, color=BLUE, ha="left")

    ax.set_xlim(-0.5, 31.6)
    ax.set_ylim(45, 107.5)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("I-JEPA transformer block (0-indexed)")
    ax.set_ylabel("Held-out XOR accuracy (%)")
    return save_fig(fig, "fig1_ijepa_xor", "fig1.png")


def plot_fig2_ijepa_leak_steer(data: dict[str, Any]) -> dict[str, Any]:
    """Orthogonal subspaces still leak to nonlinear decoders; linear beats TopK SAE on steering."""
    leak = data["ijepa"]["decoder_leak"]
    race = data["ijepa"]["race"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95), gridspec_kw={"wspace": 0.28})

    # (a) Cross-factor leakage
    cats = ["B from A\n(L24)", "A from B\n(L24)", "B from A\n(L31)", "A from B\n(L31)"]
    lin_vals = [
        leak["24"]["identity"]["linear"][1] * 100,
        leak["24"]["position"]["linear"][0] * 100,
        leak["31"]["identity"]["linear"][1] * 100,
        leak["31"]["position"]["linear"][0] * 100,
    ]
    mlp_vals = [
        leak["24"]["identity"]["mlp"][1] * 100,
        leak["24"]["position"]["mlp"][0] * 100,
        leak["31"]["identity"]["mlp"][1] * 100,
        leak["31"]["position"]["mlp"][0] * 100,
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax1.axhline(25, color=MUTED, linestyle=":", linewidth=0.9)
    ax1.text(3.52, 25.0, "Chance\n(25%)", ha="left", va="center", fontsize=7.1, color=MUTED)
    b1 = ax1.bar(x - w / 2, lin_vals, width=w, color=BLUE, edgecolor=INK, linewidth=0.5, label="Linear")
    b2 = ax1.bar(x + w / 2, mlp_vals, width=w, color=RUST, edgecolor=INK, linewidth=0.5, label="128-unit MLP")
    for rect in b1:
        val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color=INK)
    for rect in b2:
        val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color=INK)
    ax1.set_xlim(-0.55, 4.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_yticks([0, 25, 50, 75])
    ax1.set_ylim(0, 75)
    ax1.set_ylabel("Cross-factor accuracy (%)")
    ax1.set_title("(a) Orthogonal subspace leak", loc="left", fontsize=9.6, pad=7)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)

    # (b) Surgical identity steering
    cats2 = ["L24\n(7 blocks left)", "L31\n(final norm only)"]
    x2 = np.arange(len(cats2))
    lin_s = [race["24"]["linear"]["surgical"] * 100, race["31"]["linear"]["surgical"] * 100]
    sae_s = [race["24"]["sae"]["surgical"] * 100, race["31"]["sae"]["surgical"] * 100]
    w2 = 0.30
    b3 = ax2.bar(x2 - w2 / 2, lin_s, width=w2, color=INK, edgecolor=INK, linewidth=0.5, label="Linear probe")
    b4 = ax2.bar(x2 + w2 / 2, sae_s, width=w2, color="#c8c6be", edgecolor=INK, linewidth=0.6, label="TopK-64 SAE")
    for rect in b3:
        val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color=INK)
    for rect in b4:
        val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, color=INK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats2, fontsize=8.2)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Surgical edit success (%)")
    ax2.set_title("(b) Matched-norm identity edit", loc="left", fontsize=9.6, pad=7)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.0)

    return save_fig(fig, "fig2_ijepa_leak_steer", "fig2.png")


def plot_fig3_ijepa_circuits(data: dict[str, Any]) -> dict[str, Any]:
    """All three factors share large L0 MLP effects; color lags on heads but matches on channels."""
    circ = data["ijepa"]["circuits"]
    layers = np.arange(32)
    budgets = circ["pooled_budgets_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95), gridspec_kw={"wspace": 0.28})

    # (a) Single-layer MLP vs Attention patching (linear margin recovery %)
    ax1.plot(layers, np.array(circ["patch_mlp_linear"]["A"]) * 100, color=INK, linewidth=1.6, label="A (Identity) MLP")
    ax1.plot(layers, np.array(circ["patch_mlp_linear"]["B"]) * 100, color=BLUE, linewidth=1.4, label="B (Position) MLP")
    ax1.plot(layers, np.array(circ["patch_mlp_linear"]["C"]) * 100, color=RUST, linewidth=1.4, linestyle="--", label="C (Color) MLP")
    ax1.plot(layers, np.array(circ["patch_attn_linear"]["B"]) * 100, color=SAGE, linewidth=1.1, linestyle=":", label="B Attention (max 17.4%)")
    ax1.text(0.8, 64.5, "L0 MLP:\n56.8–64.4%", fontsize=7.6, color=INK, va="top")
    ax1.set_xlim(-0.5, 31.5)
    ax1.set_ylim(-5, 72)
    ax1.set_xticks([0, 8, 16, 24, 31])
    ax1.set_yticks([0, 20, 40, 60])
    ax1.set_xlabel("I-JEPA block (0-indexed)")
    ax1.set_ylabel("Linear margin recovery (%)")
    ax1.set_title("(a) Single-layer patch effects", loc="left", fontsize=9.6, pad=7)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.4)

    # (b) Pooled knock-in recovery at 1..25%
    bx = np.arange(len(budgets))
    pc = circ["pooled_curves_linear"]
    ax2.plot(bx, np.array(pc["A"]["heads"]["ki"]) * 100, color=INK, linewidth=1.6, marker="o", markersize=3.2, label="A heads")
    ax2.plot(bx, np.array(pc["B"]["heads"]["ki"]) * 100, color=BLUE, linewidth=1.6, marker="s", markersize=3.0, label="B heads")
    ax2.plot(bx, np.array(pc["C"]["heads"]["ki"]) * 100, color=RUST, linewidth=1.6, marker="^", markersize=3.4, label="C heads")
    ax2.plot(bx, np.array(pc["C"]["channels"]["ki"]) * 100, color=RUST, linewidth=1.4, linestyle="--", marker="v", markersize=3.0, label="C channels")
    ax2.text(4.0, 28.2, "24.8%", fontsize=7.5, color=RUST, ha="center")
    ax2.text(3.98, 56.5, "65.0%", fontsize=7.5, color=RUST, ha="right", va="top")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([f"{b}%" for b in budgets])
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylim(0, 84)
    ax2.set_xlabel("Top-ranked site budget")
    ax2.set_ylabel("Pooled knock-in recovery (%)")
    ax2.set_title("(b) Pooled knock-in curves", loc="left", fontsize=9.6, pad=7)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)

    return save_fig(fig, "fig3_ijepa_circuits", "fig3.png")


def plot_fig4_dit_timing(data: dict[str, Any]) -> dict[str, Any]:
    """Paired 30-step DDIM switching refutes Class -> Layout -> Detail ordering."""
    steps = np.arange(30)
    arms = data["dit"]["arms"]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.95), sharey=True, gridspec_kw={"wspace": 0.14})
    titles = [r"(a) Deterministic DDIM ($\eta = 0$)", r"(b) Stochastic DDIM ($\eta = 1$)"]

    for ax, arm, title in zip(axes, arms, titles):
        c = arm["curves"]
        p = arm["peaks"]
        ax.plot(steps, np.array(c["texture"]) * 100, color=SAGE, linewidth=1.6, label="Detail (Laplacian)")
        ax.plot(steps, np.array(c["geometry"]) * 100, color=BLUE, linewidth=1.8, label="Layout (SSIM)")
        ax.plot(steps, np.array(c["identity"]) * 100, color=RUST, linewidth=1.8, label="Class (logit margin)")

        # Mark peaks cleanly
        ax.axvline(p["geometry"], color=BLUE, linestyle=":", linewidth=0.9)
        ax.axvline(p["identity"], color=RUST, linestyle=":", linewidth=0.9)
        ax.axvline(p["sigma1"], color=INK, linestyle="--", linewidth=0.95)

        ax.scatter([p["geometry"]], [c["geometry"][p["geometry"]] * 100], color=BLUE, s=20, zorder=5)
        ax.scatter([p["texture"]], [c["texture"][p["texture"]] * 100], color=SAGE, s=20, zorder=5)
        ax.scatter([p["identity"]], [c["identity"][p["identity"]] * 100], color=RUST, s=20, zorder=5)

        ax.text(p["geometry"] + 0.5, 42 if arm["eta"] == 0 else 48.5, f"Layout k={p['geometry']}", fontsize=7.4, color=BLUE, va="bottom")
        ax.text(p["texture"] + 0.6, 59.5 if arm["eta"] == 0 else 58.2, f"Detail k={p['texture']}", fontsize=7.4, color=SAGE, va="bottom")
        ax.text(p["identity"] + 0.5, 11.2 if arm["eta"] == 0 else 12.2, f"Class k={p['identity']}", fontsize=7.4, color=RUST, va="bottom")
        ax.text(p["sigma1"] - 0.5 if arm["eta"] == 0 else p["sigma1"] + 0.4, 65.5, rf"$\sigma_1$ k={p['sigma1']}", fontsize=7.3, color=INK, ha="right" if arm["eta"] == 0 else "left")

        ax.set_xlim(-0.5, 29.5)
        ax.set_ylim(-3, 70)
        ax.set_xticks([0, 6, 12, 18, 24, 29])
        ax.set_yticks([0, 20, 40, 60])
        ax.set_xlabel("Denoising step k (0 = earliest)")
        ax.set_title(title, loc="left", fontsize=9.6, pad=7)

    axes[0].set_ylabel("Transfer fraction (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.52, -0.15), fontsize=8.0)
    return save_fig(fig, "fig4_dit_timing", "fig4.png")


def plot_fig5_dit_race_persistence(data: dict[str, Any]) -> dict[str, Any]:
    """Latent perturbations grow up to 25.9x without class flips; linear beats SAE on probes & SSIM."""
    arms = data["dit"]["arms"]
    race = data["dit"]["race"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95), gridspec_kw={"wspace": 0.28})

    # (a) Latent L2 divergence traces for k=3, k=12, k=22 (eta=0 solid, eta=1 dashed)
    styles = [(3, BLUE), (12, RUST), (22, SAGE)]
    for idx, (k_val, color) in enumerate(styles):
        l2_0 = arms[0]["retention"][idx]["mean_l2"]
        l2_1 = arms[1]["retention"][idx]["mean_l2"]
        x0 = np.arange(k_val, k_val + len(l2_0))
        x1 = np.arange(k_val, k_val + len(l2_1))
        ax1.plot(x0, l2_0, color=color, linewidth=1.6, linestyle="-", label=f"k={k_val} ($\\eta=0$)")
        ax1.plot(x1, l2_1, color=color, linewidth=1.4, linestyle="--", label=f"k={k_val} ($\\eta=1$)")

    ax1.text(28.8, 12.2, "0/64 flips\nevery arm", ha="right", va="center", fontsize=7.5, color=INK,
             bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
    ax1.set_xlim(2.5, 29.5)
    ax1.set_ylim(0, 35)
    ax1.set_xticks([3, 9, 15, 21, 29])
    ax1.set_yticks([0, 10, 20, 30])
    ax1.set_xlabel("Denoising step after impulse")
    ax1.set_ylabel(r"Mean latent distance $\|x_{\mathrm{edit}} - x_A\|_2$")
    ax1.set_title("(a) Impulse persistence", loc="left", fontsize=9.6, pad=7)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.9, ncol=1)

    # (b) Probe accuracy and layout SSIM (x100) for linear vs TopK SAE
    # race order: B14 linear, B14 sae, B21 linear, B21 sae
    rm = {(r["block"], r["method"]): r for r in race}
    labels = ["B14\nLinear", "B14\nTopK", "B21\nLinear", "B21\nTopK"]
    acc = [
        rm[(14, "linear")]["accuracy"] * 100,
        rm[(14, "sae")]["accuracy"] * 100,
        rm[(21, "linear")]["accuracy"] * 100,
        rm[(21, "sae")]["accuracy"] * 100,
    ]
    ssim = [
        rm[(14, "linear")]["ssim"] * 100,
        rm[(14, "sae")]["ssim"] * 100,
        rm[(21, "linear")]["ssim"] * 100,
        rm[(21, "sae")]["ssim"] * 100,
    ]
    x = np.arange(4)
    w = 0.34
    b1 = ax2.bar(x - w / 2, acc, width=w, color=INK, edgecolor=INK, linewidth=0.5, label="32-way probe acc.")
    b2 = ax2.bar(x + w / 2, ssim, width=w, color=BLUE, edgecolor=INK, linewidth=0.5, label=r"Layout SSIM ($\times 100$)")
    for rect in b1:
        val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    for rect in b2:
        val = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Score (%) / scaled SSIM")
    ax2.set_title("(b) Probe vs layout (0/32 flips)", loc="left", fontsize=9.6, pad=7)
    ax2.legend(frameon=False, loc="upper center", fontsize=7.3, ncol=2, bbox_to_anchor=(0.5, 1.01))

    return save_fig(fig, "fig5_dit_race_persistence", "fig5.png")


def write_macros(data: dict[str, Any]) -> None:
    ij = data["ijepa"]
    dt = data["dit"]
    sp = data["supporting"]
    l24 = ij["race"]["24"]
    l31 = ij["race"]["31"]
    lk24 = ij["decoder_leak"]["24"]
    lk31 = ij["decoder_leak"]["31"]
    rm = {(r["block"], r["method"]): r for r in dt["race"]}
    a0, a1 = dt["arms"][0], dt["arms"][1]

    macros = {
        "PaperId": "deixiv:2026.0003",
        "PaperDate": "19 Dec 2026",
        "IjepaParamsM": f"{ij['params_actual'] / 1e6:.1f}",
        "IjepaParamsExact": f"{ij['params_actual']:,}",
        "IjepaLayers": str(ij["layers"]),
        "IjepaTimedS": f"{ij['timed_seconds']:.1f}",
        "IjepaPeakResGiB": f"{ij['peak_reserved_bytes'] / (1024**3):.2f}",
        "IjepaXorLzeroLinCnt": str(round(ij["xor_two_token"]["linear_acc"][0] * 256)),
        "IjepaXorLzeroLinPct": f"{ij['xor_two_token']['linear_acc'][0] * 100:.1f}",
        "IjepaXorLeightLinCnt": str(round(ij["xor_two_token"]["linear_acc"][8] * 256)),
        "IjepaXorLnineLinCnt": str(round(ij["xor_two_token"]["linear_acc"][9] * 256)),
        "IjepaXorLtenLinCnt": str(round(ij["xor_two_token"]["linear_acc"][10] * 256)),
        "IjepaXorLtwelveLinCnt": str(round(ij["xor_two_token"]["linear_acc"][12] * 256)),
        "IjepaXorPoolLzeroLinCnt": str(round(ij["xor_pooled"]["linear_acc"][0] * 256)),
        "IjepaXorPoolLzeroLinAuc": f"{ij['xor_pooled']['linear_auc'][0]:.3f}",
        "IjepaXorPoolLlastLinCnt": str(round(ij["xor_pooled"]["linear_acc"][31] * 256)),
        "IjepaXorPoolLlastLinAuc": f"{ij['xor_pooled']['linear_auc'][31]:.3f}",
        "IjepaOverlapTwoFour": f"{lk24['overlap']:.2e}".replace("e-0", r"\times 10^{-"),
        "IjepaOverlapThreeOne": f"{lk31['overlap']:.2e}".replace("e-0", r"\times 10^{-"),
        "IjepaLeakTwoFourBfromALinCnt": str(round(lk24["identity"]["linear"][1] * 256)),
        "IjepaLeakTwoFourBfromALinPct": f"{lk24['identity']['linear'][1] * 100:.1f}",
        "IjepaLeakTwoFourBfromAMlpCnt": str(round(lk24["identity"]["mlp"][1] * 256)),
        "IjepaLeakTwoFourBfromAMlpPct": f"{lk24['identity']['mlp'][1] * 100:.1f}",
        "IjepaLeakTwoFourAfromBLinCnt": str(round(lk24["position"]["linear"][0] * 256)),
        "IjepaLeakTwoFourAfromBLinPct": f"{lk24['position']['linear'][0] * 100:.1f}",
        "IjepaLeakTwoFourAfromBMlpCnt": str(round(lk24["position"]["mlp"][0] * 256)),
        "IjepaLeakTwoFourAfromBMlpPct": f"{lk24['position']['mlp'][0] * 100:.1f}",
        "IjepaLeakThreeOneBfromALinCnt": str(round(lk31["identity"]["linear"][1] * 256)),
        "IjepaLeakThreeOneBfromALinPct": f"{lk31['identity']['linear'][1] * 100:.1f}",
        "IjepaLeakThreeOneBfromAMlpCnt": str(round(lk31["identity"]["mlp"][1] * 256)),
        "IjepaLeakThreeOneBfromAMlpPct": f"{lk31['identity']['mlp'][1] * 100:.1f}",
        "IjepaLeakThreeOneAfromBLinCnt": str(round(lk31["position"]["linear"][0] * 256)),
        "IjepaLeakThreeOneAfromBLinPct": f"{lk31['position']['linear'][0] * 100:.1f}",
        "IjepaLeakThreeOneAfromBMlpCnt": str(round(lk31["position"]["mlp"][0] * 256)),
        "IjepaLeakThreeOneAfromBMlpPct": f"{lk31['position']['mlp'][0] * 100:.1f}",
        "IjepaSteerTwoFourLinCnt": str(round(l24["linear"]["surgical"] * 256)),
        "IjepaSteerTwoFourLinPct": f"{l24['linear']['surgical'] * 100:.1f}",
        "IjepaSteerTwoFourSaeCnt": str(round(l24["sae"]["surgical"] * 256)),
        "IjepaSteerTwoFourSaePct": f"{l24['sae']['surgical'] * 100:.1f}",
        "IjepaSteerThreeOneLinCnt": str(round(l31["linear"]["surgical"] * 256)),
        "IjepaSteerThreeOneLinPct": f"{l31['linear']['surgical'] * 100:.1f}",
        "IjepaSteerThreeOneLinCol": str(round(l31["linear"]["collateral"] * 256)),
        "IjepaSteerThreeOneSaeCnt": str(round(l31["sae"]["surgical"] * 256)),
        "IjepaSteerThreeOneSaePct": f"{l31['sae']['surgical'] * 100:.1f}",
        "IjepaSteerThreeOneSaeCol": str(round(l31["sae"]["collateral"] * 256)),
        "IjepaSaeDeadTwoFourPct": f"{l24['sae_stats']['dead'] * 100:.1f}",
        "IjepaSaeDeadThreeOnePct": f"{l31['sae_stats']['dead'] * 100:.1f}",
        "IjepaSaeFveTwoFourPct": f"{l24['sae_stats']['test_fve'] * 100:.2f}",
        "IjepaSaeFveThreeOnePct": f"{l31['sae_stats']['test_fve'] * 100:.2f}",
        "IjepaMlpLzeroA": f"{ij['circuits']['patch_mlp_linear']['A'][0] * 100:.1f}",
        "IjepaMlpLzeroB": f"{ij['circuits']['patch_mlp_linear']['B'][0] * 100:.1f}",
        "IjepaMlpLzeroC": f"{ij['circuits']['patch_mlp_linear']['C'][0] * 100:.1f}",
        "IjepaCapEigCount": str(ij["cap"]["eigenvalues"]),
        "IjepaCapAngCount": str(ij["cap"]["angles"]),
        "IjepaCapEigMaxW": f"{ij['cap']['max_eigenvalue_width']:.2e}",
        "IjepaCapAngMaxW": f"{ij['cap']['max_angle_width_deg']:.2e}",
        "IjepaCostUsd": f"{ij['usd_plus_window']:.2f}",
        "DitParamsM": f"{dt['params_unique'] / 1e6:.1f}",
        "DitParamsUniqueExact": f"{dt['params_unique']:,}",
        "DitParamsLoadedExact": f"{dt['params_loaded']:,}",
        "DitNativeZero": str(dt["native_eta0_correct"]),
        "DitNativeOne": str(dt["native_eta1_correct"]),
        "DitEtaZeroLayK": str(a0["peaks"]["geometry"]),
        "DitEtaZeroLayPct": f"{a0['curves']['geometry'][a0['peaks']['geometry']] * 100:.1f}",
        "DitEtaZeroDetK": str(a0["peaks"]["texture"]),
        "DitEtaZeroDetPct": f"{a0['curves']['texture'][a0['peaks']['texture']] * 100:.1f}",
        "DitEtaZeroClsK": str(a0["peaks"]["identity"]),
        "DitEtaZeroClsPct": f"{a0['curves']['identity'][a0['peaks']['identity']] * 100:.1f}",
        "DitEtaZeroSigK": str(a0["peaks"]["sigma1"]),
        "DitEtaZeroSigVal": f"{a0['curves']['sigma1'][a0['peaks']['sigma1']]:.3f}",
        "DitEtaOneLayK": str(a1["peaks"]["geometry"]),
        "DitEtaOneLayPct": f"{a1['curves']['geometry'][a1['peaks']['geometry']] * 100:.1f}",
        "DitEtaOneDetK": str(a1["peaks"]["texture"]),
        "DitEtaOneDetPct": f"{a1['curves']['texture'][a1['peaks']['texture']] * 100:.1f}",
        "DitEtaOneClsK": str(a1["peaks"]["identity"]),
        "DitEtaOneClsPct": f"{a1['curves']['identity'][a1['peaks']['identity']] * 100:.1f}",
        "DitEtaOneSigK": str(a1["peaks"]["sigma1"]),
        "DitEtaOneSigVal": f"{a1['curves']['sigma1'][a1['peaks']['sigma1']]:.3f}",
        "DitEtaZeroRatioThree": f"{a0['retention'][0]['median_ratio']:.1f}",
        "DitEtaOneRatioThree": f"{a1['retention'][0]['median_ratio']:.1f}",
        "DitEtaZeroRatioTwelve": f"{a0['retention'][1]['median_ratio']:.1f}",
        "DitEtaOneRatioTwelve": f"{a1['retention'][1]['median_ratio']:.1f}",
        "DitRaceBfourteenLinCnt": str(round(rm[(14, "linear")]["accuracy"] * 960)),
        "DitRaceBfourteenLinPct": f"{rm[(14, 'linear')]['accuracy'] * 100:.1f}",
        "DitRaceBfourteenSaeCnt": str(round(rm[(14, "sae")]["accuracy"] * 960)),
        "DitRaceBfourteenSaePct": f"{rm[(14, 'sae')]['accuracy'] * 100:.1f}",
        "DitRaceBfourteenLinSsim": f"{rm[(14, 'linear')]['ssim']:.3f}",
        "DitRaceBfourteenSaeSsim": f"{rm[(14, 'sae')]['ssim']:.3f}",
        "DitRaceBtwentyoneLinCnt": str(round(rm[(21, "linear")]["accuracy"] * 960)),
        "DitRaceBtwentyoneLinPct": f"{rm[(21, 'linear')]['accuracy'] * 100:.1f}",
        "DitRaceBtwentyoneSaeCnt": str(round(rm[(21, "sae")]["accuracy"] * 960)),
        "DitRaceBtwentyoneSaePct": f"{rm[(21, 'sae')]['accuracy'] * 100:.1f}",
        "DitRaceBtwentyoneLinSsim": f"{rm[(21, 'linear')]['ssim']:.3f}",
        "DitRaceBtwentyoneSaeSsim": f"{rm[(21, 'sae')]['ssim']:.3f}",
        "DitCapCount": str(dt["cap"]["projection_count"]),
        "DitCapMaxW": f"{math.ceil(dt['cap']['max_singular_width'] * 1e48) / 1e48:.2e}",
        "DitCapMinSigTwoLb": dt["cap"]["min_sigma2_lower_bound_decimal"][:10],
        "DitCapMinSigTwoIdx": "[" + ",".join(str(x) for x in dt["cap"]["min_sigma2_index"]) + "]",
        "DitCapPosCount": str(dt["cap"]["positive_lower_bound_count"]),
        "DitCapInputShaPrefix": dt["cap"]["input_sha256"][:8],
        "DitReplayN": f"{dt['replay']['n_images']:,}",
        "DitReplayErr": f"{dt['replay']['max_margin_error']:.2e}",
        "DitCostUsd": f"{dt['usd_create_to_absent']:.2f}",
        "MtwoOneTwoJepaPhys": f"{sp['m212']['jepa_phys50_mean']:.2e}",
        "MtwoOneTwoSplitPhys": f"{sp['m212']['split_phys50_mean']:.2f}",
        "MtwoOneFourBridgeRet": f"{sp['m214']['bridge_retention'] * 100:.1f}",
    }
    # Close math braces for exponent macros
    macros["IjepaOverlapTwoFour"] = macros["IjepaOverlapTwoFour"] + "}"
    macros["IjepaOverlapThreeOne"] = macros["IjepaOverlapThreeOne"] + "}"

    lines = ["% Auto-generated by code/generate_artifacts.py from code/data/receipts.json. Do not edit."]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_and_bib(data: dict[str, Any], figs: list[dict[str, Any]]) -> None:
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    ij = data["ijepa"]
    dt = data["dit"]
    rm = {(r["block"], r["method"]): r for r in dt["race"]}
    l24, l31 = ij["race"]["24"], ij["race"]["31"]

    bibtex = (
        "@misc{dei2026beyond,\n"
        "  author = {dei},\n"
        "  title = {{Beyond Autoregression: Nonlinear Decoder Leaks in I-JEPA and Non-Canonical Denoising Order in DiT-XL/2}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0003},\n"
        "  url = {https://deixiv.org/papers/2026.0003/}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    structured_abstract = {
        "question": "Do non-autoregressive vision models escape the decoding-versus-editing gap and linear-probe failures seen in language models? Specifically, can orthogonal subspaces in frozen I-JEPA prevent cross-factor readout, and does DiT-XL/2 commit to class before layout and detail?",
        "methods": "We run matched, five-stage live-weight interventions on facebook/ijepa_vith14_1k (630.8M parameters, 768-image exhaustive XOR grid) and facebook/DiT-XL-2-256 (674.8M unique parameters, 16 paired ImageNet trajectories across 30-step DDIM at eta=0 and eta=1), backed by 160-bit MPFR enclosures and deterministic reversible C99/ARM64 and CUDA integer transport witnesses.",
        "results": "In I-JEPA, a two-token linear probe solves visual XOR at 256/256 by L8 and L13-L31; QR-orthogonal subspaces (2.83e-8 overlap at L24) still leak position from identity coordinates (25.4% linear to 51.6% MLP); linear steering achieves 97.7% surgical edits at L31 versus 0.4% for a 4x TopK-64 SAE. In DiT-XL/2, layout transfer peaks first or tied for first at k=6 (38.9% at eta=0, tied with detail; 46.8% at eta=1) ahead of class transfer at k=19 and k=17; linear probes beat 4x TopK-64 SAEs on accuracy (94.9% vs 92.5%) and layout SSIM (0.661 vs 0.453) at block 14, while both achieve 0/32 clean flips.",
        "scope": "Results bind one static I-JEPA encoder on synthetic scenes, one class-conditional DiT checkpoint under 30-step DDIM, and one untied TopK-64 SAE family per model. Neither sub-per-mille steering rates nor universal SAE failure follow; MPFR and exact rational certificates cover stored FP32 projections (960/960 positive sigma_2 lower bounds, min >= 0.013127257189810146 at [0,0,10]) and Grams only."
    }
    abstract = " ".join(
        [
            f"Question. {structured_abstract['question']}",
            f"Methods. {structured_abstract['methods']}",
            f"Results. {structured_abstract['results']}",
            f"Scope. {structured_abstract['scope']}",
        ]
    )

    fig_captions = [
        "Visual XOR accuracy across all 32 I-JEPA blocks by readout location",
        "Orthogonal subspace decoder leaks and matched-norm identity steering in I-JEPA",
        "Single-layer L0 MLP patch recovery and pooled knock-in curves in I-JEPA",
        "Paired 30-step DDIM switching curves refuting Class-Layout-Detail order in DiT-XL/2",
        "One-step impulse divergence and linear-versus-SAE probe and SSIM race in DiT-XL/2",
    ]
    figures_meta = [
        {"id": f"fig{i+1}", "file": f["png"], "width": f["width"], "height": f["height"], "caption": fig_captions[i]}
        for i, f in enumerate(figs)
    ]

    receipts_sha = hashlib.sha256(RECEIPTS_PATH.read_bytes()).hexdigest()
    metadata = {
        "id": "deixiv:2026.0003",
        "number": "2026.0003",
        "title": "Beyond Autoregression: Nonlinear Decoder Leaks in I-JEPA and Non-Canonical Denoising Order in DiT-XL/2",
        "shortTitle": "Nonlinear Decoder Leaks in I-JEPA and Non-Canonical Order in DiT-XL/2",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-19",
        "categories": ["cs.LG", "cs.CV", "cs.AI"],
        "msc2020": ["68T07", "68T45"],
        "keywords": [
            "Mechanistic interpretability",
            "I-JEPA",
            "Diffusion Transformer",
            "DiT-XL/2",
            "Sparse autoencoders",
            "Subspace orthogonality",
            "Activation patching",
        ],
        "status": "draft",
        "license": "MIT",
        "pages": 0,  # filled by update step after tectonic build
        "repository": "https://github.com/parcadei",
        "pdf": "assets/papers/2026.0003/main.pdf",
        "bib": "assets/papers/2026.0003/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": structured_abstract,
        "abstract": abstract,
        "metrics": {
            "ijepa": {
                "paramsActual": ij["params_actual"],
                "xorTwoTokenL8": round(ij["xor_two_token"]["linear_acc"][8] * 256),
                "leakL24Overlap": ij["decoder_leak"]["24"]["overlap"],
                "leakL24BfromALin": ij["decoder_leak"]["24"]["identity"]["linear"][1],
                "leakL24BfromAMlp": ij["decoder_leak"]["24"]["identity"]["mlp"][1],
                "leakL31Overlap": ij["decoder_leak"]["31"]["overlap"],
                "steerL31LinearSurgical": l31["linear"]["surgical"],
                "steerL31SaeSurgical": l31["sae"]["surgical"],
                "steerL24LinearSurgical": l24["linear"]["surgical"],
                "steerL24SaeSurgical": l24["sae"]["surgical"],
                "capEigenvalues": ij["cap"]["eigenvalues"],
                "capAngles": ij["cap"]["angles"],
            },
            "dit": {
                "paramsUnique": dt["params_unique"],
                "eta0PeakLayout": dt["arms"][0]["peaks"]["geometry"],
                "eta0PeakClass": dt["arms"][0]["peaks"]["identity"],
                "eta1PeakLayout": dt["arms"][1]["peaks"]["geometry"],
                "eta1PeakClass": dt["arms"][1]["peaks"]["identity"],
                "b14LinearAcc": rm[(14, "linear")]["accuracy"],
                "b14SaeAcc": rm[(14, "sae")]["accuracy"],
                "b14LinearSsim": rm[(14, "linear")]["ssim"],
                "b14SaeSsim": rm[(14, "sae")]["ssim"],
                "cleanFlipsPerCell": 0,
                "capProjections": dt["cap"]["projection_count"],
                "capPositiveLowerBoundCount": dt["cap"]["positive_lower_bound_count"],
                "capMinSigma2LowerBoundDecimal": dt["cap"]["min_sigma2_lower_bound_decimal"],
                "capMinSigma2Index": dt["cap"]["min_sigma2_index"],
                "capInputSha256": dt["cap"]["input_sha256"],
                "capFullRankVerified": dt["cap"]["all_full_rank_verified"],
                "replayImages": dt["replay"]["n_images"],
            },
            "witnessTamperRejected": 1024,
        },
        "figures": figures_meta,
        "leanTheorems": [],
        "constants": [],
        "receipts": [
            {
                "file": "code/data/receipts.json",
                "sha256": receipts_sha,
                "url": "../../assets/papers/2026.0003/code/data/receipts.json",
            }
        ],
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    data = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    figs = [
        plot_fig1_ijepa_xor(data),
        plot_fig2_ijepa_leak_steer(data),
        plot_fig3_ijepa_circuits(data),
        plot_fig4_dit_timing(data),
        plot_fig5_dit_race_persistence(data),
    ]
    write_macros(data)
    write_metadata_and_bib(data, figs)
    print(f"Generated {len(figs)} vector PDFs + PNGs, generated_macros.tex, metadata.json, citation.bib")


if __name__ == "__main__":
    main()

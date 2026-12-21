#!/usr/bin/env python3
"""Deterministic single-source artifact generator for deixiv:2026.0004.

Reads ONLY code/data/receipts.json and writes:
  - paper/generated_macros.tex
  - paper/figures/fig1.pdf .. fig4.pdf   (vector PDFs, reproducible metadata)
  - deixiv/fig1.png .. fig4.png          (300-DPI PNGs, reproducible)
  - deixiv/metadata.json
  - deixiv/citation.bib
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

# Force deterministic matplotlib behavior before importing pyplot.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code" / "data" / "receipts.json"
PAPER_DIR = ROOT / "paper"
FIG_PDF_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

# Okabe-Ito colorblind-safe muted palette with pure black primary ink.
C_BLACK = "#000000"
C_BLUE = "#1b76d2"
C_VERM = "#d55e00"
C_TEAL = "#009e73"
C_INDIGO = "#483e8c"
C_AMBER = "#b8860b"
C_GRAY = "#6c757d"
C_LGRAY = "#cfd4da"


def configure_mpl() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "axes.edgecolor": C_BLACK,
        "axes.linewidth": 0.75,
        "xtick.color": C_BLACK,
        "ytick.color": C_BLACK,
        "text.color": C_BLACK,
        "axes.labelcolor": C_BLACK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": "deixiv-2026-0010",
        "axes.unicode_minus": False,
    })


def save_fig(fig: mpl.figure.Figure, stem: str) -> dict[str, Any]:
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_PDF_DIR / f"{stem}.pdf"
    png_path = DEIXIV_DIR / f"{stem}.png"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"CreationDate": None, "Producer": "matplotlib", "Creator": "deixiv-2026.0004"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
        pil_kwargs={"compress_level": 9},
    )
    plt.close(fig)
    with Image.open(png_path) as im:
        w, h = im.size
    return {"id": stem, "file": f"assets/papers/2026.0004/{stem}.png", "width": w, "height": h}


def fmt_pct(x: float, digits: int = 2) -> str:
    val = 100.0 * x
    if digits == 0:
        return f"{val:.0f}\\%"
    return f"{val:.{digits}f}\\%"


def fmt_sci_tex(x: float, digits: int = 2) -> str:
    if x == 0:
        return "0"
    if 1e-4 <= abs(x) < 1e3:
        return f"{x:.{digits}f}".rstrip("0").rstrip(".") if abs(x) >= 1 else f"{x:.6f}".rstrip("0")
    s = f"{x:.{digits}e}"
    mant, exp = s.split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def fmt_sci_ceil_tex(x: float, digits: int = 2) -> str:
    """Format a positive upper bound rounding strictly outward (away from zero)."""
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    scale = 10.0 ** (digits - exp)
    mant_scaled = math.ceil(x * scale)
    mant = mant_scaled / (10.0 ** digits)
    if mant >= 10.0:
        mant /= 10.0
        exp += 1
    return f"${mant:.{digits}f}\\times 10^{{{exp}}}$"


def fmt_kl_tex(x: float) -> str:
    if x == 0:
        return "0"
    if x >= 1e-3:
        return f"{x:.4f}" if x < 0.01 else (f"{x:.3f}" if x < 0.1 else f"{x:.2f}")
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fig1(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 1: Clean flip rate vs budget multiplier across Loop, Flow, Bridge."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True)
    beds = [("Loop", "(a) Loop (3-pass MoE)"), ("Flow", "(b) Flow (deterministic)"), ("Bridge", "(c) Bridge (stochastic)")]
    series = [
        ("B1", "B1 linear", C_GRAY, "--", 1.1, "s", 3.0),
        ("B2", "B2 TopK-12", C_LGRAY, ":", 1.2, "^", 3.0),
        ("Op2", "Op2 nullspace", C_INDIGO, "-", 1.3, "o", 3.0),
        ("Op6", "Op6 Cayley", C_VERM, "-", 1.4, "D", 3.1),
    ]
    doses_all = [0.0625, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    for ax, (bed, title) in zip(axes, beds):
        ax.axhline(50, color=C_GRAY, linestyle=(0, (3, 3)), linewidth=0.75, zorder=1)
        ax.grid(axis="y", color="#e5e7eb", linestyle="--", linewidth=0.55, zorder=0)
        for arm, label, color, ls, lw, mk, ms in series:
            pts = r["curves"][bed][arm]
            xs = [p["dose"] for p in pts]
            ys = [100.0 * p["clean"] for p in pts]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, marker=mk, markersize=ms, label=label, zorder=3)
        op6f = r["confirmation_curves"][bed]["flat"]
        ax.plot(
            [p["dose"] for p in op6f],
            [100.0 * p["clean"] for p in op6f],
            color=C_TEAL, linestyle="-", linewidth=2.0, marker="o", markersize=4.0,
            label="Op6-F flat (confirm)", zorder=5,
        )
        if bed == "Bridge":
            nn = r["confirmation_curves"][bed]["flat_new_noise"]
            ax.plot(
                [p["dose"] for p in nn],
                [100.0 * p["clean"] for p in nn],
                color=C_AMBER, linestyle="-.", linewidth=1.35, marker="x", markersize=4.0,
                label="Op6-F fresh noise", zorder=4,
            )
        # Highlight confirmed 1x flat point
        c1 = r["confirmation"][bed]["flat_test_d1.0"]
        ax.scatter([1.0], [100.0 * c1["clean"]], s=36, facecolors="none", edgecolors=C_BLACK, linewidths=1.0, zorder=6)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.0625, 0.25, 1.0, 4.0])
        ax.set_xticklabels(["1/16", "1/4", "1", "4"])
        ax.set_xlim(0.05, 4.9)
        ax.set_ylim(-3, 107)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, pad=6, fontweight="normal")
        ax.set_xlabel("Budget multiplier ($\\alpha$)")
        if bed == "Loop":
            ax.set_ylabel("Clean flips (%)")
            ax.text(0.065, 53.5, "50% gate", fontsize=6.8, color=C_GRAY)
            ax.annotate("99.8%", xy=(1.0, 99.84), xytext=(0.14, 92.5),
                        fontsize=7.0, color=C_BLACK,
                        arrowprops=dict(arrowstyle="->", lw=0.65, color=C_BLACK))
        elif bed == "Flow":
            ax.annotate("98.5%", xy=(1.0, 98.52), xytext=(0.18, 86.0),
                        fontsize=7.0, color=C_BLACK,
                        arrowprops=dict(arrowstyle="->", lw=0.65, color=C_BLACK))
        else:
            ax.annotate("99.2% fixed", xy=(1.0, 99.22), xytext=(0.075, 88.0),
                        fontsize=6.8, color=C_BLACK,
                        arrowprops=dict(arrowstyle="->", lw=0.65, color=C_BLACK))
            ax.annotate("76.3% fresh", xy=(1.0, 76.33), xytext=(0.08, 63.0),
                        fontsize=6.8, color=C_BLACK,
                        arrowprops=dict(arrowstyle="->", lw=0.65, color=C_BLACK))

    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=False, handlelength=1.8, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.14, top=0.84)
    meta = save_fig(fig, "fig1")
    meta["caption"] = "Clean flip rates versus budget multiplier across all three surrogates"
    return meta


def make_fig2(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 2: (a) Probe/pullback angle with CAP ranges & leakage, (b) Relative Taylor error."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1.05, 1.25]})
    beds = ["Loop", "Flow", "Bridge"]
    x = np.arange(len(beds))

    # Panel (a): mean angle with CAP min-max witness whiskers
    ang_means = [r["diagnostics"][b]["angle_deg"] for b in beds]
    ang_lo = [r["cap"]["beds"][b]["angle_deg_lo"] for b in beds]
    ang_hi = [r["cap"]["beds"][b]["angle_deg_hi"] for b in beds]
    leak = [r["diagnostics"][b]["probe_leak_ratio"] for b in beds]

    bars = ax1.bar(x, ang_means, width=0.52, color=[C_INDIGO, C_BLUE, C_TEAL], edgecolor=C_BLACK, linewidth=0.65, zorder=3)
    ax1.errorbar(
        x, ang_means,
        yerr=[np.array(ang_means) - np.array(ang_lo), np.array(ang_hi) - np.array(ang_means)],
        fmt="none", ecolor=C_BLACK, elinewidth=0.9, capsize=3.5, capthick=0.9, zorder=4,
    )
    for i, (m, lk) in enumerate(zip(ang_means, leak)):
        ax1.text(i, ang_hi[i] + 2.5, f"{m:.1f}°\nleak {lk:.2f}×", ha="center", va="bottom", fontsize=7.0, color=C_BLACK)
    ax1.grid(axis="y", color="#e5e7eb", linestyle="--", linewidth=0.55, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(beds)
    ax1.set_ylim(0, 90)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Probe / pullback angle (deg)")
    ax1.set_title("(a) Geometric misalignment and CAP range", pad=6, fontweight="normal")

    # Panel (b): relative linearization error vs dose (Op1 vs Op3)
    doses = [0.25, 1.0, 2.0]
    xd = np.arange(len(doses))
    style = {
        "Loop": (C_INDIGO, "o"),
        "Flow": (C_BLUE, "s"),
        "Bridge": (C_TEAL, "^"),
    }
    ax2.grid(axis="y", color="#e5e7eb", linestyle="--", linewidth=0.55, zorder=0)
    for b in beds:
        col, mk = style[b]
        y1 = [100.0 * r["taylor"][b][f"Op1_d{d}"]["rel_error"] for d in doses]
        y3 = [100.0 * r["taylor"][b][f"Op3_d{d}"]["rel_error"] for d in doses]
        ax2.plot(xd, y1, color=col, linestyle="--", linewidth=1.2, marker=mk, markersize=3.8, zorder=3)
        ax2.plot(xd, y3, color=col, linestyle="-", linewidth=1.6, marker=mk, markersize=4.0, zorder=4)
    # Direct labels at 2x
    ax2.text(2.06, 58.2, "Loop Op3 (58%)", fontsize=6.7, color=C_BLACK, va="center")
    ax2.text(2.06, 46.6, "Loop Op1 (47%)", fontsize=6.7, color=C_BLACK, va="center")
    ax2.text(2.06, 26.8, "Bridge Op3 (26%)", fontsize=6.7, color=C_BLACK, va="center")
    ax2.text(2.06, 21.8, "Flow Op3 (25%)", fontsize=6.7, color=C_BLACK, va="center")
    ax2.text(2.06, 6.2, "Flow/Br. Op1 (6%)", fontsize=6.7, color=C_BLACK, va="center")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(["0.25×", "1×", "2×"])
    ax2.set_xlim(-0.15, 2.75)
    ax2.set_ylim(-2, 68)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_ylabel("Relative target Taylor error (%)")
    ax2.set_xlabel("Budget multiplier ($\\alpha$)")
    ax2.set_title("(b) Single-site vs. distributed error", pad=6, fontweight="normal")

    leg = [
        Line2D([0], [0], color=C_BLACK, ls="--", lw=1.2, label="Op1 (single site)"),
        Line2D([0], [0], color=C_BLACK, ls="-", lw=1.6, label="Op3 (all sites)"),
    ]
    ax2.legend(handles=leg, loc="upper left", frameon=False, handlelength=1.8)
    fig.subplots_adjust(wspace=0.28)
    meta = save_fig(fig, "fig2")
    meta["caption"] = "Probe-to-pullback misalignment with 160-bit CAP bounds and linearization error"
    return meta


def make_fig3(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 3: One-at-a-time confirmation ablations at 1x across Loop, Flow, Bridge."""
    items = [
        ("mechanisms_full", "Op6-F flat (6-step weighted)"),
        ("mechanisms_equality", "Exact target (-1 / +1)"),
        ("mechanisms_first", "First site only"),
        ("mechanisms_last", "Last site only"),
        ("mechanisms_single_update", "Single update only"),
        ("weights_shift", "Shifted Fisher weights"),
        ("weights_isotropic", "Isotropic weights (same sum)"),
        ("mechanisms_uniform", "Uniform weights"),
        ("mechanisms_transfer", "Cross-case transfer (no refit)"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.25))
    y = np.arange(len(items))[::-1]
    h = 0.25
    beds = [("Loop", C_INDIGO, +h), ("Flow", C_BLUE, 0.0), ("Bridge", C_TEAL, -h)]
    ax.grid(axis="x", color="#e5e7eb", linestyle="--", linewidth=0.55, zorder=0)
    ax.axvline(50, color=C_GRAY, linestyle=(0, (3, 3)), linewidth=0.8, zorder=1)
    for bed, color, dy in beds:
        vals = [100.0 * r["ablations"][bed][k]["clean"] for k, _ in items]
        ax.barh(y + dy, vals, height=h - 0.02, color=color, edgecolor=C_BLACK, linewidth=0.45, label=bed, zorder=3)
    # Key numeric callouts on Loop bars to make mechanism unmistakable
    for idx, (k, _) in enumerate(items):
        v_loop = 100.0 * r["ablations"]["Loop"][k]["clean"]
        if k in ("weights_shift", "weights_isotropic", "mechanisms_uniform", "mechanisms_transfer"):
            ax.text(v_loop + 1.1, y[idx] + h, f"{v_loop:.1f}%", va="center", ha="left", fontsize=6.4, color=C_BLACK)
        if k == "mechanisms_first":
            ax.text(1.8, y[idx], "0.0%", va="center", ha="left", fontsize=6.4, color=C_BLACK)
            ax.text(1.8, y[idx] - h, "0.1%", va="center", ha="left", fontsize=6.4, color=C_BLACK)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in items])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Clean flips on confirmation seeds 2230–2234 (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=False, handlelength=1.6, columnspacing=1.8)
    meta = save_fig(fig, "fig3")
    meta["caption"] = "One-at-a-time confirmation ablations separating weighting, site, and transfer effects"
    return meta


def make_fig4(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 4: (a) Per-seed clean % strip plot, (b) Safety plane (any collateral % vs mean control KL)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Panel (a): per-seed confirmation clean rates (5 seeds each)
    groups = [
        ("Loop\nOp6-F", [100 * x for x in r["confirmation"]["Loop"]["flat_test_d1.0"]["clean_by_seed"]], C_INDIGO),
        ("Flow\nOp6-F", [100 * x for x in r["confirmation"]["Flow"]["flat_test_d1.0"]["clean_by_seed"]], C_BLUE),
        ("Bridge\nfixed", [100 * x for x in r["confirmation"]["Bridge"]["flat_test_d1.0"]["clean_by_seed"]], C_TEAL),
        ("Bridge\nfresh", [100 * x for x in r["confirmation"]["Bridge"]["flat_new_noise_test_d1.0"]["clean_by_seed"]], C_AMBER),
        ("Loop\ntransfer", [100 * x for x in r["ablations"]["Loop"]["mechanisms_transfer"]["clean_by_seed"]], C_VERM),
        ("Flow\ntransfer", [100 * x for x in r["ablations"]["Flow"]["mechanisms_transfer"]["clean_by_seed"]], C_VERM),
        ("Bridge\ntransfer", [100 * x for x in r["ablations"]["Bridge"]["mechanisms_transfer"]["clean_by_seed"]], C_VERM),
    ]
    ax1.axhline(50, color=C_GRAY, linestyle=(0, (3, 3)), linewidth=0.8, zorder=1)
    ax1.grid(axis="y", color="#e5e7eb", linestyle="--", linewidth=0.55, zorder=0)
    offsets = [-0.14, -0.07, 0.0, 0.07, 0.14]
    for i, (lbl, vals, col) in enumerate(groups):
        xs = [i + off for off in offsets]
        ax1.scatter(xs, vals, s=18, color=col, edgecolors=C_BLACK, linewidths=0.45, zorder=4)
        mu = float(np.mean(vals))
        ax1.plot([i - 0.24, i + 0.24], [mu, mu], color=C_BLACK, linewidth=1.35, zorder=5)
    ax1.set_xticks(range(len(groups)))
    ax1.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Clean flips per seed (%)")
    ax1.set_title("(a) Five confirmation seeds (n=256 each)", pad=6, fontweight="normal")

    # Panel (b): safety plane (any collateral % vs log10 mean control KL, floored at 1e-7)
    floor_kl = 1e-7
    safe_rect = Rectangle((-0.6, floor_kl), 2.6, 0.01 - floor_kl, facecolor="#e6f4ef", edgecolor=C_TEAL, linewidth=0.9, linestyle="--", zorder=1)
    ax2.add_patch(safe_rect)
    ax2.annotate(
        "Safe box (≤2%, ≤0.01 nat)", xy=(2.0, 0.0008), xytext=(12.0, 0.00035),
        fontsize=6.2, color=C_TEAL, va="center",
        arrowprops=dict(arrowstyle="->", lw=0.6, color=C_TEAL),
    )

    pts = [
        ("Loop 1×", r["confirmation"]["Loop"]["flat_test_d1.0"], C_INDIGO, "o", (5.5, 0.00012), "left", True),
        ("Flow 1×", r["confirmation"]["Flow"]["flat_test_d1.0"], C_BLUE, "o", (5.5, 2.6e-7), "left", True),
        ("Bridge fixed", r["confirmation"]["Bridge"]["flat_test_d1.0"], C_TEAL, "o", (5.5, 2.0e-6), "left", True),
        ("Bridge fresh", r["confirmation"]["Bridge"]["flat_new_noise_test_d1.0"], C_AMBER, "X", (7.5, 0.032), "left", False),
        ("1-upd (L)", r["ablations"]["Loop"]["mechanisms_single_update"], C_GRAY, "s", (7.5, 0.0038), "left", False),
        ("Shift (L)", r["ablations"]["Loop"]["weights_shift"], C_VERM, "D", (56.5, 0.012), "center", True),
        ("Transfer (L)", r["ablations"]["Loop"]["mechanisms_transfer"], C_VERM, "^", (47.0, 0.16), "center", True),
        ("Transfer (B)", r["ablations"]["Bridge"]["mechanisms_transfer"], C_VERM, "^", (13.0, 0.55), "left", True),
        ("B1 4× (F)", r["baseline_gate"]["Flow"]["B1"]["high_400"], C_BLACK, "v", (60.0, 18.0), "center", False),
    ]
    for lbl, row, col, mk, (tx, ty), ha, arrow in pts:
        px = 100.0 * row["any"]
        py = max(floor_kl * 1.4, row["kl"])
        ax2.scatter([px], [py], s=30, color=col, marker=mk, edgecolors=C_BLACK, linewidths=0.5, zorder=5)
        if arrow:
            ax2.annotate(
                lbl, xy=(px, py), xytext=(tx, ty), fontsize=6.2, color=C_BLACK, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.45, color=C_GRAY, shrinkA=1, shrinkB=3),
            )
        else:
            ax2.text(tx, ty, lbl, fontsize=6.2, color=C_BLACK, ha=ha, va="center")

    ax2.set_yscale("log")
    ax2.set_xlim(-3.0, 74.0)
    ax2.set_ylim(floor_kl, 55.0)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_yticks([1e-6, 1e-4, 1e-2, 1e0, 1e1])
    ax2.set_xlabel("Any collateral (%)")
    ax2.set_ylabel("Mean control KL (nat)")
    ax2.set_title("(b) Safety plane across outcomes", pad=6, fontweight="normal")
    ax2.grid(color="#e5e7eb", linestyle="--", linewidth=0.5, zorder=0)

    fig.subplots_adjust(wspace=0.28)
    meta = save_fig(fig, "fig4")
    meta["caption"] = "Per-seed confirmation stability and the control-safety boundary"
    return meta


def write_macros(r: dict[str, Any]) -> None:
    cL = r["confirmation"]["Loop"]["flat_test_d1.0"]
    cF = r["confirmation"]["Flow"]["flat_test_d1.0"]
    cB = r["confirmation"]["Bridge"]["flat_test_d1.0"]
    cBv = r["confirmation"]["Bridge"]["flat_val_d1.0"]
    cLv = r["confirmation"]["Loop"]["flat_val_d1.0"]
    cFv = r["confirmation"]["Flow"]["flat_val_d1.0"]
    cBn = r["confirmation"]["Bridge"]["flat_new_noise_test_d1.0"]
    sL = r["confirmation"]["Loop"]["sphere_test_d1.0"]
    sF = r["confirmation"]["Flow"]["sphere_test_d1.0"]
    sB = r["confirmation"]["Bridge"]["sphere_test_d1.0"]
    sBn = r["confirmation"]["Bridge"]["sphere_new_noise_test_d1.0"]

    ab = r["ablations"]
    dg = r["diagnostics"]
    cp = r["cap"]["beds"]
    eb = r["early_bridge"]

    def macro(name: str, val: str) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    lines = [
        "% Auto-generated from code/data/receipts.json by code/generate_artifacts.py. Do not edit.",
        macro("PaperId", "deixiv:2026.0004"),
        macro("PaperNumber", "2026.0004"),
        macro("PaperDate", "19 December 2026"),
        macro("DecisionTag", "GO\\_FIXED\\_REPLAY\\_ONLY"),
        # Confirmation test 1x flat
        macro("ConfLoopClean", fmt_pct(cL["clean"])),
        macro("ConfLoopCleanCount", f"{cL['clean_count']:,}"),
        macro("ConfLoopAny", fmt_pct(cL["any"])),
        macro("ConfLoopAnyCount", str(cL["any_count"])),
        macro("ConfLoopKL", fmt_kl_tex(cL["kl"])),
        macro("ConfLoopEnergy", f"{cL['energy']:.3f}"),
        macro("ConfLoopValClean", fmt_pct(cLv["clean"])),
        macro("ConfLoopValAny", fmt_pct(cLv["any"])),
        macro("ConfFlowClean", fmt_pct(cF["clean"])),
        macro("ConfFlowCleanCount", f"{cF['clean_count']:,}"),
        macro("ConfFlowAny", fmt_pct(cF["any"], 0)),
        macro("ConfFlowKL", fmt_kl_tex(cF["kl"])),
        macro("ConfFlowEnergy", f"{cF['energy']:.3f}"),
        macro("ConfFlowValClean", fmt_pct(cFv["clean"])),
        macro("ConfFlowValAny", fmt_pct(cFv["any"], 0)),
        macro("ConfBridgeClean", fmt_pct(cB["clean"])),
        macro("ConfBridgeCleanCount", f"{cB['clean_count']:,}"),
        macro("ConfBridgeAny", fmt_pct(cB["any"], 0)),
        macro("ConfBridgeKL", fmt_kl_tex(cB["kl"])),
        macro("ConfBridgeEnergy", f"{cB['energy']:.3f}"),
        macro("ConfBridgeValClean", fmt_pct(cBv["clean"])),
        macro("ConfBridgeValAny", fmt_pct(cBv["any"], 0)),
        # Confirmation fresh noise
        macro("ConfBridgeFreshClean", fmt_pct(cBn["clean"])),
        macro("ConfBridgeFreshCleanCount", f"{cBn['clean_count']:,}"),
        macro("ConfBridgeFreshAny", fmt_pct(cBn["any"])),
        macro("ConfBridgeFreshAnyCount", str(cBn["any_count"])),
        macro("ConfBridgeFreshKL", fmt_kl_tex(cBn["kl"])),
        # Confirmation sphere 1x
        macro("ConfLoopSphereClean", fmt_pct(sL["clean"])),
        macro("ConfFlowSphereClean", fmt_pct(sF["clean"])),
        macro("ConfBridgeSphereClean", fmt_pct(sB["clean"])),
        macro("ConfBridgeSphereFreshClean", fmt_pct(sBn["clean"])),
        # Ablations Loop
        macro("AblLoopUniformClean", fmt_pct(ab["Loop"]["mechanisms_uniform"]["clean"])),
        macro("AblLoopIsoClean", fmt_pct(ab["Loop"]["weights_isotropic"]["clean"])),
        macro("AblLoopShiftClean", fmt_pct(ab["Loop"]["weights_shift"]["clean"])),
        macro("AblLoopShiftAny", fmt_pct(ab["Loop"]["weights_shift"]["any"])),
        macro("AblLoopEqClean", fmt_pct(ab["Loop"]["mechanisms_equality"]["clean"])),
        macro("AblLoopFirstClean", fmt_pct(ab["Loop"]["mechanisms_first"]["clean"])),
        macro("AblLoopLastClean", fmt_pct(ab["Loop"]["mechanisms_last"]["clean"])),
        macro("AblLoopSingleClean", fmt_pct(ab["Loop"]["mechanisms_single_update"]["clean"])),
        macro("AblLoopSingleAny", fmt_pct(ab["Loop"]["mechanisms_single_update"]["any"])),
        macro("AblFlowFirstClean", fmt_pct(ab["Flow"]["mechanisms_first"]["clean"], 0)),
        macro("AblBridgeFirstClean", fmt_pct(ab["Bridge"]["mechanisms_first"]["clean"])),
        # Transfer
        macro("TransLoopClean", fmt_pct(ab["Loop"]["mechanisms_transfer"]["clean"])),
        macro("TransFlowClean", fmt_pct(ab["Flow"]["mechanisms_transfer"]["clean"])),
        macro("TransBridgeClean", fmt_pct(ab["Bridge"]["mechanisms_transfer"]["clean"])),
        # Diagnostics
        macro("AngLoop", f"{dg['Loop']['angle_deg']:.2f}$^\\circ$"),
        macro("AngFlow", f"{dg['Flow']['angle_deg']:.2f}$^\\circ$"),
        macro("AngBridge", f"{dg['Bridge']['angle_deg']:.2f}$^\\circ$"),
        macro("RadLoop", fmt_pct(dg["Loop"]["radial_energy"])),
        macro("RadFlow", fmt_pct(dg["Flow"]["radial_energy"])),
        macro("RadBridge", fmt_pct(dg["Bridge"]["radial_energy"])),
        macro("LeakLoop", f"{dg['Loop']['probe_leak_ratio']:.2f}"),
        macro("LeakFlow", f"{dg['Flow']['probe_leak_ratio']:.2f}"),
        macro("LeakBridge", f"{dg['Bridge']['probe_leak_ratio']:.2f}"),
        macro("ProjGainLoop", fmt_pct(dg["Loop"]["projected_gain_fraction"])),
        macro("ProjGainFlow", fmt_pct(dg["Flow"]["projected_gain_fraction"])),
        macro("ProjGainBridge", fmt_pct(dg["Bridge"]["projected_gain_fraction"])),
        # Taylor relative errors at 1x
        macro("TayLoopOpOne", fmt_pct(r["taylor"]["Loop"]["Op1_d1.0"]["rel_error"], 1)),
        macro("TayLoopOpThree", fmt_pct(r["taylor"]["Loop"]["Op3_d1.0"]["rel_error"], 1)),
        macro("TayFlowOpOne", fmt_pct(r["taylor"]["Flow"]["Op1_d1.0"]["rel_error"], 1)),
        macro("TayFlowOpThree", fmt_pct(r["taylor"]["Flow"]["Op3_d1.0"]["rel_error"], 1)),
        macro("TayBridgeOpOne", fmt_pct(r["taylor"]["Bridge"]["Op1_d1.0"]["rel_error"], 1)),
        macro("TayBridgeOpThree", fmt_pct(r["taylor"]["Bridge"]["Op3_d1.0"]["rel_error"], 1)),
        # Early Bridge erasure
        macro("EarlyDetImm", str(eb["deterministic"]["immediate"])),
        macro("EarlyNoisyImm", str(eb["noisy"]["immediate"])),
        # CAP bounds (strictly outward-rounded upper/lower enclosures across 15 discovery witnesses)
        macro("CapLoopCondHi", f"{math.ceil(cp['Loop']['cond_full_hi'] * 100) / 100:,.2f}"),
        macro("CapFlowCondHi", f"{math.ceil(cp['Flow']['cond_full_hi'] * 100) / 100:.2f}"),
        macro("CapBridgeCondHi", f"{math.ceil(cp['Bridge']['cond_full_hi'] * 100) / 100:.2f}"),
        macro("CapLoopProjRes", fmt_sci_ceil_tex(cp["Loop"]["proj_residual_hi"], 2)),
        macro("CapFlowProjRes", fmt_sci_ceil_tex(cp["Flow"]["proj_residual_hi"], 2)),
        macro("CapBridgeProjRes", fmt_sci_ceil_tex(cp["Bridge"]["proj_residual_hi"], 2)),
        macro("CapCayleyHi", fmt_sci_ceil_tex(max(cp[b]["cayley_defect_hi"] for b in ("Loop", "Flow", "Bridge")), 2)),
        # Receipt hash
        macro("ReceiptsShaShort", sha256_file(RECEIPTS_PATH)[:12]),
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_deixiv_metadata(r: dict[str, Any], figs: list[dict[str, Any]]) -> None:
    bibtex = (
        "@misc{dei2026op6f,\n"
        "  author = {dei},\n"
        "  title = {{Breaking the Observability-Controllability Wall with Fisher-Weighted Multi-Step Control}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0004},\n"
        "  url = {https://deixiv.org/papers/2026.0004/}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    sa = {
        "question": "Why do high-accuracy linear probes and sparse autoencoder steering vectors fail to flip a target output without disturbing protected outputs, and how much clean control is recoverable with output-constrained adjoint optimization?",
        "methods": "We evaluate eight activation-editing operators (linear probe, 4x TopK-12 SAE, pullback, nullspace projection, distributed adjoint, Cayley rotation, commutator bracket, and Cayley joint shooting) across five discovery seeds on three trained surrogates (Loop MoE, deterministic Flow, and stochastic Bridge), with 160-bit MPFR local Jacobian enclosures on 15 discovery witnesses. We then confirm a Fisher-weighted, damped six-step multi-site solver (Op6-F) at fixed 1x budget on five fresh seeds.",
        "results": "None of the eight original arms passed the pre-specified safety screen on all three beds simultaneously. On five fresh confirmation seeds (n=1,280 per bed), fixed 1x flat Op6-F achieved 99.84% clean flips on Loop (0.16% any collateral, 1.24e-4 nat control KL), 98.52% on Flow (0% collateral, 2.62e-7 nat KL), and 99.22% on fixed-noise Bridge (0% collateral, 1.66e-6 nat KL). Ablations show Fisher weighting drives the Loop gain: uniform weights dropped clean flips to 8.05%, isotropic weights to 29.30%, and shifted weights to 45.31%.",
        "scope": "Op6-F is a per-case white-box solver, not a universal steering vector: sign-aligned cross-case transfer achieved 24.14%-27.42% clean flips. Replaying Bridge impulses on fresh noise dropped clean flips to 76.33% with 3.59% collateral and 0.0277 nat KL (failing both safety gates; GO_FIXED_REPLAY_ONLY). All results are on CPU surrogates; no GPU checkpoint edit or Lean 4 inference proof is claimed."
    }
    abstract = f"Question. {sa['question']} Methods. {sa['methods']} Results. {sa['results']} Scope. {sa['scope']}"

    meta = {
        "id": "deixiv:2026.0004",
        "number": "2026.0004",
        "title": "Breaking the Observability-Controllability Wall with Fisher-Weighted Multi-Step Control",
        "shortTitle": "Op6-F: Breaking the 44–64° Editing Wall",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-19",
        "categories": ["cs.LG", "cs.SY", "cs.AI"],
        "keywords": [
            "Mechanistic interpretability",
            "Activation editing",
            "Morgan decoupling",
            "Fisher weighting",
            "Adjoint control",
            "Interval arithmetic",
        ],
        "status": "published",
        "license": "MIT",
        "pages": 12,
        "repository": "https://github.com/parcadei",
        "pdf": "assets/papers/2026.0004/main.pdf",
        "bib": "assets/papers/2026.0004/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": sa,
        "abstract": abstract,
        "metrics": {
            "confirmationCleanLoop": r["confirmation"]["Loop"]["flat_test_d1.0"]["clean"],
            "confirmationCollateralLoop": r["confirmation"]["Loop"]["flat_test_d1.0"]["any"],
            "confirmationCleanFlow": r["confirmation"]["Flow"]["flat_test_d1.0"]["clean"],
            "confirmationCollateralFlow": r["confirmation"]["Flow"]["flat_test_d1.0"]["any"],
            "confirmationCleanBridgeFixed": r["confirmation"]["Bridge"]["flat_test_d1.0"]["clean"],
            "confirmationCollateralBridgeFixed": r["confirmation"]["Bridge"]["flat_test_d1.0"]["any"],
            "confirmationCleanBridgeFresh": r["confirmation"]["Bridge"]["flat_new_noise_test_d1.0"]["clean"],
            "confirmationCollateralBridgeFresh": r["confirmation"]["Bridge"]["flat_new_noise_test_d1.0"]["any"],
            "probePullbackAngleLoopDeg": r["diagnostics"]["Loop"]["angle_deg"],
            "probePullbackAngleFlowDeg": r["diagnostics"]["Flow"]["angle_deg"],
            "probePullbackAngleBridgeDeg": r["diagnostics"]["Bridge"]["angle_deg"],
            "transferCleanLoop": r["ablations"]["Loop"]["mechanisms_transfer"]["clean"],
            "transferCleanFlow": r["ablations"]["Flow"]["mechanisms_transfer"]["clean"],
            "transferCleanBridge": r["ablations"]["Bridge"]["mechanisms_transfer"]["clean"],
            "capWitnesses": r["cap"]["n_witnesses"],
            "capBits": r["cap"]["cap_bits"],
            "originalJointWinners": len(r["original_joint_winners"]),
            "decision": r["decision"],
        },
        "figures": figs,
        "leanTheorems": [],
        "constants": [],
        "receipts": [
            {
                "file": "code/data/receipts.json",
                "sha256": sha256_file(RECEIPTS_PATH),
                "url": "../../assets/papers/2026.0004/code/data/receipts.json",
            }
        ],
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    configure_mpl()
    r = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    figs = [make_fig1(r), make_fig2(r), make_fig3(r), make_fig4(r)]
    write_macros(r)
    write_deixiv_metadata(r, figs)
    print("Generated macros, 4 vector PDFs, 4 300-DPI PNGs, metadata.json, citation.bib.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate paper macros, metadata, citation, and 5 publication vector figures from code/data/*.json."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-2026-0020")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "code" / "data"
FIG_PDF_DIR = ROOT / "paper" / "figures"
DEIXIV_DIR = ROOT / "deixiv"
PAPER_DIR = ROOT / "paper"

BLACK = "#000000"
GRAY = "#666666"
LIGHT_GRAY = "#d4d4d4"
BLUE = "#1b76d2"
ORANGE = "#c4512c"
INDIGO = "#483e8c"
TEAL = "#257a6e"
SOFT_BG = "#f4f4f1"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "axes.edgecolor": BLACK,
            "axes.linewidth": 0.75,
            "axes.labelcolor": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "text.color": BLACK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_json(name: str) -> dict[str, Any]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_fig(fig: plt.Figure, stem: str, png_name: str) -> None:
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_PDF_DIR / f"{stem}.pdf"
    png_path = DEIXIV_DIR / png_name
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None, "ModDate": None, "Creator": "matplotlib"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)


def make_fig1_pipeline(op6b: dict[str, Any], gauge: dict[str, Any], cs: dict[str, Any]) -> None:
    """Clean 3-pillar horizontal architecture diagram (no bolding clutter, pure black ink)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 31)
    ax.axis("off")

    boxes = [
        (
            2.0,
            10.5,
            21.0,
            16.5,
            "1. One-pass Fisher\npullback (OP-6B)",
            "Disjoint calib. prompts\nT1+T2: 3.59 s (26.8x)\nFisher stage: 1.14 s\nLean 4: 35 theorems",
            "#ffffff",
        ),
        (
            26.8,
            10.5,
            21.5,
            16.5,
            "2. Gauge-unit verifier\n(3 defense layers)",
            "Scaling-weight types\nRescale fuzzer (fp64)\n744/744 hooks rejected\nLean 4: 80 thms (10 [])",
            "#ffffff",
        ),
        (
            52.1,
            10.5,
            22.0,
            16.5,
            "3. Streaming H200\nreverse VJP engine",
            "1 layer resident at once\nErgo 2.02 TiB -> 22.2 GiB\n9/10 live (20B to 1.1T)\nLean 4: 20 thms (12 aud.)",
            "#ffffff",
        ),
        (
            77.9,
            10.5,
            20.1,
            16.5,
            "4. Sampled audit\nand 4-model quant.",
            "6/9 sampled Top-1 hits\nHC4 slope: 14.5x lower\n31/32 KKT quant wins\n-27.3% geom-mean KL",
            SOFT_BG,
        ),
    ]

    for x, y, w, h, title, body, fc in boxes:
        rect = mpatches.Rectangle((x, y), w, h, linewidth=0.9, edgecolor=BLACK, facecolor=fc)
        ax.add_patch(rect)
        ax.plot([x, x + w], [y + h - 5.9, y + h - 5.9], color=BLACK, linewidth=0.6)
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center", fontsize=7.6, color=BLACK, linespacing=1.18)
        ax.text(x + w / 2, y + 5.2, body, ha="center", va="center", fontsize=6.7, color="#222222", linespacing=1.35)

    for x1, x2 in [(23.0, 26.8), (48.3, 52.1), (74.1, 77.9)]:
        ax.annotate(
            "",
            xy=(x2, 18.75),
            xytext=(x1, 18.75),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=BLACK, lw=0.9, shrinkA=0, shrinkB=0),
        )

    # Bottom dashed strip denoting proof-kernel vs empirical boundary
    strip = mpatches.Rectangle((2.0, 1.3), 96.0, 6.4, linewidth=0.75, edgecolor=GRAY, linestyle=(0, (3, 2)), facecolor="#fafafa")
    ax.add_patch(strip)
    ax.text(
        50.0,
        4.5,
        "Trust boundary: Lean 4.37.1 proves 135 abstract and exact integer/rational theorems (0 sorry, 0 native_decide, 0 custom axioms).\n"
        "PyTorch execution, GPU kernels, fp64/bf16 rounding, epsilon stabilizers, and the paused GLM-5.3-Flash run lie outside Lean.",
        ha="center",
        va="center",
        fontsize=6.0,
        color=BLACK,
        linespacing=1.35,
    )

    for cx in [12.5, 37.55, 63.1]:
        ax.plot([cx, cx], [7.7, 10.5], color=GRAY, linewidth=0.7, linestyle=(0, (2, 2)))

    save_fig(fig, "fig1_pipeline", "fig1.png")


def make_fig2_op6b(op6b: dict[str, Any]) -> None:
    """2-panel: (a) 11-model LOAO/LOFO Spearman rho across tiers; (b) Wall-clock speed."""
    ev_r1_loao = op6b["op6b_crucible"]["evaluations"]["loao_model_log_kl_rank1"]["tiers"]
    ev_r1_lofo = op6b["op6b_crucible"]["evaluations"]["lofo_family_log_kl_rank1"]["tiers"]
    ev_op_loao = op6b["op6b_crucible"]["evaluations"]["loao_model_log_kl_op6f"]["tiers"]

    tier_specs = [
        ("Depth-Only", "Depth\nonly"),
        ("Tier0_Weight4D", "Weight\n4D (T0)"),
        ("Tier1_ForwardAct4", "Fwd act\n4D (T1)"),
        ("Tier2_IsotropicAblation2", "Isotropic\nFisher"),
        ("Tier2_CalibSens2", "1-pass\nFisher (T2)"),
        ("Tier3_FullUnified11", "Unified\n11D (T3)"),
    ]

    r1_loao = [ev_r1_loao[k]["pooled_loao_spearman_rho"] for k, _ in tier_specs]
    r1_lofo = [ev_r1_lofo[k]["pooled_loao_spearman_rho"] for k, _ in tier_specs]
    op_loao = [ev_op_loao[k]["pooled_loao_spearman_rho"] for k, _ in tier_specs]
    labels = [lbl for _, lbl in tier_specs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.38, 1.06], "wspace": 0.30})

    x = np.arange(len(labels))
    w = 0.25
    ax1.bar(x - w, r1_loao, width=w, color=BLUE, edgecolor=BLACK, linewidth=0.5, label="Rank-1 LOAO")
    ax1.bar(x, r1_lofo, width=w, color=INDIGO, edgecolor=BLACK, linewidth=0.5, label="Rank-1 LOFO")
    ax1.bar(x + w, op_loao, width=w, color=TEAL, edgecolor=BLACK, linewidth=0.5, label="Op6-F LOAO")
    ax1.axhline(0.0, color=BLACK, linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax1.set_ylim(-0.02, 0.72)
    ax1.set_ylabel("Pooled Spearman $\\rho$")
    ax1.set_title("(a) Cross-architecture transfer (11 models, 141 layers)")
    ax1.grid(axis="y", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, ncol=1, fontsize=6.8)
    # Direct label on T2 winner
    ax1.text(4 - w, r1_loao[4] + 0.015, "+0.55", ha="center", va="bottom", fontsize=6.2, color=BLACK)
    ax1.text(4 + w, op_loao[4] + 0.015, "+0.61", ha="center", va="bottom", fontsize=6.2, color=BLACK)

    # Panel (b): Wall-clock seconds across 11 models (log scale)
    wc = op6b["runtime_telemetry"]["run1"]["crucible_wallclock"]["aggregate_wallclock_sec"]
    wc_items = [
        ("T0 weight\nSVDs", wc["tier0_weight_sec"], GRAY),
        ("All live\nedits", wc["bruteforce_all_edit_sec"], ORANGE),
        ("Rank-1\nprobe", wc["bruteforce_rank1_edit_sec"], "#d9825b"),
        ("T1+T2\ncombined", wc["tier1_plus_tier2_sec"], INDIGO),
        ("T1 fwd\n(0 bwd)", wc["tier1_forward_sec"], TEAL),
        ("T2 Fisher\nstage", wc["tier2_fisher_backward_sec"], BLUE),
    ]
    xb = np.arange(len(wc_items))
    vals = [v for _, v, _ in wc_items]
    cols = [c for _, _, c in wc_items]
    ax2.bar(xb, vals, width=0.60, color=cols, edgecolor=BLACK, linewidth=0.55)
    ax2.set_yscale("log")
    ax2.set_ylim(0.5, 230)
    ax2.set_yticks([1, 10, 100])
    ax2.set_yticklabels(["1 s", "10 s", "100 s"])
    ax2.set_xticks(xb)
    ax2.set_xticklabels([n for n, _, _ in wc_items], fontsize=6.1)
    ax2.set_ylabel("Total wall-clock time (log scale)")
    ax2.set_title("(b) Scan cost across 11 models (Run 1)")
    ax2.grid(axis="y", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for idx, v in enumerate(vals):
        ax2.text(idx, v * 1.16, f"{v:.1f}s" if v >= 10 else f"{v:.2f}s", ha="center", va="bottom", fontsize=5.8)
    ax2.annotate(
        "T1+T2: 26.8x\nvs T0 SVD",
        xy=(3, vals[3] * 1.48),
        xytext=(3.9, 44.0),
        ha="center",
        fontsize=6.0,
        color=BLACK,
        arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.7, shrinkA=1, shrinkB=2),
    )

    save_fig(fig, "fig2_op6b_transfer", "fig2.png")


def make_fig3_frontier_atlas(cs: dict[str, Any]) -> None:
    """THE ICONIC 20-model (3.4M -> 1.1T) Frontier Atlas + universal depth silhouette."""
    syn = cs["synthesis"]
    ledger = syn["model_ledger"]
    fc = syn["fragility_concentration_scaling"]
    dp = syn["depth_normalized_profiles"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.28})

    # Panel (a): Gini vs log10(total params) across 20 models
    x_all = np.array([r["log10_total_params"] for r in ledger])
    y_ds = np.array([r["gini_exp_downstream_sens"] for r in ledger])
    y_kl = np.array([r["gini_live_kl_rank1"] for r in ledger])
    hc = np.array([r["hc_lanes"] for r in ledger])
    cohort = [r["cohort"] for r in ledger]

    # Regression lines
    xs_line = np.linspace(6.35, 12.25, 50)
    ds_reg = fc["all_20_gini_exp_ds_vs_log10_total"]
    kl_reg = fc["all_20_gini_live_kl_r1_vs_log10_total"]
    ax1.plot(xs_line, ds_reg["ols_intercept"] + ds_reg["ols_slope_per_decade"] * xs_line, color=BLUE, linewidth=1.15, linestyle="-", alpha=0.9, zorder=2)
    ax1.plot(xs_line, kl_reg["ols_intercept"] + kl_reg["ols_slope_per_decade"] * xs_line, color=ORANGE, linewidth=1.15, linestyle="--", alpha=0.9, zorder=2)

    # Scatter: live KL (hollow orange triangles)
    ax1.scatter(x_all, y_kl, marker="^", s=24, facecolor="none", edgecolor=ORANGE, linewidth=0.85, label="Live-edit Gini(KL)", zorder=3)
    # Scatter: exp(ds) (1-lane vs 4-lane HC)
    m_hc1_op = (hc == 1) & np.array([c == "op6b_local_under_1b" for c in cohort])
    m_hc1_fr = (hc == 1) & np.array([c != "op6b_local_under_1b" for c in cohort])
    m_hc4 = hc == 4
    ax1.scatter(x_all[m_hc1_op], y_ds[m_hc1_op], marker="o", s=26, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Gini(exp ds), 1-lane (<1B)", zorder=4)
    ax1.scatter(x_all[m_hc1_fr], y_ds[m_hc1_fr], marker="s", s=34, color=INDIGO, edgecolor=BLACK, linewidth=0.5, label="Gini(exp ds), 1-lane (20B-1.1T)", zorder=5)
    ax1.scatter(x_all[m_hc4], y_ds[m_hc4], marker="D", s=40, color=TEAL, edgecolor=BLACK, linewidth=0.7, label="Gini(exp ds), 4-lane HC", zorder=6)

    # Direct labels on key landmarks
    ann = {
        "google/gemma-4-26B-A4B-it": ("Gemma-4 26B", (-2, 7), "center"),
        "mistralai/Mistral-Small-4-119B-2603": ("Mistral-4 119B", (-2, -12), "center"),
        "Qwen/Qwen3.8-27B": ("Qwen3.8 (KL=0.86)", (-12, 6), "center"),
        "Qwen/Qwen4-35B-A3B": ("Qwen4 (HC4)", (-18, -10), "center"),
        "deepseek-ai/DeepSeek-V4.1-Flash-1214": ("DS-V4.1 (HC4)", (-18, -10), "center"),
        "Amazon-FMR/Ergo": ("Ergo 1.1T", (-14, 7), "center"),
    }
    for r in ledger:
        if r["model_id"] in ann:
            lbl, offs, ha = ann[r["model_id"]]
            yv = r["gini_live_kl_rank1"] if "KL=" in lbl else r["gini_exp_downstream_sens"]
            ax1.annotate(lbl, (r["log10_total_params"], yv), xytext=offs, textcoords="offset points", fontsize=5.8, ha=ha, color=BLACK)

    ax1.text(6.48, 0.62, "KL slope: +0.051/dec\n(p = 0.0501)", fontsize=6.0, color=ORANGE, va="top")
    ax1.text(6.48, 0.03, "exp(ds) slope: +0.016/dec\n(p = 0.366, n.s.)", fontsize=6.0, color=BLUE, va="bottom")

    ax1.set_xticks([7, 8, 9, 10, 11, 12])
    ax1.set_xticklabels(["10M", "100M", "1B", "10B", "100B", "1T"])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_xlim(6.30, 12.28)
    ax1.set_ylim(0.0, 0.96)
    ax1.set_xlabel("Total parameters (log scale)")
    ax1.set_ylabel("Layer Gini concentration")
    ax1.set_title("(a) Fragility concentration (3.4M to 1.1T, 20 models)")
    ax1.grid(axis="y", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=5.8, handletextpad=0.35, labelspacing=0.22)

    # Panel (b): Depth-normalized z-score silhouette across quintiles
    q_keys = ["[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"]
    qx = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    ds_q = dp["all_20_downstream_sens_z"]["quintiles"]
    kl_q = dp["all_20_live_kl_rank1_z"]["quintiles"]
    ds_mean = np.array([ds_q[k]["mean"] for k in q_keys])
    ds_q25 = np.array([ds_q[k]["q25"] for k in q_keys])
    ds_q75 = np.array([ds_q[k]["q75"] for k in q_keys])
    kl_mean = np.array([kl_q[k]["mean"] for k in q_keys])

    ax2.fill_between(qx, ds_q25, ds_q75, color=BLUE, alpha=0.14, label="ds IQR (523 layers)")
    ax2.plot(qx, ds_mean, marker="o", markersize=4.5, color=BLUE, linewidth=1.5, label="Mean ds z-score")
    ax2.plot(qx, kl_mean, marker="^", markersize=4.5, color=ORANGE, linewidth=1.3, linestyle="--", label="Mean log KL z-score")
    ax2.axhline(0.0, color=BLACK, linewidth=0.6, linestyle=(0, (2, 2)))
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-1.85, 1.15)
    ax2.set_xlabel("Normalized depth $u = \\ell / (L - 1)$")
    ax2.set_ylabel("Within-model z-score")
    ax2.set_title("(b) Universal depth silhouette")
    ax2.grid(axis="y", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.4)
    ax2.text(0.11, -0.60, "-0.46", fontsize=6.1, color=BLUE, ha="left", va="top")
    ax2.text(0.50, 0.31, "+0.25", fontsize=6.1, color=BLUE, ha="center", va="bottom")

    save_fig(fig, "fig3_frontier_atlas_20models", "fig3.png")


def make_fig4_sinkhorn_hc(cs: dict[str, Any], ds_compact: dict[str, Any]) -> None:
    """2-panel: (a) 1-lane vs 4-lane HC depth-slope compression; (b) DeepSeek-V4.1 Simpson inversion."""
    shc = cs["synthesis"]["sinkhorn_hc_depth_inversion"]["per_frontier_model"]
    # Sort by absolute slope descending
    short_names = {
        "google/gemma-4-26B-A4B-it": "Gemma-4 26B",
        "Amazon-FMR/Ergo": "Ergo 1.1T",
        "openai/gpt-oss-20b": "gpt-oss-20b",
        "mistralai/Mistral-Small-4-119B-2603": "Mistral-4 119B",
        "Qwen/Qwen3.8-27B": "Qwen3.8 27B",
        "openai/gpt-oss-120b": "gpt-oss-120b",
        "thinkingmachines/Inkling-2-Mini": "Inkling-2 Mini",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214": "DS-V4.1 (HC4)",
        "Qwen/Qwen4-35B-A3B": "Qwen4 (HC4)",
    }
    rows = sorted(shc, key=lambda r: abs(r["ds_vs_u_ols_slope"]), reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.08, 1.25], "wspace": 0.34})

    y_pos = np.arange(len(rows))
    vals = [abs(r["ds_vs_u_ols_slope"]) for r in rows]
    cols = [TEAL if r["hc_lanes"] == 4 else BLUE for r in rows]
    ax1.barh(y_pos, vals, height=0.62, color=cols, edgecolor=BLACK, linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_names[r["model_id"]] for r in rows], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_xlim(0, 4.55)
    ax1.set_xlabel("$|$OLS slope$|$ of downstream_sens vs. $u$")
    ax1.set_title("(a) 14.5x slope compression in 4-lane HC")
    ax1.grid(axis="x", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for i, r in enumerate(rows):
        v = abs(r["ds_vs_u_ols_slope"])
        ax1.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=6.1, color=BLACK)
    # Legend patches
    p1 = mpatches.Patch(facecolor=BLUE, edgecolor=BLACK, lw=0.5, label="1-lane (mean 1.73)")
    p2 = mpatches.Patch(facecolor=TEAL, edgecolor=BLACK, lw=0.5, label="4-lane HC (mean 0.12)")
    ax1.legend(handles=[p1, p2], loc="lower right", frameon=False, fontsize=6.3)

    # Panel (b): DeepSeek-V4.1-Flash layer profile (dual y-axis)
    fl = ds_compact["fisher_per_layer"]
    le = ds_compact["live_edit_per_layer"]
    l_all = np.array([r["layer"] for r in fl])
    ds_all = np.array([r["downstream_sens"] for r in fl])
    l_ed = np.array([r["layer"] for r in le])
    kl_ed = np.array([r["collateral_kl_rank1"] for r in le])

    ax2.plot(l_all, ds_all, color=TEAL, linewidth=1.25, label="downstream_sens (40L)")
    ax2.scatter([39], [ds_all[39]], color=TEAL, edgecolor=BLACK, s=36, zorder=5)
    ax2.set_xlabel("Layer index $\\ell$ (DeepSeek-V4.1-Flash-1214)")
    ax2.set_ylabel("downstream_sens", color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL)
    ax2.set_xticks([0, 10, 20, 30, 39])
    ax2.set_yticks([-0.4, 0.0, 0.4, 0.8])
    ax2.set_ylim(-0.62, 0.98)
    ax2.grid(axis="y", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)

    ax2r = ax2.twinx()
    ax2r.plot(l_ed[:-1], kl_ed[:-1], color=ORANGE, marker="^", markersize=3.8, linewidth=1.2, linestyle="--", label="Live Rank-1 KL (nats)")
    ax2r.scatter([39], [kl_ed[-1]], color=ORANGE, marker="^", edgecolor=BLACK, s=46, zorder=6)
    ax2r.plot([l_ed[-2], 39], [kl_ed[-2], kl_ed[-1]], color=ORANGE, linewidth=0.8, linestyle=":")
    ax2r.set_ylabel("Live Rank-1 KL (nats)", color=ORANGE)
    ax2r.tick_params(axis="y", labelcolor=ORANGE)
    ax2r.set_yticks([0.0, 0.08, 0.16, 0.24])
    ax2r.set_ylim(0.0, 0.26)
    ax2r.spines["top"].set_visible(False)

    ax2.set_title("(b) Simpson inversion (marg. -0.20, partial +0.54)")
    ax2.annotate("L39 spike\n(+3.96$\\sigma$)", xy=(39, ds_all[39]), xytext=(28.5, 0.72), fontsize=6.2,
                 arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.7), ha="center")
    ax2r.text(13.5, 0.025, "KL excl. L39:\n$\\rho$ = -0.786", fontsize=6.1, color=ORANGE, ha="center")

    lines1, lbls1 = ax2.get_legend_handles_labels()
    lines2, lbls2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbls1 + lbls2, loc="upper left", frameon=False, fontsize=6.1)

    save_fig(fig, "fig4_sinkhorn_hc_inversion", "fig4.png")


def make_fig5_gauge_and_quant(gauge: dict[str, Any], mp: dict[str, Any]) -> None:
    """2-panel: (a) Gauge-leak rank inversions across 8 models; (b) 32-budget KKT vs Local-MSE KL delta."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.02, 1.25], "wspace": 0.30})

    # Panel (a): post_rmsnorm_ratio inversion rate (%) per model
    short_g = {
        "distilgpt2": "distilgpt2",
        "gpt2": "gpt2",
        "HuggingFaceTB/SmolLM2-360M": "SmolLM2-360M",
        "Qwen/Qwen3-Embedding-0.6B": "Qwen3-0.6B",
        "bert-base-uncased": "bert-base",
        "roberta-base": "roberta-base",
        "amazon/chronos-t5-small": "chronos-t5-s",
        "LiquidAI/LFM2.5-1.2B-Instruct": "LFM2.5-1.2B",
    }
    g_rows = []
    for rec in gauge["models"]:
        mid = rec["model_id"]
        bad = rec["layer2_rescale_fuzzer"]["formulas"]["post_rmsnorm_ratio"]
        inv = bad["rank_inversions"]
        tot = bad["comparable_pairs"]
        rho = bad["spearman_rho"]
        g_rows.append((short_g[mid], 100.0 * inv / tot, rho, inv, tot))
    g_rows.sort(key=lambda t: t[1], reverse=True)

    yg = np.arange(len(g_rows))
    pcts = [t[1] for t in g_rows]
    ax1.barh(yg, pcts, height=0.60, color=ORANGE, edgecolor=BLACK, linewidth=0.5, label="post_rmsnorm_ratio")
    ax1.axvline(0.0, color=TEAL, linewidth=2.0, label="Valid formulas (0.0%)")
    ax1.set_yticks(yg)
    ax1.set_yticklabels([t[0] for t in g_rows], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_xlim(0, 44)
    ax1.set_xlabel("Sub-branch pair rank inversions (%)")
    ax1.set_title("(a) Gauge leak inversions (744/744 hooks caught)")
    ax1.grid(axis="x", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for i, (_, pct, rho, _, _) in enumerate(g_rows):
        ax1.text(pct + 0.7, i, f"{pct:.1f}% ($\\rho$={rho:.2f})", va="center", fontsize=5.8, color=BLACK)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), frameon=False, fontsize=6.0, ncol=2, columnspacing=0.9)

    # Panel (b): 32 mixed-precision KL deltas (op6b_kkt_scalar vs local_out_mse_kkt)
    deltas_34_blk, deltas_34_br, deltas_234 = [], [], []
    for mv in mp["models"]:
        for rn, rv in mv["regimes"].items():
            for gran in ("block", "branch"):
                for bn, bv in rv[gran]["budgets"].items():
                    k1 = bv["methods"]["op6b_kkt_scalar"]["kl_vs_fp"]
                    k2 = bv["methods"]["local_out_mse_kkt"]["kl_vs_fp"]
                    d = 100.0 * (k1 / k2 - 1.0)
                    if "bits234" in bn:
                        deltas_234.append(d)
                    elif gran == "block":
                        deltas_34_blk.append(d)
                    else:
                        deltas_34_br.append(d)

    all_sorted = sorted(deltas_34_blk + deltas_34_br + deltas_234)
    colors_d = []
    tags = []
    for mv in mp["models"]:
        for rn, rv in mv["regimes"].items():
            for gran in ("block", "branch"):
                for bn, bv in rv[gran]["budgets"].items():
                    k1 = bv["methods"]["op6b_kkt_scalar"]["kl_vs_fp"]
                    k2 = bv["methods"]["local_out_mse_kkt"]["kl_vs_fp"]
                    d = 100.0 * (k1 / k2 - 1.0)
                    grp = "2/3/4b" if "bits234" in bn else ("3/4b blk" if gran == "block" else "3/4b br")
                    tags.append((d, grp))
    tags.sort(key=lambda t: t[0])
    cmap_g = {"2/3/4b": INDIGO, "3/4b blk": BLUE, "3/4b br": TEAL}
    xb = np.arange(len(tags))
    ax2.bar(xb, [t[0] for t in tags], width=0.78, color=[cmap_g[t[1]] for t in tags], edgecolor=BLACK, linewidth=0.35)
    ax2.axhline(0.0, color=BLACK, linewidth=0.75)
    ax2.axhline(-27.26, color=ORANGE, linewidth=1.0, linestyle="--")
    ax2.set_yticks([-60, -40, -20, 0, 10])
    ax2.set_ylim(-74, 10)
    ax2.set_xticks([0, 7, 15, 23, 31])
    ax2.set_xticklabels(["1", "8", "16", "24", "32"])
    ax2.set_xlabel("Mixed-precision budget rank (4 models, 32 budgets)")
    ax2.set_ylabel("KL change vs. Local-MSE (%)")
    ax2.set_title("(b) Quantization wins: 31/32 (-27.3% geom. mean)")
    ax2.grid(axis="y", linestyle=(0, (2, 2)), color=LIGHT_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(21.0, -30.5, "geom. mean -27.26%", fontsize=6.1, color=ORANGE, ha="center", va="top")
    ax2.text(26.0, -67.0, "LFM2.5 branch $\\rho$:\nRHT +0.80 vs -0.01\nRTN +0.90 vs +0.21", fontsize=5.8, color=BLACK, ha="center",
             bbox=dict(boxstyle="square,pad=0.25", facecolor=SOFT_BG, edgecolor=GRAY, linewidth=0.5))
    h_leg = [
        mpatches.Patch(facecolor=INDIGO, edgecolor=BLACK, lw=0.4, label="{2,3,4}b"),
        mpatches.Patch(facecolor=BLUE, edgecolor=BLACK, lw=0.4, label="{3,4}b block"),
        mpatches.Patch(facecolor=TEAL, edgecolor=BLACK, lw=0.4, label="{3,4}b branch"),
    ]
    ax2.legend(handles=h_leg, loc="lower center", bbox_to_anchor=(0.42, 0.03), frameon=False, fontsize=6.0)

    save_fig(fig, "fig5_gauge_and_quant", "fig5.png")


def write_macros(
    op6b: dict[str, Any],
    gauge: dict[str, Any],
    master: dict[str, Any],
    cs: dict[str, Any],
    mp: dict[str, Any],
    glm: dict[str, Any],
) -> None:
    syn = cs["synthesis"]
    fc = syn["fragility_concentration_scaling"]
    ah = syn["architecture_hierarchy_and_boundaries"]
    shc = syn["sinkhorn_hc_depth_inversion"]
    mpx = syn["mixed_precision_cross_reference"]
    wc = op6b["runtime_telemetry"]["run1"]["crucible_wallclock"]["aggregate_wallclock_sec"]
    ev_r1_loao = op6b["op6b_crucible"]["evaluations"]["loao_model_log_kl_rank1"]["tiers"]
    ev_r1_lofo = op6b["op6b_crucible"]["evaluations"]["lofo_family_log_kl_rank1"]["tiers"]
    ev_op_loao = op6b["op6b_crucible"]["evaluations"]["loao_model_log_kl_op6f"]["tiers"]
    ev_op_lofo = op6b["op6b_crucible"]["evaluations"]["lofo_family_log_kl_op6f"]["tiers"]
    ev_dr_loao = op6b["op6b_crucible"]["evaluations"]["loao_model_log_rel_drift_rank1"]["tiers"]
    gs = gauge["summary"]

    std6 = ah["standard_residual_hc1_6"]
    hc4_mean = fc["hc1_vs_hc4_concentration_comparison"]["hc4_frontier_2_mean_gini_exp_ds"]
    hc1_fr_mean = fc["hc1_vs_hc4_concentration_comparison"]["hc1_frontier_7_mean_gini_exp_ds"]
    gini_ratio = hc1_fr_mean / hc4_mean
    slope_ratio = shc["hc1_mean_abs_ds_slope"] / shc["hc4_mean_abs_ds_slope"]

    lines = [
        r"\newcommand{\PaperID}{deixiv:2026.0020}",
        r"\newcommand{\LeanVersion}{Lean~4.37.1}",
        r"\newcommand{\TotalLeanThms}{135}",
        r"\newcommand{\OpSixBThms}{35}",
        r"\newcommand{\GaugeThms}{80}",
        r"\newcommand{\FrontierThms}{20}",
        r"\newcommand{\FrontierAuditedThms}{12}",
        r"\newcommand{\ZeroAxiomVerdicts}{10}",
        f"\\newcommand{{\\OpSixBTierTwoLOAORho}}{{+{ev_r1_loao['Tier2_CalibSens2']['pooled_loao_spearman_rho']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierTwoLOFORho}}{{+{ev_r1_lofo['Tier2_CalibSens2']['pooled_loao_spearman_rho']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierTwoLOAORsq}}{{+{ev_r1_loao['Tier2_CalibSens2']['pooled_loao_r2']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierTwoOpSixFLOAORho}}{{+{ev_op_loao['Tier2_CalibSens2']['pooled_loao_spearman_rho']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierTwoOpSixFLOFORho}}{{+{ev_op_lofo['Tier2_CalibSens2']['pooled_loao_spearman_rho']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierTwoOpSixFLOAORsq}}{{+{ev_op_loao['Tier2_CalibSens2']['pooled_loao_r2']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierThreeDriftLOAORho}}{{+{ev_dr_loao['Tier3_FullUnified11']['pooled_loao_spearman_rho']:.4f}}}",
        f"\\newcommand{{\\OpSixBTierZeroSec}}{{{wc['tier0_weight_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBTierOneSec}}{{{wc['tier1_forward_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBTierTwoSec}}{{{wc['tier2_fisher_backward_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBCombinedSec}}{{{wc['tier1_plus_tier2_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBBruteRankOneSec}}{{{wc['bruteforce_rank1_edit_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBCombinedSpeedupVsSVD}}{{{wc['tier0_weight_sec']/wc['tier1_plus_tier2_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBCombinedSpeedupVsBrute}}{{{wc['bruteforce_rank1_edit_sec']/wc['tier1_plus_tier2_sec']:.2f}}}",
        f"\\newcommand{{\\OpSixBSpeedupVsSVD}}{{{wc['tier0_weight_sec']/wc['tier2_fisher_backward_sec']:.1f}}}",
        f"\\newcommand{{\\OpSixBSpeedupVsBrute}}{{{wc['aggregate_speedup_tier2_vs_bruteforce_rank1']:.2f}}}",
        f"\\newcommand{{\\GaugeHooksRejected}}{{{gs['layer3_miswired_hooks_rejected']}/{gs['layer3_miswired_hooks_tested']}}}",
        f"\\newcommand{{\\GaugeValidPassed}}{{{gs['layer2_valid_checks_passed']}/{gs['layer2_valid_checks_total']}}}",
        f"\\newcommand{{\\GaugeBrokenCaught}}{{{gs['layer2_broken_checks_rejected']}/{gs['layer2_broken_checks_total']}}}",
        f"\\newcommand{{\\TotalModels}}{{20}}",
        f"\\newcommand{{\\TotalEffLayers}}{{{syn['scale_spans']['all_20_models']['total_effective_layers']}}}",
        f"\\newcommand{{\\TotalPhysLayers}}{{{syn['scale_spans']['all_20_models']['total_physical_layers']}}}",
        f"\\newcommand{{\\FrontierLiveCount}}{{{master['master']['completed_live_count']}/{master['master']['requested_total_count']}}}",
        f"\\newcommand{{\\FrontierLiveLayers}}{{{syn['scale_spans']['frontier_9_models']['total_live_edit_layers']}}}",
        f"\\newcommand{{\\StdSixRankOneRho}}{{+{std6['mean_rank1_rho']:.3f}}}",
        f"\\newcommand{{\\StdSixOpSixFRho}}{{+{std6['mean_op6f_rho']:.3f}}}",
        f"\\newcommand{{\\StdSixAUROC}}{{{std6['mean_rank1_auroc']:.3f}}}",
        f"\\newcommand{{\\HCFourMeanGini}}{{{hc4_mean:.3f}}}",
        f"\\newcommand{{\\HCOneFrMeanGini}}{{{hc1_fr_mean:.3f}}}",
        f"\\newcommand{{\\GiniCompressionRatio}}{{{gini_ratio:.1f}}}",
        f"\\newcommand{{\\HCOneMeanSlope}}{{{shc['hc1_mean_abs_ds_slope']:.3f}}}",
        f"\\newcommand{{\\HCFourMeanSlope}}{{{shc['hc4_mean_abs_ds_slope']:.3f}}}",
        f"\\newcommand{{\\SlopeCompressionRatio}}{{{slope_ratio:.1f}}}",
        f"\\newcommand{{\\GiniDSSlope}}{{+{fc['all_20_gini_exp_ds_vs_log10_total']['ols_slope_per_decade']:.4f}}}",
        f"\\newcommand{{\\GiniDSPval}}{{{fc['all_20_gini_exp_ds_vs_log10_total']['pearson_perm_p']:.3f}}}",
        f"\\newcommand{{\\GiniKLSlope}}{{+{fc['all_20_gini_live_kl_r1_vs_log10_total']['ols_slope_per_decade']:.4f}}}",
        f"\\newcommand{{\\GiniKLPval}}{{{fc['all_20_gini_live_kl_r1_vs_log10_total']['pearson_perm_p']:.4f}}}",
        f"\\newcommand{{\\QuantWinsAll}}{{{mpx['comparisons_vs_local_out_mse_kkt']['op6b_kkt_scalar_all_32']['wins']}/{mpx['comparisons_vs_local_out_mse_kkt']['op6b_kkt_scalar_all_32']['total']}}}",
        f"\\newcommand{{\\QuantDeltaAll}}{{{mpx['comparisons_vs_local_out_mse_kkt']['op6b_kkt_scalar_all_32']['geom_mean_kl_delta_pct']:.2f}\\%}}",
        f"\\newcommand{{\\QuantWinsThreeFour}}{{{mpx['comparisons_vs_local_out_mse_kkt']['op6b_kkt_scalar_bits34_24']['wins']}/{mpx['comparisons_vs_local_out_mse_kkt']['op6b_kkt_scalar_bits34_24']['total']}}}",
        f"\\newcommand{{\\QuantDeltaThreeFour}}{{{mpx['comparisons_vs_local_out_mse_kkt']['op6b_kkt_scalar_bits34_24']['geom_mean_kl_delta_pct']:.2f}\\%}}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_and_citation(
    op6b: dict[str, Any],
    gauge: dict[str, Any],
    master: dict[str, Any],
    cs: dict[str, Any],
    mp: dict[str, Any],
    glm: dict[str, Any],
) -> None:
    syn = cs["synthesis"]
    mpx = syn["mixed_precision_cross_reference"]
    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0020",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png", "fig5.png"],
        "handle": "@parcadei",
        "id": "2026.0020",
        "lean_custom_axiom_count": 0,
        "lean_sorry_count": 0,
        "lean_theorem_count": 135,
        "lean_toolchain": "4.37.1",
        "license": "MIT",
        "metrics": {
            "total_models": 20,
            "total_effective_layers": syn["scale_spans"]["all_20_models"]["total_effective_layers"],
            "causal_param_span_factor": round(syn["scale_spans"]["causal_lm_82m_to_1_1t"]["param_factor"], 1),
            "full_param_span_factor": round(syn["scale_spans"]["all_20_models"]["param_factor"], 1),
            "op6b_tier2_loao_rank1_rho": 0.5451,
            "op6b_tier2_loao_op6f_rho": 0.6055,
            "op6b_tier1_plus_tier2_sec_run1": 3.5891,
            "op6b_combined_speedup_vs_svd_run1": 26.78,
            "op6b_combined_speedup_vs_rank1_probe_run1": 3.93,
            "op6b_tier2_fisher_stage_sec_run1": 1.1414,
            "op6b_fisher_stage_speedup_vs_svd_run1": 84.2,
            "gauge_miswired_hooks_rejected": "744/744",
            "gauge_valid_passed": "40/40",
            "gauge_broken_caught": "32/32",
            "gauge_zero_axiom_verdicts": 10,
            "frontier_live_completed": "9/10",
            "frontier_sampled_layers_per_model": 14,
            "frontier_sampled_top1_exact_hits": "6/9",
            "std6_mean_rank1_rho": round(syn["architecture_hierarchy_and_boundaries"]["standard_residual_hc1_6"]["mean_rank1_rho"], 3),
            "std6_mean_auroc": round(syn["architecture_hierarchy_and_boundaries"]["standard_residual_hc1_6"]["mean_rank1_auroc"], 3),
            "hc4_slope_compression": 14.5,
            "hc4_gini_compression": 3.5,
            "deepseek_v4_1_marginal_vs_partial_rho": "-0.1956 -> +0.5384",
            "mixed_precision_wins_34b": "23/24 (-17.77% KL)",
            "mixed_precision_wins_all": "31/32 (-27.26% KL)",
        },
        "source_receipts_canonical_sha256": {
            "op6b_activation_fragility": op6b["canonical_sha256"],
            "gauge_unit_verifier": gauge["canonical_sha256"],
            "frontier_live_h200_master": master["canonical_sha256"],
            "cross_scale_synthesis": cs["canonical_sha256"],
            "glm_5_3_flash_status": glm["canonical_sha256"],
            "mixed_precision_cross_validation": mp["upstream_canonical_sha256"],
        },
        "data_snapshot_sha256": {
            p.name: sha256_file(p) for p in sorted(DATA_DIR.glob("*.json"))
        },
        "short_title": "Frontier Fragility Atlas & Gauge Verifier",
        "tags": [
            "mechanistic-interpretability",
            "fisher-information",
            "lean4",
            "gauge-invariance",
            "hyper-connections",
            "mixed-precision-quantization",
            "trillion-parameter-models",
        ],
        "title": "One-Pass Activation-Coupled Fragility, the Formal Gauge-Unit Verifier, and the 20B to 1.1T Frontier Atlas",
        "volume": 2,
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bib = """@article{dei2026_0020_frontier_fragility,
  author       = {dei},
  title        = {One-Pass Activation-Coupled Fragility, the Formal Gauge-Unit Verifier, and the 20B to 1.1T Frontier Atlas},
  howpublished = {deixiv:2026.0020},
  year         = {2026},
  note         = {Volume II Flagship Monograph; Lean 4.37.1, 135 theorems, 20 models (3.4M--1.1T)}
}
"""
    (DEIXIV_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    op6b = load_json("op6b_receipt.json")
    gauge = load_json("gauge_receipt.json")
    master = load_json("frontier_master_receipt.json")
    cs = load_json("cross_scale_receipt.json")
    mp = load_json("mixed_precision_receipt.json")
    glm = load_json("glm_status_receipt.json")
    ds_compact = load_json("deepseek_v4_1_compact.json")

    make_fig1_pipeline(op6b, gauge, cs)
    make_fig2_op6b(op6b)
    make_fig3_frontier_atlas(cs)
    make_fig4_sinkhorn_hc(cs, ds_compact)
    make_fig5_gauge_and_quant(gauge, mp)
    write_macros(op6b, gauge, master, cs, mp, glm)
    write_metadata_and_citation(op6b, gauge, master, cs, mp, glm)
    print("Generated 5 vector PDFs, 5 PNGs, generated_macros.tex, metadata.json, and citation.bib.")


if __name__ == "__main__":
    main()

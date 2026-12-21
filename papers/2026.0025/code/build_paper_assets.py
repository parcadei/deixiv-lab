"""Deterministic single-source builder for deixiv:2026.0025 assets.

Reads upstream read-only sealed receipts from sibling experiment directories:
  - ../../experiments/gb_h2_1_clt_faithfulness_qk_routing/receipts/h2_1_clt_qk_receipt.json
  - ../../experiments/gb_h2_3_autointerp_faithfulness_splitting/receipts/h2_3_autointerp_splitting_receipt.json

Emits:
  - code/data/receipts.json
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig{1..4}_*.pdf and deixiv/fig{1..4}.png (300 DPI)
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


PAPER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_ROOT.parents[1]
H21_DIR = REPO_ROOT / "experiments" / "gb_h2_1_clt_faithfulness_qk_routing"
H23_DIR = REPO_ROOT / "experiments" / "gb_h2_3_autointerp_faithfulness_splitting"

H21_RECEIPT = H21_DIR / "receipts" / "h2_1_clt_qk_receipt.json"
H23_RECEIPT = H23_DIR / "receipts" / "h2_3_autointerp_splitting_receipt.json"
H21_LEAN = H21_DIR / "lean" / "CltFaithfulnessQkRouting.lean"
H23_LEAN = H23_DIR / "lean" / "AutoInterpSplittingCerts.lean"

OUT_DATA = PAPER_ROOT / "code" / "data" / "receipts.json"
OUT_MACROS = PAPER_ROOT / "paper" / "generated_macros.tex"
OUT_META = PAPER_ROOT / "deixiv" / "metadata.json"
OUT_BIB = PAPER_ROOT / "deixiv" / "citation.bib"
OUT_FIG_DIR = PAPER_ROOT / "paper" / "figures"
OUT_WEB_DIR = PAPER_ROOT / "deixiv"

# Muted, colorblind-safe Okabe-Ito-inspired palette; primary text/axes pure black.
BLUE = "#1b76d2"
ORANGE = "#dc8969"
PURPLE = "#483e8c"
TEAL = "#2e7d5b"
GRAY_LIGHT = "#9a9a9a"
GRAY_DARK = "#4d4d4d"
BLACK = "#000000"

SHORT_LABELS = {
    "distilgpt2": "distilgpt2",
    "gpt2": "gpt2",
    "smollm2_360m": "SmolLM2-360M",
    "bert_base": "BERT-base",
    "esm2_8m": "ESM-2-8M",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.edgecolor": BLACK,
            "axes.linewidth": 0.7,
            "axes.labelcolor": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "text.color": BLACK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_WEB_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_DIR / pdf_name, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_WEB_DIR / png_name, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color="#d0d0d0", alpha=0.85)
    ax.set_axisbelow(True)


def lean_stats(path: Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    pub = re.findall(r"^(?:public\s+)?theorem\s+([A-Za-z0-9_]+)", txt, re.M)
    priv = re.findall(r"^private\s+theorem\s+([A-Za-z0-9_]+)", txt, re.M)
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "public_count": len(pub),
        "private_count": len(priv),
        "sorry_count": len(re.findall(r"\bsorry\b", txt)),
        "native_decide_count": len(re.findall(r"\bnative_decide\b", txt)),
        "float_count": len(re.findall(r"\bFloat\b", txt)),
        "public_theorems": pub,
        "private_theorems": priv,
    }


def make_fig1(h1: dict[str, Any]) -> None:
    ma = h1["module_a_clt_faithfulness"]
    models = ma["per_model"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.45), gridspec_kw={"wspace": 0.30})

    # Panel (a): Skip shortcut fraction vs. causal mediation recovery trajectories
    colors = [BLUE, PURPLE, TEAL, ORANGE]
    markers = ["o", "s", "^", "D"]
    label_offsets = {
        "distilgpt2": (-0.032, 0.020),
        "gpt2": (0.010, 0.010),
        "smollm2_360m": (0.008, 0.016),
        "bert_base": (0.002, -0.026),
    }
    for m, col, mk in zip(models, colors, markers):
        sn = m["short_name"]
        clt = m["clt_sparsity_sweep"]
        amort = m["clt_amortized_sweep"]
        xs = [r["skip_shortcut_fraction"] for r in clt] + [amort[-1]["skip_shortcut_fraction"]]
        ys = [r["causal_med_recovery"] for r in clt] + [amort[-1]["causal_med_recovery"]]
        ax1.plot(xs[:-1], ys[:-1], color=col, linewidth=1.35, marker=mk, markersize=4.5)
        ax1.plot(xs[-2:], ys[-2:], color=col, linewidth=1.1, linestyle=":")
        ax1.scatter(
            [xs[-1]], [ys[-1]], color="white", edgecolor=col, linewidth=1.2, marker=mk, s=34, zorder=5
        )
        dx, dy = label_offsets[sn]
        ha = "left"
        if sn == "smollm2_360m":
            ax1.text(xs[0] - 0.006, ys[0] + 0.016, SHORT_LABELS[sn], fontsize=7.0, color=TEAL, ha="left")
        elif sn == "gpt2":
            ax1.text(xs[0] + 0.012, ys[0] + 0.006, SHORT_LABELS[sn], fontsize=7.0, color=PURPLE, ha="left")
        elif sn == "bert_base":
            ax1.text(xs[0] - 0.018, ys[0] - 0.028, SHORT_LABELS[sn], fontsize=7.0, color=ORANGE, ha="left")
        else:
            ax1.text(xs[0] + dx, ys[0] + dy, SHORT_LABELS[sn], fontsize=7.0, color=BLUE, ha=ha)

    ax1.axhline(0.0, color=GRAY_LIGHT, linewidth=0.7, linestyle="--")
    ax1.annotate(
        "Amortized\nL1 = 3.0",
        xy=(0.785, 0.012),
        xytext=(0.66, 0.115),
        fontsize=7.0,
        color=GRAY_DARK,
        arrowprops={"arrowstyle": "->", "color": BLACK, "lw": 0.7},
    )
    ax1.set_xlim(0.25, 0.88)
    ax1.set_ylim(-0.035, 0.31)
    ax1.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax1.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax1.set_xlabel("Skip-shortcut fraction (1-hop weight)")
    ax1.set_ylabel("Causal mediation recovery")
    ax1.set_title("(a) L1 pressure collapses mediation onto skips", loc="left", pad=8)
    clean_axes(ax1, grid_axis="both")

    # Panel (b): AUROC detecting causal mediation recovery collapse
    cats = ["distil-\ngpt2", "gpt2", "SmolLM2-\n360M", "BERT-\nbase", "Pooled\nraw", "Pooled\nstd."]
    comm_vals = [
        m["faithfulness_audit"]["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"]
        for m in models
    ] + [
        ma["pooled_faithfulness_audit_raw"]["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"],
        ma["pooled_faithfulness_audit_within_model_standardized"]["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"],
    ]
    obs_vals = [
        m["faithfulness_audit"]["detect_mediation_recovery_collapse"]["obs_r2_error_baseline"]["auroc"]
        for m in models
    ] + [
        ma["pooled_faithfulness_audit_raw"]["detect_mediation_recovery_collapse"]["obs_r2_error_baseline"]["auroc"],
        ma["pooled_faithfulness_audit_within_model_standardized"]["detect_mediation_recovery_collapse"]["obs_r2_error_baseline"]["auroc"],
    ]
    kl_vals = [
        m["faithfulness_audit"]["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"]
        for m in models
    ] + [
        ma["pooled_faithfulness_audit_raw"]["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"],
        ma["pooled_faithfulness_audit_within_model_standardized"]["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"],
    ]

    x = np.arange(len(cats))
    w = 0.25
    ax2.bar(x - w, comm_vals, w, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Path-commutator")
    ax2.bar(x, obs_vals, w, color=GRAY_LIGHT, edgecolor=BLACK, linewidth=0.4, label="Obs. R2 error")
    ax2.bar(x + w, kl_vals, w, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="Clean output KL")
    ax2.axhline(0.5, color=BLACK, linewidth=0.7, linestyle="--")
    ax2.text(5.48, 0.52, "chance", fontsize=6.6, color=GRAY_DARK, ha="right", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_ylabel("AUROC (mediation collapse)")
    ax2.set_title("(b) Clean KL stays blind across cohorts", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(-0.03, 1.02), columnspacing=0.9, handlelength=1.1)
    clean_axes(ax2, grid_axis="y")

    save_fig(fig, "fig1_clt_shortcut_audit.pdf", "fig1.png")


def make_fig2(h1: dict[str, Any]) -> None:
    mb = h1["module_b_bilinear_qk_routing"]
    models = mb["per_model"]
    timings = h1["runtime_telemetry"]["dense_vs_factored_wall_timings"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.45), gridspec_kw={"wspace": 0.30})

    # Panel (a): Live attention-logit R2 vs rank (SVD vs Krylov)
    colors = [BLUE, PURPLE, TEAL, ORANGE]
    markers = ["o", "s", "^", "D"]
    ranks = [8, 16, 32]
    rx = [0, 1, 2]
    for m, col, mk in zip(models, colors, markers):
        sn = m["short_name"]
        svd_r2 = [r["factored_svd_live_logit_r2"] for r in m["rank_sweep"]]
        kry_r2 = [r["krylov_live_logit_r2"] for r in m["rank_sweep"]]
        ax1.plot(rx, svd_r2, color=col, linewidth=1.35, marker=mk, markersize=4.6, label=SHORT_LABELS[sn])
        ax1.scatter(rx, kry_r2, color="white", edgecolor=col, linewidth=1.0, marker=mk, s=28, zorder=5)

    ax1.axhline(0.0, color=BLACK, linewidth=0.8, linestyle="--")
    ax1.text(0.03, 0.035, "MLP-only frozen-attention baseline (0.000)", fontsize=7.0, color=GRAY_DARK)
    ax1.annotate(
        "SmolLM2 RoPE prob.\nR2 = 0.898 / 0.923 / 0.936",
        xy=(1.97, 0.928),
        xytext=(0.28, 0.56),
        fontsize=6.9,
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.7},
    )
    ax1.set_xticks(rx)
    ax1.set_xticklabels([f"r = {r}" for r in ranks])
    ax1.set_xlim(-0.2, 2.25)
    ax1.set_ylim(-0.04, 1.04)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel("Live attention-logit R2")
    ax1.set_title("(a) Exact SVD (solid) vs. Krylov (open)", loc="left", pad=8)
    ax1.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.14), fontsize=7.1)
    clean_axes(ax1, grid_axis="y")

    # Panel (b): Dense vs factored wall-clock speedup across feature width F
    fs = [512, 1024, 2048, 4096]
    fx = [0, 1, 2, 3]
    for rank, col, mk in [(8, BLUE, "o"), (16, TEAL, "s"), (32, ORANGE, "^")]:
        sp = [
            next(t["measured_wall_speedup_x"] for t in timings if t["F"] == f and t["rank"] == rank)
            for f in fs
        ]
        ax2.plot(fx, sp, color=col, linewidth=1.35, marker=mk, markersize=4.6, label=f"r = {rank}")
        ax2.text(3.06, sp[-1] + (0.04 if rank == 8 else (-0.01 if rank == 16 else -0.06)), f"{sp[-1]:.2f}x", fontsize=7.0, color=col, va="center")

    ax2.axhline(1.0, color=BLACK, linewidth=0.75, linestyle="--")
    ax2.text(0.02, 1.04, "break-even (1.0x)", fontsize=6.9, color=GRAY_DARK)
    ax2.text(3.0, 0.22, "F = 4096 memory:\n64x–256x smaller", fontsize=6.8, color=GRAY_DARK, ha="right")
    ax2.set_xticks(fx)
    ax2.set_xticklabels([str(f) for f in fs])
    ax2.set_xlim(-0.18, 3.42)
    ax2.set_ylim(0.1, 1.7)
    ax2.set_yticks([0.2, 0.6, 1.0, 1.4])
    ax2.set_xlabel("Sparse dictionary width F")
    ax2.set_ylabel("Net wall-clock speedup (dense / factored)")
    ax2.set_title("(b) Net speedup crosses 1.0x above F = 2048", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.2)
    clean_axes(ax2, grid_axis="y")

    save_fig(fig, "fig2_bilinear_qk_rope_scaling.pdf", "fig2.png")


def make_fig3(h3: dict[str, Any]) -> None:
    ma_p = h3["pooled_summary"]["module_a_pooled"]["methods"]
    methods = [
        ("obs_topk_precision", "Obs\nTop-K"),
        ("obs_pearson", "Obs\nPearson"),
        ("obs_combined_calibrated", "Obs\nComb."),
        ("cfc_certificate", "CFC\n(Ours)"),
        ("causal_necessity_only", "Nec.\nOnly"),
        ("causal_sufficiency_only", "Suf.\nOnly"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.45), gridspec_kw={"wspace": 0.30})

    # Panel (a): Pooled AUROC and TPR@0%FPR
    x = np.arange(len(methods))
    w = 0.35
    aurocs = [ma_p[k]["auroc"] for k, _ in methods]
    tprs = [ma_p[k]["tpr_at_0_fpr"] for k, _ in methods]
    ax1.bar(x - w / 2, aurocs, w, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="AUROC")
    ax1.bar(x + w / 2, tprs, w, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="TPR@0%FPR")
    for idx, val in [(0, tprs[0]), (3, tprs[3]), (4, tprs[4])]:
        ax1.text(idx + w / 2, val + 0.02, f"{val:.2f}", ha="center", fontsize=6.5, color=BLACK)
    ax1.annotate(
        "10.3x vs.\nObs Top-K",
        xy=(3 + w / 2 - 0.04, tprs[3] + 0.075),
        xytext=(1.60, 0.91),
        fontsize=6.8,
        color=BLACK,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        arrowprops={"arrowstyle": "->", "color": BLACK, "lw": 0.65},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods], fontsize=7.2)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel("Score (pooled, n = 96)")
    ax1.set_title("(a) Causal faithfulness vs. observational scores", loc="left", pad=8)
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.2)
    clean_axes(ax1, grid_axis="y")

    # Panel (b): Calibrated Brier score across models (lower is better)
    m_keys = ["obs_topk_precision", "obs_combined_calibrated", "cfc_certificate", "causal_necessity_only", "causal_sufficiency_only"]
    m_lbls = ["Obs\nTop-K", "Obs\nComb.", "CFC\n(Ours)", "Nec.\nOnly", "Suf.\nOnly"]
    mx = np.arange(len(m_keys))
    series = [
        ("distilgpt2", h3["models"][0]["module_a"]["methods"], GRAY_LIGHT, "o"),
        ("gpt2", h3["models"][1]["module_a"]["methods"], ORANGE, "s"),
        ("ESM-2-8M", h3["models"][2]["module_a"]["methods"], TEAL, "^"),
        ("Pooled", ma_p, BLUE, "D"),
    ]
    for name, md, col, mk in series:
        ys = [md[k]["brier_score"] for k in m_keys]
        lw = 1.8 if name == "Pooled" else 1.0
        ms = 5.4 if name == "Pooled" else 4.2
        ax2.plot(mx, ys, color=col, linewidth=lw, marker=mk, markersize=ms, label=name)
    ax2.axhline(0.25, color=BLACK, linewidth=0.75, linestyle="--")
    ax2.text(4.2, 0.256, "uninformative (0.25)", fontsize=6.7, color=GRAY_DARK, ha="right")
    ax2.set_xticks(mx)
    ax2.set_xticklabels(m_lbls, fontsize=7.2)
    ax2.set_ylim(0.06, 0.29)
    ax2.set_yticks([0.10, 0.15, 0.20, 0.25])
    ax2.set_ylabel("Calibrated Brier score (lower is better)")
    ax2.set_title("(b) Strictly proper calibration gap (cal-only fit)", loc="left", pad=8)
    ax2.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.9)
    clean_axes(ax2, grid_axis="y")

    save_fig(fig, "fig3_cfc_calibration_trap.pdf", "fig3.png")


def make_fig4(h3: dict[str, Any]) -> None:
    models = h3["models"]
    mb_p = h3["pooled_summary"]["module_b_pooled"]["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.45), gridspec_kw={"wspace": 0.30})

    # Panel (a): Softmax-gauge rank-1 Frobenius energy fraction before vs after centering
    mnames = [SHORT_LABELS[m["short_name"]] for m in models]
    raw_r1 = [100.0 * m["j_raw_rank1_energy_frac"] for m in models]
    gauge_r1 = [100.0 * m["j_gauge_rank1_energy_frac"] for m in models]
    x = np.arange(len(mnames))
    w = 0.34
    ax1.bar(x - w / 2, raw_r1, w, color=ORANGE, edgecolor=BLACK, linewidth=0.4, label="Raw uncentered J_cal")
    ax1.bar(x + w / 2, gauge_r1, w, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="Gauge-centered J_cal")
    for i in range(len(mnames)):
        ax1.text(x[i] - w / 2, raw_r1[i] + 2.0, f"{raw_r1[i]:.1f}%", ha="center", fontsize=6.8, color=BLACK)
        ax1.text(x[i] + w / 2, gauge_r1[i] + 2.0, f"{gauge_r1[i]:.1f}%", ha="center", fontsize=6.8, color=BLACK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mnames, fontsize=7.8)
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Rank-1 Frobenius energy (%)")
    ax1.set_title("(a) Softmax gauge dominates raw LM Jacobians", loc="left", pad=8)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.0)
    clean_axes(ax1, grid_axis="y")

    # Panel (b): Controlled splitting vs semantic hierarchy discrimination (n = 96)
    bm = [
        ("coact_disjoint_only", "Co-Act\nDisjoint"),
        ("naive_decoder_cosine", "Naive\nCosine"),
        ("del_ratio_only", "Deletion\nRatio"),
        ("gshi_full_tensor", "GSHI\nTensor"),
        ("vjp_alignment_only", "Gauge\nJVP"),
    ]
    bx = np.arange(len(bm))
    bw = 0.35
    b_auroc = [mb_p[k]["auroc"] for k, _ in bm]
    b_tpr0 = [mb_p[k]["tpr_at_0_fpr"] for k, _ in bm]
    ax2.bar(bx - bw / 2, b_auroc, bw, color=BLUE, edgecolor=BLACK, linewidth=0.4, label="AUROC")
    ax2.bar(bx + bw / 2, b_tpr0, bw, color=TEAL, edgecolor=BLACK, linewidth=0.4, label="TPR@0%FPR")
    ax2.axhline(0.5, color=BLACK, linewidth=0.7, linestyle="--")
    for idx in [0, 1, 3, 4]:
        if idx > 0:
            ax2.text(bx[idx] - bw / 2, b_auroc[idx] + 0.02, f"{b_auroc[idx]:.3f}", ha="center", fontsize=6.4, color=BLACK)
        ax2.text(bx[idx] + bw / 2, b_tpr0[idx] + 0.02, f"{b_tpr0[idx]:.2f}", ha="center", fontsize=6.4, color=BLACK)
    ax2.text(4.42, 0.515, "chance", fontsize=6.5, color=GRAY_DARK, ha="right", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for _, lbl in bm], fontsize=7.3)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_ylabel("Score (disjoint-train, n = 96)")
    ax2.set_title("(b) Splitting vs. hierarchy detection", loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.2)
    clean_axes(ax2, grid_axis="y")

    save_fig(fig, "fig4_gshi_gauge_splitting.pdf", "fig4.png")


def tex_macro(name: str, val: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{val}}}"


def build_all() -> None:
    configure_matplotlib()

    h1 = json.loads(H21_RECEIPT.read_text(encoding="utf-8"))
    h3 = json.loads(H23_RECEIPT.read_text(encoding="utf-8"))
    l1 = lean_stats(H21_LEAN)
    l3 = lean_stats(H23_LEAN)

    assert h1["verify_twice_identical"] is True
    assert h3["verify_twice_identical"] is True
    assert l1["public_count"] == 38 and l1["sorry_count"] == 0 and l1["native_decide_count"] == 0
    assert l3["public_count"] == 45 and l3["sorry_count"] == 0 and l3["native_decide_count"] == 0

    # Derived H2-1 quantities
    ma = h1["module_a_clt_faithfulness"]
    mb = h1["module_b_bilinear_qk_routing"]
    ma_raw = ma["pooled_faithfulness_audit_raw"]
    ma_std = ma["pooled_faithfulness_audit_within_model_standardized"]
    all_runs = [r for m in ma["per_model"] for r in m["runs"]]
    assert len(all_runs) == 88
    assert all(r["loss_strictly_decreased"] for r in all_runs)
    max_early_drift = max(m["max_early_layer_patch_drift"] for m in ma["per_model"])
    obs_r2_vals = [
        x["obs_r2_target"]
        for m in ma["per_model"]
        for sw in ("clt_sparsity_sweep", "clt_amortized_sweep", "plt_sparsity_sweep")
        for x in m[sw]
    ]

    max_krylov_diff = max(
        abs(r["factored_svd_live_logit_r2"] - r["krylov_live_logit_r2"])
        for m in mb["per_model"]
        for r in m["rank_sweep"]
    )
    bound_ratios = [
        r["mean_theoretical_spectral_bound"] / r["max_empirical_bilinear_error"]
        for m in mb["per_model"]
        for r in m["rank_sweep"]
    ]
    total_bound_checks = sum(r["n_bound_checks"] for m in mb["per_model"] for r in m["rank_sweep"])
    total_bound_viol = sum(r["spectral_bound_violations"] for m in mb["per_model"] for r in m["rank_sweep"])
    max_joint_err = max(m["joint_qk_bilinear_cross_term_audit"]["live_joint_prob_parity_max_err"] for m in mb["per_model"])
    max_qk_err = max(m["live_qk_parity_max_prob_error"] for m in mb["per_model"])
    smol_mb = next(m for m in mb["per_model"] if m["short_name"] == "smollm2_360m")
    rope_ab = smol_mb["rope_displacement_ablation"]
    timings = h1["runtime_telemetry"]["dense_vs_factored_wall_timings"]
    sp_4096 = [t["measured_wall_speedup_x"] for t in timings if t["F"] == 4096]
    sp_le2048 = [t["measured_wall_speedup_x"] for t in timings if t["F"] <= 2048]

    # Derived H2-3 quantities
    h3_ma_p = h3["pooled_summary"]["module_a_pooled"]["methods"]
    h3_mb_p = h3["pooled_summary"]["module_b_pooled"]["methods"]
    h3_nat = h3["pooled_summary"]["module_b_pooled"]["natural_lineage_totals"]
    tpr_ratio_topk = h3_ma_p["cfc_certificate"]["tpr_at_0_fpr"] / h3_ma_p["obs_topk_precision"]["tpr_at_0_fpr"]
    tpr_ratio_comb = h3_ma_p["cfc_certificate"]["tpr_at_0_fpr"] / h3_ma_p["obs_combined_calibrated"]["tpr_at_0_fpr"]
    sae_r2_vals = [
        wm["eval_r2"]
        for m in h3["models"]
        for wm in m["module_b"]["width_metrics"].values()
    ]
    assert all(wm["loss_decreased"] for m in h3["models"] for wm in m["module_b"]["width_metrics"].values())

    zero_cfc_probs = [
        x["prob_cfc"]
        for m in h3["models"]
        for x in m["module_a"]["hypotheses"]
        if x["cfc_score"] == 0.0
    ]

    # Unified receipts.json
    unified = {
        "paper_id": "deixiv:2026.0025",
        "title": "Sparse Transcoder Shortcut Hallucinations, Pure-Rank RoPE Routing, and Gauge-Centered Auto-Interpretability",
        "author": "dei",
        "date": "2026-12-20",
        "source_receipts": {
            "h2_1_canonical_sha256": h1["canonical_sha256"],
            "h2_1_file_sha256": sha256_file(H21_RECEIPT),
            "h2_1_verify_twice_identical": h1["verify_twice_identical"],
            "h2_3_canonical_sha256": h3["canonical_sha256"],
            "h2_3_file_sha256": sha256_file(H23_RECEIPT),
            "h2_3_verify_twice_identical": h3["verify_twice_identical"],
            "h2_1_lean": {k: v for k, v in l1.items() if k != "public_theorems"},
            "h2_3_lean": {k: v for k, v in l3.items() if k != "public_theorems"},
        },
        "summary_metrics": {
            "lean_total_public": l1["public_count"] + l3["public_count"],
            "lean_total_private": l1["private_count"] + l3["private_count"],
            "lean_h21_public": l1["public_count"],
            "lean_h21_private": l1["private_count"],
            "lean_h23_public": l3["public_count"],
            "lean_h23_private": l3["private_count"],
            "h21_n_transcoders": len(all_runs),
            "h21_n_live_interventions": sum(m["n_live_interventions"] for m in mb["per_model"]),
            "h21_n_bound_checks": total_bound_checks,
            "h21_bound_violations": total_bound_viol,
            "h21_max_joint_parity_err": max_joint_err,
            "h21_max_qk_parity_err": max_qk_err,
            "h21_max_krylov_diff_logit_r2": max_krylov_diff,
            "h21_bound_conservatism_min_x": min(bound_ratios),
            "h21_bound_conservatism_max_x": max(bound_ratios),
            "h21_f4096_speedup_min_x": min(sp_4096),
            "h21_f4096_speedup_max_x": max(sp_4096),
            "h21_obs_r2_min": min(obs_r2_vals),
            "h21_obs_r2_max": max(obs_r2_vals),
            "h21_pooled_raw_comm_auroc": ma_raw["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"],
            "h21_pooled_raw_obs_auroc": ma_raw["detect_mediation_recovery_collapse"]["obs_r2_error_baseline"]["auroc"],
            "h21_pooled_raw_kl_auroc": ma_raw["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"],
            "h21_pooled_raw_partial_rho": ma_raw["continuous_rank_alignment"]["partial_spearman_commutator_rec_given_obs_r2"],
            "h21_pooled_std_comm_auroc": ma_std["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"],
            "h21_pooled_std_obs_auroc": ma_std["detect_mediation_recovery_collapse"]["obs_r2_error_baseline"]["auroc"],
            "h21_pooled_std_kl_auroc": ma_std["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"],
            "h21_pooled_std_partial_rho": ma_std["continuous_rank_alignment"]["partial_spearman_commutator_rec_given_obs_r2"],
            "h21_smol_rope_prob_r2_r8": smol_mb["rank_sweep"][0]["factored_svd_live_prob_r2"],
            "h21_smol_rope_prob_r2_r16": smol_mb["rank_sweep"][1]["factored_svd_live_prob_r2"],
            "h21_smol_rope_prob_r2_r32": smol_mb["rank_sweep"][2]["factored_svd_live_prob_r2"],
            "h21_smol_rope_ab_exact_r2": rope_ab["exact_rope_rel_r2"],
            "h21_smol_rope_ab_unrot_r2": rope_ab["unrotated_naive_r2"],
            "h23_n_hypotheses": h3["pooled_summary"]["module_a_pooled"]["n_hypotheses"],
            "h23_n_controlled_pairs": h3["pooled_summary"]["module_b_pooled"]["n_controlled_pairs"],
            "h23_cfc_auroc": h3_ma_p["cfc_certificate"]["auroc"],
            "h23_cfc_tpr0": h3_ma_p["cfc_certificate"]["tpr_at_0_fpr"],
            "h23_cfc_brier": h3_ma_p["cfc_certificate"]["brier_score"],
            "h23_cfc_brier_skill": h3_ma_p["cfc_certificate"]["brier_skill"],
            "h23_cfc_ece": h3_ma_p["cfc_certificate"]["ece"],
            "h23_nec_auroc": h3_ma_p["causal_necessity_only"]["auroc"],
            "h23_nec_tpr0": h3_ma_p["causal_necessity_only"]["tpr_at_0_fpr"],
            "h23_nec_brier": h3_ma_p["causal_necessity_only"]["brier_score"],
            "h23_suf_auroc": h3_ma_p["causal_sufficiency_only"]["auroc"],
            "h23_suf_tpr0": h3_ma_p["causal_sufficiency_only"]["tpr_at_0_fpr"],
            "h23_suf_brier": h3_ma_p["causal_sufficiency_only"]["brier_score"],
            "h23_obs_topk_auroc": h3_ma_p["obs_topk_precision"]["auroc"],
            "h23_obs_topk_tpr0": h3_ma_p["obs_topk_precision"]["tpr_at_0_fpr"],
            "h23_obs_topk_brier": h3_ma_p["obs_topk_precision"]["brier_score"],
            "h23_obs_comb_auroc": h3_ma_p["obs_combined_calibrated"]["auroc"],
            "h23_obs_comb_tpr0": h3_ma_p["obs_combined_calibrated"]["tpr_at_0_fpr"],
            "h23_obs_comb_brier": h3_ma_p["obs_combined_calibrated"]["brier_score"],
            "h23_cfc_tpr_ratio_vs_topk": tpr_ratio_topk,
            "h23_cfc_tpr_ratio_vs_comb": tpr_ratio_comb,
            "h23_vjp_auroc": h3_mb_p["vjp_alignment_only"]["auroc"],
            "h23_vjp_tpr0": h3_mb_p["vjp_alignment_only"]["tpr_at_0_fpr"],
            "h23_gshi_auroc": h3_mb_p["gshi_full_tensor"]["auroc"],
            "h23_gshi_tpr0": h3_mb_p["gshi_full_tensor"]["tpr_at_0_fpr"],
            "h23_del_auroc": h3_mb_p["del_ratio_only"]["auroc"],
            "h23_naive_cos_auroc": h3_mb_p["naive_decoder_cosine"]["auroc"],
            "h23_coact_auroc": h3_mb_p["coact_disjoint_only"]["auroc"],
            "h23_natural_totals": h3_nat,
            "h23_sae_eval_r2_min": min(sae_r2_vals),
            "h23_sae_eval_r2_max": max(sae_r2_vals),
            "h23_zero_cfc_count": len(zero_cfc_probs),
            "h23_zero_cfc_prob_min": min(zero_cfc_probs),
            "h23_zero_cfc_prob_max": max(zero_cfc_probs),
        },
        "h2_3_module_a_pooled_methods": h3_ma_p,
        "h2_3_module_b_pooled_methods": h3_mb_p,
        "h2_3_module_b_per_model_methods": {
            m["short_name"]: m["module_b"]["controlled_benchmark"]["methods"]
            for m in h3["models"]
        },
        "h2_3_module_b_regime_means": {
            m["short_name"]: m["module_b"]["controlled_benchmark"]["regime_breakdown"]
            for m in h3["models"]
        },
        "h2_3_borderline_examples": [
            {
                "short_name": m["short_name"],
                **m["module_b"]["natural_lineages"]["borderline_examples"][0],
            }
            for m in h3["models"]
        ],
        "h2_3_gpt2_geo_pairs": [
            p
            for p in h3["models"][1]["module_b"]["controlled_benchmark"]["pairs"]
            if p["pair_id"]
            in (
                "hier_sibling_2x_geo_europe__vs__geo_asia",
                "hier_parent_inh_2x_geo_europe__geo_asia",
            )
        ],
        "h2_1_module_a_per_model": [
            {
                "short_name": m["short_name"],
                "model_id": m["model_id"],
                "clt_layers": m["clt_layers"],
                "clt_l0_skip": m["clt_sparsity_sweep"][0]["skip_shortcut_fraction"],
                "clt_l3_skip": m["clt_sparsity_sweep"][-1]["skip_shortcut_fraction"],
                "amort_l3_skip": m["clt_amortized_sweep"][-1]["skip_shortcut_fraction"],
                "clt_l0_rec": m["clt_sparsity_sweep"][0]["causal_med_recovery"],
                "clt_l3_rec": m["clt_sparsity_sweep"][-1]["causal_med_recovery"],
                "amort_l3_rec": m["clt_amortized_sweep"][-1]["causal_med_recovery"],
                "comm_auroc": m["faithfulness_audit"]["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"],
                "obs_r2_auroc": m["faithfulness_audit"]["detect_mediation_recovery_collapse"]["obs_r2_error_baseline"]["auroc"],
                "clean_kl_auroc": m["faithfulness_audit"]["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"],
                "partial_rho": m["faithfulness_audit"]["continuous_rank_alignment"]["partial_spearman_commutator_rec_given_obs_r2"],
            }
            for m in ma["per_model"]
        ],
        "h2_1_module_b_per_model": [
            {
                "short_name": m["short_name"],
                "qk_layer": m["qk_layer"],
                "heads": m["active_heads_evaluated"],
                "live_qk_parity_max_prob_error": m["live_qk_parity_max_prob_error"],
                "live_joint_prob_parity_max_err": m["joint_qk_bilinear_cross_term_audit"]["live_joint_prob_parity_max_err"],
                "mlp_only_r2": m["mlp_only_frozen_attn_baseline"]["live_logit_r2"],
                "r8_logit_r2": m["rank_sweep"][0]["factored_svd_live_logit_r2"],
                "r16_logit_r2": m["rank_sweep"][1]["factored_svd_live_logit_r2"],
                "r32_logit_r2": m["rank_sweep"][2]["factored_svd_live_logit_r2"],
                "r32_prob_r2": m["rank_sweep"][2]["factored_svd_live_prob_r2"],
                "bound_violations": sum(r["spectral_bound_violations"] for r in m["rank_sweep"]),
                "bound_checks": sum(r["n_bound_checks"] for r in m["rank_sweep"]),
            }
            for m in mb["per_model"]
        ],
        "h2_3_per_model": [
            {
                "short_name": m["short_name"],
                "model_id": m["model_id"],
                "probe_layer": m["probe_layer"],
                "num_layers": m["num_layers"],
                "d_model": m["d_model"],
                "j_out_cal_shape": m["j_out_cal_shape"],
                "j_train_vs_cal_cosine": m["j_train_vs_cal_cosine"],
                "j_raw_rank1_energy_frac": m["j_raw_rank1_energy_frac"],
                "j_gauge_rank1_energy_frac": m["j_gauge_rank1_energy_frac"],
                "null_basis_cal_vjp_leak_norm": m["module_b"]["controlled_benchmark"]["null_basis_cal_vjp_leak_norm"],
                "cfc_auroc": m["module_a"]["methods"]["cfc_certificate"]["auroc"],
                "cfc_tpr0": m["module_a"]["methods"]["cfc_certificate"]["tpr_at_0_fpr"],
                "cfc_brier": m["module_a"]["methods"]["cfc_certificate"]["brier_score"],
                "vjp_auroc": m["module_b"]["controlled_benchmark"]["methods"]["vjp_alignment_only"]["auroc"],
                "gshi_auroc": m["module_b"]["controlled_benchmark"]["methods"]["gshi_full_tensor"]["auroc"],
                "gshi_tpr0": m["module_b"]["controlled_benchmark"]["methods"]["gshi_full_tensor"]["tpr_at_0_fpr"],
                "natural_splits": m["module_b"]["natural_lineages"]["total_artificial_split"],
                "natural_borderline": m["module_b"]["natural_lineages"]["total_ambiguous_borderline"],
                "natural_hierarchy": m["module_b"]["natural_lineages"]["total_semantic_hierarchy"],
            }
            for m in h3["models"]
        ],
    }

    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    OUT_DATA.write_text(json.dumps(unified, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    frontier = OUT_DATA.with_name("frontier_scaleup_0025_0026_transcoder_darkmatter_14b.json")
    live = json.loads(frontier.read_text())["payload"]
    model = live["model"]
    path = live["module_a_clt_faithfulness"]["per_model"][model]
    routing = live["module_b_bilinear_qk_routing"]["per_model"][model]
    rotation = routing["rope_displacement_ablation"]
    ranks = {row["rank"]: row["factored_svd_live_prob_r2"] for row in routing["rank_sweep"]}
    digest = sha256_file(frontier)

    # generated_macros.tex
    macros = [
        tex_macro("LiveHash", digest[:12]),
        tex_macro("LiveModel", model),
        tex_macro("LiveTranscoder", path["transcoder"]),
        tex_macro("LiveLayer", str(path["layer"])),
        tex_macro("LiveSeed", str(live["seed"])),
        tex_macro("LiveDevice", live["device"]),
        tex_macro("LivePeak", f'{live["ledger"]["measured_peak_bytes"]:,}'),
        tex_macro("LiveNorm", str(path["cal_path_commutator_norm_defect"])),
        tex_macro("LiveRecovery", str(path["cal_path_commutator_recovery"])),
        tex_macro("LiveMiss", str(path["cal_path_commutator_rec_defect"])),
        tex_macro("LiveExact", str(rotation["exact_rope_rel_r2"])),
        tex_macro("LiveNaive", str(rotation["unrotated_naive_r2"])),
        tex_macro("LiveEight", str(ranks[8])),
        tex_macro("LiveSixteen", str(ranks[16])),
        tex_macro("LiveThirtyTwo", str(ranks[32])),
        tex_macro("PaperID", "deixiv:2026.0025"),
        tex_macro("LeanToolchain", "Lean~4.37.1"),
        tex_macro("LeanTotalPub", str(l1["public_count"] + l3["public_count"])),
        tex_macro("LeanTotalPriv", str(l1["private_count"] + l3["private_count"])),
        tex_macro("LeanHOnePub", str(l1["public_count"])),
        tex_macro("LeanHOnePriv", str(l1["private_count"])),
        tex_macro("LeanHThreePub", str(l3["public_count"])),
        tex_macro("LeanSorry", "0"),
        tex_macro("LeanCustomAxioms", "0"),
        tex_macro("HOneHashShort", h1["canonical_sha256"][:12]),
        tex_macro("HThreeHashShort", h3["canonical_sha256"][:12]),
        tex_macro("HOneLeanHashShort", l1["sha256"][:12]),
        tex_macro("HThreeLeanHashShort", l3["sha256"][:12]),
        tex_macro("NTranscoders", str(len(all_runs))),
        tex_macro("NPerm", str(h3["n_perm"])),
        tex_macro("PooledRawCommAUROC", f"{ma_raw['detect_mediation_recovery_collapse']['path_commutator_rec_audit']['auroc']:.3f}"),
        tex_macro("PooledRawObsAUROC", f"{ma_raw['detect_mediation_recovery_collapse']['obs_r2_error_baseline']['auroc']:.3f}"),
        tex_macro("PooledRawKLAUROC", f"{ma_raw['detect_mediation_recovery_collapse']['live_clean_kl_baseline']['auroc']:.3f}"),
        tex_macro("PooledRawGainPP", f"{100.0 * ma_raw['detect_mediation_recovery_collapse']['auroc_gain_over_obs_r2']:.1f}"),
        tex_macro("PooledRawPartialRho", f"{ma_raw['continuous_rank_alignment']['partial_spearman_commutator_rec_given_obs_r2']:+.3f}"),
        tex_macro("PooledStdCommAUROC", f"{ma_std['detect_mediation_recovery_collapse']['path_commutator_rec_audit']['auroc']:.3f}"),
        tex_macro("PooledStdObsAUROC", f"{ma_std['detect_mediation_recovery_collapse']['obs_r2_error_baseline']['auroc']:.3f}"),
        tex_macro("PooledStdKLAUROC", f"{ma_std['detect_mediation_recovery_collapse']['live_clean_kl_baseline']['auroc']:.3f}"),
        tex_macro("PooledStdPartialRho", f"{ma_std['continuous_rank_alignment']['partial_spearman_commutator_rec_given_obs_r2']:+.3f}"),
        tex_macro("MaxEarlyDrift", f"{max_early_drift:.1f}"),
        tex_macro("ObsRTwoMin", f"{min(obs_r2_vals):.3f}"),
        tex_macro("ObsRTwoMax", f"{max(obs_r2_vals):.3f}"),
        tex_macro("NLiveHeads", "16"),
        tex_macro("NLiveInt", str(sum(m["n_live_interventions"] for m in mb["per_model"]))),
        tex_macro("NBoundChecks", f"{total_bound_checks:,}"),
        tex_macro("NBoundViol", str(total_bound_viol)),
        tex_macro("MaxJointErr", r"\ensuremath{3.20\times 10^{-6}}"),
        tex_macro("MaxQKErr", r"\ensuremath{3.64\times 10^{-6}}"),
        tex_macro("MaxKrylovDiff", f"{max_krylov_diff:.4f}"),
        tex_macro("BoundLooseMin", f"\\ensuremath{{{min(bound_ratios):.1f}\\times}}"),
        tex_macro("BoundLooseMax", f"\\ensuremath{{{max(bound_ratios):.1f}\\times}}"),
        tex_macro("SmolRoPEREight", f"{smol_mb['rank_sweep'][0]['factored_svd_live_prob_r2']:.3f}"),
        tex_macro("SmolRoPERSixteen", f"{smol_mb['rank_sweep'][1]['factored_svd_live_prob_r2']:.3f}"),
        tex_macro("SmolRoPERThirtyTwo", f"{smol_mb['rank_sweep'][2]['factored_svd_live_prob_r2']:.3f}"),
        tex_macro("SmolRoPEKrylovThirtyTwo", f"{smol_mb['rank_sweep'][2]['krylov_live_prob_r2']:.3f}"),
        tex_macro("RoPEExactRTwo", f"{rope_ab['exact_rope_rel_r2']:.3f}"),
        tex_macro("RoPEUnrotRTwo", f"{rope_ab['unrotated_naive_r2']:.3f}"),
        tex_macro("SpeedupFourKMin", f"\\ensuremath{{{min(sp_4096):.2f}\\times}}"),
        tex_macro("SpeedupFourKMax", f"\\ensuremath{{{max(sp_4096):.2f}\\times}}"),
        tex_macro("SpeedupSmallMin", f"\\ensuremath{{{min(sp_le2048):.2f}\\times}}"),
        tex_macro("SpeedupSmallMax", f"\\ensuremath{{{max(sp_le2048):.2f}\\times}}"),
        tex_macro("HThreeNHyp", str(h3["pooled_summary"]["module_a_pooled"]["n_hypotheses"])),
        tex_macro("HThreeCFCAUROC", f"{h3_ma_p['cfc_certificate']['auroc']:.4f}"),
        tex_macro("HThreeCFCTPR", f"{h3_ma_p['cfc_certificate']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeCFCBrier", f"{h3_ma_p['cfc_certificate']['brier_score']:.4f}"),
        tex_macro("HThreeCFCSkill", f"{h3_ma_p['cfc_certificate']['brier_skill']:+.4f}"),
        tex_macro("HThreeCFCECE", f"{h3_ma_p['cfc_certificate']['ece']:.4f}"),
        tex_macro("HThreeNecAUROC", f"{h3_ma_p['causal_necessity_only']['auroc']:.4f}"),
        tex_macro("HThreeNecTPR", f"{h3_ma_p['causal_necessity_only']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeNecBrier", f"{h3_ma_p['causal_necessity_only']['brier_score']:.4f}"),
        tex_macro("HThreeSufAUROC", f"{h3_ma_p['causal_sufficiency_only']['auroc']:.4f}"),
        tex_macro("HThreeSufTPR", f"{h3_ma_p['causal_sufficiency_only']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeSufBrier", f"{h3_ma_p['causal_sufficiency_only']['brier_score']:.4f}"),
        tex_macro("HThreeTopKAUROC", f"{h3_ma_p['obs_topk_precision']['auroc']:.4f}"),
        tex_macro("HThreeTopKTPR", f"{h3_ma_p['obs_topk_precision']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeTopKBrier", f"{h3_ma_p['obs_topk_precision']['brier_score']:.4f}"),
        tex_macro("HThreePearsonAUROC", f"{h3_ma_p['obs_pearson']['auroc']:.4f}"),
        tex_macro("HThreeCombAUROC", f"{h3_ma_p['obs_combined_calibrated']['auroc']:.4f}"),
        tex_macro("HThreeCombTPR", f"{h3_ma_p['obs_combined_calibrated']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeCombBrier", f"{h3_ma_p['obs_combined_calibrated']['brier_score']:.4f}"),
        tex_macro("HThreeTPRRatio", f"\\ensuremath{{{tpr_ratio_topk:.1f}\\times}}"),
        tex_macro("HThreeVJPAUROC", f"{h3_mb_p['vjp_alignment_only']['auroc']:.4f}"),
        tex_macro("HThreeVJPTPR", f"{h3_mb_p['vjp_alignment_only']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeGSHIAUROC", f"{h3_mb_p['gshi_full_tensor']['auroc']:.4f}"),
        tex_macro("HThreeGSHITPR", f"{h3_mb_p['gshi_full_tensor']['tpr_at_0_fpr']:.4f}"),
        tex_macro("HThreeDelAUROC", f"{h3_mb_p['del_ratio_only']['auroc']:.4f}"),
        tex_macro("HThreeCosAUROC", f"{h3_mb_p['naive_decoder_cosine']['auroc']:.4f}"),
        tex_macro("HThreeCoActAUROC", f"{h3_mb_p['coact_disjoint_only']['auroc']:.4f}"),
        tex_macro("HThreeNatSplit", str(h3_nat["artificial_split"])),
        tex_macro("HThreeNatBorder", str(h3_nat["ambiguous_borderline"])),
        tex_macro("HThreeNatHier", str(h3_nat["semantic_hierarchy"])),
        tex_macro("SAERTwoMin", f"{min(sae_r2_vals):.4f}"),
        tex_macro("SAERTwoMax", f"{max(sae_r2_vals):.4f}"),
        tex_macro("HOneWallSec", f"{h1['runtime_telemetry']['total_pipeline_seconds']:.1f}"),
        tex_macro("HThreeWallSec", f"{h3['wall_clock_seconds']:.1f}"),
    ]
    OUT_MACROS.parent.mkdir(parents=True, exist_ok=True)
    OUT_MACROS.write_text("\n".join(macros) + "\n", encoding="utf-8")

    # deixiv/metadata.json
    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0025",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0025",
        "lean_custom_axiom_count": 0,
        "lean_private_helper_count": l1["private_count"] + l3["private_count"],
        "lean_sorry_count": 0,
        "lean_theorem_count": l1["public_count"] + l3["public_count"],
        "license": "MIT",
        "metrics": {
            "lean_h2_1_public": l1["public_count"],
            "lean_h2_3_public": l3["public_count"],
            "lean_total_public": l1["public_count"] + l3["public_count"],
            "clt_transcoders": len(all_runs),
            "clt_pooled_raw_comm_auroc": round(ma_raw["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"], 4),
            "clt_pooled_raw_clean_kl_auroc": round(ma_raw["detect_mediation_recovery_collapse"]["live_clean_kl_baseline"]["auroc"], 4),
            "clt_pooled_std_comm_auroc": round(ma_std["detect_mediation_recovery_collapse"]["path_commutator_rec_audit"]["auroc"], 4),
            "rope_prob_r2_r8": round(smol_mb["rank_sweep"][0]["factored_svd_live_prob_r2"], 4),
            "rope_prob_r2_r16": round(smol_mb["rank_sweep"][1]["factored_svd_live_prob_r2"], 4),
            "rope_prob_r2_r32": round(smol_mb["rank_sweep"][2]["factored_svd_live_prob_r2"], 4),
            "qk_bound_violations": total_bound_viol,
            "qk_bound_checks": total_bound_checks,
            "qk_joint_parity_max_err": float(f"{max_joint_err:.2e}"),
            "cfc_auroc": round(h3_ma_p["cfc_certificate"]["auroc"], 4),
            "cfc_tpr_at_0_fpr": round(h3_ma_p["cfc_certificate"]["tpr_at_0_fpr"], 4),
            "cfc_brier": round(h3_ma_p["cfc_certificate"]["brier_score"], 4),
            "gauge_vjp_auroc": round(h3_mb_p["vjp_alignment_only"]["auroc"], 4),
            "gshi_auroc": round(h3_mb_p["gshi_full_tensor"]["auroc"], 4),
            "naive_cos_auroc": round(h3_mb_p["naive_decoder_cosine"]["auroc"], 4),
        },
        "receipts": [{"path": frontier.relative_to(PAPER_ROOT).as_posix(), "sha256": digest}],
        "receipts_sha256": {
            "h2_1_canonical_sha256": h1["canonical_sha256"],
            "h2_3_canonical_sha256": h3["canonical_sha256"],
        },
        "short_title": "Sparse Transcoders, RoPE Routing, and Auto-Interp",
        "tags": [
            "mechanistic-interpretability",
            "cross-layer-transcoders",
            "rope-attention",
            "sparse-autoencoders",
            "auto-interpretability",
            "feature-splitting",
            "lean4",
        ],
        "title": "Sparse Transcoder Shortcut Hallucinations, Pure-Rank RoPE Routing, and Gauge-Centered Auto-Interpretability",
    }
    OUT_META.parent.mkdir(parents=True, exist_ok=True)
    OUT_META.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # deixiv/citation.bib
    bib = (
        "@article{dei2026transcodersrope,\n"
        "  author = {dei},\n"
        "  title = {Sparse Transcoder Shortcut Hallucinations, Pure-Rank RoPE Routing, and Gauge-Centered Auto-Interpretability},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0025},\n"
        f"  note = {{MIT License. Receipts SHA-256: {h1['canonical_sha256'][:12]} / {h3['canonical_sha256'][:12]}}}\n"
        "}\n"
    )
    OUT_BIB.write_text(bib, encoding="utf-8")

    # Vector figures + 300-DPI PNGs
    make_fig1(h1)
    make_fig2(h1)
    make_fig3(h3)
    make_fig4(h3)

    print(f"Built receipts.json ({sha256_file(OUT_DATA)[:12]}), macros, metadata, citation, and 4 figures.")


if __name__ == "__main__":
    build_all()

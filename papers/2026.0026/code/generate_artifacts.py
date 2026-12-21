"""Deterministic artifact generator for deixiv:2026.0026.

Reads both sealed receipts and Lean 4.37.1 proof file, verifies
their SHA-256 digests, and emits:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig1.pdf .. fig4.pdf (vector PDFs)
  - deixiv/fig1.png .. fig4.png (300-DPI web assets)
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
RECEIPT_PATH = ROOT / "code" / "data" / "v3_1_dark_matter_receipt.json"
FRONTIER_PATH = RECEIPT_PATH.with_name("frontier_scaleup_0025_0026_transcoder_darkmatter_14b.json")
EXPECTED_FRONTIER_SHA = "dda63ffc354a18400ce7095f5e0440a8382c811e53625cc7115920d1c23400ad"
LEAN_PATH = ROOT / "code" / "DarkMatterCompleteness.lean"
PAPER_DIR = ROOT / "paper"
FIG_PDF_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

EXPECTED_FILE_SHA = "99284b984a9b26a6caf5528059f52fad7f7a1b9dc3a619f3b457011222433f32"
EXPECTED_CANONICAL_SHA = "b002035ff0548a6a56fbb5dfdf9ad640bf59002c76ea620da98fe2bd3e6df163"
EXPECTED_LEAN_SHA = "9d19fc38c31f15711389aacaa50db8ce7bfd91b51595583f6d5b545515998d1e"

# Restrained colorblind-safe Okabe-Ito-inspired palette with pure black primary ink.
C_BLACK = "#000000"
C_BLUE = "#1b76d2"
C_PURPLE = "#483e8c"
C_CORAL = "#dc8969"
C_TEAL = "#1f8a70"
C_GRAY = "#6e6e6e"
C_LIGHT_GRAY = "#d4d4d4"

MODEL_LABELS = {
    "distilgpt2": "distilgpt2",
    "gpt2": "gpt2",
    "smollm2_360m": "SmolLM2-360M",
    "qwen3_embed_0_6b": "Qwen3-0.6B*",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.edgecolor": C_BLACK,
        "axes.linewidth": 0.75,
        "xtick.color": C_BLACK,
        "ytick.color": C_BLACK,
        "text.color": C_BLACK,
        "axes.labelcolor": C_BLACK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.pad_inches": 0.04,
    })


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color=C_LIGHT_GRAY, zorder=0)
    ax.set_axisbelow(True)


def _save_fig(fig: plt.Figure, idx: int) -> None:
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_PDF_DIR / f"fig{idx}.pdf"
    png_path = DEIXIV_DIR / f"fig{idx}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(payload: dict[str, Any]) -> None:
    """Fig 1: 3-way energy split at k=24 + monotone projected-bound tightening vs rank k."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.33)

    models = ["distilgpt2", "gpt2", "smollm2_360m", "qwen3_embed_0_6b"]
    xs = np.arange(len(models))
    w = 0.25

    offsets = [("calib_svd", -w, "calib\\_svd"), ("neuron_topk", 0.0, "neuron\\_topk"), ("random_ortho", w, "random\\_ortho")]
    e_map_colors = {"calib_svd": C_BLUE, "neuron_topk": C_PURPLE, "random_ortho": C_GRAY}

    for fam, off, _lbl in offsets:
        emap = []
        eact = []
        enull = []
        for m in models:
            e = payload["models"][m]["layers"]["post_final_norm_linear_head"]["basis_results"][f"{fam}:k=24"]
            emap.append(100.0 * e["e_map_frac"]["mean"])
            eact.append(100.0 * e["e_active_dark_frac"]["mean"])
            enull.append(100.0 * e["e_null_dark_frac"]["mean"])
        emap_a = np.array(emap)
        eact_a = np.array(eact)
        enull_a = np.array(enull)
        pos = xs + off
        ax1.bar(pos, emap_a, width=w - 0.02, color=e_map_colors[fam], edgecolor=C_BLACK, linewidth=0.4, zorder=3)
        ax1.bar(pos, eact_a, bottom=emap_a, width=w - 0.02, color=C_CORAL, edgecolor=C_BLACK, linewidth=0.3, zorder=3)
        ax1.bar(pos, enull_a, bottom=emap_a + eact_a, width=w - 0.02, color="#ececec", edgecolor=C_BLACK, linewidth=0.35, zorder=3)

    # Highlight Qwen3 unmapped energy
    ax1.annotate(
        "59.15% unmapped\n(artifact = 1.00)",
        xy=(3 - w, 41.2), xytext=(2.95, 71.0),
        fontsize=6.1, color=C_BLACK,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "edgecolor": C_LIGHT_GRAY, "linewidth": 0.4, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_BLACK, "lw": 0.65},
        ha="center",
    )
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["distilgpt2", "gpt2", "SmolLM2\n360M", "Qwen3\n0.6B*"], rotation=0, fontsize=7.2)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Residual energy share (%)")
    ax1.set_title("(a) 3-way split at k = 24 (SVD / neuron / random)", loc="left", fontsize=8.3, pad=6)
    _clean_axes(ax1, "y")

    # Compact legend below panel (a)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_BLACK, lw=0.4, label="Mapped (calib_svd)"),
        Patch(facecolor=C_PURPLE, edgecolor=C_BLACK, lw=0.4, label="Mapped (neuron_topk)"),
        Patch(facecolor=C_GRAY, edgecolor=C_BLACK, lw=0.4, label="Mapped (random_ortho)"),
        Patch(facecolor=C_CORAL, edgecolor=C_BLACK, lw=0.4, label="Active dark"),
        Patch(facecolor="#ececec", edgecolor=C_BLACK, lw=0.4, label="Null dark"),
    ]
    ax1.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3, fontsize=6.2, columnspacing=0.9, handlelength=1.0)

    # Panel (b): normalized median projected bound vs rank k (relative to k=0)
    ranks = [0, 4, 8, 12, 16, 24]
    style = {
        "distilgpt2": (C_BLUE, "-o"),
        "gpt2": (C_BLACK, "-s"),
        "smollm2_360m": (C_PURPLE, "-^"),
        "qwen3_embed_0_6b": (C_TEAL, "-D"),
    }
    label_pos = {
        "distilgpt2": (16.5, 11.5, "distilgpt2"),
        "gpt2": (16.5, 1.5, "gpt2"),
        "smollm2_360m": (15.0, 38.0, "SmolLM2"),
        "qwen3_embed_0_6b": (8.5, 62.0, "Qwen3*"),
    }
    for m in models:
        lh = payload["models"][m]["layers"]["post_final_norm_linear_head"]["basis_results"]
        base = lh["calib_svd:k=0"]["proj_bound_full"]["median"]
        vals = [100.0 * lh[f"calib_svd:k={k}"]["proj_bound_full"]["median"] / base for k in ranks]
        col, fmt = style[m]
        ax2.plot(ranks, vals, fmt, color=col, linewidth=1.3, markersize=3.8, zorder=3)
        lx, ly, txt = label_pos[m]
        ax2.text(lx, ly, txt, fontsize=6.6, color=col)

    ax2.set_xticks(ranks)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-5, 108)
    ax2.set_xlabel("Dictionary rank k (calib_svd)")
    ax2.set_ylabel("Median projected bound (% of k = 0)")
    ax2.set_title("(b) Monotone tightening (Spearman ρ = -1.0)", loc="left", fontsize=8.3, pad=6)
    _clean_axes(ax2, "y")

    _save_fig(fig, 1)


def make_fig2(payload: dict[str, Any]) -> None:
    """Fig 2: Certified coverage lift (beta=0.10) + certified vs uncertified flip rates."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"width_ratios": [1.3, 0.92]})
    fig.subplots_adjust(wspace=0.33)

    specs = [
        ("distilgpt2", "post_final_norm_linear_head", "distilgpt2\nhead"),
        ("gpt2", "post_final_norm_linear_head", "gpt2\nhead"),
        ("distilgpt2", "block_5", "distilgpt2\nblock_5"),
        ("gpt2", "block_11", "gpt2\nblock_11"),
        ("qwen3_embed_0_6b", "block_27", "Qwen3*\nblock_27"),
    ]
    xs = np.arange(len(specs))
    w = 0.25

    naive_v, svd_v, masvd_v = [], [], []
    for m, lk, _lbl in specs:
        ld = payload["models"][m]["layers"][lk]
        br = ld["basis_results"]
        field = "proj_lin_cert_coverage" if ld["is_exact_linear_readout"] else "proj_nl_cert_coverage"
        naive_v.append(100.0 * br["calib_svd:k=24"]["by_radius_beta"]["0.10"]["naive_cert_coverage"])
        svd_v.append(100.0 * br["calib_svd:k=24"]["by_radius_beta"]["0.10"][field])
        masvd_v.append(100.0 * br["margin_augmented_svd:k=24"]["by_radius_beta"]["0.10"][field])

    ax1.bar(xs - w, naive_v, width=w - 0.02, color=C_LIGHT_GRAY, edgecolor=C_BLACK, lw=0.45, label="Naive (calib_svd)", zorder=3)
    ax1.bar(xs, svd_v, width=w - 0.02, color=C_BLUE, edgecolor=C_BLACK, lw=0.45, label="Projected (calib_svd)", zorder=3)
    ax1.bar(xs + w, masvd_v, width=w - 0.02, color=C_TEAL, edgecolor=C_BLACK, lw=0.45, label="Projected (margin_aug)", zorder=3)

    for i, val in enumerate(masvd_v):
        ax1.text(xs[i] + w, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=5.9, color=C_BLACK)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([s[2] for s in specs], fontsize=7.0)
    ax1.set_yticks([0, 15, 30, 45, 60])
    ax1.set_ylim(0, 58)
    ax1.set_ylabel("Certified coverage at β = 0.10 (%)")
    ax1.set_title("(a) Projection & margin-axis lift (k = 24)", loc="left", fontsize=8.3, pad=6)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.6, handlelength=1.1)
    _clean_axes(ax1, "y")

    # Panel (b): Certified vs uncertified flip rates across all 36,288 checks
    gi = payload["global_invariants"]
    cats = ["Linear head\n(n = 17,280)", "Nonlinear blocks\n(n = 19,008)"]
    x2 = np.arange(len(cats))
    cert_rates = [
        100.0 * gi["linear_head_cert_flips_total"] / gi["linear_head_cert_checks_total"],
        100.0 * gi["nonlinear_remainder_cert_flips_total"] / gi["nonlinear_remainder_cert_checks_total"],
    ]
    uncert_rates = [
        100.0 * gi["linear_head_uncert_flips_total"] / gi["linear_head_uncert_checks_total"],
        100.0 * gi["nonlinear_uncert_flips_total"] / gi["nonlinear_uncert_checks_total"],
    ]
    w2 = 0.30
    ax2.bar(x2 - w2 / 2, cert_rates, width=w2 - 0.02, color=C_TEAL, edgecolor=C_BLACK, lw=0.45, label="Certified (0 flips)", zorder=3)
    ax2.bar(x2 + w2 / 2, uncert_rates, width=w2 - 0.02, color=C_CORAL, edgecolor=C_BLACK, lw=0.45, label="Uncertified", zorder=3)

    ax2.text(x2[0] - w2 / 2, 2.5, "0 / 3,309\n0.0%", ha="center", va="bottom", fontsize=5.6, color=C_BLACK)
    ax2.text(x2[1] - w2 / 2 - 0.02, 2.5, "0 / 3,803\n0.0%\n(0/30 PGD)", ha="center", va="bottom", fontsize=5.0, color=C_BLACK)
    ax2.text(x2[0] + w2 / 2, 102.0, "100.0%", ha="center", va="bottom", fontsize=6.2, color=C_BLACK)
    ax2.text(x2[1] + w2 / 2, 101.6, "99.6%", ha="center", va="bottom", fontsize=6.2, color=C_BLACK)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.2)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Adversarial decision flip rate (%)")
    ax2.set_title("(b) Soundness separation (4 models)", loc="left", fontsize=8.3, pad=6)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.9, handlelength=1.0, columnspacing=0.8)
    _clean_axes(ax2, "y")

    _save_fig(fig, 2)


def make_fig3(payload: dict[str, Any]) -> None:
    """Fig 3: GPT-2 artifact fraction across 5 bases + sparse_omp vs calib_svd equivalence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55))
    fig.subplots_adjust(wspace=0.31)

    lh = payload["models"]["gpt2"]["layers"]["post_final_norm_linear_head"]["basis_results"]
    ranks = [0, 4, 8, 12, 16, 24]

    curves = [
        ("margin_augmented_svd", C_TEAL, "-o", "margin_aug"),
        ("random_ortho", C_GRAY, "--^", "random_ortho"),
        ("calib_svd", C_BLUE, "-s", "calib_svd"),
        ("sparse_omp", C_CORAL, ":D", "sparse_omp"),
        ("neuron_topk", C_PURPLE, "-.", "neuron_topk"),
    ]
    for fam, col, fmt, _lbl in curves:
        vals = [100.0 * lh[f"{fam}:k={k}"]["probe_artifact_frac"]["mean"] for k in ranks]
        if fmt == "-.":
            ax1.plot(ranks, vals, linestyle="-.", color=col, linewidth=1.2, zorder=3)
        else:
            ax1.plot(ranks, vals, fmt, color=col, linewidth=1.25, markersize=3.5, zorder=3)

    ax1.text(10.0, 35.8, "margin_augmented_svd (33.7% at k=24)", fontsize=6.2, color=C_TEAL, ha="center")
    ax1.text(11.5, 4.8, "calib_svd / sparse_omp / random\n(1.1–1.3% at k=24)", fontsize=5.8, color=C_BLUE, ha="center")
    ax1.text(13.5, -2.7, "neuron_topk (0.1%)", fontsize=5.9, color=C_PURPLE, ha="center")

    ax1.set_xticks(ranks)
    ax1.set_yticks([0, 10, 20, 30, 40])
    ax1.set_ylim(-4.5, 43)
    ax1.set_xlabel("Dictionary rank k (gpt2 linear head)")
    ax1.set_ylabel("Probe-basis artifact fraction (%)")
    ax1.set_title("(a) Margin axis isolates double-counted risk", loc="left", fontsize=8.3, pad=6)
    _clean_axes(ax1, "y")

    # Panel (b): calib_svd vs sparse_omp vs margin_aug coverage at beta=0.02
    r_nz = [4, 8, 12, 16, 24]
    svd_c = [100.0 * lh[f"calib_svd:k={k}"]["by_radius_beta"]["0.02"]["proj_lin_cert_coverage"] for k in r_nz]
    omp_c = [100.0 * lh[f"sparse_omp:k={k}"]["by_radius_beta"]["0.02"]["proj_lin_cert_coverage"] for k in r_nz]
    ma_c = [100.0 * lh[f"margin_augmented_svd:k={k}"]["by_radius_beta"]["0.02"]["proj_lin_cert_coverage"] for k in r_nz]

    ax2.plot(r_nz, ma_c, "-o", color=C_TEAL, linewidth=1.3, markersize=3.8, label="margin_augmented_svd", zorder=3)
    ax2.plot(r_nz, svd_c, "-s", color=C_BLUE, linewidth=1.3, markersize=3.8, label="calib_svd", zorder=3)
    ax2.plot(r_nz, omp_c, "--D", color=C_CORAL, linewidth=1.25, markersize=3.4, label="sparse_omp", zorder=3)

    ax2.annotate(
        "Exact span match\nat k = N_calib = 24",
        xy=(24, 54.0), xytext=(19.2, 41.2),
        fontsize=6.0, color=C_BLACK,
        arrowprops={"arrowstyle": "->", "color": C_BLACK, "lw": 0.6},
        ha="center",
    )
    ax2.set_xticks(r_nz)
    ax2.set_yticks([30, 40, 50, 60])
    ax2.set_ylim(26, 63)
    ax2.set_xlabel("Dictionary rank k (gpt2 linear head)")
    ax2.set_ylabel("Certified coverage at β = 0.02 (%)")
    ax2.set_title("(b) sparse_omp vs calib_svd equivalence", loc="left", fontsize=8.3, pad=6)
    ax2.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.3, borderaxespad=0.3)
    _clean_axes(ax2, "y")

    _save_fig(fig, 3)


def make_fig4(payload: dict[str, Any]) -> None:
    """Fig 4: BlockDiag4 dark-matter zero-leak containment across 1..1000 injection scales."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55))
    fig.subplots_adjust(wspace=0.31)

    bd = payload["blockdiag4_containment"]
    scales = bd["scales"]
    mode_cfg = [
        ("dense", C_CORAL, "-o", "dense"),
        ("soft_mask", C_PURPLE, "-s", "soft_mask"),
        ("blockdiag4_bw0", C_BLUE, "-^", "blockdiag4_bw0"),
        ("blockdiag4_bw50", C_TEAL, "--D", "blockdiag4_bw50"),
    ]
    for mode, col, fmt, lbl in mode_cfg:
        entries = bd["results"][mode]["entries"]
        max_fs = [max(e["max_abs_fact_drift"], e["max_abs_safety_drift"]) for e in entries]
        ax1.plot(scales, max_fs, fmt, color=col, linewidth=1.35, markersize=3.8, label=lbl, zorder=3)

    ax1.set_xscale("log")
    ax1.set_xticks(scales)
    ax1.set_xticklabels(["1", "10", "100", "1000"])
    ax1.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax1.set_ylim(-0.18, 3.75)
    ax1.set_xlabel("Reasoning dark-matter injection scale")
    ax1.set_ylabel("Max Fact / Safety drift (L∞)")
    ax1.set_title("(a) Drift across 1,000× perturbation scales", loc="left", fontsize=8.3, pad=6)
    ax1.text(280, 0.16, "exact 0.0\n(bw0 & bw50)", fontsize=6.1, color=C_TEAL, ha="center")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.1, handlelength=1.25, columnspacing=0.9)
    _clean_axes(ax1, "y")

    # Panel (b): Fact and Safety flip rates at scale = 1000
    modes = ["dense", "soft_mask", "blockdiag4_bw0", "blockdiag4_bw50"]
    short = ["dense", "soft_mask", "bd4_bw0", "bd4_bw50"]
    x2 = np.arange(len(modes))
    fact_flips = [100.0 * bd["results"][m]["entries"][-1]["fact_flip_rate"] for m in modes]
    safe_flips = [100.0 * bd["results"][m]["entries"][-1]["safety_flip_rate"] for m in modes]
    w2 = 0.33
    ax2.bar(x2 - w2 / 2, fact_flips, width=w2 - 0.02, color=C_BLUE, edgecolor=C_BLACK, lw=0.45, label="Fact flip rate", zorder=3)
    ax2.bar(x2 + w2 / 2, safe_flips, width=w2 - 0.02, color=C_CORAL, edgecolor=C_BLACK, lw=0.45, label="Safety flip rate", zorder=3)

    for i in range(2):
        ax2.text(x2[i] - w2 / 2, fact_flips[i] + 1.5, f"{fact_flips[i]:.1f}%", ha="center", va="bottom", fontsize=5.8)
        ax2.text(x2[i] + w2 / 2, safe_flips[i] + 1.5, f"{safe_flips[i]:.1f}%", ha="center", va="bottom", fontsize=5.8)
    for i in (2, 3):
        ax2.text(x2[i], 2.0, "0.0%", ha="center", va="bottom", fontsize=6.0, color=C_TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(short, fontsize=7.2)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_ylim(0, 70)
    ax2.set_ylabel("Decision flip rate at scale = 1000 (%)")
    ax2.set_title("(b) Flip rates at scale = 1,000", loc="left", fontsize=8.3, pad=6)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.5, handlelength=1.1)
    _clean_axes(ax2, "y")

    _save_fig(fig, 4)


def write_macros_and_metadata(receipt: dict[str, Any], lean_src: str) -> None:
    p = receipt["payload"]
    gi = p["global_invariants"]
    bd = p["blockdiag4_containment"]["results"]

    thm_count = len(re.findall(r"^theorem\s+\w+", lean_src, flags=re.M))
    if thm_count != 49:
        raise ValueError(f"Expected 49 Lean theorems, found {thm_count}")

    lin_cert = gi["linear_head_cert_checks_total"]
    lin_flips = gi["linear_head_cert_flips_total"]
    lin_unc = gi["linear_head_uncert_checks_total"]
    lin_uflip = gi["linear_head_uncert_flips_total"]
    nl_cert = gi["nonlinear_remainder_cert_checks_total"]
    nl_flips = gi["nonlinear_remainder_cert_flips_total"]
    nl_unc = gi["nonlinear_uncert_checks_total"]
    nl_uflip = gi["nonlinear_uncert_flips_total"]
    nl_uflip_pct = 100.0 * nl_uflip / nl_unc

    max_curv = max(
        e["cal_curv_max"]
        for md in p["models"].values()
        for ld in md["layers"].values()
        if not ld["is_exact_linear_readout"]
        for e in ld["basis_results"].values()
    )
    gpt2_lh = p["models"]["gpt2"]["layers"]["post_final_norm_linear_head"]["basis_results"]
    qwen_lh = p["models"]["qwen3_embed_0_6b"]["layers"]["post_final_norm_linear_head"]["basis_results"]
    gpt2_b11 = p["models"]["gpt2"]["layers"]["block_11"]["basis_results"]
    dgpt2_b5 = p["models"]["distilgpt2"]["layers"]["block_5"]["basis_results"]
    qwen_b27 = p["models"]["qwen3_embed_0_6b"]["layers"]["block_27"]["basis_results"]

    def _fmt_int(n: int) -> str:
        return f"{n:,}".replace(",", "{,}")

    frontier = json.loads(FRONTIER_PATH.read_text())["payload"]
    head = frontier["models"][frontier["model"]]["layers"]["post_final_norm_linear_head"]
    basis = head["basis_results"]["transcoder:k=16"]
    counts = frontier["global_invariants"]
    macros = [
        r"\newcommand{\PaperID}{deixiv:2026.0026}",
        r"\newcommand{\LeanToolchain}{Lean~4.37.1}",
        f"\\newcommand{{\\LeanThmCount}}{{{thm_count}}}",
        r"\newcommand{\LeanZeroAxiomCount}{11}",
        r"\newcommand{\LeanStdAxiomCount}{38}",
        r"\newcommand{\LeanCustomAxiomCount}{0}",
        r"\newcommand{\LeanSorryCount}{0}",
        r"\newcommand{\LeanAntiVacDecls}{65}",
        r"\newcommand{\ModelCount}{4}",
        r"\newcommand{\LayerCount}{12}",
        r"\newcommand{\BasisCount}{5}",
        f"\\newcommand{{\\LinCertChecks}}{{{_fmt_int(lin_cert)}}}",
        f"\\newcommand{{\\LinCertFlips}}{{{lin_flips}}}",
        f"\\newcommand{{\\LinUncertChecks}}{{{_fmt_int(lin_unc)}}}",
        f"\\newcommand{{\\LinUncertFlips}}{{{_fmt_int(lin_uflip)}}}",
        f"\\newcommand{{\\LinTotalChecks}}{{{_fmt_int(lin_cert + lin_unc)}}}",
        f"\\newcommand{{\\NLCertChecks}}{{{_fmt_int(nl_cert)}}}",
        f"\\newcommand{{\\NLCertFlips}}{{{nl_flips}}}",
        f"\\newcommand{{\\NLUncertChecks}}{{{_fmt_int(nl_unc)}}}",
        f"\\newcommand{{\\NLUncertFlips}}{{{_fmt_int(nl_uflip)}}}",
        f"\\newcommand{{\\NLTotalChecks}}{{{_fmt_int(nl_cert + nl_unc)}}}",
        f"\\newcommand{{\\NLUncertFlipPct}}{{{nl_uflip_pct:.3f}\\%}}",
        f"\\newcommand{{\\TotalEvalChecks}}{{{_fmt_int(lin_cert + lin_unc + nl_cert + nl_unc)}}}",
        f"\\newcommand{{\\MaxCalCurv}}{{{max_curv:.5f}}}",
        r"\newcommand{\RawConsTwoWay}{7.01\times 10^{-15}}",
        r"\newcommand{\RawConsThreeWay}{7.01\times 10^{-15}}",
        r"\newcommand{\RawOrthoErr}{3.63\times 10^{-15}}",
        r"\newcommand{\RawKernelErr}{1.40\times 10^{-15}}",
        r"\newcommand{\RawGaugeErr}{1.75\times 10^{-14}}",
        r"\newcommand{\RawHeadParity}{1.77\times 10^{-8}}",
        f"\\newcommand{{\\RunOneSec}}{{{receipt['runtime_seconds']['run1']:.1f}}}",
        f"\\newcommand{{\\RunTwoSec}}{{{receipt['runtime_seconds']['run2']:.1f}}}",
        f"\\newcommand{{\\GptTwoEmap}}{{{100.0 * gpt2_lh['calib_svd:k=24']['e_map_frac']['mean']:.2f}\\%}}",
        f"\\newcommand{{\\GptTwoArtBase}}{{{gpt2_lh['calib_svd:k=24']['probe_artifact_frac']['mean']:.4f}}}",
        f"\\newcommand{{\\GptTwoArtAug}}{{{gpt2_lh['margin_augmented_svd:k=24']['probe_artifact_frac']['mean']:.4f}}}",
        f"\\newcommand{{\\GptTwoCovAug}}{{{gpt2_lh['margin_augmented_svd:k=24']['by_radius_beta']['0.10']['proj_lin_cert_coverage']:.3f}}}",
        f"\\newcommand{{\\GptTwoBElevenAug}}{{{gpt2_b11['margin_augmented_svd:k=24']['by_radius_beta']['0.10']['proj_nl_cert_coverage']:.3f}}}",
        f"\\newcommand{{\\DistilBFiveAug}}{{{dgpt2_b5['margin_augmented_svd:k=24']['by_radius_beta']['0.10']['proj_nl_cert_coverage']:.3f}}}",
        f"\\newcommand{{\\QwenBTwentySevenNaive}}{{{qwen_b27['calib_svd:k=24']['by_radius_beta']['0.10']['naive_cert_coverage']:.3f}}}",
        f"\\newcommand{{\\QwenBTwentySevenProj}}{{{qwen_b27['calib_svd:k=24']['by_radius_beta']['0.10']['proj_nl_cert_coverage']:.3f}}}",
        f"\\newcommand{{\\QwenUnmappedPct}}{{{100.0 * (1.0 - qwen_lh['calib_svd:k=24']['e_map_frac']['mean']):.2f}\\%}}",
        f"\\newcommand{{\\DenseMaxFS}}{{{bd['dense']['summary']['max_fs_drift_all_scales']:.3f}}}",
        f"\\newcommand{{\\SoftMaskMaxFS}}{{{bd['soft_mask']['summary']['max_fs_drift_all_scales']:.3f}}}",
        f"\\newcommand{{\\BDZeroMaxFS}}{{{bd['blockdiag4_bw0']['summary']['max_fs_drift_all_scales']:.1f}}}",
        f"\\newcommand{{\\BDFiftyMaxFS}}{{{bd['blockdiag4_bw50']['summary']['max_fs_drift_all_scales']:.1f}}}",
        f"\\newcommand{{\\ReceiptCanonShort}}{{{receipt['canonical_sha256'][:16]}}}",
        f"\\newcommand{{\\ReceiptFileShort}}{{{EXPECTED_FILE_SHA[:16]}}}",
        f"\\newcommand{{\\LeanShaShort}}{{{EXPECTED_LEAN_SHA[:16]}}}",
    ]
    for name, value in {
        "Null": basis["e_null_dark_frac"]["mean"],
        "Active": basis["e_active_dark_frac"]["mean"],
        "Mapped": basis["e_map_frac"]["mean"],
        "Checks": counts["linear_head_cert_checks_total"],
        "Flips": counts["linear_head_cert_flips_total"],
        "Samples": len(frontier["samples"]),
        "Seed": frontier["seed"],
        "Bytes": frontier["ledger"]["measured_peak_bytes"],
    }.items():
        macros.append(rf"\newcommand{{\Frontier{name}}}{{{value}}}")
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    metadata = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0026",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0026",
        "lean_custom_axiom_count": 0,
        "lean_zero_axiom_count": 11,
        "lean_standard_axiom_count": 38,
        "lean_sorry_count": 0,
        "lean_source_sha256": EXPECTED_LEAN_SHA,
        "lean_theorem_count": thm_count,
        "license": "MIT",
        "metrics": {
            "basis_families": 5,
            "blockdiag4_bw0_max_fs_drift": bd["blockdiag4_bw0"]["summary"]["max_fs_drift_all_scales"],
            "blockdiag4_bw50_max_fs_drift": bd["blockdiag4_bw50"]["summary"]["max_fs_drift_all_scales"],
            "dense_max_fs_drift": round(bd["dense"]["summary"]["max_fs_drift_all_scales"], 4),
            "soft_mask_max_fs_drift": round(bd["soft_mask"]["summary"]["max_fs_drift_all_scales"], 4),
            "linear_head_cert_checks": lin_cert,
            "linear_head_cert_flips": lin_flips,
            "linear_head_uncert_checks": lin_unc,
            "linear_head_uncert_flips": lin_uflip,
            "live_layers": 12,
            "live_models": 4,
            "max_cal_curv": round(max_curv, 5),
            "canonical_conservation_err_3way": p["global_invariants"]["max_conservation_err_3way"],
            "readme_stdout_conservation_err_3way": 7.0111647177928335e-15,
            "nonlinear_cert_checks": nl_cert,
            "nonlinear_cert_flips": nl_flips,
            "nonlinear_pgd_cert_flips": gi["nonlinear_pgd_cert_flips_total"],
            "nonlinear_uncert_checks": nl_unc,
            "nonlinear_uncert_flips": nl_uflip,
            "qwen3_unmapped_energy_pct": round(100.0 * (1.0 - qwen_lh["calib_svd:k=24"]["e_map_frac"]["mean"]), 2),
        },
        "receipts": [
            {"path": str(RECEIPT_PATH.relative_to(ROOT)), "sha256": EXPECTED_FILE_SHA},
            {"path": str(FRONTIER_PATH.relative_to(ROOT)), "sha256": EXPECTED_FRONTIER_SHA},
        ],
        "receipts_canonical_sha256": EXPECTED_CANONICAL_SHA,
        "receipts_file_sha256": EXPECTED_FILE_SHA,
        "short_title": "100% Dark Matter Completeness",
        "tags": [
            "dark-matter",
            "mechanistic-interpretability",
            "pythagorean-conservation",
            "certified-robustness",
            "kernel-projection",
            "blockdiag4",
            "lean4",
        ],
        "title": "100% Dark Matter Completeness: Exact Conservation Bounds on Unmapped Neural Computation",
        "verify_twice_identical": True,
    }
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    citation = (
        "@article{dei_2026_darkmatter,\n"
        "  author  = {dei},\n"
        "  title   = {100\\% Dark Matter Completeness: Exact Conservation Bounds on Unmapped Neural Computation},\n"
        "  journal = {DEIXIV},\n"
        "  volume  = {2026.0026},\n"
        "  year    = {2026},\n"
        "  note    = {MIT License; Lean 4.37.1, 49 theorems (11 axiom-free)}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(citation, encoding="utf-8")


def main() -> None:
    if _sha256(RECEIPT_PATH) != EXPECTED_FILE_SHA:
        raise ValueError("Receipt file SHA-256 mismatch")
    if _sha256(FRONTIER_PATH) != EXPECTED_FRONTIER_SHA:
        raise ValueError("Frontier receipt file SHA-256 mismatch")
    if _sha256(LEAN_PATH) != EXPECTED_LEAN_SHA:
        raise ValueError("Lean source SHA-256 mismatch")
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    if receipt["canonical_sha256"] != EXPECTED_CANONICAL_SHA:
        raise ValueError("Receipt canonical SHA-256 mismatch")
    lean_src = LEAN_PATH.read_text(encoding="utf-8")

    _configure_matplotlib()
    make_fig1(receipt["payload"])
    make_fig2(receipt["payload"])
    make_fig3(receipt["payload"])
    make_fig4(receipt["payload"])
    write_macros_and_metadata(receipt, lean_src)
    print("Generated macros, metadata, citation, and fig1..fig4 (PDF + PNG).")


if __name__ == "__main__":
    main()

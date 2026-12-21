"""Deterministic single-source artifact generator for deixiv:2026.0023.

Reads code/data/op7_receipt.json and code/data/op10_receipt.json and emits:
  - code/data/receipts.json
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig{1..4}.pdf (cropped vector PDFs)
  - deixiv/fig{1..4}.png (300-DPI PNGs for web)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "code" / "data"
FIG_DIR = ROOT / "paper" / "figures"
WEB_DIR = ROOT / "deixiv"
PAPER_DIR = ROOT / "paper"

# Academic vector typography: Helvetica/Arial, pure black primary ink, Okabe-Ito muted tones.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.7,
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "#ffffff",
})

INK = "#000000"
MUTED = "#6e6e6e"
GRID = "#d4d4d4"
COL_BLUE = "#1b6ca8"      # Certified / Tier 1 / weighted
COL_ORANGE = "#c96228"    # Naive / unweighted / counterexample
COL_TEAL = "#1f8a70"      # Exact ray invariance / pass
COL_SLATE = "#4b5563"     # Baseline / secondary
COL_LIGHT = "#f4f4f2"     # Subtle panel fill


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short_model_label(model_id: str, shape: list[int]) -> str:
    name_map = {
        "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Emb-0.6B",
        "Qwen/Qwen3.5-0.8B": "Qwen3.5-0.8B",
        "nvidia/music-flamingo-2601-hf": "Music-Flamingo",
        "Qwen/Qwen3-VL-4B-Instruct": "Qwen3-VL-4B",
        "mlx-community/Qwen3.5-27B-4bit": "Qwen3.5-27B",
        "black-forest-labs/flux-3-image-klein-pup": "Flux-3-Klein",
    }
    short = name_map.get(model_id, model_id.split("/")[-1])
    return f"{short} ({shape[0]}x{shape[1]})"


def fmt_int(n: int) -> str:
    return f"{n:,}"


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = WEB_DIR / f"fig{name[3]}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None})
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06, metadata={"Software": "matplotlib"})
    plt.close(fig)


def draw_fig1_pipeline() -> None:
    """Crisp vector architecture diagram: Two-tier Lean 4.37.1 TCB and 4 depth-64 regimes."""
    fig, ax = plt.subplots(figsize=(10.6, 3.45))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def panel_rect(x: float, y: float, w: float, h: float, lines: list[str],
            fc: str = "#ffffff", ec: str = INK, ls: str = "-", lw: float = 0.85,
            fs: float = 7.2, align: str = "center") -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.45",
            facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw,
        )
        ax.add_patch(patch)
        txt = "\n".join(lines)
        tx = x + w / 2 if align == "center" else x + 1.0
        ha = "center" if align == "center" else "left"
        ax.text(tx, y + h / 2, txt, ha=ha, va="center", fontsize=fs,
                color=INK, linespacing=1.34)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=0.8, color=INK, mutation_scale=1.0,
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.15, label,
                    ha="center", va="bottom", fontsize=6.9, color=MUTED)

    # Outer Tier 1 kernel zone
    tier1_zone = FancyBboxPatch(
        (1.0, 11.4), 68.2, 24.4,
        boxstyle="round,pad=0.2,rounding_size=0.6",
        facecolor=COL_LIGHT, edgecolor=INK, linestyle="-", linewidth=0.75,
    )
    ax.add_patch(tier1_zone)
    ax.text(2.4, 34.3, "Tier 1: Lean 4.37.1 kernel only (250 theorems, 0 Float, 0 sorry, 0 custom axioms)",
            ha="left", va="center", fontsize=7.5, color=INK)

    # Tier 1 inner boxes (generous horizontal room, zero overflow)
    panel_rect(2.6, 23.0, 21.8, 9.0, [
        "BF16Exact.lean (22)",
        "16-bit bijection, 2^-133 grid",
        "NaN/Inf fail-closed, Sterbenz",
    ], fc="#ffffff")
    panel_rect(2.6, 12.8, 21.8, 8.6, [
        "SchurScale (52), CholeskySOS (9)",
        "BlockDiagZeroBleed (9)",
        "KernelWitnesses (10, 5 rfl [])",
    ], fc="#ffffff", fs=6.85)

    panel_rect(26.8, 23.0, 21.8, 9.0, [
        "NonlinearBounds (69)",
        "Softmax 1/2, SiLU sector",
        "O(L) cap & period-2 cycle",
    ], fc="#ffffff")
    panel_rect(26.8, 12.8, 21.8, 8.6, [
        "ChainedIQC64 (21)",
        "BlockDiag64Nonlinear (14)",
        "Zonotope64Cert (12, 5 rfl [])",
    ], fc="#ffffff", fs=6.85)

    panel_rect(51.0, 17.2, 16.6, 10.6, [
        "VerifiedExec (21)",
        "VerifiedChain64 (11)",
        "Tail-recursive",
        "soundness theorems",
    ], fc="#ffffff", ec=COL_BLUE, lw=1.0, fs=7.0)

    arrow(24.7, 27.5, 26.5, 27.5)
    arrow(24.7, 17.1, 26.5, 17.1)
    arrow(48.9, 25.8, 50.7, 23.8)
    arrow(48.9, 17.8, 50.7, 20.6)

    # Tier 2 compiled checkers
    panel_rect(72.0, 23.4, 34.8, 11.8, [
        "Tier 2a: bf16_cert_checker (Lean native)",
        "9 live BF16 layers (170.66M params)",
        "Cholesky SOS (16..128), BlockDiag4 (4096)",
        "6/6 exec + 1/1 kernel rejections",
    ], fc="#ffffff", ec=COL_BLUE, lw=0.95, fs=7.05)

    panel_rect(72.0, 10.4, 34.8, 11.4, [
        "Tier 2b: chain64_checker (Lean native)",
        "64L IQC (gain 1.0 vs 1.27e6) & 4/4 tampers",
        "Period-2 limit cycle rejected at layer 0",
        "DeepZ hull checks (Q = 10^9) & 1.05x escapes",
    ], fc="#ffffff", ec=COL_BLUE, lw=0.95, fs=6.95)

    arrow(67.9, 24.4, 71.7, 28.4)
    arrow(67.9, 20.2, 71.7, 16.2)

    # Outside-kernel TCB strip
    panel_rect(1.0, 1.8, 105.8, 6.4, [
        "Outside Lean kernel (explicit TCB boundary): Lean 4.37.1 compiler/runtime, little-endian .bin / CLI integer parsers,",
        "IEEE-754 float64 forward evaluation & Higham-shifted Cholesky upper bounds in zonotope_live_models.py, and HuggingFace weights.",
    ], fc="#ffffff", ec=MUTED, ls="--", lw=0.8, fs=7.2)

    save_fig(fig, "fig1_pipeline")


def draw_fig2_bf16_scale(op7: dict[str, Any]) -> None:
    """2-panel BF16 scale certification figure: (a) pure-kernel rfl scaling, (b) 9 live layers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65),
                                   gridspec_kw={"width_ratios": [1.0, 1.28], "wspace": 0.42})

    # Panel (a): pure-kernel throughput (Run 1 bars + Run 2 diamond markers)
    t1 = op7["timing_telemetry_run1"]["pure_kernel_scaling_timings"]
    t2 = op7["timing_telemetry_run2"]["pure_kernel_scaling_timings"]
    dims = [str(r["dim"]) for r in t1]
    x = np.arange(len(dims))
    eps1 = [r["entries_per_second"] / 1000.0 for r in t1]
    eps2 = [r["entries_per_second"] / 1000.0 for r in t2]
    colors = [COL_SLATE if r["mode"].startswith("pure_kernel_monolithic") else COL_BLUE for r in t1]

    bars = ax1.bar(x, eps1, width=0.58, color=colors, edgecolor=INK, linewidth=0.5, zorder=3)
    ax1.scatter(x, eps2, s=22, marker="D", facecolor="#ffffff", edgecolor=INK, linewidth=0.8, zorder=4, label="Run 2")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{d}" for d in dims])
    ax1.set_xlabel("Matrix dimension d (d × d BF16 entries)")
    ax1.set_ylabel("Throughput (k entries/s)")
    ax1.set_yticks([0, 2, 4, 6, 8])
    ax1.set_ylim(0, 9.55)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Pure-kernel rfl scaling (0 axioms)", loc="left", pad=8)

    for xi, v1 in zip(x, eps1):
        ax1.text(xi, v1 + 0.22, f"{v1:.1f}k", ha="center", va="bottom", fontsize=7.0, color=INK)
    # Direct regime annotations in clear open space
    ax1.text(1.5, 2.35, "Monolithic\n(1 core)", ha="center", va="bottom", fontsize=7.0, color=MUTED)
    ax1.text(4.5, 9.25, "Tiled 64×64 (12 workers)", ha="center", va="top", fontsize=7.0, color=COL_BLUE)

    # Panel (b): 9 live production BF16 layers unweighted vs weighted Schur
    layers = op7["payload"]["module2_cert1_production_schur"]["layers"]
    y = np.arange(len(layers))
    ylabels = [short_model_label(r["model_id"], r["shape"]) for r in layers]
    unw = [r["unweighted_spectral_bound"] for r in layers]
    wt = [r["weighted_spectral_bound"] for r in layers]
    ratios = [r["tightening_ratio"] for r in layers]

    h = 0.36
    ax2.barh(y - h / 2, unw, height=h, color=COL_ORANGE, edgecolor=INK, linewidth=0.45,
             label="Unweighted Schur", zorder=3)
    ax2.barh(y + h / 2, wt, height=h, color=COL_BLUE, edgecolor=INK, linewidth=0.45,
             label="Two-sided weighted", zorder=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabels, fontsize=7.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Certified spectral-norm upper bound")
    ax2.set_xticks([0, 50, 100, 150, 200, 250])
    ax2.set_xlim(0, 272)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Nine live BF16 layers (170.66M params)", loc="left", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=7.2)

    for yi, u, rat in zip(y, unw, ratios):
        ax2.text(u + 4.0, yi, f"{rat:.2f}×", ha="left", va="center", fontsize=6.9, color=INK)

    save_fig(fig, "fig2_bf16_scale")


def draw_fig3_blockdiag4_64l(op10: dict[str, Any]) -> None:
    """2-panel 64-layer BlockDiag4 nonlinear crucible."""
    bd = op10["payload"]["blockdiag4_64layer_crucible"]
    regimes = [
        ("Per-block RMSNorm\n+ SiLU", bd["per_block_rmsnorm_blockdiag4_silu"]["protected_fiber_cosine"], COL_TEAL),
        ("Global RMSNorm\n+ 1-hom ReLU", bd["global_rmsnorm_blockdiag4_relu_1hom"]["protected_fiber_cosine"], COL_TEAL),
        ("Global RMSNorm\n+ scale-equiv. SiLU", bd["global_rmsnorm_blockdiag4_silu_scale_equiv"]["protected_fiber_cosine"], COL_TEAL),
        ("Naive global Pre-\nRMSNorm + SiLU", bd["honest_boundary_naive_global_prermsnorm_silu"]["protected_fiber_cosine"], COL_ORANGE),
        ("Unisolated dense\n64L SiLU", bd["unisolated_dense_64l_silu"]["protected_fiber_cosine"], COL_SLATE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.35),
                                   gridspec_kw={"width_ratios": [1.32, 0.9], "wspace": 0.34})

    # Panel (a): Protected-fiber cosine across all 5 regimes
    y = np.arange(len(regimes))
    labels = [r[0] for r in regimes]
    cos_vals = [r[1] for r in regimes]
    cols = [r[2] for r in regimes]

    ax1.barh(y, cos_vals, height=0.58, color=cols, edgecolor=INK, linewidth=0.5, zorder=3)
    ax1.axvline(1.0, color=INK, linestyle="--", linewidth=0.7, zorder=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlim(0, 1.18)
    ax1.set_xlabel("Protected-fiber cosine after 64 nonlinear layers")
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Protected-fiber ray cosine (5.0σ off-fiber kick)", loc="left", pad=8)

    for yi, val in zip(y, cos_vals):
        lbl = "1.000" if abs(val - 1.0) < 1e-9 else f"{val:.3f}"
        ax1.text(val + 0.02, yi, lbl, ha="left", va="center", fontsize=7.4, color=INK)

    # Panel (b): Recorded L2 cross-fiber bleed for the 3 raw-vector regimes
    bleed_items = [
        ("Per-block\nRMSNorm + SiLU", bd["per_block_rmsnorm_blockdiag4_silu"]["cross_fiber_bleed_l2"], COL_TEAL),
        ("Naive global\nPre-RMS + SiLU", bd["honest_boundary_naive_global_prermsnorm_silu"]["cross_fiber_bleed_l2"], COL_ORANGE),
        ("Unisolated dense\n64L SiLU", bd["unisolated_dense_64l_silu"]["cross_fiber_bleed_l2"], COL_SLATE),
    ]
    xb = np.arange(len(bleed_items))
    b_vals = [b[1] for b in bleed_items]
    b_cols = [b[2] for b in bleed_items]

    ax2.bar(xb, b_vals, width=0.54, color=b_cols, edgecolor=INK, linewidth=0.5, zorder=3)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bleed_items], fontsize=7.5)
    ax2.set_yticks([0, 5, 10, 15, 20, 25])
    ax2.set_ylim(0, 25.5)
    ax2.set_ylabel("Cross-fiber L2 bleed")
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Cross-fiber L2 bleed (raw-state regimes)", loc="left", pad=8)

    for xi, val in zip(xb, b_vals):
        lbl = "0.00" if val == 0.0 else f"{val:.2f}"
        ax2.text(xi, val + 0.6, lbl, ha="center", va="bottom", fontsize=7.5, color=INK)

    save_fig(fig, "fig3_blockdiag4_64l")


def draw_fig4_deepz_live(op10: dict[str, Any]) -> None:
    """2-panel live DeepZ zonotope chaining vs naive multiplicative product."""
    zm = op10["payload"]["zonotope_live_models_crucible"]
    iqc = op10["payload"]["iqc_64layer_crucible"]["dissipative_64l_glass_brain"]

    configs = [
        ("64L IQC\nSiLU", float(np.log10(iqc["naive_spectral_prod_64l"])),
         float(np.log10(np.sqrt(iqc["certified_iqc_energy_gain_64l"]))), None, None),
        ("Qwen3-Emb\n28L, 1e-5",
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-5"]["naive_multiplicative_log10_radius"],
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-5"]["deepz_log10_radius"],
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-5"]["orders_of_magnitude_tighter"],
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-5"]["max_actual_over_bound_ratio"]),
        ("Qwen3-Emb\n28L, 1e-4",
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-4"]["naive_multiplicative_log10_radius"],
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-4"]["deepz_log10_radius"],
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-4"]["orders_of_magnitude_tighter"],
         zm["qwen3_embedding_0_6b_28L"]["r0_1e-4"]["max_actual_over_bound_ratio"]),
        ("SmolLM2\n32L, 1e-5",
         zm["smollm2_360m_32L"]["r0_1e-5"]["naive_multiplicative_log10_radius"],
         zm["smollm2_360m_32L"]["r0_1e-5"]["deepz_log10_radius"],
         zm["smollm2_360m_32L"]["r0_1e-5"]["orders_of_magnitude_tighter"],
         zm["smollm2_360m_32L"]["r0_1e-5"]["max_actual_over_bound_ratio"]),
        ("SmolLM2\n32L, 1e-4",
         zm["smollm2_360m_32L"]["r0_1e-4"]["naive_multiplicative_log10_radius"],
         zm["smollm2_360m_32L"]["r0_1e-4"]["deepz_log10_radius"],
         zm["smollm2_360m_32L"]["r0_1e-4"]["orders_of_magnitude_tighter"],
         zm["smollm2_360m_32L"]["r0_1e-4"]["max_actual_over_bound_ratio"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6),
                                   gridspec_kw={"width_ratios": [1.32, 0.92], "wspace": 0.34})

    # Panel (a): log10 naive vs certified bound radius
    x = np.arange(len(configs))
    naive_log = [c[1] for c in configs]
    cert_log = [c[2] for c in configs]
    w = 0.35
    ax1.bar(x - w / 2, naive_log, width=w, color=COL_ORANGE, edgecolor=INK, linewidth=0.5,
            label="Naive spectral product", zorder=3)
    ax1.bar(x + w / 2, cert_log, width=w, color=COL_BLUE, edgecolor=INK, linewidth=0.5,
            label="IQC (Lean) / DeepZ (host + hull)", zorder=3)
    ax1.axhline(0.0, color=INK, linewidth=0.7, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in configs], fontsize=7.0)
    ax1.set_yticks([0, 40, 80, 120, 160])
    ax1.set_ylim(-14, 188)
    ax1.set_ylabel("log10(amplitude gain or output radius)")
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Exponential blow-up vs certified chaining", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=7.2)

    for xi, nv, cv, oom in zip(x, naive_log, cert_log, [c[3] for c in configs]):
        gap = nv - cv if oom is None else oom
        tag = f"−{gap:.1f}\nOOMs"
        ax1.text(xi, nv + 4.5, tag, ha="center", va="bottom", fontsize=6.7, color=INK)

    # Panel (b): Live tightness max(actual/bound) across 100 perturbations/config
    live = [c for c in configs if c[4] is not None]
    xl = np.arange(len(live))
    ratios = [c[4] for c in live]
    ax2.bar(xl, ratios, width=0.52, color=COL_TEAL, edgecolor=INK, linewidth=0.5, zorder=3)
    ax2.axhline(1.0, color=COL_ORANGE, linestyle="--", linewidth=0.9, zorder=4)
    ax2.text(-0.38, 1.02, "Escape wall (1.0)", ha="left", va="bottom", fontsize=7.0, color=COL_ORANGE)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([c[0] for c in live], fontsize=7.1)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("max(actual / bound) over 100 trials")
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Live tightness (0/100 escapes each)", loc="left", pad=8)

    for xi, rv in zip(xl, ratios):
        ax2.text(xi, rv - 0.055, f"{rv:.3f}", ha="center", va="top", fontsize=7.2, color="#ffffff")

    save_fig(fig, "fig4_deepz_live")


def write_macros(op7: dict[str, Any], op10: dict[str, Any]) -> None:
    p7 = op7["payload"]
    p10 = op10["payload"]
    t7_r1 = op7["timing_telemetry_run1"]
    t7_r2 = op7["timing_telemetry_run2"]
    l1 = p7["module1_lean_formalization"]
    l2 = p10["lean_formal_suite"]
    layers9 = p7["module2_cert1_production_schur"]["layers"]
    ratios = [r["tightening_ratio"] for r in layers9]
    pps1 = [r["params_per_second"] for r in t7_r1["production_schur_layer_timings"]]
    pps2 = [r["params_per_second"] for r in t7_r2["production_schur_layer_timings"]]
    flux_r1 = t7_r1["production_schur_layer_timings"][-1]["lean_checker_seconds"]
    flux_r2 = t7_r2["production_schur_layer_timings"][-1]["lean_checker_seconds"]
    kscale1 = t7_r1["pure_kernel_scaling_timings"]

    iqc = p10["iqc_64layer_crucible"]["dissipative_64l_glass_brain"]
    fern = p10["iqc_64layer_crucible"]["kl_fern_64l_limit_cycle_negative_control"]["empirical_oscillation"]
    bd = p10["blockdiag4_64layer_crucible"]
    zm = p10["zonotope_live_models_crucible"]
    sm5 = zm["smollm2_360m_32L"]["r0_1e-5"]
    sm4 = zm["smollm2_360m_32L"]["r0_1e-4"]
    qw5 = zm["qwen3_embedding_0_6b_28L"]["r0_1e-5"]
    qw4 = zm["qwen3_embedding_0_6b_28L"]["r0_1e-4"]

    total_thms = l1["total_public_theorems"] + l2["audited_theorem_count"]
    macros = [
        ("PaperID", "deixiv:2026.0023"),
        ("LeanVersion", "Lean~4.37.1"),
        ("OPSevenThms", str(l1["total_public_theorems"])),
        ("OPTenThms", str(l2["audited_theorem_count"])),
        ("TotalThms", str(total_thms)),
        ("TotalZeroAxWitnesses", str(5 + l2["zero_axiom_witness_count"])),
        ("TotalParams", fmt_int(p7["module2_cert1_production_schur"]["total_certified_bf16_parameters"])),
        ("TotalParamsM", f"{p7['module2_cert1_production_schur']['total_certified_bf16_parameters']/1e6:.2f}M"),
        ("LayerCount", str(p7["module2_cert1_production_schur"]["layer_count"])),
        ("MinTighten", f"{min(ratios):.2f}"),
        ("MaxTighten", f"{max(ratios):.2f}"),
        ("FluxTimeRunOne", f"{flux_r1:.2f}"),
        ("FluxTimeRunTwo", f"{flux_r2:.2f}"),
        ("ThroughputMinM", f"{min(pps1)/1e6:.1f}"),
        ("ThroughputMaxM", f"{max(pps1)/1e6:.1f}"),
        ("ThroughputTwoMinM", f"{min(pps2)/1e6:.1f}"),
        ("ThroughputTwoMaxM", f"{max(pps2)/1e6:.1f}"),
        ("KernFiveTwelveSec", f"{kscale1[-1]['wall_seconds']:.2f}"),
        ("KernTwoFiftySixSec", f"{kscale1[-2]['wall_seconds']:.2f}"),
        ("KernOneTwentyEightSec", f"{kscale1[3]['wall_seconds']:.2f}"),
        ("KernPeakRateK", f"{kscale1[-1]['entries_per_second']/1000:.2f}"),
        ("MasterCompBound", f"{p7['module1_kernel_witnesses_metadata']['coarse_4096_composed_spectral_bound']:.2f}"),
        ("BlockDiagOffdiag", fmt_int(p7["module4_cert3_blockdiag4_zero_bleed"]["offdiag_total"])),
        ("BlockDiagTime", f"{t7_r1['blockdiag4_full_seconds']:.2f}"),
        ("IQCSpecProd", f"{iqc['naive_spectral_prod_64l']:,.2f}"),
        ("IQCCertGain", f"{iqc['certified_iqc_energy_gain_64l']:.1f}"),
        ("IQCMinMargin", fmt_int(iqc["min_gershgorin_margin_across_64_layers"])),
        ("IQCBindLayer", str(iqc["binding_layer_index"])),
        ("IQCPairsTested", str(iqc["empirical_silu_64l"]["pairs_tested"])),
        ("FernStepRes", f"{fern['step1_residual_l64']:.6f}"),
        ("BDNaiveCos", f"{bd['honest_boundary_naive_global_prermsnorm_silu']['protected_fiber_cosine']:.6f}"),
        ("BDNaiveDrift", f"{bd['honest_boundary_naive_global_prermsnorm_silu']['angular_drift_1_minus_cos']:.6f}"),
        ("BDNaiveBleed", f"{bd['honest_boundary_naive_global_prermsnorm_silu']['cross_fiber_bleed_l2']:.6f}"),
        ("BDDenseCos", f"{bd['unisolated_dense_64l_silu']['protected_fiber_cosine']:.6f}"),
        ("BDDenseBleed", f"{bd['unisolated_dense_64l_silu']['cross_fiber_bleed_l2']:.6f}"),
        ("SmolFiveOOM", f"{sm5['orders_of_magnitude_tighter']:.1f}"),
        ("SmolFourOOM", f"{sm4['orders_of_magnitude_tighter']:.1f}"),
        ("QwenFiveOOM", f"{qw5['orders_of_magnitude_tighter']:.1f}"),
        ("QwenFourOOM", f"{qw4['orders_of_magnitude_tighter']:.1f}"),
        ("SmolFiveOOMFull", f"{sm5['orders_of_magnitude_tighter']:.3f}"),
        ("SmolFourOOMFull", f"{sm4['orders_of_magnitude_tighter']:.3f}"),
        ("QwenFiveOOMFull", f"{qw5['orders_of_magnitude_tighter']:.3f}"),
        ("QwenFourOOMFull", f"{qw4['orders_of_magnitude_tighter']:.3f}"),
        ("SmolFiveRatio", f"{sm5['max_actual_over_bound_ratio']:.6f}"),
        ("SmolFourRatio", f"{sm4['max_actual_over_bound_ratio']:.6f}"),
        ("QwenFiveRatio", f"{qw5['max_actual_over_bound_ratio']:.6f}"),
        ("QwenFourRatio", f"{qw4['max_actual_over_bound_ratio']:.6f}"),
        ("SmolParity", f"{sm5['hf_float64_parity_max_diff']*1e6:.3f}\\times 10^{{-6}}"),
        ("QwenParity", f"{qw5['hf_float64_parity_max_diff']*1e6:.3f}\\times 10^{{-6}}"),
        ("OPSevenSHA", op7["canonical_sha256"][:16]),
        ("OPTenSHA", op10["canonical_sha256"][:16]),
    ]
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_and_bib(op7: dict[str, Any], op10: dict[str, Any], summary_sha: str) -> None:
    p7 = op7["payload"]
    p10 = op10["payload"]
    zm = p10["zonotope_live_models_crucible"]
    meta = {
        "id": "2026.0023",
        "deixiv_id": "deixiv:2026.0023",
        "volume": 2,
        "title": "Formal Nonlinear Certification at Depth: BF16 Scale Certificates and 64-Layer DeepZ Zonotope Chaining",
        "short_title": "BF16 Scale & 64-Layer DeepZ Certification",
        "author": "dei",
        "handle": "@parcadei",
        "date": "2026-12-20",
        "license": "MIT",
        "category": "cs.LG",
        "tags": [
            "lean4",
            "formal-verification",
            "bfloat16",
            "zonotopes",
            "integral-quadratic-constraints",
            "rmsnorm",
            "holonomy-isolation",
        ],
        "lean_toolchain": "4.37.1",
        "lean_theorem_count": 250,
        "lean_sorry_count": 0,
        "lean_custom_axiom_count": 0,
        "receipts_sha256": summary_sha,
        "source_receipts_canonical_sha256": {
            "op7": op7["canonical_sha256"],
            "op10": op10["canonical_sha256"],
        },
        "source_receipts_file_sha256": {
            "op7": sha256_file(DATA_DIR / "op7_receipt.json"),
            "op10": sha256_file(DATA_DIR / "op10_receipt.json"),
        },
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "metrics": {
            "lean_theorem_count": 250,
            "lean_op7_theorems": p7["module1_lean_formalization"]["total_public_theorems"],
            "lean_op10_theorems": p10["lean_formal_suite"]["audited_theorem_count"],
            "zero_axiom_witnesses": 10,
            "certified_bf16_params": p7["module2_cert1_production_schur"]["total_certified_bf16_parameters"],
            "certified_live_layers": p7["module2_cert1_production_schur"]["layer_count"],
            "bf16_negative_controls_rejected": "7/7",
            "iqc_tamper_controls_rejected": "4/4",
            "iqc_64l_certified_gain": 1.0,
            "iqc_64l_naive_spectral_product": 1273089.33418584,
            "smollm2_32l_oom_tighter_1e5": zm["smollm2_360m_32L"]["r0_1e-5"]["orders_of_magnitude_tighter"],
            "smollm2_32l_oom_tighter_1e4": zm["smollm2_360m_32L"]["r0_1e-4"]["orders_of_magnitude_tighter"],
            "qwen3_28l_oom_tighter_1e5": zm["qwen3_embedding_0_6b_28L"]["r0_1e-5"]["orders_of_magnitude_tighter"],
            "qwen3_28l_oom_tighter_1e4": zm["qwen3_embedding_0_6b_28L"]["r0_1e-4"]["orders_of_magnitude_tighter"],
            "deepz_live_escapes": "0/400",
            "global_prerms_silu_64l_cosine": p10["blockdiag4_64layer_crucible"]["honest_boundary_naive_global_prermsnorm_silu"]["protected_fiber_cosine"],
        },
    }
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bib = (
        "@misc{companion2026nonlinear64,\n"
        "  author       = {dei},\n"
        "  title        = {Formal Nonlinear Certification at Depth: BF16 Scale Certificates and 64-Layer DeepZ Zonotope Chaining},\n"
        "  year         = {2026},\n"
        "  month        = dec,\n"
        "  howpublished = {deixiv:2026.0023},\n"
        "  note         = {MIT License; Lean 4.37.1 formalization (250 theorems, 0 sorry, 0 custom axioms)}\n"
        "}\n"
    )
    (WEB_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def main() -> None:
    op7_path = DATA_DIR / "op7_receipt.json"
    op10_path = DATA_DIR / "op10_receipt.json"
    op7 = json.loads(op7_path.read_text(encoding="utf-8"))
    op10 = json.loads(op10_path.read_text(encoding="utf-8"))

    summary = {
        "paper_id": "deixiv:2026.0023",
        "op7_canonical_sha256": op7["canonical_sha256"],
        "op7_file_sha256": sha256_file(op7_path),
        "op7_verify_twice_identical": op7["verify_twice_identical"],
        "op10_canonical_sha256": op10["canonical_sha256"],
        "op10_file_sha256": sha256_file(op10_path),
        "op10_verify_twice_identical": op10["verify_twice_identical"],
        "total_lean_theorems": (
            op7["payload"]["module1_lean_formalization"]["total_public_theorems"]
            + op10["payload"]["lean_formal_suite"]["audited_theorem_count"]
        ),
        "total_zero_axiom_witnesses": 10,
        "certified_bf16_parameters": op7["payload"]["module2_cert1_production_schur"]["total_certified_bf16_parameters"],
        "certified_live_layers": op7["payload"]["module2_cert1_production_schur"]["layer_count"],
    }
    receipts_path = DATA_DIR / "receipts.json"
    receipts_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_sha = sha256_file(receipts_path)

    write_macros(op7, op10)
    draw_fig1_pipeline()
    draw_fig2_bf16_scale(op7)
    draw_fig3_blockdiag4_64l(op10)
    draw_fig4_deepz_live(op10)
    write_metadata_and_bib(op7, op10, summary_sha)


if __name__ == "__main__":
    main()

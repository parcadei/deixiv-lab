"""Generate LaTeX macros, vector PDF figures, web PNGs, metadata, and citation.

Single-source-of-truth pipeline reading strictly from:
  code/data/v3_3_world_model_surgery_receipt.json
  code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json
  code/lean/WorldModelSurgery.lean
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "v3_3_world_model_surgery_receipt.json"
FRONTIER_PATH = ROOT / "code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json"
LEAN_PATH = ROOT / "code" / "lean" / "WorldModelSurgery.lean"
FIG_DIR = ROOT / "paper" / "figures"
DEIXIV_DIR = ROOT / "deixiv"
MACROS_PATH = ROOT / "paper" / "generated_macros.tex"
METADATA_PATH = DEIXIV_DIR / "metadata.json"
CITATION_PATH = DEIXIV_DIR / "citation.bib"

# Restrained colorblind-safe Okabe-Ito-derived palette.
C_BLACK = "#000000"
C_DARK = "#262626"
C_GRAY = "#666666"
C_LIGHT = "#d9d9d9"
C_BLUE = "#1b76d2"
C_TERRA = "#c85a32"
C_INDIGO = "#483e8c"
C_TEAL = "#2d6a4f"


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.edgecolor": C_BLACK,
        "axes.linewidth": 0.75,
        "xtick.color": C_BLACK,
        "ytick.color": C_BLACK,
        "text.color": C_BLACK,
        "axes.labelcolor": C_BLACK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(fig: plt.Figure, stem: str, web_name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(DEIXIV_DIR / web_name, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str = "#ffffff",
    edgecolor: str = C_BLACK,
    lw: float = 0.85,
    fontsize: float = 8.0,
) -> None:
    rect = Rectangle(
        (x - w / 2, y - h / 2),
        w,
        h,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=C_BLACK, zorder=4)


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_BLACK,
    ls: str = "-",
    lw: float = 0.9,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=9.5,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=2.0,
        shrinkB=2.0,
        zorder=2,
    )
    ax.add_patch(arr)


def make_fig1_intervention_square() -> None:
    """Two-panel vector diagram: intervention square and GL(d) pullback."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.72), gridspec_kw={"wspace": 0.12})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 11.4)
        ax.set_ylim(0, 5.4)
        ax.axis("off")

    # Panel (a): Commutative counterfactual intervention square
    ax1.text(0.15, 5.18, "(a) Counterfactual intervention square", fontsize=8.6, ha="left", va="top")
    _draw_node(ax1, 2.05, 3.80, 3.40, 0.92, "Latent h\n(state s, tag t)", "#f5f5f5", fontsize=7.4)
    _draw_node(ax1, 9.00, 3.80, 3.90, 0.92, "Edited latent\n" + r"$\sigma(h, s') = (s', t)$", "#eef4fb", edgecolor=C_BLUE, fontsize=7.4)
    _draw_node(ax1, 2.05, 1.48, 3.40, 0.92, "Target state\ns' (new)", "#f5f5f5", fontsize=7.4)
    _draw_node(ax1, 9.00, 1.48, 3.90, 0.92, "Decoded output\n" + r"$T_a(s')$ vs. $T_a(s)$", "#fdf3ef", edgecolor=C_TERRA, fontsize=7.4)

    _draw_arrow(ax1, (3.80, 3.80), (6.98, 3.80), color=C_BLUE)
    ax1.text(5.39, 4.02, r"surgery $\sigma(\cdot, s')$", ha="center", va="bottom", fontsize=7.2, color=C_BLUE)

    _draw_arrow(ax1, (2.05, 3.30), (2.05, 1.98), color=C_GRAY, ls="--")
    ax1.text(1.86, 2.64, "replace\nstate", ha="right", va="center", fontsize=6.9, color=C_GRAY)

    _draw_arrow(ax1, (3.80, 1.48), (6.98, 1.48), color=C_BLACK)
    ax1.text(5.39, 1.68, r"true law $T_a(s')$", ha="center", va="bottom", fontsize=7.2)

    _draw_arrow(ax1, (9.00, 3.30), (9.00, 1.98), color=C_BLACK)
    ax1.text(9.20, 2.64, r"Dec $\circ\ F_a$", ha="left", va="center", fontsize=7.2)

    ax1.text(
        5.65, 0.38,
        "Causal: " + r"$\mathrm{Dec}(F_a(\sigma(h,s'))) = T_a(s')$" + " (defect 0)\n"
        + "Shortcut: returns " + r"$T_a(s)$" + " from tag t (defect > 0)",
        ha="center", va="center", fontsize=6.8, color=C_DARK,
        bbox=dict(boxstyle="square,pad=0.35", facecolor="#f8f8f8", edgecolor=C_LIGHT, linewidth=0.7),
    )

    # Panel (b): GL(d) gauge pullback conjugation
    ax2.text(0.15, 5.18, "(b) GL(d) basis change & pullback", fontsize=8.6, ha="left", va="top")
    _draw_node(ax2, 2.05, 3.80, 3.55, 0.92, "Original h\n" + r"projector $P = QQ^\mathsf{T}$", "#f5f5f5", fontsize=7.4)
    _draw_node(ax2, 9.05, 3.80, 3.80, 0.92, "Sheared h' = Gh\n" + r"$P_G = G P G^{-1}$", "#f2f0fa", edgecolor=C_INDIGO, fontsize=7.4)
    _draw_node(ax2, 2.05, 1.48, 3.55, 0.92, "Edited h*\nvia P", "#f5f5f5", fontsize=7.4)
    _draw_node(ax2, 9.05, 1.48, 3.80, 0.92, "Edited h'* = Gh*\n" + r"via $P_G$ (exact)", "#eef6f2", edgecolor=C_TEAL, fontsize=7.4)

    _draw_arrow(ax2, (3.88, 3.80), (7.08, 3.80), color=C_INDIGO)
    ax2.text(5.48, 4.02, "invertible G", ha="center", va="bottom", fontsize=7.2, color=C_INDIGO)

    _draw_arrow(ax2, (2.05, 3.30), (2.05, 1.98), color=C_BLACK)
    ax2.text(1.86, 2.64, "surgery\nP", ha="right", va="center", fontsize=7.0)

    _draw_arrow(ax2, (9.05, 3.30), (9.05, 1.98), color=C_TEAL)
    ax2.text(9.25, 2.64, "pullback\n" + r"$P_G$", ha="left", va="center", fontsize=7.0, color=C_TEAL)

    _draw_arrow(ax2, (3.88, 1.48), (7.08, 1.48), color=C_INDIGO)
    ax2.text(5.48, 1.68, "apply G", ha="center", va="bottom", fontsize=7.2, color=C_INDIGO)

    ax2.text(
        5.65, 0.38,
        "Pullback drift " + r"$\leq 2.132\times 10^{-14}$" + " (defect preserved)\n"
        + "Naive proj. drift: 0.0455–0.2192; disp.: 16.7–70.2 (GL)",
        ha="center", va="center", fontsize=6.8, color=C_DARK,
        bbox=dict(boxstyle="square,pad=0.35", facecolor="#f8f8f8", edgecolor=C_LIGHT, linewidth=0.7),
    )

    _save(fig, "fig1_intervention_square", "fig1.png")


def make_fig2_domain1_separation(d1: dict[str, Any]) -> None:
    """Two-panel figure: (a) Domain 1 regime bars, (b) layer/position profile."""
    models = d1["models"]
    causal = [m for m in models if m["regime"] == "causal"]
    shortcut = [m for m in models if m["regime"] == "shortcut"]

    labels = [
        "ID\nacc.",
        "Probe\neval",
        "Post-\nsurg.",
        "Surg.\ncomm.",
        "Norm-\nmatch",
        "Rand.\nctrl",
        "OOD\ndecorr.",
    ]
    c_vals = [
        statistics.mean(m["id_acc"] for m in causal),
        statistics.mean(m["probe_acc_eval"] for m in causal),
        statistics.mean(m["post_surgery_probe_acc"] for m in causal),
        statistics.mean(m["commutation_rate"] for m in causal),
        statistics.mean(m["norm_matched_commutation_rate"] for m in causal),
        statistics.mean(m["random_subspace_commutation_rate"] for m in causal),
        statistics.mean(m["ood_decorrelated_acc"] for m in causal),
    ]
    s_vals = [
        statistics.mean(m["id_acc"] for m in shortcut),
        statistics.mean(m["probe_acc_eval"] for m in shortcut),
        statistics.mean(m["post_surgery_probe_acc"] for m in shortcut),
        statistics.mean(m["commutation_rate"] for m in shortcut),
        statistics.mean(m["norm_matched_commutation_rate"] for m in shortcut),
        statistics.mean(m["random_subspace_commutation_rate"] for m in shortcut),
        statistics.mean(m["ood_decorrelated_acc"] for m in shortcut),
    ]
    c_min = min(m["random_subspace_commutation_rate"] for m in causal)
    c_max = max(m["random_subspace_commutation_rate"] for m in causal)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28}
    )

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, c_vals, width=w, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.55, label="Causal (n = 6)")
    ax1.bar(x + w / 2, s_vals, width=w, color=C_TERRA, edgecolor=C_BLACK, linewidth=0.55, label="Shortcut (n = 6)")
    # Range whisker on causal random subspace control
    ax1.plot([5 - w / 2, 5 - w / 2], [c_min, c_max], color=C_BLACK, linewidth=1.0, zorder=5)
    ax1.plot([5 - w / 2 - 0.08, 5 - w / 2 + 0.08], [c_min, c_min], color=C_BLACK, linewidth=0.9, zorder=5)
    ax1.plot([5 - w / 2 - 0.08, 5 - w / 2 + 0.08], [c_max, c_max], color=C_BLACK, linewidth=0.9, zorder=5)

    # Direct annotation of subspace specificity gap
    ax1.annotate(
        "+0.630",
        xy=(5 - w / 2, c_vals[5] + 0.03),
        xytext=(5 - w / 2, 0.72),
        ha="center",
        va="bottom",
        fontsize=7.3,
        color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.7),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylim(0, 1.16)
    ax1.set_ylabel("Mean rate (fraction)")
    ax1.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.01))
    ax1.set_title("(a) Causal vs. shortcut metrics (12 Transformers)", loc="left", fontsize=8.6, pad=10)

    # Panel (b): Site-specificity profile across (layer, position)
    slots = ["layer0_pos1", "layer1_pos1", "layer2_pos1", "layer2_pos3"]
    slot_names = ["L0\nstate", "L1*\nstate", "L2\nstate", "L2\nquery"]
    prof_c = [d1["layer_profile_summary"]["causal"][s]["commutation_rate"] for s in slots]
    prof_s = [d1["layer_profile_summary"]["shortcut"][s]["commutation_rate"] for s in slots]
    prof_rand = [d1["layer_profile_summary"]["causal"][s]["random_subspace_commutation_rate"] for s in slots]

    xs = np.arange(len(slots))
    ax2.plot(xs, prof_c, marker="o", ms=5.0, lw=1.4, color=C_BLUE, label="Causal (probe)")
    ax2.plot(xs, prof_rand, marker="^", ms=4.5, lw=1.0, ls="--", color=C_INDIGO, label="Causal (random)")
    ax2.plot(xs, prof_s, marker="s", ms=4.5, lw=1.3, color=C_TERRA, label="Shortcut (probe)")

    ax2.annotate(
        "unreachable",
        xy=(2.0, 0.03),
        xytext=(1.78, 0.48),
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=C_GRAY,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.6),
        bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(slot_names, fontsize=7.5)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylim(-0.05, 1.12)
    ax2.set_ylabel("Commutation rate")
    ax2.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.1)
    ax2.set_title("(b) Site-specificity across slots", loc="left", fontsize=8.6, pad=8)

    _save(fig, "fig2_domain1_separation", "fig2.png")


def make_fig3_gauge_invariance(d1: dict[str, Any], d2: dict[str, Any]) -> None:
    """Log-scale invariance certificate across Domain 1 and all 4 Domain 2 LLMs."""
    names = ["D1\nTransformer\n(rank 35)", "distilgpt2\n(d=768)", "gpt2\n(d=768)", "SmolLM2\n360M", "Qwen3-Emb\n0.6B"]
    d1_gl = d1["gauge_invariance"]["general_linear"]
    d1_or = d1["gauge_invariance"]["orthogonal_rotation"]
    m_keys = ["distilgpt2", "gpt2", "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen3-Embedding-0.6B"]

    od_eq = [d1_or["max_equivariance_diff"]] + [d2["models"][k]["machinery_checks"]["orth_rotation_check"]["max_equivariance_diff"] for k in m_keys]
    gl_eq = [d1_gl["max_pullback_equivariance_diff"]] + [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["max_pullback_equivariance_diff"] for k in m_keys]
    naive_p = [d1_gl["naive_euclid_projector_drift"]] + [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["naive_euclid_projector_drift"] for k in m_keys]
    raw_l2 = [d1_gl["raw_coord_l2_shift"]] + [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["raw_coord_l2_shift"] for k in m_keys]

    fig, ax = plt.subplots(figsize=(6.9, 2.65))
    x = np.arange(len(names))
    w = 0.20
    ax.bar(x - 1.5 * w, gl_eq, width=w, color=C_TEAL, edgecolor=C_BLACK, linewidth=0.5, label="GL(d) pullback equivariance diff")
    ax.bar(x - 0.5 * w, od_eq, width=w, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.5, label="O(d) rotation equivariance diff")
    ax.bar(x + 0.5 * w, naive_p, width=w, color=C_INDIGO, edgecolor=C_BLACK, linewidth=0.5, label="Naive Euclidean projector drift")
    ax.bar(x + 1.5 * w, raw_l2, width=w, color=C_TERRA, edgecolor=C_BLACK, linewidth=0.5, label=r"Mean coord. displacement ($GL$)")

    ax.axhline(1e-6, color=C_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax.text(
        -0.46, 2.2e-6, r"tolerance $10^{-6}$", ha="left", va="bottom", fontsize=6.9, color=C_GRAY,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9),
    )

    ax.set_yscale("log")
    ax.set_ylim(1e-16, 5e2)
    ax.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e0, 1e2])
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.8)
    ax.set_ylabel("Magnitude (log scale)")
    ax.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, fontsize=7.6)

    _save(fig, "fig3_gauge_invariance", "fig3.png")


def make_fig4_domain2_llms(d2: dict[str, Any]) -> None:
    """Two-panel Domain 2 LLM figure: Frame B contrast + Frame A/B margin shifts."""
    models = [
        ("distilgpt2", "distilgpt2\n(82M)"),
        ("gpt2", "gpt2\n(124M)"),
        ("HuggingFaceTB/SmolLM2-360M", "SmolLM2\n(360M)"),
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Emb\n(0.6B)"),
    ]
    # Pick the best reachable Frame B probe layer per model (tie-break: highest |dM|).
    fb_zs, fb_prb, fb_flip, fb_base_m, fb_dm, fb_denom = [], [], [], [], [], []
    fa_zs, fa_max_dm = [], []
    n_eval_b = int(d2["scenarios"]["container_transfer"]["n_eval_pairs_frame_b"])
    for mid, _ in models:
        ct = d2["models"][mid]["scenarios"]["container_transfer"]
        fa_zs.append(ct["diagnostics"]["zero_shot_acc"])
        reach = [r for r in ct["layers"] if r["is_reachable_layer"]]
        best_fb = max(reach, key=lambda r: (r["frame_b_probe_acc"], abs(r["frame_b_mean_surgery_margin_shift"])))
        fb_zs.append(best_fb["frame_b_zero_shot_acc"])
        fb_prb.append(best_fb["frame_b_probe_acc"])
        fb_flip.append(best_fb["frame_b_flip_to_donor_rate"])
        fb_denom.append(round(best_fb["frame_b_zero_shot_acc"] * n_eval_b))
        fb_base_m.append(abs(best_fb["frame_b_mean_logit_margin"]))
        fb_dm.append(abs(best_fb["frame_b_mean_surgery_margin_shift"]))
        fa_max_dm.append(max(abs(r["mean_surgery_margin_shift"]) for r in reach))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.30}
    )

    x = np.arange(len(models))
    w = 0.25
    ax1.bar(x - w, fa_zs, width=w, color=C_GRAY, edgecolor=C_BLACK, linewidth=0.5, label="Frame A zero-shot")
    ax1.bar(x, fb_zs, width=w, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.5, label="Frame B zero-shot")
    ax1.bar(x + w, fb_prb, width=w, color=C_INDIGO, edgecolor=C_BLACK, linewidth=0.5, label="Frame B probe (from A)")
    # Explicit 0/24 flip markers along the baseline
    for xi, fv in zip(x, fb_flip):
        ax1.plot(xi, float(fv), marker="x", ms=5.5, mew=1.3, color=C_TERRA, clip_on=False, zorder=5)
    max_flip = max(fb_flip)
    solved_indices = [i for i, z in enumerate(fb_zs) if z >= 0.70]
    solved_counts = [f"{round(fb_flip[i] * fb_denom[i])}/{fb_denom[i]}" for i in solved_indices]
    if solved_counts and len(set(solved_counts)) == 1:
        solved_note = f"{solved_counts[0]} on solved B"
    else:
        solved_note = ", ".join(solved_counts) + " on solved B" if solved_counts else "no solved B"
    flip_label = f"cond. flip = {max_flip:.3f}\n({solved_note})"
    ax1.text(
        2.50, 0.10, flip_label,
        ha="center", va="bottom", fontsize=6.7, color=C_TERRA,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=C_TERRA, linewidth=0.55, alpha=0.95),
        zorder=6,
    )

    ax1.axhline(0.70, color=C_GRAY, linestyle=":", linewidth=0.9, zorder=4)
    ax1.text(
        -0.43, 0.725, "competence gate 0.70", ha="left", va="bottom", fontsize=6.5, color=C_DARK,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90),
        zorder=5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in models], fontsize=7.6)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Accuracy / transfer rate")
    ax1.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=6.7)
    ax1.set_title("(a) Competence, probe transfer & flips", loc="left", fontsize=8.5, pad=26)

    # Panel (b): Base logit margin vs induced rank-1 surgery margin shift (Frame B)
    wb = 0.34
    ax2.bar(x - wb / 2, fb_base_m, width=wb, color=C_BLUE, edgecolor=C_BLACK, linewidth=0.5, label="|Frame B base margin|")
    ax2.bar(x + wb / 2, fb_dm, width=wb, color=C_TERRA, edgecolor=C_BLACK, linewidth=0.5, label="|Rank-1 surgery Δmargin|")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 5.0)
    ax2.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in models], fontsize=7.4)
    ax2.set_ylabel("Logit margin magnitude (log)")
    ax2.grid(axis="y", color=C_LIGHT, linestyle="--", linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=1, fontsize=6.8)
    ax2.set_title("(b) Frame B margin vs. surgery shift", loc="left", fontsize=8.5, pad=26)

    _save(fig, "fig4_domain2_llms", "fig4.png")


def _tex_sci(value: float, digits: int = 3) -> str:
    """Format a float as clean LaTeX scientific notation (e.g., 1.377\\times 10^{-14})."""
    mantissa, exp = f"{value:.{digits}e}".split("e")
    return f"{mantissa}\\times 10^{{{int(exp)}}}"


def _tex_sci_ceil(value: float, digits: int = 3) -> str:
    """Round a positive upper bound upward at the given significant digits."""
    if value <= 0.0:
        return "0"
    exp = math.floor(math.log10(value))
    scale = 10.0 ** (exp - digits)
    mantissa = math.ceil(value / scale) / (10.0 ** digits)
    if mantissa >= 10.0:
        mantissa /= 10.0
        exp += 1
    return f"{mantissa:.{digits}f}\\times 10^{{{exp}}}"


def _audit_lean_axioms(lean_src: str) -> dict[str, int]:
    """Run Lean --stdin #print axioms over all top-level theorems."""
    thms = re.findall(r"^theorem\s+(\w+)", lean_src, flags=re.M)
    lean_bin = Path.home() / ".elan" / "bin" / "lean"
    check_src = lean_src + "\n" + "\n".join(f"#print axioms {t}" for t in thms)
    proc = subprocess.run([str(lean_bin), "--stdin"], input=check_src, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean axiom audit failed (rc={proc.returncode}): {proc.stderr[:400]}")
    zero_ax = 0
    std_ax = 0
    custom_ax = 0
    for line in proc.stdout.splitlines():
        if re.match(r"'\w+' does not depend on any axioms", line):
            zero_ax += 1
        elif m := re.match(r"'\w+' depends on axioms: \[([^\]]*)\]", line):
            axs = [a.strip() for a in m.group(1).split(",") if a.strip()]
            if all(a in {"propext", "Classical.choice", "Quot.sound"} for a in axs):
                std_ax += 1
            else:
                custom_ax += 1
    if zero_ax + std_ax + custom_ax != len(thms):
        raise RuntimeError("Lean axiom output count mismatch")
    return {
        "theorem_count": len(thms),
        "zero_axiom_count": zero_ax,
        "std_axiom_count": std_ax,
        "custom_axiom_count": custom_ax,
        "sorry_count": len(re.findall(r"\bsorry\b", lean_src)),
        "native_decide_count": len(re.findall(r"\bnative_decide\b", lean_src)),
    }


def write_macros(rcpt: dict[str, Any], lean_src: str, raw_sha: str, lean_sha: str) -> dict[str, Any]:
    d1 = rcpt["domain_1_gridworld_physics"]
    d2 = rcpt["domain_2_pretrained_llms"]
    hl = d1["headline"]
    cfg = d1["config"]
    gl1 = d1["gauge_invariance"]["general_linear"]
    or1 = d1["gauge_invariance"]["orthogonal_rotation"]
    models = d1["models"]
    causal = [m for m in models if m["regime"] == "causal"]
    shortcut = [m for m in models if m["regime"] == "shortcut"]

    smol_ct = d2["models"]["HuggingFaceTB/SmolLM2-360M"]["scenarios"]["container_transfer"]
    qwen_ct = d2["models"]["Qwen/Qwen3-Embedding-0.6B"]["scenarios"]["container_transfer"]
    dist_ct = d2["models"]["distilgpt2"]["scenarios"]["container_transfer"]
    gpt2_ct = d2["models"]["gpt2"]["scenarios"]["container_transfer"]

    smol_l16 = next(r for r in smol_ct["layers"] if r["layer"] == 16)
    qwen_l0 = next(r for r in qwen_ct["layers"] if r["layer"] == 0)
    qwen_l14 = next(r for r in qwen_ct["layers"] if r["layer"] == 14)
    qwen_l18 = next(r for r in qwen_ct["layers"] if r["layer"] == 18)

    lean_stats = _audit_lean_axioms(lean_src)
    theorem_count = lean_stats["theorem_count"]
    naive_ps = [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["naive_euclid_projector_drift"] for k in d2["model_ids"]]
    naive_ls = [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["naive_logit_drift"] for k in d2["model_ids"]]
    gl_eqs = [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["max_pullback_equivariance_diff"] for k in d2["model_ids"]]
    gl_logs = [d2["models"][k]["machinery_checks"]["gl_gauge_check"]["max_pullback_logit_diff"] for k in d2["model_ids"]]
    or_eqs = [d2["models"][k]["machinery_checks"]["orth_rotation_check"]["max_equivariance_diff"] for k in d2["model_ids"]]
    pads = [d2["models"][k]["machinery_checks"]["padding_invariance_max_abs_logit_diff"] for k in d2["model_ids"]]
    n_eval_b = int(d2["scenarios"]["container_transfer"]["n_eval_pairs_frame_b"])
    smol_b_base = round(smol_ct["diagnostics"]["frame_b_zero_shot_acc"] * n_eval_b)
    qwen_b_base = round(qwen_ct["diagnostics"]["frame_b_zero_shot_acc"] * n_eval_b)
    smol_b_flips = sum(round(r["frame_b_flip_to_donor_rate"] * smol_b_base) for r in smol_ct["layers"] if r["is_reachable_layer"])
    qwen_b_flips = sum(round(r["frame_b_flip_to_donor_rate"] * qwen_b_base) for r in qwen_ct["layers"] if r["is_reachable_layer"])

    dms_a = [
        r["mean_surgery_margin_shift"]
        for k in d2["model_ids"]
        for sc in d2["models"][k]["scenarios"].values()
        for r in sc["layers"]
    ]
    dms_b = [
        r["frame_b_mean_surgery_margin_shift"]
        for k in d2["model_ids"]
        for r in d2["models"][k]["scenarios"]["container_transfer"]["layers"]
    ]

    frontier = json.loads(FRONTIER_PATH.read_text())["payload"]
    model = frontier["model"]
    frame = frontier["domain_2_pretrained_llms"]["models"][model]["scenarios"]["container_transfer"]
    macros = {
        "ScaleModel": model,
        "ScaleSeed": frontier["seed"],
        "ScaleDevice": frontier["device"],
        "ScalePeak": frontier["ledger"]["measured_peak_bytes"],
        "ScalePairs": frame["n_eval_pairs_frame_b"],
        "ScaleAccuracy": frame["frame_b_zero_shot_acc"],
        "ScaleShift": f"{frame['frame_b_mean_surgery_margin_shift']:+}",
        "ScaleFlip": frame["frame_b_flip_to_donor_rate"],
        "ScaleComm": frame["frame_b_surgery_comm_rate"],
        "ReceiptCanonShaShort": rcpt["canonical_sha256"][:16],
        "ReceiptCanonSha": rcpt["canonical_sha256"],
        "ReceiptFileShaShort": raw_sha[:16],
        "ReceiptFileSha": raw_sha,
        "LeanShaShort": lean_sha[:16],
        "LeanSha": lean_sha,
        "LeanTheoremCount": str(theorem_count),
        "LeanZeroAxiomCount": str(lean_stats["zero_axiom_count"]),
        "LeanStdAxiomCount": str(lean_stats["std_axiom_count"]),
        "DOneModels": str(d1["n_models"]),
        "DOneParams": f"{causal[0]['n_parameters']:,}",
        "DOneCalPairs": str(cfg["n_cal_pairs"]),
        "DOneEvalPairs": str(cfg["n_eval_pairs"]),
        "DOneTotalEpochs": f"{cfg['total_epochs_trained']:,}",
        "DOneCausalEpochsMean": f"{statistics.mean(m['epochs_used'] for m in causal):.1f}",
        "DOneShortcutEpochsMean": f"{statistics.mean(m['epochs_used'] for m in shortcut):.1f}",
        "DOneCausalWeightLTwo": f"{statistics.mean(m['weight_l2'] for m in causal):.2f}",
        "DOneShortcutWeightLTwo": f"{statistics.mean(m['weight_l2'] for m in shortcut):.2f}",
        "DOneCausalActNorm": f"{hl['causal_mean_act_norm']:.3f}",
        "DOneShortcutActNorm": f"{hl['shortcut_mean_act_norm']:.3f}",
        "DOneIdAuroc": f"{hl['id_acc_auroc']:.3f}",
        "DOneProbeAuroc": f"{hl['probe_acc_auroc']:.3f}",
        "DOnePostProbeAuroc": f"{hl['post_surgery_probe_auroc']:.3f}",
        "DOneSurgAuroc": f"{hl['surgery_commutation_auroc']:.3f}",
        "DOneSurgP": f"{hl['surgery_commutation_p_value']:.6f}",
        "DOneNormSurgAuroc": f"{hl['norm_matched_surgery_auroc']:.3f}",
        "DOneActNormAuroc": f"{hl['act_norm_auroc']:.3f}",
        "DOneWeightNormAuroc": f"{hl['weight_norm_auroc']:.3f}",
        "DOneNormScoreCausal": f"{d1['separation']['group_stats']['causal']['norm_score']['mean']:.4f}",
        "DOneNormScoreShortcut": f"{d1['separation']['group_stats']['shortcut']['norm_score']['mean']:.4f}",
        "DOneNormScoreAuroc": f"{d1['separation']['auroc']['norm_score']:.4f}",
        "DOneNormScoreP": f"{d1['separation']['p_value']['norm_score']:.4f}",
        "DOneRandGap": f"{hl['surgery_commutation_gap_over_random']:.4f}",
        "DOneRandMean": f"{statistics.mean(m['random_subspace_commutation_rate'] for m in causal):.4f}",
        "DOneRandMin": f"{min(m['random_subspace_commutation_rate'] for m in causal):.4f}",
        "DOneRandMax": f"{max(m['random_subspace_commutation_rate'] for m in causal):.4f}",
        "DOneOrEqDiff": _tex_sci(or1["max_equivariance_diff"], 3),
        "DOneOrLogitDiff": _tex_sci(or1["max_logit_diff"], 3),
        "DOneOrRawShift": f"{or1['raw_coord_l2_shift']:.3f}",
        "DOneGlEqDiff": _tex_sci(gl1["max_pullback_equivariance_diff"], 3),
        "DOneGlLogitDiff": _tex_sci(gl1["max_pullback_logit_diff"], 3),
        "DOneGlNaiveP": f"{gl1['naive_euclid_projector_drift']:.4f}",
        "DOneGlNaiveL": _tex_sci(gl1["naive_logit_drift"], 2),
        "DOneGlRawShift": f"{gl1['raw_coord_l2_shift']:.3f}",
        "DTwoMaxGlEq": _tex_sci_ceil(max(gl_eqs), 3),
        "DTwoMaxGlLogit": _tex_sci_ceil(max(gl_logs), 3),
        "DTwoMinNaiveP": f"{min(naive_ps):.4f}",
        "DTwoMaxNaiveP": f"{max(naive_ps):.4f}",
        "DTwoMinNaiveL": f"{min(naive_ls):.4f}",
        "DTwoMaxNaiveL": f"{max(naive_ls):.4f}",
        "DTwoMaxOrEq": _tex_sci_ceil(max(or_eqs), 3),
        "DTwoMaxPad": _tex_sci_ceil(max(pads), 3),
        "DTwoDmAMin": f"{min(dms_a):+.4f}",
        "DTwoDmAMax": f"{max(dms_a):+.4f}",
        "DTwoDmBMin": f"{min(dms_b):+.4f}",
        "DTwoDmBMax": f"{max(dms_b):+.4f}",
        "DistZsA": f"{dist_ct['diagnostics']['zero_shot_acc']:.3f}",
        "GptZsA": f"{gpt2_ct['diagnostics']['zero_shot_acc']:.3f}",
        "SmolZsA": f"{smol_ct['diagnostics']['zero_shot_acc']:.3f}",
        "SmolMarginA": f"{smol_ct['diagnostics']['mean_logit_margin']:+.3f}",
        "SmolZsB": f"{smol_ct['diagnostics']['frame_b_zero_shot_acc']:.3f}",
        "SmolMarginB": f"{smol_ct['diagnostics']['frame_b_mean_logit_margin']:+.3f}",
        "SmolLSixteenDmB": f"{smol_l16['frame_b_mean_surgery_margin_shift']:+.4f}",
        "QwenZsA": f"{qwen_ct['diagnostics']['zero_shot_acc']:.3f}",
        "QwenMarginA": f"{qwen_ct['diagnostics']['mean_logit_margin']:+.3f}",
        "QwenZsB": f"{qwen_ct['diagnostics']['frame_b_zero_shot_acc']:.3f}",
        "QwenMarginB": f"{qwen_ct['diagnostics']['frame_b_mean_logit_margin']:+.3f}",
        "QwenLZeroDmB": f"{qwen_l0['frame_b_mean_surgery_margin_shift']:+.4f}",
        "QwenLFourteenDmB": f"{qwen_l14['frame_b_mean_surgery_margin_shift']:+.4f}",
        "QwenLEighteenDmB": f"{qwen_l18['frame_b_mean_surgery_margin_shift']:+.4f}",
    }

    lines = ["% Auto-generated from both code/data receipts. Do not edit by hand."]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    MACROS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "lean_stats": lean_stats,
        "domain2_models_count": len(d2["model_ids"]),
        "domain2_frame_b_flips_smollm2": smol_b_flips,
        "domain2_frame_b_flips_qwen3_emb": qwen_b_flips,
        "domain2_frame_b_zs_smollm2": smol_ct["diagnostics"]["frame_b_zero_shot_acc"],
        "domain2_frame_b_zs_qwen3_emb": qwen_ct["diagnostics"]["frame_b_zero_shot_acc"],
        "paid_gpu_usd_per_hr": rcpt["compute_cost_usd_per_hr"],
    }


def write_metadata_and_citation(rcpt: dict[str, Any], raw_sha: str, lean_sha: str, extra: dict[str, Any]) -> None:
    d1 = rcpt["domain_1_gridworld_physics"]
    hl = d1["headline"]
    ls = extra["lean_stats"]
    metadata = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0028",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0028",
        "lean_custom_axiom_count": ls["custom_axiom_count"],
        "lean_native_decide_count": ls["native_decide_count"],
        "lean_sorry_count": ls["sorry_count"],
        "lean_source_sha256": lean_sha,
        "lean_standard_axiom_count": ls["std_axiom_count"],
        "lean_theorem_count": ls["theorem_count"],
        "lean_zero_axiom_count": ls["zero_axiom_count"],
        "license": "MIT",
        "metrics": {
            "domain1_id_acc_auroc": hl["id_acc_auroc"],
            "domain1_probe_acc_auroc": hl["probe_acc_auroc"],
            "domain1_surgery_commutation_auroc": hl["surgery_commutation_auroc"],
            "domain1_surgery_p_value": round(hl["surgery_commutation_p_value"], 6),
            "domain1_norm_matched_surgery_auroc": hl["norm_matched_surgery_auroc"],
            "domain1_random_subspace_gap": round(hl["surgery_commutation_gap_over_random"], 4),
            "domain1_gl_pullback_diff": d1["gauge_invariance"]["general_linear"]["max_pullback_equivariance_diff"],
            "domain1_gl_naive_projector_drift": round(d1["gauge_invariance"]["general_linear"]["naive_euclid_projector_drift"], 4),
            "domain2_models_count": extra["domain2_models_count"],
            "domain2_frame_b_flips_smollm2": extra["domain2_frame_b_flips_smollm2"],
            "domain2_frame_b_flips_qwen3_emb": extra["domain2_frame_b_flips_qwen3_emb"],
            "domain2_frame_b_zs_smollm2": extra["domain2_frame_b_zs_smollm2"],
            "domain2_frame_b_zs_qwen3_emb": extra["domain2_frame_b_zs_qwen3_emb"],
            "lean_theorem_count": ls["theorem_count"],
            "paid_gpu_usd_per_hr": extra["paid_gpu_usd_per_hr"],
        },
        "receipts": [
            {"path": str(RECEIPT_PATH.relative_to(ROOT)), "sha256": raw_sha},
            {"path": str(FRONTIER_PATH.relative_to(ROOT)), "sha256": _sha256_file(FRONTIER_PATH)},
        ],
        "receipts_canonical_sha256": rcpt["canonical_sha256"],
        "receipts_file_sha256": raw_sha,
        "short_title": "Counterfactual State Surgery",
        "tags": [
            "world-models",
            "causal-abstraction",
            "counterfactual-surgery",
            "shortcut-learning",
            "gauge-invariance",
            "mechanistic-interpretability",
            "lean4",
        ],
        "title": "True Causal World Models vs. Fragmented Shortcuts: Counterfactual State Surgery",
        "volume": 3,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    citation = (
        "@article{dei2026worldmodelsurgery,\n"
        "  author  = {dei},\n"
        "  title   = {True Causal World Models vs. Fragmented Shortcuts: Counterfactual State Surgery},\n"
        "  journal = {DEIXIV},\n"
        "  volume  = {2026.0028},\n"
        "  year    = {2026},\n"
        "  note    = {Canonical receipt SHA-256: " + rcpt["canonical_sha256"] + "}\n"
        "}\n"
    )
    CITATION_PATH.write_text(citation, encoding="utf-8")


def main() -> None:
    _configure_matplotlib()
    rcpt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    lean_src = LEAN_PATH.read_text(encoding="utf-8")
    raw_sha = _sha256_file(RECEIPT_PATH)
    lean_sha = _sha256_file(LEAN_PATH)

    make_fig1_intervention_square()
    make_fig2_domain1_separation(rcpt["domain_1_gridworld_physics"])
    make_fig3_gauge_invariance(rcpt["domain_1_gridworld_physics"], rcpt["domain_2_pretrained_llms"])
    make_fig4_domain2_llms(rcpt["domain_2_pretrained_llms"])

    extra = write_macros(rcpt, lean_src, raw_sha, lean_sha)
    write_metadata_and_citation(rcpt, raw_sha, lean_sha, extra)
    print(f"Generated macros, 4 PDF+PNG figures, metadata.json, citation.bib. lean_theorems={extra['lean_stats']['theorem_count']}")


if __name__ == "__main__":
    main()

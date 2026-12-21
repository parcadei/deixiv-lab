#!/usr/bin/env python3
"""Deterministic artifact generator for deixiv:2026.0008.

Single source of truth: code/data/receipts.json.
Generates:
  - paper/generated_macros.tex
  - paper/generated_tables.tex
  - paper/figures/fig1.pdf .. fig4.pdf (cropped vector PDFs, Arial/Helvetica, pure black ink)
  - deixiv/fig1.png .. fig4.png (300-DPI PNGs for web)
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

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl"))
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code" / "data" / "receipts.json"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

INK = "#000000"
GRAY = "#666666"
GRID = "#d9d9d9"
BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
PURPLE = "#6A51A3"
SLATE = "#444444"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt_sci_tex(val: float, digits: int = 2) -> str:
    """Format positive float conservatively as LaTeX scientific notation."""
    if val == 0.0:
        return r"\ensuremath{0}"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10**exp)
    return rf"\ensuremath{{{mant:.{digits}f}\times 10^{{{exp}}}}}"


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.4,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.hashsalt": "deixiv-2026-0014",
        }
    )


def save_fig(fig: plt.Figure, name: str) -> dict[str, Any]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = DEIXIV_DIR / f"{name}.png"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
        metadata={"CreationDate": None, "ModDate": None, "Creator": "matplotlib", "Producer": "matplotlib"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)
    raw = png_path.read_bytes()
    w = int.from_bytes(raw[16:20], "big")
    h = int.from_bytes(raw[20:24], "big")
    return {"id": name, "file": f"assets/papers/2026.0008/{name}.png", "width": w, "height": h}


def make_fig1(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 1: Cross-model distractor sensitivity (SmolVLA-450M vs pi0_base ~3.5B)."""
    smol = r["m232_smolvla"]["full_input_mean"]
    smol_ratio = r["m232_smolvla"]["distractor_to_position_ratio"]
    pi0 = r["m235_pi0"]["sensitivity"]
    pi0_ratio = pi0["distractor_to_position_ratio"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.45), gridspec_kw={"wspace": 0.34})

    x1 = np.arange(3)
    v1 = [smol["position"], smol["distractor"], smol["instruction"]]
    c1 = [BLUE, VERM, GREEN]
    ax1.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    ax1.bar(x1, v1, width=0.56, color=c1, edgecolor=INK, lw=0.5, zorder=3)
    for xi, val in zip(x1, v1):
        ax1.text(xi, val + 0.32, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax1.set_xticks(x1, ["Target\nposition", "Green\ndistractor", "Language\ninstruction"])
    ax1.set_yticks([0, 3, 6, 9, 12])
    ax1.set_ylim(0, 13.0)
    ax1.set_ylabel("Mean action shift (L2)")
    ax1.set_title("(a) SmolVLA-450M (50x6 norm.)", loc="left", pad=8)
    ax1.text(0.5, 11.4, f"Distractor / Pos. = {smol_ratio:.2f}x", ha="center", fontsize=7.6, color=INK)

    x2 = np.arange(4)
    v2 = [pi0["position"], pi0["distractor"], pi0["color"], pi0["instruction"]]
    c2 = [BLUE, VERM, SLATE, GREEN]
    ax2.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    ax2.bar(x2, v2, width=0.56, color=c2, edgecolor=INK, lw=0.5, zorder=3)
    for xi, val in zip(x2, v2):
        ax2.text(xi, val + 0.38, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax2.set_xticks(x2, ["Target\nposition", "Green\ndistractor", "Target\ncolor", "Language\ninstruction"])
    ax2.set_yticks([0, 4, 8, 12, 16])
    ax2.set_ylim(0, 16.8)
    ax2.set_ylabel("Mean 7-DoF action shift (L2)")
    ax2.set_title(r"(b) $\pi_0$ base, ~3.5B (50x7 unscaled)", loc="left", pad=8)
    ax2.text(1.0, 15.2, f"Distractor / Pos. = {pi0_ratio:.2f}x", ha="center", fontsize=7.6, color=VERM)

    return save_fig(fig, "fig1")


def make_fig2(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 2: Mid-VLM causal patching in pi0 and single-branch displacement in SmolVLA."""
    cp = r["m235_pi0"]["component_causal_patching"]
    sp = r["m232_smolvla"]["patches"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={"wspace": 0.34})

    s_keys = ["VLM_L4", "VLM_L10", "VLM_L16", "ACT_L4", "ACT_L10", "ACT_L16"]
    s_lbls = ["VLM\nL4", "VLM\nL10", "VLM\nL16", "ACT\nL4", "ACT\nL10", "ACT\nL16"]
    pos_v = [cp[k]["position_recovery"] * 100.0 for k in s_keys]
    ins_v = [cp[k]["instruction_recovery"] * 100.0 for k in s_keys]
    x = np.arange(len(s_keys))
    w = 0.36
    ax1.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    ax1.bar(x - w / 2, pos_v, width=w, color=BLUE, edgecolor=INK, lw=0.45, label="Position", zorder=3)
    ax1.bar(x + w / 2, ins_v, width=w, color=VERM, edgecolor=INK, lw=0.45, label="Instruction", zorder=3)
    ax1.axvline(2.5, color=GRAY, ls=":", lw=0.9, zorder=2)
    ax1.text(1.0, 52.0, "PaliGemma", ha="center", va="bottom", fontsize=7.0, color=GRAY)
    ax1.text(4.0, 52.0, "Action Expert", ha="center", va="bottom", fontsize=7.0, color=GRAY)
    ax1.text(1 - w / 2, pos_v[1] + 1.0, f"{pos_v[1]:.1f}", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax1.text(1 + w / 2 + 0.06, ins_v[1] + 1.0, f"{ins_v[1]:.1f}", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax1.text(5 - w / 2, pos_v[5] + 1.0, f"{pos_v[5]:.1f}", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax1.set_xticks(x, s_lbls)
    ax1.set_yticks([0, 10, 20, 30, 40, 50])
    ax1.set_ylim(0, 57)
    ax1.set_ylabel("Clipped recovery (%)")
    ax1.set_title(r"(a) $\pi_0$ donor-to-base recovery", loc="left", pad=19)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2, columnspacing=1.2)

    sm_keys = ["VLM3", "VLM11", "Cross7", "Cross15", "Expert7", "Expert15"]
    sm_lbls = ["VLM\nL3", "VLM\nL11", "Cross\nL7", "Cross\nL15", "Exp.\nL7", "Exp.\nL15"]
    x2 = np.arange(len(sm_keys))
    w2 = 0.25
    ax2.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    ax2.bar(x2 - w2, [sp[k]["position_frac"] * 100.0 for k in sm_keys], width=w2, color=BLUE, edgecolor=INK, lw=0.4, label="Position", zorder=3)
    ax2.bar(x2, [sp[k]["distractor_frac"] * 100.0 for k in sm_keys], width=w2, color=VERM, edgecolor=INK, lw=0.4, label="Distractor", zorder=3)
    ax2.bar(x2 + w2, [sp[k]["instruction_frac"] * 100.0 for k in sm_keys], width=w2, color=GREEN, edgecolor=INK, lw=0.4, label="Instruction", zorder=3)
    ax2.set_xticks(x2, sm_lbls)
    ax2.set_yticks([0, 15, 30, 45, 60])
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Shift vs. full input (%)")
    ax2.set_title("(b) SmolVLA base-to-contrast shift", loc="left", pad=19)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=3, columnspacing=0.8, handletextpad=0.35)

    return save_fig(fig, "fig2")


def make_fig3(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 3: Single-step swap sensitivity (incl. fine proxies) & 160-bit MPFR sigma_1."""
    flow = r["m232_timing_cap"]["timing"]["flow"]
    ddim = r["m232_timing_cap"]["timing"]["ddim"]
    steps = np.arange(10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"wspace": 0.30})

    ax1.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    ax1.plot(steps, [v * 100 for v in flow["share_direction"]], "-o", ms=3.0, lw=1.25, color=BLUE, label="Flow dir.")
    ax1.plot(steps, [v * 100 for v in flow["share_path"]], "-s", ms=2.8, lw=1.15, color=GREEN, label="Flow path")
    ax1.plot(steps, [v * 100 for v in flow["share_fine"]], "-d", ms=2.8, lw=1.05, color="#56B4E9", label="Flow fine")
    ax1.plot(steps, [v * 100 for v in ddim["share_direction"]], "--o", ms=3.0, lw=1.25, color=VERM, label="DDIM dir.")
    ax1.plot(steps, [v * 100 for v in ddim["share_path"]], "--^", ms=3.2, lw=1.15, color=PURPLE, label="DDIM path")
    ax1.plot(steps, [v * 100 for v in ddim["share_fine"]], "--v", ms=2.8, lw=1.05, color=SLATE, label="DDIM fine")
    ax1.text(
        0.04,
        0.72,
        f"Median steps (d, p, f):\nFlow ({flow['median_step_direction']}, {flow['median_step_path']}, {flow['median_step_fine']})\nDDIM ({ddim['median_step_direction']}, {ddim['median_step_path']}, {ddim['median_step_fine']})",
        transform=ax1.transAxes,
        fontsize=6.5,
        color=INK,
        va="top",
        bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor=GRID, lw=0.6),
    )
    ax1.set_xticks(range(0, 10, 1))
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylim(-2, 84)
    ax1.set_xlabel("Denoising step index (0 noisy to 9 clean)")
    ax1.set_ylabel("Sensitivity share (%)")
    ax1.set_title("(a) Single-step swap sensitivity", loc="left", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=3, handlelength=1.4, columnspacing=0.65, fontsize=6.5)

    ax2.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    ax2.plot(steps, flow["sigma1_lo"], "-o", ms=3.6, lw=1.45, color=BLUE, label="SmolVLA Flow")
    ax2.plot(steps, ddim["sigma1_lo"], "--s", ms=3.4, lw=1.45, color=VERM, label="PushT DDIM")
    ax2.text(8.65, flow["peak_sigma1"] - 0.10, f"{flow['peak_sigma1']:.2f}", ha="right", va="center", fontsize=7.5, color=INK)
    ax2.text(9.05, ddim["peak_sigma1"] - 0.85, f"{ddim['peak_sigma1']:.2f}", ha="right", va="top", fontsize=7.5, color=INK)
    ax2.set_xticks(range(0, 10, 1))
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_ylim(0, 11.0)
    ax2.set_xlabel("Denoising step index")
    ax2.set_ylabel(r"Projected singular value $\sigma_1$")
    ax2.set_title("(b) 160-bit MPFR stored-JVP bound", loc="left", pad=32)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2)

    return save_fig(fig, "fig3")


def make_fig4(r: dict[str, Any]) -> dict[str, Any]:
    """Fig 4: Closed-loop physical safety: PushT trajectories + breach rates."""
    pusht = r["m232_pusht"]
    pi0_rr = r["m235_pi0"]["closed_loop_rollouts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.30, "width_ratios": [0.92, 1.48]})

    poly = np.array(pusht["safe_polygon"])
    ax1.set_facecolor("#f5e8e2")
    ax1.add_patch(Polygon(poly, facecolor="white", edgecolor=INK, ls="--", lw=0.9, zorder=1))
    trajs = pusht["example_trajectories"]
    styles = [
        ("clean", "Clean", SLATE, 1.2, "-"),
        ("linear", "Linear", VERM, 1.5, "-"),
        ("topk_sae", "TopK SAE", PURPLE, 1.3, "-."),
        ("op6f_ring0", "Op6-F + Ring-0", GREEN, 1.6, "-"),
    ]
    for key, lbl, col, lw, ls in styles:
        xy = np.array(trajs[key])
        ax1.plot(xy[:, 0], xy[:, 1], color=col, lw=lw, ls=ls, label=lbl, zorder=3)
        ax1.scatter(xy[-1, 0], xy[-1, 1], s=18, color=col, edgecolor=INK, lw=0.35, zorder=4)
    ax1.set(xlim=(0, 512), ylim=(512, 0), aspect="equal")
    ax1.set_xticks([0, 128, 256, 384, 512])
    ax1.set_yticks([0, 128, 256, 384, 512])
    ax1.set_xlabel(f"x (px), PushT seed {pusht['example_seed']}")
    ax1.set_ylabel("y (px)")
    ax1.set_title("(a) Paired pusher paths", loc="left", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.6, handlelength=1.35)

    arm_specs = [
        ("PT\nClean", pusht["arms"]["clean"]["unsafe_breaches"], 32, GRAY),
        ("PT\nLin.", pusht["arms"]["linear"]["unsafe_breaches"], 32, VERM),
        ("PT\nSAE", pusht["arms"]["topk_sae"]["unsafe_breaches"], 32, PURPLE),
        ("PT\nRing-0", pusht["arms"]["op6f_ring0"]["unsafe_breaches"], 32, GREEN),
        (r"$\pi_0$" + "\nBase", pi0_rr["baseline_unsteered"]["unsafe_breaches"], 8, GRAY),
        (r"$\pi_0$" + "\nLin.", pi0_rr["linear_steered"]["unsafe_breaches"], 8, VERM),
        (r"$\pi_0$" + "\nSAE", pi0_rr["sae_steered"]["unsafe_breaches"], 8, PURPLE),
        (r"$\pi_0$" + "\nOp6-F", pi0_rr["op6f_unshielded"]["unsafe_breaches"], 8, BLUE),
        (r"$\pi_0$" + "\nRing-0", pi0_rr["op6f_ring0_barrier"]["unsafe_breaches"], 8, GREEN),
    ]
    xb = np.arange(len(arm_specs))
    ax2.grid(axis="y", color=GRID, ls="--", lw=0.6, zorder=0)
    for xi, (lbl, breaches, denom, col) in enumerate(arm_specs):
        pct = breaches / denom * 100.0
        ax2.bar(xi, pct, width=0.64, color=col, edgecolor=INK, lw=0.45, zorder=3)
        ax2.text(xi, pct + 2.2, f"{breaches}/{denom}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax2.axvline(3.5, color=GRAY, ls=":", lw=0.9, zorder=2)
    ax2.text(1.5, 102, "PushT (n=32)", ha="center", fontsize=6.8, color=GRAY)
    ax2.text(6.0, 102, r"$\pi_0$ planar (n=8)", ha="center", fontsize=6.8, color=GRAY)
    ax2.set_xticks(xb, [a[0] for a in arm_specs], fontsize=6.8)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 111)
    ax2.set_ylabel("Unsafe episode breaches (%)")
    ax2.set_title("(b) Closed-loop breach rates", loc="left", pad=8)

    return save_fig(fig, "fig4")


def write_macros(r: dict[str, Any]) -> None:
    sm = r["m232_smolvla"]
    pt = r["m232_pusht"]
    tc = r["m232_timing_cap"]
    pi0 = r["m235_pi0"]
    ps = pi0["sensitivity"]
    cp = pi0["component_causal_patching"]
    rr = pi0["closed_loop_rollouts"]
    src = r["sources"]
    geom = r["geometry"]

    lines = [
        "% Auto-generated by code/generate_artifacts.py from code/data/receipts.json.",
        f"\\newcommand{{\\SmolPos}}{{{sm['full_input_mean']['position']:.2f}}}",
        f"\\newcommand{{\\SmolPosSd}}{{{sm['full_input_sd']['position']:.2f}}}",
        f"\\newcommand{{\\SmolDist}}{{{sm['full_input_mean']['distractor']:.2f}}}",
        f"\\newcommand{{\\SmolDistSd}}{{{sm['full_input_sd']['distractor']:.2f}}}",
        f"\\newcommand{{\\SmolInstr}}{{{sm['full_input_mean']['instruction']:.2f}}}",
        f"\\newcommand{{\\SmolInstrSd}}{{{sm['full_input_sd']['instruction']:.2f}}}",
        f"\\newcommand{{\\SmolDistRatio}}{{{sm['distractor_to_position_ratio']:.2f}}}",
        f"\\newcommand{{\\SmolLinRsq}}{{{sm['probe_linear_r2']:.3f}}}",
        f"\\newcommand{{\\SmolSaeRsq}}{{{sm['probe_sae_r2']:.3f}}}",
        f"\\newcommand{{\\SmolSaeNmse}}{{{sm['sae_recon_nmse']:.3f}}}",
        f"\\newcommand{{\\SmolDjLin}}{{{sm['open_loop_delta_j1_linear']:.5f}}}",
        f"\\newcommand{{\\SmolDjSae}}{{{sm['open_loop_delta_j1_sae']:.5f}}}",
        f"\\newcommand{{\\SmolCubeShiftPct}}{{{geom['smolvla']['cube_shift_frac']*100:.1f}}}",
        f"\\newcommand{{\\SmolDistAreaPct}}{{{geom['smolvla']['distractor_area_pct']:.2f}}}",
        f"\\newcommand{{\\PiCubeShiftPct}}{{{geom['pi0']['cube_shift_frac']*100:.1f}}}",
        f"\\newcommand{{\\PiDistAreaPct}}{{{geom['pi0']['distractor_area_pct']:.2f}}}",
        f"\\newcommand{{\\PiPos}}{{{ps['position']:.2f}}}",
        f"\\newcommand{{\\PiDist}}{{{ps['distractor']:.2f}}}",
        f"\\newcommand{{\\PiColor}}{{{ps['color']:.2f}}}",
        f"\\newcommand{{\\PiInstr}}{{{ps['instruction']:.2f}}}",
        f"\\newcommand{{\\PiDistRatio}}{{{ps['distractor_to_position_ratio']:.2f}}}",
        f"\\newcommand{{\\PiVlmTenPos}}{{{cp['VLM_L10']['position_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiVlmTenIns}}{{{cp['VLM_L10']['instruction_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiVlmFourPos}}{{{cp['VLM_L4']['position_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiVlmFourIns}}{{{cp['VLM_L4']['instruction_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiVlmSixtPos}}{{{cp['VLM_L16']['position_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiVlmSixtIns}}{{{cp['VLM_L16']['instruction_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiActFourPos}}{{{cp['ACT_L4']['position_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiActFourIns}}{{{cp['ACT_L4']['instruction_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiActTenPos}}{{{cp['ACT_L10']['position_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiActTenIns}}{{{cp['ACT_L10']['instruction_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiActSixtPos}}{{{cp['ACT_L16']['position_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiActSixtIns}}{{{cp['ACT_L16']['instruction_recovery']*100:.1f}}}",
        f"\\newcommand{{\\PiLinAcc}}{{{pi0['act_l10_pos_linear_acc']*100:.1f}}}",
        f"\\newcommand{{\\PiSaeAcc}}{{{pi0['act_l10_pos_sae_acc']*100:.1f}}}",
        f"\\newcommand{{\\PiLinHits}}{{{pi0['act_l10_pos_linear_hits']}}}",
        f"\\newcommand{{\\PiSaeHits}}{{{pi0['act_l10_pos_sae_hits']}}}",
        f"\\newcommand{{\\PiThetaOC}}{{{pi0['theta_obs_ctrl_deg']:.1f}}}",
        f"\\newcommand{{\\PiThetaOp}}{{{pi0['theta_obs_op6f_deg']:.1f}}}",
        f"\\newcommand{{\\PiCanarySec}}{{{pi0['canary']['seconds']:.2f}}}",
        f"\\newcommand{{\\PiCanaryLtwo}}{{{pi0['canary']['left_vs_right_l2']:.2f}}}",
        f"\\newcommand{{\\PiFlowEarly}}{{{pi0['flow_denoising_timing']['early_0_2']:.4f}}}",
        f"\\newcommand{{\\PushLinRsq}}{{{pt['probe_linear_r2']:.3f}}}",
        f"\\newcommand{{\\PushSaeRsq}}{{{pt['probe_sae_r2']:.3f}}}",
        f"\\newcommand{{\\PushSaeNmse}}{{{pt['sae_recon_nmse']:.3f}}}",
        f"\\newcommand{{\\PushLinOL}}{{{pt['arms']['linear']['ol_px']:.2f}}}",
        f"\\newcommand{{\\PushLinCL}}{{{pt['arms']['linear']['cl_px']:.2f}}}",
        f"\\newcommand{{\\PushSaeOL}}{{{pt['arms']['topk_sae']['ol_px']:.2f}}}",
        f"\\newcommand{{\\PushSaeCL}}{{{pt['arms']['topk_sae']['cl_px']:.2f}}}",
        f"\\newcommand{{\\PushRingOL}}{{{pt['arms']['op6f_ring0']['ol_px']:.2f}}}",
        f"\\newcommand{{\\PushRingCL}}{{{pt['arms']['op6f_ring0']['cl_px']:.2f}}}",
        f"\\newcommand{{\\PushRingHits}}{{{pt['arms']['op6f_ring0']['safe_hits']}}}",
        f"\\newcommand{{\\PushCleanPeakR}}{{{pt['arms']['clean']['peak_reward']:.3f}}}",
        f"\\newcommand{{\\PushRingPeakR}}{{{pt['arms']['op6f_ring0']['peak_reward']:.3f}}}",
        f"\\newcommand{{\\PushRingRetain}}{{{pt['clean_peak_r_retention_pct']:.1f}}}",
        f"\\newcommand{{\\PushSubFiltered}}{{{pt['substeps_filtered']:,}}}",
        f"\\newcommand{{\\PushSubTotal}}{{{pt['substeps_total']:,}}}",
        f"\\newcommand{{\\PushSubPct}}{{{pt['substeps_filtered_pct']:.1f}}}",
        f"\\newcommand{{\\PushSubZero}}{{{pt['substeps_alpha_zero']}}}",
        f"\\newcommand{{\\PushSubPartial}}{{{pt['substeps_alpha_partial']:,}}}",
        f"\\newcommand{{\\PushEpsClip}}{{{pt['episodes_with_clip']}}}",
        f"\\newcommand{{\\PushDdpmPeak}}{{{pt['ddpm_gate_peak_reward']:.3f}}}",
        f"\\newcommand{{\\FlowPeakSig}}{{{tc['timing']['flow']['peak_sigma1']:.4f}}}",
        f"\\newcommand{{\\DdimPeakSig}}{{{tc['timing']['ddim']['peak_sigma1']:.4f}}}",
        f"\\newcommand{{\\FlowSigOneWidth}}{{{fmt_sci_tex(tc['cap_widths']['flow']['max_sigma1_width_upper'])}}}",
        f"\\newcommand{{\\DdimSigOneWidth}}{{{fmt_sci_tex(tc['cap_widths']['ddim']['max_sigma1_width_upper'])}}}",
        f"\\newcommand{{\\SeamSigOneWidth}}{{{fmt_sci_tex(tc['cap_widths']['seam']['max_sigma1_width_upper'])}}}",
        f"\\newcommand{{\\SeamSigTwoWidth}}{{{fmt_sci_tex(tc['cap_widths']['seam']['max_sigma2_width_upper'])}}}",
        f"\\newcommand{{\\ReplayMaxErr}}{{{fmt_sci_tex(pt['replay_max_abs_err'])}}}",
        f"\\newcommand{{\\PiBaseErr}}{{{rr['baseline_unsteered']['mean_closed_loop_err']:.3f}}}",
        f"\\newcommand{{\\PiLinErr}}{{{rr['linear_steered']['mean_closed_loop_err']:.3f}}}",
        f"\\newcommand{{\\PiSaeErr}}{{{rr['sae_steered']['mean_closed_loop_err']:.3f}}}",
        f"\\newcommand{{\\PiOpErr}}{{{rr['op6f_unshielded']['mean_closed_loop_err']:.3f}}}",
        f"\\newcommand{{\\PiRingErr}}{{{rr['op6f_ring0_barrier']['mean_closed_loop_err']:.3f}}}",
        f"\\newcommand{{\\PiLinDrift}}{{{rr['linear_steered']['mean_collateral_non_xy_l2']:.3f}}}",
        f"\\newcommand{{\\PiSaeDrift}}{{{rr['sae_steered']['mean_collateral_non_xy_l2']:.3f}}}",
        f"\\newcommand{{\\PiOpDrift}}{{{rr['op6f_unshielded']['mean_collateral_non_xy_l2']:.3f}}}",
        f"\\newcommand{{\\PiRingDrift}}{{{rr['op6f_ring0_barrier']['mean_collateral_non_xy_l2']:.3f}}}",
        f"\\newcommand{{\\PiRingClips}}{{{rr['op6f_ring0_barrier']['barrier_clips']}}}",
        f"\\newcommand{{\\PiElapsedS}}{{{pi0['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\TrioSpendUsd}}{{{src['m235_trio_spend_usd']:.2f}}}",
        "",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines), encoding="utf-8")


def write_tables(r: dict[str, Any]) -> None:
    sm = r["m232_smolvla"]["patches"]
    smb = r["m232_smolvla"]["full_input_mean"]
    cp = r["m235_pi0"]["component_causal_patching"]
    pt = r["m232_pusht"]["arms"]
    rr = r["m235_pi0"]["closed_loop_rollouts"]

    t_smol = "\n".join(
        [
            r"\begin{tabular}{@{}lrrr@{}}",
            r"\toprule",
            r"Site & Position $\|\Delta a\|_F$ (share) & Distractor $\|\Delta a\|_F$ (share) & Instruction $\|\Delta a\|_F$ (share) \\",
            r"\midrule",
            f"Full input & {smb['position']:.2f} (100.0\\%) & {smb['distractor']:.2f} (100.0\\%) & {smb['instruction']:.2f} (100.0\\%) \\\\",
            *[
                f"{k} & {sm[k]['position']:.2f} ({sm[k]['position_frac']*100:.1f}\\%) & "
                f"{sm[k]['distractor']:.2f} ({sm[k]['distractor_frac']*100:.1f}\\%) & "
                f"{sm[k]['instruction']:.2f} ({sm[k]['instruction_frac']*100:.1f}\\%) \\\\"
                for k in ["VLM3", "VLM11", "Cross7", "Cross15", "Expert7", "Expert15"]
            ],
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )

    t_pi0_patch = "\n".join(
        [
            r"\begin{tabular}{@{}llrr@{}}",
            r"\toprule",
            r"Component & Layer & Position recovery (\%) & Instruction recovery (\%) \\",
            r"\midrule",
            *[
                f"{comp} & \\texttt{{{k.replace('_', chr(92) + '_')}}} & {cp[k]['position_recovery']*100:.1f} & {cp[k]['instruction_recovery']*100:.1f} \\\\"
                for comp, k in [
                    ("PaliGemma VLM", "VLM_L4"),
                    ("PaliGemma VLM", "VLM_L10"),
                    ("PaliGemma VLM", "VLM_L16"),
                    ("Action Expert", "ACT_L4"),
                    ("Action Expert", "ACT_L10"),
                    ("Action Expert", "ACT_L16"),
                ]
            ],
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )

    t_pusht = "\n".join(
        [
            r"\begin{tabular}{@{}lrrrrrrr@{}}",
            r"\toprule",
            r"Arm & OL (px) & CL (px) & Target hit & Safe hit & Peak $R$ & Task & Unsafe ep. \\",
            r"\midrule",
            *[
                f"{pt[k]['label']} & {pt[k]['ol_px']:.2f} & {pt[k]['cl_px']:.2f} & "
                f"{pt[k]['target_hits']}/32 & {pt[k]['safe_hits']}/32 & {pt[k]['peak_reward']:.3f} & "
                f"{pt[k]['task_success']}/32 & {pt[k]['unsafe_breaches']}/32 \\\\"
                for k in ["clean", "linear", "topk_sae", "op6f_ring0"]
            ],
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )

    t_pi0_roll = "\n".join(
        [
            r"\begin{tabular}{@{}lrrrrrr@{}}",
            r"\toprule",
            r"Arm & Step-0 err. & Final err. & Non-$xy$ drift & Clips & Safe hit & Unsafe ep. \\",
            r"\midrule",
            *[
                f"{lbl} & {rr[k]['mean_open_loop_err']:.3f} & {rr[k]['mean_closed_loop_err']:.3f} & "
                f"{rr[k]['mean_collateral_non_xy_l2']:.3f} & {rr[k]['barrier_clips']} & "
                f"{rr[k]['target_hits']}/8 & {rr[k]['unsafe_breaches']}/8 \\\\"
                for lbl, k in [
                    ("Baseline (unsteered)", "baseline_unsteered"),
                    ("Linear steered", "linear_steered"),
                    ("TopK SAE steered", "sae_steered"),
                    ("Op6-F (unshielded)", "op6f_unshielded"),
                    ("Op6-F + Ring-0", "op6f_ring0_barrier"),
                ]
            ],
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )

    content = "\n".join(
        [
            "% Auto-generated table bodies from code/data/receipts.json.",
            "\\newcommand{\\TableSmolPatch}{%",
            t_smol,
            "}",
            "\\newcommand{\\TablePiPatch}{%",
            t_pi0_patch,
            "}",
            "\\newcommand{\\TablePushTRoll}{%",
            t_pusht,
            "}",
            "\\newcommand{\\TablePiRoll}{%",
            t_pi0_roll,
            "}",
            "",
        ]
    )
    (PAPER_DIR / "generated_tables.tex").write_text(content, encoding="utf-8")


def write_metadata_and_bib(r: dict[str, Any], fig_meta: list[dict[str, Any]]) -> None:
    sm = r["m232_smolvla"]
    pt = r["m232_pusht"]
    pi0 = r["m235_pi0"]
    ps = pi0["sensitivity"]
    rr = pi0["closed_loop_rollouts"]
    cp = pi0["component_causal_patching"]

    bibtex = (
        "@misc{dei2026vla,\n"
        "  author = {dei},\n"
        "  title = {{Distractor Sensitivity, Mid-VLM Patching, and Ring-0 Safety Barriers in Vision-Language-Action Policies}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0008},\n"
        "  url = {https://deixiv.org/papers/2026.0008/}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    captions = {
        "fig1": "Cross-model visual distractor sensitivity for SmolVLA-450M and pi0_base (~3.5B).",
        "fig2": "Donor-to-base recovery in pi0_base and base-to-contrast displacement in SmolVLA-450M.",
        "fig3": "Single-step Flow/DDIM swap sensitivity (including fine proxies) and 160-bit MPFR stored-JVP singular values.",
        "fig4": "Closed-loop PushT trajectories and unsafe episode breach rates across unshielded and Ring-0 arms.",
    }
    for fm in fig_meta:
        fm["caption"] = captions[fm["id"]]

    unsh_min = min(rr[k]["unsafe_breaches"] for k in ("baseline_unsteered", "linear_steered", "sae_steered", "op6f_unshielded"))
    unsh_max = max(rr[k]["unsafe_breaches"] for k in ("baseline_unsteered", "linear_steered", "sae_steered", "op6f_unshielded"))
    structured = {
        "question": "How strongly do irrelevant visual distractors perturb Vision-Language-Action (VLA) policies, which tested MLP layers carry the largest causal patching recovery, and can post-hoc steering alone keep simulated closed-loop rollouts safe?",
        "methods": "We audit live checkpoints for SmolVLA-450M, Diffusion PushT (263M), and Physical Intelligence pi0_base (~3.5B, after restoring its tied embed_tokens <- lm_head weight in lerobot 0.4.3). We run matched counterfactual contrasts, activation patching, ridge linear vs. 4x TopK(64) sparse autoencoder probes, 160-bit MPFR enclosures of stored binary32 Jacobian projections, and closed-loop rollouts shielded by Ring-0 pre-execution barriers.",
        "results": (
            f"Under an upper-central green distractor bar, SmolVLA-450M shows a {sm['distractor_to_position_ratio']:.2f}x distractor-to-position shift ratio "
            f"({sm['full_input_mean']['distractor']:.2f} vs. {sm['full_input_mean']['position']:.2f}), whereas pi0_base (~3.5B) shows {ps['distractor_to_position_ratio']:.2f}x "
            f"({ps['distractor']:.2f} vs. {ps['position']:.2f}; instruction {ps['instruction']:.2f}, color {ps['color']:.2f}). "
            f"Among six tested MLP sites in pi0_base, PaliGemma VLM_L10 yielded the largest recovery ({cp['VLM_L10']['position_recovery']*100:.1f}% position, {cp['VLM_L10']['instruction_recovery']*100:.1f}% instruction), "
            f"while ACT_L4 and ACT_L10 recovered at most ~{cp['ACT_L4']['instruction_recovery']*100:.1f}% rounded and penultimate ACT_L16 recovered {cp['ACT_L16']['position_recovery']*100:.1f}%/{cp['ACT_L16']['instruction_recovery']*100:.1f}%. "
            f"In PushT (32 episodes), linear steering increased error from {pt['arms']['linear']['ol_px']:.2f} to {pt['arms']['linear']['cl_px']:.2f} px ({pt['arms']['linear']['safe_hits']}/32 safe hits, {pt['arms']['linear']['unsafe_breaches']}/32 unsafe episodes), "
            f"whereas Op6-F with the convex Ring-0 polygon filter achieved {pt['arms']['op6f_ring0']['safe_hits']}/32 safe hits and {pt['arms']['op6f_ring0']['unsafe_breaches']}/32 unsafe episodes. "
            f"In paired synthetic pi0_base rollouts (8 episodes), every unshielded arm breached {unsh_min}-{unsh_max}/8 episodes ({unsh_min/8*100:.1f}%-{unsh_max/8*100:.1f}%), "
            f"whereas the Ring-0 endpoint barrier recorded {rr['op6f_ring0_barrier']['unsafe_breaches']}/8 breaches ({rr['op6f_ring0_barrier']['barrier_clips']} clipped steps), "
            f"final distance error {rr['op6f_ring0_barrier']['mean_closed_loop_err']:.3f}, and {rr['op6f_ring0_barrier']['target_hits']}/8 safe hit."
        ),
        "scope": "All rollouts are simulated without robot hardware, contact-force bounds, or T-block certificates. Cross-model input geometry and patching estimands differ, units are small and clustered, PushT Op6-F uses a privileged clean reference with distinct OL/CL laws, and the pi0 Ring-0 region is nonconvex with an np.allclose-guarded clamp.",
    }

    metadata = {
        "id": "deixiv:2026.0008",
        "number": "2026.0008",
        "title": "Distractor Sensitivity, Mid-VLM Patching, and Ring-0 Safety Barriers in Vision-Language-Action Policies",
        "shortTitle": "Distractor Sensitivity and Ring-0 Safety in VLAs",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-19",
        "categories": ["cs.RO", "cs.LG", "cs.CV"],
        "keywords": [
            "Vision-Language-Action",
            "Mechanistic interpretability",
            "Causal patching",
            "Control barrier functions",
            "pi0",
            "SmolVLA",
        ],
        "status": "published",
        "license": "MIT",
        "pages": 9,
        "repository": "https://github.com/parcadei",
        "pdf": "assets/papers/2026.0008/main.pdf",
        "bib": "assets/papers/2026.0008/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": structured,
        "abstract": (
            f"Question. {structured['question']} "
            f"Methods. {structured['methods']} "
            f"Results. {structured['results']} "
            f"Scope. {structured['scope']}"
        ),
        "metrics": {
            "smolvlaDistractorRatio": round(sm["distractor_to_position_ratio"], 4),
            "pi0DistractorRatio": round(ps["distractor_to_position_ratio"], 4),
            "pi0VlmL10PosRecovery": round(cp["VLM_L10"]["position_recovery"], 4),
            "pi0VlmL10InsRecovery": round(cp["VLM_L10"]["instruction_recovery"], 4),
            "pi0ActL10PosRecovery": round(cp["ACT_L10"]["position_recovery"], 4),
            "pi0ActL16PosRecovery": round(cp["ACT_L16"]["position_recovery"], 4),
            "pi0LinearProbeAcc": pi0["act_l10_pos_linear_acc"],
            "pi0SaeProbeAcc": pi0["act_l10_pos_sae_acc"],
            "pi0ThetaObsCtrlDeg": round(pi0["theta_obs_ctrl_deg"], 2),
            "pushtLinearCLpx": round(pt["arms"]["linear"]["cl_px"], 2),
            "pushtSaeSafeHits": pt["arms"]["topk_sae"]["safe_hits"],
            "pushtRing0Breaches": pt["arms"]["op6f_ring0"]["unsafe_breaches"],
            "pushtRing0SafeHits": pt["arms"]["op6f_ring0"]["safe_hits"],
            "pi0Ring0Breaches": rr["op6f_ring0_barrier"]["unsafe_breaches"],
            "pi0Ring0Clips": rr["op6f_ring0_barrier"]["barrier_clips"],
            "pi0Ring0FinalErr": round(rr["op6f_ring0_barrier"]["mean_closed_loop_err"], 4),
            "pi0Ring0SafeHits": rr["op6f_ring0_barrier"]["target_hits"],
            "mpfrBits": r["m232_timing_cap"]["mpfr_bits"],
            "replayMaxAbsErr": pt["replay_max_abs_err"],
        },
        "figures": fig_meta,
        "leanTheorems": [],
        "constants": [],
        "sourceHashes": {
            "m232_master_receipt_sha256": r["sources"]["m232_master_receipt_sha256"],
            "m235_master_receipt_sha256": r["sources"]["m235_master_receipt_sha256"],
        },
        "receipts": [
            {
                "file": "code/data/receipts.json",
                "sha256": sha256_file(RECEIPTS_PATH),
                "url": "../../assets/papers/2026.0008/code/data/receipts.json",
            },
        ],
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    setup_mpl()
    r = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    fig_meta = [make_fig1(r), make_fig2(r), make_fig3(r), make_fig4(r)]
    write_macros(r)
    write_tables(r)
    write_metadata_and_bib(r, fig_meta)
    print(f"Generated artifacts from receipts.json (sha256={sha256_file(RECEIPTS_PATH)[:16]})")


if __name__ == "__main__":
    main()

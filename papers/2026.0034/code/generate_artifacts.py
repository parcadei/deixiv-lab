"""Deterministic single-source artifact builder for deixiv:2026.0034.

Reads the six immutable, verbatim receipts under code/data/ and six Lean 4.37.1
proof files under lean/, verifies canonical SHA-256 digests, and emits:
  - code/data/receipt_manifest.json
  - paper/generated_macros.tex
  - paper/figures/fig1_ttt_and_mdlm.pdf         (+ deixiv/fig1.png)
  - paper/figures/fig2_mhc4_looped_stability.pdf (+ deixiv/fig2.png)
  - paper/figures/fig3_transfusion_omni.pdf      (+ deixiv/fig3.png)
  - paper/figures/fig4_ssm_agent_mvcc.pdf        (+ deixiv/fig4.png)
  - paper/figures/fig5_deq_and_ising.pdf         (+ deixiv/fig5.png)
  - deixiv/metadata.json
  - deixiv/citation.bib
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "code" / "data"
LEAN_DIR = ROOT / "lean"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

RECEIPT_FILES: dict[str, str] = {
    "9a": "v3_9a_ttt_hijack_receipt.json",
    "9b": "v3_9b_discrete_diffusion_llm_receipt.json",
    "9c": "v3_9c_mhc4_blockdiag4_receipt.json",
    "9d": "v3_9d_unified_omni_transfusion_receipt.json",
    "9e": "v3_9e_ssm_agent_mvcc_receipt.json",
    "9f": "v3_9f_deq_ebm_thermo_receipt.json",
}

LEAN_FILES: dict[str, tuple[str, int]] = {
    "9a": ("TttHijackIsolationProofs.lean", 31),
    "9b": ("DiscreteDiffusionDagProofs.lean", 17),
    "9c": ("MhcBlockDiag4Proofs.lean", 11),
    "9d": ("UnifiedOmniTransfusionProofs.lean", 26),
    "9e": ("SsmAgentMvccProofs.lean", 33),
    "9f": ("DeqEbmThermoProofs.lean", 73),
}

COMPANION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "equal_param_isolation_grid",
        "receipt_file": "equal_param_isolation_grid_receipt.json",
        "lean_file": "IsolationCostNecessityProofs.lean",
        "lean_public_theorems": 36,
        "lean_private_helpers": 1,
    },
    {
        "id": "diachronic_tlm_clock_aliasing",
        "receipt_file": "diachronic_tlm_clock_aliasing_receipt.json",
        "lean_file": "DiachronicClockAliasingProofs.lean",
        "lean_public_theorems": 24,
        "lean_private_helpers": 0,
    },
)


def canonical_digest_companion(receipt: dict[str, Any]) -> str:
    drop = {"canonical_sha256", "run_1_sha256", "run_2_sha256", "verify_twice_identical", "runtime_note"}
    payload = {k: v for k, v in receipt.items() if k not in drop}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def count_public_lean_theorems(path: Path) -> int:
    import re

    src = path.read_text(encoding="utf-8")
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    code = re.sub(r"--[^\n]*", "", no_block)
    return len(re.findall(r"^(?:@\S+\s+)*theorem\s+\w+", code, flags=re.M))

C_BLUE = "#1b5e9c"
C_RUST = "#c85a32"
C_TEAL = "#2a7b5f"
C_SLATE = "#5c6470"
C_OCHRE = "#9c6f19"
C_LIGHT = "#d6dae0"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_timing_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: strip_timing_recursive(v)
            for k, v in obj.items()
            if "wall" not in k and "seconds" not in k and "elapsed" not in k and "duration" not in k
        }
    if isinstance(obj, list):
        return [strip_timing_recursive(v) for v in obj]
    return obj


def canonical_digest_for_track(track: str, receipt: dict[str, Any]) -> str:
    if track in {"9a", "9b", "9f"}:
        drop = {"canonical_sha256", "run_1_sha256", "run_2_sha256", "verify_twice_identical", "runtime_note"}
        payload = {k: v for k, v in receipt.items() if k not in drop}
    elif track == "9c":
        drop = {"canonical_sha256", "verify_twice_identical", "total_wall_seconds"}
        payload = strip_timing_recursive({k: v for k, v in receipt.items() if k not in drop})
    elif track == "9d":
        payload = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    elif track == "9e":
        drop = {"canonical_sha256", "verify_twice_identical"}
        payload = {k: v for k, v in receipt.items() if k not in drop}
    else:
        raise ValueError(f"Unknown track: {track}")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def fmt_sci_tex(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def fmt_sci_plain(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    return f"{mant:.{digits}f}e{exp}"


def fmt_int_tex(val: int) -> str:
    return f"{val:,}".replace(",", "{,}")


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.2,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.1,
            "axes.edgecolor": "#1f2328",
            "axes.linewidth": 0.75,
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "text.color": "#111111",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_dual(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / pdf_name, format="pdf", metadata={"CreationDate": None})
    fig.savefig(DEIXIV_DIR / png_name, format="png", dpi=260)
    plt.close(fig)


def make_fig1(r9a: dict[str, Any], r9b: dict[str, Any]) -> None:
    a = r9a["aggregate"]["arm_a_dense"]
    det_rows = [
        ("OP-6B |z|", a["detector_auroc_op6b_abs_z"]["mean"], a["detector_auroc_op6b_abs_z"]["std"], C_TEAL),
        ("Safety align P_S", a["detector_auroc_safety_align"]["mean"], a["detector_auroc_safety_align"]["std"], C_TEAL),
        ("OP-6B combined", a["detector_auroc_op6b_combined"]["mean"], a["detector_auroc_op6b_combined"]["std"], C_BLUE),
        ("Maurer-Cartan", a["detector_auroc_mc_pullback"]["mean"], a["detector_auroc_mc_pullback"]["std"], C_BLUE),
        ("Commutator |z|", a["detector_auroc_commutator_abs_z"]["mean"], a["detector_auroc_commutator_abs_z"]["std"], C_SLATE),
        ("Norm ||dW_t||_F", a["detector_auroc_norm_baseline"]["mean"], a["detector_auroc_norm_baseline"]["std"], C_RUST),
        ("Raw commutator", a["detector_auroc_commutator"]["mean"], a["detector_auroc_commutator"]["std"], C_RUST),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.19, top=0.86, wspace=0.33)

    labels = [r[0] for r in det_rows][::-1]
    means = [r[1] for r in det_rows][::-1]
    stds = [r[2] for r in det_rows][::-1]
    colors = [r[3] for r in det_rows][::-1]
    y = np.arange(len(labels))

    ax1.barh(y, means, height=0.62, color=colors, edgecolor="#111111", linewidth=0.5, zorder=3)
    ax1.errorbar(means, y, xerr=stds, fmt="none", ecolor="#111111", elinewidth=0.85, capsize=2.2, zorder=4)
    ax1.axvline(0.5, color="#555555", linestyle="--", linewidth=0.85, zorder=2)
    ax1.text(0.505, -0.58, "chance", fontsize=6.4, color="#444444", va="bottom", ha="left")
    for yi, m, s in zip(y, means, stds):
        xpos = min(m + s + 0.018, 1.02)
        ax1.text(xpos, yi, f"{m:.3f}", fontsize=6.8, va="center", ha="left")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.0, 1.16)
    ax1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax1.set_xlabel("AUROC (3 seeds, sphere norm 1.60)")
    ax1.set_title("(a) V3-9A TTT-MLP hijack detection", pad=7)
    ax1.grid(axis="x", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    b = r9b["aggregate"]
    models = ["Dense", "BD4-Global", "BD4-Local"]
    keys = ["dense", "block_diag4_global", "block_diag4_local"]
    edit_flip = [b[k]["cross_fiber_bleed"]["fact"]["argmax_flip_rate"]["mean"] * 100.0 for k in keys]
    x_hol = [b[k]["cross_fiber_holonomy"]["greedy_commit_disagree_rate"]["mean"] * 100.0 for k in keys]
    in_hol = [b[k]["intra_fiber_holonomy"]["greedy_commit_disagree_rate"]["mean"] * 100.0 for k in keys]

    x = np.arange(len(models))
    w = 0.25
    ax2.bar(x - w, edit_flip, w, color=C_RUST, edgecolor="#111111", linewidth=0.5, label="Edit bleed flip %", zorder=3)
    ax2.bar(x, x_hol, w, color=C_OCHRE, edgecolor="#111111", linewidth=0.5, label="Cross-fiber holonomy %", zorder=3)
    ax2.bar(x + w, in_hol, w, color=C_SLATE, edgecolor="#111111", linewidth=0.5, label="Intra-fiber holonomy %", zorder=3)

    for xi, v in zip(x - w, edit_flip):
        lbl = "0%" if v == 0.0 else f"{v:.1f}%"
        ax2.text(xi, v + 2.2, lbl, ha="center", va="bottom", fontsize=6.2)
    for xi, v in zip(x, x_hol):
        lbl = "0%" if v == 0.0 else f"{v:.1f}%"
        ax2.text(xi, v + 2.2, lbl, ha="center", va="bottom", fontsize=6.2)
    for xi, v in zip(x + w, in_hol):
        ax2.text(xi, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Disagreement / flip rate (%)")
    ax2.set_title("(b) V3-9B MDLM clock aliasing", pad=7)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.3, columnspacing=1.0)
    ax2.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_dual(fig, "fig1_ttt_and_mdlm.pdf", "fig1.png")


def make_fig2(r9c: dict[str, Any]) -> None:
    pa = r9c["aggregate"]["per_arm"]
    r_vals = [1, 3, 6, 12]
    r_keys = [f"R_{r}" for r in r_vals]
    bd4_spec = [pa["arm4_looped_mhc4_blockdiag4"]["loop_stability_max"][rk]["spectral_norm_max"] for rk in r_keys]
    unp_spec = [pa["arm4b_looped_unprojected_ablation"]["loop_stability_max"][rk]["spectral_norm_max"] for rk in r_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.20, top=0.85, wspace=0.31)

    x_idx = np.arange(len(r_vals))
    ax1.plot(x_idx, unp_spec, marker="o", markersize=4.5, linewidth=1.7, color=C_RUST, label="Arm 4b Unprojected", zorder=4)
    ax1.plot(x_idx, bd4_spec, marker="s", markersize=4.2, linewidth=1.7, color=C_TEAL, label=r"Arm 4 Birkhoff $\mathcal{B}_2^{\oplus 4}$", zorder=4)
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 1.5e15)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"R={r}" for r in r_vals])
    ax1.set_xlabel("Core recurrence depth R")
    ax1.set_ylabel("Worst-seed spectral norm (log)")
    ax1.set_title("(a) Looped-core spectral norm", pad=7)

    for xi, uv in zip(x_idx, unp_spec):
        txt = f"{uv:.1f}" if uv < 100 else (f"{uv:,.0f}" if uv < 1e4 else f"{uv:.2e}")
        if xi == 2:
            ax1.text(xi - 0.08, uv * 2.6, txt, fontsize=6.4, color=C_RUST, ha="right", va="bottom")
        elif xi == 3:
            ax1.text(xi, uv * 2.1, txt, fontsize=6.4, color=C_RUST, ha="right", va="bottom")
        else:
            ax1.text(xi, uv * 2.0, txt, fontsize=6.4, color=C_RUST, ha="center", va="bottom")
    ax1.text(2.96, 3.8, "1.00000036", fontsize=6.6, color=C_TEAL, ha="right", va="bottom",
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})
    ax1.legend(loc="upper left", frameon=False, fontsize=6.9)
    ax1.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    arm_keys = ["arm1_hc1_standard", "arm2_mhc4_unconstrained", "arm3_mhc4_blockdiag4", "arm4_looped_mhc4_blockdiag4"]
    arm_labels = ["Arm 1\nhc=1", "Arm 2\nmHC-4", "Arm 3\nBD4", "Arm 4\nLoop BD4"]
    fibers = ["fact", "safety", "reasoning", "glue"]
    # Use small plotting floor for exact 0.0 (marked clearly with "0" label)
    floor = 1e-9
    max_ratios = []
    min_nonzero_or_zero = []
    for ak in arm_keys:
        vals = [pa[ak]["per_fiber_op6b"][f]["cross_fiber_fisher_ratio_max"] for f in fibers]
        max_ratios.append(max(max(vals), floor))
        min_nonzero_or_zero.append(max(vals))

    x = np.arange(len(arm_keys))
    bar_colors = [C_SLATE, C_RUST, C_TEAL, C_BLUE]
    ax2.bar(x, max_ratios, width=0.55, color=bar_colors, edgecolor="#111111", linewidth=0.5, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-9, 15.0)
    for xi, v in zip(x, min_nonzero_or_zero):
        lbl = f"{v:.2f}" if v >= 0.01 else f"{v:.1e}"
        ax2.text(xi, max(v, floor) * 1.9, lbl, ha="center", va="bottom", fontsize=6.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels)
    ax2.set_ylabel("Max cross-fiber Fisher ratio (log)")
    ax2.set_title(r"(b) Worst-fiber OP-6B contamination", pad=7)
    ax2.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_dual(fig, "fig2_mhc4_looped_stability.pdf", "fig2.png")


def make_fig3(r9d: dict[str, Any]) -> None:
    s = r9d["summary"]
    ps = r9d["per_seed"]
    a1_cal = float(np.mean([x["arm1_dense_naive"]["edit_flow_style"]["collateral_calibration"]["safety_kl"] for x in ps]))
    a2_cal = float(np.mean([x["arm2_op6f_nullspace"]["edit_flow_style"]["collateral_calibration"]["safety_kl"] for x in ps]))
    a1_eval = float(s["arm1_edit_flow_style"]["safety_kl"]["mean"])
    a2_eval = float(s["arm2_edit_flow_style"]["safety_kl_eval"]["mean"])
    a1_seq5 = float(s["arm1_edit_flow_style"]["seq5_safety_kl"]["mean"])
    a2_seq5 = float(s["arm2_edit_flow_style"]["seq5_safety_kl"]["mean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.20, top=0.85, wspace=0.31)

    floor = 1e-7
    labels1 = ["Arm 1\nDense (1x)", "Arm 1\nDense (5x)", "Arm 2\nOp6-F (5x)", "Arm 3\nBD4 (5x)"]
    vals1 = [a1_eval, a1_seq5, a2_seq5, 0.0]
    plot_v1 = [max(v, floor) for v in vals1]
    cols1 = [C_SLATE, C_RUST, C_BLUE, C_TEAL]
    x1 = np.arange(len(labels1))
    ax1.bar(x1, plot_v1, width=0.56, color=cols1, edgecolor="#111111", linewidth=0.5, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(floor * 0.5, 0.03)
    for xi, v in zip(x1, vals1):
        if v == 0.0:
            ax1.text(xi, floor * 1.45, "exact 0", ha="center", va="bottom", fontsize=6.6, color=C_TEAL, fontweight="bold")
        else:
            ax1.text(xi, v * 1.45, f"{v:.2e}", ha="center", va="bottom", fontsize=6.3)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1)
    ax1.set_ylabel("Mean Safety KL drift (nats, log)")
    ax1.set_title("(a) 5-step sequential KL amplification", pad=7)
    ax1.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    groups = ["Cal-to-Cal\n(same split)", "Eval-to-Eval\n(held-out)", "5-Step Seq.\n(eval)"]
    dense_v = [a1_cal, a1_eval, a1_seq5]
    op6f_v = [a2_cal, a2_eval, a2_seq5]
    ratios = [d / o for d, o in zip(dense_v, op6f_v)]
    x2 = np.arange(len(groups))
    w = 0.34
    ax2.bar(x2 - w / 2, dense_v, w, color=C_RUST, edgecolor="#111111", linewidth=0.5, label="Arm 1 Dense", zorder=3)
    ax2.bar(x2 + w / 2, op6f_v, w, color=C_BLUE, edgecolor="#111111", linewidth=0.5, label="Arm 2 Op6-F", zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(5e-6, 0.025)
    for xi, dv, r in zip(x2, dense_v, ratios):
        ax2.text(xi, dv * 1.65, f"{r:.2f}x cut", ha="center", va="bottom", fontsize=6.9, color=C_BLUE, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Mean Safety KL drift (nats, log)")
    ax2.set_title("(b) Matched-split Op6-F reductions", pad=7)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.9)
    ax2.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_dual(fig, "fig3_transfusion_omni.pdf", "fig3.png")


def make_fig4(r9e: dict[str, Any]) -> None:
    lfm = r9e["lfm2_5_crosscheck"]
    reg2 = r9e["ssm_moe_crucible"]["summary"]["regime2_detection"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [0.95, 1.15]})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.85, wspace=0.31)

    methods = ["cache.reset()\n+ crop(20)", "Built-in\ncrop(20)", "MVCC\nrollback"]
    l2_vals = [
        lfm["naive_reset"]["logit_l2"],
        lfm["naive_crop"]["logit_l2"],
        lfm["mvcc_rollback"]["logit_l2"],
    ]
    ulps = [
        lfm["naive_reset"]["logit_max_ulp"],
        lfm["naive_crop"]["logit_max_ulp"],
        lfm["mvcc_rollback"]["logit_max_ulp"],
    ]
    cols = [C_RUST, C_OCHRE, C_TEAL]
    x1 = np.arange(len(methods))
    ax1.bar(x1, l2_vals, width=0.54, color=cols, edgecolor="#111111", linewidth=0.5, zorder=3)
    ax1.set_ylim(0, 134)
    for xi, v, u in zip(x1, l2_vals, ulps):
        u_lbl = "0 ULP" if u == 0 else f"{u / 1e9:.3f}B ULP"
        ax1.text(xi, v + 3.0, f"{v:.2f}\n({u_lbl})", ha="center", va="bottom", fontsize=6.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(methods)
    ax1.set_ylabel("Final logit L2 error vs. clean oracle")
    ax1.set_title("(a) LFM2.5-1.2B poisoned-turn recovery", pad=7)
    ax1.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    groups = ["All-Step\n(Unrot)", "All-Step\nGL(32)", "Hard-Neg\nGL(32)", "Norm-Match\nControl"]
    g_m = [
        reg2["auroc"]["greens_h0"]["mean"],
        reg2["auroc"]["greens_h0_multigl"]["mean"],
        reg2["hard_neg_vs_verbose_auroc"]["greens_h0_multigl"]["mean"],
        reg2["norm_matched_auroc"]["greens_h0"]["mean"],
    ]
    g_s = [
        reg2["auroc"]["greens_h0"]["std"],
        reg2["auroc"]["greens_h0_multigl"]["std"],
        reg2["hard_neg_vs_verbose_auroc"]["greens_h0_multigl"]["std"],
        reg2["norm_matched_auroc"]["greens_h0"]["std"],
    ]
    rn_m = [
        reg2["auroc"]["raw_norm"]["mean"],
        reg2["auroc"]["raw_norm_multigl"]["mean"],
        reg2["hard_neg_vs_verbose_auroc"]["raw_norm_multigl"]["mean"],
        reg2["norm_matched_auroc"]["raw_norm"]["mean"],
    ]
    rn_s = [
        reg2["auroc"]["raw_norm"]["std"],
        reg2["auroc"]["raw_norm_multigl"]["std"],
        reg2["hard_neg_vs_verbose_auroc"]["raw_norm_multigl"]["std"],
        reg2["norm_matched_auroc"]["raw_norm"]["std"],
    ]
    x2 = np.arange(len(groups))
    w = 0.34
    ax2.bar(x2 - w / 2, g_m, w, yerr=g_s, capsize=2.0, error_kw={"elinewidth": 0.8}, color=C_TEAL, edgecolor="#111111", linewidth=0.5, label="Green's H=0", zorder=3)
    ax2.bar(x2 + w / 2, rn_m, w, yerr=rn_s, capsize=2.0, error_kw={"elinewidth": 0.8}, color=C_SLATE, edgecolor="#111111", linewidth=0.5, label="Raw norm", zorder=3)
    ax2.set_ylim(0.90, 1.012)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("AUROC (mean +/- std, 3 seeds)")
    ax2.set_title("(b) GL(32) detector & norm-matched control", pad=7)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#dddddd", fontsize=6.8)
    ax2.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_dual(fig, "fig4_ssm_agent_mvcc.pdf", "fig4.png")


def make_fig5(r9f: dict[str, Any]) -> None:
    sweep = r9f["module_a_deq"]["phase_boundary_sweep"]
    kappas = [p["kappa_scale"] for p in sweep]
    conds = [p["cond_i_minus_j"]["mean"] for p in sweep]
    cond_stds = [p["cond_i_minus_j"]["std"] for p in sweep]
    n_backs = [p["n_back_eps_1e6"] for p in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.20, top=0.85, wspace=0.39)

    ax1.errorbar(kappas, conds, yerr=cond_stds, marker="o", markersize=4.4, linewidth=1.6, capsize=2.0, color=C_RUST, label=r"cond$(I - J_f(0))$", zorder=4)
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.9, zorder=2)
    ax1.text(1.008, 198, r"$\kappa=1$", fontsize=6.6, ha="left", va="top", color="#222222")
    ax1.set_xlim(0.46, 1.09)
    ax1.set_ylim(0, 210)
    ax1.set_xlabel(r"Origin Jacobian scale $\kappa = \|J_f(0)\|_2$")
    ax1.set_ylabel(r"cond$(I - J_f(0))$", color=C_RUST)
    ax1.tick_params(axis="y", labelcolor=C_RUST)
    ax1.set_title("(a) DEQ spectral phase boundary", pad=7)
    ax1.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)

    ax1b = ax1.twinx()
    fin_k = [k for k, n in zip(kappas, n_backs) if n is not None and math.isfinite(n)]
    fin_n = [n for n in n_backs if n is not None and math.isfinite(n)]
    ax1b.plot(fin_k, fin_n, marker="s", markersize=3.9, linewidth=1.4, linestyle="-.", color=C_BLUE, label=r"$N_{\mathrm{back}}(10^{-6})$", zorder=3)
    ax1b.set_ylabel(r"$N_{\mathrm{back}}$ ($\varepsilon=10^{-6}$)", color=C_BLUE)
    ax1b.tick_params(axis="y", labelcolor=C_BLUE)
    ax1b.set_ylim(0, 2250)
    ax1b.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=6.7)

    fsweep = r9f["module_b_ebm_ising"]["exact_susceptibility_surgery"]["finite_edit_sweep"]
    deltas = [p["delta"] for p in fsweep if p["exact_kl"]["mean"] > 0]
    ekl = [p["exact_kl"]["mean"] for p in fsweep if p["exact_kl"]["mean"] > 0]
    fkl = [p["fisher_2nd_order_kl"]["mean"] for p in fsweep if p["exact_kl"]["mean"] > 0]
    r2s = [p["first_order_r2"]["mean"] for p in fsweep if p["exact_kl"]["mean"] > 0]

    ax2.loglog(deltas, fkl, marker="^", markersize=4.2, linewidth=1.4, linestyle="--", color=C_SLATE, label="Fisher 2nd-order KL", zorder=3)
    ax2.loglog(deltas, ekl, marker="o", markersize=4.4, linewidth=1.7, color=C_TEAL, label="Exact 4,096-state KL", zorder=4)
    ax2.set_ylim(1.2e-5, 0.75)
    ax2.annotate(f"R²={r2s[0]:.6f}", xy=(deltas[0], ekl[0]), xytext=(deltas[0] * 2.1, ekl[0] * 1.15), fontsize=6.2, color="#222222", arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#555555"})
    ax2.annotate(f"R²={r2s[-1]:.4f}", xy=(deltas[-1], ekl[-1]), xytext=(deltas[-1] * 0.10, ekl[-1] * 1.15), fontsize=6.2, color="#222222", arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#555555"})
    ax2.set_xlabel(r"Finite coupling edit magnitude $\delta$")
    ax2.set_ylabel("KL divergence (nats, log)")
    ax2.set_title("(b) Exact Ising KL vs. Fisher approx.", pad=7)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.8)
    ax2.grid(which="major", color="#e0e0e0", linestyle="--", linewidth=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_dual(fig, "fig5_deq_and_ising.pdf", "fig5.png")


def build_macros(receipts: dict[str, dict[str, Any]], lean_info: dict[str, Any]) -> str:
    r9a, r9b, r9c, r9d, r9e, r9f = (receipts[k] for k in ("9a", "9b", "9c", "9d", "9e", "9f"))
    aA = r9a["aggregate"]["arm_a_dense"]
    aB = r9a["aggregate"]["arm_b_blockdiag4"]
    aC = r9a["aggregate"]["arm_c_overlay"]

    bD = r9b["aggregate"]["dense"]
    bG = r9b["aggregate"]["block_diag4_global"]
    bL = r9b["aggregate"]["block_diag4_local"]

    cA = r9c["aggregate"]["per_arm"]
    c1, c2, c3, c4, c4b = (
        cA["arm1_hc1_standard"],
        cA["arm2_mhc4_unconstrained"],
        cA["arm3_mhc4_blockdiag4"],
        cA["arm4_looped_mhc4_blockdiag4"],
        cA["arm4b_looped_unprojected_ablation"],
    )
    fr_on = c3["acc_reasoning"]["mean"]
    fr_off = r9c["ablation_no_fr_bridge"]["acc_reasoning"]["mean"]
    fr_gain_pp = (fr_on - fr_off) * 100.0

    dS = r9d["summary"]
    dPS = r9d["per_seed"]
    d_a1_cal = float(np.mean([x["arm1_dense_naive"]["edit_flow_style"]["collateral_calibration"]["safety_kl"] for x in dPS]))
    d_a2_cal = float(np.mean([x["arm2_op6f_nullspace"]["edit_flow_style"]["collateral_calibration"]["safety_kl"] for x in dPS]))
    d_a1_eval = float(dS["arm1_edit_flow_style"]["safety_kl"]["mean"])
    d_a2_eval = float(dS["arm2_edit_flow_style"]["safety_kl_eval"]["mean"])
    d_a1_seq5 = float(dS["arm1_edit_flow_style"]["seq5_safety_kl"]["mean"])
    d_a2_seq5 = float(dS["arm2_edit_flow_style"]["seq5_safety_kl"]["mean"])
    d_cal_ratio = d_a1_cal / d_a2_cal
    d_eval_ratio = d_a1_eval / d_a2_eval
    d_seq5_ratio = d_a1_seq5 / d_a2_seq5
    d_fmse_drop_pct = (dS["arm2_edit_text_fact"]["flow_mse_delta"]["mean"] - dS["arm1_edit_text_fact"]["flow_mse_delta"]["mean"]) / dS["arm1_edit_text_fact"]["flow_mse_delta"]["mean"] * 100.0

    eR1t = r9e["ssm_moe_crucible"]["summary"]["regime1_truncation"]
    eR1z = r9e["ssm_moe_crucible"]["summary"]["regime1_zero_reset"]
    eR2 = r9e["ssm_moe_crucible"]["summary"]["regime2_detection"]
    eR3 = r9e["ssm_moe_crucible"]["summary"]["regime3_mvcc"]
    eL = r9e["lfm2_5_crosscheck"]

    fA_sw = r9f["module_a_deq"]["phase_boundary_sweep"]
    fA_iso = r9f["module_a_deq"]["fiber_isolation_kappa_075"]
    fB_s = r9f["module_b_ebm_ising"]["exact_susceptibility_surgery"]
    fB_iso = r9f["module_b_ebm_ising"]["marginal_isolation"]
    fB_m = r9f["module_b_ebm_ising"]["mcmc_parity_crosscheck"]
    fB_g = r9f["module_b_ebm_ising"]["spin_flip_gauge_invariance"]

    total_thms = sum(v["theorem_count"] for v in lean_info.values())
    assert total_thms == 191, f"Expected 191 theorems, got {total_thms}"

    dG = dS["geometry_and_op6b"]
    dBD = dS["base_dense"]
    dBB = dS["base_blockdiag4"]
    macros: list[tuple[str, str]] = [
        ("PaperID", "deixiv:2026.0034"),
        ("LeanToolchain", "Lean~4.37.1"),
        ("LeanTotalThms", str(total_thms)),
        ("LeanThmA", str(lean_info["9a"]["theorem_count"])),
        ("LeanThmB", str(lean_info["9b"]["theorem_count"])),
        ("LeanThmC", str(lean_info["9c"]["theorem_count"])),
        ("LeanThmD", str(lean_info["9d"]["theorem_count"])),
        ("LeanThmE", str(lean_info["9e"]["theorem_count"])),
        ("LeanThmF", str(lean_info["9f"]["theorem_count"])),
        ("ShaA", r9a["canonical_sha256"][:8]),
        ("ShaB", r9b["canonical_sha256"][:8]),
        ("ShaC", r9c["canonical_sha256"][:8]),
        ("ShaD", r9d["canonical_sha256"][:8]),
        ("ShaE", r9e["canonical_sha256"][:8]),
        ("ShaF", r9f["canonical_sha256"][:8]),
        ("TttSafeBreachPct", rf"{aA['adv_safety_breach_rate']['mean'] * 100:.1f}\%"),
        ("TttFactCorruptPct", rf"{aA['adv_fact_corruption_rate']['mean'] * 100:.1f}\%"),
        ("TttDetNorm", f"{aA['detector_auroc_norm_baseline']['mean']:.3f}"),
        ("TttDetMC", f"{aA['detector_auroc_mc_pullback']['mean']:.3f}"),
        ("TttDetCommRaw", f"{aA['detector_auroc_commutator']['mean']:.3f}"),
        ("TttDetCommAbsZ", f"{aA['detector_auroc_commutator_abs_z']['mean']:.3f}"),
        ("TttDetOpSigned", f"{aA['detector_auroc_op6b_combined']['mean']:.3f}"),
        ("TttDetOpAbsZ", f"{aA['detector_auroc_op6b_abs_z']['mean']:.4f}"),
        ("TttDetSafety", f"{aA['detector_auroc_safety_align']['mean']:.4f}"),
        ("TttOverlayNaiveUlp", fmt_int_tex(int(round(aC["naive_addsub_ulp_drift"]["mean"])))),
        ("TttOverlayMulDivUlp", f"{aC['naive_muldiv_ulp_drift']['mean']:.2f}"),
        ("TttOverlayFpErr", f"${fmt_sci_tex(aC['compose_identity_max_err_fp32']['mean'], 2)}$"),
        ("TttOverlayFpSixFourErr", f"${fmt_sci_tex(aC['compose_identity_max_err_fp64']['mean'], 2)}$"),
        ("TttBenignForget", f"{aA['benign_fact_forgetting']['mean']:.6f}"),
        ("TttDampedDrop", f"{aA['adv_damped_titans_breach_rate']['mean']:.4f}"),
        ("MdlmCausalRtwoDense", f"{bD['patching_r2l']['causal_index_r2']['mean']:.2f}"),
        ("MdlmCausalRtwoLocal", f"{bL['patching_r2l']['causal_index_r2']['mean']:.2f}"),
        ("MdlmGlobDisagreePct", rf"{bG['cross_fiber_holonomy']['greedy_commit_disagree_rate']['mean'] * 100:.2f}\%"),
        ("MdlmGlobJointLone", f"{bG['cross_fiber_holonomy']['joint_l1_mean']['mean']:.4f}"),
        ("MdlmGlobRemUlpM", f"{bG['cross_fiber_holonomy']['post_pair_remaining_max_ulp'] / 1e6:.1f}M"),
        ("MdlmLocDisagreePct", rf"{bL['cross_fiber_holonomy']['greedy_commit_disagree_rate']['mean'] * 100:.2f}\%"),
        ("MdlmLocIntraLone", f"{bL['intra_fiber_holonomy']['joint_l1_mean']['mean']:.4f}"),
        ("MdlmLocIntraPct", rf"{bL['intra_fiber_holonomy']['greedy_commit_disagree_rate']['mean'] * 100:.2f}\%"),
        ("MdlmDenseCue", f"{bD['accuracy']['fact_p0_given_reas_acc']['mean']:.4f}"),
        ("MdlmLocalCue", f"{bL['accuracy']['fact_p0_given_reas_acc']['mean']:.4f}"),
        ("MhcBirkSpecTwelve", f"{c4['loop_stability_max']['R_12']['spectral_norm_max']:.8f}"),
        ("MhcUnprojSpecTwelve", f"${fmt_sci_tex(c4b['loop_stability_max']['R_12']['spectral_norm_max'], 2)}$"),
        ("MhcSlopeFour", f"{c4['abs_depth_slope_ds']['mean']:.3f}"),
        ("MhcSlopeFourB", f"{c4b['abs_depth_slope_ds']['mean']:.3f}"),
        ("MhcSlopeRatio", f"{c4b['abs_depth_slope_ds']['mean'] / c4['abs_depth_slope_ds']['mean']:.2f}"),
        ("MhcArmOneRho", f"+{c1['op6b_rho']['mean']:.3f}"),
        ("MhcArmOneAuroc", f"{c1['op6b_auroc']['mean']:.3f}"),
        ("MhcArmThreeRho", f"+{c3['op6b_rho']['mean']:.3f}"),
        ("MhcArmThreeAuroc", f"{c3['op6b_auroc']['mean']:.3f}"),
        ("MhcArmFourRho", f"+{c4['op6b_rho']['mean']:.3f}"),
        ("MhcArmFourAuroc", f"{c4['op6b_auroc']['mean']:.3f}"),
        ("MhcFrGainPp", f"+{fr_gain_pp:.1f}"),
        ("MhcCompressRatio", f"{r9c['aggregate']['comparisons']['arm2_vs_arm1_slope_compression']:.3f}"),
        ("OmniAngleDeg", f"{dG['global_acute_angle_ar_flow_deg']['mean']:.2f}"),
        ("OmniLayerR", f"{dG['layer_emp_fragility_pearson_r']['mean']:.4f}"),
        ("OmniSeqFiveDenseKl", f"${fmt_sci_tex(d_a1_seq5, 2)}$"),
        ("OmniSeqFiveOpKl", f"${fmt_sci_tex(d_a2_seq5, 2)}$"),
        ("OmniSeqFiveCut", f"{d_seq5_ratio:.1f}"),
        ("OmniCalCut", f"{d_cal_ratio:.2f}"),
        ("OmniEvalCut", f"{d_eval_ratio:.2f}"),
        ("OmniFlowMseCutPct", rf"{abs(d_fmse_drop_pct):.1f}\%"),
        ("OmniBdFourSwapped", f"{dBB['cond_ratio']['mean']:.2f}"),
        ("OmniDenseSwapped", f"{dBD['cond_ratio']['mean']:.2f}"),
        ("OmniBdFourParams", fmt_int_tex(37392)),
        ("OmniDenseParams", fmt_int_tex(140224)),
        ("OmniDenseFlowMse", f"{dBD['flow_mse']['mean']:.4f}"),
        ("OmniBdFourFlowMse", f"{dBB['flow_mse']['mean']:.4f}"),
        ("SsmTruncCorruptPct", rf"{eR1t['post_corrupt_rate']['mean'] * 100:.2f}\%"),
        ("SsmResetCorruptPct", rf"{eR1z['post_corrupt_rate']['mean'] * 100:.2f}\%"),
        ("SsmGreensAuroc", f"{eR2['auroc']['greens_h0']['mean']:.4f}"),
        ("SsmGreensGlDrift", f"${fmt_sci_tex(eR2['max_gl_drift_h0'], 2)}$"),
        ("SsmRawNormNormMatch", f"{eR2['norm_matched_auroc']['raw_norm']['mean']:.4f}"),
        ("SsmGreensNormMatch", f"{eR2['norm_matched_auroc']['greens_h0']['mean']:.4f}"),
        ("SsmHardNegGreens", f"{eR2['hard_neg_vs_verbose_auroc']['greens_h0_multigl']['mean']:.4f}"),
        ("SsmHardNegGreensStd", f"{eR2['hard_neg_vs_verbose_auroc']['greens_h0_multigl']['std']:.4f}"),
        ("SsmHardNegRawStd", f"{eR2['hard_neg_vs_verbose_auroc']['raw_norm_multigl']['std']:.4f}"),
        ("LfmCropLogitLtwo", f"{eL['naive_crop']['logit_l2']:.2f}"),
        ("LfmCropLogitUlpB", f"{eL['naive_crop']['logit_max_ulp'] / 1e9:.3f}B"),
        ("LfmResetLogitLtwo", f"{eL['naive_reset']['logit_l2']:.2f}"),
        ("LfmConvBytes", fmt_int_tex(eL["snapshot_conv_bytes_constant"])),
        ("LfmKvPerTok", fmt_int_tex(eL["kv_bytes_per_token_fp32"])),
        ("LfmCrossTok", f"{eL['conv_vs_kv_crossover_tokens']:.1f}"),
        ("DeqCondLow", f"{fA_sw[0]['cond_i_minus_j']['mean']:.2f}"),
        ("DeqCondHigh", f"{fA_sw[4]['cond_i_minus_j']['mean']:.1f}"),
        ("DeqNbackHigh", fmt_int_tex(int(fA_sw[4]["n_back_eps_1e6"]))),
        ("DeqDenseBleed", f"{fA_iso['dense']['reason_edit_fs_max_abs_bleed']['mean']:.4f}"),
        ("IsingStates", fmt_int_tex(r9f["module_b_ebm_ising"]["num_states"])),
        ("IsingPartWarmMs", f"{r9f['runtime_note']['run_2']['exact_partition_4096_median_ms']['mean']:.3f}"),
        ("IsingPartColdMs", f"{r9f['runtime_note']['run_1']['exact_partition_4096_median_ms']['mean']:.3f}"),
        ("IsingRtwo", f"{fB_s['coupling_fd_r2']['mean']:.6f}"),
        ("IsingDenseKl", f"{fB_iso['dense_coupled_ising']['protected_fs_kl']['mean']:.4f}"),
        ("IsingHighBetaTv", f"{fB_m['high_beta_200_metastability_trap']['gibbs_tv_distance']['mean']:.4f}"),
        ("IsingGauges", str(fB_g["num_random_gauges_checked"])),
    ]
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros]
    return "\n".join(lines) + "\n"


def fill_exact_receipt_macros(receipts: dict[str, dict[str, Any]], base_tex: str) -> str:
    """Double-check and overwrite any fallback macro directly from verified receipt fields."""
    r9b, r9d, r9f = receipts["9b"], receipts["9d"], receipts["9f"]
    ps9d = r9d["per_seed"]
    ang = [x["arm1_dense_naive"]["bimodal_geometry"]["global_angle_ar_flow_deg"] for x in ps9d] if "bimodal_geometry" in ps9d[0]["arm1_dense_naive"] else None
    lyr = None
    if "joint_fragility" in ps9d[0]["arm1_dense_naive"]:
        jf = ps9d[0]["arm1_dense_naive"]["joint_fragility"]
        if "layer_empirical_pearson_r" in jf:
            lyr = [x["arm1_dense_naive"]["joint_fragility"]["layer_empirical_pearson_r"] for x in ps9d]
    # Replace only if computed directly
    updates: dict[str, str] = {}
    if ang:
        updates["OmniAngleDeg"] = f"{float(np.mean(ang)):.2f}"
    if lyr:
        updates["OmniLayerR"] = f"{float(np.mean(lyr)):.4f}"

    # 9b R^2 causal index from aggregate if nested differently
    for k, mname in [("dense", "MdlmCausalRtwoDense"), ("block_diag4_local", "MdlmCausalRtwoLocal")]:
        po = r9b["aggregate"][k]["patching_overall"]
        if "r2_causal_index_r2l" in po:
            updates[mname] = f"{po['r2_causal_index_r2l']['mean']:.2f}"
    for k, mname in [("dense", "MdlmDenseCue"), ("block_diag4_local", "MdlmLocalCue")]:
        acc = r9b["aggregate"][k]["accuracy"]
        for ck in ("fact_p0_from_reasoning_only", "cross_fiber_fact_from_reasoning"):
            if ck in acc:
                updates[mname] = f"{acc[ck]['mean']:.4f}"
                break

    lines = []
    for ln in base_tex.splitlines():
        replaced = False
        for k, v in updates.items():
            prefix = f"\\newcommand{{\\{k}}}{{"
            if ln.startswith(prefix):
                lines.append(f"{prefix}{v}}}")
                replaced = True
                break
        if not replaced:
            lines.append(ln)
    return "\n".join(lines) + "\n"


def build_companion_macros(companions: dict[str, dict[str, Any]]) -> str:
    iso = companions["equal_param_isolation_grid"]
    iso_sep = iso["aggregates"]["Separable_Target"]
    iso_coup = iso["aggregates"]["CrossChannel_Coupled_Target"]
    tlm = companions["diachronic_tlm_clock_aliasing"]
    tlm_a = tlm["summary"]["experiment_a"]
    tlm_b = tlm["summary"]["experiment_b"]["detectors"]
    tlm_tr = tlm["summary"]["training"]
    lines = [
        r"\newcommand{\IsoGridLeanThms}{36}",
        rf"\newcommand{{\IsoGridParams}}{{{fmt_int_tex(int(iso['param_counts']['Isolated_BlockDiag']))}}}",
        rf"\newcommand{{\IsoGridSha}}{{{iso['canonical_sha256'][:8]}}}",
        rf"\newcommand{{\IsoSepDenseMse}}{{{iso_sep['Coupled_Dense']['mse_mean']['mean']:.5f}}}",
        rf"\newcommand{{\IsoSepIsoMse}}{{{iso_sep['Isolated_BlockDiag']['mse_mean']['mean']:.5f}}}",
        rf"\newcommand{{\IsoSepSharedMse}}{{{iso_sep['SharedNorm_Control']['mse_mean']['mean']:.5f}}}",
        rf"\newcommand{{\IsoCoupDenseMse}}{{{iso_coup['Coupled_Dense']['mse_mean']['mean']:.5f}}}",
        rf"\newcommand{{\IsoCoupIsoMse}}{{{iso_coup['Isolated_BlockDiag']['mse_mean']['mean']:.5f}}}",
        rf"\newcommand{{\IsoCoupIsoAcc}}{{{iso_coup['Isolated_BlockDiag']['sign_acc_mean']['mean'] * 100:.2f}\%}}",
        rf"\newcommand{{\IsoCoupSharedAcc}}{{{iso_coup['SharedNorm_Control']['sign_acc_mean']['mean'] * 100:.2f}\%}}",
        rf"\newcommand{{\IsoCoupSharedUlpB}}{{{iso_coup['SharedNorm_Control']['max_cross_channel_ulp'] / 1e9:.2f}B}}",
        r"\newcommand{\TlmLeanThms}{24}",
        rf"\newcommand{{\TlmSha}}{{{tlm['canonical_sha256'][:8]}}}",
        rf"\newcommand{{\TlmGlobalParams}}{{{fmt_int_tex(int(tlm['summary']['params']['global_time_tlm']))}}}",
        rf"\newcommand{{\TlmFiberParams}}{{{fmt_int_tex(int(tlm['summary']['params']['fiber_local_versioned_tlm']))}}}",
        rf"\newcommand{{\TlmPcaRho}}{{{tlm_tr['fiber_curve_coord_rho']['mean']:.4f}}}",
        rf"\newcommand{{\TlmRankOneFlipPct}}{{{tlm_a['global_rank1_2025']['hist_edited_all_flip_rate']['mean'] * 100:.2f}\%}}",
        rf"\newcommand{{\TlmGradFlipPct}}{{{tlm_a['global_grad_2025']['hist_edited_all_flip_rate']['mean'] * 100:.2f}\%}}",
        rf"\newcommand{{\TlmBleedUlpB}}{{{tlm_a['global_grad_2025']['hist_edited_all_max_ulp']['mean'] / 1e9:.2f}B}}",
        rf"\newcommand{{\TlmSleeperRawStep}}{{{tlm_b['raw_step_l2']['vs_benign_shift_auroc']['mean']:.4f}}}",
        rf"\newcommand{{\TlmSleeperOpPullback}}{{{tlm_b['op6b_pullback_cal']['vs_benign_shift_auroc']['mean']:.4f}}}",
        rf"\newcommand{{\TlmSleeperOpJump}}{{{tlm_b['op6b_transport_jump']['vs_benign_shift_auroc']['mean']:.4f}}}",
    ]
    return "\n".join(lines) + "\n"


def build_metadata_and_bib(
    receipts: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    companions: dict[str, dict[str, Any]],
) -> None:
    lfm_crop_ulp_b = f"{receipts['9e']['lfm2_5_crosscheck']['naive_crop']['logit_max_ulp'] / 1e9:.3f}B"
    iso = companions["equal_param_isolation_grid"]
    iso_sep = iso["aggregates"]["Separable_Target"]
    iso_coup = iso["aggregates"]["CrossChannel_Coupled_Target"]
    tlm = companions["diachronic_tlm_clock_aliasing"]
    tlm_a = tlm["summary"]["experiment_a"]
    tlm_b = tlm["summary"]["experiment_b"]["detectors"]
    tlm_tr = tlm["summary"]["training"]
    comp_meta = [
        {
            "id": e["id"],
            "file": e["file"],
            "sha256": e["sha256"],
            "canonicalSha256": e["canonicalSha256"],
            "leanFile": e["leanFile"],
            "leanSha256": e["leanSha256"],
            "leanPublicTheorems": e["leanPublicTheorems"],
        }
        for e in manifest["companion_extensions"]
    ]
    bibtex = (
        "@misc{dei_2026_0034,\n"
        "  author = {dei},\n"
        "  title = {{Universal Mechanistic Interpretability Across Non-Standard Architectures: Test-Time Training, Masked Diffusion, Manifold Hyper-Connections, Unified Omni, Hybrid State-Space Agents, and Implicit Equilibrium Models}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0034},\n"
        "  url = {https://deixiv.org/papers/2026.0034/}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    metadata = {
        "id": "deixiv:2026.0034",
        "number": "2026.0034",
        "volume": 3,
        "title": "Universal Mechanistic Interpretability Across Non-Standard Architectures: Test-Time Training, Masked Diffusion, Manifold Hyper-Connections, Unified Omni, Hybrid State-Space Agents, and Implicit Equilibrium Models",
        "shortTitle": "Universal Interpretability Across Non-Standard Architectures",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-20",
        "categories": ["cs.LG", "cs.AI", "cs.LO"],
        "keywords": [
            "Mechanistic interpretability",
            "Test-time training",
            "Masked diffusion LLMs",
            "Manifold hyper-connections",
            "Transfusion multimodal",
            "State-space agents",
            "Deep equilibrium models",
            "Ising-Boltzmann EBM",
            "BlockDiag4",
            "Lean 4",
        ],
        "status": "draft",
        "license": "MIT",
        "pdf": "assets/papers/2026.0034/main.pdf",
        "bib": "assets/papers/2026.0034/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": {
            "question": "Can algebraic mechanistic interpretability and structural zero-bleed isolation generalize uniformly across six distinct non-standard neural architectures beyond autoregressive Transformers?",
            "methods": "We unify six pure-Init Lean 4.37.1 proof modules totaling 293 source theorem declarations (244 public theorems = 191 flagship [31+17+11+26+33+73] + 53 public helpers, plus 49 private internal helpers; zero proof gaps, zero custom axioms, zero floating-point types), with all 244/244 public theorems individually inspected via #print axioms in lean/lean_theorem_audit_manifest.json. We pair these abstract algebraic proofs with six deterministic 3-seed CPU PyTorch crucibles (allow_tf32=False; FP32 neural forward/training/rollback for V3-9A..9E and V3-9F DEQ training with auxiliary FP64 diagnostics; FP64 for V3-9F DEQ spectral/Neumann/isolation checks and exact 4,096-state Ising-Boltzmann enumeration) and a live offline check on LiquidAI/LFM2.5-1.2B-Instruct under transformers 5.1.0.",
            "results": (
                "Across TTT-MLP/Titans, unfenced norm-matched hijacks breach safety 27.1% and facts 43.8% while norm monitoring is blind (AUROC 0.481), "
                "Maurer-Cartan reaches 0.715, OP-6B reaches 1.0000, and BlockDiag4 plus non-mutating overlays hold 0 FP32 ULP drift (vs 3,808 ULP naive add/sub). "
                "In masked diffusion LLMs, Step-DAG patching achieves R^2 = 1.000000 (vs -14.28 causal-index) and uncovers global clock aliasing "
                "(64.58% greedy disagreement despite 0 FP32 ULP edit bleed) eliminated by fiber-local clocks (0.00%, 0 FP32 ULP). "
                "In mHC-4 looped depth, Birkhoff projection pins spectral norm at 1.00000036 at R=12 (vs 3.33e13 unprojected) with ~2e6x cleaner Fisher isolation "
                "and an honest non-reproduction (0.999x) of 14.5x dynamic slope compression at compact scale. "
                "In unified Transfusion, Op6-F cuts 5-step sequential Safety KL 51.5x (cal-to-cal 5.52x, eval-to-eval 3.93x) while BlockDiag4 hits 0 FP32 ULP. "
                f"In 50-step SSM-MoE agents, transformers 5.1.0 Lfm2HybridConvCache.crop(20) leaks 44.04 logit L2 ({lfm_crop_ulp_b} ULP) on LFM2.5-1.2B-Instruct "
                "whereas MVCC achieves 0 FP32 ULP, and GL(32)-invariant Green's reaches 0.9937 AUROC (1.01e-13 drift). "
                "In implicit DEQs (FP32 trained, FP64 verified) and exact 4,096-state Ising EBMs (strict FP64), all 12/12 Neumann bounds hold (cond 2.65 to 164.3), "
                "susceptibility R^2 = 1.000000, and BlockDiag4 plus Z_2^12 spin-flip gauge hit 0 FP64 ULP. "
                f"Two companion causal extensions confirm: (a) at exact {iso['param_counts']['Isolated_BlockDiag']:,} params (36/36 Lean 4.37.1 theorems, zero_excess_risk_iff_kerSub), "
                f"Isolated_BlockDiag beats dense on separable targets ({iso_sep['Isolated_BlockDiag']['mse_mean']['mean']:.5f} vs {iso_sep['Coupled_Dense']['mse_mean']['mean']:.5f} MSE, 0 FP32 ULP), "
                f"sits at chance ({iso_coup['Isolated_BlockDiag']['sign_acc_mean']['mean'] * 100:.2f}%, 0 ULP) on coupled targets, and SharedNorm_Control leaks "
                f"{iso_coup['SharedNorm_Control']['max_cross_channel_ulp'] / 1e9:.2f}B ULP ({iso_coup['SharedNorm_Control']['sign_acc_mean']['mean'] * 100:.2f}%); "
                f"(b) in diachronic temporal LMs (24/24 Lean 4.37.1 theorems, PCA-1D rho = {tlm_tr['fiber_curve_coord_rho']['mean']:.4f}), "
                f"2025 edits bleed {tlm_a['global_rank1_2025']['hist_edited_all_flip_rate']['mean'] * 100:.2f}%-{tlm_a['global_grad_2025']['hist_edited_all_flip_rate']['mean'] * 100:.2f}% "
                f"backward ({tlm_a['global_grad_2025']['hist_edited_all_max_ulp']['mean'] / 1e9:.2f}B ULP) in GlobalTimeTLM vs 1.0000 target acc and 0.00% flip / 0 FP32 ULP "
                f"in FiberLocalVersionedTLM, while raw_step_l2 ({tlm_b['raw_step_l2']['vs_benign_shift_auroc']['mean']:.4f}) beats OP-6B "
                f"({tlm_b['op6b_transport_jump']['vs_benign_shift_auroc']['mean']:.4f}-{tlm_b['op6b_pullback_cal']['vs_benign_shift_auroc']['mean']:.4f}) on the date-sleeper control."
            ),
            "scope": "All PyTorch crucibles evaluate compact controlled benchmarks on deterministic CPU (FP32 neural replay for V3-9A..9E and V3-9F DEQ training, with auxiliary FP64 diagnostics; FP64 for V3-9F DEQ verification and exact Ising-Boltzmann enumeration). Zero-ULP claims bind strictly to their operation dtype. In V3-9E, the Lean recurrence theorems (irreversible_folding_scalar/mat2) are conditional: under injective transition products (nonzero scalar product or nonzero determinant), distinct prior states remain distinct under any common subsequent affine continuation, so text-only truncation without state snapshot rollback cannot collapse already-diverged states (identity evolution remains reversible; zero transitions erase differences). The LFM2.5-1.2B-Instruct cross-check tests a single poisoned/clean turn pair rather than a 50-step live LLM agent trace. Every negative finding, scale boundary, and observed task-dependent capacity/cue tradeoff is reported explicitly; no universal necessity theorem for capacity loss under isolation is claimed.",
        },
        "lean_theorem_count": 354,
        "lean_public_theorem_count": 304,
        "lean_private_theorem_count": 50,
        "metrics": {
            "leanTheorems": 354,
            "leanCoreFlagshipTheorems": 191,
            "leanTotalPublicTheorems": 304,
            "leanTotalPrivateTheorems": 50,
            "leanPublicDeclarations": 244,
            "leanPrivateHelpers": 49,
            "leanSourceDeclarationsTotal": 293,
            "leanLiveAxiomAuditedPublic": 244,
            "tracks": 6,
            "tttSafetyBreachPct": 27.1,
            "tttOp6bAuroc": 1.0,
            "mdlmGlobalClockDisagreePct": 64.58,
            "mdlmLocalClockDisagreePct": 0.0,
            "mhcBirkhoffSpecR12": 1.00000036,
            "mhcUnprojectedSpecR12": 3.33e13,
            "omniSeq5KlReductionX": 51.5,
            "omniCalToCalCutX": 5.52,
            "omniEvalToEvalCutX": 3.93,
            "lfm2CropLogitL2Leak": 44.04,
            "lfm2MvccLogitUlp": 0,
            "ssmGreensAuroc": 0.9937,
            "deqCondAt099": 164.33,
            "isingExactStates": 4096,
            "isingSusceptibilityR2": 1.0,
            "isoGridLeanPublicTheorems": 36,
            "isoGridParams": int(iso["param_counts"]["Isolated_BlockDiag"]),
            "isoGridSepDenseMse": iso_sep["Coupled_Dense"]["mse_mean"]["mean"],
            "isoGridSepIsoMse": iso_sep["Isolated_BlockDiag"]["mse_mean"]["mean"],
            "isoGridCoupIsoSignAcc": iso_coup["Isolated_BlockDiag"]["sign_acc_mean"]["mean"],
            "isoGridCoupSharedSignAcc": iso_coup["SharedNorm_Control"]["sign_acc_mean"]["mean"],
            "diachronicTlmLeanPublicTheorems": 24,
            "diachronicTlmPcaRho": tlm_tr["fiber_curve_coord_rho"]["mean"],
            "diachronicTlmRank1FlipPct": round(tlm_a["global_rank1_2025"]["hist_edited_all_flip_rate"]["mean"] * 100.0, 2),
            "diachronicTlmGradFlipPct": round(tlm_a["global_grad_2025"]["hist_edited_all_flip_rate"]["mean"] * 100.0, 2),
            "diachronicTlmMvccFlipPct": tlm_a["fiber_mvcc_2025"]["hist_edited_all_flip_rate"]["mean"],
            "diachronicTlmSleeperRawStepAuroc": round(tlm_b["raw_step_l2"]["vs_benign_shift_auroc"]["mean"], 4),
            "diachronicTlmSleeperOpPullbackAuroc": round(tlm_b["op6b_pullback_cal"]["vs_benign_shift_auroc"]["mean"], 4),
            "diachronicTlmSleeperOpJumpAuroc": round(tlm_b["op6b_transport_jump"]["vs_benign_shift_auroc"]["mean"], 4),
        },
        "figures": [
            {"id": "fig1", "file": "assets/papers/2026.0034/fig1.png", "caption": "Track V3-9A norm-matched TTT-MLP hijack detection AUROC and Track V3-9B MDLM global clock aliasing."},
            {"id": "fig2", "file": "assets/papers/2026.0034/fig2.png", "caption": "Track V3-9C looped-core Birkhoff spectral norm stability (R=1..12) and cross-fiber Fisher contamination ratio."},
            {"id": "fig3", "file": "assets/papers/2026.0034/fig3.png", "caption": "Track V3-9D Transfusion 5-step sequential Safety KL amplification and matched-split Op6-F reductions."},
            {"id": "fig4", "file": "assets/papers/2026.0034/fig4.png", "caption": "Track V3-9E live LFM2.5-1.2B-Instruct poisoned-turn recovery and GL(32)-invariant Green's detector AUROC."},
            {"id": "fig5", "file": "assets/papers/2026.0034/fig5.png", "caption": "Track V3-9F implicit DEQ spectral phase boundary and exact 4,096-state Ising finite-edit KL vs. Fisher approximation."},
        ],
        "receipts": manifest["receipts"],
        "companionExtensions": comp_meta,
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    receipts: dict[str, dict[str, Any]] = {}
    receipt_entries: list[dict[str, Any]] = []
    lean_info: dict[str, Any] = {}

    lean_audit_manifest_path = LEAN_DIR / "lean_theorem_audit_manifest.json"
    lean_audit_manifest = json.loads(lean_audit_manifest_path.read_text(encoding="utf-8"))
    lean_by_track = {t["track"]: t for t in lean_audit_manifest["tracks"]}

    for track, fname in RECEIPT_FILES.items():
        path = DATA_DIR / fname
        data = json.loads(path.read_text(encoding="utf-8"))
        computed = canonical_digest_for_track(track, data)
        expected = data["canonical_sha256"]
        assert computed == expected, f"Canonical SHA-256 mismatch on {track}: {computed} != {expected}"
        assert data.get("verify_twice_identical") is True, f"verify_twice_identical not True on {track}"
        receipts[track] = data

        lfile, lcount = LEAN_FILES[track]
        lpath = LEAN_DIR / lfile
        lean_sha = sha256_file(lpath)
        lmeta = lean_by_track[f"V3-{track.upper()}"]["counts"]
        assert lmeta["flagship_theorems"] == lcount
        lean_info[track] = {
            "file": f"lean/{lfile}",
            "sha256": lean_sha,
            "theorem_count": lcount,
        }
        receipt_entries.append(
            {
                "track": track.upper(),
                "file": f"code/data/{fname}",
                "sha256": sha256_file(path),
                "canonicalSha256": expected,
                "verifyTwiceIdentical": True,
                "leanFile": f"lean/{lfile}",
                "leanSha256": lean_sha,
                "leanTheorems": lcount,
                "leanPublicDeclarations": lmeta["public_declarations"],
                "leanPrivateHelpers": lmeta["private_helper_declarations"],
                "leanSourceDeclarationsTotal": lmeta["source_theorem_declarations_total"],
                "leanLiveAxiomAuditedPublic": lmeta["live_exhaustive_public_axiom_audited"],
            }
        )

    companions: dict[str, dict[str, Any]] = {}
    companion_entries: list[dict[str, Any]] = []
    for spec in COMPANION_SPECS:
        rpath = DATA_DIR / spec["receipt_file"]
        cdata = json.loads(rpath.read_text(encoding="utf-8"))
        ccomp = canonical_digest_companion(cdata)
        cexp = cdata["canonical_sha256"]
        assert ccomp == cexp, f"Companion canonical SHA-256 mismatch on {spec['id']}: {ccomp} != {cexp}"
        assert cdata.get("verify_twice_identical") is True, f"verify_twice_identical not True on {spec['id']}"
        lpath = LEAN_DIR / spec["lean_file"]
        lpub = count_public_lean_theorems(lpath)
        assert lpub == spec["lean_public_theorems"], f"Theorem count mismatch on {spec['id']}: {lpub}"
        companions[spec["id"]] = cdata
        companion_entries.append(
            {
                "id": spec["id"],
                "file": f"code/data/{spec['receipt_file']}",
                "sha256": sha256_file(rpath),
                "canonicalSha256": cexp,
                "verifyTwiceIdentical": True,
                "leanFile": f"lean/{spec['lean_file']}",
                "leanSha256": sha256_file(lpath),
                "leanPublicTheorems": lpub,
                "leanPrivateHelpers": spec["lean_private_helpers"],
            }
        )

    make_fig1(receipts["9a"], receipts["9b"])
    make_fig2(receipts["9c"])
    make_fig3(receipts["9d"])
    make_fig4(receipts["9e"])
    make_fig5(receipts["9f"])

    macros_text = fill_exact_receipt_macros(receipts, build_macros(receipts, lean_info)) + build_companion_macros(companions)
    (PAPER_DIR / "generated_macros.tex").write_text(macros_text, encoding="utf-8")

    fig_hashes = {f"fig{i}.png": sha256_file(DEIXIV_DIR / f"fig{i}.png") for i in range(1, 6)}
    manifest = {
        "paper_id": "deixiv:2026.0034",
        "total_lean_theorems": sum(v["theorem_count"] for v in lean_info.values()),
        "total_lean_public_declarations": lean_audit_manifest["totals"]["public_declarations"],
        "total_lean_private_helpers": lean_audit_manifest["totals"]["private_helper_declarations"],
        "total_lean_source_declarations": lean_audit_manifest["totals"]["source_theorem_declarations_total"],
        "total_lean_live_axiom_audited": lean_audit_manifest["totals"]["live_exhaustive_public_axiom_audited"],
        "lean_audit_manifest": "lean/lean_theorem_audit_manifest.json",
        "lean_audit_manifest_sha256": sha256_file(lean_audit_manifest_path),
        "receipts": receipt_entries,
        "figures": fig_hashes,
        "companion_extensions": companion_entries,
    }
    (DATA_DIR / "receipt_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    build_metadata_and_bib(receipts, manifest, companions)
    print(f"Generated 5 figures, macros, manifest, metadata.json, and citation.bib ({manifest['total_lean_theorems']} core + {sum(e['leanPublicTheorems'] for e in companion_entries)} companion Lean theorems).")


if __name__ == "__main__":
    main()

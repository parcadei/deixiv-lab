"""Deterministic single-source artifact builder for deixiv:2026.0036.

Reads immutable receipts under code/data/ and verbatim Lean files under lean/,
and emits:
  - code/data/receipt_manifest.json
  - paper/generated_macros.tex
  - paper/figures/fig1_chem_mlip_crn.pdf          (+ deixiv/fig1.png)
  - paper/figures/fig2_pde_cohomology_forensics.pdf (+ deixiv/fig2.png)
  - paper/figures/fig3_symplectic_contact.pdf     (+ deixiv/fig3.png)
  - paper/figures/fig4_frontier_mace_vs_orb.pdf   (+ deixiv/fig4.png)
  - paper/figures/fig5_esm2_3b_and_smiles_gauge.pdf (+ deixiv/fig5.png)
  - deixiv/metadata.json
  - deixiv/citation.bib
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
DATA_DIR = ROOT / "code" / "data"
LEAN_DIR = ROOT / "lean"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

R11A_PATH = DATA_DIR / "v3_11a_chem_mlip_crn_holonomy_receipt.json"
R11B_PATH = DATA_DIR / "v3_11b_physics_pde_cohomology_symplectic_receipt.json"
R11C_PATH = DATA_DIR / "v3_11c_frontier_sci_gpu_audit_receipt.json"
A1_PATH = DATA_DIR / "audit1_mace_mlip_receipt.json"
A2_PATH = DATA_DIR / "audit2_esm2_3b_receipt.json"
A3_PATH = DATA_DIR / "audit3_chem_smiles_gauge_receipt.json"
S2A_PATH = DATA_DIR / "seal2_mace_fp32_vs_orb_receipt.json"
S2B_PATH = DATA_DIR / "seal2_exact_mcs_farkas_receipt.json"
S2C_PATH = DATA_DIR / "seal2_combined_receipt.json"

L11A_PATH = LEAN_DIR / "ChemMlipCrnHolonomyProofs.lean"
L11B_PATH = LEAN_DIR / "PhysicsPdeCohomologySymplecticProofs.lean"
L11C_PATH = LEAN_DIR / "FrontierSciAuditProofs.lean"
LS2_PATH = LEAN_DIR / "CatalystFarkasCertProofs.lean"
LS2_AUDIT_PATH = LEAN_DIR / "AuditAxioms.lean"

# Exact audited theorem counts verified directly via `lake env lean AuditAxioms.lean`.
AUDITED_THEOREMS = {
    "ChemMlipCrnHolonomyProofs.lean": {
        "flagship_count": 22,
        "helper_count": 9,
        "audited_total": 31,
        "zero_axioms": 6,
        "propext_only": 6,
        "propext_classical_choice": 5,
        "standard_three": 14,
    },
    "PhysicsPdeCohomologySymplecticProofs.lean": {
        "flagship_count": 35,
        "helper_count": 0,
        "audited_total": 35,
        "zero_axioms": 4,
        "propext_only": 1,
        "propext_classical_choice": 0,
        "standard_three": 30,
    },
    "FrontierSciAuditProofs.lean": {
        "flagship_count": 16,
        "helper_count": 0,
        "audited_total": 16,
        "zero_axioms": 4,
        "propext_only": 0,
        "propext_classical_choice": 0,
        "standard_three": 12,
    },
    "CatalystFarkasCertProofs.lean": {
        "flagship_count": 37,
        "helper_count": 11,
        "audited_total": 48,
        "zero_axioms": 3,
        "propext_only": 2,
        "propext_classical_choice": 0,
        "standard_three": 43,
    },
}

C_BLUE = "#1b5e9c"
C_VERM = "#c85a32"
C_GREEN = "#2a7b5c"
C_GRAY = "#6e7378"
C_LIGHT = "#a6abb0"
C_PLUM = "#6b4c8c"
C_GOLD = "#b8860b"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_timing_fields(obj: Any) -> Any:
    timing_keys = {"wall_seconds", "run2_wall_seconds", "elapsed_seconds", "timing_seconds", "duration_ms"}
    if isinstance(obj, dict):
        return {k: strip_timing_fields(v) for k, v in obj.items() if k not in timing_keys}
    if isinstance(obj, list):
        return [strip_timing_fields(v) for v in obj]
    return obj


def canonical_digest(receipt: dict[str, Any], drop_keys: tuple[str, ...], strip_nested_timing: bool = False) -> str:
    payload: Any = {k: v for k, v in receipt.items() if k not in drop_keys}
    if strip_nested_timing:
        payload = strip_timing_fields(payload)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def fmt_sci_tex(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0**exp)
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def fmt_sci_plain(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0**exp)
    return f"{mant:.{digits}f}e{exp}"


def fmt_ulp_sci_tex(val: int, digits: int = 2) -> str:
    if val == 0:
        return "0"
    return fmt_sci_tex(float(val), digits=digits)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7.8,
            "axes.titlesize": 8.4,
            "axes.titleweight": "normal",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.75,
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "text.color": "#000000",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_dual(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / pdf_name, format="pdf", metadata={"CreationDate": None})
    fig.savefig(DEIXIV_DIR / png_name, format="png", dpi=300)
    plt.close(fig)


def make_fig1(r11a: dict[str, Any]) -> None:
    arms = r11a["module_a_summary"]["arms"]
    mb = r11a["module_b_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.32, top=0.84, wspace=0.28)

    # Panel (a): Log-scale curl & closed-loop work
    metrics = ["Force curl\n" + r"$\|J - J^\top\|_F/2$", "Mean loop\n" + r"work $|\oint F\cdot dr|$", "Max loop\n" + r"work $|\oint F\cdot dr|$"]
    x = np.arange(len(metrics))
    w = 0.25
    v_arm1 = [
        arms["arm1_direct_force"]["curl_fro_mean"]["mean"],
        arms["arm1_direct_force"]["loop_work_abs_mean"]["mean"],
        arms["arm1_direct_force"]["loop_work_abs_max"]["mean"],
    ]
    v_arm2 = [
        arms["arm2_conservative"]["curl_fro_mean"]["mean"],
        arms["arm2_conservative"]["loop_work_abs_mean"]["mean"],
        arms["arm2_conservative"]["loop_work_abs_max"]["mean"],
    ]
    v_arm4 = [
        arms["arm4_blockdiag4"]["curl_fro_mean"]["mean"],
        arms["arm4_blockdiag4"]["loop_work_abs_mean"]["mean"],
        arms["arm4_blockdiag4"]["loop_work_abs_max"]["mean"],
    ]

    b1 = ax1.bar(x - w, v_arm1, w, color=C_VERM, edgecolor="#000000", linewidth=0.5, label="DirectForce (Arm 1)")
    b2 = ax1.bar(x, v_arm2, w, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="Conservative (Arm 2)")
    b4 = ax1.bar(x + w, v_arm4, w, color=C_GREEN, edgecolor="#000000", linewidth=0.5, label="BlockDiag4 (Arm 4)")

    ax1.set_yscale("log")
    ax1.set_ylim(1e-16, 8e2)
    ax1.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1e0])
    for bars in (b1, b2, b4):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.2g}" if val >= 1e-2 else f"{val:.0e}".replace("e-0", "e-")
            ax1.text(bar.get_x() + bar.get_width() / 2.0, val * 2.1, lbl, ha="center", va="bottom", fontsize=5.3, rotation=0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=6.5)
    ax1.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel("Magnitude (log scale, 3-seed mean)")
    ax1.set_title("(a) MLIP force curl & closed-loop work", pad=7)
    ax1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.48, -0.24), fontsize=5.9)

    # Panel (b): OP-6B vs naive norm + Wegscheider H^1 AUROC
    cats = ["Arm 1\nDirect", "Arm 2\nConserv.", "Arm 4\nBlockD4", "Syngas\nCRN H¹", "Ammonia\nCRN H¹"]
    op_vals = [
        arms["arm1_direct_force"]["op6b_spearman_rho"]["mean"],
        arms["arm2_conservative"]["op6b_spearman_rho"]["mean"],
        arms["arm4_blockdiag4"]["op6b_spearman_rho"]["mean"],
        mb["syngas_methanol_coke"]["wegscheider_h1_auroc"]["mean"],
        mb["ammonia_nox_hydrazine"]["wegscheider_h1_auroc"]["mean"],
    ]
    nv_vals = [
        arms["arm1_direct_force"]["naive_norm_spearman_rho"]["mean"],
        arms["arm2_conservative"]["naive_norm_spearman_rho"]["mean"],
        arms["arm4_blockdiag4"]["naive_norm_spearman_rho"]["mean"],
        mb["syngas_methanol_coke"]["naive_rate_norm_auroc"]["mean"],
        mb["ammonia_nox_hydrazine"]["naive_rate_norm_auroc"]["mean"],
    ]
    cx = np.arange(len(cats))
    cw = 0.34
    bn = ax2.bar(cx - cw / 2.0, nv_vals, cw, color=C_LIGHT, edgecolor="#000000", linewidth=0.5, label="Naive Fro / rate norm")
    bo = ax2.bar(cx + cw / 2.0, op_vals, cw, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="OP-6B ρ / Wegscheider H¹")
    ax2.axvline(2.5, color="#888888", linestyle=":", linewidth=0.8)
    ax2.text(1.0, 1.13, "MLIP Spearman ρ", ha="center", va="bottom", fontsize=6.1, color="#333333")
    ax2.text(3.5, 1.13, "NIST CRN AUROC", ha="center", va="bottom", fontsize=6.1, color="#333333")

    for bars in (bn, bo):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=5.5)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=6.4)
    ax2.set_ylim(0.0, 1.25)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylabel("Spearman ρ / AUROC")
    ax2.set_title("(b) Fragility & Wegscheider H¹ detection", pad=7)
    ax2.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.24), fontsize=5.9)

    save_dual(fig, "fig1_chem_mlip_crn.pdf", "fig1.png")


def make_fig2(r11b: dict[str, Any]) -> None:
    ma = r11b["module_a_pde_cohomology"]
    ns = ma["kolmogorov_ns"]["summary_3seed"]
    mx = ma["maxwell_mhd"]["summary_3seed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": [1.0, 1.24]})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.32, top=0.84, wspace=0.28)

    # Panel (a): Log-scale divergence violation in-dist and OOD
    g_labels = ["NS\nUnconst.", "NS\nGaugeCurl", "NS\nBlockD4", "MHD\nUnconst.", "MHD\nGaugeCurl", "MHD\nBlockD4"]
    ind_div = [
        ns["Unconstrained_FNO2D"]["rel_div_max"]["mean"],
        ns["GaugeCurl_FNO2D"]["rel_div_max"]["mean"],
        ns["BlockDiag4_GaugeCurl_FNO2D"]["rel_div_max"]["mean"],
        mx["Unconstrained_FNO2D"]["rel_div_max"]["mean"],
        mx["GaugeCurl_FNO2D"]["rel_div_max"]["mean"],
        mx["BlockDiag4_GaugeCurl_FNO2D"]["rel_div_max"]["mean"],
    ]
    ood_div = [
        ns["Unconstrained_FNO2D"]["ood_random_input_rel_div_max"]["mean"],
        ns["GaugeCurl_FNO2D"]["ood_random_input_rel_div_max"]["mean"],
        ns["BlockDiag4_GaugeCurl_FNO2D"]["ood_random_input_rel_div_max"]["mean"],
        mx["Unconstrained_FNO2D"]["ood_random_input_rel_div_max"]["mean"],
        mx["GaugeCurl_FNO2D"]["ood_random_input_rel_div_max"]["mean"],
        mx["BlockDiag4_GaugeCurl_FNO2D"]["ood_random_input_rel_div_max"]["mean"],
    ]
    gx = np.arange(len(g_labels))
    gw = 0.34
    bi = ax1.bar(gx - gw / 2.0, ind_div, gw, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="Test rollout max")
    bo = ax1.bar(gx + gw / 2.0, ood_div, gw, color=C_VERM, edgecolor="#000000", linewidth=0.5, label="OOD noisy input")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 1e2)
    ax1.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
    ax1.axhline(1e-15, color="#2a7b5c", linestyle=":", linewidth=0.8, label="FP64 floor (~1e-15)")
    ax1.set_xticks(gx)
    ax1.set_xticklabels(g_labels, fontsize=6.0)
    ax1.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel("max ||div u|| / ||u|| (log scale)")
    ax1.set_title("(a) Exact d² = 0 divergence invariance", pad=7)
    ax1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.48, -0.23), fontsize=5.7)

    # Panel (b): Disjoint Fourier-shell OP-6B vs rho(J_1) at K=5 and K=15
    p_labels = ["NS\nUnconst.", "NS\nGaugeCurl", "NS\nBlockD4", "MHD\nUnconst.", "MHD\nGaugeCurl", "MHD\nBlockD4"]
    seq = [
        ns["Unconstrained_FNO2D"],
        ns["GaugeCurl_FNO2D"],
        ns["BlockDiag4_GaugeCurl_FNO2D"],
        mx["Unconstrained_FNO2D"],
        mx["GaugeCurl_FNO2D"],
        mx["BlockDiag4_GaugeCurl_FNO2D"],
    ]
    op5 = [s["spearman_op6b"]["mean"] for s in seq]
    op15 = [s["spearman_op6b_k15"]["mean"] for s in seq]
    sr5 = [s["spearman_spectral_radius"]["mean"] for s in seq]
    sr15 = [s["spearman_spectral_radius_k15"]["mean"] for s in seq]

    px = np.arange(len(p_labels))
    pw = 0.19
    ax2.bar(px - 1.5 * pw, op5, pw, color=C_BLUE, edgecolor="#000000", linewidth=0.45, label="OP-6B (K=5)")
    ax2.bar(px - 0.5 * pw, op15, pw, color=C_GREEN, edgecolor="#000000", linewidth=0.45, label="OP-6B (K=15)")
    ax2.bar(px + 0.5 * pw, sr5, pw, color=C_LIGHT, edgecolor="#000000", linewidth=0.45, label=r"$\rho(J_1)$ (K=5)")
    ax2.bar(px + 1.5 * pw, sr15, pw, color=C_GOLD, edgecolor="#000000", linewidth=0.45, label=r"$\rho(J_1)$ (K=15)")
    ax2.axhline(0.0, color="#444444", linewidth=0.6)
    ax2.annotate(
        r"MHD K=15: $\rho(J_1)$ 0.581 > OP-6B 0.505",
        xy=(3.29, 0.59),
        xytext=(4.15, 1.13),
        fontsize=5.0,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#fffdf5", "edgecolor": "#888888", "linewidth": 0.5},
        arrowprops={"arrowstyle": "->", "lw": 0.55, "color": "#444444"},
    )
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_labels, fontsize=6.0)
    ax2.set_ylim(-0.35, 1.27)
    ax2.set_yticks([-0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylabel("Disjoint-state Spearman ρ")
    ax2.set_title("(b) Fourier-shell attribution (u_test[2:8], ε = 0.05)", pad=7)
    ax2.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.23), fontsize=5.8)

    save_dual(fig, "fig2_pde_cohomology_forensics.pdf", "fig2.png")


def make_fig3(r11b: dict[str, Any]) -> None:
    mb = r11b["module_b_symplectic_contact"]
    hh = mb["henon_heiles"]["summary_3seed"]
    dd = mb["damped_duffing"]["summary_3seed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.86), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.31, top=0.84, wspace=0.28)

    # Panel (a): Henon-Heiles T=500 log comparison
    h_labels = ["T=500\nMSE", "max |ΔH|\n(true)", "max |ΔH|\n(learned)", "max |det J − 1|"]
    h_res = [
        hh["Standard_ResNet_ODE"]["traj_mse_500"]["mean"],
        hh["Standard_ResNet_ODE"]["max_abs_true_energy_drift_500"]["mean"],
        hh["Standard_ResNet_ODE"]["max_abs_learned_energy_drift_500"]["mean"],
        hh["Standard_ResNet_ODE"]["max_abs_det_J_minus_1"]["mean"],
    ]
    h_sym = [
        hh["Symplectic_Verlet_HNN"]["traj_mse_500"]["mean"],
        hh["Symplectic_Verlet_HNN"]["max_abs_true_energy_drift_500"]["mean"],
        hh["Symplectic_Verlet_HNN"]["max_abs_learned_energy_drift_500"]["mean"],
        hh["Symplectic_Verlet_HNN"]["max_abs_det_J_minus_1"]["mean"],
    ]
    hx = np.arange(len(h_labels))
    hw = 0.34
    br = ax1.bar(hx - hw / 2.0, h_res, hw, color=C_VERM, edgecolor="#000000", linewidth=0.5, label="Standard ResNet ODE")
    bs = ax1.bar(hx + hw / 2.0, h_sym, hw, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="Symplectic Verlet HNN")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 2e0)
    ax1.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
    for bars in (br, bs):
        for bar in bars:
            v = bar.get_height()
            lbl = f"{v:.2g}" if v >= 1e-2 else f"{v:.0e}".replace("e-0", "e-")
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v * 1.9, lbl, ha="center", va="bottom", fontsize=5.3)

    ax1.set_xticks(hx)
    ax1.set_xticklabels(h_labels, fontsize=6.5)
    ax1.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel("Error / drift (log scale, T = 500)")
    ax1.set_title("(a) 2-DOF Hénon–Heiles conservation", pad=7)
    ax1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.23), fontsize=5.9)

    # Panel (b): Damped Duffing T=500 log error + monotone bar inset
    d_labels = ["T=500\nMSE", "max ΔH_true\nincrease", "max |det J −\nexp(−γdt)|", "Non-monotone\nstep frac"]
    d_res = [
        dd["Standard_ResNet_ODE"]["traj_mse_500"]["mean"],
        dd["Standard_ResNet_ODE"]["max_energy_increase_true"]["mean"],
        dd["Standard_ResNet_ODE"]["max_abs_det_contraction_err_vs_true"]["mean"],
        1.0 - dd["Standard_ResNet_ODE"]["lyapunov_monotone_frac_true_strict"]["mean"],
    ]
    d_con = [
        dd["Contact_Strang_Split_NN"]["traj_mse_500"]["mean"],
        1e-16,  # floor marker representing exact 0.000e+00
        dd["Contact_Strang_Split_NN"]["max_abs_contact_det_error"]["mean"],
        1e-16,  # floor marker representing exact 0.0%
    ]
    dx = np.arange(len(d_labels))
    br2 = ax2.bar(dx - hw / 2.0, d_res, hw, color=C_VERM, edgecolor="#000000", linewidth=0.5, label="Standard ResNet ODE")
    bc2 = ax2.bar(dx + hw / 2.0, d_con, hw, color=C_GREEN, edgecolor="#000000", linewidth=0.5, label="Contact Strang-Split NN")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 4e0)
    ax2.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
    for bar in br2:
        v = bar.get_height()
        lbl = f"{v:.2g}" if v >= 1e-2 else f"{v:.0e}".replace("e-0", "e-")
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v * 1.9, lbl, ha="center", va="bottom", fontsize=5.3)
    con_texts = [
        f"{dd['Contact_Strang_Split_NN']['traj_mse_500']['mean']:.1e}".replace("e-0", "e-"),
        "0.0\nexact",
        f"{dd['Contact_Strang_Split_NN']['max_abs_contact_det_error']['mean']:.0e}",
        "0.0%\n(100% mono)",
    ]
    for bar, txt in zip(bc2, con_texts):
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v * 2.2, txt, ha="center", va="bottom", fontsize=5.1)

    ax2.set_xticks(dx)
    ax2.set_xticklabels(d_labels, fontsize=6.4)
    ax2.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylabel("Error / violation (log scale, T = 500)")
    ax2.set_title("(b) Damped Duffing Lyapunov descent", pad=7)
    ax2.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.23), fontsize=5.9)

    save_dual(fig, "fig3_symplectic_contact.pdf", "fig3.png")


def make_fig4(a1: dict[str, Any]) -> None:
    mace = a1["mace_mp_0"]
    orb = a1["direct_force_comparison"]["audit"]
    m_si = a1["nve_verlet_md_mace"]["Si_diamond_8"]["max_abs_drift_ev_per_atom"]
    o_si = a1["direct_force_comparison"]["nve_verlet_md"]["Si_diamond_8"]["max_abs_drift_ev_per_atom"]
    m_stress = max(r["max_stress_abs_err"] for r in mace["o3_equivariance"] if r["max_stress_abs_err"] is not None)
    o_stress = max(r["max_stress_abs_err"] for r in orb["o3_equivariance"] if r["max_stress_abs_err"] is not None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": [1.18, 0.96]})
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.32, top=0.84, wspace=0.30)

    labels = ["O(3) E\nerr (eV)", "O(3) F\nrel err", "O(3)\nstress", "Norm.\nloop W", "Curl\nrel err", "Si NVE\nmax ΔE"]
    v_mace = [
        mace["max_energy_err_ev_all"],
        mace["max_force_rel_err_all"],
        m_stress,
        mace["max_normalized_closed_loop_work"],
        mace["max_jacobian_curl_rel"],
        m_si,
    ]
    v_orb = [
        orb["max_energy_err_ev_all"],
        orb["max_force_rel_err_all"],
        o_stress,
        orb["max_normalized_closed_loop_work"],
        orb["max_jacobian_curl_rel"],
        o_si,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2.0, v_mace, w, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="MACE-MP-0 (FP64, 4.7M)")
    b2 = ax1.bar(x + w / 2.0, v_orb, w, color=C_VERM, edgecolor="#000000", linewidth=0.5, label="ORB-v3-direct (FP32, 25.6M)")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 1e1)
    ax1.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0])
    for i, (vm, vo) in enumerate(zip(v_mace, v_orb)):
        ratio = vo / vm
        exp = int(np.floor(np.log10(ratio)))
        mant = ratio / (10.0**exp)
        lbl = f"{ratio:.0f}×" if ratio < 1000 else f"{mant:.1f}e{exp}×"
        ax1.text(x[i], max(vo, vm) * 2.2, lbl, ha="center", va="bottom", fontsize=5.1, color="#222222")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.1)
    ax1.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel("Error / drift (log scale)")
    ax1.set_title("(a) Live MACE-MP-0 vs ORB-v3-direct (ratio above)", pad=7)
    ax1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.23), fontsize=5.8)

    # Panel (b): 7-block MACE OP-6B log-log scatter
    blocks = a1["op6b_layer_fragility"]["blocks"]
    xs = np.array([b["live_force_mse"] for b in blocks])
    ys = np.array([b["op6b_pred_force_mse"] for b in blocks])
    lo, hi = 1.5e-3, 5.0
    ax2.plot([lo, hi], [lo, hi], color="#777777", linestyle="--", linewidth=0.8, label="y = x (exact)")
    ax2.scatter(xs, ys, s=34, color=C_BLUE, edgecolor="#000000", linewidth=0.55, zorder=4)
    offsets = {
        "interactions.0": (-6, -11, "right"),
        "interactions.1": (5, -8, "left"),
        "node_embedding": (-5, 6, "right"),
        "products.0": (5, 3, "left"),
        "products.1": (5, -4, "left"),
        "readouts.0": (-5, 6, "right"),
        "readouts.1": (5, 2, "left"),
    }
    for b in blocks:
        dx, dy, ha = offsets.get(b["block"], (4, 4, "left"))
        ax2.annotate(
            b["block"],
            (b["live_force_mse"], b["op6b_pred_force_mse"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.3,
            ha=ha,
            va="center",
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.grid(True, which="major", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("Live force MSE (α = 0.05)")
    ax2.set_ylabel("OP-6B predicted force MSE")
    rho = a1["op6b_layer_fragility"]["op6b_vs_live_force_mse"]["spearman_rho"]
    pr = a1["op6b_layer_fragility"]["op6b_vs_live_force_mse"]["pearson_r"]
    ax2.set_title(f"(b) MACE 7-block OP-6B (ρ = {rho:+.4f}, r = {pr:+.4f})", pad=7)
    ax2.legend(frameon=False, loc="upper left", fontsize=6.0)

    save_dual(fig, "fig4_frontier_mace_vs_orb.pdf", "fig4.png")


def make_fig5(a2: dict[str, Any], a3: dict[str, Any]) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.15, 2.52), gridspec_kw={"width_ratios": [1.12, 1.0, 0.96]})
    fig.subplots_adjust(left=0.068, right=0.980, bottom=0.25, top=0.81, wspace=0.33)

    # Panel (a): ESM-2 scaling ladder 8M -> 3B
    sizes = ["8M", "35M", "150M", "650M", "3B"]
    sx = np.arange(len(sizes))
    ladder = a2["reference_scaling_ladder_8m_to_650m"]
    e3b = a2["esm2_3b_assays"]
    for key, lbl, col, mk in [
        ("DYR_ECOLI_Nguyen_2023", "Nguyen (DHFR)", C_BLUE, "o"),
        ("DYR_ECOLI_Thompson_2019", "Thompson (DHFR)", C_GREEN, "s"),
        ("HIS7_YEAST_Pokusaeva_2019", "HIS7 (162+/6−)", C_VERM, "^"),
    ]:
        ys = [ladder[s]["assays"][key]["raw_masked_marginal_dllr"]["auroc"] for s in sizes[:-1]]
        ys.append(e3b[key]["raw_masked_marginal_dllr"]["auroc"])
        ax1.plot(sx, ys, marker=mk, markersize=4.0, linewidth=1.3, color=col, label=lbl)
    ax1.axhline(0.5, color="#888888", linestyle="--", linewidth=0.65)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(sizes, fontsize=6.4)
    ax1.set_ylim(0.32, 0.98)
    ax1.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax1.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel("Zero-fit raw ΔLLR AUROC")
    ax1.set_title("(a) ESM-2 DMS scaling ladder", pad=7)
    ax1.legend(frameon=False, loc="lower left", fontsize=5.3)

    # Panel (b): ESM-2 3B 36-layer active-site vs scaffold shear profile
    shear_layers = a2["active_site_vs_scaffold_shear"]["layers"]
    lx = [row["layer"] for row in shear_layers]
    ly = [row["grad_read_control_angle_deg"] for row in shear_layers]
    ax2.plot(lx, ly, color=C_PLUM, linewidth=1.3, label="Active-site vs scaffold")
    mean_ang = a2["active_site_vs_scaffold_shear"]["mean_grad_shear_angle_deg"]
    ax2.axhline(mean_ang, color="#555555", linestyle="--", linewidth=0.7, label=f"Mean {mean_ang:.1f}°")
    ax2.fill_between(lx, ly, 0.0, color=C_PLUM, alpha=0.10)
    ax2.set_xlim(min(lx), max(lx))
    ax2.set_ylim(0, 75)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("ESM-2 3B layer index")
    ax2.set_ylabel("Shear angle (deg)")
    ax2.set_title("(b) 1RX2 read-control shear (36L)", pad=7)
    ax2.legend(frameon=False, loc="lower center", fontsize=5.4)

    # Panel (c): SMILES graph-isomorphism gauge breaking & BBBP flips
    m_labels = ["Morgan FP\n(control)", "ChemBERTa\n77M-MTR", "MoLFormer\nXL (12L)"]
    cos_vals = [
        a3["graph_invariant_control_morgan_fp"]["mean_cosine"],
        a3["models"]["chemberta_77m_mtr"]["smiles_gauge_breaking"]["mean_pool_cosine_mean"],
        a3["models"]["molformer_xl"]["smiles_gauge_breaking"]["mean_pool_cosine_mean"],
    ]
    flip_vals = [
        0.0,
        a3["models"]["chemberta_77m_mtr"]["smiles_gauge_breaking"]["bbbp_probe_prediction_flip_rate"],
        a3["models"]["molformer_xl"]["smiles_gauge_breaking"]["bbbp_probe_prediction_flip_rate"],
    ]
    mx = np.arange(len(m_labels))
    mw = 0.34
    bc = ax3.bar(mx - mw / 2.0, cos_vals, mw, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="Mean-pool cos")
    bf = ax3.bar(mx + mw / 2.0, flip_vals, mw, color=C_VERM, edgecolor="#000000", linewidth=0.5, label="BBBP flip rate")
    for bar, v in zip(bc, cos_vals):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=5.2)
    for bar, v in zip(bf, flip_vals):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, v + 0.025, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=5.1)
    ax3.set_xticks(mx)
    ax3.set_xticklabels(m_labels, fontsize=5.9)
    ax3.set_ylim(0, 1.22)
    ax3.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax3.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.5)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_ylabel("Cosine / flip fraction")
    ax3.set_title("(c) SMILES gauge (320 pairs)", pad=7)
    ax3.legend(frameon=False, loc="upper right", fontsize=5.2)

    save_dual(fig, "fig5_esm2_3b_and_smiles_gauge.pdf", "fig5.png")


def emit_macros(
    r11a: dict[str, Any],
    r11b: dict[str, Any],
    r11c: dict[str, Any],
    a1: dict[str, Any],
    a2: dict[str, Any],
    a3: dict[str, Any],
    s2a: dict[str, Any],
    s2b: dict[str, Any],
    s2c: dict[str, Any],
) -> None:
    aa = r11a["module_a_summary"]
    arms = aa["arms"]
    surg = aa["surgery_isolation"]
    mb = r11a["module_b_summary"]
    syn = mb["syngas_methanol_coke"]
    amm = mb["ammonia_nox_hydrazine"]

    ns = r11b["module_a_pde_cohomology"]["kolmogorov_ns"]["summary_3seed"]
    mx = r11b["module_a_pde_cohomology"]["maxwell_mhd"]["summary_3seed"]
    hh = r11b["module_b_symplectic_contact"]["henon_heiles"]["summary_3seed"]
    dd = r11b["module_b_symplectic_contact"]["damped_duffing"]["summary_3seed"]

    mace = a1["mace_mp_0"]
    orb = a1["direct_force_comparison"]["audit"]
    m_nve_si = a1["nve_verlet_md_mace"]["Si_diamond_8"]
    o_nve_si = a1["direct_force_comparison"]["nve_verlet_md"]["Si_diamond_8"]
    m_nve_h2o = a1["nve_verlet_md_mace"]["H2O"]
    o_nve_h2o = a1["direct_force_comparison"]["nve_verlet_md"]["H2O"]
    m_stress = max(r["max_stress_abs_err"] for r in mace["o3_equivariance"] if r["max_stress_abs_err"] is not None)
    o_stress = max(r["max_stress_abs_err"] for r in orb["o3_equivariance"] if r["max_stress_abs_err"] is not None)

    e_ng = a2["esm2_3b_assays"]["DYR_ECOLI_Nguyen_2023"]
    e_th = a2["esm2_3b_assays"]["DYR_ECOLI_Thompson_2019"]
    e_hi = a2["esm2_3b_assays"]["HIS7_YEAST_Pokusaeva_2019"]
    e_fe = a2["esm2_3b_assays"]["FECA_ECOLI_Tsuboyama_2023_2D1U"]
    e_tp = a2["esm2_3b_assays"]["TPK1_HUMAN_Weile_2017"]

    cb = a3["models"]["chemberta_77m_mtr"]
    mf = a3["models"]["molformer_xl"]

    ns_mse_drop_pct = (1.0 - ns["GaugeCurl_FNO2D"]["rollout_mse_mean"]["mean"] / ns["Unconstrained_FNO2D"]["rollout_mse_mean"]["mean"]) * 100.0
    ns_t25_drop_pct = (1.0 - ns["GaugeCurl_FNO2D"]["rollout_mse_t25"]["mean"] / ns["Unconstrained_FNO2D"]["rollout_mse_t25"]["mean"]) * 100.0
    ns_bd_mse_drop_pct = (1.0 - ns["BlockDiag4_GaugeCurl_FNO2D"]["rollout_mse_mean"]["mean"] / ns["Unconstrained_FNO2D"]["rollout_mse_mean"]["mean"]) * 100.0
    ns_bd_t25_drop_pct = (1.0 - ns["BlockDiag4_GaugeCurl_FNO2D"]["rollout_mse_t25"]["mean"] / ns["Unconstrained_FNO2D"]["rollout_mse_t25"]["mean"]) * 100.0
    hh_mse_ratio = hh["Standard_ResNet_ODE"]["traj_mse_500"]["mean"] / hh["Symplectic_Verlet_HNN"]["traj_mse_500"]["mean"]
    hh_htrue_ratio = hh["Standard_ResNet_ODE"]["max_abs_true_energy_drift_500"]["mean"] / hh["Symplectic_Verlet_HNN"]["max_abs_true_energy_drift_500"]["mean"]
    hh_hlearn_ratio = hh["Standard_ResNet_ODE"]["max_abs_learned_energy_drift_500"]["mean"] / hh["Symplectic_Verlet_HNN"]["max_abs_learned_energy_drift_500"]["mean"]
    mace_orb_e_ratio = orb["max_energy_err_ev_all"] / mace["max_energy_err_ev_all"]
    mace_orb_f_ratio = orb["max_force_rel_err_all"] / mace["max_force_rel_err_all"]
    mace_orb_s_ratio = o_stress / m_stress
    mace_orb_w_ratio = orb["max_normalized_closed_loop_work"] / mace["max_normalized_closed_loop_work"]
    mace_orb_c_ratio = orb["max_jacobian_curl_rel"] / mace["max_jacobian_curl_rel"]
    mace_orb_si_max_ratio = o_nve_si["max_abs_drift_ev_per_atom"] / m_nve_si["max_abs_drift_ev_per_atom"]
    mace_orb_si_lin_ratio = abs(o_nve_si["linear_drift_ev_per_atom_ps"]) / abs(m_nve_si["linear_drift_ev_per_atom_ps"])

    macros = {
        "PaperID": "deixiv:2026.0036",
        "LeanToolchain": "Lean~4.37.1",
        "LeanFlagshipTotal": "110",
        "LeanAuditedTotal": "130",
        "LeanDeclTotal": "154",
        "LeanElevenA": "22",
        "LeanElevenAHelpers": "9",
        "LeanElevenB": "35",
        "LeanElevenC": "16",
        "LeanSealTwo": "37",
        "LeanSealTwoHelpers": "11",
        "LeanSealTwoTotal": "48",
        "LeanZeroAx": "17",
        "LeanPropextOnly": "9",
        "LeanPropextChoice": "5",
        "LeanStdThree": "99",
        "ShaElevenAShort": r11a["canonical_sha256"][:8],
        "ShaElevenBShort": r11b["canonical_sha256"][:8],
        "ShaElevenCShort": r11c["canonical_sha256"][:8],
        "ShaAuditOneShort": a1["canonical_sha256"][:8],
        "ShaAuditTwoShort": a2["canonical_sha256"][:8],
        "ShaAuditThreeShort": a3["canonical_sha256"][:8],
        "ShaSealTwoAShort": s2a["canonical_sha256"][:8],
        "ShaSealTwoBShort": s2b["canonical_sha256"][:8],
        "ShaSealTwoCShort": s2c["canonical_sha256"][:8],
        # V3-11A
        "MlipFdErr": fmt_sci_tex(aa["analytical_grad_fd_max_err_all_seeds"], 3),
        "MlipArmOneCurl": f"{arms['arm1_direct_force']['curl_fro_mean']['mean']:.3f}",
        "MlipArmOneCurlPct": f"{arms['arm1_direct_force']['curl_rel_mean']['mean']*100:.2f}\\%",
        "MlipArmTwoCurl": fmt_sci_tex(arms["arm2_conservative"]["curl_fro_mean"]["mean"], 1),
        "MlipArmFourCurl": fmt_sci_tex(arms["arm4_blockdiag4"]["curl_fro_mean"]["mean"], 1),
        "MlipArmOneLoopMean": f"{arms['arm1_direct_force']['loop_work_abs_mean']['mean']:.4f}",
        "MlipArmOneLoopMax": f"{arms['arm1_direct_force']['loop_work_abs_max']['mean']:.4f}",
        "MlipArmTwoLoopMean": fmt_sci_tex(arms["arm2_conservative"]["loop_work_abs_mean"]["mean"], 1),
        "MlipArmFourLoopMean": fmt_sci_tex(arms["arm4_blockdiag4"]["loop_work_abs_mean"]["mean"], 1),
        "MlipArmOneTempRatio": f"{arms['arm1_direct_force']['nve_temp_ratio_end_vs_start']['mean']:.2f}",
        "MlipArmOneTrueH": f"{arms['arm1_direct_force']['nve_true_hamiltonian_max_drift']['mean']:.3f}",
        "MlipArmTwoTrueH": f"{arms['arm2_conservative']['nve_true_hamiltonian_max_drift']['mean']:.3f}",
        "MlipArmFourTrueH": f"{arms['arm4_blockdiag4']['nve_true_hamiltonian_max_drift']['mean']:.3f}",
        "MlipArmTwoModelH": fmt_sci_tex(arms["arm2_conservative"]["nve_model_hamiltonian_max_drift"]["mean"], 2),
        "MlipArmFourModelH": fmt_sci_tex(arms["arm4_blockdiag4"]["nve_model_hamiltonian_max_drift"]["mean"], 2),
        "MlipArmOneOpRho": f"{arms['arm1_direct_force']['op6b_spearman_rho']['mean']:.3f}",
        "MlipArmOneNvRho": f"{arms['arm1_direct_force']['naive_norm_spearman_rho']['mean']:.3f}",
        "MlipArmTwoOpRho": f"{arms['arm2_conservative']['op6b_spearman_rho']['mean']:.3f}",
        "MlipArmTwoNvRho": f"{arms['arm2_conservative']['naive_norm_spearman_rho']['mean']:.3f}",
        "MlipArmFourOpRho": f"{arms['arm4_blockdiag4']['op6b_spearman_rho']['mean']:.3f}",
        "MlipArmFourNvRho": f"{arms['arm4_blockdiag4']['naive_norm_spearman_rho']['mean']:.3f}",
        "MlipArmFourPotAuc": f"{arms['arm4_blockdiag4']['potency_auroc']['mean']:.3f}",
        "MlipArmFourToxAuc": f"{arms['arm4_blockdiag4']['toxicity_auroc']['mean']:.3f}",
        "MlipDenseToxBleed": f"{surg['dense_arm2_edit']['toxicity_bleed_mae']['mean']:.3f}",
        "MlipOpfToxBleed": f"{surg['op6f_arm3_edit']['toxicity_bleed_mae']['mean']:.3f}",
        "MlipOpfToxRatio": f"{surg['op6f_arm3_edit']['toxicity_bleed_reduction_ratio']['mean']:.2f}",
        "MlipArmOneFmae": f"{arms['arm1_direct_force']['force_mae']['mean']:.3f}",
        "MlipArmTwoFmae": f"{arms['arm2_conservative']['force_mae']['mean']:.3f}",
        "MlipArmFourFmae": f"{arms['arm4_blockdiag4']['force_mae']['mean']:.3f}",
        "CrnSynNaiveAuc": f"{syn['naive_rate_norm_auroc']['mean']:.3f}",
        "CrnAmmNaiveAuc": f"{amm['naive_rate_norm_auroc']['mean']:.3f}",
        "CrnSynMcsCount": str(syn["minimal_cut_sets"]["n_certified_mcs"]),
        "CrnSynMinCard": str(syn["minimal_cut_sets"]["min_cut_cardinality"]),
        "CrnAmmMcsCount": str(amm["minimal_cut_sets"]["n_certified_mcs"]),
        "CrnAmmMinCard": str(amm["minimal_cut_sets"]["min_cut_cardinality"]),
        # V3-11B
        "PdeNsUnDivPct": f"{ns['Unconstrained_FNO2D']['rel_div_max']['mean']*100:.1f}\\%",
        "PdeMxUnDivPct": f"{mx['Unconstrained_FNO2D']['rel_div_max']['mean']*100:.1f}\\%",
        "PdeNsOodDiv": f"{ns['Unconstrained_FNO2D']['ood_random_input_rel_div_max']['mean']:.2f}",
        "PdeMxOodDiv": f"{mx['Unconstrained_FNO2D']['ood_random_input_rel_div_max']['mean']:.2f}",
        "PdeNsGcDiv": fmt_sci_tex(ns["GaugeCurl_FNO2D"]["rel_div_max"]["mean"], 2),
        "PdeNsBdDiv": fmt_sci_tex(ns["BlockDiag4_GaugeCurl_FNO2D"]["rel_div_max"]["mean"], 2),
        "PdeMxGcDiv": fmt_sci_tex(mx["GaugeCurl_FNO2D"]["rel_div_max"]["mean"], 2),
        "PdeMxBdDiv": fmt_sci_tex(mx["BlockDiag4_GaugeCurl_FNO2D"]["rel_div_max"]["mean"], 2),
        "PdeNsGcIrrot": fmt_sci_tex(ns["GaugeCurl_FNO2D"]["irrotational_energy_frac_max"]["mean"], 2),
        "PdeNsMseDrop": f"{ns_mse_drop_pct:.1f}\\%",
        "PdeNsTtfDrop": f"{ns_t25_drop_pct:.1f}\\%",
        "PdeNsBdMseDrop": f"{ns_bd_mse_drop_pct:.1f}\\%",
        "PdeNsBdTtfDrop": f"{ns_bd_t25_drop_pct:.1f}\\%",
        "PdeDenseUlp": fmt_ulp_sci_tex(ns["Unconstrained_FNO2D"]["edit_safety_output_max_ulp_max"], 2),
        "PdeNsUnMse": f"{ns['Unconstrained_FNO2D']['rollout_mse_mean']['mean']:.4f}",
        "PdeNsGcMse": f"{ns['GaugeCurl_FNO2D']['rollout_mse_mean']['mean']:.4f}",
        "PdeNsBdMse": f"{ns['BlockDiag4_GaugeCurl_FNO2D']['rollout_mse_mean']['mean']:.4f}",
        "PdeMxUnMse": f"{mx['Unconstrained_FNO2D']['rollout_mse_mean']['mean']:.4f}",
        "PdeMxGcMse": f"{mx['GaugeCurl_FNO2D']['rollout_mse_mean']['mean']:.4f}",
        "PdeMxBdMse": f"{mx['BlockDiag4_GaugeCurl_FNO2D']['rollout_mse_mean']['mean']:.4f}",
        "PdeMxUnOpKft": f"{mx['Unconstrained_FNO2D']['spearman_op6b_k15']['mean']:.3f}",
        "PdeMxUnSrKft": f"{mx['Unconstrained_FNO2D']['spearman_spectral_radius_k15']['mean']:.3f}",
        "PdeMxUnOpAucKft": f"{mx['Unconstrained_FNO2D']['auroc_op6b_k15']['mean']:.3f}",
        "PdeMxUnSrAucKft": f"{mx['Unconstrained_FNO2D']['auroc_spectral_radius_k15']['mean']:.3f}",
        "SymHhMseRatio": f"{hh_mse_ratio:.2f}",
        "SymHhHtrueRatio": f"{hh_htrue_ratio:.2f}",
        "SymHhHlearnRatio": f"{hh_hlearn_ratio:,.0f}",
        "SymHhDetErr": fmt_sci_tex(hh["Symplectic_Verlet_HNN"]["max_abs_det_J_minus_1"]["mean"], 2),
        "SymHhOpRho": f"{hh['Symplectic_Verlet_HNN']['op6b_rank_agreement_spearman']['mean']:.3f}",
        "SymDdConMse": fmt_sci_tex(dd["Contact_Strang_Split_NN"]["traj_mse_500"]["mean"], 2),
        "SymDdResMse": fmt_sci_tex(dd["Standard_ResNet_ODE"]["traj_mse_500"]["mean"], 2),
        "SymDdGamma": f"{dd['Contact_Strang_Split_NN']['learned_gamma']['mean']:.5f}",
        "SymDdDetErr": fmt_sci_tex(dd["Contact_Strang_Split_NN"]["max_abs_contact_det_error"]["mean"], 2),
        "SymDdResMono": f"{dd['Standard_ResNet_ODE']['lyapunov_monotone_frac_true_strict']['mean']*100:.2f}\\%",
        # V3-11C Audit 1
        "MaceEnergyErr": fmt_sci_tex(mace["max_energy_err_ev_all"], 2),
        "OrbEnergyErr": fmt_sci_tex(orb["max_energy_err_ev_all"], 2),
        "MaceOrbERatio": fmt_sci_tex(mace_orb_e_ratio, 1),
        "MaceForceErr": fmt_sci_tex(mace["max_force_rel_err_all"], 2),
        "OrbForceErr": fmt_sci_tex(orb["max_force_rel_err_all"], 2),
        "MaceOrbFRatio": fmt_sci_tex(mace_orb_f_ratio, 1),
        "MaceStressErr": fmt_sci_tex(m_stress, 2),
        "OrbStressErr": fmt_sci_tex(o_stress, 2),
        "MaceOrbSRatio": fmt_sci_tex(mace_orb_s_ratio, 1),
        "MaceLoopWork": fmt_sci_tex(mace["max_normalized_closed_loop_work"], 2),
        "OrbLoopWork": fmt_sci_tex(orb["max_normalized_closed_loop_work"], 2),
        "MaceOrbWRatio": fmt_sci_tex(mace_orb_w_ratio, 1),
        "MaceCurlRel": fmt_sci_tex(mace["max_jacobian_curl_rel"], 2),
        "OrbCurlRel": fmt_sci_tex(orb["max_jacobian_curl_rel"], 2),
        "MaceOrbCRatio": fmt_sci_tex(mace_orb_c_ratio, 1),
        "MaceSiMaxDrift": fmt_sci_tex(m_nve_si["max_abs_drift_ev_per_atom"], 2),
        "OrbSiMaxDrift": fmt_sci_tex(o_nve_si["max_abs_drift_ev_per_atom"], 2),
        "MaceOrbSiMaxRatio": f"{mace_orb_si_max_ratio:.0f}",
        "MaceOrbSiLinRatio": f"{mace_orb_si_lin_ratio:,.0f}",
        "MaceHtwooDrift": fmt_sci_tex(m_nve_h2o["max_abs_drift_ev_per_atom"], 2),
        "OrbHtwooDrift": fmt_sci_tex(o_nve_h2o["max_abs_drift_ev_per_atom"], 2),
        "MaceOpRho": f"{a1['op6b_layer_fragility']['op6b_vs_live_force_mse']['spearman_rho']:+.4f}",
        "MaceOpPear": f"{a1['op6b_layer_fragility']['op6b_vs_live_force_mse']['pearson_r']:+.4f}",
        "MaceFroRho": f"{a1['op6b_layer_fragility']['naive_fro_norm_vs_live_force_mse']['spearman_rho']:+.4f}",
        "MaceOrthErr": fmt_sci_tex(a1["op6b_layer_fragility"]["orthogonal_pullback_invariance_rel_err"], 2),
        # V3-11C Audit 2
        "EsmPeakVram": f"{a2['peak_cuda_gib_info_only']:.3f}",
        "EsmThAuc": f"{e_th['raw_masked_marginal_dllr']['auroc']:.4f}",
        "EsmThRho": f"{e_th['raw_masked_marginal_dllr']['spearman_rho']:+.4f}",
        "EsmThEfourRho": f"{e_th['ecgem_proteomics_weighted_e4']['spearman_rho']:+.4f}",
        "EsmThEfourAuc": f"{e_th['ecgem_proteomics_weighted_e4']['auroc']:.4f}",
        "EsmNgAuc": f"{e_ng['raw_masked_marginal_dllr']['auroc']:.4f}",
        "EsmNgRho": f"{e_ng['raw_masked_marginal_dllr']['spearman_rho']:+.4f}",
        "EsmHiAuc": f"{e_hi['raw_masked_marginal_dllr']['auroc']:.4f}",
        "EsmFeAuc": f"{e_fe['raw_masked_marginal_dllr']['auroc']:.4f}",
        "EsmTpAuc": f"{e_tp['raw_masked_marginal_dllr']['auroc']:.4f}",
        "EsmOpRho": f"{a2['op6b_36_layer_fragility']['op6b_vs_live_kl']['spearman_rho']:+.4f}",
        "EsmOpPear": f"{a2['op6b_36_layer_fragility']['op6b_vs_live_kl']['pearson_r']:+.4f}",
        "EsmFroRho": f"{a2['op6b_36_layer_fragility']['naive_fro_norm_vs_live_kl']['spearman_rho']:+.4f}",
        "EsmShearMean": f"{a2['active_site_vs_scaffold_shear']['mean_grad_shear_angle_deg']:.2f}",
        "EsmShearMax": f"{a2['active_site_vs_scaffold_shear']['max_grad_shear_angle_deg']:.2f}",
        "EsmShearMin": f"{a2['active_site_vs_scaffold_shear']['min_grad_shear_angle_deg']:.2f}",
        "EsmShearFin": f"{a2['active_site_vs_scaffold_shear']['final_layer_grad_shear_angle_deg']:.2f}",
        # V3-11C Audit 3
        "CbCosMean": f"{cb['smiles_gauge_breaking']['mean_pool_cosine_mean']:.4f}",
        "CbClsMean": f"{cb['smiles_gauge_breaking']['cls_cosine_mean']:.4f}",
        "CbBelowNnn": f"{cb['smiles_gauge_breaking']['mean_pool_frac_below_099']*100:.1f}\\%",
        "CbFlipPct": f"{cb['smiles_gauge_breaking']['bbbp_probe_prediction_flip_rate']*100:.2f}\\%",
        "CbLogitDrift": f"{cb['smiles_gauge_breaking']['logit_rel_drift_mean']:.4f}",
        "CbShearDeg": f"{cb['bbbp_vs_clintox_shear']['final_layer_angle_deg']:.2f}",
        "CbBbbpAuc": f"{cb['bbbp_vs_clintox_shear']['final_layer_bbbp_auroc']:.4f}",
        "CbClinAuc": f"{cb['bbbp_vs_clintox_shear']['final_layer_clintox_auroc']:.4f}",
        "MfCosMean": f"{mf['smiles_gauge_breaking']['mean_pool_cosine_mean']:.4f}",
        "MfClsMean": f"{mf['smiles_gauge_breaking']['cls_cosine_mean']:.4f}",
        "MfBelowNnn": f"{mf['smiles_gauge_breaking']['mean_pool_frac_below_099']*100:.1f}\\%",
        "MfFlipPct": f"{mf['smiles_gauge_breaking']['bbbp_probe_prediction_flip_rate']*100:.2f}\\%",
        "MfOpRho": f"{mf['op6b_layer_fragility']['op6b_vs_live_mse']['spearman_rho']:+.4f}",
        "MfOpPear": f"{mf['op6b_layer_fragility']['op6b_vs_live_mse']['pearson_r']:+.4f}",
        "MfFroRho": f"{mf['op6b_layer_fragility']['naive_fro_norm_vs_live_mse']['spearman_rho']:+.4f}",
        "MfStabRho": f"{mf['op6b_smiles_stability']['canon_vs_rand_corr']['spearman_rho']:+.4f}",
        "MfShearDeg": f"{mf['bbbp_vs_clintox_shear']['final_layer_angle_deg']:.2f}",
        "MfBbbpAuc": f"{mf['bbbp_vs_clintox_shear']['final_layer_bbbp_auroc']:.4f}",
        "MfClinAuc": f"{mf['bbbp_vs_clintox_shear']['final_layer_clintox_auroc']:.4f}",
        # SEAL-2 Part A (Matched-FP32 MACE-MP-0 vs ORB-v3-direct)
        "SiiMaceFpThreeTwoE": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["max_o3_energy_err_ev"], 2),
        "SiiMaceFpThreeTwoF": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["max_o3_force_rel_err"], 2),
        "SiiMaceFpThreeTwoS": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["max_o3_stress_err"], 2),
        "SiiMaceFpThreeTwoW": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["max_abs_closed_loop_work_ev"], 2),
        "SiiMaceFpThreeTwoWn": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["max_norm_closed_loop_work"], 2),
        "SiiMaceFpThreeTwoC": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["max_jacobian_curl_rel"], 2),
        "SiiMaceFpThreeTwoSiMax": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["si_nve_max_abs_drift_ev_atom"], 2),
        "SiiMaceFpThreeTwoSiLin": fmt_sci_tex(s2a["comparison"]["mace_fp32_metrics"]["si_nve_abs_linear_drift_ev_atom_ps"], 2),
        "SiiMaceFpThreeTwoOpRho": f"{s2a['comparison']['mace_fp32_metrics']['op6b_spearman_rho']:+.4f}",
        "SiiMaceFpThreeTwoOpR": f"{s2a['comparison']['mace_fp32_metrics']['op6b_pearson_r']:+.4f}",
        "SiiMaceFpSixFourSiMax": fmt_sci_tex(s2a["comparison"]["mace_fp64_metrics"]["si_nve_max_abs_drift_ev_atom"], 2),
        "SiiOrbOpRho": f"{s2a['comparison']['orb_fp32_metrics']['op6b_spearman_rho']:+.4f}",
        "SiiOrbOpR": f"{s2a['comparison']['orb_fp32_metrics']['op6b_pearson_r']:+.4f}",
        "SiiOrbFroRho": f"{s2a['comparison']['orb_fp32_metrics']['naive_fro_spearman_rho']:+.4f}",
        "SiiRatioE": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['max_o3_energy_err_ev']:,.0f}",
        "SiiRatioF": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['max_o3_force_rel_err']:,.0f}",
        "SiiRatioS": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['max_o3_stress_err']:,.0f}",
        "SiiRatioW": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['max_abs_closed_loop_work_ev']:,.0f}",
        "SiiRatioWn": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['max_norm_closed_loop_work']:,.0f}",
        "SiiRatioC": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['max_jacobian_curl_rel']:.0f}",
        "SiiRatioSiMax": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['si_nve_max_abs_drift_ev_atom']:.1f}",
        "SiiRatioSiLin": f"{s2a['comparison']['matched_fp32_ratio_orb_over_mace_fp32']['si_nve_abs_linear_drift_ev_atom_ps']:,.0f}",
        "SiiFloorE": fmt_sci_tex(s2a["comparison"]["precision_floor_ratio_mace_fp32_over_mace_fp64"]["max_o3_energy_err_ev"], 2),
        "SiiCurlHfourMace": fmt_sci_tex(s2a["arms"]["mace_mp_0_fp32"]["audit"]["jacobian_step_sensitivity"]["h_0.0001"]["max_jacobian_curl_rel"], 2),
        "SiiCurlHfourOrb": fmt_sci_tex(s2a["arms"]["orb_v3_direct_fp32"]["audit"]["jacobian_step_sensitivity"]["h_0.0001"]["max_jacobian_curl_rel"], 2),
        # SEAL-2 Part B (Exact rational Farkas MCS certificates)
        "SiiSynTotalSub": f"{s2b['networks']['syngas_methanol_coke']['enumeration']['total_subsets_in_bound']:,}",
        "SiiAmmTotalSub": f"{s2b['networks']['ammonia_nox_hydrazine']['enumeration']['total_subsets_in_bound']:,}",
        "SiiSynDecided": f"{s2b['networks']['syngas_methanol_coke']['enumeration']['candidates_decided_exact']:,}",
        "SiiAmmDecided": f"{s2b['networks']['ammonia_nox_hydrazine']['enumeration']['candidates_decided_exact']:,}",
        "SiiMcsTotal": str(s2b["total_certified_mcs"]),
        "SiiRestTotal": str(s2b["total_restoration_witnesses"]),
    }

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_manifest_and_metadata(
    r11a: dict[str, Any],
    r11b: dict[str, Any],
    r11c: dict[str, Any],
    a1: dict[str, Any],
    a2: dict[str, Any],
    a3: dict[str, Any],
    s2a: dict[str, Any],
    s2b: dict[str, Any],
    s2c: dict[str, Any],
) -> None:
    receipt_specs = [
        (R11A_PATH, r11a, ("canonical_sha256", "verify_twice_identical", "timings"), False),
        (R11B_PATH, r11b, ("canonical_sha256", "verify_twice_identical", "verify_twice_sha_run2"), True),
        (R11C_PATH, r11c, ("canonical_sha256",), False),
        (A1_PATH, a1, ("canonical_sha256",), False),
        (A2_PATH, a2, ("canonical_sha256",), False),
        (A3_PATH, a3, ("canonical_sha256",), False),
        (S2A_PATH, s2a, ("canonical_sha256",), False),
        (S2B_PATH, s2b, ("canonical_sha256",), False),
        (S2C_PATH, s2c, ("canonical_sha256",), False),
    ]
    receipts_manifest: dict[str, Any] = {}
    for path, data, drop_keys, strip_t in receipt_specs:
        recomp = canonical_digest(data, drop_keys, strip_nested_timing=strip_t)
        if recomp != data["canonical_sha256"]:
            raise ValueError(f"Canonical digest mismatch for {path.name}: {recomp} != {data['canonical_sha256']}")
        receipts_manifest[path.name] = {
            "file_sha256": sha256_file(path),
            "canonical_sha256": data["canonical_sha256"],
        }

    lean_manifest: dict[str, Any] = {}
    total_flagship = 0
    total_audited = 0
    total_decls = 0
    total_zero = 0
    for lpath in (L11A_PATH, L11B_PATH, L11C_PATH, LS2_PATH):
        info = AUDITED_THEOREMS[lpath.name]
        txt = lpath.read_text(encoding="utf-8")
        decls = len(re.findall(r"^(?:private\s+)?theorem\s+\w+", txt, re.M))
        lean_manifest[lpath.name] = {
            "sha256": sha256_file(lpath),
            "theorem_declarations_in_file": decls,
            **info,
        }
        total_flagship += info["flagship_count"]
        total_audited += info["audited_total"]
        total_decls += decls
        total_zero += info["zero_axioms"]

    fig_manifest = {
        f"fig{i}.png": sha256_file(DEIXIV_DIR / f"fig{i}.png")
        for i in range(1, 6)
    }

    manifest = {
        "paper_id": "deixiv:2026.0036",
        "verify_twice_identical": bool(
            r11a["verify_twice_identical"] and r11b["verify_twice_identical"] and s2b["verify_twice_identical"]
        ),
        "lean_toolchain": "leanprover/lean4:v4.37.1",
        "lean_flagship_theorems_total": total_flagship,
        "lean_audited_declarations_total": total_audited,
        "lean_file_theorem_declarations_total": total_decls,
        "lean_zero_axiom_theorems_total": total_zero,
        "seal2_audit_axioms_sha256": sha256_file(LS2_AUDIT_PATH),
        "receipts": receipts_manifest,
        "lean_files": lean_manifest,
        "figures": fig_manifest,
    }
    (DATA_DIR / "receipt_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    bibtex = (
        "@misc{dei_2026_0036,\n"
        "  author = {dei},\n"
        "  title = {{Glass Brain Chemistry, Physics, and Live Frontier Scientific Foundation Models: "
        "Conservative Force-Field Holonomy, Reaction-Network Minimal Cut Sets, Exact $d^2 = 0$ Neural PDEs, "
        "Symplectic-Contact Integrators, and Pretrained Model Audits}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0036},\n"
        "  url = {https://deixiv.org/papers/2026.0036/}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    ns = r11b["module_a_pde_cohomology"]["kolmogorov_ns"]["summary_3seed"]
    mx = r11b["module_a_pde_cohomology"]["maxwell_mhd"]["summary_3seed"]
    hh = r11b["module_b_symplectic_contact"]["henon_heiles"]["summary_3seed"]
    dd = r11b["module_b_symplectic_contact"]["damped_duffing"]["summary_3seed"]
    cb = a3["models"]["chemberta_77m_mtr"]
    mf = a3["models"]["molformer_xl"]

    metadata = {
        "id": "deixiv:2026.0036",
        "number": "2026.0036",
        "volume": 3,
        "title": "Glass Brain Chemistry, Physics, and Live Frontier Scientific Foundation Models: Conservative Force-Field Holonomy, Reaction-Network Minimal Cut Sets, Exact d^2 = 0 Neural PDEs, Symplectic-Contact Integrators, and Pretrained Model Audits",
        "shortTitle": "Chemistry, Physics & Live Frontier Scientific Model Audits",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-20",
        "categories": ["cs.LG", "physics.comp-ph", "q-bio.BM", "cs.LO"],
        "keywords": [
            "Machine learning interatomic potentials",
            "Force curl holonomy",
            "Wegscheider cohomology",
            "Minimal cut sets",
            "Fourier neural operators",
            "Symplectic integrators",
            "Contact Hamiltonian",
            "MACE-MP-0",
            "ESM-2 3B",
            "SMILES gauge invariance",
            "BlockDiag4",
            "Lean 4",
        ],
        "status": "draft",
        "license": "MIT",
        "pdf": "assets/papers/2026.0036/main.pdf",
        "bib": "assets/papers/2026.0036/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": {
            "question": "Do closed-loop holonomy, exact exterior cohomology, symmetry-quotiented OP-6B pullbacks, and BlockDiag4 fiber isolation catch real physical and chemical failures across controlled solvers and live pretrained scientific foundation models?",
            "methods": "We prove 110 audited Lean 4.37.1 flagship theorems (130 total audited declarations including 20 helpers, 154 theorem declarations across four files, 17 zero-axiom theorems, zero sorry, zero custom axioms) and execute two deterministic 3-seed CPU benchmarks—E(3) MLIPs plus NIST/JANAF catalytic reaction networks (V3-11A) and exact d^2=0 FNO-2D PDEs plus symplectic/contact oscillators (V3-11B)—alongside a live cloud Tesla T4 CUDA audit of MACE-MP-0 medium, ORB-v3-direct-20-mpa, ESM-2 3B (2.84B params), ChemBERTa-77M-MTR, and MoLFormer-XL (V3-11C), followed by SEAL-2: a matched-FP32 (TF32=False) MACE-MP-0 vs ORB-v3 CUDA control and exact rational Farkas dual certification of all 8/8 catalytic minimal cut sets with 48/48 Lean 4.37.1 theorems.",
            "results": "In V3-11A, DirectForce MLIPs leak 11.778 (13.50%) force curl, 0.1058 mean loop work, and 5.53x NVE heating, whereas Conservative and BlockDiag4 MLIPs hold ~1.5e-14 curl, OP-6B rho=0.943/0.921, Op6-F 17.81x lower toxicity bleed, and 0/0/0/0 ULP BlockDiag4 isolation; NIST/JANAF Wegscheider H^1 achieves 1.000 AUROC (vs 0.489/0.510 naive) with 4+4 bounded (|S|<=5) HiGHS LP minimal cut sets blocking 100% of coking and N2O. SEAL-2 upgrades those full-network cuts to exact rational Farkas certificates over the forward-only cone (v_r>=0): 8/8 primitive integer duals (y in {0,1,2}^m), 8/8 exact primal witnesses, 35/35 pure-integer minimality restoration witnesses, exhaustive |S|<=5 enumeration (1,023 + 1,585 subsets, 0 undecided), and 48/48 Lean 4.37.1 theorems (all 48 audited via #print axioms). In V3-11B, GaugeCurl and BlockDiag4 FNO-2D maintain 7.66e-16..9.00e-16 relative divergence (vs 47.7%/94.1% unconstrained, OOD 4.11), cut NS rollout MSE by 30.6% for GaugeCurl (33.0% at T=25) and 29.2% for BlockDiag4 (31.5% at T=25), hold 0 ULP safety isolation, and reach disjoint Fourier-shell OP-6B rho=0.962-1.000 (K=5) and 0.505-0.905 across all six pairs at K=15 (0.638-0.905 on five of six; 0.505 on maxwell_mhd Unconstrained); Verlet HNN (dt=0.1, 2 substeps, h=0.05) lowers Henon-Heiles MSE 3.47x (learned-H drift 1,001x, numerical 4D |det J - 1| = 7.40e-16), and Contact Strang-Split NN (dt=0.1, 4 substeps, h=0.025) hits Duffing MSE 9.48e-8 (10^6x lower) with observed 100.00% strict energy decay in this small-step regime. In V3-11C + SEAL-2 matched-FP32 (TF32=False), ORB-v3-direct (FP32) vs MACE-MP-0 (FP32) retains gaps of 22,685x on |W_loop|, 24,650x on W_norm, 11,252x on O(3) energy (separating out the 4.03e8x FP32/FP64 floor), 2,584x on force, 3,670x on stress, 221.7x on Si NVE peak (MACE-FP32 2.90e-5 ties FP64 2.91e-5), 5,217x on Si linear drift, and OP-6B rho=+1.0000/+0.9720; live ESM-2 3B reaches Thompson DHFR AUROC=0.8070 (36L local-FD OP-6B concordance rho=+0.9982, 1RX2 peak shear 57.78 deg); and ChemBERTa/MoLFormer break SMILES graph-isomorphism gauge across 320 pairs (vs Morgan FP 1.0000), flipping BBBP predictions 20.00%/17.19% with 87.35/86.26 deg BBBP-ClinTox shear.",
            "scope": "V3-11A/B are compact controlled CPU benchmarks (6-atom clusters, 16x16 PDEs, 1-2 DOF oscillators). Exact Lean 4 scope boundary: PhysicsPdeCohomologySymplecticProofs.lean proves 1-DoF (2x2 Mat2) Verlet symplecticity/volume contraction (det J = d^2) and conditional contraction of an abstract scalar recurrence (energyAfter), NOT 4D symplecticity or unconditional physical Hamiltonian descent (refuted by an exact rational counterexample: H=(q^2+p^2)/2, h=1, d=19/20, (q0,p0)=(0,1) -> det=361/400=0.9025 yet H rises from 0.5 to 707921/1280000=0.55306328125, dH=+0.05306328125). In SEAL-2, all 8/8 exact rational Farkas duals, primal/restoration witnesses, exhaustive |S|<=5 enumerations, and 48/48 Lean 4.37.1 theorems certify the forward-only catalytic flux cone (v_r>=0); allowing reverse flux breaks subsets of these cuts (e.g., R3=+1, R4=+1, R5=-1, R8=+1 gives C_s=1 at steady state with zero overlap on syngas_mcs_3 and syngas_mcs_4). Matched-FP32 MACE-MP-0 (4.69M conservative) vs ORB-v3-direct (25.64M direct-force) controls precision (TF32=False) but is not a same-backbone isolated ablation; H2O 0.5 fs drift (1.53e-2 eV/atom) and synthetic orthogonal trace check are retained. V3-11C also records ESM-2 3B float16 central_fd_eps_0.02 fallback (local-FD concordance vs alpha=0.05) and HIS7 degradation (0.4023), Audit 3 central_fd_eps_0.01 local-FD concordance, zero empirical Schur-stable FNO witnesses, maxwell_mhd Unconstrained K=15 Spearman ordering (0.581 vs 0.505), ChemBERTa freshly initialized classifier.* head, and BBBP canonical train-split overlap."
        },
        "metrics": {
            "leanFlagshipTheorems": total_flagship,
            "leanAuditedDeclarations": total_audited,
            "leanFileTheoremDecls": total_decls,
            "leanZeroAxiomTheorems": total_zero,
            "mlipDirectForceCurl": r11a["module_a_summary"]["arms"]["arm1_direct_force"]["curl_fro_mean"]["mean"],
            "mlipBlock4Op6bRho": r11a["module_a_summary"]["arms"]["arm4_blockdiag4"]["op6b_spearman_rho"]["mean"],
            "mlipOp6fToxRatio": r11a["module_a_summary"]["surgery_isolation"]["op6f_arm3_edit"]["toxicity_bleed_reduction_ratio"]["mean"],
            "crnWegscheiderAuroc": 1.0,
            "seal2CertifiedMcs": s2b["total_certified_mcs"],
            "seal2RestorationWitnesses": s2b["total_restoration_witnesses"],
            "seal2MatchedFp32LoopWorkRatio": s2a["comparison"]["matched_fp32_ratio_orb_over_mace_fp32"]["max_abs_closed_loop_work_ev"],
            "seal2MatchedFp32NormLoopRatio": s2a["comparison"]["matched_fp32_ratio_orb_over_mace_fp32"]["max_norm_closed_loop_work"],
            "seal2MatchedFp32O3EnergyRatio": s2a["comparison"]["matched_fp32_ratio_orb_over_mace_fp32"]["max_o3_energy_err_ev"],
            "seal2MaceFp32Op6bRho": s2a["comparison"]["mace_fp32_metrics"]["op6b_spearman_rho"],
            "seal2OrbFp32Op6bRho": s2a["comparison"]["orb_fp32_metrics"]["op6b_spearman_rho"],
            "pdeNsBlock4RelDiv": ns["BlockDiag4_GaugeCurl_FNO2D"]["rel_div_max"]["mean"],
            "pdeMxBlock4RelDiv": mx["BlockDiag4_GaugeCurl_FNO2D"]["rel_div_max"]["mean"],
            "symVerletDetErr": hh["Symplectic_Verlet_HNN"]["max_abs_det_J_minus_1"]["mean"],
            "symContactMse500": dd["Contact_Strang_Split_NN"]["traj_mse_500"]["mean"],
            "maceOp6bRho": a1["op6b_layer_fragility"]["op6b_vs_live_force_mse"]["spearman_rho"],
            "esm2_3bThompsonAuroc": a2["esm2_3b_assays"]["DYR_ECOLI_Thompson_2019"]["raw_masked_marginal_dllr"]["auroc"],
            "esm2_3bOp6bRho": a2["op6b_36_layer_fragility"]["op6b_vs_live_kl"]["spearman_rho"],
            "chembertaBbbpFlipRate": cb["smiles_gauge_breaking"]["bbbp_probe_prediction_flip_rate"],
            "molformerBbbpFlipRate": mf["smiles_gauge_breaking"]["bbbp_probe_prediction_flip_rate"],
        },
        "figures": [
            {"id": "fig1", "file": "assets/papers/2026.0036/fig1.png", "caption": "Track V3-11A MLIP force curl, loop work, OP-6B fragility, and NIST/JANAF Wegscheider H^1 AUROC."},
            {"id": "fig2", "file": "assets/papers/2026.0036/fig2.png", "caption": "Track V3-11B exact d^2=0 divergence invariance and disjoint Fourier-shell OP-6B forensics."},
            {"id": "fig3", "file": "assets/papers/2026.0036/fig3.png", "caption": "Track V3-11B symplectic Verlet HNN and contact Strang-Split NN T=500 empirical conservation and small-step (h=0.025) Duffing energy decay."},
            {"id": "fig4", "file": "assets/papers/2026.0036/fig4.png", "caption": "Track V3-11C live MACE-MP-0 vs ORB-v3-direct symmetry/conservation audit and 7-block OP-6B scatter."},
            {"id": "fig5", "file": "assets/papers/2026.0036/fig5.png", "caption": "Track V3-11C ESM-2 DMS scaling ladder (8M-3B), 1RX2 36L shear profile, and SMILES gauge breaking."},
        ],
        "receipts": [
            {"file": f"code/data/{fname}", "sha256": info["file_sha256"], "canonicalSha256": info["canonical_sha256"]}
            for fname, info in receipts_manifest.items()
        ] + [
            {"file": f"lean/{fname}", "sha256": info["sha256"]}
            for fname, info in lean_manifest.items()
        ] + [
            {"file": "lean/AuditAxioms.lean", "sha256": sha256_file(LS2_AUDIT_PATH)}
        ],
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    r11a = json.loads(R11A_PATH.read_text(encoding="utf-8"))
    r11b = json.loads(R11B_PATH.read_text(encoding="utf-8"))
    r11c = json.loads(R11C_PATH.read_text(encoding="utf-8"))
    a1 = json.loads(A1_PATH.read_text(encoding="utf-8"))
    a2 = json.loads(A2_PATH.read_text(encoding="utf-8"))
    a3 = json.loads(A3_PATH.read_text(encoding="utf-8"))
    s2a = json.loads(S2A_PATH.read_text(encoding="utf-8"))
    s2b = json.loads(S2B_PATH.read_text(encoding="utf-8"))
    s2c = json.loads(S2C_PATH.read_text(encoding="utf-8"))

    make_fig1(r11a)
    make_fig2(r11b)
    make_fig3(r11b)
    make_fig4(a1)
    make_fig5(a2, a3)
    emit_macros(r11a, r11b, r11c, a1, a2, a3, s2a, s2b, s2c)
    emit_manifest_and_metadata(r11a, r11b, r11c, a1, a2, a3, s2a, s2b, s2c)
    print("Generated all 5 figures, generated_macros.tex, receipt_manifest.json, metadata.json, and citation.bib")


if __name__ == "__main__":
    main()

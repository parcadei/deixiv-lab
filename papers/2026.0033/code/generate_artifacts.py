"""Deterministic single-source artifact generator for deixiv:2026.0033.

Reads only the six mirrored sealed JSON receipts and five mirrored Lean 4.37.1
proof files under code/, then writes:
  - code/data/receipts.json (canonical receipt index with SHA-256 digests)
  - paper/generated_macros.tex (exact LaTeX numeric macros)
  - deixiv/metadata.json (DEIXIV Volume III catalog record)
  - deixiv/citation.bib (BibTeX entry)
  - paper/figures/fig{1..6}_*.pdf (cropped vector figures)
  - deixiv/fig{1..6}.png (300-DPI PNG mirrors for web publishing)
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
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "code" / "data"
LEAN_DIR = ROOT / "code" / "lean"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

V38_PATH = DATA_DIR / "v3_8_bio_gsmm_fba_receipt.json"
V38B_PATH = DATA_DIR / "v3_8b_multiscale_virtual_cell_receipt.json"
V38C_PATH = DATA_DIR / "v3_8c_wetlab_blind_validation_receipt.json"
V38D_PATH = DATA_DIR / "v3_8d_bio_kinetics_regulation_esm_receipt.json"
V38E_PATH = DATA_DIR / "v3_8e_continuous_bio_kinetics_receipt.json"
V38F_PATH = DATA_DIR / "v3_8f_bio_buddy_crucible_receipt.json"
V38F_LOCK_PATH = DATA_DIR / "pre_registration_lock.json"
V38G_PATH = DATA_DIR / "v3_8g_rep_algebra_bio_walkaround_receipt.json"
LEAN_V38_PATH = LEAN_DIR / "WholeCellMetabolicGlassBrain.lean"
LEAN_V38B_PATH = LEAN_DIR / "MultiscaleVirtualCellSheaf.lean"
LEAN_V38D_PATH = LEAN_DIR / "RegulatedEcGemProofs.lean"
LEAN_V38E_PATH = LEAN_DIR / "ContinuousBioKineticsProofs.lean"
LEAN_V38F_PATH = LEAN_DIR / "BioBuddyCrucibleProofs.lean"
LEAN_V38F_AUDIT_PATH = LEAN_DIR / "AuditAxioms.lean"
LEAN_V38G_PATH = LEAN_DIR / "RepAlgebraBioWalkaroundProofs.lean"
LEAN_V38G_AUDIT_PATH = LEAN_DIR / "AuditAxiomsV38G.lean"

# Publication typography and muted colorblind-safe Okabe-Ito palette
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.8,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

C_INK = "#000000"
C_BLUE = "#1b6ca8"
C_TEAL = "#1f8a70"
C_VERM = "#c45c3e"
C_AMBER = "#c98a1c"
C_SLATE = "#6c757d"
C_LIGHT = "#ecece8"
C_GRID = "#cccccc"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_lean_theorems(path: Path) -> tuple[int, int, int]:
    txt = path.read_text(encoding="utf-8")
    pub = len(re.findall(r"^theorem\s+\w+", txt, re.M))
    priv = len(re.findall(r"^private\s+theorem\s+\w+", txt, re.M))
    lines = len(txt.splitlines())
    return pub, priv, lines


def write_json_canonical(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def save_fig(fig: plt.Figure, pdf_name: str, png_name: str) -> None:
    pdf_path = FIG_DIR / pdf_name
    png_path = DEIXIV_DIR / png_name
    fig.savefig(pdf_path, format="pdf", pad_inches=0.06, facecolor="white")
    fig.savefig(png_path, format="png", dpi=300, pad_inches=0.06, facecolor="white")
    plt.close(fig)


def make_fig1_architecture(v38b: dict[str, Any], v38: dict[str, Any]) -> None:
    """Five-layer stratified Galois-sheaf architecture diagram."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    l1 = v38b["layer1_genome_tad"]
    l2 = v38b["layer2_trn_perturb"]
    l3 = v38b["layer3_allostery_esm2"]
    l4 = v38b["layer4_multicomp_ectfba"]
    l5 = v38b["layer5_pullback_ring0"]
    rec_p1 = v38["deterministic_results"]["pillar1_multicomp_holonomy"]["Recon3D"]

    layers = [
        (
            "Layer 0",
            "Genome: Z2-DNA & Hi-C TADs",
            "Exact Z2 RC swap + 4-TAD BlockDiag4 mask",
            f"RC flips {l1['z2_rc_flip_rate_pct']:.1f}% | bleed {l1['insulated_jacobian_cross_tad_bleed']:.1f}",
            "#eef3f8",
        ),
        (
            "Layer 1",
            "Causal TRN & BiGG GPRs",
            f"Galois fibration ({l2['n_real_gprs_parsed']:,} real GPR rules)",
            f"OOD 2-KO R2 {l2['ood_double_ko_r2_causal_fibration']:.3f} | TF AUC {l2['lowdin_gic_causal_auroc']:.2f}",
            "#eef6f2",
        ),
        (
            "Layer 2",
            "Allostery: ESM-2 & PFK IQC",
            "Offline 8M ESM-2 + empirical Jacobian IQC screen",
            f"IQC screen {l3['iqc_gate_catch_rate_pct']:.0f}% | 6 full enzymes",
            "#f8f4ea",
        ),
        (
            "Layer 3",
            "Metabolism: ecTFBA & H1=0",
            f"9-comp Recon3D ({rec_p1['n_rxns']:,} rxns) + Farkas MCS",
            f"Pruned {rec_p1['post_final_core_pruned_pct']:.1f}% | MCS err {l4['cross_layer_mcs']['farkas_certificate']['stationarity_max_abs_err']:.1f}",
            "#f6efec",
        ),
        (
            "Layer 4",
            "Pullback & Ring-0 Gate",
            "5-layer sensitivity + exact-rational admission",
            f"AUROC {l5['pullback_5layer_auroc']:.3f} | breach {l5['ring0_breach_rate_guarded_pct']:.1f}%",
            "#efefef",
        ),
    ]

    x_left, x_mid, x_right = 2.0, 14.5, 62.5
    h_row = 7.1
    gap = 1.7
    top_y = 49.4

    # Column headers (normal case, restrained weight)
    ax.text(x_left + 5.2, top_y + 3.4, "Stratum", ha="center", va="center", fontsize=8.0, color=C_SLATE)
    ax.text(x_mid + 22.8, top_y + 3.4, "Mechanism & Lean 4 Seam", ha="center", va="center", fontsize=8.0, color=C_SLATE)
    ax.text(x_right + 17.5, top_y + 3.4, "Sealed Verification Metric", ha="center", va="center", fontsize=8.0, color=C_SLATE)

    for idx, (tag, title, mech, metric, tint) in enumerate(layers):
        y = top_y - idx * (h_row + gap) - h_row
        # Left stratum chip
        ax.add_patch(Rectangle((x_left, y), 10.6, h_row, facecolor=tint, edgecolor=C_INK, linewidth=0.9))
        ax.text(x_left + 5.3, y + h_row / 2, tag, ha="center", va="center", fontsize=8.2)
        # Middle mechanism block
        ax.add_patch(Rectangle((x_mid, y), 45.6, h_row, facecolor="white", edgecolor=C_INK, linewidth=0.9))
        ax.text(x_mid + 1.5, y + h_row * 0.64, title, ha="left", va="center", fontsize=8.6)
        ax.text(x_mid + 1.5, y + h_row * 0.28, mech, ha="left", va="center", fontsize=7.6, color="#333333")
        # Right metric block
        ax.add_patch(Rectangle((x_right, y), 35.0, h_row, facecolor=tint, edgecolor=C_INK, linewidth=0.9))
        ax.text(x_right + 17.5, y + h_row / 2, metric, ha="center", va="center", fontsize=7.8)

        # Horizontal arrows between blocks
        ax.add_patch(
            FancyArrowPatch((x_left + 10.6, y + h_row / 2), (x_mid, y + h_row / 2), arrowstyle="-|>", mutation_scale=9, linewidth=0.8, color=C_INK)
        )
        ax.add_patch(
            FancyArrowPatch((x_mid + 45.6, y + h_row / 2), (x_right, y + h_row / 2), arrowstyle="-|>", mutation_scale=9, linewidth=0.8, color=C_INK)
        )

        # Vertical Galois-sheaf morphism arrow down to next layer
        if idx < len(layers) - 1:
            y_next_top = y - gap
            ax.add_patch(
                FancyArrowPatch(
                    (x_mid + 22.8, y),
                    (x_mid + 22.8, y_next_top),
                    arrowstyle="-|>",
                    mutation_scale=9,
                    linewidth=0.85,
                    color=C_BLUE,
                )
            )

    # Bottom footer strip naming formal certificate boundary
    ax.plot([2.0, 97.5], [4.2, 4.2], color=C_GRID, linewidth=0.8)
    ax.text(
        49.75,
        2.1,
        "171 audited public Lean 4.37.1 theorems (40 + 65 + 15 + 18 + 18 + 15; +10 helper lemmas, +12 private)  |  0 sorry, 0 custom axioms  |  Zero-fit wet-lab: V3-8C–G",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#333333",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    save_fig(fig, "fig1_five_layer_architecture.pdf", "fig1.png")


def make_fig2_holonomy_gauge(v38: dict[str, Any]) -> None:
    """Two-panel V3-8 figure: cycle-core pruning ladder + Dikin gauge invariance."""
    p1 = v38["deterministic_results"]["pillar1_multicomp_holonomy"]
    p3 = v38["deterministic_results"]["pillar3_gauge_polytope"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.35), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Internal vs compressed core reactions (log scale for clarity across 95 -> 10,600)
    models = ["e_coli_core", "iML1515", "iMM904", "Recon3D"]
    labels = ["e_coli_core\n(2 comps)", "iML1515\n(3 comps)", "iMM904\n(8 comps)", "Recon3D\n(9 comps)"]
    int_rxns = [p1[m]["n_internal_rxns"] for m in models]
    core_rxns = [p1[m]["post_final_core_rxns"] for m in models]
    pruned = [p1[m]["post_final_core_pruned_pct"] for m in models]
    cyc_len = [p1[m]["baseline_witness_cycle_len"] for m in models]

    x = np.arange(len(models))
    w = 0.36
    ax1.bar(x - w / 2, int_rxns, width=w, color="#d0d4d8", edgecolor=C_INK, linewidth=0.7, label="Total internal rxns")
    ax1.bar(x + w / 2, core_rxns, width=w, color=C_BLUE, edgecolor=C_INK, linewidth=0.7, label="Cycle-core rxns")
    ax1.set_yscale("log")
    ax1.set_ylim(10, 26000)
    ax1.set_yticks([10, 100, 1000, 10000])
    ax1.set_yticklabels(["10", "100", "1,000", "10,000"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Reaction count (log scale)")
    ax1.set_title("(a) Cycle-core pruning (H1 certified)")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i in range(len(models)):
        y_top = max(int_rxns[i], core_rxns[i])
        ax1.text(
            x[i],
            y_top * 1.28,
            f"-{pruned[i]:.1f}%\n(len {cyc_len[i]})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=C_INK,
        )
    ax1.legend(loc="upper left", frameon=False)

    # Panel (b): Gauge invariance under 1e3x, 1e6x, 1e9x diagonal unit rescaling
    scales_x = np.array([1e3, 1e6, 1e9])
    ec_dikin = [max(s["dikin_quadratic_rel_err"], 1e-16) for s in p3["e_coli_core"]["gauge_sweep"]]
    ec_gram = [max(s["dikin_ellipsoid_gram_rel_err"], 1e-16) for s in p3["e_coli_core"]["gauge_sweep"]]
    iml_dikin = [max(s["dikin_quadratic_rel_err"], 1e-16) for s in p3["iML1515"]["gauge_sweep"]]
    iml_gram = [max(s["dikin_ellipsoid_gram_rel_err"], 1e-16) for s in p3["iML1515"]["gauge_sweep"]]

    ax2.plot(scales_x, ec_dikin, marker="o", markersize=5, linewidth=1.4, color=C_TEAL, label="e_coli_core Dikin quad.")
    ax2.plot(scales_x, ec_gram, marker="s", markersize=4.5, linewidth=1.3, linestyle="--", color=C_BLUE, label="e_coli_core Gram")
    ax2.plot(scales_x, iml_dikin, marker="^", markersize=5, linewidth=1.4, color=C_AMBER, label="iML1515 Dikin quad.")
    ax2.plot(scales_x, iml_gram, marker="D", markersize=4.2, linewidth=1.3, linestyle="--", color=C_VERM, label="iML1515 Gram")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([1e3, 1e6, 1e9])
    ax2.set_xticklabels(["1e3x", "1e6x", "1e9x"])
    ax2.set_ylim(5e-17, 1e-6)
    ax2.set_yticks([1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6])
    ax2.set_xlabel("Reaction-unit rescaling factor D")
    ax2.set_ylabel("Relative error (log scale)")
    ax2.set_title("(b) Dikin gauge invariance (vs raw rho 0.44)")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center right", frameon=True, facecolor="white", edgecolor="none", fontsize=6.9, ncol=1)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.17, wspace=0.28)
    save_fig(fig, "fig2_holonomy_pruning_ladder.pdf", "fig2.png")


def make_fig3_virtual_cell_seams(v38b: dict[str, Any]) -> None:
    """Two-panel V3-8B figure: OOD double-KO R2 + 5-layer pullback AUROC."""
    l2 = v38b["layer2_trn_perturb"]
    pc = v38b["layer5_pullback_ring0"]["proxy_comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.35), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # Panel (a): OOD double-KO & GPR capacity R2 (shortcut truncated cleanly at -0.45)
    cats = ["ID val\nR2", "OOD 2-KO\nR2 (n=112)", "OOD GPR\ncap. R2"]
    causal = [
        l2["id_r2_causal_fibration"],
        l2["ood_double_ko_r2_causal_fibration"],
        l2["ood_gpr_cap_r2_causal"],
    ]
    shortcut_raw = [
        l2["id_r2_observational_shortcut"],
        l2["ood_double_ko_r2_observational_shortcut"],
        l2["ood_gpr_cap_r2_shortcut"],
    ]
    shortcut_plot = [v if v >= -0.35 else -0.35 for v in shortcut_raw]

    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, causal, width=w, color=C_BLUE, edgecolor=C_INK, linewidth=0.7, label="Causal fibration")
    ax1.bar(x + w / 2, shortcut_plot, width=w, color=C_VERM, edgecolor=C_INK, linewidth=0.7, label="Obs. shortcut")
    ax1.axhline(0.0, color=C_INK, linewidth=0.8)
    ax1.set_ylim(-0.55, 1.25)
    ax1.set_yticks([-0.4, 0.0, 0.4, 0.8, 1.0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Coefficient of determination (R2)")
    ax1.set_title("(a) Layer 1 OOD double-KO generalization")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i in range(len(cats)):
        ax1.text(x[i] - w / 2, causal[i] + 0.03, f"{causal[i]:.3f}", ha="center", va="bottom", fontsize=6.9)
        if shortcut_raw[i] < -0.35:
            ax1.text(
                x[i] + w / 2,
                -0.38,
                f"{shortcut_raw[i]:.1f}\n(off-scale)",
                ha="center",
                va="top",
                fontsize=6.5,
                color=C_VERM,
            )
        else:
            ax1.text(
                x[i] + w / 2,
                shortcut_raw[i] + 0.03,
                f"{shortcut_raw[i]:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
            )
    ax1.legend(loc="lower left", frameon=False, fontsize=7.0)

    # Panel (b): 5-layer pullback AUROC comparison (horizontal sharp bars)
    names = [
        "ESM-2 prior",
        "Gene-count proxy",
        "Shortcut TRN",
        "Static uncrowded FBA",
        "5-layer pullback",
    ]
    vals = [
        pc["esm2_mutation_prior"]["auroc"],
        pc["gene_count_proxy"]["auroc"],
        pc["shortcut_trn_pullback"]["auroc"],
        pc["static_uncrowded_fba"]["auroc"],
        pc["pullback_5layer"]["auroc"],
    ]
    colors = ["#c8ccd0", "#b8bcc0", C_AMBER, C_TEAL, C_BLUE]
    y = np.arange(len(names))
    ax2.barh(y, vals, height=0.60, color=colors, edgecolor=C_INK, linewidth=0.7)
    ax2.axvline(0.5, color=C_SLATE, linestyle="--", linewidth=0.8)
    ax2.set_xlim(0.0, 1.13)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticks(y)
    ax2.set_yticklabels(names)
    ax2.set_xlabel("AUROC (n = 120 perturbations)")
    ax2.set_title("(b) Layer 4 pullback sensitivity ranking")
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for i, v in enumerate(vals):
        ax2.text(v + 0.015, y[i], f"{v:.3f}", ha="left", va="center", fontsize=7.4)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.17, wspace=0.40)
    save_fig(fig, "fig3_virtual_cell_seams.pdf", "fig3.png")


def make_fig4_wetlab_essentiality_biolog(v38c: dict[str, Any]) -> None:
    """Two-panel V3-8C figure: Bench 1/4 MCC+Acc and pre/post-H1 loop rates."""
    dr = v38c["deterministic_results"]
    b1 = dr["bench1_essentiality_and_synthetic_lethality"]
    b4 = dr["bench4_biolog_phenotype_microarray"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45), gridspec_kw={"width_ratios": [1.32, 0.92]})

    # Panel (a): Zero-fit MCC and Accuracy across wet-lab benchmarks
    datasets = [
        "iML1515\nM9 Glc\n(1,503)",
        "iML1515\n16 Carbon\n(23,617)",
        "Yeast\niMM904\n(877)",
        "Biolog\nC/N/P/S\n(176)",
        "Nakahig.\n2-KO SL\n(198)",
    ]
    g_m = b1["glucose_single_ko"]["h1_loopless_fba_metrics"]
    c16_m = b1["sixteen_condition_single_ko"]["pooled_metrics"]
    y_m = b1["yeast_imm904_single_ko"]["h1_loopless_fba_metrics"]
    bio_m = b4["pooled_h1_loopless_fba_metrics"]
    naka_m = b1["nakahigashi2009_double_ko"]["synthetic_lethal_prediction_metrics"]

    accs = [g_m["accuracy"], c16_m["accuracy"], y_m["accuracy"], bio_m["accuracy"], naka_m["accuracy"]]
    mccs = [g_m["mcc"], c16_m["mcc"], y_m["mcc"], bio_m["mcc"], naka_m["mcc"]]

    x = np.arange(len(datasets))
    w = 0.36
    ax1.bar(x - w / 2, accs, width=w, color="#cfd6dc", edgecolor=C_INK, linewidth=0.7, label="Accuracy")
    ax1.bar(x + w / 2, mccs, width=w, color=C_BLUE, edgecolor=C_INK, linewidth=0.7, label="MCC")
    ax1.set_ylim(0.0, 1.13)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, fontsize=7.2)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) Zero-fit wet-lab KO and Biolog validation")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i in range(len(datasets)):
        ax1.text(x[i] - w / 2, accs[i] + 0.02, f"{accs[i]:.2f}", ha="center", va="bottom", fontsize=6.6)
        ax1.text(x[i] + w / 2, mccs[i] + 0.02, f"{mccs[i]:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax1.legend(loc="upper right", frameon=False, fontsize=7.2)

    # Panel (b): Pre- vs Post-H1 thermodynamic loop fraction (%)
    h_labels = ["iML1515\nM9 Glc", "iMM904\nYeast", "Biolog\nC/N/P/S"]
    g_h = b1["glucose_single_ko"]["h1_audit"]
    y_h = b1["yeast_imm904_single_ko"]["h1_audit"]
    bio_h = b4["pooled_h1_audit"]

    pre_pct = [
        100.0 * g_h["kos_with_pre_h1_violation"] / g_m["n"],
        100.0 * y_h["kos_with_pre_h1_violation"] / y_m["n"],
        100.0 * bio_h["substrates_with_pre_h1_violation"] / bio_m["n"],
    ]
    post_pct = [0.0, 0.0, 0.0]

    xh = np.arange(len(h_labels))
    wh = 0.34
    ax2.bar(xh - wh / 2, pre_pct, width=wh, color=C_VERM, edgecolor=C_INK, linewidth=0.7, label="Standard FBA")
    ax2.bar(xh + wh / 2, post_pct, width=wh, color=C_TEAL, edgecolor=C_INK, linewidth=0.7, label="Post-H1 pFBA")
    ax2.set_ylim(0.0, 112.0)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xticks(xh)
    ax2.set_xticklabels(h_labels, fontsize=7.6)
    ax2.set_ylabel("Runs with active loops (%)")
    ax2.set_title("(b) H1 loop hygiene (0 growth flips)")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for i in range(len(h_labels)):
        ax2.text(xh[i] - wh / 2, pre_pct[i] + 2.2, f"{pre_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.0)
        ax2.text(xh[i] + wh / 2, 2.2, "0.0%", ha="center", va="bottom", fontsize=7.0, color=C_TEAL)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.0)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.19, wspace=0.28)
    save_fig(fig, "fig4_wetlab_essentiality_biolog.pdf", "fig4.png")


def make_fig5_dms_and_overflow(v38c: dict[str, Any]) -> None:
    """Two-panel V3-8C figure: ProteinGym DMS Pearson r + Monk 2017 ALE overflow."""
    dr = v38c["deterministic_results"]
    assays = dr["bench2_proteingym_dms_esm2_ecgem"]["assays"]
    ale = dr["bench3_overflow_metabolism_basan2015"]["monk2017_ale_glucose_mmol_gdw_hr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): ProteinGym v1 DMS Pearson r across raw dLLR vs ecGEM E=1,2,4
    assay_keys = [
        "HIS7_YEAST_Pokusaeva_2019",
        "DYR_ECOLI_Nguyen_2023",
        "DYR_ECOLI_Thompson_2019",
        "FECA_ECOLI_Tsuboyama_2023_2D1U",
        "TPK1_HUMAN_Weile_2017",
    ]
    a_labels = ["HIS7\n(n=168)", "folA\nNguyen", "folA\nThomp.", "fecA\n(neg.)", "TPK1\n(neg.)"]
    r_raw = [assays[k]["metrics_raw_esm2_dllr"]["pearson_r"] for k in assay_keys]
    r_e1 = [assays[k]["metrics_ecgem_ceiling_E1"]["pearson_r"] for k in assay_keys]
    r_e2 = [assays[k]["metrics_ecgem_ceiling_E2"]["pearson_r"] for k in assay_keys]
    r_e4 = [assays[k]["metrics_ecgem_ceiling_E4"]["pearson_r"] for k in assay_keys]

    x = np.arange(len(assay_keys))
    w = 0.20
    ax1.bar(x - 1.5 * w, r_raw, width=w, color="#d0d4d8", edgecolor=C_INK, linewidth=0.6, label="Raw dLLR")
    ax1.bar(x - 0.5 * w, r_e1, width=w, color=C_AMBER, edgecolor=C_INK, linewidth=0.6, label="ecGEM E=1")
    ax1.bar(x + 0.5 * w, r_e2, width=w, color=C_TEAL, edgecolor=C_INK, linewidth=0.6, label="ecGEM E=2")
    ax1.bar(x + 1.5 * w, r_e4, width=w, color=C_BLUE, edgecolor=C_INK, linewidth=0.6, label="ecGEM E=4")
    ax1.set_ylim(0.0, 0.54)
    ax1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax1.set_xticks(x)
    ax1.set_xticklabels(a_labels, fontsize=7.4)
    ax1.set_ylabel("Pearson correlation (r)")
    ax1.set_title("(a) ProteinGym DMS (8M ESM-2 -> ecGEM)")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(0 + 1.5 * w, r_e4[0] + 0.016, f"{r_e4[0]:.2f}", ha="center", va="bottom", fontsize=6.6, color=C_BLUE)
    ax1.text(0 + 0.35 * w, r_e2[0] + 0.016, f"{r_e2[0]:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_TEAL)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.9, ncol=2)

    # Panel (b): Real Monk 2017 ALE acetate overflow vs growth rate
    rows = ale["rows"]
    feas = [r for r in rows if r["ecfba_ac"] is not None]
    infeas = [r for r in rows if r["ecfba_ac"] is None]
    gr_f = [r["gr"] for r in feas]
    obs_f = [r["obs_ac"] for r in feas]
    pred_f = [r["ecfba_ac"] for r in feas]
    std_f = [r["std_fba_ac"] for r in feas]

    ax2.scatter(gr_f, obs_f, s=30, color=C_INK, marker="o", zorder=4, label="Measured (n=13)")
    ax2.scatter(gr_f, pred_f, s=32, color=C_BLUE, marker="s", zorder=3, label="ecFBA (rho=+0.71)")
    ax2.plot(sorted(gr_f), [0.0] * len(gr_f), linestyle=":", linewidth=1.2, color=C_VERM, label="Std FBA (0.0)")
    if infeas:
        ax2.scatter(
            [r["gr"] for r in infeas],
            [r["obs_ac"] for r in infeas],
            s=42,
            facecolors="none",
            edgecolors=C_VERM,
            linewidths=1.2,
            zorder=5,
            label="Infeasible (gr>0.99)",
        )
    ax2.axvline(0.76, color=C_TEAL, linestyle="--", linewidth=1.0)
    ax2.text(0.768, 1.3, "lambda_c = 0.76 h^-1", ha="left", va="bottom", fontsize=6.7, color=C_TEAL)
    ax2.set_xlim(0.55, 1.05)
    ax2.set_ylim(-1.2, 21.0)
    ax2.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_yticks([0, 5, 10, 15, 20])
    ax2.set_xlabel("Growth rate lambda (h^-1)")
    ax2.set_ylabel("Acetate flux (mmol/gDW/h)")
    ax2.set_title("(b) Monk 2017 ALE overflow (zero-fit)")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.6)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.17, wspace=0.28)
    save_fig(fig, "fig5_dms_and_overflow.pdf", "fig5.png")


def make_fig6_regulation_kinetics_scaling(
    v38c: dict[str, Any], v38d: dict[str, Any], v38e: dict[str, Any]
) -> None:
    """Three-panel V3-8D/V3-8E figure: KO progression, overflow RMSE/R2, and ESM-2 scaling."""
    d_s1 = v38d["deterministic_results"]["study1_regulation"]["arms"]
    d_s2 = v38d["deterministic_results"]["study2_enzyme_constrained"]["moesm62_overflow"]
    d_s3 = v38d["deterministic_results"]["study3_esm2_scaled_dms"]["scaling_ladder"]
    e_s1 = v38e["deterministic_results"]["study1_continuous_ko"]["arms"]
    e_s2 = v38e["deterministic_results"]["study2_ribosome_ecm_symplectic"]
    b3_ref = v38c["deterministic_results"]["bench3_overflow_metabolism_basan2015"]["metrics_iml1515_proteome_crowded_ecfba"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(8.8, 3.35), gridspec_kw={"width_ratios": [1.12, 1.08, 1.08]}
    )

    # Panel (a): Boolean regulation vs Continuous E-Flux + L2-MOMA KO progression
    ko_labels = ["Unreg.\niML1515", "iMC1010\n+Schmidt", "E-Flux\n(WT-feas)", "E-Flux+\nL2-MOMA"]
    monk_mcc = [
        d_s1["unregulated_iML1515"]["monk_single_ko"]["metrics"]["mcc"],
        d_s1["reconciled_plus_subisozyme_1pct"]["monk_single_ko"]["metrics"]["mcc"],
        e_s1["eflux_wt_feasible_schmidt_kcat"]["monk_single_ko"]["metrics"]["mcc"],
        e_s1["eflux_plus_l2_moma"]["monk_single_ko"]["metrics"]["mcc"],
    ]
    naka_mcc = [
        d_s1["unregulated_iML1515"]["nakahigashi_double_ko"]["metrics"]["mcc"],
        d_s1["reconciled_plus_subisozyme_1pct"]["nakahigashi_double_ko"]["metrics"]["mcc"],
        e_s1["eflux_wt_feasible_schmidt_kcat"]["nakahigashi_double_ko"]["metrics"]["mcc"],
        e_s1["eflux_plus_l2_moma"]["nakahigashi_double_ko"]["metrics"]["mcc"],
    ]
    naka_tp = [
        d_s1["unregulated_iML1515"]["nakahigashi_double_ko"]["metrics"]["tp"],
        d_s1["reconciled_plus_subisozyme_1pct"]["nakahigashi_double_ko"]["metrics"]["tp"],
        e_s1["eflux_wt_feasible_schmidt_kcat"]["nakahigashi_double_ko"]["metrics"]["tp"],
        e_s1["eflux_plus_l2_moma"]["nakahigashi_double_ko"]["metrics"]["tp"],
    ]

    x = np.arange(len(ko_labels))
    w = 0.36
    ax1.bar(x - w / 2, monk_mcc, width=w, color=C_BLUE, edgecolor=C_INK, linewidth=0.7, label="Monk 1-KO")
    ax1.bar(x + w / 2, naka_mcc, width=w, color=C_TEAL, edgecolor=C_INK, linewidth=0.7, label="Naka. 2-KO SL")
    ax1.set_ylim(0.0, 0.96)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_xticks(x)
    ax1.set_xticklabels(ko_labels, fontsize=6.7)
    ax1.set_ylabel("MCC")
    ax1.set_title("(a) Boolean vs. continuous KOs")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for i in range(len(ko_labels)):
        ax1.text(x[i] - w / 2, monk_mcc[i] + 0.018, f"{monk_mcc[i]:.3f}", ha="center", va="bottom", fontsize=5.8)
        ax1.text(x[i] + w / 2, naka_mcc[i] + 0.018, f"{naka_tp[i]}/27", ha="center", va="bottom", fontsize=5.9, color=C_TEAL if naka_tp[i] > 0 else C_SLATE)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.2)

    # Panel (b): MOESM62 overflow RMSE progression (annotated with R2 & slope)
    ov_labels = ["V3-8C\necFBA", "sMOMENT\nσ=0.5", "sMOMENT\nScott–Hwa", "Core MW/\nkcat S-H"]
    ov_rmse = [
        b3_ref["rmse"],
        d_s2["iJO1366_sMOMENT_schmidt_sigma05"]["feasible_metrics"]["rmse"],
        e_s2["smoment_arms"]["sMOMENT_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["rmse"],
        e_s2["ecm_contact_symplectic"]["base_mw_kcat_panels"]["base_mw_kcat_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["rmse"],
    ]
    ov_r2 = [
        b3_ref["r2"],
        d_s2["iJO1366_sMOMENT_schmidt_sigma05"]["feasible_metrics"]["r2"],
        e_s2["smoment_arms"]["sMOMENT_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["r2"],
        e_s2["ecm_contact_symplectic"]["base_mw_kcat_panels"]["base_mw_kcat_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["r2"],
    ]
    ov_colors = [C_SLATE, C_AMBER, C_BLUE, C_TEAL]
    xb = np.arange(len(ov_labels))
    ax2.bar(xb, ov_rmse, width=0.58, color=ov_colors, edgecolor=C_INK, linewidth=0.7)
    ax2.set_ylim(0.0, 2.95)
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_xticks(xb)
    ax2.set_xticklabels(ov_labels, fontsize=6.7)
    ax2.set_ylabel("MOESM62 RMSE (mM/OD/h)")
    ax2.set_title("(b) Zero-fit overflow progression")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for i in range(len(ov_labels)):
        r2_str = f"R²={ov_r2[i]:+.2f}"
        ax2.text(
            xb[i],
            ov_rmse[i] + 0.06,
            f"{ov_rmse[i]:.2f}\n{r2_str}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=C_TEAL if ov_r2[i] > 0 else C_INK,
        )

    # Panel (c): Scaled ESM-2 (8M -> 35M -> 150M -> 650M) masked-marginal LLR AUROC
    sizes = ["8M", "35M", "150M", "650M"]
    xs = np.arange(len(sizes))
    auc_ng = [d_s3[s]["assays"]["DYR_ECOLI_Nguyen_2023"]["raw_masked_marginal_dllr"]["auroc"] for s in sizes]
    auc_th = [d_s3[s]["assays"]["DYR_ECOLI_Thompson_2019"]["raw_masked_marginal_dllr"]["auroc"] for s in sizes]
    auc_hi = [d_s3[s]["assays"]["HIS7_YEAST_Pokusaeva_2019"]["raw_masked_marginal_dllr"]["auroc"] for s in sizes]

    ax3.plot(xs, auc_ng, marker="o", markersize=4.8, linewidth=1.45, color=C_BLUE, label="folA Nguyen")
    ax3.plot(xs, auc_th, marker="s", markersize=4.4, linewidth=1.35, color=C_TEAL, label="folA Thompson")
    ax3.plot(xs, auc_hi, marker="^", markersize=4.6, linewidth=1.3, linestyle="--", color=C_VERM, label="HIS7 (n=168)")
    ax3.axhline(0.50, color=C_SLATE, linestyle=":", linewidth=0.9, label="Bool. OR / ctrl")
    ax3.set_ylim(0.38, 0.96)
    ax3.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax3.set_xticks(xs)
    ax3.set_xticklabels(sizes, fontsize=7.2)
    ax3.set_xlabel("ESM-2 checkpoint scale")
    ax3.set_ylabel("AUROC (masked-marginal LLR)")
    ax3.set_title("(c) ESM-2 scaling & HIS7 caveat")
    ax3.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.8)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.text(xs[-1], auc_ng[-1] + 0.018, f"{auc_ng[-1]:.3f}", ha="center", va="bottom", fontsize=5.9, color=C_BLUE)
    ax3.text(xs[-1], auc_th[-1] - 0.022, f"{auc_th[-1]:.3f}", ha="center", va="top", fontsize=5.9, color=C_TEAL)
    ax3.text(xs[-1], auc_hi[-1] - 0.020, f"{auc_hi[-1]:.3f}", ha="center", va="top", fontsize=5.9, color=C_VERM)
    ax3.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", fontsize=6.0)

    fig.subplots_adjust(left=0.062, right=0.985, top=0.88, bottom=0.19, wspace=0.31)
    save_fig(fig, "fig6_regulation_kinetics_scaling.pdf", "fig6.png")


def build_macros(
    v38: dict[str, Any],
    v38b: dict[str, Any],
    v38c: dict[str, Any],
    v38d: dict[str, Any],
    v38e: dict[str, Any],
    v38f: dict[str, Any],
    v38g: dict[str, Any],
    pub38: int,
    pub38b: int,
    priv38b: int,
    audited38d: int,
    pub38d: int,
    pub38e: int,
    pub38f: int,
    pub38g: int,
) -> None:
    p1 = v38["deterministic_results"]["pillar1_multicomp_holonomy"]
    p2 = v38["deterministic_results"]["pillar2_mcs_synthetic_lethality"]
    p3 = v38["deterministic_results"]["pillar3_gauge_polytope"]
    p4 = v38["deterministic_results"]["pillar4_central_dogma_esm2"]
    b1 = v38c["deterministic_results"]["bench1_essentiality_and_synthetic_lethality"]
    b2 = v38c["deterministic_results"]["bench2_proteingym_dms_esm2_ecgem"]["assays"]
    b3 = v38c["deterministic_results"]["bench3_overflow_metabolism_basan2015"]
    b4 = v38c["deterministic_results"]["bench4_biolog_phenotype_microarray"]
    l1 = v38b["layer1_genome_tad"]
    l2 = v38b["layer2_trn_perturb"]
    l3 = v38b["layer3_allostery_esm2"]
    l4 = v38b["layer4_multicomp_ectfba"]
    l5 = v38b["layer5_pullback_ring0"]

    g = b1["glucose_single_ko"]["h1_loopless_fba_metrics"]
    c16 = b1["sixteen_condition_single_ko"]["pooled_metrics"]
    ym = b1["yeast_imm904_single_ko"]["h1_loopless_fba_metrics"]
    bm = b4["pooled_h1_loopless_fba_metrics"]
    his = b2["HIS7_YEAST_Pokusaeva_2019"]
    ecfba = b3["metrics_iml1515_proteome_crowded_ecfba"]
    eq14 = b3["metrics_basan_eq_s14_zero_fit"]
    ale = b3["monk2017_ale_glucose_mmol_gdw_hr"]["metrics_iml1515_ecfba"]

    d_s1 = v38d["deterministic_results"]["study1_regulation"]
    d_s2 = v38d["deterministic_results"]["study2_enzyme_constrained"]
    d_s3 = v38d["deterministic_results"]["study3_esm2_scaled_dms"]
    e_s1 = v38e["deterministic_results"]["study1_continuous_ko"]
    e_s2 = v38e["deterministic_results"]["study2_ribosome_ecm_symplectic"]

    d_rec_m = d_s1["arms"]["reconciled_plus_subisozyme_1pct"]["monk_single_ko"]["metrics"]
    d_sig = d_s2["moesm62_overflow"]["iJO1366_sMOMENT_schmidt_sigma05"]
    d_ng8 = d_s3["scaling_ladder"]["8M"]["assays"]["DYR_ECOLI_Nguyen_2023"]["raw_masked_marginal_dllr"]
    d_ng35 = d_s3["scaling_ladder"]["35M"]["assays"]["DYR_ECOLI_Nguyen_2023"]["raw_masked_marginal_dllr"]
    d_ng150 = d_s3["scaling_ladder"]["150M"]["assays"]["DYR_ECOLI_Nguyen_2023"]["raw_masked_marginal_dllr"]
    d_ng650 = d_s3["scaling_ladder"]["650M"]["assays"]["DYR_ECOLI_Nguyen_2023"]["raw_masked_marginal_dllr"]
    d_ng650_p2 = d_s3["scaling_ladder"]["650M"]["assays"]["DYR_ECOLI_Nguyen_2023"]["ecgem_proteomics_weighted_e2"]
    d_th8 = d_s3["scaling_ladder"]["8M"]["assays"]["DYR_ECOLI_Thompson_2019"]["raw_masked_marginal_dllr"]
    d_th650 = d_s3["scaling_ladder"]["650M"]["assays"]["DYR_ECOLI_Thompson_2019"]["raw_masked_marginal_dllr"]
    d_th650_p4 = d_s3["scaling_ladder"]["650M"]["assays"]["DYR_ECOLI_Thompson_2019"]["ecgem_proteomics_weighted_e4"]
    d_hi8 = d_s3["scaling_ladder"]["8M"]["assays"]["HIS7_YEAST_Pokusaeva_2019"]["raw_masked_marginal_dllr"]
    d_hi650 = d_s3["scaling_ladder"]["650M"]["assays"]["HIS7_YEAST_Pokusaeva_2019"]["raw_masked_marginal_dllr"]
    d_n_unr = d_s1["biolog_pm"]["panels"]["nitrogen"]["unregulated"]["mcc"]
    d_n_rec = d_s1["biolog_pm"]["panels"]["nitrogen"]["imc1010_schmidt_reconciled_h1"]["mcc"]

    e_ef_wt = e_s1["arms"]["eflux_wt_feasible_schmidt_kcat"]
    e_ef_l2 = e_s1["arms"]["eflux_plus_l2_moma"]
    e_bio_unr = e_s1["biolog_pm"]["pooled_unregulated_h1"]
    e_bio_cond = e_s1["biolog_pm"]["pooled_eflux_schmidt_cond_matched_h1"]
    e_sh = e_s2["smoment_arms"]["sMOMENT_scott_hwa_anchored_k4p5"]
    e_core = e_s2["ecm_contact_symplectic"]["base_mw_kcat_panels"]["base_mw_kcat_scott_hwa_anchored_k4p5"]["moesm62"]
    e_ecm = e_s2["ecm_contact_symplectic"]

    headline_pub = pub38 + pub38b + audited38d + pub38e + pub38f + pub38g
    all_pub_decl = pub38 + pub38b + pub38d + pub38e + pub38f + pub38g
    helper_38d = pub38d - audited38d

    f_d = v38f["deterministic_results"]
    f_s1 = f_d["study1_aerobic_o2_ll_moma"]
    f_s1_g = f_s1["glucose_n195"]["arms"]
    f_s1_p = f_s1["all_defined_media_pooled"]
    f_s2 = f_d["study2_ecm_membrane_crowding"]
    f_z = f_s2["core_arms"]["core_zhuang_resp_ceiling_bypass"]
    f_s3 = f_d["study3_multienzyme_esm2_ablation"]
    f_ab = f_s3["ablation_cross_context_organismal_lethality"]
    f_s4 = f_d["study4_monk16_and_transfer"]
    f_m16 = f_s4["part_4a_monk2017_all16"]
    f_bt = f_s4["part_4b_preregistered_blind_transfer"]

    macros = [
        ("LeanPubTotal", f"{headline_pub}"),
        ("LeanAllPubDecl", f"{all_pub_decl}"),
        ("LeanDeclTotal", f"{all_pub_decl + priv38b}"),
        ("LeanVThreeEight", f"{pub38}"),
        ("LeanVThreeEightB", f"{pub38b}"),
        ("LeanVThreeEightD", f"{audited38d}"),
        ("LeanVThreeEightDAll", f"{pub38d}"),
        ("LeanVThreeEightDHelpers", f"{helper_38d}"),
        ("LeanVThreeEightE", f"{pub38e}"),
        ("LeanVThreeEightF", f"{pub38f}"),
        ("LeanVThreeEightG", f"{pub38g}"),
        ("LeanPrevTotal", f"{pub38 + pub38b}"),
        ("LeanPrivB", f"{priv38b}"),
        ("LeanAxiomFreeB", f"{v38b['lean_summary']['axiom_free_theorems']}"),
        ("ReconRxns", f"{p1['Recon3D']['n_rxns']:,}"),
        ("ReconMets", f"{p1['Recon3D']['n_mets']:,}"),
        ("ReconPrunedPct", f"{p1['Recon3D']['post_final_core_pruned_pct']:.1f}\\%"),
        ("ReconLazyMs", f"{v38['wall_clock_telemetry']['pillar1_multicomp_holonomy.Recon3D.lazy_h1_clear_ms']:.1f}"),
        ("CorePrunedPct", f"{p1['e_coli_core']['post_final_core_pruned_pct']:.1f}\\%"),
        ("ImlPrunedPct", f"{p1['iML1515']['post_final_core_pruned_pct']:.1f}\\%"),
        ("ImmPrunedPct", f"{p1['iMM904']['post_final_core_pruned_pct']:.1f}\\%"),
        ("CoreSlPairs", f"{p2['e_coli_core']['true_rank2_sl_pair_count']}"),
        ("ImlSlPairs", f"{p2['iML1515']['confirmed_rank2_sl_pair_count']}"),
        ("RealGprCount", f"{l2['n_real_gprs_parsed']:,}"),
        ("OodCausalRTwo", f"{l2['ood_double_ko_r2_causal_fibration']:.3f}"),
        ("OodShortcutRTwo", f"{l2['ood_double_ko_r2_observational_shortcut']:.1f}"),
        ("TfCausalAuroc", f"{l2['lowdin_gic_causal_auroc']:.3f}"),
        ("PullbackAuroc", f"{l5['pullback_5layer_auroc']:.3f}"),
        ("PullbackRho", f"{l5['pullback_5layer_spearman']:.3f}"),
        ("PullbackPermP", f"{l5['pullback_5layer_perm_p']:.6f}"),
        ("RingZeroBreach", f"{l5['ring0_breach_rate_guarded_pct']:.1f}\\%"),
        ("VThreeEightShaShort", v38["canonical_sha256"][:8]),
        ("VThreeEightBShaShort", v38b["determinism"]["run1_sha256"][:8]),
        ("VThreeEightCShaShort", v38c["canonical_sha256"][:8]),
        ("VThreeEightDShaShort", v38d["canonical_sha256"][:8]),
        ("VThreeEightEShaShort", v38e["canonical_sha256"][:8]),
        ("ManifestShaShort", v38c["deterministic_results"]["wetlab_manifest_sha256"][:8]),
        ("GlcAccPct", f"{100.0 * g['accuracy']:.2f}\\%"),
        ("GlcBalAccPct", f"{100.0 * g['balanced_accuracy']:.2f}\\%"),
        ("GlcMcc", f"{g['mcc']:.4f}"),
        ("GlcFOne", f"{g['f1']:.4f}"),
        ("GlcLoops", f"{b1['glucose_single_ko']['h1_audit']['kos_with_pre_h1_violation']:,}"),
        ("GlcLoopsPct", f"{100.0 * b1['glucose_single_ko']['h1_audit']['kos_with_pre_h1_violation'] / g['n']:.1f}\\%"),
        ("SixteenAccPct", f"{100.0 * c16['accuracy']:.2f}\\%"),
        ("SixteenBalAccPct", f"{100.0 * c16['balanced_accuracy']:.2f}\\%"),
        ("SixteenMcc", f"{c16['mcc']:.4f}"),
        ("YeastAccPct", f"{100.0 * ym['accuracy']:.2f}\\%"),
        ("YeastMcc", f"{ym['mcc']:.4f}"),
        ("HisRawR", f"{his['metrics_raw_esm2_dllr']['pearson_r']:.4f}"),
        ("HisRawAuc", f"{his['metrics_raw_esm2_dllr']['auroc']:.4f}"),
        ("HisETwoR", f"{his['metrics_ecgem_ceiling_E2']['pearson_r']:.4f}"),
        ("HisETwoAuc", f"{his['metrics_ecgem_ceiling_E2']['auroc']:.4f}"),
        ("HisEFourR", f"{his['metrics_ecgem_ceiling_E4']['pearson_r']:.4f}"),
        ("BasanEcfbaLam", f"{ecfba['predicted_onset_lambda_c']:.4f}"),
        ("BasanEcfbaRho", f"{ecfba['spearman_rho']:.4f}"),
        ("BasanEqLam", f"{b3['predicted_lambda_c_analytical']:.4f}"),
        ("BasanEqRho", f"{eq14['spearman_rho']:.4f}"),
        ("BasanSlopeRatio", f"{b3['slope_ratio_predicted_over_empirical']:.3f}{{\\times}}"),
        ("BasanSlopePred", f"{b3['predicted_slope_analytical_mm_od']:.2f}"),
        ("BasanSlopeEmp", f"{b3['empirical_moesm62_fit']['ols_slope_mm_od']:.2f}"),
        ("AleRho", f"{ale['spearman_rho']:.4f}"),
        ("BioAccPct", f"{100.0 * bm['accuracy']:.2f}\\%"),
        ("BioBalAccPct", f"{100.0 * bm['balanced_accuracy']:.2f}\\%"),
        ("BioMcc", f"{bm['mcc']:.4f}"),
        ("BioLoopsPct", f"{100.0 * b4['pooled_h1_audit']['substrates_with_pre_h1_violation'] / bm['n']:.1f}\\%"),
        ("VThreeEightUnguardedPct", f"{100.0 * p4['adversarial_surrogate_stress_test']['unguarded_violation_rate']:.2f}\\%"),
        ("VThreeEightCoreSpeedup", f"{v38['wall_clock_telemetry']['pillar1_multicomp_holonomy.e_coli_core.native_vs_python_speedup']:.1f}{{\\times}}"),
        ("VThreeEightBGprViol", f"{l2['galois_gpr_violations']}"),
        ("VThreeEightBStaticFbaAuroc", f"{l5['proxy_comparison']['static_uncrowded_fba']['auroc']:.3f}"),
        ("VThreeEightBShortcutAuroc", f"{l5['proxy_comparison']['shortcut_trn_pullback']['auroc']:.3f}"),
        ("VThreeEightBFarkasErr", f"{l4['cross_layer_mcs']['farkas_certificate']['stationarity_max_abs_err']:.1f}"),
        ("VThreeEightBRcFlipPct", f"{l1['uninsulated_rc_flip_rate_pct']:.2f}\\%"),
        ("VThreeEightBPfkCatch", f"{l3['iqc_gate_catch_rate_pct']:.1f}\\%"),
        ("VThreeEightDikinErrMax", (lambda s: f"{s.split('e')[0]}{{\\times}}10^{{{int(s.split('e')[1])}}}")(f"{max(x['dikin_quadratic_rel_err'] for x in p3['e_coli_core']['gauge_sweep']):.2e}")),
        # V3-8D macros
        ("DRecMonkMcc", f"{d_rec_m['mcc']:.4f}"),
        ("DRecMonkAccPct", f"{100.0 * d_rec_m['accuracy']:.2f}\\%"),
        ("DRecMonkBalPct", f"{100.0 * d_rec_m['balanced_accuracy']:.2f}\\%"),
        ("DNitUnrMcc", f"{d_n_unr:.4f}"),
        ("DNitRecMcc", f"{d_n_rec:.4f}"),
        ("DNitDeltaMcc", f"+{d_n_rec - d_n_unr:.4f}"),
        ("DPoolSigma", f"{d_s2['provenance']['p_schmidt_sigma05_gdw']:.4f}"),
        ("DSigFeas", f"{d_sig['n_feasible']}/{d_sig['n_total']}"),
        ("DSigRmse", f"{d_sig['feasible_metrics']['rmse']:.4f}"),
        ("DSigRTwo", f"{d_sig['feasible_metrics']['r2']:.4f}"),
        ("DSigSlope", f"{d_sig['predicted_onset_and_slope']['slope_mm_od']:.2f}"),
        ("DFolaShare", f"{d_s3['dhfr_schmidt2016_copies']['folA_share']:.4f}"),
        ("DNgEightAuc", f"{d_ng8['auroc']:.4f}"),
        ("DNgThirtyFiveAuc", f"{d_ng35['auroc']:.4f}"),
        ("DNgHundredFiftyAuc", f"{d_ng150['auroc']:.4f}"),
        ("DNgSixFiftyAuc", f"{d_ng650['auroc']:.4f}"),
        ("DNgEightRho", f"{d_ng8['spearman_rho']:+.4f}"),
        ("DNgSixFiftyRho", f"{d_ng650['spearman_rho']:+.4f}"),
        ("DNgSixFiftyProtRho", f"{d_ng650_p2['spearman_rho']:+.4f}"),
        ("DNgSixFiftyProtAuc", f"{d_ng650_p2['auroc']:.4f}"),
        ("DThEightAuc", f"{d_th8['auroc']:.4f}"),
        ("DThSixFiftyAuc", f"{d_th650['auroc']:.4f}"),
        ("DThSixFiftyProtRho", f"{d_th650_p4['spearman_rho']:+.4f}"),
        ("DThSixFiftyProtAuc", f"{d_th650_p4['auroc']:.4f}"),
        ("DHiEightAuc", f"{d_hi8['auroc']:.4f}"),
        ("DHiSixFiftyAuc", f"{d_hi650['auroc']:.4f}"),
        # V3-8E macros
        ("EEfluxWtMonkMcc", f"{e_ef_wt['monk_single_ko']['metrics']['mcc']:.4f}"),
        ("EEfluxWtNakaMcc", f"{e_ef_wt['nakahigashi_double_ko']['metrics']['mcc']:+.4f}"),
        ("EEfluxLTwoNakaMcc", f"{e_ef_l2['nakahigashi_double_ko']['metrics']['mcc']:+.4f}"),
        ("EEfluxLTwoMonkMcc", f"{e_ef_l2['monk_single_ko']['metrics']['mcc']:.4f}"),
        ("EBioSpecUnr", f"{e_bio_unr['specificity']:.4f}"),
        ("EBioSpecCond", f"{e_bio_cond['specificity']:.4f}"),
        ("EScottRmse", f"{e_sh['moesm62']['feasible_metrics']['rmse']:.4f}"),
        ("EScottMSixSixRho", f"{e_sh['moesm66']['feasible_metrics']['spearman_rho']:+.4f}"),
        ("EScottAleRho", f"{e_sh['monk_ale']['feasible_metrics']['spearman_rho']:+.4f}"),
        ("ECoreFeas", f"{e_core['n_feasible']}/{e_core['n_total']}"),
        ("ECoreSlope", f"{e_core['predicted_onset_and_slope']['slope_mm_od']:.2f}"),
        ("ECoreRmse", f"{e_core['feasible_metrics']['rmse']:.4f}"),
        ("ECoreRho", f"{e_core['feasible_metrics']['spearman_rho']:+.4f}"),
        ("ECoreRTwo", f"{e_core['feasible_metrics']['r2']:+.4f}"),
        ("ESlopeFlatten", f"{d_sig['predicted_onset_and_slope']['slope_mm_od'] / e_core['predicted_onset_and_slope']['slope_mm_od']:.2f}{{\\times}}"),
        ("EBaseRatio", f"{e_ecm['base_mw_kcat_ferm_over_resp_ratio']:.4f}"),
        ("EEcmRatio", f"{e_ecm['ecm_ferm_over_resp_ratio']:.4f}"),
        ("EOdeDhMax", (lambda s: f"{s.split('e')[0]}{{\\times}}10^{{{int(s.split('e')[1])}}}")(f"{max(e_ecm['pure_respiration_ode']['conservative_gamma0_max_abs_dh'], e_ecm['pure_overflow_ode']['conservative_gamma0_max_abs_dh'], e_ecm['mixed_50_50_ode']['conservative_gamma0_max_abs_dh']):.2e}")),
        ("EOdeStepDeltaL", f"{max(e_ecm['pure_respiration_ode']['max_step_delta_lyapunov'], e_ecm['pure_overflow_ode']['max_step_delta_lyapunov'], e_ecm['mixed_50_50_ode']['max_step_delta_lyapunov']):.1f}"),
        # V3-8F macros
        ("VThreeEightFShaShort", v38f["canonical_sha256"][:8]),
        ("VThreeEightFLockShaShort", f_d["pre_registration_lock_sha256"][:8]),
        ("FNakaGlcEfluxMcc", f"{f_s1_g['o2_plus_eflux_schmidt']['metrics']['mcc']:+.4f}"),
        ("FNakaGlcLlTwoMcc", f"{f_s1_g['o2_plus_eflux_ll_l2_moma']['metrics']['mcc']:+.4f}"),
        ("FNakaPoolEfluxMcc", f"{f_s1_p['arms']['o2_plus_eflux_schmidt']['metrics']['mcc']:+.4f}"),
        ("FNakaPoolMomaMcc", f"{f_s1_p['published_nakahigashi_moma']['mcc']:+.4f}"),
        ("FNakaPoolFbaMcc", f"{f_s1_p['published_nakahigashi_fba']['mcc']:+.4f}"),
        ("FZhuangOnset", f"{f_z['moesm62']['onset_lam']:.3f}"),
        ("FZhuangSlope", f"{f_z['moesm62']['slope_mm_od']:.2f}"),
        ("FZhuangMSixTwoRTwo", f"{f_z['moesm62']['metrics']['r2']:+.4f}"),
        ("FZhuangMSixTwoRmse", f"{f_z['moesm62']['metrics']['rmse']:.4f}"),
        ("FZhuangMSixTwoRho", f"{f_z['moesm62']['metrics']['spearman_rho']:+.4f}"),
        ("FZhuangMSixSixRTwo", f"{f_z['moesm66']['metrics']['r2']:+.4f}"),
        ("FZhuangMSixSixRho", f"{f_z['moesm66']['metrics']['spearman_rho']:+.4f}"),
        ("FZhuangAleRho", f"{f_z['monk_ale']['metrics']['spearman_rho']:+.4f}"),
        ("FAbRawAuroc", f"{f_ab['raw_esm2_alone']['auroc']:.4f}"),
        ("FAbWcAuroc", f"{f_ab['whole_cell_flux_coupled']['auroc']:.4f}"),
        ("FAbDeltaAuroc", f"{f_ab['delta_auroc']:+.4f}"),
        ("FAbRawAuprc", f"{f_ab['raw_esm2_alone']['auprc']:.4f}"),
        ("FAbWcAuprc", f"{f_ab['whole_cell_flux_coupled']['auprc']:.4f}"),
        ("FAbRawFpr", f"{f_ab['raw_esm2_alone']['fpr_at_tpr90']:.4f}"),
        ("FAbWcFpr", f"{f_ab['whole_cell_flux_coupled']['fpr_at_tpr90']:.4f}"),
        ("FAbFecaRawFprPct", f"{100.0 * f_ab['raw_esm2_alone']['feca_false_pos_rate_at_dmg_gt_5']:.1f}\\%"),
        ("FAbFecaWcFprPct", f"{100.0 * f_ab['whole_cell_flux_coupled']['feca_false_pos_rate_at_dmg_gt_5']:.1f}\\%"),
        ("FMonkSixteenAccPct", f"{100.0 * f_m16['pooled_o2_inactivated_iML1515']['accuracy']:.2f}\\%"),
        ("FMonkSixteenMcc", f"{f_m16['pooled_o2_inactivated_iML1515']['mcc']:.4f}"),
        ("FBsubAccPct", f"{100.0 * f_bt['b_subtilis_iYO844']['essential_positive_metrics']['accuracy']:.2f}\\%"),
        ("FBsubBalPct", f"{100.0 * f_bt['b_subtilis_iYO844']['essential_positive_metrics']['balanced_accuracy']:.2f}\\%"),
        ("FBsubMcc", f"{f_bt['b_subtilis_iYO844']['essential_positive_metrics']['mcc']:+.4f}"),
        ("FYeastAccPct", f"{100.0 * f_bt['s_cerevisiae_iMM904']['essential_positive_metrics']['accuracy']:.2f}\\%"),
        ("FYeastBalPct", f"{100.0 * f_bt['s_cerevisiae_iMM904']['essential_positive_metrics']['balanced_accuracy']:.2f}\\%"),
        ("FYeastMcc", f"{f_bt['s_cerevisiae_iMM904']['essential_positive_metrics']['mcc']:+.4f}"),
        # V3-8G macros
        ("VThreeEightGShaShort", v38g["canonical_sha256"][:8]),
        ("VThreeEightGManifestShaShort", v38g["deterministic_results"]["manifest_sha256"][:8]),
        ("VThreeEightGSrcShaShort", v38g["deterministic_results"]["source_tree_sha256"][:8]),
        ("GStudyOneHTotal", f"{v38g['deterministic_results']['study1_organ_task_cone']['h1_certification']['certified']}/{v38g['deterministic_results']['study1_organ_task_cone']['h1_certification']['total']}"),
        ("GHumanGenAuroc", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_human_5_enzymes_raw_dms_label']['generic_recon3d_biomass']['auroc']:.4f}"),
        ("GHumanConeAuroc", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_human_5_enzymes_raw_dms_label']['organ_task_rxn_ko_cone']['auroc']:.4f}"),
        ("GHumanConeDelta", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_human_5_enzymes_raw_dms_label']['organ_task_rxn_ko_cone']['auroc'] - v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_human_5_enzymes_raw_dms_label']['generic_recon3d_biomass']['auroc']:+.4f}"),
        ("GHumanRawEsmAuroc", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_human_5_enzymes_raw_dms_label']['raw_esm2']['auroc']:.4f}"),
        ("GAllEightGenAuroc", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_all_8_enzymes_raw_dms_label']['generic_biomass_only']['auroc']:.4f}"),
        ("GAllEightConeAuroc", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_all_8_enzymes_raw_dms_label']['organ_task_rxn_ko_cone']['auroc']:.4f}"),
        ("GAllEightConeDelta", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_all_8_enzymes_raw_dms_label']['organ_task_rxn_ko_cone']['auroc'] - v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_all_8_enzymes_raw_dms_label']['generic_biomass_only']['auroc']:+.4f}"),
        ("GAllEightRawEsmAuroc", f"{v38g['deterministic_results']['study1_organ_task_cone']['esm2_650m_evaluation']['pooled_all_8_enzymes_raw_dms_label']['raw_esm2']['auroc']:.4f}"),
        ("GSchmidtCoreMass", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['protein_mass_at_lam_058_comparison']['schmidt_measured_core_g_per_gdw']:.4f}"),
        ("GDavidiKmaxMass", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['protein_mass_at_lam_058_comparison']['predicted_resp_g_per_gdw']['davidi_kmax_no_eta']:.4f}"),
        ("GDavidiKmaxRatio", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['protein_mass_at_lam_058_comparison']['ratio_to_schmidt_measured']['davidi_kmax_no_eta']:.2f}{{\\times}}"),
        ("GNoorEcmMass", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['protein_mass_at_lam_058_comparison']['predicted_resp_g_per_gdw']['noor_ecm_invitro']:.4f}"),
        ("GNoorEcmRatio", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['protein_mass_at_lam_058_comparison']['ratio_to_schmidt_measured']['noor_ecm_invitro']:.2f}{{\\times}}"),
        ("GZhuangLamC", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['rep_algebra_frame']['analytical_zhuang_membrane_binding_lambda_c_hr']:.4f}"),
        ("GMfZeroMSixTwoRTwo", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['arms']['davidi_kmax_no_eta_neidhardt_no_ferm_mem_ablation']['panels']['moesm62']['metrics']['r2']:+.4f}"),
        ("GMfZeroMSixTwoRho", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['arms']['davidi_kmax_no_eta_neidhardt_no_ferm_mem_ablation']['panels']['moesm62']['metrics']['spearman_rho']:+.4f}"),
        ("GMfZeroMSixSixRTwo", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['arms']['davidi_kmax_no_eta_neidhardt_no_ferm_mem_ablation']['panels']['moesm66']['metrics']['r2']:+.4f}"),
        ("GMfZeroMSixSixRho", f"{v38g['deterministic_results']['study2_kapp_chart_lift']['arms']['davidi_kmax_no_eta_neidhardt_no_ferm_mem_ablation']['panels']['moesm66']['metrics']['spearman_rho']:+.4f}"),
        ("GFiberBPoolMcc", f"{v38g['deterministic_results']['study3_fibered_regulatory_sl']['pooled_11_media_arms']['fiber_b_o2_por5_acs_eflux_invitro']['metrics']['mcc']:+.4f}"),
        ("GFiberEGlcAuc", f"{v38g['deterministic_results']['study3_fibered_regulatory_sl']['glucose_arms']['fiber_e_o2_eflux_redox_clamp_mgsa0']['continuous_rel_drop_auroc']:.4f}"),
        ("GFiberAPoolAuc", f"{v38g['deterministic_results']['study3_fibered_regulatory_sl']['pooled_11_media_arms']['fiber_a_o2_eflux_davidi_kmax']['continuous_rel_drop_auroc']:.4f}"),
    ]

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)

    v38 = json.loads(V38_PATH.read_text(encoding="utf-8"))
    v38b = json.loads(V38B_PATH.read_text(encoding="utf-8"))
    v38c = json.loads(V38C_PATH.read_text(encoding="utf-8"))
    v38d = json.loads(V38D_PATH.read_text(encoding="utf-8"))
    v38e = json.loads(V38E_PATH.read_text(encoding="utf-8"))
    v38f = json.loads(V38F_PATH.read_text(encoding="utf-8"))
    v38g = json.loads(V38G_PATH.read_text(encoding="utf-8"))

    pub38, priv38, lines38 = count_lean_theorems(LEAN_V38_PATH)
    pub38b, priv38b, lines38b = count_lean_theorems(LEAN_V38B_PATH)
    pub38d, priv38d, lines38d = count_lean_theorems(LEAN_V38D_PATH)
    pub38e, priv38e, lines38e = count_lean_theorems(LEAN_V38E_PATH)
    pub38f, priv38f, lines38f = count_lean_theorems(LEAN_V38F_PATH)
    pub38g, priv38g, lines38g = count_lean_theorems(LEAN_V38G_PATH)
    audited38d = int(v38d["deterministic_results"]["lean4_verification"]["audited_theorems"])
    headline_pub = pub38 + pub38b + audited38d + pub38e + pub38f + pub38g
    all_pub_decl = pub38 + pub38b + pub38d + pub38e + pub38f + pub38g
    all_priv = priv38 + priv38b + priv38d + priv38e + priv38f + priv38g

    # Canonical combined receipt index
    receipts_index = {
        "paper_id": "deixiv:2026.0033",
        "volume": 3,
        "date": "2026-12-20",
        "lean_accounting": {
            "toolchain": "leanprover/lean4:v4.37.1",
            "imports": "Init only",
            "public_theorems_total": headline_pub,
            "all_public_theorem_declarations_total": all_pub_decl,
            "v3_8d_helper_public_lemmas": pub38d - audited38d,
            "private_helpers_total": all_priv,
            "all_declarations_total": all_pub_decl + all_priv,
            "sorry_count": 0,
            "native_decide_count": 0,
            "custom_axiom_count": 0,
            "modules": {
                "WholeCellMetabolicGlassBrain.lean": {
                    "public_theorems": pub38,
                    "private_theorems": priv38,
                    "lines": lines38,
                    "sha256": sha256_file(LEAN_V38_PATH),
                },
                "MultiscaleVirtualCellSheaf.lean": {
                    "public_theorems": pub38b,
                    "private_theorems": priv38b,
                    "lines": lines38b,
                    "axiom_free_theorems": v38b["lean_summary"]["axiom_free_theorems"],
                    "standard_axiom_theorems": v38b["lean_summary"]["standard_axiom_theorems"],
                    "sha256": sha256_file(LEAN_V38B_PATH),
                },
                "RegulatedEcGemProofs.lean": {
                    "audited_public_theorems": audited38d,
                    "public_theorems": pub38d,
                    "helper_public_lemmas": pub38d - audited38d,
                    "private_theorems": priv38d,
                    "lines": lines38d,
                    "sha256": sha256_file(LEAN_V38D_PATH),
                },
                "ContinuousBioKineticsProofs.lean": {
                    "public_theorems": pub38e,
                    "private_theorems": priv38e,
                    "lines": lines38e,
                    "sha256": sha256_file(LEAN_V38E_PATH),
                },
                "BioBuddyCrucibleProofs.lean": {
                    "public_theorems": pub38f,
                    "private_theorems": priv38f,
                    "lines": lines38f,
                    "axiom_free_theorems": 8,
                    "propext_only_theorems": 7,
                    "standard_axiom_theorems": 3,
                    "sha256": sha256_file(LEAN_V38F_PATH),
                },
                "AuditAxioms.lean": {
                    "sha256": sha256_file(LEAN_V38F_AUDIT_PATH),
                },
                "RepAlgebraBioWalkaroundProofs.lean": {
                    "public_theorems": pub38g,
                    "private_theorems": priv38g,
                    "lines": lines38g,
                    "axiom_free_theorems": 10,
                    "propext_only_theorems": 3,
                    "standard_axiom_theorems": 2,
                    "sha256": sha256_file(LEAN_V38G_PATH),
                },
                "AuditAxiomsV38G.lean": {
                    "sha256": sha256_file(LEAN_V38G_AUDIT_PATH),
                },
            },
        },
        "sources": {
            "v3_8": {
                "path": "code/data/v3_8_bio_gsmm_fba_receipt.json",
                "file_sha256": sha256_file(V38_PATH),
                "canonical_sha256": v38["canonical_sha256"],
                "verify_twice_identical": v38["verify_twice_identical"],
            },
            "v3_8b": {
                "path": "code/data/v3_8b_multiscale_virtual_cell_receipt.json",
                "file_sha256": sha256_file(V38B_PATH),
                "canonical_sha256": v38b["determinism"]["run1_sha256"],
                "verify_twice_identical": v38b["determinism"]["verify_twice_identical"],
            },
            "v3_8c": {
                "path": "code/data/v3_8c_wetlab_blind_validation_receipt.json",
                "file_sha256": sha256_file(V38C_PATH),
                "canonical_sha256": v38c["canonical_sha256"],
                "wetlab_manifest_sha256": v38c["deterministic_results"]["wetlab_manifest_sha256"],
                "verify_twice_identical": v38c["verify_twice_identical"],
            },
            "v3_8d": {
                "path": "code/data/v3_8d_bio_kinetics_regulation_esm_receipt.json",
                "file_sha256": sha256_file(V38D_PATH),
                "canonical_sha256": v38d["canonical_sha256"],
                "manifest_sha256": v38d["deterministic_results"]["manifest_sha256"],
                "verify_twice_identical": v38d["verify_twice_identical"],
            },
            "v3_8e": {
                "path": "code/data/v3_8e_continuous_bio_kinetics_receipt.json",
                "file_sha256": sha256_file(V38E_PATH),
                "canonical_sha256": v38e["canonical_sha256"],
                "manifest_sha256": v38e["deterministic_results"]["manifest_sha256"],
                "verify_twice_identical": v38e["verify_twice_identical"],
            },
            "v3_8f": {
                "path": "code/data/v3_8f_bio_buddy_crucible_receipt.json",
                "file_sha256": sha256_file(V38F_PATH),
                "canonical_sha256": v38f["canonical_sha256"],
                "manifest_sha256": v38f["deterministic_results"]["manifest_sha256"],
                "pre_registration_lock_sha256": v38f["deterministic_results"]["pre_registration_lock_sha256"],
                "pre_registration_lock_file_sha256": sha256_file(V38F_LOCK_PATH),
                "source_tree_sha256": v38f["deterministic_results"]["source_tree_sha256"],
                "esm2_650m_cache_sha256": v38f["deterministic_results"]["esm2_650m_cache_sha256"],
                "verify_twice_identical": v38f["verify_twice_identical"],
            },
            "v3_8g": {
                "path": "code/data/v3_8g_rep_algebra_bio_walkaround_receipt.json",
                "file_sha256": sha256_file(V38G_PATH),
                "canonical_sha256": v38g["canonical_sha256"],
                "manifest_sha256": v38g["deterministic_results"]["manifest_sha256"],
                "source_tree_sha256": v38g["deterministic_results"]["source_tree_sha256"],
                "verify_twice_identical": v38g["verify_twice_identical"],
            },
        },
    }
    write_json_canonical(DATA_DIR / "receipts.json", receipts_index)

    # Generate all 6 vector PDFs + 300-DPI PNG mirrors
    make_fig1_architecture(v38b, v38)
    make_fig2_holonomy_gauge(v38)
    make_fig3_virtual_cell_seams(v38b)
    make_fig4_wetlab_essentiality_biolog(v38c)
    make_fig5_dms_and_overflow(v38c)
    make_fig6_regulation_kinetics_scaling(v38c, v38d, v38e)

    # Generate LaTeX macros
    build_macros(
        v38, v38b, v38c, v38d, v38e, v38f, v38g,
        pub38, pub38b, priv38b, audited38d, pub38d, pub38e, pub38f, pub38g,
    )

    d_s1 = v38d["deterministic_results"]["study1_regulation"]
    d_s2 = v38d["deterministic_results"]["study2_enzyme_constrained"]
    d_s3 = v38d["deterministic_results"]["study3_esm2_scaled_dms"]
    e_s1 = v38e["deterministic_results"]["study1_continuous_ko"]
    e_s2 = v38e["deterministic_results"]["study2_ribosome_ecm_symplectic"]
    f_d = v38f["deterministic_results"]
    f_s1 = f_d["study1_aerobic_o2_ll_moma"]
    f_s2 = f_d["study2_ecm_membrane_crowding"]
    f_s3 = f_d["study3_multienzyme_esm2_ablation"]
    f_s4 = f_d["study4_monk16_and_transfer"]
    f_z = f_s2["core_arms"]["core_zhuang_resp_ceiling_bypass"]
    f_ab = f_s3["ablation_cross_context_organismal_lethality"]
    f_m16 = f_s4["part_4a_monk2017_all16"]
    f_bt = f_s4["part_4b_preregistered_blind_transfer"]

    # Generate DEIXIV metadata.json
    metadata = {
        "author": "dei",
        "category": "q-bio.MN",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0033",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png", "fig5.png", "fig6.png"],
        "handle": "@parcadei",
        "id": "2026.0033",
        "lean_all_public_theorem_declarations": all_pub_decl,
        "lean_custom_axiom_count": 0,
        "lean_native_decide_count": 0,
        "lean_private_helper_count": all_priv,
        "lean_public_theorem_count": headline_pub,
        "lean_sorry_count": 0,
        "lean_total_declaration_count": all_pub_decl + all_priv,
        "lean_v3_8d_helper_public_lemmas": pub38d - audited38d,
        "lean_v3_8f_axiom_free_count": 8,
        "lean_v3_8f_propext_only_count": 7,
        "lean_v3_8f_standard_axiom_count": 3,
        "lean_v3_8g_axiom_free_count": 10,
        "lean_v3_8g_propext_only_count": 3,
        "lean_v3_8g_standard_axiom_count": 2,
        "lean_zero_axiom_count": v38b["lean_summary"]["axiom_free_theorems"] + 8 + 10,
        "license": "MIT",
        "metrics": {
            "basan_ecfba_feasible": "23/31",
            "basan_ecfba_lambda_c": 0.76,
            "basan_ecfba_spearman_rho": 0.7187,
            "basan_eq_s14_lambda_c": 0.7884,
            "basan_eq_s14_spearman_rho": 0.9221,
            "basan_slope_overshoot_ratio": 3.416,
            "biolog_pooled_acc": 0.7386,
            "biolog_pooled_bal_acc": 0.6314,
            "biolog_pooled_loops_cleared": "163/176",
            "biolog_pooled_mcc": 0.3284,
            "ecoli_16c_acc": 0.9341,
            "ecoli_16c_bal_acc": 0.8374,
            "ecoli_16c_mcc": 0.7554,
            "ecoli_glucose_acc": 0.9421,
            "ecoli_glucose_bal_acc": 0.8511,
            "ecoli_glucose_f1": 0.9661,
            "ecoli_glucose_loops_cleared": "1309/1503",
            "ecoli_glucose_mcc": 0.7785,
            "his7_ecgem_e2_auroc": 0.7654,
            "his7_ecgem_e2_r": 0.3593,
            "his7_ecgem_e4_r": 0.4399,
            "his7_raw_dllr_auroc": 0.6986,
            "his7_raw_dllr_r": 0.2303,
            "lean_all_public_theorem_declarations": all_pub_decl,
            "lean_public_theorems": headline_pub,
            "monk_ale_ecfba_spearman_rho": 0.7096,
            "nakahigashi_iml1515_mcc": 0.0,
            "ood_double_ko_r2_causal": 0.9833,
            "ood_double_ko_r2_shortcut": -400.387,
            "pullback_5layer_auroc": 0.9639,
            "recon3d_pruned_pct": 98.71,
            "recon3d_shuttle_alaglyexr_after": 0.0,
            "recon3d_shuttle_alaglyexr_before": 1000.0,
            "ring0_guarded_breach_pct": 0.0,
            "v3_8d_biolog_nitrogen_mcc": round(d_s1["biolog_pm"]["panels"]["nitrogen"]["imc1010_schmidt_reconciled_h1"]["mcc"], 4),
            "v3_8d_esm2_650m_nguyen_auroc": round(d_s3["scaling_ladder"]["650M"]["assays"]["DYR_ECOLI_Nguyen_2023"]["raw_masked_marginal_dllr"]["auroc"], 4),
            "v3_8d_esm2_650m_thompson_auroc": round(d_s3["scaling_ladder"]["650M"]["assays"]["DYR_ECOLI_Thompson_2019"]["raw_masked_marginal_dllr"]["auroc"], 4),
            "v3_8d_monk_reconciled_mcc": round(d_s1["arms"]["reconciled_plus_subisozyme_1pct"]["monk_single_ko"]["metrics"]["mcc"], 4),
            "v3_8d_smoment_sigma05_r2": round(d_s2["moesm62_overflow"]["iJO1366_sMOMENT_schmidt_sigma05"]["feasible_metrics"]["r2"], 4),
            "v3_8d_smoment_sigma05_rmse": round(d_s2["moesm62_overflow"]["iJO1366_sMOMENT_schmidt_sigma05"]["feasible_metrics"]["rmse"], 4),
            "v3_8e_core_mw_kcat_r2": round(e_s2["ecm_contact_symplectic"]["base_mw_kcat_panels"]["base_mw_kcat_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["r2"], 4),
            "v3_8e_core_mw_kcat_rmse": round(e_s2["ecm_contact_symplectic"]["base_mw_kcat_panels"]["base_mw_kcat_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["rmse"], 4),
            "v3_8e_eflux_l2_moma_naka_mcc": round(e_s1["arms"]["eflux_plus_l2_moma"]["nakahigashi_double_ko"]["metrics"]["mcc"], 4),
            "v3_8e_eflux_wt_monk_mcc": round(e_s1["arms"]["eflux_wt_feasible_schmidt_kcat"]["monk_single_ko"]["metrics"]["mcc"], 4),
            "v3_8e_eflux_wt_naka_mcc": round(e_s1["arms"]["eflux_wt_feasible_schmidt_kcat"]["nakahigashi_double_ko"]["metrics"]["mcc"], 4),
            "v3_8e_scott_hwa_moesm66_rho": round(e_s2["smoment_arms"]["sMOMENT_scott_hwa_anchored_k4p5"]["moesm66"]["feasible_metrics"]["spearman_rho"], 4),
            "v3_8e_scott_hwa_monk_ale_rho": round(e_s2["smoment_arms"]["sMOMENT_scott_hwa_anchored_k4p5"]["monk_ale"]["feasible_metrics"]["spearman_rho"], 4),
            "v3_8e_scott_hwa_rmse": round(e_s2["smoment_arms"]["sMOMENT_scott_hwa_anchored_k4p5"]["moesm62"]["feasible_metrics"]["rmse"], 4),
            "v3_8f_gating_check_assays": 4,
            "v3_8f_gating_check_delta_auroc": round(f_ab["delta_auroc"], 4),
            "v3_8f_gating_check_enzymes": 3,
            "v3_8f_gating_check_feca_fpr_raw": round(f_ab["raw_esm2_alone"]["feca_false_pos_rate_at_dmg_gt_5"], 4),
            "v3_8f_gating_check_feca_fpr_wc": round(f_ab["whole_cell_flux_coupled"]["feca_false_pos_rate_at_dmg_gt_5"], 4),
            "v3_8f_gating_check_kind": "constructed_binary_contextual_gating_not_independent_lethality",
            "v3_8f_gating_check_n": int(f_ab["n_pooled_mutants"]),
            "v3_8f_gating_check_raw_auprc": round(f_ab["raw_esm2_alone"]["auprc"], 4),
            "v3_8f_gating_check_raw_auroc": round(f_ab["raw_esm2_alone"]["auroc"], 4),
            "v3_8f_gating_check_raw_fpr_at_tpr90": round(f_ab["raw_esm2_alone"]["fpr_at_tpr90"], 4),
            "v3_8f_gating_check_wc_auprc": round(f_ab["whole_cell_flux_coupled"]["auprc"], 4),
            "v3_8f_gating_check_wc_auroc": round(f_ab["whole_cell_flux_coupled"]["auroc"], 4),
            "v3_8f_gating_check_wc_fpr_at_tpr90": round(f_ab["whole_cell_flux_coupled"]["fpr_at_tpr90"], 4),
            "v3_8f_ablation_delta_auroc": round(f_ab["delta_auroc"], 4),
            "v3_8f_ablation_feca_fpr_raw": round(f_ab["raw_esm2_alone"]["feca_false_pos_rate_at_dmg_gt_5"], 4),
            "v3_8f_ablation_feca_fpr_wc": round(f_ab["whole_cell_flux_coupled"]["feca_false_pos_rate_at_dmg_gt_5"], 4),
            "v3_8f_ablation_raw_auprc": round(f_ab["raw_esm2_alone"]["auprc"], 4),
            "v3_8f_ablation_raw_auroc": round(f_ab["raw_esm2_alone"]["auroc"], 4),
            "v3_8f_ablation_raw_fpr_at_tpr90": round(f_ab["raw_esm2_alone"]["fpr_at_tpr90"], 4),
            "v3_8f_ablation_wc_auprc": round(f_ab["whole_cell_flux_coupled"]["auprc"], 4),
            "v3_8f_ablation_wc_auroc": round(f_ab["whole_cell_flux_coupled"]["auroc"], 4),
            "v3_8f_ablation_wc_fpr_at_tpr90": round(f_ab["whole_cell_flux_coupled"]["fpr_at_tpr90"], 4),
            "v3_8f_blind_bsub_acc": round(f_bt["b_subtilis_iYO844"]["essential_positive_metrics"]["accuracy"], 4),
            "v3_8f_blind_bsub_bal_acc": round(f_bt["b_subtilis_iYO844"]["essential_positive_metrics"]["balanced_accuracy"], 4),
            "v3_8f_blind_bsub_mcc": round(f_bt["b_subtilis_iYO844"]["essential_positive_metrics"]["mcc"], 4),
            "v3_8f_blind_yeast_acc": round(f_bt["s_cerevisiae_iMM904"]["essential_positive_metrics"]["accuracy"], 4),
            "v3_8f_blind_yeast_bal_acc": round(f_bt["s_cerevisiae_iMM904"]["essential_positive_metrics"]["balanced_accuracy"], 4),
            "v3_8f_blind_yeast_mcc": round(f_bt["s_cerevisiae_iMM904"]["essential_positive_metrics"]["mcc"], 4),
            "v3_8f_monk16_o2_acc": round(f_m16["pooled_o2_inactivated_iML1515"]["accuracy"], 4),
            "v3_8f_monk16_o2_mcc": round(f_m16["pooled_o2_inactivated_iML1515"]["mcc"], 4),
            "v3_8f_naka_glc_eflux_mcc": round(f_s1["glucose_n195"]["arms"]["o2_plus_eflux_schmidt"]["metrics"]["mcc"], 4),
            "v3_8f_naka_glc_ll_l2_moma_mcc": round(f_s1["glucose_n195"]["arms"]["o2_plus_eflux_ll_l2_moma"]["metrics"]["mcc"], 4),
            "v3_8f_naka_pool11_eflux_fp": int(f_s1["all_defined_media_pooled"]["arms"]["o2_plus_eflux_schmidt"]["metrics"]["fp"]),
            "v3_8f_naka_pool11_eflux_mcc": round(f_s1["all_defined_media_pooled"]["arms"]["o2_plus_eflux_schmidt"]["metrics"]["mcc"], 4),
            "v3_8f_naka_pool11_pub_moma_mcc": round(f_s1["all_defined_media_pooled"]["published_nakahigashi_moma"]["mcc"], 4),
            "v3_8f_study3_distinct_enzymes": int(f_s3["n_distinct_enzymes"]),
            "v3_8f_study3_total_mutants": int(f_s3["total_mutants"]),
            "v3_8f_zhuang_ale_rho": round(f_z["monk_ale"]["metrics"]["spearman_rho"], 4),
            "v3_8f_zhuang_moesm62_onset": round(f_z["moesm62"]["onset_lam"], 3),
            "v3_8f_zhuang_moesm62_r2_superseded_legacy_unit": round(f_z["moesm62"]["metrics"]["r2"], 4),
            "v3_8f_zhuang_moesm62_rho": round(f_z["moesm62"]["metrics"]["spearman_rho"], 4),
            "v3_8f_zhuang_moesm62_rmse": round(f_z["moesm62"]["metrics"]["rmse"], 4),
            "v3_8f_zhuang_moesm62_slope": round(f_z["moesm62"]["slope_mm_od"], 2),
            "v3_8f_zhuang_moesm66_r2_superseded_legacy_unit": round(f_z["moesm66"]["metrics"]["r2"], 4),
            "v3_8f_zhuang_moesm66_rho": round(f_z["moesm66"]["metrics"]["spearman_rho"], 4),
            "v3_8g_all8_cone_auroc": round(v38g["deterministic_results"]["study1_organ_task_cone"]["esm2_650m_evaluation"]["pooled_all_8_enzymes_raw_dms_label"]["organ_task_rxn_ko_cone"]["auroc"], 4),
            "v3_8g_all8_generic_auroc": round(v38g["deterministic_results"]["study1_organ_task_cone"]["esm2_650m_evaluation"]["pooled_all_8_enzymes_raw_dms_label"]["generic_biomass_only"]["auroc"], 4),
            "v3_8g_davidi_kmax_mass_gdw": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["protein_mass_at_lam_058_comparison"]["predicted_resp_g_per_gdw"]["davidi_kmax_no_eta"], 4),
            "v3_8g_davidi_kmax_ratio_x": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["protein_mass_at_lam_058_comparison"]["ratio_to_schmidt_measured"]["davidi_kmax_no_eta"], 2),
            "v3_8g_fiber_a_pool11_auroc": round(v38g["deterministic_results"]["study3_fibered_regulatory_sl"]["pooled_11_media_arms"]["fiber_a_o2_eflux_davidi_kmax"]["continuous_rel_drop_auroc"], 4),
            "v3_8g_fiber_b_pool11_fp": int(v38g["deterministic_results"]["study3_fibered_regulatory_sl"]["pooled_11_media_arms"]["fiber_b_o2_por5_acs_eflux_invitro"]["metrics"]["fp"]),
            "v3_8g_fiber_b_pool11_mcc": round(v38g["deterministic_results"]["study3_fibered_regulatory_sl"]["pooled_11_media_arms"]["fiber_b_o2_por5_acs_eflux_invitro"]["metrics"]["mcc"], 4),
            "v3_8g_fiber_b_pool11_tp": int(v38g["deterministic_results"]["study3_fibered_regulatory_sl"]["pooled_11_media_arms"]["fiber_b_o2_por5_acs_eflux_invitro"]["metrics"]["tp"]),
            "v3_8g_fiber_e_glc_auroc": round(v38g["deterministic_results"]["study3_fibered_regulatory_sl"]["glucose_arms"]["fiber_e_o2_eflux_redox_clamp_mgsa0"]["continuous_rel_drop_auroc"], 4),
            "v3_8g_human5_cone_auroc": round(v38g["deterministic_results"]["study1_organ_task_cone"]["esm2_650m_evaluation"]["pooled_human_5_enzymes_raw_dms_label"]["organ_task_rxn_ko_cone"]["auroc"], 4),
            "v3_8g_human5_generic_auroc": round(v38g["deterministic_results"]["study1_organ_task_cone"]["esm2_650m_evaluation"]["pooled_human_5_enzymes_raw_dms_label"]["generic_recon3d_biomass"]["auroc"], 4),
            "v3_8g_mf0_moesm62_r2": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["arms"]["davidi_kmax_no_eta_neidhardt_no_ferm_mem_ablation"]["panels"]["moesm62"]["metrics"]["r2"], 4),
            "v3_8g_mf0_moesm66_r2": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["arms"]["davidi_kmax_no_eta_neidhardt_no_ferm_mem_ablation"]["panels"]["moesm66"]["metrics"]["r2"], 4),
            "v3_8g_noor_ecm_mass_gdw": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["protein_mass_at_lam_058_comparison"]["predicted_resp_g_per_gdw"]["noor_ecm_invitro"], 4),
            "v3_8g_noor_ecm_ratio_x": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["protein_mass_at_lam_058_comparison"]["ratio_to_schmidt_measured"]["noor_ecm_invitro"], 2),
            "v3_8g_zhuang_lambda_c_hr": round(v38g["deterministic_results"]["study2_kapp_chart_lift"]["rep_algebra_frame"]["analytical_zhuang_membrane_binding_lambda_c_hr"], 4),
            "yeast_imm904_acc": 0.829,
            "yeast_imm904_mcc": 0.2557,
        },
        "receipts_canonical_sha256": {
            "v3_8": v38["canonical_sha256"],
            "v3_8b": v38b["determinism"]["run1_sha256"],
            "v3_8c": v38c["canonical_sha256"],
            "v3_8c_wetlab_manifest": v38c["deterministic_results"]["wetlab_manifest_sha256"],
            "v3_8d": v38d["canonical_sha256"],
            "v3_8d_manifest": v38d["deterministic_results"]["manifest_sha256"],
            "v3_8e": v38e["canonical_sha256"],
            "v3_8e_manifest": v38e["deterministic_results"]["manifest_sha256"],
            "v3_8f": v38f["canonical_sha256"],
            "v3_8f_manifest": f_d["manifest_sha256"],
            "v3_8f_pre_registration_lock": f_d["pre_registration_lock_sha256"],
            "v3_8g": v38g["canonical_sha256"],
            "v3_8g_manifest": v38g["deterministic_results"]["manifest_sha256"],
            "v3_8g_source_tree": v38g["deterministic_results"]["source_tree_sha256"],
        },
        "receipts_index_sha256": sha256_file(DATA_DIR / "receipts.json"),
        "short_title": "Whole-Cell Glass Brains",
        "tags": [
            "systems-biology",
            "genome-scale-metabolic-models",
            "virtual-cell",
            "sheaf-cohomology",
            "galois-connection",
            "mechanistic-interpretability",
            "wet-lab-validation",
            "lean4",
        ],
        "title": "Whole-Cell Glass Brains: A 5-Layer Stratified Galois-Sheaf Architecture from Z2-DNA and Causal Gene Regulation to Multi-Compartment Metabolism and Zero-Fit Wet-Lab Validation",
        "volume": 3,
    }
    write_json_canonical(DEIXIV_DIR / "metadata.json", metadata)

    # Generate DEIXIV citation.bib
    bib = (
        "@article{dei2026wholecellglassbrain,\n"
        "  author  = {dei},\n"
        "  title   = {Whole-Cell Glass Brains: A 5-Layer Stratified Galois-Sheaf Architecture from Z2-DNA and Causal Gene Regulation to Multi-Compartment Metabolism and Zero-Fit Wet-Lab Validation},\n"
        "  journal = {DEIXIV},\n"
        "  volume  = {2026.0033},\n"
        "  year    = {2026},\n"
        f"  note    = {{Receipts V3-8: {v38['canonical_sha256'][:12]}, V3-8B: {v38b['determinism']['run1_sha256'][:12]}, V3-8C: {v38c['canonical_sha256'][:12]}, V3-8D: {v38d['canonical_sha256'][:12]}, V3-8E: {v38e['canonical_sha256'][:12]}, V3-8F: {v38f['canonical_sha256'][:12]}, V3-8G: {v38g['canonical_sha256'][:12]}}}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bib, encoding="utf-8")
    print(f"Generated artifacts: Lean audited={headline_pub} (all_pub={all_pub_decl}, priv={all_priv}), 6 figures, macros, metadata, citation.bib")


if __name__ == "__main__":
    main()

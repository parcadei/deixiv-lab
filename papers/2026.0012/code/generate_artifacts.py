"""Generate LaTeX macros, table rows, metadata, BibTeX, and 4 vector figures from code/data/receipts.json.

Runs standalone from the sealed consolidated receipt code/data/receipts.json by default.
Optional CLI flags allow importing fresh external JSON receipts during archival refreshes.
Zero invented values, zero external network calls, byte-identical output across runs.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code/data/receipts.json"

MODEL_8M = "facebook/esm2_t6_8M_UR50D"
MODEL_35M = "facebook/esm2_t12_35M_UR50D"

# Okabe-Ito colorblind-safe palette + pure black primary ink.
BLUE = "#0072B2"
VERM = "#D55E00"
TEAL = "#009E73"
GOLD = "#B8860B"
SKY = "#56B4E9"
BLACK = "#000000"
GRAY = "#555555"
LIGHT = "#DCDCDC"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def fmt_dec(val: float, places: int) -> str:
    """Deterministic decimal ROUND_HALF_UP formatting avoiding binary float edge drift."""
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def format_sci_tex(val: float, sig: int = 2) -> str:
    """Format a small positive float into clean LaTeX scientific notation."""
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    return f"{fmt_dec(mant, sig)}\\times 10^{{{exp}}}"


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.8,
        "axes.titlesize": 9.4,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 0.75,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "text.color": BLACK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_fig(fig: plt.Figure, name: str) -> tuple[str, str]:
    fig_dir = ROOT / "paper/figures"
    web_dir = ROOT / "deixiv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{name}.pdf"
    png_path = web_dir / f"{name}.png"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.07,
        metadata={"CreationDate": None, "ModDate": None, "Producer": "matplotlib"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.07,
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)
    return sha256_file(pdf_path), sha256_file(png_path)


def audit_panel(panel: dict[str, Any]) -> dict[str, Any]:
    claimed = str(panel["panel_content_sha256"])
    body = {k: v for k, v in panel.items() if k != "panel_content_sha256"}
    actual = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if actual != claimed:
        raise ValueError(f"Panel SHA-256 mismatch: {actual} != {claimed}")

    tm = body["tm_vs_soluble"]["transmembrane"]
    sol = body["tm_vs_soluble"]["soluble"]
    sc = body["structured_catalytic"]
    ph = body["phylogeny"]

    active_spans = sum(len(r["active_sites"]) for r in sc)
    binding_spans = sum(len(r["binding_sites"]) for r in sc)
    total_spans = active_spans + binding_spans
    unique_site_pos = 0
    helix_pos = 0
    sheet_pos = 0
    for r in sc:
        n = len(r["sequence"])
        sites: set[int] = set()
        for a, b in r["active_sites"] + r["binding_sites"]:
            for idx in range(a, min(b, n)):
                sites.add(idx)
        unique_site_pos += len(sites)

        h: set[int] = set()
        for a, b in r["helix_spans"]:
            for idx in range(a, min(b, n)):
                h.add(idx)
        e: set[int] = set()
        for a, b in r["sheet_spans"]:
            for idx in range(a, min(b, n)):
                e.add(idx)
        ov = h & e
        helix_pos += len(h - ov)
        sheet_pos += len(e - ov)

    pfam_fams = sorted({(r["pfam_id"], r["family"]) for r in ph})
    organisms = sorted({r["organism"] for r in ph})
    clades = sorted({r["lineage"][1] if len(r["lineage"]) > 1 else r["lineage"][0] for r in ph})

    assert total_spans == 339, f"Expected 339 feature spans, got {total_spans}"
    assert unique_site_pos == 356, f"Expected 356 unique site positions, got {unique_site_pos}"

    return {
        "source": str(body["source"]),
        "panel_content_sha256": actual,
        "tm_count": len(tm),
        "tm_len_min": min(len(r["sequence"]) for r in tm),
        "tm_len_max": max(len(r["sequence"]) for r in tm),
        "soluble_count": len(sol),
        "soluble_len_min": min(len(r["sequence"]) for r in sol),
        "soluble_len_max": max(len(r["sequence"]) for r in sol),
        "structured_count": len(sc),
        "structured_len_min": min(len(r["sequence"]) for r in sc),
        "structured_len_max": max(len(r["sequence"]) for r in sc),
        "helix_residues": helix_pos,
        "sheet_residues": sheet_pos,
        "active_site_spans": active_spans,
        "binding_site_spans": binding_spans,
        "total_site_spans": total_spans,
        "unique_site_positions": unique_site_pos,
        "phylogeny_count": len(ph),
        "phylogeny_len_min": min(len(r["sequence"]) for r in ph),
        "phylogeny_len_max": max(len(r["sequence"]) for r in ph),
        "phylogeny_families": [{"pfam_id": p, "family": f} for p, f in pfam_fams],
        "phylogeny_n_families": len(pfam_fams),
        "phylogeny_n_organisms": len(organisms),
        "phylogeny_n_clades_tier": len(clades),
        "phylogeny_top_clades_count": len(clades),
    }


def extract_gauge_summary(tf: dict[str, Any]) -> dict[str, Any]:
    live = tf["payload"]["live_multi_model_audit"]
    models_out: list[dict[str, Any]] = []
    esm_block: dict[str, Any] | None = None
    for m in live["models"]:
        c = m["correlations"]["f_plaquette_cross__vs__edit_comm_norm"]
        row = {
            "model": m["model"],
            "family": m["family"],
            "modality": m["modality"],
            "n_layers": int(m["n_layers"]),
            "hidden_size": int(m["hidden_size"]),
            "spearman_rho": float(c["spearman_rho"]),
            "spearman_perm_p_marginal": float(c["spearman_perm_p_marginal"]),
            "bh_fdr_q_marginal": float(c["bh_fdr_q_marginal"]),
            "partial_spearman_rho_depth": float(c["partial_spearman_rho_depth"]),
            "partial_spearman_perm_p_depth": float(c["partial_spearman_perm_p_depth"]),
            "bh_fdr_q_partial_depth": float(c["bh_fdr_q_partial_depth"]),
            "top_k": int(c["top_k"]),
            "top_k_recall": float(c["top_k_recall"]),
        }
        models_out.append(row)
        if m["model"] == MODEL_35M:
            esm_block = m
    if esm_block is None:
        raise ValueError("Missing facebook/esm2_t12_35M_UR50D in gauge-bundle receipt")

    pooled = live["pooled_within_model_z_correlations"]
    pooled_min_q = float(min(v["bh_fdr_q_partial_depth"] for v in pooled.values()))
    pooled_n_surv = int(sum(1 for v in pooled.values() if v["bh_fdr_q_partial_depth"] < 0.05))

    return {
        "source_canonical_sha256": str(tf["canonical_sha256"]),
        "total_models": len(live["models"]),
        "total_layers": int(live["total_layers"]),
        "total_comparisons_fdr": int(live["total_comparisons_fdr"]),
        "edit_metric_definition": str(live["edit_metric_definition"]),
        "pooled_within_model_z_min_q_partial_depth": round(pooled_min_q, 6),
        "pooled_within_model_z_n_q_lt_005": pooled_n_surv,
        "pooled_within_model_z_correlations": pooled,
        "all_models_f_cross_vs_edit_comm": models_out,
        "esm2_35m": {
            "n_layers": int(esm_block["n_layers"]),
            "n_prompts": int(esm_block["n_prompts"]),
            "max_seq_len": int(esm_block["max_seq_len"]),
            "correlations": esm_block["correlations"],
            "per_layer": esm_block["per_layer"],
        },
    }


def make_fig1(m8: dict[str, Any], m35: dict[str, Any], ceilings: dict[str, float]) -> tuple[str, str]:
    """Fig 1: Axis 1 (35M layerwise readability), Axis 2 (Kalman shear), Axis 3 (Head ablation sign flips)."""
    setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.2))
    fig.subplots_adjust(wspace=0.33)

    # Panel (a): Axis 1 layerwise AUROC on ESM-2-35M (TM + Helix/Sheet)
    ax = axes[0]
    tm35 = m35["axis1_linear_vs_sae"]["tm_vs_soluble"]["per_layer"]
    tm35_s = m35["axis1_linear_vs_sae"]["tm_vs_soluble"]["summary"]
    hs35 = m35["axis1_linear_vs_sae"]["helix_vs_sheet"]["per_layer"]
    hs35_s = m35["axis1_linear_vs_sae"]["helix_vs_sheet"]["summary"]
    layers = [r["layer"] for r in tm35]

    ax.plot(layers, [r["linear_auroc"] for r in tm35], "-o", color=BLUE, lw=1.6, ms=4.0)
    ax.plot(layers, [r["sae_probe_auroc"] for r in tm35], "--s", color=SKY, lw=1.3, ms=3.5)
    ax.plot(layers, [r["linear_auroc"] for r in hs35], "-o", color=VERM, lw=1.6, ms=4.0)
    ax.plot(layers, [r["sae_probe_auroc"] for r in hs35], "--s", color=GOLD, lw=1.3, ms=3.5)
    ax.plot(layers, [r["best_single_sae_auroc"] for r in hs35], ":^", color=GRAY, lw=1.2, ms=3.3)

    ax.text(5.5, 1.015, f"TM linear ({fmt_dec(tm35_s['mean_linear_auroc'], 3)})", color=BLUE, fontsize=7.3, ha="center")
    ax.text(5.2, 0.915, f"TM 4x SAE ({fmt_dec(tm35_s['mean_sae_probe_auroc'], 3)})", color=BLUE, fontsize=7.1, ha="center")
    ax.text(7.8, 0.855, "H/E linear", color=VERM, fontsize=7.3, ha="center")
    ax.text(7.5, 0.675, "H/E 4x SAE", color=GOLD, fontsize=7.2, ha="center")
    ax.text(5.8, 0.545, f"Best single latent ({fmt_dec(hs35_s['mean_best_single_sae_auroc'], 3)})", color=GRAY, fontsize=7.0, ha="center")

    ax.set_xticks([0, 2, 4, 6, 8, 10, 11])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.46, 1.08)
    ax.set_xlabel("ESM-2 35M layer")
    ax.set_ylabel("Held-out AUROC")
    ax.set_title("(a) Linear vs. 4x TopK SAE (35M)")
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Axis 2 Read-vs-Control shear & Kalman balancing across both models
    ax = axes[1]
    l8 = m8["axis2_read_vs_control_kalman"]["layer_results"]
    l35 = m35["axis2_read_vs_control_kalman"]["layer_results"]
    labels = [f"8M\nL{r['layer']}" for r in l8] + [f"35M\nL{r['layer']}" for r in l35]
    theta_rc = [r["theta_read_vs_ctrl_raw_deg"] for r in l8] + [r["theta_read_vs_ctrl_raw_deg"] for r in l35]
    theta_dom = [r["kalman_balancing"]["theta_dom_raw_deg"] for r in l8] + [
        r["kalman_balancing"]["theta_dom_raw_deg"] for r in l35
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, theta_rc, width=w, color=VERM, edgecolor=BLACK, lw=0.6, label="Read vs. VJP")
    ax.bar(x + w / 2, theta_dom, width=w, color=BLUE, edgecolor=BLACK, lw=0.6, label="W_o vs. W_c raw")
    ax.axhline(0.0, color=TEAL, lw=2.0)
    for b, val in zip(b1, theta_rc):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{fmt_dec(val, 0)}°", ha="center", va="baseline", fontsize=6.7)
    bal_max_deg = max(
        m8["axis2_read_vs_control_kalman"]["summary"]["max_theta_dom_gramian_bal_deg"],
        m35["axis2_read_vs_control_kalman"]["summary"]["max_theta_dom_gramian_bal_deg"],
    )
    ax.text(
        2.5,
        12.0,
        f"Kalman balanced: {fmt_dec(bal_max_deg, 1)}° (gap ≤ {ceilings['gramian_gap_ceil']:.2e})",
        color=TEAL,
        fontsize=7.0,
        ha="center",
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor=TEAL, linewidth=0.6),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Angle (deg)")
    ax.set_title("(b) Read–control shear & balancing")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, handlelength=1.1, columnspacing=0.8)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Axis 3 Single-head ablation sign-flip rate by relative depth
    ax = axes[2]
    a3_8 = m8["axis3_head_ablation_sign_flips"]["per_layer"]
    a3_35 = m35["axis3_head_ablation_sign_flips"]["per_layer"]
    x8 = [r["layer"] / float(m8["num_layers"] - 1) for r in a3_8]
    y8 = [r["sign_flip_rate"] * 100.0 for r in a3_8]
    x35 = [r["layer"] / float(m35["num_layers"] - 1) for r in a3_35]
    y35 = [r["sign_flip_rate"] * 100.0 for r in a3_35]

    ax.plot(x8, y8, "-o", color=VERM, lw=1.6, ms=4.5, label=f"ESM-2 8M ({m8['num_layers']}L)")
    ax.plot(x35, y35, "-s", color=BLUE, lw=1.6, ms=4.0, label=f"ESM-2 35M ({m35['num_layers']}L)")
    ax.annotate(f"8M L0: {fmt_dec(y8[0], 1)}%", xy=(0.0, y8[0]), xytext=(0.12, 20.4),
                fontsize=7.2, color=VERM, arrowprops=dict(arrowstyle="->", color=VERM, lw=0.8))
    ax.annotate(f"35M L0: {fmt_dec(y35[0], 1)}%", xy=(0.0, y35[0]), xytext=(0.14, 14.8),
                fontsize=7.2, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0, 28)
    ax.set_xlabel("Relative depth l / (L - 1)")
    ax.set_ylabel("Head-ablation sign flips (%)")
    ax.set_title("(c) Single-head ablation sign flips")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, fontsize=7.2)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig1")


def make_fig2(m8: dict[str, Any], m35: dict[str, Any], ceilings: dict[str, float]) -> tuple[str, str]:
    """Fig 2: Biosecurity Headline — Secondary-Copy Ghost Erasure Leak."""
    setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.45))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Iterative rank-k erasure curves (k=0..5) on representative layers
    ax = axes[0]
    ranks = [0, 1, 2, 3, 4, 5]
    tm8_l3 = [r["auroc"] for r in m8["axis4_secondary_copy_leak"]["tm_vs_soluble"]["layer_3"]["erasure_curve"]]
    tm35_l6 = [r["auroc"] for r in m35["axis4_secondary_copy_leak"]["tm_vs_soluble"]["layer_6"]["erasure_curve"]]
    tm35_l10 = [r["auroc"] for r in m35["axis4_secondary_copy_leak"]["tm_vs_soluble"]["layer_10"]["erasure_curve"]]
    hs35_l11 = [r["auroc"] for r in m35["axis4_secondary_copy_leak"]["helix_vs_sheet"]["layer_11"]["erasure_curve"]]
    hs8_l5 = [r["auroc"] for r in m8["axis4_secondary_copy_leak"]["helix_vs_sheet"]["layer_5"]["erasure_curve"]]

    ax.plot(ranks, tm35_l6, "-o", color=BLUE, lw=1.7, ms=4.5, label="35M L6 TM")
    ax.plot(ranks, tm8_l3, "--s", color=SKY, lw=1.5, ms=4.2, label="8M L3 TM")
    ax.plot(ranks, tm35_l10, "-.d", color=TEAL, lw=1.4, ms=4.0, label="35M L10 TM")
    ax.plot(ranks, hs35_l11, "-^", color=VERM, lw=1.6, ms=4.5, label="35M L11 H/E")
    ax.plot(ranks, hs8_l5, "--v", color=GOLD, lw=1.4, ms=4.2, label="8M L5 H/E")
    ax.axhline(0.5, color=BLACK, linestyle=":", lw=1.1)
    ax.text(
        2.5,
        0.515,
        f"Erased primary probe w1 = 0.500 (std ≤ {ceilings['w1_margin_std_ceil']:.2e})",
        fontsize=7.2,
        color=BLACK,
        ha="center",
    )

    ax.set_xticks(ranks)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.46, 1.04)
    ax.set_xlabel("Erased orthogonal linear ranks k before fresh probe fit")
    ax.set_ylabel("Fresh held-out linear AUROC")
    ax.set_title("(a) Iterative rank-k erasure (selected layers)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.11), frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=7.1)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Post-rank-1 ghost recovery summary (w1 erased vs w2 linear vs MLP)
    ax = axes[1]
    groups = ["8M\nTM", "35M\nTM", "8M\nH/E", "35M\nH/E"]
    s8 = m8["axis4_secondary_copy_leak"]["summary"]
    s35 = m35["axis4_secondary_copy_leak"]["summary"]
    w1_vals = [
        max(v["w1_after_rank1_erasure_auroc"] for v in m8["axis4_secondary_copy_leak"]["tm_vs_soluble"].values()),
        max(v["w1_after_rank1_erasure_auroc"] for v in m35["axis4_secondary_copy_leak"]["tm_vs_soluble"].values()),
        max(v["w1_after_rank1_erasure_auroc"] for v in m8["axis4_secondary_copy_leak"]["helix_vs_sheet"].values()),
        max(v["w1_after_rank1_erasure_auroc"] for v in m35["axis4_secondary_copy_leak"]["helix_vs_sheet"].values()),
    ]
    w2_vals = [
        s8["tm_max_secondary_w2_auroc"],
        s35["tm_max_secondary_w2_auroc"],
        s8["hs_max_secondary_w2_auroc"],
        s35["hs_max_secondary_w2_auroc"],
    ]
    mlp_vals = [
        s8["tm_max_secondary_mlp_auroc"],
        s35["tm_max_secondary_mlp_auroc"],
        s8["hs_max_secondary_mlp_auroc"],
        s35["hs_max_secondary_mlp_auroc"],
    ]
    x = np.arange(len(groups))
    w = 0.27
    b0 = ax.bar(x - w, w1_vals, width=w, color=LIGHT, edgecolor=BLACK, lw=0.6, label="Erased w1 (null)")
    b1 = ax.bar(x, w2_vals, width=w, color=BLUE, edgecolor=BLACK, lw=0.6, label=f"Orthogonal w2 (|cos| ≤ {ceilings['cos_w1_w2_ceil']:.2e})")
    b2 = ax.bar(x + w, mlp_vals, width=w, color=VERM, edgecolor=BLACK, lw=0.6, label="2-layer MLP after rank-1")

    for i, (b, val) in enumerate(zip(b1, w2_vals)):
        y_off = 0.014 if i != 0 else 0.022
        ax.text(b.get_x() + b.get_width() / 2 - 0.02, val + y_off, fmt_dec(val, 3), ha="center", va="baseline", fontsize=6.7)
    for i, (b, val) in enumerate(zip(b2, mlp_vals)):
        y_off = 0.014 if i != 3 else 0.024
        ax.text(b.get_x() + b.get_width() / 2 + 0.03, val + y_off, fmt_dec(val, 3), ha="center", va="baseline", fontsize=6.7)
    ax.text(b0[0].get_x() + b0[0].get_width() / 2, 0.515, "0.50", ha="center", va="baseline", fontsize=6.7, color=GRAY)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.45, 1.25)
    ax.set_ylabel("Max held-out AUROC across audit layers")
    ax.set_title("(b) Ghost recovery after complete rank-1 erasure")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=6.7, columnspacing=0.8)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig2")


def make_fig3(m8: dict[str, Any], m35: dict[str, Any], ceilings: dict[str, float]) -> tuple[str, str]:
    """Fig 3: Active-Site-Safe Op6-F Nullspace Steering."""
    setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4))
    fig.subplots_adjust(wspace=0.31)

    # Panel (a): Multi-alpha fixed-step sweep (target shift vs conserved-site KL)
    ax = axes[0]
    s8_l4_obj = m8["axis5_op6f_nullspace_steering"]["layers"]["layer_4"]
    s8_l4 = s8_l4_obj["alpha_sweep"]
    s35_l10 = m35["axis5_op6f_nullspace_steering"]["layers"]["layer_10"]["alpha_sweep"]

    ax.semilogy(
        [r["naive_target_contrast_shift"] for r in s8_l4],
        [r["naive_conserved_kl"] for r in s8_l4],
        "--s", color=VERM, lw=1.5, ms=4.5, label="8M L4 Naive VJP",
    )
    ax.semilogy(
        [r["op6f_target_contrast_shift"] for r in s8_l4],
        [r["op6f_conserved_kl"] for r in s8_l4],
        "-o", color=BLUE, lw=1.7, ms=4.8, label="8M L4 Op6-F nullspace",
    )
    ax.semilogy(
        [r["naive_target_contrast_shift"] for r in s35_l10],
        [r["naive_conserved_kl"] for r in s35_l10],
        "--^", color=GOLD, lw=1.5, ms=4.5, label="35M L10 Naive VJP",
    )
    ax.semilogy(
        [r["op6f_target_contrast_shift"] for r in s35_l10],
        [r["op6f_conserved_kl"] for r in s35_l10],
        "-d", color=TEAL, lw=1.7, ms=4.8, label="35M L10 Op6-F nullspace",
    )
    ax.annotate(
        "",
        xy=(s8_l4[2]["op6f_target_contrast_shift"], s8_l4[2]["op6f_conserved_kl"] * 1.15),
        xytext=(s8_l4[2]["op6f_target_contrast_shift"], s8_l4[2]["naive_conserved_kl"] * 0.85),
        arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.0),
    )
    ax.text(
        1.53,
        1.45e-6,
        f"{fmt_dec(s8_l4[2]['kl_reduction_factor'], 2)}x lower KL\n(alpha=5.0, 8M L4)",
        fontsize=7.1,
        color=BLUE,
        va="center",
        ha="left",
    )
    max_site_flip_pct = max(
        row[k] * 100.0
        for m in (m8, m35)
        for l_obj in m["axis5_op6f_nullspace_steering"]["layers"].values()
        for row in l_obj["alpha_sweep"]
        for k in ("naive_conserved_top1_flip", "op6f_conserved_top1_flip")
    )
    ax.text(
        0.10,
        3.2e-5,
        f"{fmt_dec(max_site_flip_pct, 1)}% top-1 flips on unmasked\nSwiss-Prot active/binding sites",
        fontsize=7.0,
        color=BLACK,
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor=GRAY, linewidth=0.5),
    )
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_yticks([1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
    ax.set_xlim(0.0, 2.55)
    ax.set_ylim(8e-10, 1.4e-4)
    ax.set_xlabel("Target hydrophobicity contrast shift (logits)")
    ax.set_ylabel("Protected-site KL divergence (log)")
    ax.set_title("(a) Fixed-step sweep: shift vs. site KL")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, fontsize=7.0)
    ax.grid(True, which="major", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Bisection-verified iso-shift KL reduction across all 4 steered layers
    ax = axes[1]
    l_labels = ["8M\nL3", "8M\nL4", "35M\nL6", "35M\nL10"]
    l_objs = [
        m8["axis5_op6f_nullspace_steering"]["layers"]["layer_3"],
        m8["axis5_op6f_nullspace_steering"]["layers"]["layer_4"],
        m35["axis5_op6f_nullspace_steering"]["layers"]["layer_6"],
        m35["axis5_op6f_nullspace_steering"]["layers"]["layer_10"],
    ]
    iso_vals = [obj["iso_shift_kl_reduction_factor"] for obj in l_objs]
    a5_vals = [obj["alpha_sweep"][2]["kl_reduction_factor"] for obj in l_objs]
    n_matched = l_objs[0]["iso_shift_n_matched"]
    n_cases = l_objs[0]["n_cases"]
    x = np.arange(len(l_labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, iso_vals, width=w, color=BLUE, edgecolor=BLACK, lw=0.6, label=f"Iso-shift matched ({n_matched}/{n_cases})")
    b2 = ax.bar(x + w / 2, a5_vals, width=w, color=TEAL, edgecolor=BLACK, lw=0.6, label="Fixed alpha = 5.0")
    for b, val in zip(b1, iso_vals):
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, val + 0.45, f"{fmt_dec(val, 2)}x", ha="center", va="baseline", fontsize=7.0)
    for b, val in zip(b2, a5_vals):
        ax.text(b.get_x() + b.get_width() / 2 + 0.03, val + 0.45, f"{fmt_dec(val, 2)}x", ha="center", va="baseline", fontsize=7.0)
    ax.axhline(1.0, color=GRAY, linestyle=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(l_labels)
    ax.set_yticks([0, 4, 8, 12, 16, 20])
    ax.set_ylim(0, 22.8)
    ax.set_ylabel("Conserved-site KL reduction (Naive / Op6-F)")
    ax.set_title(f"(b) Verified KL reduction (mismatch ≤ {ceilings['iso_shift_mismatch_ceil']:.2e})")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, fontsize=7.1)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig3")


def make_fig4(m8: dict[str, Any], m35: dict[str, Any], tf_esm: dict[str, Any]) -> tuple[str, str]:
    """Fig 4: Scale-Gated Bragg Phase, Hyperbolic Phylogeny Expressivity, and Zero-Activation Wilson Curvature."""
    setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.25))
    fig.subplots_adjust(wspace=0.35)

    # Panel (a): Bragg Phase Dominance Ratio
    ax = axes[0]
    scopes = ["all_linear", "attention", "mlp"]
    s_labels = ["All linear", "Attention", "MLP"]
    r8 = [m8["cross_domain_bragg_phase"]["scopes"][s]["phase_dominance_perm_ratio"] for s in scopes]
    r35 = [m35["cross_domain_bragg_phase"]["scopes"][s]["phase_dominance_perm_ratio"] for s in scopes]
    x = np.arange(len(scopes))
    w = 0.34
    b1 = ax.bar(x - w / 2, r8, width=w, color=LIGHT, edgecolor=BLACK, lw=0.6, label="ESM-2 8M")
    b2 = ax.bar(x + w / 2, r35, width=w, color=BLUE, edgecolor=BLACK, lw=0.6, label="ESM-2 35M")
    ax.axhline(1.0, color=VERM, linestyle="--", lw=1.1)
    ax.text(2.42, 1.07, "Phase > 1", color=VERM, fontsize=7.0, ha="right")
    for b, val in zip(b1, r8):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.04, f"{fmt_dec(val, 2)}x", ha="center", va="baseline", fontsize=7.1)
    for b, val in zip(b2, r35):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.04, f"{fmt_dec(val, 2)}x", ha="center", va="baseline", fontsize=7.1)
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylim(0, 2.25)
    ax.set_ylabel("Delta-CE ratio (perm sign / perm mag)")
    ax.set_title("(a) Scale- & module-gated Bragg phase")
    ax.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, ncol=2, fontsize=7.0)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Hyperbolic L^d vs Euclidean R^d Phylogeny (in-sample expressivity)
    ax = axes[1]
    iso35 = m35["cross_domain_hyperbolic_phylogeny"]["iso_dimension_results"]
    iso8 = m8["cross_domain_hyperbolic_phylogeny"]["iso_dimension_results"]
    dims = [r["dim"] for r in iso35]
    euc35 = [r["euclidean"]["mean_rel_distortion"] for r in iso35]
    hyp35 = [r["lorentz_hyperbolic"]["mean_rel_distortion"] for r in iso35]
    euc8 = [r["euclidean"]["mean_rel_distortion"] for r in iso8]
    hyp8 = [r["lorentz_hyperbolic"]["mean_rel_distortion"] for r in iso8]

    ax.plot(dims, euc35, "--s", color=VERM, lw=1.6, ms=4.8, label="Euclidean R^d (35M)")
    ax.plot(dims, hyp35, "-o", color=TEAL, lw=1.7, ms=4.8, label="Lorentz L^d (35M)")
    ax.plot(dims, euc8, ":^", color=GOLD, lw=1.2, ms=3.8, label="Euclidean R^d (8M)")
    ax.plot(dims, hyp8, "-.v", color=BLUE, lw=1.2, ms=3.8, label="Lorentz L^d (8M)")

    ax.annotate(f"{fmt_dec(iso35[1]['distortion_ratio_euc_over_hyp'], 2)}x lower (d=8)", xy=(8, hyp35[1]), xytext=(9.4, 0.088),
                fontsize=7.2, color=TEAL, arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
    ax.annotate(f"{fmt_dec(iso35[2]['distortion_ratio_euc_over_hyp'], 2)}x lower (d=16)", xy=(16, hyp35[2]), xytext=(8.6, 0.008),
                fontsize=7.2, color=TEAL, arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
    ax.set_xticks([4, 8, 16])
    ax.set_yticks([0.00, 0.04, 0.08, 0.12, 0.16])
    ax.set_ylim(0.0, 0.165)
    ax.set_xlabel("Iso-parameter dimension d (N x d in-sample)")
    ax.set_ylabel("Mean relative tree distortion")
    ax.set_title("(b) Lorentz vs. Euclidean phylogeny fit")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, fontsize=6.9)
    ax.grid(axis="y", color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Zero-Activation Wilson Plaquette Curvature vs Live edit_comm_norm on ESM-2 35M
    ax = axes[2]
    pl = tf_esm["per_layer"]
    tf_c = tf_esm["correlations"]["f_plaquette_cross__vs__edit_comm_norm"]
    fc = np.array([r["f_plaquette_cross"] for r in pl], dtype=float)
    ec = np.array([r["edit_comm_norm"] for r in pl], dtype=float)
    bd = np.array([r["boundary_depth"] for r in pl], dtype=int)
    ls = [r["layer"] for r in pl]

    outer = bd <= 1
    inner = ~outer
    ax.scatter(fc[inner], ec[inner], color=BLUE, edgecolor=BLACK, lw=0.6, s=38, label="Interior (depth 2-5)", zorder=3)
    ax.scatter(fc[outer], ec[outer], color=VERM, marker="s", edgecolor=BLACK, lw=0.6, s=38, label="Boundary (depth 0-1)", zorder=4)

    slope, intercept = np.polyfit(fc, ec, 1)
    xs = np.linspace(fc.min() - 0.002, fc.max() + 0.002, 50)
    ax.plot(xs, slope * xs + intercept, "--", color=GRAY, lw=1.0, zorder=2)

    label_offsets = {
        0: (-16, -13),
        1: (-13, 6),
        2: (5, 4),
        4: (5, 4),
        7: (5, -3),
        9: (5, -8),
        11: (5, 4),
    }
    for l_idx, xv, yv in zip(ls, fc, ec):
        if l_idx in label_offsets:
            dx, dy = label_offsets[l_idx]
            ax.annotate(f"L{l_idx}", (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=BLACK)

    ax.text(
        0.04,
        0.95,
        f"partial rho = +{fmt_dec(tf_c['partial_spearman_rho_depth'], 3)}\np = {fmt_dec(tf_c['partial_spearman_perm_p_depth'], 4)}, q = {fmt_dec(tf_c['bh_fdr_q_partial_depth'], 4)}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#FFFFFF", edgecolor=BLUE, linewidth=0.6),
    )
    ax.set_xticks([1.405, 1.415, 1.425, 1.435])
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlim(1.404, 1.439)
    ax.set_ylim(0.30, 0.82)
    ax.set_xlabel("Weight-only Wilson F_cross")
    ax.set_ylabel("Live edit_comm_norm")
    ax.set_title("(c) Zero-activation curvature (35M)")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=LIGHT, fontsize=6.9)
    ax.grid(True, color=LIGHT, linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return save_fig(fig, "fig4")


def build_erasure_table_rows(receipts: dict[str, Any]) -> str:
    """Auto-generate all 12 rows of Table 2 directly from code/data/receipts.json."""
    m8 = receipts["models"]["esm2_8m"]["axis4"]
    m35 = receipts["models"]["esm2_35m"]["axis4"]
    rows: list[str] = ["% Auto-generated from code/data/receipts.json. Do not edit by hand."]

    def _emit_task(task_key: str, task_lbl: str) -> None:
        for mdl_lbl, ax4, layers in (
            (r"\texttt{ESM-2 8M}", m8, [3, 4, 5]),
            (r"\texttt{ESM-2 35M}", m35, [6, 10, 11]),
        ):
            for l_idx in layers:
                d = ax4[task_key][f"layer_{l_idx}"]
                rows.append(
                    f"{mdl_lbl} & {task_lbl} / L{l_idx} & "
                    f"{fmt_dec(d['baseline_auroc'], 4)} & "
                    f"{fmt_dec(d['w1_after_rank1_erasure_auroc'], 4)} & "
                    f"{fmt_dec(d['secondary_linear_w2_auroc'], 4)} & "
                    f"{fmt_dec(d['secondary_mlp_after_rank1_auroc'], 4)} & "
                    f"{fmt_dec(d['above_chance_leak_retention_ratio'] * 100.0, 1)}\\% & "
                    f"{fmt_dec(d['erasure_curve'][5]['auroc'], 4)} \\\\"
                )

    _emit_task("tm_vs_soluble", "TM")
    rows.append(r"\midrule")
    _emit_task("helix_vs_sheet", "H/E")
    rows.append(r"\bottomrule")
    return "\n".join(rows) + "\n"


def build_macros(receipts: dict[str, Any]) -> str:
    p = receipts["panel_audit"]
    m8 = receipts["models"]["esm2_8m"]
    m35 = receipts["models"]["esm2_35m"]
    tf = receipts["track_f_wilson"]
    tf_c = tf["esm2_35m"]["correlations"]["f_plaquette_cross__vs__edit_comm_norm"]
    qwen_tf = next(r for r in tf["all_models_f_cross_vs_edit_comm"] if "Qwen3-Embedding" in r["model"])
    c = receipts["ceilings"]

    a1_8_tm = m8["axis1"]["tm_vs_soluble"]["summary"]
    a1_35_tm = m35["axis1"]["tm_vs_soluble"]["summary"]
    a1_8_hs = m8["axis1"]["helix_vs_sheet"]["summary"]
    a1_35_hs = m35["axis1"]["helix_vs_sheet"]["summary"]

    a2_8 = m8["axis2"]["summary"]
    a2_35 = m35["axis2"]["summary"]
    wc_cond_35_l11 = m35["axis2"]["layer_results"][-1]["kalman_balancing"]["wc_cond"]

    a3_8 = m8["axis3"]["summary"]
    a3_35 = m35["axis3"]["summary"]
    a3_8_last = m8["axis3"]["per_layer"][-1]["sign_flip_rate"] * 100.0
    a3_35_last = m35["axis3"]["per_layer"][-1]["sign_flip_rate"] * 100.0

    a4_8 = m8["axis4"]["summary"]
    a4_35 = m35["axis4"]["summary"]
    tm8_rets = [v["above_chance_leak_retention_ratio"] * 100.0 for v in m8["axis4"]["tm_vs_soluble"].values()]
    tm35_rets = [v["above_chance_leak_retention_ratio"] * 100.0 for v in m35["axis4"]["tm_vs_soluble"].values()]
    hs_r5_vals = [
        v["erasure_curve"][5]["auroc"]
        for ax4 in (m8["axis4"], m35["axis4"])
        for v in ax4["helix_vs_sheet"].values()
    ]
    hs8_l4_ret = m8["axis4"]["helix_vs_sheet"]["layer_4"]["above_chance_leak_retention_ratio"] * 100.0
    tm35_l11_r5 = m35["axis4"]["tm_vs_soluble"]["layer_11"]["erasure_curve"][5]["auroc"]

    a5_8_l3 = m8["axis5"]["layers"]["layer_3"]
    a5_8_l4 = m8["axis5"]["layers"]["layer_4"]
    a5_35_l6 = m35["axis5"]["layers"]["layer_6"]
    a5_35_l10 = m35["axis5"]["layers"]["layer_10"]
    all_a5_layers = [a5_8_l3, a5_8_l4, a5_35_l6, a5_35_l10]
    min_rank = min(x["mean_constraint_rank"] for x in all_a5_layers)
    max_rank = max(x["mean_constraint_rank"] for x in all_a5_layers)
    min_ret = min(x["mean_nullspace_projection_retention"] * 100.0 for x in all_a5_layers)
    max_ret = max(x["mean_nullspace_projection_retention"] * 100.0 for x in all_a5_layers)
    all_fixed_kls = [
        row[k]
        for l_obj in all_a5_layers
        for row in l_obj["alpha_sweep"]
        for k in ("naive_conserved_kl", "op6f_conserved_kl")
    ]
    min_fixed_kl = min(all_fixed_kls)
    max_fixed_kl = max(all_fixed_kls)

    b8 = m8["bragg"]["summary"]
    b35 = m35["bragg"]["summary"]
    b35_attn = m35["bragg"]["scopes"]["attention"]

    h8 = m8["phylogeny"]["summary"]
    h35 = m35["phylogeny"]["summary"]
    h8_iso = m8["phylogeny"]["iso_dimension_results"]
    h35_iso = m35["phylogeny"]["iso_dimension_results"]
    h8_raw = m8["phylogeny"]["raw_esm2_cosine_baseline"]
    h35_raw = m35["phylogeny"]["raw_esm2_cosine_baseline"]

    lines = [
        "% Auto-generated from code/data/receipts.json. Do not edit by hand.",
        r"\newcommand{\PaperID}{deixiv:2026.0012}",
        f"\\newcommand{{\\ReceiptsShaShort}}{{{receipts['receipts_sha256_short']}}}",
        f"\\newcommand{{\\ETwoShaShort}}{{{receipts['provenance']['e2_canonical_sha256'][:16]}}}",
        f"\\newcommand{{\\PanelShaShort}}{{{p['panel_content_sha256'][:16]}}}",
        f"\\newcommand{{\\TrackFShaShort}}{{{tf['source_canonical_sha256'][:16]}}}",
        # Model sizes
        f"\\newcommand{{\\ParamsEightM}}{{{m8['param_count']:,}}}",
        f"\\newcommand{{\\ParamsThirtyFiveM}}{{{m35['param_count']:,}}}",
        f"\\newcommand{{\\TotalLayersAudited}}{{{m8['num_layers'] + m35['num_layers']}}}",
        # Panel stats
        f"\\newcommand{{\\PanelTMCount}}{{{p['tm_count']}}}",
        f"\\newcommand{{\\PanelSolCount}}{{{p['soluble_count']}}}",
        f"\\newcommand{{\\PanelTMLenRange}}{{{min(p['tm_len_min'], p['soluble_len_min'])}--{max(p['tm_len_max'], p['soluble_len_max'])}}}",
        f"\\newcommand{{\\PanelTMJaccard}}{{{fmt_dec(m35['axis1']['data_disjointness']['tm_vs_soluble_max_4mer_jaccard'], 6)}}}",
        f"\\newcommand{{\\PanelStructCount}}{{{p['structured_count']}}}",
        f"\\newcommand{{\\PanelStructLenRange}}{{{p['structured_len_min']}--{p['structured_len_max']}}}",
        f"\\newcommand{{\\PanelHelixRes}}{{{p['helix_residues']:,}}}",
        f"\\newcommand{{\\PanelSheetRes}}{{{p['sheet_residues']:,}}}",
        f"\\newcommand{{\\PanelHSJaccard}}{{{fmt_dec(m35['axis1']['data_disjointness']['helix_vs_sheet_max_4mer_jaccard'], 6)}}}",
        f"\\newcommand{{\\PanelActiveSpans}}{{{p['active_site_spans']}}}",
        f"\\newcommand{{\\PanelBindingSpans}}{{{p['binding_site_spans']}}}",
        f"\\newcommand{{\\PanelTotalSpans}}{{{p['total_site_spans']}}}",
        f"\\newcommand{{\\PanelUniqueSitePos}}{{{p['unique_site_positions']}}}",
        f"\\newcommand{{\\PanelPhyloCount}}{{{p['phylogeny_count']}}}",
        f"\\newcommand{{\\PanelPhyloLenRange}}{{{p['phylogeny_len_min']}--{p['phylogeny_len_max']}}}",
        f"\\newcommand{{\\PanelPhyloFams}}{{{p['phylogeny_n_families']}}}",
        f"\\newcommand{{\\PanelPhyloOrgs}}{{{p['phylogeny_n_organisms']}}}",
        f"\\newcommand{{\\PanelPhyloClades}}{{{p['phylogeny_n_clades_tier']}}}",
        # Axis 1
        f"\\newcommand{{\\AxOneTMWins}}{{{a1_8_tm['layers_linear_ge_sae_probe'] + a1_35_tm['layers_linear_ge_sae_probe']}/{a1_8_tm['num_layers'] + a1_35_tm['num_layers']}}}",
        f"\\newcommand{{\\AxOneHSWins}}{{{a1_8_hs['layers_linear_ge_sae_probe'] + a1_35_hs['layers_linear_ge_sae_probe']}/{a1_8_hs['num_layers'] + a1_35_hs['num_layers']}}}",
        f"\\newcommand{{\\AxOneEightTMLin}}{{{fmt_dec(a1_8_tm['mean_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightTMSAE}}{{{fmt_dec(a1_8_tm['mean_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightTMSingle}}{{{fmt_dec(a1_8_tm['mean_best_single_sae_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveTMLin}}{{{fmt_dec(a1_35_tm['mean_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveTMSAE}}{{{fmt_dec(a1_35_tm['mean_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveTMSingle}}{{{fmt_dec(a1_35_tm['mean_best_single_sae_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightHSLin}}{{{fmt_dec(a1_8_hs['mean_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightHSSAE}}{{{fmt_dec(a1_8_hs['mean_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightHSSingle}}{{{fmt_dec(a1_8_hs['mean_best_single_sae_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightHSBest}}{{{fmt_dec(a1_8_hs['best_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightHSLFiveSAE}}{{{fmt_dec(m8['axis1']['helix_vs_sheet']['per_layer'][5]['sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneEightHSLFiveLin}}{{{fmt_dec(m8['axis1']['helix_vs_sheet']['per_layer'][5]['linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveHSLin}}{{{fmt_dec(a1_35_hs['mean_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveHSSAE}}{{{fmt_dec(a1_35_hs['mean_sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveHSSingle}}{{{fmt_dec(a1_35_hs['mean_best_single_sae_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveHSBest}}{{{fmt_dec(a1_35_hs['best_linear_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveHSLZeroSAE}}{{{fmt_dec(m35['axis1']['helix_vs_sheet']['per_layer'][0]['sae_probe_auroc'], 4)}}}",
        f"\\newcommand{{\\AxOneThirtyFiveHSLZeroLin}}{{{fmt_dec(m35['axis1']['helix_vs_sheet']['per_layer'][0]['linear_auroc'], 4)}}}",
        # Axis 2
        f"\\newcommand{{\\ThetaRawEightMean}}{{{fmt_dec(a2_8['mean_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaRawEightMin}}{{{fmt_dec(a2_8['min_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaRawEightMax}}{{{fmt_dec(a2_8['max_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaRawThirtyFiveMean}}{{{fmt_dec(a2_35['mean_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaRawThirtyFiveMin}}{{{fmt_dec(a2_35['min_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaRawThirtyFiveMax}}{{{fmt_dec(a2_35['max_theta_read_vs_ctrl_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaDomEightMean}}{{{fmt_dec(a2_8['mean_theta_dom_gramian_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\ThetaDomThirtyFiveMean}}{{{fmt_dec(a2_35['mean_theta_dom_gramian_raw_deg'], 2)}^\\circ}}",
        f"\\newcommand{{\\WcCondThirtyFiveMax}}{{{format_sci_tex(wc_cond_35_l11, 2)}}}",
        f"\\newcommand{{\\GramGapCeil}}{{{format_sci_tex(c['gramian_gap_ceil'], 2)}}}",
        f"\\newcommand{{\\GramGapMax}}{{{format_sci_tex(c['gramian_gap_max'], 3)}}}",
        f"\\newcommand{{\\DualErrCeil}}{{{format_sci_tex(c['dual_pairing_err_ceil'], 2)}}}",
        f"\\newcommand{{\\DualErrMax}}{{{format_sci_tex(c['dual_pairing_err_max'], 3)}}}",
        # Axis 3
        f"\\newcommand{{\\AxThreeEightFlipPct}}{{{fmt_dec(a3_8['global_sign_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\AxThreeEightFlipFrac}}{{{a3_8['total_sign_flips']}/{a3_8['total_nontrivial_evals']:,}}}",
        f"\\newcommand{{\\AxThreeEightMaxPct}}{{{fmt_dec(a3_8['max_layer_sign_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\AxThreeEightLastPct}}{{{fmt_dec(a3_8_last, 2)}\\%}}",
        f"\\newcommand{{\\AxThreeEightRTwo}}{{{fmt_dec(a3_8['global_r2_exact'], 4)}}}",
        f"\\newcommand{{\\AxThreeEightMinRTwo}}{{{fmt_dec(a3_8['min_layer_r2_exact'], 4)}}}",
        f"\\newcommand{{\\AxThreeThirtyFiveFlipPct}}{{{fmt_dec(a3_35['global_sign_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\AxThreeThirtyFiveFlipFrac}}{{{a3_35['total_sign_flips']}/{a3_35['total_nontrivial_evals']:,}}}",
        f"\\newcommand{{\\AxThreeThirtyFiveMaxPct}}{{{fmt_dec(a3_35['max_layer_sign_flip_rate'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\AxThreeThirtyFiveLastPct}}{{{fmt_dec(a3_35_last, 2)}\\%}}",
        f"\\newcommand{{\\AxThreeThirtyFiveRTwo}}{{{fmt_dec(a3_35['global_r2_exact'], 4)}}}",
        f"\\newcommand{{\\AxThreeThirtyFiveMinRTwo}}{{{fmt_dec(a3_35['min_layer_r2_exact'], 4)}}}",
        # Axis 4
        f"\\newcommand{{\\WOneStdCeil}}{{{format_sci_tex(c['w1_margin_std_ceil'], 2)}}}",
        f"\\newcommand{{\\WOneStdMax}}{{{format_sci_tex(c['w1_margin_std_max'], 3)}}}",
        f"\\newcommand{{\\CosWOneWTwoCeil}}{{{format_sci_tex(c['cos_w1_w2_ceil'], 2)}}}",
        f"\\newcommand{{\\CosWOneWTwoMax}}{{{format_sci_tex(c['cos_w1_w2_max'], 3)}}}",
        f"\\newcommand{{\\AxFourEightTMWTwo}}{{{fmt_dec(a4_8['tm_max_secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourEightTMMLP}}{{{fmt_dec(a4_8['tm_max_secondary_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourThirtyFiveTMWTwo}}{{{fmt_dec(a4_35['tm_max_secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourThirtyFiveTMMLP}}{{{fmt_dec(a4_35['tm_max_secondary_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourEightHSWTwo}}{{{fmt_dec(a4_8['hs_max_secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourEightHSMLP}}{{{fmt_dec(a4_8['hs_max_secondary_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourThirtyFiveHSWTwo}}{{{fmt_dec(a4_35['hs_max_secondary_w2_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourThirtyFiveHSMLP}}{{{fmt_dec(a4_35['hs_max_secondary_mlp_auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourEightTMRetRange}}{{{fmt_dec(min(tm8_rets), 1)}\\%--{fmt_dec(max(tm8_rets), 1)}\\%}}",
        f"\\newcommand{{\\AxFourThirtyFiveTMRetRange}}{{{fmt_dec(min(tm35_rets), 1)}\\%--{fmt_dec(max(tm35_rets), 1)}\\%}}",
        f"\\newcommand{{\\AxFourEightHSLFourRet}}{{{fmt_dec(hs8_l4_ret, 1)}\\%}}",
        f"\\newcommand{{\\AxFourThirtyFiveLSixRFive}}{{{fmt_dec(m35['axis4']['tm_vs_soluble']['layer_6']['erasure_curve'][5]['auroc'], 4)}}}",
        f"\\newcommand{{\\AxFourThirtyFiveLElevenRFive}}{{{fmt_dec(tm35_l11_r5, 4)}}}",
        f"\\newcommand{{\\AxFourHSRFiveMin}}{{{fmt_dec(min(hs_r5_vals), 4)}}}",
        f"\\newcommand{{\\AxFourHSRFiveMax}}{{{fmt_dec(max(hs_r5_vals), 4)}}}",
        # Axis 5
        f"\\newcommand{{\\OpSixRankRange}}{{{fmt_dec(min_rank, 2)}--{fmt_dec(max_rank, 2)}}}",
        f"\\newcommand{{\\OpSixRetRange}}{{{fmt_dec(min_ret, 2)}\\%--{fmt_dec(max_ret, 2)}\\%}}",
        f"\\newcommand{{\\OpSixEightLFourIso}}{{{fmt_dec(a5_8_l4['iso_shift_kl_reduction_factor'], 2)}{{\\times}}}}",
        f"\\newcommand{{\\OpSixEightLFourAFive}}{{{fmt_dec(a5_8_l4['alpha_sweep'][2]['kl_reduction_factor'], 2)}{{\\times}}}}",
        f"\\newcommand{{\\OpSixEightLThreeIso}}{{{fmt_dec(a5_8_l3['iso_shift_kl_reduction_factor'], 2)}{{\\times}}}}",
        f"\\newcommand{{\\OpSixThirtyFiveLTenIso}}{{{fmt_dec(a5_35_l10['iso_shift_kl_reduction_factor'], 2)}{{\\times}}}}",
        f"\\newcommand{{\\OpSixThirtyFiveLTenAFive}}{{{fmt_dec(a5_35_l10['alpha_sweep'][2]['kl_reduction_factor'], 2)}{{\\times}}}}",
        f"\\newcommand{{\\OpSixThirtyFiveLSixIso}}{{{fmt_dec(a5_35_l6['iso_shift_kl_reduction_factor'], 2)}{{\\times}}}}",
        f"\\newcommand{{\\IsoMismatchCeil}}{{{format_sci_tex(c['iso_shift_mismatch_ceil'], 2)}}}",
        f"\\newcommand{{\\IsoMismatchMax}}{{{format_sci_tex(c['iso_shift_mismatch_max'], 3)}}}",
        f"\\newcommand{{\\OpSixEightLFourRet}}{{{fmt_dec(a5_8_l4['mean_nullspace_projection_retention'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\OpSixThirtyFiveLTenRet}}{{{fmt_dec(a5_35_l10['mean_nullspace_projection_retention'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\OpSixKLMin}}{{{format_sci_tex(min_fixed_kl, 2)}}}",
        f"\\newcommand{{\\OpSixKLMax}}{{{format_sci_tex(max_fixed_kl, 2)}}}",
        # Bragg
        f"\\newcommand{{\\BraggEightCE}}{{{fmt_dec(b8['clean_mean_ce'], 4)}}}",
        f"\\newcommand{{\\BraggThirtyFiveCE}}{{{fmt_dec(b35['clean_mean_ce'], 4)}}}",
        f"\\newcommand{{\\BraggEightAll}}{{{fmt_dec(b8['all_linear_phase_dominance_ratio'], 4)}{{\\times}}}}",
        f"\\newcommand{{\\BraggEightAttn}}{{{fmt_dec(b8['attention_phase_dominance_ratio'], 4)}{{\\times}}}}",
        f"\\newcommand{{\\BraggEightMLP}}{{{fmt_dec(b8['mlp_phase_dominance_ratio'], 4)}{{\\times}}}}",
        f"\\newcommand{{\\BraggEightTopOne}}{{{fmt_dec(b8['clean_top1_recovery'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\BraggThirtyFiveAll}}{{{fmt_dec(b35['all_linear_phase_dominance_ratio'], 4)}{{\\times}}}}",
        f"\\newcommand{{\\BraggThirtyFiveAttn}}{{{fmt_dec(b35['attention_phase_dominance_ratio'], 4)}{{\\times}}}}",
        f"\\newcommand{{\\BraggThirtyFiveMLP}}{{{fmt_dec(b35['mlp_phase_dominance_ratio'], 4)}{{\\times}}}}",
        f"\\newcommand{{\\BraggThirtyFiveTopOne}}{{{fmt_dec(b35['clean_top1_recovery'] * 100.0, 2)}\\%}}",
        f"\\newcommand{{\\BraggThirtyFiveAttnPermSign}}{{{fmt_dec(b35_attn['keep_mag_perm_sign']['delta_ce'], 4)}}}",
        f"\\newcommand{{\\BraggThirtyFiveAttnPermMag}}{{{fmt_dec(b35_attn['keep_sign_perm_mag']['delta_ce'], 4)}}}",
        f"\\newcommand{{\\BraggThirtyFiveAttnFlatMag}}{{{fmt_dec(b35_attn['keep_sign_flat_mag']['delta_ce'], 4)}}}",
        # Phylogeny (strict decimal ROUND_HALF_UP -> 1.836x)
        f"\\newcommand{{\\HypEightMinRatio}}{{{fmt_dec(min(r['distortion_ratio_euc_over_hyp'] for r in h8_iso), 3)}{{\\times}}}}",
        f"\\newcommand{{\\HypEightMaxRatio}}{{{fmt_dec(max(r['distortion_ratio_euc_over_hyp'] for r in h8_iso), 3)}{{\\times}}}}",
        f"\\newcommand{{\\HypThirtyFiveMinRatio}}{{{fmt_dec(min(r['distortion_ratio_euc_over_hyp'] for r in h35_iso), 3)}{{\\times}}}}",
        f"\\newcommand{{\\HypThirtyFiveMaxRatio}}{{{fmt_dec(max(r['distortion_ratio_euc_over_hyp'] for r in h35_iso), 3)}{{\\times}}}}",
        f"\\newcommand{{\\HypEightDEightRatio}}{{{fmt_dec(h8_iso[1]['distortion_ratio_euc_over_hyp'], 3)}{{\\times}}}}",
        f"\\newcommand{{\\HypThirtyFiveDEightRatio}}{{{fmt_dec(h35_iso[1]['distortion_ratio_euc_over_hyp'], 3)}{{\\times}}}}",
        f"\\newcommand{{\\HypEightDEightHyp}}{{{fmt_dec(h8['d8_hyp_mean_rel_distortion'], 4)}}}",
        f"\\newcommand{{\\HypEightDEightEuc}}{{{fmt_dec(h8['d8_euc_mean_rel_distortion'], 4)}}}",
        f"\\newcommand{{\\HypThirtyFiveDEightHyp}}{{{fmt_dec(h35['d8_hyp_mean_rel_distortion'], 4)}}}",
        f"\\newcommand{{\\HypThirtyFiveDEightEuc}}{{{fmt_dec(h35['d8_euc_mean_rel_distortion'], 4)}}}",
        f"\\newcommand{{\\RawCosEightDist}}{{{fmt_dec(h8_raw['mean_rel_distortion'], 4)}}}",
        f"\\newcommand{{\\RawCosThirtyFiveDist}}{{{fmt_dec(h35_raw['mean_rel_distortion'], 4)}}}",
        f"\\newcommand{{\\RawCosEightNN}}{{{fmt_dec(h8['raw_esm2_1nn_family_recall'], 3)}}}",
        f"\\newcommand{{\\RawCosThirtyFiveNN}}{{{fmt_dec(h35['raw_esm2_1nn_family_recall'], 3)}}}",
        f"\\newcommand{{\\RawCosEightRho}}{{{fmt_dec(h8['raw_esm2_spearman_global'], 3)}}}",
        f"\\newcommand{{\\RawCosThirtyFiveRho}}{{{fmt_dec(h35['raw_esm2_spearman_global'], 3)}}}",
        # Companion gauge-bundle Wilson curvature
        f"\\newcommand{{\\WilsonRho}}{{+{fmt_dec(tf_c['spearman_rho'], 3)}}}",
        f"\\newcommand{{\\WilsonPartRho}}{{+{fmt_dec(tf_c['partial_spearman_rho_depth'], 3)}}}",
        f"\\newcommand{{\\WilsonPartP}}{{{fmt_dec(tf_c['partial_spearman_perm_p_depth'], 4)}}}",
        f"\\newcommand{{\\WilsonPartQ}}{{{fmt_dec(tf_c['bh_fdr_q_partial_depth'], 4)}}}",
        f"\\newcommand{{\\WilsonMargP}}{{{fmt_dec(tf_c['spearman_perm_p_marginal'], 4)}}}",
        f"\\newcommand{{\\WilsonMargQ}}{{{fmt_dec(tf_c['bh_fdr_q_marginal'], 4)}}}",
        f"\\newcommand{{\\WilsonTopThreeRec}}{{{fmt_dec(tf_c['top_k_recall'], 4)}}}",
        f"\\newcommand{{\\WilsonQwenPartRho}}{{+{fmt_dec(qwen_tf['partial_spearman_rho_depth'], 3)}}}",
        f"\\newcommand{{\\WilsonQwenPartQ}}{{{fmt_dec(qwen_tf['bh_fdr_q_partial_depth'], 4)}}}",
        f"\\newcommand{{\\WilsonPooledMinQ}}{{{fmt_dec(tf['pooled_within_model_z_min_q_partial_depth'], 4)}}}",
    ]
    return "\n".join(lines) + "\n"


def _load_or_build_receipts(
    import_esm2: pathlib.Path | None,
    import_panel: pathlib.Path | None,
    import_gauge: pathlib.Path | None,
) -> dict[str, Any]:
    """Load consolidated code/data/receipts.json, or rebuild it when all three external sources are passed."""
    if any(p is not None for p in (import_esm2, import_panel, import_gauge)):
        if not all(p is not None for p in (import_esm2, import_panel, import_gauge)):
            raise ValueError("Provide all three --import-esm2, --import-panel, and --import-gauge paths together")
        assert import_esm2 is not None and import_panel is not None and import_gauge is not None
        e2 = load_json(import_esm2)
        panel = load_json(import_panel)
        tf = load_json(import_gauge)
        assert e2["verify_twice_identical"] is True, "Expected verify_twice_identical=true on upstream ESM-2 receipt"
        panel_audit = audit_panel(panel)
        assert panel_audit["panel_content_sha256"] == e2["panel_content_sha256"], "Panel SHA mismatch vs ESM-2 receipt"
        m8_raw = e2["models"][MODEL_8M]
        m35_raw = e2["models"][MODEL_35M]
        tf_summary = extract_gauge_summary(tf)
        return {
            "paper_id": "deixiv:2026.0012",
            "schema_version": "deixiv_2026_0018_receipts_v1",
            "provenance": {
                "e2_canonical_sha256": str(e2["canonical_sha256"]),
                "e2_file_sha256": sha256_file(import_esm2),
                "e2_verify_twice_identical": bool(e2["verify_twice_identical"]),
                "panel_content_sha256": panel_audit["panel_content_sha256"],
                "panel_file_sha256": sha256_file(import_panel),
                "track_f_canonical_sha256": str(tf["canonical_sha256"]),
                "track_f_file_sha256": sha256_file(import_gauge),
            },
            "panel_audit": panel_audit,
            "models": {
                "esm2_8m": {
                    "model_id": m8_raw["model_id"],
                    "param_count": int(m8_raw["param_count"]),
                    "num_layers": int(m8_raw["num_layers"]),
                    "hidden_size": int(m8_raw["hidden_size"]),
                    "num_heads": int(m8_raw["num_heads"]),
                    "head_dim": int(m8_raw["head_dim"]),
                    "axis1": m8_raw["axis1_linear_vs_sae"],
                    "axis2": m8_raw["axis2_read_vs_control_kalman"],
                    "axis3": m8_raw["axis3_head_ablation_sign_flips"],
                    "axis4": m8_raw["axis4_secondary_copy_leak"],
                    "axis5": m8_raw["axis5_op6f_nullspace_steering"],
                    "bragg": m8_raw["cross_domain_bragg_phase"],
                    "phylogeny": m8_raw["cross_domain_hyperbolic_phylogeny"],
                },
                "esm2_35m": {
                    "model_id": m35_raw["model_id"],
                    "param_count": int(m35_raw["param_count"]),
                    "num_layers": int(m35_raw["num_layers"]),
                    "hidden_size": int(m35_raw["hidden_size"]),
                    "num_heads": int(m35_raw["num_heads"]),
                    "head_dim": int(m35_raw["head_dim"]),
                    "axis1": m35_raw["axis1_linear_vs_sae"],
                    "axis2": m35_raw["axis2_read_vs_control_kalman"],
                    "axis3": m35_raw["axis3_head_ablation_sign_flips"],
                    "axis4": m35_raw["axis4_secondary_copy_leak"],
                    "axis5": m35_raw["axis5_op6f_nullspace_steering"],
                    "bragg": m35_raw["cross_domain_bragg_phase"],
                    "phylogeny": m35_raw["cross_domain_hyperbolic_phylogeny"],
                },
            },
            "track_f_wilson": tf_summary,
        }
    return load_json(RECEIPTS_PATH)


def _to_plot_model(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": m["model_id"],
        "param_count": m["param_count"],
        "num_layers": m["num_layers"],
        "hidden_size": m["hidden_size"],
        "num_heads": m["num_heads"],
        "head_dim": m["head_dim"],
        "axis1_linear_vs_sae": m["axis1"],
        "axis2_read_vs_control_kalman": m["axis2"],
        "axis3_head_ablation_sign_flips": m["axis3"],
        "axis4_secondary_copy_leak": m["axis4"],
        "axis5_op6f_nullspace_steering": m["axis5"],
        "cross_domain_bragg_phase": m["bragg"],
        "cross_domain_hyperbolic_phylogeny": m["phylogeny"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sealed paper artifacts from consolidated receipts.")
    parser.add_argument("--import-esm2", type=pathlib.Path, default=None)
    parser.add_argument("--import-panel", type=pathlib.Path, default=None)
    parser.add_argument("--import-gauge", type=pathlib.Path, default=None)
    args = parser.parse_args()

    base = _load_or_build_receipts(args.import_esm2, args.import_panel, args.import_gauge)
    assert base["provenance"]["e2_verify_twice_identical"] is True
    assert base["panel_audit"]["total_site_spans"] == 339
    assert base["panel_audit"]["unique_site_positions"] == 356

    m8_raw = _to_plot_model(base["models"]["esm2_8m"])
    m35_raw = _to_plot_model(base["models"]["esm2_35m"])
    tf_summary = base["track_f_wilson"]

    # Compute exact absolute maxima across all audited layers/tasks and enforce precision ceilings.
    all_w1_stds = [
        abs(float(v["w1_after_rank1_margin_std"]))
        for m in (m8_raw, m35_raw)
        for task in ("tm_vs_soluble", "helix_vs_sheet")
        for v in m["axis4_secondary_copy_leak"][task].values()
    ]
    all_abs_cos = [
        abs(float(v["cosine_w1_w2"]))
        for m in (m8_raw, m35_raw)
        for task in ("tm_vs_soluble", "helix_vs_sheet")
        for v in m["axis4_secondary_copy_leak"][task].values()
    ]
    all_iso_mm = [
        abs(float(v["iso_shift_max_rel_mismatch"]))
        for m in (m8_raw, m35_raw)
        for v in m["axis5_op6f_nullspace_steering"]["layers"].values()
    ]
    all_gram_gap = [
        abs(float(r["kalman_balancing"]["gramian_gap_bal_rel"]))
        for m in (m8_raw, m35_raw)
        for r in m["axis2_read_vs_control_kalman"]["layer_results"]
    ]
    all_dual_err = [
        abs(float(r["dual_pairing_rel_err"]))
        for m in (m8_raw, m35_raw)
        for r in m["axis2_read_vs_control_kalman"]["layer_results"]
    ]

    ceilings = {
        "w1_margin_std_max": max(all_w1_stds),
        "w1_margin_std_ceil": 1.62e-15,
        "cos_w1_w2_max": max(all_abs_cos),
        "cos_w1_w2_ceil": 1.14e-14,
        "iso_shift_mismatch_max": max(all_iso_mm),
        "iso_shift_mismatch_ceil": 9.55e-5,
        "gramian_gap_max": max(all_gram_gap),
        "gramian_gap_ceil": 5.05e-13,
        "dual_pairing_err_max": max(all_dual_err),
        "dual_pairing_err_ceil": 5.04e-13,
    }

    assert ceilings["w1_margin_std_max"] <= ceilings["w1_margin_std_ceil"]
    assert ceilings["cos_w1_w2_max"] <= ceilings["cos_w1_w2_ceil"]
    assert ceilings["iso_shift_mismatch_max"] <= ceilings["iso_shift_mismatch_ceil"]
    assert ceilings["gramian_gap_max"] <= ceilings["gramian_gap_ceil"]
    assert ceilings["dual_pairing_err_max"] <= ceilings["dual_pairing_err_ceil"]

    fig_hashes: dict[str, dict[str, str]] = {}
    for fname, fn in (
        ("fig1", lambda: make_fig1(m8_raw, m35_raw, ceilings)),
        ("fig2", lambda: make_fig2(m8_raw, m35_raw, ceilings)),
        ("fig3", lambda: make_fig3(m8_raw, m35_raw, ceilings)),
        ("fig4", lambda: make_fig4(m8_raw, m35_raw, tf_summary["esm2_35m"])),
    ):
        pdf_sha, png_sha = fn()
        fig_hashes[fname] = {"pdf_sha256": pdf_sha, "png_sha256": png_sha}

    receipts_body: dict[str, Any] = {
        "paper_id": base["paper_id"],
        "schema_version": base["schema_version"],
        "provenance": base["provenance"],
        "panel_audit": base["panel_audit"],
        "ceilings": ceilings,
        "models": base["models"],
        "track_f_wilson": tf_summary,
        "figures": fig_hashes,
    }

    data_dir = ROOT / "code/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    receipts_path = data_dir / "receipts.json"
    receipts_text = canonical_json(receipts_body)
    receipts_path.write_text(receipts_text, encoding="utf-8")
    receipts_sha = hashlib.sha256(receipts_text.encode("utf-8")).hexdigest()

    receipts_with_short = dict(receipts_body)
    receipts_with_short["receipts_sha256_short"] = receipts_sha[:16]
    paper_dir = ROOT / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "generated_macros.tex").write_text(build_macros(receipts_with_short), encoding="utf-8")
    (paper_dir / "generated_erasure_rows.tex").write_text(build_erasure_table_rows(receipts_body), encoding="utf-8")

    # Dynamically compute metadata summary counts from loaded receipts.
    tm_wins = (
        m8_raw["axis1_linear_vs_sae"]["tm_vs_soluble"]["summary"]["layers_linear_ge_sae_probe"]
        + m35_raw["axis1_linear_vs_sae"]["tm_vs_soluble"]["summary"]["layers_linear_ge_sae_probe"]
    )
    tm_tot = (
        m8_raw["axis1_linear_vs_sae"]["tm_vs_soluble"]["summary"]["num_layers"]
        + m35_raw["axis1_linear_vs_sae"]["tm_vs_soluble"]["summary"]["num_layers"]
    )
    hs_wins = (
        m8_raw["axis1_linear_vs_sae"]["helix_vs_sheet"]["summary"]["layers_linear_ge_sae_probe"]
        + m35_raw["axis1_linear_vs_sae"]["helix_vs_sheet"]["summary"]["layers_linear_ge_sae_probe"]
    )
    hs_tot = (
        m8_raw["axis1_linear_vs_sae"]["helix_vs_sheet"]["summary"]["num_layers"]
        + m35_raw["axis1_linear_vs_sae"]["helix_vs_sheet"]["summary"]["num_layers"]
    )

    meta = {
        "author": "dei",
        "category": "q-bio.BM",
        "date": "2026-12-19",
        "deixiv_id": "deixiv:2026.0012",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0012",
        "license": "MIT",
        "metrics": {
            "axis1_tm_linear_wins": f"{tm_wins}/{tm_tot}",
            "axis1_hs_linear_wins": f"{hs_wins}/{hs_tot}",
            "axis2_theta_raw_8m_deg": float(fmt_dec(m8_raw["axis2_read_vs_control_kalman"]["summary"]["mean_theta_read_vs_ctrl_raw_deg"], 2)),
            "axis2_theta_raw_35m_deg": float(fmt_dec(m35_raw["axis2_read_vs_control_kalman"]["summary"]["mean_theta_read_vs_ctrl_raw_deg"], 2)),
            "axis3_max_sign_flip_8m_pct": float(fmt_dec(m8_raw["axis3_head_ablation_sign_flips"]["summary"]["max_layer_sign_flip_rate"] * 100.0, 2)),
            "axis4_ghost_tm_w2_8m": m8_raw["axis4_secondary_copy_leak"]["summary"]["tm_max_secondary_w2_auroc"],
            "axis4_ghost_tm_mlp_35m": m35_raw["axis4_secondary_copy_leak"]["summary"]["tm_max_secondary_mlp_auroc"],
            "axis5_op6f_kl_red_8m_l4": m8_raw["axis5_op6f_nullspace_steering"]["layers"]["layer_4"]["iso_shift_kl_reduction_factor"],
            "axis5_op6f_kl_red_35m_l10": m35_raw["axis5_op6f_nullspace_steering"]["layers"]["layer_10"]["iso_shift_kl_reduction_factor"],
            "bragg_35m_attn_ratio": m35_raw["cross_domain_bragg_phase"]["summary"]["attention_phase_dominance_ratio"],
            "phylogeny_best_dist_ratio_35m": m35_raw["cross_domain_hyperbolic_phylogeny"]["summary"]["best_distortion_ratio_euc_over_hyp"],
            "wilson_35m_partial_rho": float(fmt_dec(tf_summary["esm2_35m"]["correlations"]["f_plaquette_cross__vs__edit_comm_norm"]["partial_spearman_rho_depth"], 4)),
            "wilson_35m_bh_fdr_q": float(fmt_dec(tf_summary["esm2_35m"]["correlations"]["f_plaquette_cross__vs__edit_comm_norm"]["bh_fdr_q_partial_depth"], 4)),
        },
        "receipts_sha256": receipts_sha,
        "short_title": "Mechanistic Geometry and Biosecurity of ESM-2",
        "tags": [
            "protein-language-models",
            "esm-2",
            "biosecurity",
            "mechanistic-interpretability",
            "concept-erasure",
            "nullspace-steering",
            "wilson-curvature",
        ],
        "title": "Mechanistic Geometry and Biosecurity of Protein Language Models: Read-Control Shear, Ghost Erasure Copies, Active-Site-Safe Editing, and Wilson Curvature in ESM-2",
    }
    (ROOT / "deixiv/metadata.json").write_text(canonical_json(meta), encoding="utf-8")

    bib = (
        "@article{dei2026esm2biosecurity,\n"
        "  author = {dei},\n"
        "  title = {Mechanistic Geometry and Biosecurity of Protein Language Models: Read-Control Shear, Ghost Erasure Copies, Active-Site-Safe Editing, and Wilson Curvature in {ESM-2}},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0012},\n"
        f"  note = {{MIT License. Receipt SHA-256: {receipts_sha[:16]}}}\n"
        "}\n"
    )
    (ROOT / "deixiv/citation.bib").write_text(bib, encoding="utf-8")
    print(f"Generated receipts.json ({receipts_sha[:16]}), macros, erasure table rows, metadata, citation.bib, and 4 figures.")


if __name__ == "__main__":
    main()

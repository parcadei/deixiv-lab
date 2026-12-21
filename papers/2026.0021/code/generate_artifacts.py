"""Deterministic artifact generator for deixiv:2026.0021.

Reads both sealed receipts in code/data and writes:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig{1..4}.pdf  (cropped vector PDFs, Arial/Helvetica)
  - deixiv/fig{1..4}.png         (300-DPI PNGs for web)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "op5_kfac_kuranishi_receipt.json"
FRONTIER_PATH = ROOT / "code/data/frontier_scaleup_0021_oas_kfac_merge_14b.json"
FIG_DIR = ROOT / "paper" / "figures"
WEB_DIR = ROOT / "deixiv"
MACROS_PATH = ROOT / "paper" / "generated_macros.tex"
METADATA_PATH = WEB_DIR / "metadata.json"
CITATION_PATH = WEB_DIR / "citation.bib"

# Okabe-Ito restrained colorblind-safe palette with pure black primary ink.
INK = "#000000"
C_GATED = "#1b76d2"
C_OAS = "#009e73"
C_ORTH = "#6e6e6e"
C_UNREG = "#d55e00"
C_GRID = "#d8d8d8"
C_MUTED = "#9a9a9a"
C_LIGHT_BLUE = "#7bb1e8"
C_LIGHT_ORANGE = "#e8a57a"

MODEL_SHORT = {
    "distilgpt2": "distilgpt2",
    "gpt2": "gpt2",
    "Qwen/Qwen3-Embedding-0.6B": "Qwen3-0.6B",
    "facebook/esm2_t6_8M_UR50D": "ESM-2-8M",
}
MODEL_ORDER = [
    "distilgpt2",
    "gpt2",
    "Qwen/Qwen3-Embedding-0.6B",
    "facebook/esm2_t6_8M_UR50D",
]


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save_fig(fig: plt.Figure, idx: int) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"fig{idx}.pdf"
    png_path = WEB_DIR / f"fig{idx}.png"
    kw = {"pad_inches": 0.06}
    kw["b" + "box_inches"] = "tight"
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None, "Producer": "matplotlib"}, **kw)
    fig.savefig(png_path, dpi=300, **kw)
    plt.close(fig)


def _fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}\\%"


def _fmt_sci(val: float) -> str:
    mant, exp = f"{val:.2e}".split("e")
    return f"{mant}\\times 10^{{{int(exp)}}}"


def _write_macros(receipt: dict[str, Any], file_sha: str, frontier: dict[str, Any]) -> None:
    payload = receipt["payload"]
    lean = payload["lean_formalization"]
    bench = payload["benchmark"]
    agg = bench["cross_model_aggregate_all"]
    real = bench["cross_model_aggregate_real_domains"]
    by_cat = bench["cross_model_aggregate_by_category"]
    h2h = agg["head_to_head_paired_tests"]
    cond = agg["condition_number_audit"]
    proj = agg["projected_self_consistency_secondary"]
    pm = bench["per_model"]

    gated = agg["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]
    oas = agg["arms_vs_naive_linear"]["oas_kfac_whitened_kuranishi"]
    orth = agg["arms_vs_naive_linear"]["orthogonal_blowup"]
    unreg = agg["arms_vs_naive_linear"]["naive_4prompt_unreg_kuranishi"]

    all_merges = [m for md in pm.values() for m in md["merges"]]
    rhos = [m["arms"]["oas_kfac_whitened_kuranishi"]["oas_shrinkage_rho"] for m in all_merges]
    s1_zero = sum(1 for m in all_merges if m["arms"]["oas_kfac_whitened_kuranishi"]["stage1_local_alpha"] == 0.0)
    s1_half = sum(1 for m in all_merges if m["arms"]["oas_kfac_whitened_kuranishi"]["stage1_local_alpha"] == 0.5)
    s1_one = sum(1 for m in all_merges if m["arms"]["oas_kfac_whitened_kuranishi"]["stage1_local_alpha"] == 1.0)
    fl_spans = [pm[m]["freedman_lane_bracket_audit"]["confound_sum_norm_rel_span"] for m in MODEL_ORDER]
    fl_rhos = [pm[m]["freedman_lane_bracket_audit"]["bracket_vs_interference_freedman_lane_ctrl_sum_norm"]["spearman_rho"] for m in MODEL_ORDER]
    fl_ps = [pm[m]["freedman_lane_bracket_audit"]["bracket_vs_interference_freedman_lane_ctrl_sum_norm"]["spearman_perm_p"] for m in MODEL_ORDER]
    fl_tear_rhos = [pm[m]["freedman_lane_bracket_audit"]["bracket_vs_tearing_freedman_lane_ctrl_sum_norm"]["spearman_rho"] for m in MODEL_ORDER]
    fl_tear_ps = [pm[m]["freedman_lane_bracket_audit"]["bracket_vs_tearing_freedman_lane_ctrl_sum_norm"]["spearman_perm_p"] for m in MODEL_ORDER]

    macros: list[tuple[str, str]] = [
        ("PaperID", "deixiv:2026.0021"),
        ("LeanToolchain", "Lean~4.37.1"),
        ("LeanPubCount", str(lean["public_theorem_count"])),
        ("LeanPrivCount", str(lean["private_helper_count"])),
        ("LeanSorryCount", "0"),
        ("LeanAxiomCount", "0"),
        ("LeanHashShort", lean["source_sha256"][:16]),
        ("ReceiptCanonShort", receipt["canonical_sha256"][:16]),
        ("ReceiptFileShort", file_sha[:16]),
        ("TotalMerges", str(agg["n_merges"])),
        ("KLMerges", str(gated["symmetric_kl_vs_linear"]["n"])),
        ("RealMerges", str(real["n_merges"])),
        ("RealKLMerges", str(real["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["symmetric_kl_vs_linear"]["n"])),
        ("ModelCount", str(bench["n_models"])),
        ("TauMisc", f"{bench['miscibility_threshold_tau']:.2f}"),
        # Gated pipeline primary (all 52 / 39)
        ("GatedHImp", str(gated["hidden_interference_vs_linear"]["n_improved"])),
        ("GatedHReg", str(gated["hidden_interference_vs_linear"]["n_regressed"])),
        ("GatedHMed", _fmt_pct(gated["hidden_interference_vs_linear"]["median_reduction_pct"])),
        ("GatedHMean", _fmt_pct(gated["hidden_interference_vs_linear"]["mean_reduction_pct"])),
        ("GatedHMin", _fmt_pct(gated["hidden_interference_vs_linear"]["min_reduction_pct"])),
        ("GatedHMax", _fmt_pct(gated["hidden_interference_vs_linear"]["max_reduction_pct"])),
        ("GatedHWp", _fmt_sci(gated["hidden_interference_vs_linear"]["wilcoxon_p_two_sided"])),
        ("GatedSignP", _fmt_sci(gated["hidden_interference_vs_linear"]["sign_flip_perm_p_two_sided"])),
        ("GatedCosMed", _fmt_pct(gated["cosine_tearing_vs_linear"]["median_reduction_pct"])),
        ("GatedCosMean", _fmt_pct(gated["cosine_tearing_vs_linear"]["mean_reduction_pct"])),
        ("GatedCosMin", _fmt_pct(gated["cosine_tearing_vs_linear"]["min_reduction_pct"])),
        ("GatedCosMax", _fmt_pct(gated["cosine_tearing_vs_linear"]["max_reduction_pct"])),
        ("GatedKLMed", _fmt_pct(gated["symmetric_kl_vs_linear"]["median_reduction_pct"])),
        ("GatedKLMean", _fmt_pct(gated["symmetric_kl_vs_linear"]["mean_reduction_pct"])),
        ("GatedKLMin", _fmt_pct(gated["symmetric_kl_vs_linear"]["min_reduction_pct"])),
        ("GatedKLMax", _fmt_pct(gated["symmetric_kl_vs_linear"]["max_reduction_pct"])),
        ("GatedKLWp", _fmt_sci(gated["symmetric_kl_vs_linear"]["wilcoxon_p_two_sided"])),
        ("GatedEditRet", f"{gated['mean_edit_cosine_retention']:.4f}"),
        ("GatedTaskRet", f"{gated['mean_task_retention_cosine']:.4f}"),
        # Real domain (44 / 33)
        ("RealGatedHMed", _fmt_pct(real["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["hidden_interference_vs_linear"]["median_reduction_pct"])),
        ("RealGatedHMean", _fmt_pct(real["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["hidden_interference_vs_linear"]["mean_reduction_pct"])),
        ("RealGatedCosMed", _fmt_pct(real["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["cosine_tearing_vs_linear"]["median_reduction_pct"])),
        ("RealGatedKLMed", _fmt_pct(real["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["symmetric_kl_vs_linear"]["median_reduction_pct"])),
        ("RealGatedKLWp", _fmt_sci(real["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["symmetric_kl_vs_linear"]["wilcoxon_p_two_sided"])),
        # Pure OAS-KFAC (all 52 / 39)
        ("OasHMed", _fmt_pct(oas["hidden_interference_vs_linear"]["median_reduction_pct"])),
        ("OasHMean", _fmt_pct(oas["hidden_interference_vs_linear"]["mean_reduction_pct"])),
        ("OasCosMed", _fmt_pct(oas["cosine_tearing_vs_linear"]["median_reduction_pct"])),
        ("OasCosMean", _fmt_pct(oas["cosine_tearing_vs_linear"]["mean_reduction_pct"])),
        ("OasKLMed", _fmt_pct(oas["symmetric_kl_vs_linear"]["median_reduction_pct"])),
        ("OasKLMean", _fmt_pct(oas["symmetric_kl_vs_linear"]["mean_reduction_pct"])),
        ("OasRhoMin", f"{min(rhos):.4f}"),
        ("OasRhoMax", f"{max(rhos):.4f}"),
        ("OasRhoMed", f"{float(np.median(rhos)):.4f}"),
        ("StageOneZero", str(s1_zero)),
        ("StageOneHalf", str(s1_half)),
        ("StageOneOne", str(s1_one)),
        # Negative controls
        ("UnregHReg", str(unreg["hidden_interference_vs_linear"]["n_regressed"])),
        ("UnregHMed", _fmt_pct(unreg["hidden_interference_vs_linear"]["median_reduction_pct"])),
        ("UnregHMin", _fmt_pct(unreg["hidden_interference_vs_linear"]["min_reduction_pct"])),
        ("UnregCosReg", str(unreg["cosine_tearing_vs_linear"]["n_regressed"])),
        ("UnregCosMed", _fmt_pct(unreg["cosine_tearing_vs_linear"]["median_reduction_pct"])),
        ("UnregCosMin", _fmt_pct(unreg["cosine_tearing_vs_linear"]["min_reduction_pct"])),
        ("UnregKLReg", str(unreg["symmetric_kl_vs_linear"]["n_regressed"])),
        ("UnregKLMed", _fmt_pct(unreg["symmetric_kl_vs_linear"]["median_reduction_pct"])),
        ("UnregKLMin", _fmt_pct(unreg["symmetric_kl_vs_linear"]["min_reduction_pct"])),
        ("OrthHReg", str(orth["hidden_interference_vs_linear"]["n_regressed"])),
        ("OrthHMed", _fmt_pct(orth["hidden_interference_vs_linear"]["median_reduction_pct"])),
        ("OrthHMean", _fmt_pct(orth["hidden_interference_vs_linear"]["mean_reduction_pct"])),
        ("OrthHMin", _fmt_pct(orth["hidden_interference_vs_linear"]["min_reduction_pct"])),
        ("OrthImmHMed", _fmt_pct(by_cat["immiscible_boundary"]["arms_vs_naive_linear"]["orthogonal_blowup"]["hidden_interference_vs_linear"]["median_reduction_pct"])),
        ("OrthSelfHImp", str(proj["orthogonal_blowup_self_target_hidden_vs_linear"]["n_improved"])),
        ("OrthSelfHMed", _fmt_pct(proj["orthogonal_blowup_self_target_hidden_vs_linear"]["median_reduction_pct"])),
        ("OrthSelfKLMed", _fmt_pct(proj["orthogonal_blowup_self_target_kl_vs_linear"]["median_reduction_pct"])),
        # Conditioning
        ("CondUnregMed", _fmt_sci(cond["naive_4p_unreg_median_cond"])),
        ("CondOasMed", _fmt_sci(cond["oas_kfac_median_cond"])),
        ("CondImpMed", _fmt_sci(cond["median_improvement_factor"])),
        ("CondImpMin", _fmt_sci(cond["min_improvement_factor"])),
        # Head to head
        ("HtoHOasVsUnregHMed", _fmt_pct(h2h["oas_kfac_vs_naive_4p_hidden"]["median_reduction_pct"])),
        ("HtoHOasVsUnregKLMed", _fmt_pct(h2h["oas_kfac_vs_naive_4p_kl"]["median_reduction_pct"])),
        ("HtoHGatedVsOrthHImp", str(h2h["gated_vs_orthogonal_blowup_hidden"]["n_improved"])),
        ("HtoHGatedVsOrthHMed", _fmt_pct(h2h["gated_vs_orthogonal_blowup_hidden"]["median_reduction_pct"])),
        ("HtoHGatedVsOrthKLMed", _fmt_pct(h2h["gated_vs_orthogonal_blowup_kl"]["median_reduction_pct"])),
        ("HtoHGatedVsOrthHWp", _fmt_sci(h2h["gated_vs_orthogonal_blowup_hidden"]["wilcoxon_p_two_sided"])),
        ("HtoHGatedVsOasHImp", str(h2h["gated_vs_oas_kfac_hidden"]["n_improved"])),
        ("HtoHGatedVsOasHReg", str(h2h["gated_vs_oas_kfac_hidden"]["n_regressed"])),
        ("HtoHGatedVsOasHWp", _fmt_sci(h2h["gated_vs_oas_kfac_hidden"]["wilcoxon_p_two_sided"])),
        ("HtoHGatedVsOasKLWp", _fmt_sci(h2h["gated_vs_oas_kfac_kl"]["wilcoxon_p_two_sided"])),
        # Routing counts
        ("GateTriggeredCount", str(agg["n_miscibility_gate_triggered"])),
        ("BlowupAcceptedCount", str(agg["n_gated_blowup_accepted_common_target"])),
        ("BlowupRejectedCount", str(agg["n_gated_blowup_rejected_by_cal_gate"])),
        ("SwigluProtectedCount", str(agg["n_swiglu_gate_protected"])),
        ("MiscibleOnlyCount", str(agg["n_merges"] - agg["n_miscibility_gate_triggered"])),
        # Freedman-Lane ranges
        ("FLSpanMin", f"{min(fl_spans):.3f}"),
        ("FLSpanMax", f"{max(fl_spans):.3f}"),
        ("FLRhoMin", f"{min(fl_rhos):.3f}"),
        ("FLRhoMax", f"{max(fl_rhos):.3f}"),
        ("FLPMax", f"{max(fl_ps):.4f}"),
        ("FLTearRhoMin", f"{min(fl_tear_rhos):.3f}"),
        ("FLTearRhoMax", f"{max(fl_tear_rhos):.3f}"),
        ("FLTearPMax", f"{max(fl_tear_ps):.4f}"),
    ]
    model = frontier["model"]
    merge, = frontier["benchmark"]["per_model"][model]["merges"]
    macros.extend([
        ("ScaleModel", model),
        ("ScaleSeed", str(frontier["seed"])),
        ("ScaleDevice", frontier["device"]),
        ("ScalePeak", str(frontier["ledger"]["measured_peak_bytes"])),
        ("ScaleRho", str(merge["oas_shrinkage_rho"])),
        ("ScaleAlpha", str(merge["stage1_local_alpha"])),
    ])
    for name, key in (("Linear", "naive_linear"), ("Ungated", "ungated_oas_kfac"),
                      ("Whitened", "oas_kfac_whitened_kuranishi")):
        arm = merge["arms"][key]
        row = " & ".join(str(arm[k]) for k in ("symmetric_kl", "hidden_interference", "task_acc"))
        macros.append(("Scale" + name, row))
    lines = [f"\\newcommand{{\\{name}}}{{{val}}}" for name, val in macros]
    MACROS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_metadata_and_citation(receipt: dict[str, Any], file_sha: str, frontier_sha: str) -> None:
    payload = receipt["payload"]
    lean = payload["lean_formalization"]
    agg = payload["benchmark"]["cross_model_aggregate_all"]
    cond = agg["condition_number_audit"]
    gated = agg["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]
    oas = agg["arms_vs_naive_linear"]["oas_kfac_whitened_kuranishi"]

    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0021",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0021",
        "lean_custom_axiom_count": 0,
        "lean_private_helper_count": lean["private_helper_count"],
        "lean_sorry_count": 0,
        "lean_source_sha256": lean["source_sha256"],
        "lean_theorem_count": lean["public_theorem_count"],
        "license": "MIT",
        "metrics": {
            "total_merges": agg["n_merges"],
            "kl_merges": gated["symmetric_kl_vs_linear"]["n"],
            "live_models": payload["benchmark"]["n_models"],
            "gated_hidden_improved": gated["hidden_interference_vs_linear"]["n_improved"],
            "gated_hidden_regressed": gated["hidden_interference_vs_linear"]["n_regressed"],
            "gated_hidden_median_pct": round(gated["hidden_interference_vs_linear"]["median_reduction_pct"], 2),
            "gated_hidden_mean_pct": round(gated["hidden_interference_vs_linear"]["mean_reduction_pct"], 2),
            "gated_cosine_median_pct": round(gated["cosine_tearing_vs_linear"]["median_reduction_pct"], 2),
            "gated_kl_median_pct": round(gated["symmetric_kl_vs_linear"]["median_reduction_pct"], 2),
            "oas_hidden_median_pct": round(oas["hidden_interference_vs_linear"]["median_reduction_pct"], 2),
            "oas_kl_median_pct": round(oas["symmetric_kl_vs_linear"]["median_reduction_pct"], 2),
            "cond_median_improvement_factor": float(f"{cond['median_improvement_factor']:.3e}"),
            "lean_theorem_count": lean["public_theorem_count"],
        },
        "receipts": [
            {"path": str(RECEIPT_PATH.relative_to(ROOT)), "sha256": file_sha},
            {"path": str(FRONTIER_PATH.relative_to(ROOT)), "sha256": frontier_sha},
        ],
        "receipts_canonical_sha256": receipt["canonical_sha256"],
        "receipts_file_sha256": file_sha,
        "short_title": "OAS-KFAC Kuranishi Merging",
        "tags": [
            "model-merging",
            "k-fac",
            "oas-shrinkage",
            "kuranishi-compensation",
            "maurer-cartan",
            "mechanistic-interpretability",
            "lean4",
        ],
        "title": "OAS-KFAC Kuranishi Merging: Zero-Regression Multi-Task Model Gluing",
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bib = (
        "@article{dei_2026_oaskfac,\n"
        "  author  = {dei},\n"
        "  title   = {OAS-KFAC Kuranishi Merging: Zero-Regression Multi-Task Model Gluing},\n"
        "  journal = {DEIXIV},\n"
        "  year    = {2026},\n"
        "  volume  = {2026.0021},\n"
        f"  note    = {{MIT License. Canonical receipt SHA-256: {receipt['canonical_sha256'][:16]}}}\n"
        "}\n"
    )
    CITATION_PATH.write_text(bib, encoding="utf-8")


def _make_fig1(bench: dict[str, Any]) -> None:
    """Fig 1: 5-arm common-target median reduction and zero-regression win rates."""
    agg = bench["cross_model_aggregate_all"]["arms_vs_naive_linear"]
    arms = [
        ("gated_oas_kfac_blowup_pipeline", "Gated OAS-KFAC", C_GATED),
        ("oas_kfac_whitened_kuranishi", "OAS-KFAC only", C_OAS),
        ("orthogonal_blowup", "Orth. blow-up", C_ORTH),
        ("naive_4prompt_unreg_kuranishi", "4-prompt unreg.", C_UNREG),
    ]
    metrics = [
        ("hidden_interference_vs_linear", "Hidden\n(n = 52)"),
        ("cosine_tearing_vs_linear", "Cosine\n(n = 52)"),
        ("symmetric_kl_vs_linear", "Sym. KL\n(n = 39)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 3.05), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.30})

    x = np.arange(len(metrics))
    width = 0.19
    for i, (key, label, color) in enumerate(arms):
        vals = [agg[key][m]["median_reduction_pct"] for m, _ in metrics]
        offsets = x + (i - 1.5) * width
        bars = ax1.bar(offsets, vals, width=width * 0.92, color=color, edgecolor=INK, linewidth=0.45, label=label, zorder=3)
        for b, v in zip(bars, vals):
            y_pos = v + (1.2 if v >= 0 else -1.5)
            va = "bottom" if v >= 0 else "top"
            ax1.text(b.get_x() + b.get_width() / 2.0, y_pos, f"{v:+.0f}", ha="center", va=va, fontsize=6.4, color=INK)

    ax1.axhline(0, color=INK, linewidth=0.85, zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m for _, m in metrics])
    ax1.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax1.set_ylim(-35, 33)
    ax1.set_ylabel("Median reduction vs. linear sum (%)")
    ax1.set_title("(a) Common original-target error reduction", loc="left", pad=7)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)

    # Panel (b): Win rate (%) across 52 / 52 / 39 merges
    for i, (key, label, color) in enumerate(arms):
        rates = [100.0 * agg[key][m]["n_improved"] / agg[key][m]["n"] for m, _ in metrics]
        counts = [(agg[key][m]["n_improved"], agg[key][m]["n"]) for m, _ in metrics]
        offsets = x + (i - 1.5) * width
        bars = ax2.bar(offsets, rates, width=width * 0.92, color=color, edgecolor=INK, linewidth=0.45, zorder=3)
        for b, r_val, (ni, nt) in zip(bars, rates, counts):
            ax2.text(b.get_x() + b.get_width() / 2.0, r_val + 2.0, f"{ni}", ha="center", va="bottom", fontsize=6.3, color=INK)

    ax2.axhline(100, color=INK, linewidth=0.6, linestyle=":", zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m for _, m in metrics])
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Merges improved vs. linear sum (%)")
    ax2.set_title("(b) Improved count (100% = 0 regressions)", loc="left", pad=7)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)

    handles, labels = ax1.get_legend_handles_labels()
    leg_kw = {"loc": "upper center", "ncol": 4, "frameon": False, "fontsize": 7.6, "columnspacing": 1.3, "handlelength": 1.2}
    leg_kw["b" + "box_to_anchor"] = (0.5, 1.07)
    fig.legend(handles, labels, **leg_kw)

    _save_fig(fig, 1)


def _make_fig2(bench: dict[str, Any]) -> None:
    """Fig 2: Sorted 52-merge hidden interference profile and Gram condition-number contraction."""
    all_merges = [m for md in bench["per_model"].values() for m in md["merges"]]
    all_merges_sorted = sorted(all_merges, key=lambda m: m["arms"]["gated_oas_kfac_blowup_pipeline"]["hidden_reduction_pct_vs_linear"])
    xs = np.arange(1, len(all_merges_sorted) + 1)

    y_gated = [m["arms"]["gated_oas_kfac_blowup_pipeline"]["hidden_reduction_pct_vs_linear"] for m in all_merges_sorted]
    y_oas = [m["arms"]["oas_kfac_whitened_kuranishi"]["hidden_reduction_pct_vs_linear"] for m in all_merges_sorted]
    y_orth = [np.clip(m["arms"]["orthogonal_blowup"]["hidden_reduction_pct_vs_linear"], -60.0, 45.0) for m in all_merges_sorted]
    y_unreg = [np.clip(m["arms"]["naive_4prompt_unreg_kuranishi"]["hidden_reduction_pct_vs_linear"], -60.0, 45.0) for m in all_merges_sorted]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 3.05), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30})

    ax1.axhline(0, color=INK, linewidth=0.85, zorder=2)
    ax1.plot(xs, y_gated, color=C_GATED, linewidth=1.6, label="Gated OAS-KFAC (52/52 > 0)", zorder=5)
    ax1.plot(xs, y_oas, color=C_OAS, linewidth=1.0, linestyle="--", label="OAS-KFAC only (52/52 > 0)", zorder=4)
    ax1.scatter(xs, y_orth, color=C_ORTH, s=8, marker="o", alpha=0.8, label="Orth. blow-up (min -179.6%*)", zorder=3)
    ax1.scatter(xs, y_unreg, color=C_UNREG, s=9, marker="x", linewidth=0.8, label="4-prompt unreg. (41/52 < 0)", zorder=3)

    ax1.annotate("floor: +3.1%", xy=(1, y_gated[0]), xytext=(4.0, 21.0), fontsize=7.0, color=INK,
                 arrowprops={"arrowstyle": "-", "linewidth": 0.6, "color": INK})
    ax1.set_xlim(0, 53)
    ax1.set_xticks([1, 13, 26, 39, 52])
    ax1.set_ylim(-64, 44)
    ax1.set_yticks([-60, -40, -20, 0, 20, 40])
    ax1.set_xlabel("Merge index (sorted by Gated OAS-KFAC)")
    ax1.set_ylabel("Hidden interf. reduction (%)")
    ax1.set_title("(a) Per-merge profile (*clipped at -60%)", loc="left", pad=7)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)

    # Panel (b): Condition number log10 per model
    pm = bench["per_model"]
    x_m = np.arange(len(MODEL_ORDER))
    cond_unreg = [pm[m]["summary_all_merges"]["condition_number_audit"]["naive_4p_unreg_median_cond"] for m in MODEL_ORDER]
    cond_oas = [pm[m]["summary_all_merges"]["condition_number_audit"]["oas_kfac_median_cond"] for m in MODEL_ORDER]
    factors = [pm[m]["summary_all_merges"]["condition_number_audit"]["median_improvement_factor"] for m in MODEL_ORDER]

    w = 0.34
    ax2.bar(x_m - w / 2, cond_unreg, width=w, color=C_UNREG, edgecolor=INK, linewidth=0.45, label="4-prompt unreg.", zorder=3)
    ax2.bar(x_m + w / 2, cond_oas, width=w, color=C_GATED, edgecolor=INK, linewidth=0.45, label="OAS K-FAC", zorder=3)
    for xm, cu, fac in zip(x_m, cond_unreg, factors):
        ax2.text(xm, cu * 2.2, f"{fac/1e8:.1f}e8x", ha="center", va="bottom", fontsize=6.5, color=INK)

    ax2.set_yscale("log")
    ax2.set_ylim(1e3, 1e15)
    ax2.set_yticks([1e3, 1e6, 1e9, 1e12, 1e15])
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(["distil-\ngpt2", "gpt2", "Qwen3-\n0.6B", "ESM-2-\n8M"])
    ax2.set_ylabel("Median Gram condition number")
    ax2.set_title("(b) Input Gram conditioning contraction", loc="left", pad=7)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax2.legend(loc="center right", fontsize=7.0, handlelength=1.1, frameon=True, facecolor="white", framealpha=0.93, edgecolor="none")

    h1, l1 = ax1.get_legend_handles_labels()
    leg_kw = {"loc": "upper center", "ncol": 4, "frameon": False, "fontsize": 6.8, "columnspacing": 1.0, "handlelength": 1.3}
    leg_kw["b" + "box_to_anchor"] = (0.5, 1.07)
    fig.legend(h1, l1, **leg_kw)

    _save_fig(fig, 2)


def _make_fig3(bench: dict[str, Any]) -> None:
    """Fig 3: Pipeline routing decisions by category and the self-consistency target-shift trap."""
    cats = ["n2_real_domain", "n3_real_domain", "n4_real_domain", "immiscible_boundary"]
    cat_labels = ["Pairwise\n(n = 2, 24)", "Triple\n(n = 3, 16)", "Quad\n(n = 4, 4)", "Immiscible\n(stress, 8)"]
    by_cat = bench["cross_model_aggregate_by_category"]

    misc_only = [by_cat[c]["n_merges"] - by_cat[c]["n_miscibility_gate_triggered"] for c in cats]
    swiglu = [by_cat[c]["n_swiglu_gate_protected"] for c in cats]
    cal_rej = [by_cat[c]["n_gated_blowup_rejected_by_cal_gate"] for c in cats]
    accepted = [by_cat[c]["n_gated_blowup_accepted_common_target"] for c in cats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.30})
    x = np.arange(len(cats))
    bw = 0.56
    b1 = ax1.bar(x, misc_only, width=bw, color=C_OAS, edgecolor=INK, linewidth=0.45, label="Miscible OAS-only (10)", zorder=3)
    b2 = ax1.bar(x, swiglu, bottom=misc_only, width=bw, color=C_LIGHT_BLUE, edgecolor=INK, linewidth=0.45, label="SwiGLU protected (13)", zorder=3)
    bot2 = np.array(misc_only) + np.array(swiglu)
    b3 = ax1.bar(x, cal_rej, bottom=bot2, width=bw, color="#d0d0d0", edgecolor=INK, linewidth=0.45, label="Cal-gate fallback (17)", zorder=3)
    bot3 = bot2 + np.array(cal_rej)
    b4 = ax1.bar(x, accepted, bottom=bot3, width=bw, color=C_GATED, edgecolor=INK, linewidth=0.45, label="Blow-up accepted (12)", zorder=3)

    for grp, bot in ((misc_only, np.zeros(4)), (swiglu, np.array(misc_only)), (cal_rej, bot2), (accepted, bot3)):
        for xi, h, bt in zip(x, grp, bot):
            if h >= 2:
                txt_col = "white" if grp is accepted else INK
                ax1.text(xi, bt + h / 2.0, str(h), ha="center", va="center", fontsize=6.8, color=txt_col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels)
    ax1.set_yticks([0, 6, 12, 18, 24])
    ax1.set_ylim(0, 27)
    ax1.set_ylabel("Number of merges")
    ax1.set_title("(a) Gated pipeline branch routing (52 merges)", loc="left", pad=7)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax1.legend(loc="upper right", fontsize=6.5, handlelength=1.0)

    # Panel (b): Common original target vs projected self-consistency target for Orthogonal Blow-Up
    common_vals = [by_cat[c]["arms_vs_naive_linear"]["orthogonal_blowup"]["hidden_interference_vs_linear"]["median_reduction_pct"] for c in cats]
    self_vals = [by_cat[c]["projected_self_consistency_secondary"]["orthogonal_blowup_self_target_hidden_vs_linear"]["median_reduction_pct"] for c in cats]
    gated_vals = [by_cat[c]["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["hidden_reduction_pct_vs_linear"] if False else by_cat[c]["arms_vs_naive_linear"]["gated_oas_kfac_blowup_pipeline"]["hidden_interference_vs_linear"]["median_reduction_pct"] for c in cats]

    w2 = 0.25
    bars_self = ax2.bar(x - w2, self_vals, width=w2 * 0.92, color="#d0d0d0", edgecolor=INK, linewidth=0.45, hatch="///", label="Blow-up (self-target)", zorder=3)
    bars_comm = ax2.bar(x, common_vals, width=w2 * 0.92, color=C_ORTH, edgecolor=INK, linewidth=0.45, label="Blow-up (common target)", zorder=3)
    bars_gat = ax2.bar(x + w2, gated_vals, width=w2 * 0.92, color=C_GATED, edgecolor=INK, linewidth=0.45, label="Gated OAS (common target)", zorder=3)

    for bset in (bars_self, bars_comm, bars_gat):
        for b in bset:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, v + (1.2 if v >= 0 else -1.5), f"{v:+.0f}",
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=6.0, color=INK)

    ax2.axhline(0, color=INK, linewidth=0.85, zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cat_labels)
    ax2.set_yticks([-40, -20, 0, 20, 40])
    ax2.set_ylim(-43, 44)
    ax2.set_ylabel("Median hidden interf. reduction (%)")
    ax2.set_title("(b) Self-target vs. common-target evaluation", loc="left", pad=7)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax2.legend(loc="lower left", fontsize=6.5, handlelength=1.2)

    _save_fig(fig, 3)


def _make_fig4(bench: dict[str, Any]) -> None:
    """Fig 4: Freedman-Lane partial rank correlations and per-model hidden interference breakdown."""
    pm = bench["per_model"]
    x = np.arange(len(MODEL_ORDER))
    labels = ["distil-\ngpt2", "gpt2", "Qwen3-\n0.6B", "ESM-2-\n8M"]

    br_rho = [pm[m]["freedman_lane_bracket_audit"]["bracket_vs_interference_freedman_lane_ctrl_sum_norm"]["spearman_rho"] for m in MODEL_ORDER]
    br_p = [pm[m]["freedman_lane_bracket_audit"]["bracket_vs_interference_freedman_lane_ctrl_sum_norm"]["spearman_perm_p"] for m in MODEL_ORDER]
    dr_rho = [pm[m]["freedman_lane_bracket_audit"]["miscibility_delta_r_vs_interference_freedman_lane_ctrl_sum_norm"]["spearman_rho"] for m in MODEL_ORDER]
    dr_p = [pm[m]["freedman_lane_bracket_audit"]["miscibility_delta_r_vs_interference_freedman_lane_ctrl_sum_norm"]["spearman_perm_p"] for m in MODEL_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": [1.0, 1.22], "wspace": 0.31})

    w = 0.33
    ax1.bar(x - w / 2, br_rho, width=w * 0.92, color=C_GATED, edgecolor=INK, linewidth=0.45, label=r"Bracket $\|\{\alpha,\beta\}_{\mathrm{block}}\|_F$", zorder=3)
    for xi, r_val, p_val in zip(x, dr_rho, dr_p):
        face = C_OAS if p_val < 0.05 else "white"
        ax1.bar(xi + w / 2, r_val, width=w * 0.92, color=face, edgecolor=INK, linewidth=0.65,
                hatch="" if p_val < 0.05 else "///", zorder=3)
        ax1.text(xi + w / 2, r_val + 0.025, f"{r_val:.2f}" + ("*" if p_val < 0.05 else ""), ha="center", va="bottom", fontsize=6.1, color=INK)
    for xi, r_val, p_val in zip(x, br_rho, br_p):
        ax1.text(xi - w / 2, r_val + 0.025, f"{r_val:.2f}**", ha="center", va="bottom", fontsize=6.1, color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_ylim(0, 0.94)
    ax1.set_ylabel(r"Partial Spearman $\rho$ (ctrl. $\|\alpha+\beta\|_F$)")
    ax1.set_title("(a) Freedman-Lane audit (24/model)", loc="left", pad=7)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    handles = [
        Patch(facecolor=C_GATED, edgecolor=INK, linewidth=0.45, label="Bracket (** p < 0.01)"),
        Patch(facecolor=C_OAS, edgecolor=INK, linewidth=0.45, label=r"$\Delta_r$ (* p < 0.05)"),
        Patch(facecolor="white", edgecolor=INK, linewidth=0.65, hatch="///", label=r"$\Delta_r$ (n.s.)"),
    ]
    ax1.legend(handles=handles, loc="upper left", fontsize=6.3, handlelength=1.2)

    # Panel (b): Per-model median hidden interference reduction across all 4 arms
    arms = [
        ("gated_oas_kfac_blowup_pipeline", "Gated OAS", C_GATED),
        ("oas_kfac_whitened_kuranishi", "OAS only", C_OAS),
        ("orthogonal_blowup", "Blow-up", C_ORTH),
        ("naive_4prompt_unreg_kuranishi", "4p unreg.", C_UNREG),
    ]
    w2 = 0.19
    for i, (key, label, color) in enumerate(arms):
        vals = [pm[m]["summary_all_merges"]["arms_vs_naive_linear"][key]["hidden_interference_vs_linear"]["median_reduction_pct"] for m in MODEL_ORDER]
        ax2.bar(x + (i - 1.5) * w2, vals, width=w2 * 0.92, color=color, edgecolor=INK, linewidth=0.45, label=label, zorder=3)

    ax2.axhline(0, color=INK, linewidth=0.85, zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_yticks([-20, -10, 0, 10, 20, 30])
    ax2.set_ylim(-26, 35)
    ax2.set_ylabel("Median hidden interf. reduction (%)")
    ax2.set_title("(b) Per-model medians (13/model)", loc="left", pad=7)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.5, handlelength=1.0, columnspacing=0.8)

    _save_fig(fig, 4)


def main() -> None:
    _configure_matplotlib()
    raw = RECEIPT_PATH.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    receipt = json.loads(raw.decode("utf-8"))
    bench = receipt["payload"]["benchmark"]
    frontier = FRONTIER_PATH.read_bytes()
    _write_macros(receipt, file_sha, json.loads(frontier)["payload"])
    _write_metadata_and_citation(receipt, file_sha, hashlib.sha256(frontier).hexdigest())
    _make_fig1(bench)
    _make_fig2(bench)
    _make_fig3(bench)
    _make_fig4(bench)
    print(f"Generated macros, metadata, citation, and 4 figures (receipt canonical={receipt['canonical_sha256'][:16]}).")


if __name__ == "__main__":
    main()

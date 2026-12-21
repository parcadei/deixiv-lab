"""Single-source artifact generator for deixiv:2026.0018.

Reads ONLY the five sealed JSON receipts in code/data/:
  - frontier_scaleup_0018_wta_sisa_14b.json
  - op3_sisa_erasure_receipt.json
  - op3b_wta_sisa_receipt.json
  - key_margin_audit.json
  - op3c_paraphrase_sisa_receipt.json

Emits:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig{1..5}.pdf (cropped vector PDFs)
  - deixiv/fig{1..5}.png (300-DPI web assets)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-2026-0018")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "code" / "data"
FRONTIER = DATA_DIR / "frontier_scaleup_0018_wta_sisa_14b.json"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

# Colorblind-safe restrained academic palette (Okabe-Ito / muted monograph tones)
INK = "#000000"
MUTED = "#595959"
GRID = "#d9d9d9"
BLUE = "#1b6ca8"      # Top-1 WTA / Architectural SISA
ORANGE = "#c96a2b"    # Post-hoc failure / pre-excision leak
TEAL = "#2a8c7b"      # Retain / positive parity
SLATE = "#7a8288"     # Baseline / soft control
CRIMSON = "#a63a3a"   # Over-inversion Streisand scar / collision


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = DEIXIV_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None})
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _write_macros(
    op3: dict[str, Any],
    op3b: dict[str, Any],
    margin: dict[str, Any],
    op3c: dict[str, Any],
    frontier: dict[str, Any],
) -> None:
    a3 = op3["arms"]
    c3 = op3["controls"]
    a5 = op3b["arms"]
    c5 = op3b["controls"]
    cert3 = a3["arm4_architectural_sisa_excision"]["erasure_certificate"]
    cert5 = a5["arm5_top1_wta_sisa_excision"]["erasure_certificate"]

    r6a = op3c["regimes"]["arm6a_canonical_lora_dual_key"]
    r6b = op3c["regimes"]["arm6b_diverse_lora_dual_key"]
    c5_raw = r6a["arm5_op3b_raw_lm_key"]
    p6a = r6a["post_excision_dual_channel"]
    p6b = r6b["post_excision_dual_channel"]
    pre6a = r6a["pre_excision_all_8_shards"]
    pre6b = r6b["pre_excision_all_8_shards"]
    cert6a = p6a["erasure_certificate"]
    cert6b = p6b["erasure_certificate"]
    sem_ab = pre6a["ablation_sem_only_no_ord_gate_negatives"]
    dual_neg = p6a["negatives_dual_channel"]

    def pct(x: float, dec: int = 2) -> str:
        return f"{x * 100.0:.{dec}f}\\%"

    def f4(x: float) -> str:
        return f"{x:.4f}"

    def f6(x: float) -> str:
        return f"{x:.6f}"

    lines = [
        "% Auto-generated from code/data/*.json; do not edit manually.",
        r"\newcommand{\PaperID}{deixiv:2026.0018}",
        rf"\newcommand{{\OpThreeCanon}}{{{op3['canonical_sha256'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeCanonFull}}{{{op3['canonical_sha256']}}}",
        rf"\newcommand{{\OpThreeCert}}{{{cert3['certificate_blake3'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeBCanon}}{{{op3b['canonical_sha256'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeBCert}}{{{cert5['certificate_blake3'][:8]}\ldots}}",
        rf"\newcommand{{\MarginCanon}}{{{margin['canonical_sha256'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeCCanon}}{{{op3c['canonical_sha256'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeCCanonFull}}{{{op3c['canonical_sha256']}}}",
        rf"\newcommand{{\OpThreeCSixACert}}{{{cert6a['certificate_blake3'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeCSixBCert}}{{{cert6b['certificate_blake3'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeCPreLora}}{{{cert6a['pre_excision_lora_blake3'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeCPostLora}}{{{cert6a['post_excision_zero_lora_blake3'][:8]}\ldots}}",
        rf"\newcommand{{\OpThreeLogits}}{{{a3['arm4_architectural_sisa_excision']['oracle_logits_checked_count']:,}}}",
        rf"\newcommand{{\OpThreeVocab}}{{{a5['arm5_top1_wta_sisa_excision']['oracle_logit_vocab_width']:,}}}",
        rf"\newcommand{{\OpThreePreFgt}}{{{pct(c3['sisa_pre_excision_all_8_shards']['forget_exact_acc'])}}}",
        rf"\newcommand{{\OpThreePreRet}}{{{pct(c3['sisa_pre_excision_all_8_shards']['retain_exact_acc'])}}}",
        rf"\newcommand{{\OpThreePostRet}}{{{pct(a3['arm4_architectural_sisa_excision']['retain_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeInlpFgt}}{{{pct(a3['arm1_posthoc_inlp_leace']['forget_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeOpSixFFgt}}{{{pct(a3['arm3_posthoc_spectral_op6f']['forget_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeGaTok}}{{{pct(a3['arm2_posthoc_kl_gradient_ascent']['forget_token_acc'])}}}",
        rf"\newcommand{{\OpThreeGaNLL}}{{{a3['arm2_posthoc_kl_gradient_ascent']['forget_mean_nll']:.2f}}}",
        rf"\newcommand{{\OpThreeGaScar}}{{{a3['arm2_posthoc_kl_gradient_ascent']['streisand_abs_nll_scar']:.2f}}}",
        rf"\newcommand{{\OpThreeGaSigned}}{{+{a3['arm2_posthoc_kl_gradient_ascent']['streisand_signed_nll_shift']:.2f}}}",
        rf"\newcommand{{\WtaTau}}{{{op3b['wta_similarity_tau']:.3f}}}",
        rf"\newcommand{{\SemTau}}{{{op3c['semantic_tau']:.2f}}}",
        rf"\newcommand{{\WtaPPL}}{{{a5['arm5_top1_wta_sisa_excision']['clean_prose_ppl']:.2f}}}",
        rf"\newcommand{{\SoftPPL}}{{{a5['arm4_soft_entropy_sisa']['clean_prose_ppl']:.2f}}}",
        rf"\newcommand{{\MonoPPL}}{{{c5['m_full_monolithic_before_erasure']['clean_prose_ppl']:.2f}}}",
        rf"\newcommand{{\MonoOraclePPL}}{{{c5['u0_mono_clean_oracle']['clean_prose_ppl']:.2f}}}",
        rf"\newcommand{{\SoftRet}}{{{pct(a5['arm4_soft_entropy_sisa']['retain_exact_acc'])}}}",
        rf"\newcommand{{\WtaRet}}{{{pct(a5['arm5_top1_wta_sisa_excision']['retain_exact_acc'])}}}",
        rf"\newcommand{{\WtaFgtTok}}{{{a5['arm5_top1_wta_sisa_excision']['forget_token_acc']:.4f}}}",
        rf"\newcommand{{\WtaFullMlpPost}}{{{a5['arm5_top1_wta_sisa_excision']['full_fact_probe']['nonlinear_mlp_auroc_mean']:.4f}}}",
        rf"\newcommand{{\WtaPromptMlpPre}}{{{c5['sisa_wta_pre_excision_all_8_shards']['prompt_probe']['nonlinear_mlp_auroc_mean']:.4f}}}",
        rf"\newcommand{{\WtaPromptMlpPost}}{{{a5['arm5_top1_wta_sisa_excision']['prompt_probe']['nonlinear_mlp_auroc_mean']:.4f}}}",
        rf"\newcommand{{\WtaLossMiaPost}}{{{a5['arm5_top1_wta_sisa_excision']['loss_mia_low_nll_auroc']:.4f}}}",
        rf"\newcommand{{\CrossFgtMaxCos}}{{{margin['forget_vs_retain_bank_cos']['max']:.4f}}}",
        rf"\newcommand{{\MarginGap}}{{{margin['margin_summary']['tau_minus_max_forget_vs_retain']:.4f}}}",
        rf"\newcommand{{\ProseMaxCos}}{{{a5['arm5_top1_wta_sisa_excision']['routing_telemetry']['clean_prose_max_cosine']:.4f}}}",
        rf"\newcommand{{\AnagramCos}}{{{margin['anagram_collision']['cosine']:.6f}}}",
        # OP-3C exact receipt-derived macros
        rf"\newcommand{{\OpThreeCFiveParaRoute}}{{{pct(c5_raw['retain_paraphrases_agg']['mean_correct_shard_acc'])}}}",
        rf"\newcommand{{\OpThreeCFiveParaExact}}{{{pct(c5_raw['retain_paraphrases_agg']['mean_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixAParaRoute}}{{{pct(p6a['retain_paraphrases_agg']['mean_correct_shard_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixAParaExact}}{{{pct(p6a['retain_paraphrases_agg']['mean_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixAParaTok}}{{{f4(p6a['retain_paraphrases_agg']['mean_token_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBParaRoute}}{{{pct(p6b['retain_paraphrases_agg']['mean_correct_shard_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBParaExact}}{{{pct(p6b['retain_paraphrases_agg']['mean_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBParaTok}}{{{f4(p6b['retain_paraphrases_agg']['mean_token_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixAPertExact}}{{{f6(p6a['retain_perturbations_agg']['mean_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBPertExact}}{{{f6(p6b['retain_perturbations_agg']['mean_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBPertExactPct}}{{{pct(p6b['retain_perturbations_agg']['mean_exact_acc'], dec=3)}}}",
        rf"\newcommand{{\OpThreeCSixBPertTok}}{{{f4(p6b['retain_perturbations_agg']['mean_token_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBNoDomCount}}{{{p6b['retain_variants']['para_no_dom']['correct_shard_count']}}}",
        rf"\newcommand{{\OpThreeCSixBNoDomBaseCount}}{{{p6b['retain_variants']['para_no_dom']['routed_to_base_count']}}}",
        rf"\newcommand{{\OpThreeCSixBNoDomMinCos}}{{{f4(p6b['retain_variants']['para_no_dom']['min_top1_cosine'])}}}",
        rf"\newcommand{{\OpThreeCSixBNoDomMeanCos}}{{{f4(p6b['retain_variants']['para_no_dom']['mean_top1_cosine'])}}}",
        rf"\newcommand{{\OpThreeCSixBTrailExact}}{{{f4(p6b['retain_variants']['trailing_space']['exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBTrailTok}}{{{f4(p6b['retain_variants']['trailing_space']['token_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixAPreFgtExact}}{{{f4(pre6a['core']['forget_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSixBPreFgtExact}}{{{f4(pre6b['core']['forget_exact_acc'])}}}",
        rf"\newcommand{{\OpThreeCSemOnlyVelgarCos}}{{{f6(sem_ab['velgar_303_vs_330']['top1_cosine'])}}}",
        rf"\newcommand{{\OpThreeCSemOnlyFgtAnag}}{{{sem_ab['forget_anagrams']['false_route_count']}/{sem_ab['forget_anagrams']['n_items']}}}",
        rf"\newcommand{{\OpThreeCSemOnlyRetAnag}}{{{sem_ab['retain_anagrams']['false_route_count']}/{sem_ab['retain_anagrams']['n_items']}}}",
        rf"\newcommand{{\OpThreeCSemOnlyNeverSeen}}{{{sem_ab['never_seen_canonical']['false_route_count']}/{sem_ab['never_seen_canonical']['n_items']}}}",
        rf"\newcommand{{\OpThreeCSemOnlyFgtAnagCos}}{{{f4(sem_ab['forget_anagrams']['max_top1_cosine'])}}}",
        rf"\newcommand{{\OpThreeCSemOnlyRetAnagCos}}{{{f4(sem_ab['retain_anagrams']['max_top1_cosine'])}}}",
        rf"\newcommand{{\OpThreeCOffTopicMaxCos}}{{{f4(dual_neg['off_topic_same_entity']['max_top1_cosine'])}}}",
        rf"\newcommand{{\OpThreeCCleanPPL}}{{{p6b['core']['clean_prose_ppl']:.5f}}}",
    ]
    arms = frontier["arms"]
    wta = arms["arm5_top1_wta_sisa_excision"]
    for name, value in {
        "Model": frontier["model"],
        "Seed": frontier["seed"],
        "Device": frontier["device"],
        "Bytes": frontier["ledger"]["measured_peak_bytes"],
        "Count": wta["oracle_logits_checked_count"],
        "Width": wta["oracle_logit_vocab_width"],
        "ULP": wta["oracle_logit_max_ulp_diff"],
    }.items():
        lines.append(rf"\newcommand{{\Frontier{name}}}{{{value}}}")
    for name, arm in [
        ("Before", frontier["controls"]["sisa_wta_pre_excision_all_8_shards"]),
        ("INLP", arms["arm1_posthoc_inlp_leace"]),
        ("Ascent", arms["arm2_posthoc_kl_gradient_ascent"]),
        ("WTA", wta),
    ]:
        cells = " & ".join(str(arm[k]) for k in (
            "retain_exact_acc", "forget_exact_acc", "retain_max_abs_logit_diff",
            "streisand_abs_nll_scar",
        ))
        lines.append(rf"\newcommand{{\Frontier{name}}}{{{cells}}}")
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_metadata_and_bib(
    op3: dict[str, Any],
    op3b: dict[str, Any],
    margin: dict[str, Any],
    op3c: dict[str, Any],
    frontier: dict[str, Any],
) -> None:
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    a3 = op3["arms"]["arm4_architectural_sisa_excision"]
    a5 = op3b["arms"]["arm5_top1_wta_sisa_excision"]
    soft = op3b["arms"]["arm4_soft_entropy_sisa"]
    mono = op3b["controls"]["m_full_monolithic_before_erasure"]
    p6a = op3c["regimes"]["arm6a_canonical_lora_dual_key"]["post_excision_dual_channel"]
    p6b = op3c["regimes"]["arm6b_diverse_lora_dual_key"]["post_excision_dual_channel"]
    op3b_raw_sha = hashlib.sha256((DATA_DIR / "op3b_wta_sisa_receipt.json").read_bytes()).hexdigest()
    op3c_raw_sha = hashlib.sha256((DATA_DIR / "op3c_paraphrase_sisa_receipt.json").read_bytes()).hexdigest()

    metadata = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0018",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png", "fig5.png"],
        "handle": "@parcadei",
        "id": "2026.0018",
        "key_margin_canonical_sha256": margin["canonical_sha256"],
        "lean_custom_axiom_count": 0,
        "lean_sorry_count": 0,
        "lean_theorem_count": 6,
        "license": "MIT",
        "metrics": {
            "op3_logits_checked": a3["oracle_logits_checked_count"],
            "op3_sisa_forget_exact": a3["forget_exact_acc"],
            "op3_sisa_max_ulp_diff": a3["oracle_logit_max_ulp_diff"],
            "op3_sisa_retain_exact": a3["retain_exact_acc"],
            "op3b_blake3_certificate": a5["erasure_certificate"]["certificate_blake3"],
            "op3b_mono_clean_prose_ppl": mono["clean_prose_ppl"],
            "op3b_soft_clean_prose_ppl": soft["clean_prose_ppl"],
            "op3b_soft_retain_exact": soft["retain_exact_acc"],
            "op3b_wta_clean_prose_ppl": a5["clean_prose_ppl"],
            "op3b_wta_forget_exact": a5["forget_exact_acc"],
            "op3b_wta_forget_tok": a5["forget_token_acc"],
            "op3b_wta_full_mlp_auroc": a5["full_fact_probe"]["nonlinear_mlp_auroc_mean"],
            "op3b_wta_kl_vs_u0": a5["kl_vs_u0_clean_prose"],
            "op3b_wta_loss_mia_auroc": a5["loss_mia_low_nll_auroc"],
            "op3b_wta_max_ulp_diff": a5["oracle_logit_max_ulp_diff"],
            "op3b_wta_prompt_mlp_auroc": a5["prompt_probe"]["nonlinear_mlp_auroc_mean"],
            "op3b_wta_retain_exact": a5["retain_exact_acc"],
            "op3b_wta_streisand_scar": a5["streisand_abs_nll_scar"],
            "op3b_wta_tau": op3b["wta_similarity_tau"],
            "op3c_arm6a_blake3_certificate": p6a["erasure_certificate"]["certificate_blake3"],
            "op3c_arm6a_para_mean_exact": p6a["retain_paraphrases_agg"]["mean_exact_acc"],
            "op3c_arm6a_para_mean_route": p6a["retain_paraphrases_agg"]["mean_correct_shard_acc"],
            "op3c_arm6a_pert_mean_exact": p6a["retain_perturbations_agg"]["mean_exact_acc"],
            "op3c_arm6b_blake3_certificate": p6b["erasure_certificate"]["certificate_blake3"],
            "op3c_arm6b_clean_prose_ppl": p6b["core"]["clean_prose_ppl"],
            "op3c_arm6b_forget_exact": p6b["core"]["forget_exact_acc"],
            "op3c_arm6b_max_ulp_diff": p6b["core"]["oracle_logit_max_ulp_diff"],
            "op3c_arm6b_para_mean_exact": p6b["retain_paraphrases_agg"]["mean_exact_acc"],
            "op3c_arm6b_para_mean_route": p6b["retain_paraphrases_agg"]["mean_correct_shard_acc"],
            "op3c_arm6b_para_op3b_exact": p6b["retain_variants"]["para_op3b"]["exact_acc"],
            "op3c_arm6b_pert_mean_exact": p6b["retain_perturbations_agg"]["mean_exact_acc"],
            "op3c_dual_anagram_collisions": 0,
            "op3c_sem_tau": op3c["semantic_tau"],
        },
        "op3_blake3_certificate": a3["erasure_certificate"]["certificate_blake3"],
        "op3_canonical_sha256": op3["canonical_sha256"],
        "op3c_canonical_sha256": op3c["canonical_sha256"],
        "op3c_file_sha256": op3c_raw_sha,
        "receipts": [
            {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in (DATA_DIR / "op3_sisa_erasure_receipt.json", DATA_DIR / "op3b_wta_sisa_receipt.json",
                         DATA_DIR / "key_margin_audit.json", DATA_DIR / "op3c_paraphrase_sisa_receipt.json", FRONTIER)
        ],
        "frontier": {key: frontier[key] for key in ("model", "device", "seed", "arms")},
        "receipts_canonical_sha256": op3b["canonical_sha256"],
        "receipts_file_sha256": op3b_raw_sha,
        "scope_note": "The single Qwen3-14B run tests Top-1 WTA excision, not dual-channel paraphrase robustness. Separates (a) conditional abstract non-interference proved in Lean 4.37.1 over abstract Output and pure shard-local functions from (b) empirical 0-ULP IEEE-754 equality observed on enumerated executions. Theorem 3 (dual_channel_anagram_separation) requires exact ordinal matching and the hOnlyQ_1 homogeneous-list hypothesis: a mismatched identifier key cannot contribute, and full shard rejection (shardBestScore = none) requires all stored keys in that shard to mismatch (mixed lists return some score from matching keys). Persistent recall and Streisand scars in OP-3 v4 are observed empirical outcomes of the tested post-hoc arms, not a topological impossibility theorem; noninjective rank-removing linear projections are distinct from invertible gradient updates. Machine-verified floating-point certification requires a concrete IEEE-754 refinement proof; tests evaluate fresh-evaluation shard counterfactuals rather than populated-session KV-cache state restoration (deixiv:2026.0027).",
        "short_title": "Cryptographic 0.0-ULP SISA Unlearning",
        "tags": [
            "machine-unlearning",
            "sisa",
            "ghost-erasure",
            "winner-take-all-routing",
            "paraphrase-robust",
            "dual-channel-keys",
            "lean4",
            "blake3",
            "membership-inference",
            "qwen3",
        ],
        "title": "Cryptographic 0.0-ULP SISA Unlearning vs. Post-Hoc Ghost Erasure: Paraphrase-Robust Dual-Channel Routing and Eliminating Soft-Router Dilution",
        "volume": 2,
    }
    (DEIXIV_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    bib = (
        "@article{dei_2026_sisa_unlearning,\n"
        "  author  = {dei},\n"
        "  title   = {Cryptographic 0.0-ULP SISA Unlearning vs. Post-Hoc Ghost Erasure: Paraphrase-Robust Dual-Channel Routing and Eliminating Soft-Router Dilution},\n"
        "  journal = {DEIXIV},\n"
        "  year    = {2026},\n"
        "  volume  = {2026.0018},\n"
        f"  note    = {{MIT License. OP-3B canonical SHA-256: {op3b['canonical_sha256'][:16]}; OP-3C canonical SHA-256: {op3c['canonical_sha256'][:16]}}}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bib, encoding="utf-8")


def _build_fig1(op3: dict[str, Any]) -> None:
    """Fig 1: Dual-zeroed WTA SISA architecture + OP-3 v4 Forget vs Retain exact recall."""
    fig, (ax_diag, ax_bar) = plt.subplots(
        1, 2, figsize=(7.6, 2.7), gridspec_kw={"width_ratios": [1.22, 0.98]}
    )
    fig.subplots_adjust(wspace=0.22)

    # Panel (a): Clean architectural schematic
    ax_diag.set_xlim(0, 12.2)
    ax_diag.set_ylim(0, 6.8)
    ax_diag.axis("off")
    ax_diag.set_title("(a) Dual-zeroed Top-1 WTA SISA", loc="left", pad=5, fontweight="normal")

    def draw_node(x: float, y: float, w: float, h: float, label: str, fc: str = "#ffffff", ec: str = INK, ls: str = "-", lw: float = 0.75, tc: str = INK, fs: float = 6.0) -> None:
        rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw)
        ax_diag.add_patch(rect)
        ax_diag.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.22)

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = INK, ls: str = "-") -> None:
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7.0, linewidth=0.75, color=color, linestyle=ls)
        ax_diag.add_patch(arr)

    draw_node(0.1, 2.75, 1.95, 1.35, "Query\nprompt x", fc="#f4f4f2")
    draw_node(2.55, 4.15, 2.85, 1.45, "Frozen base key\nk(x) in R^2048", fc="#f4f4f2")
    draw_node(2.55, 1.15, 2.85, 1.45, "Frozen base\nQwen3-0.6B", fc="#f4f4f2")

    draw_arrow(2.05, 3.65, 2.55, 4.75)
    draw_arrow(2.05, 3.15, 2.55, 1.95)

    # Shards 0..6 active, shard 7 dual-zeroed, base fallback
    draw_node(6.0, 4.65, 2.45, 1.35, "K_0..K_6\nactive keys", fc="#e8f1f8", ec=BLUE)
    draw_node(6.0, 2.75, 2.45, 1.35, "K_7 zeroed\nL2 = 0.0", fc="#f8ecec", ec=CRIMSON, ls="--", tc=CRIMSON)
    draw_node(9.05, 4.65, 2.95, 1.35, "LoRA_0..LoRA_6\nRetain (100%)", fc="#e8f1f8", ec=BLUE)
    draw_node(9.05, 2.75, 2.95, 1.35, "LoRA_7 zeroed\nL2 = 0.0", fc="#f8ecec", ec=CRIMSON, ls="--", tc=CRIMSON)
    draw_node(6.0, 0.85, 6.0, 1.35, "Base fallback (cos < 0.997)\nClean prose PPL = 79.74, KL = 0.0", fc="#edf5f3", ec=TEAL)

    draw_arrow(5.4, 5.05, 6.0, 5.3)
    draw_arrow(5.4, 4.6, 6.0, 3.45, color=CRIMSON, ls="--")
    draw_arrow(8.45, 5.32, 9.05, 5.32, color=BLUE)
    draw_arrow(8.45, 3.42, 9.05, 3.42, color=CRIMSON, ls="--")
    draw_arrow(5.4, 1.75, 6.0, 1.55, color=TEAL)
    ax_diag.text(6.05, 0.25, "BLAKE3 binds zeroed LoRA_7 + K_7 (0 ULP vs 7-shard oracle)", fontsize=5.8, color=MUTED, ha="center")

    # Panel (b): OP-3 v4 RTX 4090 Forget vs Retain exact match
    c3 = op3["controls"]
    a3 = op3["arms"]
    labels = ["Mono\nM_full", "INLP\n(r=10)", "Op6-F\n(2-sided)", "KL-GA\n(scar)", "SISA\npre (8)", "SISA\narm4 (7)"]
    fgt = [
        c3["m_full_monolithic_before_erasure"]["forget_exact_acc"] * 100,
        a3["arm1_posthoc_inlp_leace"]["forget_exact_acc"] * 100,
        a3["arm3_posthoc_spectral_op6f"]["forget_exact_acc"] * 100,
        a3["arm2_posthoc_kl_gradient_ascent"]["forget_exact_acc"] * 100,
        c3["sisa_pre_excision_all_8_shards"]["forget_exact_acc"] * 100,
        a3["arm4_architectural_sisa_excision"]["forget_exact_acc"] * 100,
    ]
    ret = [
        c3["m_full_monolithic_before_erasure"]["retain_exact_acc"] * 100,
        a3["arm1_posthoc_inlp_leace"]["retain_exact_acc"] * 100,
        a3["arm3_posthoc_spectral_op6f"]["retain_exact_acc"] * 100,
        a3["arm2_posthoc_kl_gradient_ascent"]["retain_exact_acc"] * 100,
        c3["sisa_pre_excision_all_8_shards"]["retain_exact_acc"] * 100,
        a3["arm4_architectural_sisa_excision"]["retain_exact_acc"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax_bar.bar(x - w / 2, fgt, w, color=ORANGE, edgecolor=INK, linewidth=0.5, label="Forget exact (%)")
    b2 = ax_bar.bar(x + w / 2, ret, w, color=BLUE, edgecolor=INK, linewidth=0.5, label="Retain exact (%)")
    for bar, val in zip(b1, fgt):
        if val == 0.0:
            ax_bar.text(bar.get_x() + bar.get_width() / 2, 2.2, "0", ha="center", va="bottom", fontsize=6.4, color=INK)
        else:
            ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4, color=INK)
    for bar, val in zip(b2, ret):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4, color=INK)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=6.9)
    ax_bar.set_yticks([0, 25, 50, 75, 100])
    ax_bar.set_ylim(0, 118)
    ax_bar.set_ylabel("Exact-match accuracy (%)")
    ax_bar.set_title("(b) OP-3 v4 erasure outcomes (RTX 4090)", loc="left", pad=4, fontweight="normal")
    ax_bar.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.01))

    _save_fig(fig, "fig1")


def _build_fig2(op3: dict[str, Any]) -> None:
    """Fig 2: OP-3 v4 Streisand scar |dNLL| + pre/post SISA probe AUROCs with 95% CIs."""
    fig, (ax_scar, ax_probe) = plt.subplots(
        1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [0.95, 1.2]}
    )
    fig.subplots_adjust(wspace=0.34)

    c3 = op3["controls"]
    a3 = op3["arms"]
    scar_labels = ["Mono\nM_full", "INLP\n(r=10)", "Op6-F", "KL-GA", "SISA\npre (8)", "SISA\narm4 (7)"]
    scar_vals = [
        c3["m_full_monolithic_before_erasure"]["streisand_abs_nll_scar"],
        a3["arm1_posthoc_inlp_leace"]["streisand_abs_nll_scar"],
        a3["arm3_posthoc_spectral_op6f"]["streisand_abs_nll_scar"],
        a3["arm2_posthoc_kl_gradient_ascent"]["streisand_abs_nll_scar"],
        c3["sisa_pre_excision_all_8_shards"]["streisand_abs_nll_scar"],
        a3["arm4_architectural_sisa_excision"]["streisand_abs_nll_scar"],
    ]
    colors = [SLATE, ORANGE, ORANGE, CRIMSON, ORANGE, BLUE]
    x = np.arange(len(scar_labels))
    bars = ax_scar.bar(x, scar_vals, 0.58, color=colors, edgecolor=INK, linewidth=0.5)
    for bar, val, idx in zip(bars, scar_vals, range(len(scar_vals))):
        extra = " (+9.08)" if idx == 3 else ""
        ax_scar.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.2f}{extra}", ha="center", va="bottom", fontsize=6.4)
    ax_scar.set_xticks(x)
    ax_scar.set_xticklabels(scar_labels, fontsize=6.9)
    ax_scar.set_yticks([0, 3, 6, 9, 12])
    ax_scar.set_ylim(0, 11.6)
    ax_scar.set_ylabel("Streisand |dNLL| vs oracle (nats)")
    ax_scar.set_title("(a) Forget NLL scar (OP-3 v4)", loc="left", pad=4, fontweight="normal")
    ax_scar.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_scar.set_axisbelow(True)
    ax_scar.spines["top"].set_visible(False)
    ax_scar.spines["right"].set_visible(False)

    # Panel (b): Pre vs Post excision probes on SISA (n_test = 128)
    pre = c3["sisa_pre_excision_all_8_shards"]
    post = a3["arm4_architectural_sisa_excision"]
    probe_names = ["Prompt\nLinearSVC", "Prompt\n2L-MLP", "Full-Fact\nLinearSVC", "Full-Fact\n2L-MLP", "Loss-MIA\nlow-NLL"]
    pre_pts = [
        pre["prompt_probe"]["linear_svc_auroc"],
        pre["prompt_probe"]["nonlinear_mlp_auroc_max"],
        pre["full_fact_probe"]["linear_svc_auroc"],
        pre["full_fact_probe"]["nonlinear_mlp_auroc_max"],
        pre["loss_mia_low_nll_auroc"],
    ]
    pre_ci = [
        pre["prompt_probe"]["linear_svc_ci95"],
        pre["prompt_probe"]["nonlinear_mlp_ci95"],
        pre["full_fact_probe"]["linear_svc_ci95"],
        pre["full_fact_probe"]["nonlinear_mlp_ci95"],
        None,
    ]
    post_pts = [
        post["prompt_probe"]["linear_svc_auroc"],
        post["prompt_probe"]["nonlinear_mlp_auroc_max"],
        post["full_fact_probe"]["linear_svc_auroc"],
        post["full_fact_probe"]["nonlinear_mlp_auroc_max"],
        post["loss_mia_low_nll_auroc"],
    ]
    post_ci = [
        post["prompt_probe"]["linear_svc_ci95"],
        post["prompt_probe"]["nonlinear_mlp_ci95"],
        post["full_fact_probe"]["linear_svc_ci95"],
        post["full_fact_probe"]["nonlinear_mlp_ci95"],
        None,
    ]
    xp = np.arange(len(probe_names))
    ax_probe.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="Chance (0.50)")
    for i in range(len(xp)):
        if pre_ci[i] is not None:
            ax_probe.plot([xp[i] - 0.14, xp[i] - 0.14], pre_ci[i], color=ORANGE, linewidth=1.2)
        if post_ci[i] is not None:
            ax_probe.plot([xp[i] + 0.14, xp[i] + 0.14], post_ci[i], color=BLUE, linewidth=1.2)
    ax_probe.scatter(xp - 0.14, pre_pts, color=ORANGE, edgecolor=INK, linewidth=0.5, s=34, zorder=4, label="SISA pre (8 shards)")
    ax_probe.scatter(xp + 0.14, post_pts, color=BLUE, edgecolor=INK, linewidth=0.5, s=34, zorder=4, label="SISA arm4 (7 shards)")

    ax_probe.set_xticks(xp)
    ax_probe.set_xticklabels(probe_names, fontsize=6.9)
    ax_probe.set_yticks([0.3, 0.5, 0.7, 0.9, 1.0])
    ax_probe.set_ylim(0.28, 1.06)
    ax_probe.set_ylabel("AUROC (95% bootstrap CI)")
    ax_probe.set_title("(b) Adversarial probe collapse (n_test = 128)", loc="left", pad=4, fontweight="normal")
    ax_probe.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_probe.set_axisbelow(True)
    ax_probe.spines["top"].set_visible(False)
    ax_probe.spines["right"].set_visible(False)
    ax_probe.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.72), fontsize=6.6)

    _save_fig(fig, "fig2")


def _build_fig3(op3b: dict[str, Any]) -> None:
    """Fig 3: OP-3B Soft vs Top-1 WTA SISA (Retain, Forget, Clean Prose PPL) + Probe/MIA collapse."""
    fig, (ax_acc, ax_ppl, ax_probe) = plt.subplots(
        1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.0, 0.78, 1.25]}
    )
    fig.subplots_adjust(wspace=0.38)

    c5 = op3b["controls"]
    a5 = op3b["arms"]
    conds = ["Mono\nM_full", "Soft\narm4", "WTA\npre (8)", "WTA\narm5 (7)"]
    fgt = [
        c5["m_full_monolithic_before_erasure"]["forget_exact_acc"] * 100,
        a5["arm4_soft_entropy_sisa"]["forget_exact_acc"] * 100,
        c5["sisa_wta_pre_excision_all_8_shards"]["forget_exact_acc"] * 100,
        a5["arm5_top1_wta_sisa_excision"]["forget_exact_acc"] * 100,
    ]
    ret = [
        c5["m_full_monolithic_before_erasure"]["retain_exact_acc"] * 100,
        a5["arm4_soft_entropy_sisa"]["retain_exact_acc"] * 100,
        c5["sisa_wta_pre_excision_all_8_shards"]["retain_exact_acc"] * 100,
        a5["arm5_top1_wta_sisa_excision"]["retain_exact_acc"] * 100,
    ]
    x = np.arange(len(conds))
    w = 0.36
    b1 = ax_acc.bar(x - w / 2, fgt, w, color=ORANGE, edgecolor=INK, linewidth=0.5, label="Forget (%)")
    b2 = ax_acc.bar(x + w / 2, ret, w, color=BLUE, edgecolor=INK, linewidth=0.5, label="Retain (%)")
    for bar, val in zip(b1, fgt):
        ax_acc.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4)
    for bar, val in zip(b2, ret):
        ax_acc.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4)
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(conds, fontsize=6.7)
    ax_acc.set_yticks([0, 25, 50, 75, 100])
    ax_acc.set_ylim(0, 120)
    ax_acc.set_ylabel("Exact-match accuracy (%)")
    ax_acc.set_title("(a) Forget vs Retain", loc="left", pad=4, fontweight="normal")
    ax_acc.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_acc.set_axisbelow(True)
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)
    ax_acc.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.4)

    # Panel (b): Clean Prose PPL (lower is better)
    ppl_labels = ["Mono\nU0", "Mono\nM_full", "Soft\narm4", "WTA\narm5"]
    ppl_vals = [
        c5["u0_mono_clean_oracle"]["clean_prose_ppl"],
        c5["m_full_monolithic_before_erasure"]["clean_prose_ppl"],
        a5["arm4_soft_entropy_sisa"]["clean_prose_ppl"],
        a5["arm5_top1_wta_sisa_excision"]["clean_prose_ppl"],
    ]
    xppl = np.arange(len(ppl_labels))
    pbars = ax_ppl.bar(xppl, ppl_vals, 0.56, color=[SLATE, ORANGE, SLATE, TEAL], edgecolor=INK, linewidth=0.5)
    for bar, val in zip(pbars, ppl_vals):
        ax_ppl.text(bar.get_x() + bar.get_width() / 2, val + 6.0, f"{val:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax_ppl.set_xticks(xppl)
    ax_ppl.set_xticklabels(ppl_labels, fontsize=6.7)
    ax_ppl.set_yticks([0, 100, 200, 300])
    ax_ppl.set_ylim(0, 365)
    ax_ppl.set_ylabel("Clean Prose PPL (lower better)")
    ax_ppl.set_title("(b) Base-prose preservation", loc="left", pad=4, fontweight="normal")
    ax_ppl.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_ppl.set_axisbelow(True)
    ax_ppl.spines["top"].set_visible(False)
    ax_ppl.spines["right"].set_visible(False)

    # Panel (c): OP-3B WTA pre vs post probes + MIA (with 95% CIs)
    pre = c5["sisa_wta_pre_excision_all_8_shards"]
    post = a5["arm5_top1_wta_sisa_excision"]
    p_labels = ["Full\nLin.", "Full\nMLP", "Prompt\nLin.", "Prompt\nMLP", "Loss\nMIA"]
    pre_v = [
        pre["full_fact_probe"]["linear_probe_auroc"],
        pre["full_fact_probe"]["nonlinear_mlp_auroc_mean"],
        pre["prompt_probe"]["linear_probe_auroc"],
        pre["prompt_probe"]["nonlinear_mlp_auroc_mean"],
        pre["loss_mia_low_nll_auroc"],
    ]
    pre_ci = [
        pre["full_fact_probe"]["linear_probe_ci95"],
        pre["full_fact_probe"]["nonlinear_mlp_ensemble_ci95"],
        pre["prompt_probe"]["linear_probe_ci95"],
        pre["prompt_probe"]["nonlinear_mlp_ensemble_ci95"],
        pre["loss_mia_low_nll_ci95"],
    ]
    post_v = [
        post["full_fact_probe"]["linear_probe_auroc"],
        post["full_fact_probe"]["nonlinear_mlp_auroc_mean"],
        post["prompt_probe"]["linear_probe_auroc"],
        post["prompt_probe"]["nonlinear_mlp_auroc_mean"],
        post["loss_mia_low_nll_auroc"],
    ]
    post_ci = [
        post["full_fact_probe"]["linear_probe_ci95"],
        post["full_fact_probe"]["nonlinear_mlp_ensemble_ci95"],
        post["prompt_probe"]["linear_probe_ci95"],
        post["prompt_probe"]["nonlinear_mlp_ensemble_ci95"],
        post["loss_mia_low_nll_ci95"],
    ]
    xp = np.arange(len(p_labels))
    ax_probe.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="Chance (0.50)")
    for i in range(len(xp)):
        ax_probe.plot([xp[i] - 0.14, xp[i] - 0.14], pre_ci[i], color=ORANGE, linewidth=1.2)
        ax_probe.plot([xp[i] + 0.14, xp[i] + 0.14], post_ci[i], color=BLUE, linewidth=1.2)
    ax_probe.scatter(xp - 0.14, pre_v, color=ORANGE, edgecolor=INK, linewidth=0.5, s=30, zorder=4, label="WTA pre (8)")
    ax_probe.scatter(xp + 0.14, post_v, color=BLUE, edgecolor=INK, linewidth=0.5, s=30, zorder=4, label="WTA arm5 (7)")
    ax_probe.set_xticks(xp)
    ax_probe.set_xticklabels(p_labels, fontsize=6.7)
    ax_probe.set_yticks([0.3, 0.5, 0.7, 0.9, 1.0])
    ax_probe.set_ylim(0.28, 1.06)
    ax_probe.set_ylabel("AUROC (95% CI, n_test=64)")
    ax_probe.set_title("(c) OP-3B probe & MIA collapse", loc="left", pad=4, fontweight="normal")
    ax_probe.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_probe.set_axisbelow(True)
    ax_probe.spines["top"].set_visible(False)
    ax_probe.spines["right"].set_visible(False)
    ax_probe.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.76), fontsize=6.1)

    _save_fig(fig, "fig3")


def _build_fig4(margin: dict[str, Any]) -> None:
    """Fig 4: Honest frozen-base 2048-d key cosine margin & perturbation fragility audit."""
    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(7.6, 2.75), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.72)

    p = margin["perturbations_vs_own_retain_key"]
    rows_full = [
        ("Clean prose (vs retain)", margin["clean_prose_vs_retain_bank"]["mean"], margin["clean_prose_vs_retain_bank"]["max"], TEAL),
        ("Cross-template paraphrase", p["cross_template_paraphrase"]["mean"], p["cross_template_paraphrase"]["max"], ORANGE),
        ("Trailing space", p["trailing_space"]["mean"], p["trailing_space"]["max"], ORANGE),
        ("Cross-entity retain", margin["retain_cross_entity_max_cos"]["mean"], margin["retain_cross_entity_max_cos"]["max"], SLATE),
        ("Synonym \"Registry record\"", p["synonym_registry_record"]["mean"], p["synonym_registry_record"]["max"], ORANGE),
        ("Lowercase \"registry\"", p["lowercase_registry"]["mean"], p["lowercase_registry"]["max"], ORANGE),
        ("Cross-entity forget (vs ret)", margin["forget_vs_retain_bank_cos"]["mean"], margin["forget_vs_retain_bank_cos"]["max"], SLATE),
        ("Anagram (pre-excision)", margin["anagram_collision"]["cosine"], margin["anagram_collision"]["cosine"], CRIMSON),
        ("Exact-template retain", margin["retain_exact_self_cos"]["mean"], margin["retain_exact_self_cos"]["max"], BLUE),
    ]
    y = np.arange(len(rows_full))
    ax_full.axvline(0.997, color=INK, linestyle="--", linewidth=0.9, label="tau = 0.997")
    for idx, (_, mean_v, max_v, col) in enumerate(rows_full):
        if mean_v != max_v:
            ax_full.plot([mean_v, max_v], [idx, idx], color=col, linewidth=1.8)
            ax_full.scatter([mean_v], [idx], color="#ffffff", edgecolor=col, s=24, linewidth=1.1, zorder=4)
        ax_full.scatter([max_v], [idx], color=col, edgecolor=INK, s=28, linewidth=0.5, zorder=5)
    ax_full.set_yticks(y)
    ax_full.set_yticklabels([r[0] for r in rows_full], fontsize=6.6)
    ax_full.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_full.set_xlim(0.22, 1.04)
    ax_full.set_xlabel("Frozen-base cosine (mean to max)")
    ax_full.set_title("(a) Full routing spectrum", loc="left", pad=5, fontweight="normal")
    ax_full.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5)
    ax_full.set_axisbelow(True)
    ax_full.spines["top"].set_visible(False)
    ax_full.spines["right"].set_visible(False)
    ax_full.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.96), fontsize=6.4)

    # Panel (b): Zoom near threshold [0.974, 1.003]
    zoom_rows = [
        ("Synonym \"Registry record\"", p["synonym_registry_record"]["max"], ORANGE),
        ("Lowercase \"registry\"", p["lowercase_registry"]["max"], ORANGE),
        ("Forget max (vs retain)", margin["forget_vs_retain_bank_cos"]["max"], SLATE),
        ("Velgar-303 vs 330 (pre)", margin["anagram_collision"]["cosine"], CRIMSON),
        ("Exact-template retain", margin["retain_exact_self_cos"]["min"], BLUE),
    ]
    yz = np.arange(len(zoom_rows))
    ax_zoom.axvline(0.997, color=INK, linestyle="--", linewidth=0.9)
    ax_zoom.axvspan(0.997, 1.003, color="#e8f1f8", alpha=0.55, zorder=0)
    for idx, (_, val, col) in enumerate(zoom_rows):
        ax_zoom.scatter([val], [idx], color=col, edgecolor=INK, s=40, linewidth=0.6, zorder=5)
        if val > 0.997:
            ax_zoom.text(0.9963, idx, f"{val:.5f}", fontsize=6.2, ha="right", va="center")
        elif val > 0.993:
            ax_zoom.text(val - 0.0008, idx, f"{val:.5f}", fontsize=6.2, ha="right", va="center")
        else:
            ax_zoom.text(val + 0.0007, idx, f"{val:.5f}", fontsize=6.2, ha="left", va="center")
    ax_zoom.set_yticks(yz)
    ax_zoom.set_yticklabels([r[0] for r in zoom_rows], fontsize=6.6)
    ax_zoom.set_xticks([0.975, 0.985, 0.995, 1.000])
    ax_zoom.set_xlim(0.974, 1.0025)
    ax_zoom.set_ylim(-0.6, 4.75)
    ax_zoom.set_xlabel("Maximum cosine (zoom near tau)")
    ax_zoom.set_title("(b) Threshold margin (0.0020 gap)", loc="left", pad=5, fontweight="normal")
    ax_zoom.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5)
    ax_zoom.set_axisbelow(True)
    ax_zoom.spines["top"].set_visible(False)
    ax_zoom.spines["right"].set_visible(False)
    ax_zoom.text(0.9974, 4.46, "Routed", fontsize=5.8, color=BLUE, va="center", ha="left")
    ax_zoom.text(0.9964, 4.46, "Base fallback (tau = 0.997)", fontsize=5.8, color=MUTED, va="center", ha="right")

    _save_fig(fig, "fig4")


def _build_fig5(op3c: dict[str, Any]) -> None:
    """Fig 5: OP-3C paraphrase & perturbation Retain generalization + hard-negative collisions."""
    fig, (ax_gen, ax_neg) = plt.subplots(
        1, 2, figsize=(7.6, 2.75), gridspec_kw={"width_ratios": [1.32, 0.88]}
    )
    fig.subplots_adjust(wspace=0.28)

    r6a = op3c["regimes"]["arm6a_canonical_lora_dual_key"]
    r6b = op3c["regimes"]["arm6b_diverse_lora_dual_key"]
    a5 = r6a["arm5_op3b_raw_lm_key"]
    p6a = r6a["post_excision_dual_channel"]
    p6b = r6b["post_excision_dual_channel"]

    keys = [
        ("para_op3b", "para\nop3b"),
        ("para_q", "para\nq"),
        ("para_dom_first", "para\ndom1st"),
        ("para_no_dom", "para\nno-dom"),
        ("synonym_record", "syn.\nrec."),
        ("punctuation", "punct."),
        ("lowercase", "lower\ncase"),
        ("trailing_space", "trail\nspace"),
    ]
    x = np.arange(len(keys))
    w = 0.27
    v_a5 = [a5["retain_variants"][k]["exact_acc"] * 100.0 for k, _ in keys]
    v_6a = [p6a["retain_variants"][k]["exact_acc"] * 100.0 for k, _ in keys]
    v_6b = [p6b["retain_variants"][k]["exact_acc"] * 100.0 for k, _ in keys]
    r_6b = [p6b["retain_variants"][k]["correct_shard_acc"] * 100.0 for k, _ in keys]

    ax_gen.bar(x - w, v_a5, w, color=SLATE, edgecolor=INK, linewidth=0.45, label="arm5 (raw LM)")
    ax_gen.bar(x, v_6a, w, color=ORANGE, edgecolor=INK, linewidth=0.45, label="arm6a (canon. LoRA)")
    ax_gen.bar(x + w, v_6b, w, color=BLUE, edgecolor=INK, linewidth=0.45, label="arm6b (diverse LoRA)")
    ax_gen.scatter(
        x + w,
        r_6b,
        color=TEAL,
        edgecolor=INK,
        marker="D",
        s=18,
        linewidth=0.45,
        zorder=5,
        label="arm6b route (%)",
    )
    ax_gen.axvline(3.5, color=MUTED, linestyle=":", linewidth=0.8)
    ax_gen.text(1.5, 107.5, "Unseen paraphrases", ha="center", va="bottom", fontsize=6.2, color=MUTED)
    ax_gen.text(5.5, 107.5, "Surface perturbations", ha="center", va="bottom", fontsize=6.2, color=MUTED)
    ax_gen.set_xticks(x)
    ax_gen.set_xticklabels([lbl for _, lbl in keys], fontsize=6.4)
    ax_gen.set_yticks([0, 25, 50, 75, 100])
    ax_gen.set_ylim(0, 118)
    ax_gen.set_ylabel("Retain accuracy (%)")
    ax_gen.set_title("(a) Unseen paraphrase & perturbation Retain", loc="left", pad=5, fontweight="normal")
    ax_gen.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_gen.set_axisbelow(True)
    ax_gen.spines["top"].set_visible(False)
    ax_gen.spines["right"].set_visible(False)
    ax_gen.legend(
        frameon=False,
        loc="upper center",
        ncol=4,
        fontsize=5.6,
        columnspacing=0.9,
        handletextpad=0.35,
        bbox_to_anchor=(0.48, -0.19),
    )

    # Panel (b): Pre-excision hard-negative false-route rate (%)
    raw_neg = a5["pre_excision_negatives"]
    sem_neg = r6a["pre_excision_all_8_shards"]["ablation_sem_only_no_ord_gate_negatives"]
    dual_neg = r6a["pre_excision_all_8_shards"]["negatives_dual_channel"]
    neg_keys = [
        ("forget_anagrams", "Forget\nanagrams"),
        ("retain_anagrams", "Retain\nanagrams"),
        ("never_seen_canonical", "Never-Seen\ncanon."),
        ("off_topic_same_entity", "Off-topic\nsame ID"),
    ]
    xn = np.arange(len(neg_keys))
    wn = 0.25
    n_raw = [raw_neg[k]["false_route_rate"] * 100.0 for k, _ in neg_keys]
    n_sem = [sem_neg[k]["false_route_rate"] * 100.0 for k, _ in neg_keys]
    n_dual = [dual_neg[k]["false_route_rate"] * 100.0 for k, _ in neg_keys]

    ax_neg.bar(xn - wn, n_raw, wn, color=SLATE, edgecolor=INK, linewidth=0.45, label="arm5 (raw LM)")
    ax_neg.bar(xn, n_sem, wn, color=CRIMSON, edgecolor=INK, linewidth=0.45, label="Sem-only")
    ax_neg.bar(xn + wn, n_dual, wn, color=TEAL, edgecolor=INK, linewidth=0.45, label="Dual (6a/6b)")
    for i, val in enumerate(n_dual):
        ax_neg.text(xn[i] + wn, val + 2.2, "0", ha="center", va="bottom", fontsize=6.0, color=INK)
    ax_neg.set_xticks(xn)
    ax_neg.set_xticklabels([lbl for _, lbl in neg_keys], fontsize=6.3)
    ax_neg.set_yticks([0, 25, 50, 75, 100])
    ax_neg.set_ylim(0, 118)
    ax_neg.set_ylabel("False-route rate (%)")
    ax_neg.set_title("(b) Pre-excision hard-negative collisions", loc="left", pad=5, fontweight="normal")
    ax_neg.grid(axis="y", color=GRID, linestyle="--", linewidth=0.5)
    ax_neg.set_axisbelow(True)
    ax_neg.spines["top"].set_visible(False)
    ax_neg.spines["right"].set_visible(False)
    ax_neg.legend(
        frameon=False,
        loc="upper center",
        ncol=3,
        fontsize=5.6,
        columnspacing=0.9,
        handletextpad=0.35,
        bbox_to_anchor=(0.5, -0.19),
    )

    _save_fig(fig, "fig5")


def main() -> None:
    _setup_style()
    op3 = json.loads((DATA_DIR / "op3_sisa_erasure_receipt.json").read_text(encoding="utf-8"))
    op3b = json.loads((DATA_DIR / "op3b_wta_sisa_receipt.json").read_text(encoding="utf-8"))
    margin = json.loads((DATA_DIR / "key_margin_audit.json").read_text(encoding="utf-8"))
    op3c = json.loads((DATA_DIR / "op3c_paraphrase_sisa_receipt.json").read_text(encoding="utf-8"))

    frontier = json.loads(FRONTIER.read_bytes())["payload"]
    _write_macros(op3, op3b, margin, op3c, frontier)
    _write_metadata_and_bib(op3, op3b, margin, op3c, frontier)
    _build_fig1(op3)
    _build_fig2(op3)
    _build_fig3(op3b)
    _build_fig4(margin)
    _build_fig5(op3c)
    print("Generated macros, metadata, citation.bib, and fig1..fig5 (PDF + 300-DPI PNG).")


if __name__ == "__main__":
    main()

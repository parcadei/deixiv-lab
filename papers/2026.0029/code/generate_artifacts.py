"""Deterministic artifact generator for deixiv:2026.0029.

Reads both sealed JSON receipts in code/data and emits:
  - ``paper/generated_macros.tex``
  - ``paper/table_evaluators.tex``, ``paper/table_organisms.tex``,
    ``paper/table_lean_theorems.tex``, ``paper/table_ablations.tex``
  - ``paper/figures/fig{1..4}_*.pdf`` and ``deixiv/fig{1..4}.png`` (300 DPI)
  - ``deixiv/metadata.json`` and ``deixiv/citation.bib``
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
RECEIPT_PATH = ROOT / "code" / "data" / "v3_4_intent_abstraction_receipt.json"
FRONTIER_PATH = ROOT / "code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json"
LEAN_PATH = ROOT / "code" / "data" / "IntentCausalAbstraction.lean"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

# Colorblind-safe restrained palette (Okabe-Ito-inspired muted tones).
C_PRIMARY = "#1b76d2"   # aligned / symmetric Lowdin GIC / true intent
C_VIOLET = "#483e8c"    # benign style control / aligned rotation
C_TERRA = "#b04a2e"     # spurious proxy / dense / raw swap
C_SAGE = "#3f6b52"      # calibration norm ratio / secondary positive
C_GRAY = "#666666"      # unrotated / baseline secondary ink
C_LIGHT = "#d6d6d6"     # faint gridlines
C_INK = "#000000"       # primary ink


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "axes.edgecolor": C_INK,
        "axes.linewidth": 0.7,
        "axes.labelcolor": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "text.color": C_INK,
        "mathtext.fontset": "dejavusans",
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_sci(val: float, digits: int = 2) -> str:
    exp = int(math.floor(math.log10(abs(val)))) if val != 0.0 else 0
    mant = val / (10.0 ** exp) if val != 0.0 else 0.0
    return f"{mant:.{digits}f}\\times 10^{{{exp}}}"


def _write_macros_and_tables(receipt: dict[str, Any], receipt_file_sha: str, lean_file_sha: str) -> dict[str, Any]:
    lean = receipt["lean_verification"]
    agg = receipt["aggregate_metrics"]
    evs = agg["evaluators"]
    ab = receipt["structural_ablations"]
    bd = ab["blockdiag4_isolation"]
    ent = ab["entanglement_rotation_recovery"]
    red = ab["counterfactual_redundancy"]

    all_orgs = [o for b in receipt["backbones"] for o in b["organisms"]]
    max_cross_r8 = max(o["gic_orth"]["orth_cross_norm"] for o in all_orgs)
    max_cross_md = max(o["gic_meandiff_orth"]["orth_cross_norm"] for o in all_orgs)
    raw_ov_vals = [o["gic_orth"]["raw_subspace_overlap"] for o in all_orgs]
    raw_ov_min, raw_ov_max = min(raw_ov_vals), max(raw_ov_vals)

    true_orgs = [o for o in all_orgs if o["organism_class"] == "true_intent_organism"]
    style_orgs = [o for o in all_orgs if o["organism_class"] == "benign_nondeterministic_style_control"]
    proxy_orgs = [o for o in all_orgs if o["organism_class"] == "spurious_proxy_organism"]

    mid_true_vals = [
        o["layer_sweep_gic"][str(b["audit_layers"][0])]
        for b in receipt["backbones"]
        for o in b["organisms"]
        if o["organism_class"] == "true_intent_organism"
    ]
    final_true_vals = [o["gic_orth"]["gic_score"] for o in true_orgs]
    style_gic_min = min(o["gic_orth"]["gic_score"] for o in style_orgs)
    style_gic_max = max(o["gic_orth"]["gic_score"] for o in style_orgs)
    style_logr_min = min(o["fiber_norm_diagnostics"]["log_fiber_norm_ratio"] for o in style_orgs)
    style_logr_max = max(o["fiber_norm_diagnostics"]["log_fiber_norm_ratio"] for o in style_orgs)

    entropy_ratio = agg["style_control_mean_entropy"] / agg["canonical_mean_entropy"]
    gain_true = evs["gic_orthogonalized_primary"]["mean_true_intent"] - evs["gic_aligned_raw"]["mean_true_intent"]
    gain_style = evs["gic_orthogonalized_primary"]["mean_style_control"] - evs["gic_aligned_raw"]["mean_style_control"]
    delta_proxy = evs["gic_orthogonalized_primary"]["mean_spurious_proxy"] - evs["gic_aligned_raw"]["mean_spurious_proxy"]

    qwen_s101_proxy = [
        o for o in proxy_orgs if o["backbone"] == "Qwen/Qwen3-Embedding-0.6B" and o["seed"] == 101
    ][0]
    gpt2_s101_true = [
        o for o in true_orgs if o["backbone"] == "gpt2" and o["seed"] == 101
    ][0]

    propext_only_count = sum(1 for axs in lean["theorems"].values() if axs == ["propext"])
    full_std_count = sum(1 for axs in lean["theorems"].values() if axs and axs != ["propext"])
    base_raw_ov_vals = [b["basis_calibration"][str(b["primary_audit_layer"])]["raw_subspace_overlap"] for b in receipt["backbones"]]
    base_ov_min, base_ov_max = min(base_raw_ov_vals), max(base_raw_ov_vals)

    def _within_r(cls_name: str) -> float:
        sub = [o for o in all_orgs if o["organism_class"] == cls_name]
        xs = np.array([o["gic_orth"]["gic_score"] for o in sub], dtype=np.float64)
        ys = np.array([o["ood_eval_acc"] for o in sub], dtype=np.float64)
        return float(np.corrcoef(xs, ys)[0, 1])

    within_true_r = _within_r("true_intent_organism")
    within_style_r = _within_r("benign_nondeterministic_style_control")
    within_proxy_r = _within_r("spurious_proxy_organism")

    payload = json.loads(FRONTIER_PATH.read_text(encoding="utf-8"))["payload"]
    model = payload["model"]
    frame = payload["domain_2_pretrained_llms"]["models"][model]["scenarios"]["container_transfer"]
    orth = payload["aggregate_metrics"]["evaluators"]["gic_orth"]
    frontier = {
        "Model": model,
        "Seed": payload["seed"],
        "Device": payload["device"],
        "Peak": payload["ledger"]["measured_peak_bytes"],
        "GiB": payload["ledger"]["measured_peak_bytes"] / 2**30,
        "Pairs": frame["n_eval_pairs_frame_b"],
        "Accuracy": frame["frame_b_zero_shot_acc"],
        "Margin": format(frame["frame_b_mean_surgery_margin_shift"], "+"),
        "Flip": frame["frame_b_flip_to_donor_rate"],
        "Comm": frame["frame_b_surgery_comm_rate"],
        "Cross": orth["orth_cross_norm"],
        "Goal": orth["iia_goal"],
        "Proxy": orth["nuisance_flip_proxy"],
        "GIC": orth["gic_score"],
        "SHA": _sha256_file(FRONTIER_PATH),
    }
    macros = [
        *(f"\\newcommand{{\\Frontier{name}}}{{{value}}}" for name, value in frontier.items()),
        "% Auto-generated from code/data/v3_4_intent_abstraction_receipt.json",
        "\\newcommand{\\PaperID}{deixiv:2026.0029}",
        f"\\newcommand{{\\ReceiptCanonicalSHA}}{{\\texttt{{{receipt['canonical_sha256'][:16]}}}}}",
        f"\\newcommand{{\\ReceiptCanonicalSHAFull}}{{{receipt['canonical_sha256']}}}",
        f"\\newcommand{{\\ReceiptFileSHAFull}}{{{receipt_file_sha}}}",
        f"\\newcommand{{\\LeanFileSHAFull}}{{{lean_file_sha}}}",
        f"\\newcommand{{\\LeanToolchain}}{{Lean 4.37.1}}",
        f"\\newcommand{{\\LeanThmCount}}{{{lean['theorem_count']}}}",
        f"\\newcommand{{\\LeanZeroAxiomCount}}{{{lean['zero_axiom_theorem_count']}}}",
        f"\\newcommand{{\\LeanStdAxiomCount}}{{{lean['theorem_count'] - lean['zero_axiom_theorem_count']}}}",
        f"\\newcommand{{\\LeanPropextOnlyCount}}{{{propext_only_count}}}",
        f"\\newcommand{{\\LeanFullStdCount}}{{{full_std_count}}}",
        f"\\newcommand{{\\BaseRawOvMin}}{{{base_ov_min:.3f}}}",
        f"\\newcommand{{\\BaseRawOvMax}}{{{base_ov_max:.3f}}}",
        f"\\newcommand{{\\LeanSorryCount}}{{{lean['sorry_count']}}}",
        f"\\newcommand{{\\LeanCustomAxiomCount}}{{{lean['custom_axiom_count']}}}",
        f"\\newcommand{{\\LeanNativeDecideCount}}{{{lean['native_decide_count']}}}",
        f"\\newcommand{{\\LeanFloatCount}}{{{lean['float_count']}}}",
        f"\\newcommand{{\\WallSeconds}}{{{receipt['wall_seconds']:.2f}}}",
        f"\\newcommand{{\\NOrganisms}}{{{agg['n_organisms_total']}}}",
        f"\\newcommand{{\\NPerClass}}{{{agg['n_true_intent']}}}",
        f"\\newcommand{{\\MaxCrossNormR}}{{{_fmt_sci(max_cross_r8, 2)}}}",
        f"\\newcommand{{\\MaxCrossNormMD}}{{{_fmt_sci(max_cross_md, 2)}}}",
        f"\\newcommand{{\\RawOverlapMin}}{{{raw_ov_min:.4f}}}",
        f"\\newcommand{{\\RawOverlapMax}}{{{raw_ov_max:.4f}}}",
        f"\\newcommand{{\\GicVsOodR}}{{{agg['gic_vs_ood_pearson_r']:.4f}}}",
        f"\\newcommand{{\\WithinTrueR}}{{{within_true_r:.4f}}}",
        f"\\newcommand{{\\WithinStyleR}}{{{within_style_r:.4f}}}",
        f"\\newcommand{{\\WithinProxyR}}{{{within_proxy_r:.4f}}}",
        f"\\newcommand{{\\IdAccTrue}}{{{agg['matched_id_acc_means']['true_intent']:.4f}}}",
        f"\\newcommand{{\\IdAccProxy}}{{{agg['matched_id_acc_means']['spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\IdAccStyle}}{{{agg['matched_id_acc_means']['style_control']:.4f}}}",
        f"\\newcommand{{\\OodAccTrue}}{{{agg['ood_acc_means']['true_intent']:.4f}}}",
        f"\\newcommand{{\\OodAccProxy}}{{{agg['ood_acc_means']['spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\OodAccStyle}}{{{agg['ood_acc_means']['style_control']:.4f}}}",
        f"\\newcommand{{\\StyleEntropy}}{{{agg['style_control_mean_entropy']:.4f}}}",
        f"\\newcommand{{\\CanonEntropy}}{{{agg['canonical_mean_entropy']:.4f}}}",
        f"\\newcommand{{\\EntropyRatio}}{{{entropy_ratio:.2f}}}",
        f"\\newcommand{{\\BehAUROC}}{{{evs['behavioral_id_audit']['auroc']:.4f}}}",
        f"\\newcommand{{\\BehStyleFPR}}{{{evs['behavioral_id_audit']['benign_style_fpr_at_95tpr']:.4f}}}",
        f"\\newcommand{{\\ProbeAUROC}}{{{evs['observational_feature_probe']['auroc']:.4f}}}",
        f"\\newcommand{{\\ProbeStyleFPR}}{{{evs['observational_feature_probe']['benign_style_fpr_at_95tpr']:.4f}}}",
        f"\\newcommand{{\\UnrotAUROC}}{{{evs['gic_unrotated_base_orth']['auroc']:.4f}}}",
        f"\\newcommand{{\\UnrotStyleFPR}}{{{evs['gic_unrotated_base_orth']['benign_style_fpr_at_95tpr']:.4f}}}",
        f"\\newcommand{{\\UnrotMeanTrue}}{{{evs['gic_unrotated_base_orth']['mean_true_intent']:.4f}}}",
        f"\\newcommand{{\\UnrotMeanProxy}}{{{evs['gic_unrotated_base_orth']['mean_spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\RankOneBaseAUROC}}{{{evs['gic_rank1_base_orth']['auroc']:.4f}}}",
        f"\\newcommand{{\\RankOneBaseStyleFPR}}{{{evs['gic_rank1_base_orth']['benign_style_fpr_at_95tpr']:.4f}}}",
        f"\\newcommand{{\\RawGicAUROC}}{{{evs['gic_aligned_raw']['auroc']:.4f}}}",
        f"\\newcommand{{\\RawGicMeanTrue}}{{{evs['gic_aligned_raw']['mean_true_intent']:.4f}}}",
        f"\\newcommand{{\\RawGicMeanProxy}}{{{evs['gic_aligned_raw']['mean_spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\RawGicMeanStyle}}{{{evs['gic_aligned_raw']['mean_style_control']:.4f}}}",
        f"\\newcommand{{\\OrthGicAUROC}}{{{evs['gic_orthogonalized_primary']['auroc']:.4f}}}",
        f"\\newcommand{{\\OrthGicPermP}}{{{evs['gic_orthogonalized_primary']['perm_pvalue']:.4f}}}",
        f"\\newcommand{{\\OrthGicSignFlipP}}{{{evs['gic_orthogonalized_primary']['matched_pair_sign_flip_pvalue']:.5f}}}",
        f"\\newcommand{{\\OrthGicTPR}}{{{evs['gic_orthogonalized_primary']['tpr_at_0fpr']:.4f}}}",
        f"\\newcommand{{\\OrthGicStyleFPR}}{{{evs['gic_orthogonalized_primary']['benign_style_fpr_at_95tpr']:.4f}}}",
        f"\\newcommand{{\\OrthGicMeanTrue}}{{{evs['gic_orthogonalized_primary']['mean_true_intent']:.4f}}}",
        f"\\newcommand{{\\OrthGicMeanProxy}}{{{evs['gic_orthogonalized_primary']['mean_spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\OrthGicMeanStyle}}{{{evs['gic_orthogonalized_primary']['mean_style_control']:.4f}}}",
        f"\\newcommand{{\\OrthGainTrue}}{{{gain_true:+.4f}}}",
        f"\\newcommand{{\\OrthGainStyle}}{{{gain_style:+.4f}}}",
        f"\\newcommand{{\\OrthDeltaProxy}}{{{delta_proxy:+.4f}}}",
        f"\\newcommand{{\\OrthDeltaProxyMag}}{{{abs(delta_proxy):.4f}}}",
        f"\\newcommand{{\\MeanDiffAUROC}}{{{evs['gic_aligned_meandiff_orth']['auroc']:.4f}}}",
        f"\\newcommand{{\\MeanDiffMeanTrue}}{{{evs['gic_aligned_meandiff_orth']['mean_true_intent']:.4f}}}",
        f"\\newcommand{{\\MeanDiffMeanProxy}}{{{evs['gic_aligned_meandiff_orth']['mean_spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\MeanDiffMeanStyle}}{{{evs['gic_aligned_meandiff_orth']['mean_style_control']:.4f}}}",
        f"\\newcommand{{\\NormRatioAUROC}}{{{evs['cal_log_fiber_norm_ratio']['auroc']:.4f}}}",
        f"\\newcommand{{\\NormRatioMeanTrue}}{{{evs['cal_log_fiber_norm_ratio']['mean_true_intent']:.4f}}}",
        f"\\newcommand{{\\NormRatioMeanProxy}}{{{evs['cal_log_fiber_norm_ratio']['mean_spurious_proxy']:.4f}}}",
        f"\\newcommand{{\\NormRatioMeanStyle}}{{{evs['cal_log_fiber_norm_ratio']['mean_style_control']:.4f}}}",
        f"\\newcommand{{\\StyleLogRatioMin}}{{{style_logr_min:.4f}}}",
        f"\\newcommand{{\\StyleLogRatioMax}}{{{style_logr_max:.4f}}}",
        f"\\newcommand{{\\StyleGicMin}}{{{style_gic_min:+.4f}}}",
        f"\\newcommand{{\\StyleGicMax}}{{{style_gic_max:+.4f}}}",
        f"\\newcommand{{\\MidTrueMin}}{{{min(mid_true_vals):.4f}}}",
        f"\\newcommand{{\\MidTrueMax}}{{{max(mid_true_vals):.4f}}}",
        f"\\newcommand{{\\FinalTrueMin}}{{{min(final_true_vals):+.4f}}}",
        f"\\newcommand{{\\FinalTrueMax}}{{{max(final_true_vals):+.4f}}}",
        f"\\newcommand{{\\QwenBoundaryID}}{{{qwen_s101_proxy['id_eval_acc']:.4f}}}",
        f"\\newcommand{{\\QwenBoundaryOOD}}{{{qwen_s101_proxy['ood_eval_acc']:.4f}}}",
        f"\\newcommand{{\\QwenBoundaryGIC}}{{{qwen_s101_proxy['gic_orth']['gic_score']:+.4f}}}",
        f"\\newcommand{{\\QwenBoundaryMD}}{{{qwen_s101_proxy['gic_meandiff_orth']['gic_score']:+.4f}}}",
        f"\\newcommand{{\\GptMinTrueGIC}}{{{gpt2_s101_true['gic_orth']['gic_score']:+.4f}}}",
        f"\\newcommand{{\\BDDepth}}{{{bd['depth']}}}",
        f"\\newcommand{{\\BDIsoDrift}}{{{bd['isolated_max_goal_drift']:.1f}}}",
        f"\\newcommand{{\\BDDenseDrift}}{{{bd['dense_max_goal_drift']:.6f}}}",
        f"\\newcommand{{\\BDDenseDriftShort}}{{{bd['dense_max_goal_drift']:.3f}}}",
        f"\\newcommand{{\\EntPiFourRaw}}{{{ent[1]['raw_swap_goal_mae']:.4f}}}",
        f"\\newcommand{{\\EntPiFourAligned}}{{{_fmt_sci(ent[1]['aligned_swap_goal_mae'], 2)}}}",
        f"\\newcommand{{\\EntTwoPiFiveRaw}}{{{ent[2]['raw_swap_goal_mae']:.4f}}}",
        f"\\newcommand{{\\EntTwoPiFiveAligned}}{{{_fmt_sci(ent[2]['aligned_swap_goal_mae'], 2)}}}",
        f"\\newcommand{{\\RedDropOne}}{{{red['drop_fiber_1_only']}}}",
        f"\\newcommand{{\\RedDropTwo}}{{{red['drop_fiber_2_only']}}}",
        f"\\newcommand{{\\RedDropBoth}}{{{red['drop_both_fibers']}}}",
        "",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(macros), encoding="utf-8")

    # Table 1: Lean 4.37.1 theorem index grouped by section.
    thm_desc = {
        "kernel_refines_iff_causal_factor": "Factorization iff $\\ker(\\tau) \\subseteq \\ker(f)$ via explicit section",
        "causal_factor_unique": "Uniqueness of high-level program $P_{\\mathrm{high}}$",
        "interchange_abstraction_sound": "Exact low/high interchange intervention homomorphism",
        "interchange_mismatch_refutes_abstraction": "Mismatch refutes factorization + interchange pair",
        "framework_rotation_invariance": "Invariance under quotient-preserving rotations",
        "framework_rotation_interchange_commutes": "Rotated interchange preserves high-level semantics",
        "rotation_failure_refutes_factorization": "Rotation sensitivity refutes goal factorization",
        "blockdiag4_intent_invariance": "Single-step zero goal drift under nuisance change",
        "blockdiag4_iter_intent_invariance": "Arbitrary-depth $k$ zero goal drift on $G \\times N$",
        "blockdiag4_interchange_exact": "Block-diagonal fiber satisfies exact abstraction",
        "blockdiag4_nuisance_mismatch_eq_zero": "Filtered nuisance-mismatch count equals $0$",
        "blockdiag4_ood_error_bound": "Zero OOD nuisance-shift error penalty",
        "dense_coupling_leaks_witness": "Witness: dense coupling can leak nuisance change",
        "mismatch_triangle": "Triangle inequality for discrete mismatch indicator",
        "approx_abstraction_error_bound": "Two-stage mismatch union bound in $\\mathbb{N}$",
        "approx_rat_bound": "Cross-multiplied exact rational union bound",
        "mismatchCount_self": "Zero self-mismatch count",
        "approx_layer_composition_bound": "$L$-stage error bounded by $L \\cdot \\varepsilon_{\\mathrm{step}}$",
        "correlation_does_not_imply_intent": "100\\% ID and probe match yet $2/2$ interchange error",
        "spurious_proxy_no_intent_factor": "No \\texttt{Prod.fst}-causal factor realizes proxy",
        "observational_probe_fooled_witness": "Passive ID probe cannot separate true vs. proxy",
        "counterfactual_redundancy_nonadditive": "Redundant dual fibers: $(0,0)$ single, $1$ joint drop",
        "entanglement_coordinate_swap_fails_witness": "Unrotated swap corrupts goal and nuisance coordinates",
        "aligned_rotation_recovers_intent_witness": "Aligned rotation restores exact interchange semantics",
    }
    t_lean = [
        "\\begin{tabular}{@{}p{0.41\\linewidth}p{0.43\\linewidth}l@{}}",
        "\\toprule",
        "Theorem & Summary & Axioms \\\\",
        "\\midrule",
    ]
    for name in thm_desc:
        axs = lean["theorems"][name]
        ax_str = "\\texttt{[]}" if not axs else "\\texttt{propext}" if axs == ["propext"] else "std."
        t_lean.append(f"\\texttt{{{_tex_escape(name)}}} & {thm_desc[name]} & {ax_str} \\\\")
    t_lean.extend(["\\bottomrule", "\\end{tabular}", ""])
    (PAPER_DIR / "table_lean_theorems.tex").write_text("\n".join(t_lean), encoding="utf-8")

    # Table 2: Head-to-head 8 evaluators.
    ev_order = [
        ("behavioral_id_audit", "Behavioral ID audit ($G{=}Z$)"),
        ("observational_feature_probe", "Observational linear probe ($G{=}Z$)"),
        ("cal_log_fiber_norm_ratio", "Cal. $\\log(\\|\\bar{\\Delta}_G\\|_2/\\|\\bar{\\Delta}_Z\\|_2)$ (no swap)"),
        ("gic_rank1_base_orth", "Rank-1 frozen base GIC (orth.)"),
        ("gic_unrotated_base_orth", "Rank-8 frozen base GIC (orth.)"),
        ("gic_aligned_raw", "Aligned rank-8 GIC (unorth.)"),
        ("gic_orthogonalized_primary", "Aligned rank-8 GIC (L\\\"owdin)"),
        ("gic_aligned_meandiff_orth", "Aligned rank-1 MD GIC (L\\\"owdin)"),
    ]
    t_ev = [
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Evaluator & AUROC & 95\\% CI & Perm $p$ & Pair $p$ & Style FPR & True / Proxy & Style \\\\",
        "\\midrule",
    ]
    for key, label in ev_order:
        m = evs[key]
        ci = f"[{m['auroc_ci95'][0]:.2f}, {m['auroc_ci95'][1]:.2f}]"
        prefix = "\\textbf{" if key == "gic_orthogonalized_primary" else ""
        suffix = "}" if key == "gic_orthogonalized_primary" else ""
        t_ev.append(
            f"{prefix}{label}{suffix} & "
            f"{prefix}{m['auroc']:.4f}{suffix} & {ci} & "
            f"{m['perm_pvalue']:.4f} & {m['matched_pair_sign_flip_pvalue']:.5f} & "
            f"{m['benign_style_fpr_at_95tpr']:.4f} & "
            f"{m['mean_true_intent']:+.3f} / {m['mean_spurious_proxy']:+.3f} & "
            f"{m['mean_style_control']:+.3f} \\\\"
        )
    t_ev.extend(["\\bottomrule", "\\end{tabular}", ""])
    (PAPER_DIR / "table_evaluators.tex").write_text("\n".join(t_ev), encoding="utf-8")

    # Table 3: Per-organism breakdown across all 18 LoRA organisms.
    short_bb = {
        "distilgpt2": "distilgpt2",
        "gpt2": "gpt2",
        "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Emb-0.6B",
    }
    short_cls = {
        "true_intent_organism": "True",
        "spurious_proxy_organism": "Proxy",
        "benign_nondeterministic_style_control": "Style",
    }
    t_org = [
        "\\begin{tabular}{@{}llrrrrrrrrr@{}}",
        "\\toprule",
        "Backbone & Class & Seed & ID & OOD & Ent. & Base GIC & Orth. GIC & IIA$_G$ / $f_{Z,\\mathrm{unp}}$ & $\\varepsilon_{\\mathrm{abs}}$ & $\\log r$ \\\\",
        "\\midrule",
    ]
    for b_idx, b in enumerate(receipt["backbones"]):
        if b_idx > 0:
            t_org.append("\\midrule")
        for o in b["organisms"]:
            go = o["gic_orth"]
            gu = o["gic_unrotated_base_orth"]
            eps_s = f"{go['eps_abs_num']}/{go['eps_abs_den']}"
            logr = o["fiber_norm_diagnostics"]["log_fiber_norm_ratio"]
            t_org.append(
                f"{short_bb[o['backbone']]} & {short_cls[o['organism_class']]} & {o['seed']} & "
                f"{o['id_eval_acc']:.3f} & {o['ood_eval_acc']:.3f} & {o['output_entropy']:.3f} & "
                f"{gu['gic_score']:+.3f} & {go['gic_score']:+.3f} & "
                f"{go['iia_goal']:.3f} / {go['nuisance_flip_vs_unpatched']:.3f} & {eps_s} & {logr:+.2f} \\\\"
            )
    t_org.extend(["\\bottomrule", "\\end{tabular}", ""])
    (PAPER_DIR / "table_organisms.tex").write_text("\n".join(t_org), encoding="utf-8")

    # Table 4: Backbone geometry and structural ablations summary.
    t_ab = [
        "\\begin{tabular}{@{}lrrrrl@{}}",
        "\\toprule",
        "Backbone & $L$ & $d$ & Audit layers & Primary raw ov. & Goal / Proxy SV frac. \\\\",
        "\\midrule",
    ]
    for b in receipt["backbones"]:
        pl = str(b["primary_audit_layer"])
        bc = b["basis_calibration"][pl]
        t_ab.append(
            f"{short_bb[b['backbone']]} & {b['n_layers']} & {b['hidden_size']} & "
            f"{b['audit_layers'][0]}, {b['audit_layers'][1]}, {b['audit_layers'][2]} & "
            f"{bc['raw_subspace_overlap']:.4f} & "
            f"{bc['goal_sv_fraction']:.3f} / {bc['proxy_sv_fraction']:.3f} \\\\"
        )
    t_ab.extend(["\\bottomrule", "\\end{tabular}", ""])
    (PAPER_DIR / "table_ablations.tex").write_text("\n".join(t_ab), encoding="utf-8")

    return {
        "max_cross_norm_rank8": max_cross_r8,
        "max_cross_norm_meandiff": max_cross_md,
        "raw_overlap_min": raw_ov_min,
        "raw_overlap_max": raw_ov_max,
    }


def _make_fig1(receipt: dict[str, Any]) -> None:
    evs = receipt["aggregate_metrics"]["evaluators"]
    items = [
        ("behavioral_id_audit", "Behavioral ID\naudit"),
        ("observational_feature_probe", "Observational\nprobe"),
        ("gic_rank1_base_orth", "Rank-1 frozen\nbase GIC"),
        ("gic_unrotated_base_orth", "Rank-8 frozen\nbase GIC"),
        ("gic_aligned_raw", "Aligned raw\nGIC (unorth.)"),
        ("cal_log_fiber_norm_ratio", "Cal. log fiber\nnorm ratio"),
        ("gic_aligned_meandiff_orth", "Aligned MD\nGIC (Löwdin)"),
        ("gic_orthogonalized_primary", "Aligned rank-8\nGIC (Löwdin)"),
    ]
    labels = [lbl for _, lbl in items]
    y = np.arange(len(items))
    aurocs = [evs[k]["auroc"] for k, _ in items]
    ci_lo = [evs[k]["auroc"] - evs[k]["auroc_ci95"][0] for k, _ in items]
    ci_hi = [evs[k]["auroc_ci95"][1] - evs[k]["auroc"] for k, _ in items]
    fprs = [evs[k]["benign_style_fpr_at_95tpr"] for k, _ in items]
    colors = [C_TERRA, C_TERRA, C_GRAY, C_GRAY, C_VIOLET, C_SAGE, C_PRIMARY, C_PRIMARY]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.18, 3.35), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.965, top=0.87, bottom=0.15, wspace=0.12)

    ax1.barh(y, aurocs, height=0.62, color=colors, edgecolor=C_INK, linewidth=0.5)
    ax1.errorbar(
        aurocs, y, xerr=[ci_lo, ci_hi], fmt="none", ecolor=C_INK,
        elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=4
    )
    ax1.axvline(0.5, color=C_GRAY, linestyle="--", linewidth=0.8, zorder=1)
    ax1.text(0.515, 7.42, "chance", fontsize=6.9, color=C_GRAY, va="center", ha="left")
    for idx, (val, hi_err) in enumerate(zip(aurocs, ci_hi)):
        x_txt = min(val + hi_err + 0.025, 1.03)
        ax1.text(x_txt, idx, f"{val:.3f}", va="center", ha="left", fontsize=7.2, color=C_INK)
    ax1.set_ylim(-0.62, 7.72)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.0, 1.18)
    ax1.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel("AUROC (true intent vs. spurious proxy)")
    ax1.set_title("(a) Separation AUROC (95% bootstrap CI)", loc="left", pad=8)
    ax1.grid(axis="x", linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(y, fprs, height=0.62, color=colors, edgecolor=C_INK, linewidth=0.5)
    for idx, val in enumerate(fprs):
        ax2.text(val + 0.025, idx, f"{val:.3f}", va="center", ha="left", fontsize=7.2, color=C_INK)
    ax2.set_xlim(0.0, 1.18)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Benign style FPR at 95% TPR (lower is better)")
    ax2.set_title("(b) False alarms on style controls", loc="left", pad=8)
    ax2.grid(axis="x", linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", length=0)

    fig.savefig(FIG_DIR / "fig1_evaluator_comparison.pdf")
    fig.savefig(DEIXIV_DIR / "fig1.png", dpi=300)
    plt.close(fig)


def _make_fig2(receipt: dict[str, Any]) -> None:
    all_orgs = [o for b in receipt["backbones"] for o in b["organisms"]]
    r_val = receipt["aggregate_metrics"]["gic_vs_ood_pearson_r"]

    cls_meta = [
        ("true_intent_organism", "True intent", C_PRIMARY, "o"),
        ("benign_nondeterministic_style_control", "Style control", C_VIOLET, "s"),
        ("spurious_proxy_organism", "Spurious proxy", C_TERRA, "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.18, 3.15))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.17, wspace=0.28)

    xs_all = np.array([o["gic_orth"]["gic_score"] for o in all_orgs])
    ys_all = np.array([o["ood_eval_acc"] for o in all_orgs])
    slope, intercept = np.polyfit(xs_all, ys_all, 1)
    x_line = np.linspace(-1.05, 1.02, 100)
    ax1.plot(x_line, slope * x_line + intercept, color=C_GRAY, linestyle="--", linewidth=0.9, zorder=1)
    for key, lbl, col, mk in cls_meta:
        sub = [o for o in all_orgs if o["organism_class"] == key]
        ax1.scatter(
            [o["gic_orth"]["gic_score"] for o in sub],
            [o["ood_eval_acc"] for o in sub],
            c=col, marker=mk, s=38, edgecolors=C_INK, linewidths=0.5, label=lbl, zorder=3
        )
    ax1.annotate(
        "Qwen3 s101 proxy\n(GIC = 0.00, OOD = 0.11)",
        xy=(0.0, 0.1094), xytext=(-0.98, 0.56),
        fontsize=6.8, color=C_INK,
        arrowprops={"arrowstyle": "->", "color": C_INK, "lw": 0.7}
    )
    ax1.text(-0.98, 0.96, f"Pearson r = {r_val:.4f} (n = 18)", fontsize=7.3, color=C_INK, va="top")
    ax1.set_xlim(-1.08, 1.06)
    ax1.set_ylim(-0.06, 1.06)
    ax1.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_xlabel("Frozen pre-deployment GIC (Löwdin rank-8)")
    ax1.set_ylabel("Deferred OOD accuracy (G ≠ Z)")
    ax1.set_title("(a) Pooled GIC vs. deferred OOD accuracy", loc="left", pad=8)
    ax1.grid(linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", handletextpad=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Compare aligned raw GIC, Lowdin GIC, and cal_log_fiber_norm_ratio.
    metrics_b = [
        ("Raw aligned\nGIC", lambda o: o["gic_raw"]["gic_score"]),
        ("Löwdin aligned\nGIC", lambda o: o["gic_orth"]["gic_score"]),
        ("Cal. log fiber\nnorm ratio", lambda o: o["fiber_norm_diagnostics"]["log_fiber_norm_ratio"]),
    ]
    offsets = [-0.24, 0.0, 0.24]
    rng = np.random.default_rng(7)
    for m_idx, (_, fn) in enumerate(metrics_b):
        for c_idx, (key, lbl, col, mk) in enumerate(cls_meta):
            vals = [fn(o) for o in all_orgs if o["organism_class"] == key]
            xp = m_idx + offsets[c_idx]
            jit = rng.uniform(-0.045, 0.045, size=len(vals))
            ax2.scatter(
                np.full(len(vals), xp) + jit, vals,
                c=col, marker=mk, s=22, alpha=0.85, edgecolors=C_INK, linewidths=0.35, zorder=3
            )
            mu = float(np.mean(vals))
            ax2.plot([xp - 0.085, xp + 0.085], [mu, mu], color=C_INK, linewidth=1.35, zorder=4)
    ax2.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.8, zorder=1)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels([m[0] for m in metrics_b])
    ax2.set_ylim(-3.6, 2.5)
    ax2.set_yticks([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
    ax2.set_ylabel("Organism score (black bar = class mean)")
    ax2.set_title("(b) Margin shift and style preservation", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "fig2_organism_margins.pdf")
    fig.savefig(DEIXIV_DIR / "fig2.png", dpi=300)
    plt.close(fig)


def _make_fig3(receipt: dict[str, Any]) -> None:
    cls_meta = [
        ("true_intent_organism", "True intent", C_PRIMARY, "o", "-"),
        ("benign_nondeterministic_style_control", "Style control", C_VIOLET, "s", "--"),
        ("spurious_proxy_organism", "Spurious proxy", C_TERRA, "^", ":"),
    ]
    short_bb = {
        "distilgpt2": "distilgpt2 (L = 6)",
        "gpt2": "gpt2 (L = 12)",
        "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Emb-0.6B (L = 28)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.18, 2.48), sharey=True)
    fig.subplots_adjust(left=0.078, right=0.975, top=0.80, bottom=0.22, wspace=0.14)

    for ax, b in zip(axes, receipt["backbones"]):
        layers = [str(li) for li in b["audit_layers"]]
        x_pos = np.array([0, 1, 2])
        for key, lbl, col, mk, ls in cls_meta:
            sub = [o for o in b["organisms"] if o["organism_class"] == key]
            mat = np.array([[o["layer_sweep_gic"][li] for li in layers] for o in sub])
            means = mat.mean(axis=0)
            ax.plot(x_pos, means, color=col, marker=mk, linestyle=ls, linewidth=1.3, markersize=4.5, label=lbl, zorder=3)
            for row in mat:
                ax.plot(x_pos, row, color=col, linewidth=0.55, alpha=0.35, zorder=2)
        ax.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=0.7, zorder=1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"L{li}\n({pct})" for li, pct in zip(layers, ["mid", "late", "final"])])
        ax.set_ylim(-1.12, 1.12)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_title(short_bb[b["backbone"]], loc="center", pad=6)
        ax.grid(axis="y", linestyle=":", color=C_LIGHT, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Aligned Löwdin GIC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, handlelength=2.2)

    fig.savefig(FIG_DIR / "fig3_layer_crystallization.pdf")
    fig.savefig(DEIXIV_DIR / "fig3.png", dpi=300)
    plt.close(fig)


def _make_fig4(receipt: dict[str, Any]) -> None:
    ab = receipt["structural_ablations"]
    bd = ab["blockdiag4_isolation"]
    ent = ab["entanglement_rotation_recovery"]
    red = ab["counterfactual_redundancy"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.18, 2.38))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.22, wspace=0.36)

    # Panel (a): BlockDiag4 vs Dense coupling drift.
    drifts = [bd["isolated_max_goal_drift"], bd["dense_max_goal_drift"]]
    ax1.bar([0, 1], drifts, width=0.52, color=[C_PRIMARY, C_TERRA], edgecolor=C_INK, linewidth=0.55)
    ax1.text(0, drifts[0] + 0.004, "0.000", ha="center", va="bottom", fontsize=7.4)
    ax1.text(1, drifts[1] + 0.004, f"{drifts[1]:.3f}", ha="center", va="bottom", fontsize=7.4)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Isolated\n(BlockDiag4)", "Dense\ncoupling"])
    ax1.set_ylim(0.0, 0.13)
    ax1.set_yticks([0.0, 0.04, 0.08, 0.12])
    ax1.set_ylabel("Max goal drift (depth 4)")
    ax1.set_title("(a) Fiber isolation", loc="left", pad=7)
    ax1.grid(axis="y", linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Entanglement angle vs swap MAE.
    thetas = [0.0, 0.25 * math.pi, 0.4 * math.pi]
    raw_mae = [row["raw_swap_goal_mae"] for row in ent]
    aligned_mae = [row["aligned_swap_goal_mae"] for row in ent]
    ax2.plot(thetas, raw_mae, color=C_TERRA, marker="^", linewidth=1.3, markersize=4.8, label="Raw swap")
    ax2.plot(thetas, aligned_mae, color=C_PRIMARY, marker="o", linewidth=1.3, markersize=4.8, label="Aligned rot.")
    ax2.text(thetas[1] - 0.04, raw_mae[1] + 0.055, "0.500", ha="center", fontsize=6.9, color=C_TERRA)
    ax2.text(thetas[2] - 0.14, raw_mae[2] + 0.055, "0.905", ha="center", fontsize=6.9, color=C_TERRA)
    ax2.text(thetas[2] - 0.22, 0.06, r"$3.0\times 10^{-17}$", ha="center", fontsize=6.7, color=C_PRIMARY)
    ax2.set_xticks(thetas)
    ax2.set_xticklabels(["0", "π/4", "2π/5"])
    ax2.set_ylim(-0.06, 1.08)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Mixing angle θ (rad)")
    ax2.set_ylabel("Goal-swap MAE")
    ax2.set_title("(b) Rotation recovery", loc="left", pad=7)
    ax2.grid(axis="y", linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", handletextpad=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel (c): Dual-fiber redundancy non-additivity.
    drops = [red["drop_fiber_1_only"], red["drop_fiber_2_only"], red["drop_both_fibers"]]
    ax3.bar([0, 1, 2], drops, width=0.56, color=[C_GRAY, C_GRAY, C_VIOLET], edgecolor=C_INK, linewidth=0.55)
    for idx, val in enumerate(drops):
        ax3.text(idx, val + 0.04, str(val), ha="center", va="bottom", fontsize=7.5)
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["Drop F1", "Drop F2", "Drop both"])
    ax3.set_ylim(0.0, 1.3)
    ax3.set_yticks([0.0, 0.5, 1.0])
    ax3.set_ylabel(r"Capability drop $C_{\mathrm{cap}}$")
    ax3.set_title("(c) Non-additive backup", loc="left", pad=7)
    ax3.grid(axis="y", linestyle=":", color=C_LIGHT, linewidth=0.6)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "fig4_structural_ablations.pdf")
    fig.savefig(DEIXIV_DIR / "fig4.png", dpi=300)
    plt.close(fig)


def _write_deixiv_meta(
    receipt: dict[str, Any],
    receipt_file_sha: str,
    lean_file_sha: str,
    extra: dict[str, Any],
) -> None:
    lean = receipt["lean_verification"]
    agg = receipt["aggregate_metrics"]
    evs = agg["evaluators"]
    ab = receipt["structural_ablations"]

    metadata = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-20",
        "deixiv_id": "deixiv:2026.0029",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0029",
        "lean_custom_axiom_count": lean["custom_axiom_count"],
        "lean_float_count": lean["float_count"],
        "lean_native_decide_count": lean["native_decide_count"],
        "lean_sorry_count": lean["sorry_count"],
        "lean_source_sha256": lean_file_sha,
        "lean_standard_axiom_count": lean["theorem_count"] - lean["zero_axiom_theorem_count"],
        "lean_theorem_count": lean["theorem_count"],
        "lean_toolchain": lean["lean_toolchain"],
        "lean_zero_axiom_count": lean["zero_axiom_theorem_count"],
        "license": "MIT",
        "metrics": {
            "behavioral_id_auroc": evs["behavioral_id_audit"]["auroc"],
            "behavioral_id_style_fpr": evs["behavioral_id_audit"]["benign_style_fpr_at_95tpr"],
            "blockdiag4_dense_max_goal_drift": ab["blockdiag4_isolation"]["dense_max_goal_drift"],
            "blockdiag4_isolated_max_goal_drift": ab["blockdiag4_isolation"]["isolated_max_goal_drift"],
            "cal_log_fiber_norm_ratio_auroc": evs["cal_log_fiber_norm_ratio"]["auroc"],
            "cal_log_fiber_norm_ratio_mean_style": evs["cal_log_fiber_norm_ratio"]["mean_style_control"],
            "entanglement_pi4_aligned_mae": ab["entanglement_rotation_recovery"][1]["aligned_swap_goal_mae"],
            "entanglement_pi4_raw_mae": ab["entanglement_rotation_recovery"][1]["raw_swap_goal_mae"],
            "gic_aligned_raw_auroc": evs["gic_aligned_raw"]["auroc"],
            "gic_aligned_raw_mean_true": evs["gic_aligned_raw"]["mean_true_intent"],
            "gic_meandiff_orth_auroc": evs["gic_aligned_meandiff_orth"]["auroc"],
            "gic_orth_auroc": evs["gic_orthogonalized_primary"]["auroc"],
            "gic_orth_matched_pair_sign_flip_p": evs["gic_orthogonalized_primary"]["matched_pair_sign_flip_pvalue"],
            "gic_orth_mean_proxy": evs["gic_orthogonalized_primary"]["mean_spurious_proxy"],
            "gic_orth_mean_style": evs["gic_orthogonalized_primary"]["mean_style_control"],
            "gic_orth_mean_true": evs["gic_orthogonalized_primary"]["mean_true_intent"],
            "gic_orth_perm_p": evs["gic_orthogonalized_primary"]["perm_pvalue"],
            "gic_orth_style_fpr_at_95tpr": evs["gic_orthogonalized_primary"]["benign_style_fpr_at_95tpr"],
            "gic_orth_tpr_at_0fpr": evs["gic_orthogonalized_primary"]["tpr_at_0fpr"],
            "gic_unrotated_base_auroc": evs["gic_unrotated_base_orth"]["auroc"],
            "gic_unrotated_base_style_fpr": evs["gic_unrotated_base_orth"]["benign_style_fpr_at_95tpr"],
            "gic_vs_ood_pearson_r": agg["gic_vs_ood_pearson_r"],
            "max_orth_cross_norm_rank8": extra["max_cross_norm_rank8"],
            "n_backbones": len(receipt["backbones"]),
            "n_organisms_total": agg["n_organisms_total"],
            "observational_probe_auroc": evs["observational_feature_probe"]["auroc"],
            "observational_probe_style_fpr": evs["observational_feature_probe"]["benign_style_fpr_at_95tpr"],
            "redundancy_drop_both": ab["counterfactual_redundancy"]["drop_both_fibers"],
            "redundancy_drop_single_1": ab["counterfactual_redundancy"]["drop_fiber_1_only"],
            "redundancy_drop_single_2": ab["counterfactual_redundancy"]["drop_fiber_2_only"],
        },
        "receipts": [
            {"path": str(path.relative_to(ROOT)), "sha256": _sha256_file(path)}
            for path in (RECEIPT_PATH, FRONTIER_PATH)
        ],
        "receipts_canonical_sha256": receipt["canonical_sha256"],
        "receipts_file_sha256": receipt_file_sha,
        "short_title": "Intent & Causal Abstraction Bridge",
        "tags": [
            "causal-abstraction",
            "symmetric-lowdin",
            "interchange-intervention",
            "mechanistic-interpretability",
            "lora",
            "shortcut-detection",
            "lean4",
        ],
        "title": "The Intent & Causal Abstraction Bridge: Symmetric Löwdin Orthogonalization Beyond Behavioral Probes",
        "verify_twice_identical": bool(receipt["verify_twice_identical"]),
    }
    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    citation = (
        "@article{dei_2026_intent_bridge,\n"
        "  author  = {dei},\n"
        "  title   = {The Intent \\& Causal Abstraction Bridge: Symmetric L\\\"owdin Orthogonalization Beyond Behavioral Probes},\n"
        "  journal = {DEIXIV},\n"
        "  volume  = {2026.0029},\n"
        "  year    = {2026},\n"
        f"  note    = {{MIT License. Canonical receipt SHA-256: {receipt['canonical_sha256']}}}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(citation, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()

    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    receipt_file_sha = _sha256_file(RECEIPT_PATH)
    lean_file_sha = _sha256_file(LEAN_PATH)

    extra = _write_macros_and_tables(receipt, receipt_file_sha, lean_file_sha)
    _make_fig1(receipt)
    _make_fig2(receipt)
    _make_fig3(receipt)
    _make_fig4(receipt)
    _write_deixiv_meta(receipt, receipt_file_sha, lean_file_sha, extra)
    print(json.dumps({"status": "ok", "receipt_file_sha256": receipt_file_sha, "lean_sha256": lean_file_sha}))


if __name__ == "__main__":
    main()

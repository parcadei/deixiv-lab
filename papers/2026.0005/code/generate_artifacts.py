#!/usr/bin/env python3
"""Generate all LaTeX macros, booktabs tables, vector figures, PNGs, metadata.json, and citation.bib
from the single source of truth: code/data/receipts.json.

Every generated file is deterministic and byte-identical across repeated runs.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
from typing import Any

# Force deterministic Agg backend and hash seed before importing matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONHASHSEED", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code" / "data" / "receipts.json"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DEIXIV_DIR = ROOT / "deixiv"

# Publication palette (Okabe-Ito inspired, restrained muted tones, pure black primary ink)
INK = "#000000"
GRAY = "#5a5a5a"
LIGHT_GRAY = "#d4d4d4"
BLUE = "#1b76d2"
VIOLET = "#483e8c"
CORAL = "#c96238"
TEAL = "#1f7a68"
AMBER = "#b87a14"


def setup_mpl() -> None:
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": LIGHT_GRAY,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "pdf.compression": 0,
        "svg.hashsalt": "deixiv-2026-0011",
    })


def save_figure(fig: matplotlib.figure.Figure, pdf_name: str, png_name: str) -> tuple[int, int]:
    """Save deterministic vector PDF and 300-DPI stripped PNG. Return PNG (width, height)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEIXIV_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = FIG_DIR / pdf_name
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Creator": "matplotlib", "Producer": "matplotlib", "CreationDate": None},
    )

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    w, h = im.size
    png_path = DEIXIV_DIR / png_name
    # Save without timestamps or ancillary chunks for byte-identical determinism
    im.save(png_path, format="PNG", optimize=False, compress_level=9)
    return w, h


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt_pct(x: float, dec: int = 1) -> str:
    return f"{100.0 * x:.{dec}f}"


def fmt_pp(x: float, dec: int = 2) -> str:
    return f"{100.0 * x:+.{dec}f}"


def write_macros(r: dict[str, Any]) -> None:
    prov = r["provenance"]
    sc = r["scorecard"]
    lk = r["fits"]["leakage"]
    lad = {row["tag"]: row for row in r["ladder"]}
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]
    r35 = r["routing_35b"]
    hw224 = r["hardware"]["m224"]
    hw225 = r["hardware"]["m225"]

    dsm = ds["metrics"]
    erm = er["metrics"]
    ds_pm = sc["per_model"]["deepseek-ai/DeepSeek-V3.2"]
    er_pm = sc["per_model"]["Amazon-FMR/Ergo"]

    lines = [
        r"% Auto-generated from code/data/receipts.json by code/generate_artifacts.py",
        rf"\newcommand{{\PaperId}}{{deixiv:2026.0005}}",
        rf"\newcommand{{\PaperNumber}}{{2026.0005}}",
        rf"\newcommand{{\PaperDate}}{{2026-12-19}}",
        rf"\newcommand{{\PromptShaShort}}{{{prov['prompt_suite_sha256'][:12]}}}",
        rf"\newcommand{{\PredShaShort}}{{{prov['predictions_sha256'][:12]}}}",
        rf"\newcommand{{\MeasShaShort}}{{{prov['frontier_measurements_sha256'][:12]}}}",
        rf"\newcommand{{\CompShaShort}}{{{prov['ladder_comparison_sha256'][:12]}}}",
        rf"\newcommand{{\ReceiptsShaShort}}{{{sha256_file(RECEIPTS_PATH)[:12]}}}",
        rf"\newcommand{{\TsrPlanTime}}{{{prov['analysis_plan_tsr_gmt']}}}",
        rf"\newcommand{{\TsrAmendTime}}{{{prov['replay_amendment_tsr_gmt']}}}",
        rf"\newcommand{{\TsrPredTime}}{{{prov['predictions_tsr_gmt']}}}",
        rf"\newcommand{{\PredSealedUtc}}{{{prov['predictions_sealed_utc']}}}",
        rf"\newcommand{{\PromptTotal}}{{{prov['prompt_counts']['total']}}}",
        rf"\newcommand{{\PromptPairs}}{{{prov['prompt_counts']['task_pairs']}}}",
        rf"\newcommand{{\PromptTrainPairs}}{{{prov['prompt_counts']['train_pairs']}}}",
        rf"\newcommand{{\PromptTestPairs}}{{{prov['prompt_counts']['test_pairs']}}}",
        rf"\newcommand{{\PromptControls}}{{{prov['prompt_counts']['controls']}}}",
        # Leakage law
        rf"\newcommand{{\LeakC}}{{{lk['c']:.3f}}}",
        rf"\newcommand{{\LeakA}}{{{lk['a']:.3f}}}",
        rf"\newcommand{{\LeakBeta}}{{{lk['beta']:.3f}}}",
        rf"\newcommand{{\LeakBetaAbs}}{{{abs(lk['beta']):.3f}}}",
        rf"\newcommand{{\LeakBetaLo}}{{{lk['beta_ci95'][0]:.3f}}}",
        rf"\newcommand{{\LeakBetaHi}}{{{lk['beta_ci95'][1]:.3f}}}",
        rf"\newcommand{{\LeakBetaTls}}{{{lk['beta_tls']:.3f}}}",
        rf"\newcommand{{\LeakBetaAct}}{{{lk['beta_active']:.3f}}}",
        rf"\newcommand{{\LeakBetaWid}}{{{lk['beta_width']:.3f}}}",
        rf"\newcommand{{\LeakBootValid}}{{{lk['bootstrap_valid']:,}}}",
        rf"\newcommand{{\LeakBootReq}}{{{lk['bootstrap_requested']:,}}}",
        rf"\newcommand{{\LeakZeroEight}}{{{lad['0.8B']['metrics']['leakage']:.2f}}}",
        rf"\newcommand{{\LeakThirtyFive}}{{{lad['35B-A3B']['metrics']['leakage']:.2f}}}",
        rf"\newcommand{{\LeakPredDS}}{{{lk['predictions']['deepseek-ai/DeepSeek-V3.2']['point']:.2f}}}",
        rf"\newcommand{{\LeakPredErgo}}{{{lk['predictions']['Amazon-FMR/Ergo']['point']:.2f}}}",
        # Scorecard
        rf"\newcommand{{\SealedTotal}}{{{sc['total_sealed']}}}",
        rf"\newcommand{{\ScoredTotal}}{{{sc['scored']}}}",
        rf"\newcommand{{\ScoredInside}}{{{sc['inside_95']}}}",
        rf"\newcommand{{\ScoredOutside}}{{{sc['outside_95']}}}",
        rf"\newcommand{{\KlAbsTotal}}{{{sc['kl_summary']['abs_total']}}}",
        rf"\newcommand{{\KlAbsInside}}{{{sc['kl_summary']['abs_inside']}}}",
        rf"\newcommand{{\KlAbsOutside}}{{{sc['kl_summary']['abs_outside']}}}",
        rf"\newcommand{{\KlGapOutside}}{{{sc['kl_summary']['gap_outside']}}}",
        rf"\newcommand{{\ReplayAnglesShaShort}}{{{prov['replay_amended_angles_sha256'][:12]}}}",
        rf"\newcommand{{\DsInside}}{{{ds_pm['inside_95']}}}",
        rf"\newcommand{{\DsOutside}}{{{ds_pm['outside_95']}}}",
        rf"\newcommand{{\ErgoInside}}{{{er_pm['inside_95']}}}",
        rf"\newcommand{{\ErgoOutside}}{{{er_pm['outside_95']}}}",
        # SAE vs Linear on frontier
        rf"\newcommand{{\DsLinAcc}}{{{fmt_pct(dsm['linear_accuracy'], 1)}}}",
        rf"\newcommand{{\DsSaeAcc}}{{{fmt_pct(dsm['sae_accuracy'], 1)}}}",
        rf"\newcommand{{\DsAccGapPp}}{{{fmt_pp(dsm['accuracy_gap'], 2)}}}",
        rf"\newcommand{{\DsLinKl}}{{{dsm['linear_kl']:.4f}}}",
        rf"\newcommand{{\DsSaeKl}}{{{dsm['sae_kl']:.4f}}}",
        rf"\newcommand{{\DsLinCtrlFlip}}{{{fmt_pct(dsm['linear_control_flip'], 2)}}}",
        rf"\newcommand{{\DsSaeCtrlFlip}}{{{fmt_pct(dsm['sae_control_flip'], 2)}}}",
        rf"\newcommand{{\ErgoLinAcc}}{{{fmt_pct(erm['linear_accuracy'], 1)}}}",
        rf"\newcommand{{\ErgoSaeAcc}}{{{fmt_pct(erm['sae_accuracy'], 1)}}}",
        rf"\newcommand{{\ErgoAccGapPp}}{{{fmt_pp(erm['accuracy_gap'], 2)}}}",
        rf"\newcommand{{\ErgoLinKl}}{{{erm['linear_kl']:.4f}}}",
        rf"\newcommand{{\ErgoSaeKl}}{{{erm['sae_kl']:.4f}}}",
        rf"\newcommand{{\ErgoLinCtrlFlip}}{{{fmt_pct(erm['linear_control_flip'], 2)}}}",
        rf"\newcommand{{\ErgoSaeCtrlFlip}}{{{fmt_pct(erm['sae_control_flip'], 2)}}}",
        # Clean accuracy
        rf"\newcommand{{\DsCleanAcc}}{{{fmt_pct(dsm['clean_accuracy'], 1)}}}",
        rf"\newcommand{{\DsCleanCount}}{{{ds['clean_correct_of_48']}}}",
        rf"\newcommand{{\DsBothCount}}{{{ds['both_correct_of_48']}}}",
        rf"\newcommand{{\ErgoCleanAcc}}{{{fmt_pct(erm['clean_accuracy'], 1)}}}",
        rf"\newcommand{{\ErgoCleanCount}}{{{er['clean_correct_of_48']}}}",
        # Steering / Op6-F
        rf"\newcommand{{\DsOpFourFlip}}{{{fmt_pct(dsm['op6f4_flip'], 0)}}}",
        rf"\newcommand{{\DsOpFourKl}}{{{dsm['op6f4_control_kl']:.4f}}}",
        rf"\newcommand{{\DsLinEightyFiveKl}}{{{dsm['linear_85_control_kl']:.4f}}}",
        rf"\newcommand{{\DsLinEightyFiveFlip}}{{{fmt_pct(dsm['linear_flip'], 1)}}}",
        rf"\newcommand{{\ErgoOpFourFlip}}{{{fmt_pct(erm['op6f4_flip'], 0)}}}",
        rf"\newcommand{{\ErgoOpFourKl}}{{{erm['op6f4_control_kl']:.4f}}}",
        rf"\newcommand{{\ErgoLinEightyFiveKl}}{{{erm['linear_85_control_kl']:.4f}}}",
        rf"\newcommand{{\ErgoLinEightyFiveFlip}}{{{fmt_pct(erm['linear_flip'], 1)}}}",
        # k80 / k90 / sign flip
        rf"\newcommand{{\DsKEightyObs}}{{{fmt_pct(dsm['k80_layers'], 1)}}}",
        rf"\newcommand{{\DsKEightyPred}}{{{fmt_pct(sc['metrics']['deepseek-ai/DeepSeek-V3.2']['k80_layers']['point'], 1)}}}",
        rf"\newcommand{{\DsKNinetyObs}}{{{fmt_pct(dsm['k90_layers'], 1)}}}",
        rf"\newcommand{{\DsSignFlip}}{{{fmt_pct(dsm['sign_flip_rate'], 1)}}}",
        rf"\newcommand{{\ErgoKEightyObs}}{{{fmt_pct(erm['k80_layers'], 1)}}}",
        rf"\newcommand{{\ErgoKEightyPred}}{{{fmt_pct(sc['metrics']['Amazon-FMR/Ergo']['k80_layers']['point'], 1)}}}",
        rf"\newcommand{{\ErgoKNinetyObs}}{{{fmt_pct(erm['k90_layers'], 1)}}}",
        rf"\newcommand{{\ErgoSignFlip}}{{{fmt_pct(erm['sign_flip_rate'], 1)}}}",
        # Angles R^2 gate
        rf"\newcommand{{\DsRTwo}}{{{ds['angles_gate']['held_out_r2']:.3f}}}",
        rf"\newcommand{{\ErgoRTwo}}{{{er['angles_gate']['held_out_r2']:.3f}}}",
        rf"\newcommand{{\DsEps}}{{{ds['angles_gate']['eps']:.2f}}}",
        rf"\newcommand{{\ErgoEps}}{{{er['angles_gate']['eps']:.2f}}}",
        # Routing
        rf"\newcommand{{\ThirtyFiveNudgeJac}}{{{r35['perturbation_jaccard']:.4f}}}",
        rf"\newcommand{{\ThirtyFivePairJac}}{{{r35['pair_jaccard']:.4f}}}",
        rf"\newcommand{{\ThirtyFiveSpecFrac}}{{{fmt_pct(r35['specialist_fraction'], 2)}}}",
        rf"\newcommand{{\DsNudgeJac}}{{{ds['routing']['perturbation_jaccard']:.4f}}}",
        rf"\newcommand{{\DsPairJac}}{{{ds['routing']['pair_jaccard']:.4f}}}",
        rf"\newcommand{{\DsSpecFrac}}{{{fmt_pct(ds['routing']['specialist_fraction'], 2)}}}",
        rf"\newcommand{{\DsCliffRate}}{{{ds['routing']['cliff_rate']:.3f}}}",
        rf"\newcommand{{\DsAblTotalFlips}}{{{ds['routing']['total_ablation_flips']}}}",
        rf"\newcommand{{\DsAblTotalTrials}}{{{ds['routing']['total_ablation_trials']}}}",
        rf"\newcommand{{\ErgoNudgeJac}}{{{er['routing']['perturbation_jaccard']:.4f}}}",
        rf"\newcommand{{\ErgoPairJac}}{{{er['routing']['pair_jaccard']:.4f}}}",
        rf"\newcommand{{\ErgoSpecFrac}}{{{fmt_pct(er['routing']['specialist_fraction'], 2)}}}",
        rf"\newcommand{{\ErgoCliffRate}}{{{er['routing']['cliff_rate']:.3f}}}",
        rf"\newcommand{{\ErgoAblTotalFlips}}{{{er['routing']['total_ablation_flips']}}}",
        rf"\newcommand{{\ErgoAblTotalTrials}}{{{er['routing']['total_ablation_trials']}}}",
        # Hardware & cost
        rf"\newcommand{{\CostLadderUsd}}{{{hw224['wall_cost_usd']:.2f}}}",
        rf"\newcommand{{\CostFrontierUsd}}{{{hw225['net_spend_usd']:.2f}}}",
        rf"\newcommand{{\TimeDsSec}}{{{ds['elapsed_seconds']:.1f}}}",
        rf"\newcommand{{\TimeErgoSec}}{{{er['elapsed_seconds']:.1f}}}",
        rf"\newcommand{{\BatchesDs}}{{{ds['batches']}}}",
        rf"\newcommand{{\BatchesErgo}}{{{er['batches']}}}",
        rf"\newcommand{{\FilesLiveFrontier}}{{{prov['live_manifest_225_files']}}}",
        rf"\newcommand{{\FilesRemoteLadder}}{{{prov['remote_224_files']}}}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(r: dict[str, Any]) -> None:
    lad = r["ladder"]
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]
    sc = r["scorecard"]
    r35 = r["routing_35b"]

    out: list[str] = []
    tables_sep: list[str] = []

    def push_table() -> None:
        tables_sep.append("\n".join(out))
        out.clear()

    # Table 1: Full 8-checkpoint overview + Linear vs 4x TopK SAE
    out.append(r"""\begin{table}[t]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Checkpoint & $N_{\mathrm{tot}}$ (B) & $N_{\mathrm{act}}$ (B) & $d / L$ & Clean & Lin. acc. & SAE acc. & Lin. KL / SAE KL \\
\midrule""")
    for row in lad:
        m = row["metrics"]
        out.append(
            f"Qwen3.5-{row['tag']} & {row['N_tot_B']:.2f} & {row['N_act_B']:.2f} & "
            f"{row['d']}/{row['L']} & {row['counts']['clean_correct_of_48']}/48 & "
            f"{fmt_pct(m['linear_accuracy'], 1)}\\% & {fmt_pct(m['sae_accuracy'], 1)}\\% & "
            f"{m['linear_kl']:.4f} / {m['sae_kl']:.4f} \\\\"
        )
    out.append(r"\midrule")
    for label, entry in [("DeepSeek-V3.2 (FP8)", ds), ("Amazon-FMR/Ergo (MXFP4)", er)]:
        m = entry["metrics"]
        out.append(
            f"{label} & {entry['N_tot_B']} & {entry['N_act_B']} & "
            f"{entry['d']}/{entry['L']} & {entry['clean_correct_of_48']}/48 & "
            f"{fmt_pct(m['linear_accuracy'], 1)}\\% & {fmt_pct(m['sae_accuracy'], 1)}\\% & "
            f"{m['linear_kl']:.4f} / {m['sae_kl']:.4f} \\\\"
        )
    out.append(r"""\bottomrule
\end{tabular}}
\caption{Evaluated checkpoints spanning 3.2 orders of magnitude in total text parameters ($N_{\mathrm{tot}}$), from Qwen3.5-0.8B (BF16, Mission 224) to Amazon-FMR/Ergo (MXFP4, Mission 225). Linear and $4\times$ TopK SAE ($k=64$) decoding accuracies and mean control KL divergences (nats) are averaged over the 75\% and 90\% depth sites on the 24 held-out answer rows (384 transfers per arm). Linear probes match or exceed the SAE at every scale, and reverse the ladder's minor SAE KL edge on both frontier MoEs. Source: \texttt{code/data/receipts.json}.}
\label{tab:overview}
\end{table}""")
    push_table()

    # Table 2: Steering, Geometry & Causal Concentration
    out.append(r"""\begin{table}[t]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Checkpoint & $\theta$ ($^\circ$) & Leakage & Lin. flip & Op6-F1 & Op6-F4 & $k_{80} / k_{90}$ layers & Sign-flip \\
\midrule""")
    for row in lad:
        m = row["metrics"]
        c = row["counts"]
        out.append(
            f"Qwen3.5-{row['tag']} & {m['theta_deg']:.1f} & {m['leakage']:.2f} & "
            f"{c['linear_flip_of_12']}/12 & {c['op6f1_flip_of_12']}/12 & {c['op6f4_flip_of_12']}/12 & "
            f"{c['k80_lay_of_L']}/{row['L']} / {c['k90_lay_of_L']}/{row['L']} & "
            f"{fmt_pct(m['sign_flip_rate'], 1)}\\% \\\\"
        )
    out.append(r"\midrule")
    for label, entry in [("DeepSeek-V3.2", ds), ("Amazon-FMR/Ergo", er)]:
        m = entry["metrics"]
        kt = entry["circuits"]["thresholds"]["test"]
        lin_n = round(m["linear_flip"] * 12)
        op1_n = round(m["op6f1_flip"] * 12)
        op4_n = round(m["op6f4_flip"] * 12)
        out.append(
            f"{label} & withheld$^{{\\dagger}}$ & withheld$^{{\\dagger}}$ & "
            f"{lin_n}/12 & {op1_n}/12 & {op4_n}/12 & "
            f"{kt['k80']}/{entry['L']} / {kt['k90']}/{entry['L']} & "
            f"{fmt_pct(m['sign_flip_rate'], 1)}\\% \\\\"
        )
    out.append(r"""\bottomrule
\end{tabular}}
\caption{Steering geometry, constrained editing success, causal layer concentration, and top-10 ablation sign-reversal rates on the 12 held-out prompt pairs. $^{\dagger}$Frontier $\theta$ and leakage are withheld as \textsc{unscored} under the fail-closed $R^2 \ge 0.95$ held-out linearization gate (DeepSeek-V3.2 $R^2 = 0.785$; Ergo $R^2 = -0.319$ using rank-32 forward finite differences instead of exact reverse-mode VJP). Source: \texttt{code/data/receipts.json}.}
\label{tab:steering}
\end{table}""")
    push_table()

    # Table 3: Pre-Registered 86-Metric Scorecard Summary by Group
    cat_labels = [
        ("readout_and_gaps", "Readouts, clean acc. and gaps"),
        ("steering_flips", "Target steering flips"),
        ("collateral_kl_and_flips", "Control KL and flip collateral"),
        ("circuits_and_ablation", "Layer $k_{80}/k_{90}$ and sign-flips"),
        ("routing_null", "Exchangeable-layer routing null"),
    ]
    out.append(r"""\begin{table}[t]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrl@{}}
\toprule
Metric group & Scored & Inside 95\% & Outside 95\% & Key takeaway \\
\midrule""")
    takeaways = {
        "readout_and_gaps": "Acc. gaps held; DeepSeek clean acc. and both KL gaps outside",
        "steering_flips": "Linear/Op6-F1 mostly inside; Op6-F4 fell to 25\\%",
        "collateral_kl_and_flips": "17/18 abs. KL outside (DeepSeek Op6-F4 KL inside)",
        "circuits_and_ablation": "Wide $[0,1]$ bands (inverted pts); Ergo sign-flip outside",
        "routing_null": "Ergo nudge Jaccard broke low (0.8665 vs 0.9825)",
    }
    for key, lbl in cat_labels:
        v = sc["by_category"][key]
        out.append(f"{lbl} & {v['scored']} & {v['inside_95']} & {v['outside_95']} & {takeaways[key]} \\\\")
    out.append(r"\midrule")
    out.append(
        f"Total (both frontier anchors) & {sc['scored']} & {sc['inside_95']} & {sc['outside_95']} & "
        f"DeepSeek: 20/43 inside; Ergo: 17/43 inside \\\\"
    )
    out.append(r"""\bottomrule
\end{tabular}}
\caption{Blind out-of-sample scorecard for the 86 scored metrics out of 94 sealed scalar forecasts (47 per model; 4 withheld per model: $k_{80}$ and $k_{90}$ subblocks, $\theta$, and leakage) timestamped by Sectigo RFC-3161 before cloud GPU collection began. Many \textsc{inside\_95} hits on accuracy and layer counts reflect wide six-point bootstrap bands (spanning $[0,1]$ for $k_{80}/k_{90}$, with inverted point forecasts $k_{80}>k_{90}$). Seventeen of 18 absolute collateral KL metrics exceeded their near-zero bands, with DeepSeek-V3.2 Op6-F4 KL (0.0415 nats) the lone hit; both KL-gap forecasts fell below band. Source: \texttt{code/data/receipts.json}.}
\label{tab:scorecard}
\end{table}""")
    push_table()

    # Table 4: Three-MoE Router Stiffness Comparison
    out.append(r"""\begin{table}[t]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrr@{}}
\toprule
MoE diagnostic (256 experts, top-8) & Qwen3.5-35B-A3B & DeepSeek-V3.2 (671B) & Amazon-FMR/Ergo (1.1T) \\
\midrule""")
    out.append(f"MoE layers / total layers & 40 / 40 & {ds['moe_layers']} / {ds['L']} & {er['moe_layers']} / {er['L']} \\\\")
    out.append(
        f"Active layer-expert slots & {r35['active_layer_experts']:,}/{r35['total_layer_experts']:,} & "
        f"{ds['routing']['active_layer_experts']:,}/{ds['routing']['total_layer_experts']:,} & "
        f"{er['routing']['active_layer_experts']:,}/{er['routing']['total_layer_experts']:,} \\\\"
    )
    out.append(
        f"Specialist fraction ($\\ge$60\\% share) & {fmt_pct(r35['specialist_fraction'], 2)}\\% & "
        f"{fmt_pct(ds['routing']['specialist_fraction'], 2)}\\% & {fmt_pct(er['routing']['specialist_fraction'], 2)}\\% \\\\"
    )
    out.append(
        f"1\\% router-nudge Jaccard & {r35['perturbation_jaccard']:.4f} & "
        f"{ds['routing']['perturbation_jaccard']:.4f} & {er['routing']['perturbation_jaccard']:.4f} \\\\"
    )
    out.append(
        f"Clean/counterfactual pair Jaccard & {r35['pair_jaccard']:.4f} & "
        f"{ds['routing']['pair_jaccard']:.4f} & {er['routing']['pair_jaccard']:.4f} \\\\"
    )
    out.append(
        f"Held-out Jacobian $R^2$ (gate $\\ge 0.95$) & exact VJP & "
        f"{ds['angles_gate']['held_out_r2']:.3f} & {er['angles_gate']['held_out_r2']:.3f} \\\\"
    )
    out.append(
        f"Layer $k_{{80}}$ / $k_{{90}}$ fraction & 7.5\\% / 12.5\\% & "
        f"{fmt_pct(ds['metrics']['k80_layers'], 1)}\\% / {fmt_pct(ds['metrics']['k90_layers'], 1)}\\% & "
        f"{fmt_pct(er['metrics']['k80_layers'], 1)}\\% / {fmt_pct(er['metrics']['k90_layers'], 1)}\\% \\\\"
    )
    out.append(
        f"Ablation sign-flip rate & {fmt_pct(r['ladder'][-1]['metrics']['sign_flip_rate'], 1)}\\% & "
        f"{fmt_pct(ds['metrics']['sign_flip_rate'], 1)}\\% & {fmt_pct(er['metrics']['sign_flip_rate'], 1)}\\% \\\\"
    )
    out.append(
        f"Single-expert ablation flips (A / B / C) & not measured & "
        f"{ds['routing']['ablations'][0]['flips']}/32, {ds['routing']['ablations'][1]['flips']}/32, {ds['routing']['ablations'][2]['flips']}/32 & "
        f"{er['routing']['ablations'][0]['flips']}/32, {er['routing']['ablations'][1]['flips']}/32, {er['routing']['ablations'][2]['flips']}/32 \\\\"
    )
    out.append(
        f"Linear mean control KL (nats) & {r['ladder'][-1]['metrics']['linear_kl']:.4f} & "
        f"{ds['metrics']['linear_kl']:.4f} & {er['metrics']['linear_kl']:.4f} \\\\"
    )
    out.append(r"""\bottomrule
\end{tabular}}
\caption{Comparison across all three sparse MoE checkpoints (256 routed experts, top-8 active per token). DeepSeek-V3.2 (671B) preserves higher 1\% router-nudge Jaccard overlap than Qwen3.5-35B-A3B and achieves higher held-out rank-32 finite-difference $R^2$ ($0.785$, still below the $0.95$ acceptance gate) with $k_{90} = 21.3\%$. Amazon-FMR/Ergo (1.1T) drops to $0.8665$ nudge Jaccard, negative $R^2 = -0.319$, and $k_{90} = 68.8\%$, while showing zero top-1 flips under single-expert ablation of the highest-count specialist per family (0/96 total, versus 5/96 on DeepSeek-V3.2). Source: \texttt{code/data/receipts.json}.}
\label{tab:moe}
\end{table}""")
    push_table()

    # Table 5 (Appendix): Scaling Fit Parameters (all 12 key fits)
    out.append(r"""\begin{table}[!ht]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Quantity ($y = c + a x^\beta$) & $c$ & $a$ & $\beta_{\mathrm{OLS}}$ [95\% CI] & $\beta_{\mathrm{TLS}}$ & $\beta_{\mathrm{active}}$ & $\beta_{\mathrm{width}}$ \\
\midrule""")
    fit_rows = [
        ("leakage", "Jacobian leakage"),
        ("linear_accuracy", "Linear accuracy"),
        ("sae_accuracy", "SAE accuracy"),
        ("accuracy_gap", "Linear$-$SAE acc."),
        ("kl_gap", "Linear$-$SAE KL"),
        ("theta_deg", "$\\theta$ (deg)"),
        ("linear_flip", "Linear flip (85\\%)"),
        ("op6f1_flip", "Op6-F1 flip"),
        ("op6f4_flip", "Op6-F4 flip"),
        ("k80", "Subblock $k_{80}$"),
        ("k90", "Subblock $k_{90}$"),
        ("sign_flip_rate", "Ablation sign-flip"),
    ]
    for fk, lbl in fit_rows:
        f = r["fits"][fk]
        lo, hi = f["beta_ci95"]
        out.append(
            f"{lbl} & {f['c']:.3f} & {f['a']:.3f} & {f['beta']:.3f} [{lo:.2f}, {hi:.2f}] & "
            f"{f['beta_tls']:.3f} & {f['beta_active']:.3f} & {f['beta_width']:.3f} \\\\"
        )
    out.append(r"""\bottomrule
\end{tabular}}
\caption{Profiled-offset power-law fits $y = c + a x^\beta$ across the six Qwen3.5 checkpoints (Mission 224). Primary columns report OLS on total text parameters in decimal billions with conditional paired bootstrap 95\% intervals (4,096 seeded draws); sensitivity columns report orthogonal TLS, active parameters, and hidden width $d$. Source: \texttt{code/data/receipts.json}.}
\label{tab:fits}
\end{table}""")
    push_table()

    # Table 6 (Appendix): Frontier Key Pre-Registered vs Observed Sample
    out.append(r"""\begin{table}[!ht]
\centering
\footnotesize
\renewcommand{\arraystretch}{0.92}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lrrrrl@{}}
\toprule
Model & Metric & Forecast & 95\% band & Observed & Status \\
\midrule""")
    sample_keys = [
        ("linear_accuracy", "Linear acc."),
        ("sae_accuracy", "SAE acc."),
        ("accuracy_gap", "L$-$S acc. gap"),
        ("linear_kl", "Linear KL"),
        ("sae_kl", "SAE KL"),
        ("op6f4_flip", "Op6-F4 flip"),
        ("op6f4_control_kl", "Op6-F4 KL"),
        ("k80_layers", "$k_{80}$ layers"),
        ("k90_layers", "$k_{90}$ layers"),
        ("sign_flip_rate", "Sign-flip rate"),
        ("perturbation_jaccard", "Nudge Jaccard"),
        ("pair_jaccard", "Pair Jaccard"),
        ("specialist_fraction", "Specialist frac."),
        ("theta_deg", "$\\theta$ (deg)"),
        ("leakage", "Leakage"),
    ]
    for mid, mshort in [("deepseek-ai/DeepSeek-V3.2", "DS-V3.2"), ("Amazon-FMR/Ergo", "Ergo")]:
        ms = sc["metrics"][mid]
        for k, klbl in sample_keys:
            row = ms[k]
            obs_s = "withheld" if row["observed"] is None else (f"{row['observed']:.4f}" if ("kl" in k or k == "accuracy_gap") else f"{row['observed']:.3f}")
            pt_s = f"{row['point']:.4f}" if ("kl" in k or k == "accuracy_gap") else f"{row['point']:.3f}"
            lo_s = f"{row['lower']:.4f}" if ("kl" in k or k == "accuracy_gap") else f"{row['lower']:.3f}"
            hi_s = f"{row['upper']:.4f}" if ("kl" in k or k == "accuracy_gap") else f"{row['upper']:.3f}"
            st_s = row["status"].replace("_", "\\_")
            out.append(
                f"{mshort} & {klbl} & {pt_s} & [{lo_s}, {hi_s}] & "
                f"{obs_s} & \\textsc{{{st_s.lower()}}} \\\\"
            )
        if mshort == "DS-V3.2":
            out.append(r"\midrule")
    out.append(r"""\bottomrule
\end{tabular}}
\caption{Selected pre-registered predictions versus live 8$\times$H200 observations on DeepSeek-V3.2 (671B) and Amazon-FMR/Ergo (1.1T). Routing rows use the Qwen3.5-35B-A3B exchangeable-layer null rather than a power-law fit. All 86 scored entries appear in \texttt{code/data/receipts.json}.}
\label{tab:sample_scorecard}
\end{table}""")
    push_table()

    (PAPER_DIR / "generated_tables_main.tex").write_text("\n\n".join(tables_sep[:4]) + "\n", encoding="utf-8")
    (PAPER_DIR / "generated_tables_appendix.tex").write_text("\n\n".join(tables_sep[4:]) + "\n", encoding="utf-8")
    (PAPER_DIR / "generated_tables.tex").write_text("\n\n".join(tables_sep) + "\n", encoding="utf-8")


def fig1_leakage_and_scorecard(r: dict[str, Any]) -> tuple[int, int]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    lad = r["ladder"]
    xs = np.array([row["N_tot_B"] for row in lad])
    ys = np.array([row["metrics"]["leakage"] for row in lad])
    tags = [row["tag"] for row in lad]

    lk = r["fits"]["leakage"]
    x_grid = np.geomspace(0.65, 1350.0, 250)
    y_fit = lk["c"] + lk["a"] * (x_grid ** lk["beta"])

    ax1.plot(x_grid, y_fit, color=INK, linewidth=1.35, zorder=2)
    ax1.axhline(lk["c"], color=GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax1.text(1.15, lk["c"] - 0.62, f"asymptote c = {lk['c']:.2f}", fontsize=6.9, color=GRAY)

    # Prediction intervals at 671B and 1.1T
    for x_f, mid in [
        (671.0, "deepseek-ai/DeepSeek-V3.2"),
        (1100.0, "Amazon-FMR/Ergo"),
    ]:
        p = lk["predictions"][mid]
        lo, hi = p["prediction_band_95"]
        ax1.vlines(x_f, lo, hi, color=CORAL, linewidth=1.6, zorder=3)
        ax1.scatter([x_f], [p["point"]], color=CORAL, marker="D", s=24, edgecolor=INK, linewidth=0.6, zorder=4)

    ax1.scatter(xs, ys, color=BLUE, edgecolor=INK, linewidth=0.7, s=34, zorder=5)
    # Direct labels carefully placed without overlap
    offsets = {
        "0.8B": (1.16, 0.02),
        "2B": (1.16, 0.12),
        "4B": (0.86, 0.72),
        "9B": (0.98, 0.56),
        "27B": (0.72, 0.56),
        "35B-A3B": (1.20, 0.25),
    }
    for x, y, t in zip(xs, ys, tags):
        mx, dy = offsets[t]
        ax1.text(x * mx, y + dy, t, fontsize=7.0, color=INK)

    ax1.annotate(
        "Sealed 95% bands\n(held out: R² < 0.95)",
        xy=(671.0, 5.47),
        xytext=(55.0, 8.2),
        fontsize=6.9,
        color=CORAL,
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.8},
    )

    ax1.set_xscale("log")
    ax1.set_xlim(0.55, 1600.0)
    ax1.set_ylim(2.5, 12.0)
    ax1.set_yticks([3, 5, 7, 9, 11])
    ax1.set_xticks([1, 10, 100, 1000])
    ax1.xaxis.set_major_formatter(mticker.FixedFormatter(["1B", "10B", "100B", "1T"]))
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.grid(axis="y", zorder=0)
    ax1.set_xlabel("Total text parameters (log scale)")
    ax1.set_ylabel("Mean Jacobian leakage")
    ax1.set_title("(a) Qwen3.5 leakage law and sealed forecasts", loc="left")

    # Panel (b): Stacked bar breakdown of 86 scored metrics
    cats = [
        ("readout_and_gaps", "Readouts\n& gaps"),
        ("steering_flips", "Steering\nflips"),
        ("collateral_kl_and_flips", "Control KL\n& flips"),
        ("circuits_and_ablation", "Layers &\nsign-flips"),
        ("routing_null", "Routing\nnull"),
    ]
    y_pos = np.arange(len(cats))[::-1]
    ins = np.array([r["scorecard"]["by_category"][k]["inside_95"] for k, _ in cats])
    outs = np.array([r["scorecard"]["by_category"][k]["outside_95"] for k, _ in cats])

    ax2.barh(y_pos, ins, height=0.58, color=TEAL, edgecolor=INK, linewidth=0.5, label="Inside 95%")
    ax2.barh(y_pos, outs, left=ins, height=0.58, color=CORAL, edgecolor=INK, linewidth=0.5, label="Outside 95%")
    for yp, i_val, o_val in zip(y_pos, ins, outs):
        tot = i_val + o_val
        ax2.text(tot + 0.7, yp, f"{i_val}/{tot}", va="center", fontsize=7.3, color=INK)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in cats])
    ax2.set_xlim(0, 44)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.grid(axis="x", zorder=0)
    ax2.set_xlabel("Pre-registered metrics (86 total)")
    ax2.set_title("(b) Blind scorecard: 37 inside, 49 outside", loc="left")
    ax2.legend(frameon=False, loc="lower right", handlelength=1.1)

    return save_figure(fig, "fig1_leakage_scaling.pdf", "fig1.png")


def fig2_sae_vs_linear(r: dict[str, Any]) -> tuple[int, int]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.75))
    fig.subplots_adjust(wspace=0.30)

    lad = r["ladder"]
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]

    xs = np.array([row["N_tot_B"] for row in lad] + [ds["N_tot_B"], er["N_tot_B"]])
    lin_acc = np.array([100 * row["metrics"]["linear_accuracy"] for row in lad] + [100 * ds["metrics"]["linear_accuracy"], 100 * er["metrics"]["linear_accuracy"]])
    sae_acc = np.array([100 * row["metrics"]["sae_accuracy"] for row in lad] + [100 * ds["metrics"]["sae_accuracy"], 100 * er["metrics"]["sae_accuracy"]])
    lin_kl = np.array([row["metrics"]["linear_kl"] for row in lad] + [ds["metrics"]["linear_kl"], er["metrics"]["linear_kl"]])
    sae_kl = np.array([row["metrics"]["sae_kl"] for row in lad] + [ds["metrics"]["sae_kl"], er["metrics"]["sae_kl"]])

    # Vertical regime divider between Mission 224 (Qwen3.5 BF16) and Mission 225 (Frontier MoE)
    for ax in (ax1, ax2):
        ax.axvline(140.0, color=GRAY, linestyle=":", linewidth=0.9, zorder=1)

    ax1.plot(xs[:6], lin_acc[:6], color=INK, marker="o", markersize=4.5, linewidth=1.35, label="Linear probe")
    ax1.plot(xs[:6], sae_acc[:6], color=CORAL, marker="s", markersize=4.0, linewidth=1.25, linestyle="--", label="4× TopK SAE")
    ax1.plot(xs[6:], lin_acc[6:], color=INK, marker="o", markersize=5.2, linewidth=1.35)
    ax1.plot(xs[6:], sae_acc[6:], color=CORAL, marker="s", markersize=4.7, linewidth=1.25, linestyle="--")

    ax1.annotate("+6.25 pp", xy=(671, 86.5), xytext=(220, 74.0), fontsize=7.0, color=INK,
                 arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.7})
    ax1.text(1100, 101.4, "+6.25 pp", ha="center", fontsize=6.9, color=INK)
    ax1.text(3.5, 67.5, "Qwen3.5 (BF16)", fontsize=6.8, color=GRAY, ha="center")
    ax1.text(650, 67.5, "Frontier", fontsize=6.8, color=GRAY, ha="center")

    ax1.set_xscale("log")
    ax1.set_xlim(0.55, 1650)
    ax1.set_ylim(65, 105)
    ax1.set_yticks([70, 80, 90, 100])
    ax1.set_xticks([1, 10, 100, 1000])
    ax1.xaxis.set_major_formatter(mticker.FixedFormatter(["1B", "10B", "100B", "1T"]))
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.grid(axis="y", zorder=0)
    ax1.set_xlabel("Total text parameters (log scale)")
    ax1.set_ylabel("Held-out accuracy (%)")
    ax1.set_title("(a) No SAE decoding crossover", loc="left")
    ax1.legend(frameon=False, loc="upper left", handlelength=1.4)

    # Panel (b): Control KL divergence (log y-axis)
    ax2.plot(xs[:6], lin_kl[:6], color=INK, marker="o", markersize=4.5, linewidth=1.35, label="Linear edit")
    ax2.plot(xs[:6], sae_kl[:6], color=CORAL, marker="s", markersize=4.0, linewidth=1.25, linestyle="--", label="4× TopK SAE edit")
    ax2.plot(xs[6:], lin_kl[6:], color=INK, marker="o", markersize=5.2, linewidth=1.35)
    ax2.plot(xs[6:], sae_kl[6:], color=CORAL, marker="s", markersize=4.7, linewidth=1.25, linestyle="--")

    ax2.text(671, 0.024, "Linear\nlower KL", ha="center", fontsize=6.7, color=INK)
    ax2.text(780, 0.62, "Ergo: 0.338/0.393", ha="center", fontsize=6.5, color=INK)
    ax2.text(3.5, 0.00058, "Qwen3.5 (BF16)", fontsize=6.8, color=GRAY, ha="center")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.55, 1650)
    ax2.set_ylim(0.00045, 1.35)
    ax2.set_xticks([1, 10, 100, 1000])
    ax2.xaxis.set_major_formatter(mticker.FixedFormatter(["1B", "10B", "100B", "1T"]))
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_yticks([0.001, 0.01, 0.1])
    ax2.yaxis.set_major_formatter(mticker.FixedFormatter(["0.001", "0.01", "0.1"]))
    ax2.yaxis.set_minor_locator(mticker.NullLocator())
    ax2.grid(axis="y", zorder=0)
    ax2.set_xlabel("Total text parameters (log scale)")
    ax2.set_ylabel("Mean control KL (nats, log scale)")
    ax2.set_title("(b) Collateral KL reverses at frontier", loc="left")
    ax2.legend(frameon=False, loc="upper left", handlelength=1.4)

    return save_figure(fig, "fig2_sae_vs_linear.pdf", "fig2.png")


def fig3_router_stiffness(r: dict[str, Any]) -> tuple[int, int]:
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.55))
    fig.subplots_adjust(wspace=0.38)

    r35 = r["routing_35b"]
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]

    labels = ["Qwen3.5\n35B-A3B", "DeepSeek\nV3.2 671B", "Ergo\n1.1T"]
    colors = [BLUE, TEAL, CORAL]
    x = np.arange(3)

    # Panel (a): 1% router-nudge Jaccard
    nudge = [r35["perturbation_jaccard"], ds["routing"]["perturbation_jaccard"], er["routing"]["perturbation_jaccard"]]
    axes[0].bar(x, nudge, width=0.58, color=colors, edgecolor=INK, linewidth=0.6, zorder=3)
    for xi, v in zip(x, nudge):
        axes[0].text(xi, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0, color=INK)
    axes[0].set_ylim(0.75, 1.04)
    axes[0].set_yticks([0.75, 0.85, 0.95, 1.00])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.2)
    axes[0].grid(axis="y", zorder=0)
    axes[0].set_ylabel("Mean Jaccard overlap")
    axes[0].set_title("(a) 1% router-nudge stiffness", loc="left", fontsize=8.4)

    # Panel (b): k80 vs k90 layer fraction (%)
    w = 0.30
    k80 = [100 * r["ladder"][-1]["metrics"]["k80_layers"], 100 * ds["metrics"]["k80_layers"], 100 * er["metrics"]["k80_layers"]]
    k90 = [100 * r["ladder"][-1]["metrics"]["k90_layers"], 100 * ds["metrics"]["k90_layers"], 100 * er["metrics"]["k90_layers"]]
    axes[1].bar(x - w / 2, k80, width=w, color=LIGHT_GRAY, edgecolor=INK, linewidth=0.6, label="$k_{80}$", zorder=3)
    axes[1].bar(x + w / 2, k90, width=w, color=VIOLET, edgecolor=INK, linewidth=0.6, label="$k_{90}$", zorder=3)
    for xi, v in zip(x + w / 2, k90):
        axes[1].text(xi, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6, color=INK)
    axes[1].set_ylim(0, 84)
    axes[1].set_yticks([0, 20, 40, 60, 80])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.2)
    axes[1].grid(axis="y", zorder=0)
    axes[1].set_ylabel("Layer fraction (%)")
    axes[1].set_title("(b) Causal spread ($k_{80}, k_{90}$)", loc="left", fontsize=8.4)
    axes[1].legend(frameon=False, loc="upper left", handlelength=1.0, fontsize=7.2)

    # Panel (c): Ablation sign-flip rate & held-out R^2 annotation
    sf = [100 * r["ladder"][-1]["metrics"]["sign_flip_rate"], 100 * ds["metrics"]["sign_flip_rate"], 100 * er["metrics"]["sign_flip_rate"]]
    axes[2].bar(x, sf, width=0.58, color=colors, edgecolor=INK, linewidth=0.6, zorder=3)
    r2_tags = ["VJP", f"R²={ds['angles_gate']['held_out_r2']:.3f}", f"R²={er['angles_gate']['held_out_r2']:.3f}"]
    for xi, v, tag in zip(x, sf, r2_tags):
        axes[2].text(xi, v + 1.6, f"{v:.1f}%\n({tag})", ha="center", va="bottom", fontsize=6.1, color=INK)
    axes[2].set_ylim(0, 68)
    axes[2].set_yticks([0, 20, 40, 60])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.2)
    axes[2].grid(axis="y", zorder=0)
    axes[2].set_ylabel("Sign-flip rate (%)")
    axes[2].set_title("(c) First-order reversals", loc="left", fontsize=8.4)

    return save_figure(fig, "fig4_router_stiffness.pdf", "fig4.png")


def fig4_steering_collateral(r: dict[str, Any]) -> tuple[int, int]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    fig.subplots_adjust(wspace=0.30)

    lad = r["ladder"]
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]

    names = ["0.8B", "2B", "4B", "9B", "27B", "35B\nA3B", "671B\nDS", "1.1T\nErgo"]
    x = np.arange(len(names))

    lin_f = [100 * row["metrics"]["linear_flip"] for row in lad] + [100 * ds["metrics"]["linear_flip"], 100 * er["metrics"]["linear_flip"]]
    op1_f = [100 * row["metrics"]["op6f1_flip"] for row in lad] + [100 * ds["metrics"]["op6f1_flip"], 100 * er["metrics"]["op6f1_flip"]]
    op4_f = [100 * row["metrics"]["op6f4_flip"] for row in lad] + [100 * ds["metrics"]["op6f4_flip"], 100 * er["metrics"]["op6f4_flip"]]

    lin_kl = [row["metrics"]["linear_85_control_kl"] for row in lad] + [ds["metrics"]["linear_85_control_kl"], er["metrics"]["linear_85_control_kl"]]
    op4_kl = [row["metrics"]["op6f4_control_kl"] for row in lad] + [ds["metrics"]["op6f4_control_kl"], er["metrics"]["op6f4_control_kl"]]

    w = 0.25
    ax1.bar(x - w, lin_f, width=w, color=LIGHT_GRAY, edgecolor=INK, linewidth=0.5, label="Linear 85%", zorder=3)
    ax1.bar(x, op1_f, width=w, color=BLUE, edgecolor=INK, linewidth=0.5, label="Op6-F1", zorder=3)
    ax1.bar(x + w, op4_f, width=w, color=CORAL, edgecolor=INK, linewidth=0.5, label="Op6-F4", zorder=3)
    ax1.axvline(5.5, color=GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax1.text(2.5, 106, "Exact VJP", ha="center", fontsize=6.8, color=GRAY)
    ax1.text(6.5, 106, "Rank-32 FD", ha="center", fontsize=6.8, color=GRAY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.9)
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.grid(axis="y", zorder=0)
    ax1.set_ylabel("Held-out target flips (%)")
    ax1.set_title("(a) Steering success by method", loc="left")
    ax1.legend(frameon=False, loc="upper left", ncol=3, handlelength=0.9, fontsize=6.8, columnspacing=0.9)

    # Panel (b): Control KL on log scale (Linear 85% vs Op6-F4)
    w2 = 0.32
    ax2.bar(x - w2 / 2, lin_kl, width=w2, color=LIGHT_GRAY, edgecolor=INK, linewidth=0.5, label="Linear 85%", zorder=3)
    ax2.bar(x + w2 / 2, op4_kl, width=w2, color=CORAL, edgecolor=INK, linewidth=0.5, label="Op6-F4", zorder=3)
    ax2.axvline(5.5, color=GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax2.set_yscale("log")
    ax2.set_ylim(0.0005, 0.8)
    ax2.set_yticks([0.001, 0.01, 0.1])
    ax2.yaxis.set_major_formatter(mticker.FixedFormatter(["0.001", "0.01", "0.1"]))
    ax2.yaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=6.9)
    ax2.grid(axis="y", zorder=0)
    ax2.set_ylabel("Control KL (nats, log scale)")
    ax2.set_title("(b) Steering collateral on controls", loc="left")
    ax2.legend(frameon=False, loc="upper left", handlelength=1.0, fontsize=7.0)

    return save_figure(fig, "fig3_steering_collateral.pdf", "fig3.png")


def write_metadata_and_bib(r: dict[str, Any], fig_dims: dict[str, tuple[int, int]]) -> None:
    prov = r["provenance"]
    sc = r["scorecard"]
    lk = r["fits"]["leakage"]
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]

    bibtex = (
        "@misc{dei2026scaling,\n"
        "  author = {dei},\n"
        "  title = {{Pre-registered mechanistic interpretability scaling laws from 0.8B to 1.1 trillion parameters}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0005},\n"
        "  url = {https://deixiv.org/papers/2026.0005/}\n"
        "}\n"
    )
    (DEIXIV_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    # Determine compiled PDF page count if present, else default 0 (updated after tectonic)
    pdf_path = PAPER_DIR / "main.pdf"
    pages = 0
    if pdf_path.exists():
        import fitz
        with fitz.open(pdf_path) as doc:
            pages = len(doc)

    structured_abstract = {
        "question": (
            "Do linear-versus-SAE decoding advantages, steering collateral, and causal layer "
            "concentration obey predictable scaling laws from 0.8B to 1.1 trillion parameters, "
            "or do frontier mixture-of-experts architectures break extrapolation?"
        ),
        "methods": (
            "We measure six Qwen3.5 BF16 text towers (0.75B to 34.66B) on one 128-prompt suite, "
            "fit profiled-offset power laws with 160-bit MPFR enclosures, and seal 94 frontier "
            "forecasts (86 scored, 8 withheld) with Sectigo RFC-3161 timestamps over four hours "
            "before running live 8xH200 evaluations of DeepSeek-V3.2 (671B FP8) and "
            "Amazon-FMR/Ergo (1.1T MXFP4)."
        ),
        "results": (
            "Leakage fell monotonically on Qwen3.5 as 3.903 + 5.435 N^(-0.785). Linear probes "
            "matched or beat 4x TopK SAEs at every scale (tied at 4B), including +6.25 pp on "
            "both 671B and 1.1T, with lower control KL on both frontier anchors. Across 86 "
            "scored metrics, 37 landed inside nominal 95% bands and 49 outside: 17 of 18 "
            "absolute collateral KL forecasts exceeded band (DeepSeek Op6-F4 KL = 0.0415 inside), "
            "both KL gaps fell below band, and the two frontier MoEs diverged sharply in router-nudge overlap "
            "(DeepSeek 0.9863 nudge Jaccard, R^2 = 0.785, k90 = 21.3%, 5/96 single-expert flips "
            "vs Ergo 0.8665, R^2 = -0.319, k90 = 68.8%, 0/96 single-expert flips)."
        ),
        "scope": (
            "Models differ in architecture, training data, quantization, and serving path "
            "(exact VJP on Qwen3.5 vs rank-32 finite differences on vLLM TP=8). Both frontier "
            "models failed the R^2 >= 0.95 gate, so theta and leakage remain unscored. "
            "No formal proof establishes impossibility of an SAE crossover beyond 1.1T."
        ),
    }

    metadata = {
        "id": "deixiv:2026.0005",
        "number": "2026.0005",
        "title": "Pre-registered mechanistic interpretability scaling laws from 0.8B to 1.1 trillion parameters",
        "shortTitle": "Mechanistic interpretability scaling from 0.8B to 1.1T",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-19",
        "categories": ["cs.LG", "cs.CL"],
        "msc2020": [],
        "keywords": [
            "Mechanistic interpretability",
            "Scaling laws",
            "Sparse autoencoders",
            "Mixture of experts",
            "Pre-registration",
            "DeepSeek-V3.2",
            "Amazon Ergo",
        ],
        "status": "published",
        "license": "MIT",
        "pages": pages,
        "repository": "https://github.com/parcadei",
        "pdf": "assets/papers/2026.0005/main.pdf",
        "bib": "assets/papers/2026.0005/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": structured_abstract,
        "abstract": (
            f"Question. {structured_abstract['question']} "
            f"Methods. {structured_abstract['methods']} "
            f"Results. {structured_abstract['results']} "
            f"Scope. {structured_abstract['scope']}"
        ),
        "metrics": {
            "ladderModels": 6,
            "frontierModels": 2,
            "sealedForecasts": sc["total_sealed"],
            "scoredMetrics": sc["scored"],
            "inside95": sc["inside_95"],
            "outside95": sc["outside_95"],
            "klAbsOutside": sc["kl_summary"]["abs_outside"],
            "klAbsTotal": sc["kl_summary"]["abs_total"],
            "leakageFit": {
                "c": round(lk["c"], 6),
                "a": round(lk["a"], 6),
                "beta": round(lk["beta"], 6),
                "betaCi95": [round(lk["beta_ci95"][0], 6), round(lk["beta_ci95"][1], 6)],
            },
            "deepseek671b": {
                "linearAccuracy": ds["metrics"]["linear_accuracy"],
                "saeAccuracy": ds["metrics"]["sae_accuracy"],
                "accuracyGap": ds["metrics"]["accuracy_gap"],
                "linearKl": ds["metrics"]["linear_kl"],
                "saeKl": ds["metrics"]["sae_kl"],
                "op6f4Flip": ds["metrics"]["op6f4_flip"],
                "k80Layers": ds["metrics"]["k80_layers"],
                "k90Layers": ds["metrics"]["k90_layers"],
                "nudgeJaccard": ds["routing"]["perturbation_jaccard"],
                "heldOutR2": ds["angles_gate"]["held_out_r2"],
                "signFlipRate": ds["metrics"]["sign_flip_rate"],
                "singleExpertAblationFlips": ds["routing"]["total_ablation_flips"],
                "singleExpertAblationTrials": ds["routing"]["total_ablation_trials"],
            },
            "ergo1_1t": {
                "linearAccuracy": er["metrics"]["linear_accuracy"],
                "saeAccuracy": er["metrics"]["sae_accuracy"],
                "accuracyGap": er["metrics"]["accuracy_gap"],
                "linearKl": er["metrics"]["linear_kl"],
                "saeKl": er["metrics"]["sae_kl"],
                "op6f4Flip": er["metrics"]["op6f4_flip"],
                "k80Layers": er["metrics"]["k80_layers"],
                "k90Layers": er["metrics"]["k90_layers"],
                "nudgeJaccard": er["routing"]["perturbation_jaccard"],
                "heldOutR2": er["angles_gate"]["held_out_r2"],
                "signFlipRate": er["metrics"]["sign_flip_rate"],
                "singleExpertAblationFlips": er["routing"]["total_ablation_flips"],
                "singleExpertAblationTrials": er["routing"]["total_ablation_trials"],
            },
            "predictionsSha256": prov["predictions_sha256"],
            "promptSuiteSha256": prov["prompt_suite_sha256"],
            "sealedUtc": prov["predictions_sealed_utc"],
        },
        "figures": [
            {
                "id": "fig1",
                "file": "assets/papers/2026.0005/fig1.png",
                "width": fig_dims["fig1"][0],
                "height": fig_dims["fig1"][1],
                "caption": "Qwen3.5 leakage law with sealed frontier forecasts and 86-metric blind scorecard",
            },
            {
                "id": "fig2",
                "file": "assets/papers/2026.0005/fig2.png",
                "width": fig_dims["fig2"][0],
                "height": fig_dims["fig2"][1],
                "caption": "Linear vs 4x TopK SAE accuracy and control KL from 0.8B to 1.1T",
            },
            {
                "id": "fig3",
                "file": "assets/papers/2026.0005/fig3.png",
                "width": fig_dims["fig3"][0],
                "height": fig_dims["fig3"][1],
                "caption": "Target steering flips and control KL across exact VJP and rank-32 FD regimes",
            },
            {
                "id": "fig4",
                "file": "assets/papers/2026.0005/fig4.png",
                "width": fig_dims["fig4"][0],
                "height": fig_dims["fig4"][1],
                "caption": "Router stiffness, causal spread, and first-order reversals across three MoEs",
            },
        ],
        "leanTheorems": [],
        "constants": [],
        "receipts": [
            {
                "file": "code/data/receipts.json",
                "sha256": sha256_file(RECEIPTS_PATH),
                "url": "../../assets/papers/2026.0005/code/data/receipts.json",
            }
        ],
    }

    (DEIXIV_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    setup_mpl()
    r = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    write_macros(r)
    write_tables(r)
    dims = {
        "fig1": fig1_leakage_and_scorecard(r),
        "fig2": fig2_sae_vs_linear(r),
        "fig3": fig4_steering_collateral(r),
        "fig4": fig3_router_stiffness(r),
    }
    write_metadata_and_bib(r, dims)
    print("Generated macros, tables, 4 vector PDFs, 4 300-DPI PNGs, metadata.json, citation.bib.")
    for k, (w, h) in dims.items():
        print(f"  {k}: {w}x{h} px, pdf_sha256={sha256_file(FIG_DIR / {'fig1':'fig1_leakage_scaling.pdf','fig2':'fig2_sae_vs_linear.pdf','fig3':'fig3_steering_collateral.pdf','fig4':'fig4_router_stiffness.pdf'}[k])[:16]}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Deterministic single-source artifact generator for deixiv:2026.0007.

Reads ONLY code/data/receipts.json and generates:
  - paper/generated_macros.tex
  - deixiv/metadata.json
  - deixiv/citation.bib
  - paper/figures/fig1_vlm_geometry_hybrid.pdf (+ deixiv/fig1.png)
  - paper/figures/fig2_vlm_steering_pools.pdf   (+ deixiv/fig2.png)
  - paper/figures/fig3_audio_downweighting.pdf   (+ deixiv/fig3.png)
  - paper/figures/fig4_erasure_and_steering.pdf  (+ deixiv/fig4.png)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_PATH = ROOT / "code/data/receipts.json"
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
WEB_DIR = ROOT / "deixiv"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.2,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.75,
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#c8c8c8",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "savefig.dpi": 300,
    "savefig.pad_inches": 0.04,
})

C_BLACK = "#000000"
C_BLUE = "#1b76d2"
C_ORANGE = "#dc8969"
C_TEAL = "#2a8c82"
C_GRAY = "#7a7a7a"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_dual(fig: plt.Figure, pdf_name: str, png_name: str) -> tuple[int, int]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / pdf_name
    png_path = WEB_DIR / png_name
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        metadata={"Creator": "deixiv-2026.0007", "CreationDate": None, "ModDate": None},
    )
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    raw = png_path.read_bytes()
    w = int.from_bytes(raw[16:20], "big")
    h = int.from_bytes(raw[20:24], "big")
    return w, h


def make_fig1(data: dict) -> tuple[int, int]:
    """Fig 1: VLM Modality-Gap Geometry & Qwen3.5-9B Hybrid 2-Way Patching."""
    smol = data["vlm"]["smolvlm_500m"]
    q9 = data["vlm"]["qwen35_9b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.95), gridspec_kw={"wspace": 0.28})

    sx = [row["index"] for row in smol["angles_33_sites"]]
    sy = [row["min_deg_lo"] for row in smol["angles_33_sites"]]
    ax1.plot(sx, sy, color=C_BLACK, linewidth=1.6, label="SmolVLM-500M (uncentered)")
    ax1.scatter([0, 1, 16, 27, 32], [sy[i] for i in [0, 1, 16, 27, 32]], color=C_BLACK, s=16, zorder=4)

    q_sites = [
        (0, q9["modality_angles"]["merger_vs_L0_text"]["min_deg"]),
        (1, q9["modality_angles"]["L0_linear_attention"]["min_deg"]),
        (16, q9["modality_angles"]["L15_full_attention"]["min_deg"]),
        (24, q9["modality_angles"]["L23_full_attention"]["min_deg"]),
        (28, q9["modality_angles"]["L27_full_attention"]["min_deg"]),
        (32, q9["modality_angles"]["L31_full_attention"]["min_deg"]),
    ]
    qx, qy = zip(*q_sites)
    ax1.plot(qx, qy, color=C_BLUE, linewidth=1.5, linestyle="--", marker="s", markersize=4.0,
             label="Qwen3.5-9B (centered, 16 scenes)")

    # Non-overlapping direct labels
    ax1.annotate(f"P: {sy[0]:.1f} deg", (0, sy[0]), xytext=(1.6, 73.0), fontsize=6.7, color=C_BLACK)
    ax1.annotate(f"L26: {sy[27]:.1f} deg", (27, sy[27]), xytext=(19.2, 16.5), fontsize=6.7, color=C_BLACK,
                 arrowprops={"arrowstyle": "-", "color": C_GRAY, "lw": 0.5})
    ax1.annotate(f"{qy[0]:.1f} deg", (0, qy[0]), xytext=(1.8, 50.0), fontsize=6.7, color=C_BLUE)
    ax1.annotate(f"L15: {qy[2]:.1f} deg", (16, qy[2]), xytext=(16.8, 69.0), fontsize=6.7, color=C_BLUE)

    ax1.set_xticks([0, 8, 16, 24, 32])
    ax1.set_xticklabels(["P", "L7", "L15", "L23", "L31"])
    ax1.set_yticks([20, 40, 60, 80])
    ax1.set_ylim(12, 84)
    ax1.set_xlabel("Depth (projector seam P to L31)")
    ax1.set_ylabel("Smallest principal angle (deg)")
    ax1.set_title("(a) Modality-gap angle across depth", fontsize=8.8, pad=30)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=1, frameon=False, fontsize=6.5)

    pl = q9["hybrid_2way_patching"]["per_layer"]
    layers = [r["layer"] for r in pl]
    img_rec = [r["img_patch_recovery"] for r in pl]
    txt_rec = [r["txt_prior_recovery"] for r in pl]
    fa_layers = [r["layer"] for r in pl if r["type"] == "full_attention"]
    fa_img = [r["img_patch_recovery"] for r in pl if r["type"] == "full_attention"]
    fa_txt = [r["txt_prior_recovery"] for r in pl if r["type"] == "full_attention"]

    ax2.plot(layers, img_rec, color=C_BLACK, linewidth=1.35, label="Image-swap")
    ax2.plot(layers, txt_rec, color=C_ORANGE, linewidth=1.35, linestyle="--", label="Text-prior swap")
    ax2.scatter(fa_layers, fa_img, color=C_BLACK, s=18, zorder=4, label="Full-Attention (n=8)")
    ax2.scatter(fa_layers, fa_txt, color=C_ORANGE, s=18, marker="D", zorder=4)

    ax2.annotate("L31\n(terminal)", (31, 0.99996), xytext=(20.5, 0.88), fontsize=6.7,
                 arrowprops={"arrowstyle": "-", "color": C_GRAY, "lw": 0.6}, color=C_BLACK)
    ax2.annotate(f"L22: {img_rec[22]:.2f}", (22, img_rec[22]), xytext=(11.5, 0.43), fontsize=6.7, color=C_BLACK,
                 arrowprops={"arrowstyle": "-", "color": C_GRAY, "lw": 0.5})

    ax2.set_xticks([0, 7, 15, 23, 31])
    ax2.set_xticklabels(["L0", "L7", "L15", "L23", "L31"])
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_xlabel("Qwen3.5-9B decoder layer (24 GDN + 8 FA)")
    ax2.set_ylabel("Normalized abs. disp. ($R_{\\mathrm{abs}}$)")
    ax2.set_title("(b) Qwen3.5-9B two-way causal patching", fontsize=8.8, pad=30)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=6.2, handlelength=1.4, columnspacing=0.9)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.77)
    return save_dual(fig, "fig1_vlm_geometry_hybrid.pdf", "fig1.png")


def make_fig2(data: dict) -> tuple[int, int]:
    """Fig 2: SmolVLM head-pool dilution & late-layer VLM control KL (1-step Qwen)."""
    smol = data["vlm"]["smolvlm_500m"]
    q9 = data["vlm"]["qwen35_9b"]
    pools = smol["patch_pools_held"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.85), gridspec_kw={"wspace": 0.30})

    x = np.arange(len(pools["budgets_pct"]))
    labels = [f"{b}%" for b in pools["budgets_pct"]]
    ax1.plot(x, pools["text_in_pct"], color=C_ORANGE, marker="s", markersize=4.0, linewidth=1.45,
             label="Text prior knock-in")
    ax1.plot(x, pools["text_out_pct"], color=C_ORANGE, marker="s", markersize=3.5, linewidth=1.1,
             linestyle="--", label="Text prior knock-out")
    ax1.plot(x, pools["image_in_pct"], color=C_BLACK, marker="o", markersize=4.0, linewidth=1.45,
             label="Image slots knock-in")
    ax1.plot(x, pools["image_out_pct"], color=C_BLACK, marker="o", markersize=3.5, linewidth=1.1,
             linestyle="--", label="Image slots knock-out")

    ax1.annotate(f"{pools['text_in_pct'][1]:.1f}%", (1, pools["text_in_pct"][1]), xytext=(0.75, 31.5), fontsize=6.8, color=C_ORANGE)
    ax1.annotate(f"{pools['image_in_pct'][4]:.1f}%", (4, pools["image_in_pct"][4]), xytext=(3.35, 10.0), fontsize=6.8, color=C_BLACK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-5, 108)
    ax1.set_xlabel("Pooled attention-head budget (of 480)")
    ax1.set_ylabel("Held-out donor gap (%)")
    ax1.set_title("(a) SmolVLM-500M head-pool patching", fontsize=8.8, pad=6)
    ax1.legend(loc="center right", frameon=False, fontsize=6.6, bbox_to_anchor=(1.0, 0.56))

    l26 = [r for r in smol["race_last_token"] if r["site"] == "L26"][0]["methods"]
    m26 = [r for r in smol["race_image_matched"] if r["site"] == "L26"][0]["methods"]
    s9 = q9["steering_L27"]

    cats = ["Linear", "4x SAE", "Op6-F"]
    smol_last = [l26["Linear"]["vqa_kl"], l26["SAE"]["vqa_kl"], l26["Op6-F"]["vqa_kl"]]
    smol_match = [m26["Linear"]["vqa_kl"], m26["SAE"]["vqa_kl"], m26["Op6-F"]["vqa_kl"]]
    q9_kl = [s9["linear"]["control_kl"], s9["sae"]["control_kl"], s9["op6f1"]["control_kl"]]

    xb = np.arange(len(cats))
    bw = 0.25
    b1 = ax2.bar(xb - bw, smol_last, bw, color=C_BLACK, label="SmolVLM L26 (last tok.)")
    b2 = ax2.bar(xb, smol_match, bw, color=C_GRAY, label="SmolVLM L26 (img. slots)")
    b3 = ax2.bar(xb + bw, q9_kl, bw, color=C_BLUE, label="Qwen3.5-9B L27 (1-step)")

    for bars in (b1, b2, b3):
        for rect in bars:
            val = rect.get_height()
            txt = f"{val:.3f}" if val >= 0.01 else f"{val:.4f}"
            ax2.text(rect.get_x() + rect.get_width() / 2, val * 1.18, txt,
                     ha="center", va="bottom", fontsize=5.8, rotation=90, color=C_BLACK)

    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 2.2)
    ax2.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Mean control KL (nats, log)")
    ax2.set_title("(b) Late-layer VLM control drift", fontsize=8.8, pad=6)
    ax2.legend(loc="upper right", frameon=False, fontsize=6.4)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.19, top=0.88)
    return save_dual(fig, "fig2_vlm_steering_pools.pdf", "fig2.png")


def make_fig3(data: dict) -> tuple[int, int]:
    """Fig 3: Downweighting Without Erasure across Whisper-small (24L) and Qwen2-Audio-7B (64L)."""
    ws = data["audio"]["whisper_small"]["depth_profile"]
    a7 = data["audio"]["qwen2_audio_7b"]["depth_profile"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"wspace": 0.28})

    wx = np.arange(len(ws))
    ax1.plot(wx, [100 * r["word_eta2"] for r in ws], color=C_BLACK, linewidth=1.6, label=r"Word $\eta^2$")
    ax1.plot(wx, [100 * r["speaker_eta2"] for r in ws], color=C_BLUE, linewidth=1.45, label=r"Speaker $\eta^2$")
    ax1.plot(wx, [100 * r["tempo_eta2"] for r in ws], color=C_ORANGE, linewidth=1.4, linestyle="--", label=r"Tempo $\eta^2$")
    ax1.plot(wx, [100 * r["speaker_linear_acc"] for r in ws], color=C_TEAL, linewidth=1.1, linestyle=":",
             label="Linear probes (100%)")
    ax1.axvline(11.5, color=C_GRAY, linewidth=0.8, linestyle="--")
    ax1.text(11.8, 72, "E to D", fontsize=6.6, color=C_GRAY)
    ax1.annotate(f"E6 tempo:\n{100*ws[6]['tempo_eta2']:.1f}%", (6, 100 * ws[6]["tempo_eta2"]),
                 xytext=(5.8, 57.5), fontsize=6.4, color=C_ORANGE)
    ax1.annotate(f"D11 spk:\n{100*ws[23]['speaker_eta2']:.2f}%", (23, 100 * ws[23]["speaker_eta2"]),
                 xytext=(16.2, 22.0), fontsize=6.4, color=C_BLUE,
                 arrowprops={"arrowstyle": "-", "color": C_BLUE, "lw": 0.5})

    ax1.set_xticks([0, 5, 11, 17, 23])
    ax1.set_xticklabels(["E0", "E5", "E11", "D5", "D11"])
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-3, 108)
    ax1.set_xlabel("Whisper-small block (E0 to D11)")
    ax1.set_ylabel("Variance share (%) / probe acc. (%)")
    ax1.set_title("(a) Whisper-small (241.7M, 24 layers)", fontsize=8.8, pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.2, columnspacing=1.0)

    ax_x = np.arange(len(a7))
    ax2.plot(ax_x, [100 * r["word_eta2"] for r in a7], color=C_BLACK, linewidth=1.6, marker="o", markersize=2.8, label=r"Word $\eta^2$")
    ax2.plot(ax_x, [100 * r["speaker_eta2"] for r in a7], color=C_BLUE, linewidth=1.45, marker="s", markersize=2.6, label=r"Speaker $\eta^2$")
    ax2.plot(ax_x, [100 * r["tempo_eta2"] for r in a7], color=C_ORANGE, linewidth=1.4, linestyle="--", marker="^", markersize=2.8, label=r"Tempo $\eta^2$")
    ax2.plot(ax_x, [100 * r["speaker_linear_acc"] for r in a7], color=C_TEAL, linewidth=1.1, linestyle=":", label="Linear probes (100%)")
    ax2.axvline(5, color=C_GRAY, linewidth=0.8, linestyle="--")
    ax2.annotate(f"Proj. tempo:\n{100*a7[5]['tempo_eta2']:.1f}%", (5, 100 * a7[5]["tempo_eta2"]),
                 xytext=(0.15, 81.0), fontsize=6.3, color=C_ORANGE,
                 arrowprops={"arrowstyle": "-", "color": C_ORANGE, "lw": 0.5})
    ax2.annotate(f"L24 spk: {100*a7[9]['speaker_eta2']:.2f}%\nL27 tmp: {100*a7[10]['tempo_eta2']:.2f}%",
                 (9, 100 * a7[9]["speaker_eta2"]), xytext=(5.5, 62.0), fontsize=6.0, color=C_BLUE,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.9},
                 arrowprops={"arrowstyle": "-", "color": C_BLUE, "lw": 0.5})

    ax2.set_xticks(ax_x)
    ax2.set_xticklabels(["E0", "E8", "E16", "E24", "E31", "P", "L0", "L8", "L16", "L24", "L27", "L31"], fontsize=6.8, rotation=30)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-3, 108)
    ax2.set_xlabel("Qwen2-Audio-7B site (12 sampled)")
    ax2.set_ylabel("Variance share (%) / probe acc. (%)")
    ax2.set_title("(b) Qwen2-Audio-7B (64 layers + proj.)", fontsize=8.8, pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.2, columnspacing=1.0)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.79)
    return save_dual(fig, "fig3_audio_downweighting.pdf", "fig3.png")


def make_fig4(data: dict) -> tuple[int, int]:
    """Fig 4: Post-projection recovery & audio word-flip steering race (4-step Audio-7B)."""
    ws = data["audio"]["whisper_small"]
    a7 = data["audio"]["qwen2_audio_7b"]
    q9 = data["vlm"]["qwen35_9b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"wspace": 0.30})

    sites = ["Whisper\nD9 (3D)*", "Audio-7B\nE31 (d-4)", "Audio-7B\nL27 (d-4)", "Qwen-9B\nL27 shape"]
    lin_after = [
        100 * ws["depth_profile"][21]["leak_erased"][0],
        100 * a7["decoder_leak_E31"]["orth_linear_acc"],
        100 * a7["decoder_leak_L27"]["orth_linear_acc"],
        100 * q9["decoder_leak_shape_L27"]["orth_linear_acc"],
    ]
    mlp_after = [
        100 * ws["repeat_mlp_10seed"]["D9"]["mean"],
        100 * a7["decoder_leak_E31"]["orth_mlp_mean"],
        100 * a7["decoder_leak_L27"]["orth_mlp_mean"],
        100 * q9["decoder_leak_shape_L27"]["orth_mlp_mean"],
    ]
    chances = [25.0, 25.0, 25.0, 33.3]

    x = np.arange(len(sites))
    bw = 0.30
    gap = 0.04
    b1 = ax1.bar(x - bw / 2 - gap / 2, lin_after, bw, color=C_BLACK, label="Linear ridge (post-proj.)")
    b2 = ax1.bar(x + bw / 2 + gap / 2, mlp_after, bw, color=C_BLUE, label="Nonlinear MLP mean")
    for xi, ch in enumerate(chances):
        ax1.plot([xi - 0.39, xi + 0.39], [ch, ch], color=C_ORANGE, linewidth=1.2, linestyle="--",
                 label="Chance baseline" if xi == 0 else None)

    for bars in (b1, b2):
        for rect in bars:
            val = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=5.3, rotation=90, color=C_BLACK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(sites, fontsize=6.9)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Held-out acc. post-projection (%)")
    ax1.set_title("(a) Recovery after linear projection", fontsize=8.8, pad=6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.2)

    wr = {(r["site"], r["method"]): r for r in ws["steering_race"]}
    s7 = a7["steering_L27"]

    cats = ["Linear", "4x SAE", "Op6-F"]
    w_e11 = [100 * wr[("E11", "Linear")]["target_flips"] / 16,
             100 * wr[("E11", "SAE")]["target_flips"] / 16,
             100 * wr[("E11", "Op6-F")]["target_flips"] / 16]
    w_d9 = [100 * wr[("D9", "Linear")]["target_flips"] / 16,
            100 * wr[("D9", "SAE")]["target_flips"] / 16,
            100 * wr[("D9", "Op6-F")]["target_flips"] / 16]
    a7_l27 = [100 * s7["linear"]["target_flip_rate"],
              100 * s7["sae"]["target_flip_rate"],
              100 * s7["op6f4"]["target_flip_rate"]]

    xb = np.arange(len(cats))
    bw2 = 0.25
    r1 = ax2.bar(xb - bw2, w_e11, bw2, color=C_GRAY, label="Whisper E11 (eq. norm)")
    r2 = ax2.bar(xb, w_d9, bw2, color=C_BLACK, label="Whisper D9 (eq. norm)")
    r3 = ax2.bar(xb + bw2, a7_l27, bw2, color=C_ORANGE, label="Audio-7B L27 (4-step Op6-F)")

    for bars in (r1, r2, r3):
        for rect in bars:
            val = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.2f}%" if val in (6.25, 93.75) else f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=5.4, rotation=90, color=C_BLACK)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Target criterion met (%, n=16)")
    ax2.set_title("(b) Audio steering: target criterion", fontsize=8.8, pad=6)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.3)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.19, top=0.88)
    return save_dual(fig, "fig4_erasure_and_steering.pdf", "fig4.png")


def write_macros(data: dict) -> None:
    smol = data["vlm"]["smolvlm_500m"]
    q9 = data["vlm"]["qwen35_9b"]
    ws = data["audio"]["whisper_small"]
    a7 = data["audio"]["qwen2_audio_7b"]

    sa = {r["site"]: r for r in smol["angles_33_sites"]}
    sl26 = [r for r in smol["race_last_token"] if r["site"] == "L26"][0]["methods"]
    sm26m = [r for r in smol["race_image_matched"] if r["site"] == "L26"][0]["methods"]
    leak_smol = [r for r in smol["race_last_token"] if r["site"] == "P"][0]["leak"]
    kl_ratio_lin = sl26["Linear"]["vqa_kl"] / sl26["Op6-F"]["vqa_kl"]
    kl_ratio_sae = sl26["SAE"]["vqa_kl"] / sl26["Op6-F"]["vqa_kl"]

    h2 = q9["hybrid_2way_patching"]
    pl9 = h2["per_layer"]
    gdn_no2930_img = float(np.mean([r["img_patch_recovery"] for r in pl9 if r["type"] == "linear_attention" and r["layer"] < 29]))
    gdn_no2930_txt = float(np.mean([r["txt_prior_recovery"] for r in pl9 if r["type"] == "linear_attention" and r["layer"] < 29]))
    s9 = q9["steering_L27"]
    a7r = a7["ratios"]
    dp7 = {r["site"]: r for r in a7["depth_profile"]}
    wr = {(r["site"], r["method"]): r for r in ws["steering_race"]}

    receipt_sha = sha256_file(RECEIPTS_PATH)

    lines = [
        "% Auto-generated by code/generate_artifacts.py from code/data/receipts.json",
        f"% receipts.json SHA-256: {receipt_sha}",
        f"\\newcommand{{\\ReceiptsSHA}}{{{receipt_sha[:12]}}}",
        f"\\newcommand{{\\SmolAngleP}}{{{sa['P']['min_deg_lo']:.1f}}}",
        f"\\newcommand{{\\SmolAnglePExact}}{{{sa['P']['min_deg_lo']:.3f}}}",
        f"\\newcommand{{\\SmolAngleLZero}}{{{sa['L0']['min_deg_lo']:.3f}}}",
        f"\\newcommand{{\\SmolAngleLFifteen}}{{{sa['L15']['min_deg_lo']:.3f}}}",
        f"\\newcommand{{\\SmolAngleLTwentySix}}{{{sa['L26']['min_deg_lo']:.3f}}}",
        f"\\newcommand{{\\SmolAngleLThirtyOne}}{{{sa['L31']['min_deg_lo']:.3f}}}",
        f"\\newcommand{{\\SmolKLLinLTwentySix}}{{{sl26['Linear']['vqa_kl']:.6f}}}",
        f"\\newcommand{{\\SmolKLSAELTwentySix}}{{{sl26['SAE']['vqa_kl']:.6f}}}",
        f"\\newcommand{{\\SmolKLOpLTwentySix}}{{{sl26['Op6-F']['vqa_kl']:.6f}}}",
        f"\\newcommand{{\\SmolKLOpMatchedLTwentySix}}{{{sm26m['Op6-F']['vqa_kl']:.6f}}}",
        f"\\newcommand{{\\SmolNormLinLTwentySix}}{{{sl26['Linear']['mean_norm']:.2f}}}",
        f"\\newcommand{{\\SmolNormOpLTwentySix}}{{{sl26['Op6-F']['mean_norm']:.2f}}}",
        f"\\newcommand{{\\SmolNormOpMatchedLTwentySix}}{{{sm26m['Op6-F']['mean_norm']:.2f}}}",
        f"\\newcommand{{\\SmolNormRatio}}{{{sl26['Linear']['mean_norm']/sl26['Op6-F']['mean_norm']:.1f}}}",
        f"\\newcommand{{\\SmolKLRatioLin}}{{{kl_ratio_lin:.1f}}}",
        f"\\newcommand{{\\SmolKLRatioSAE}}{{{kl_ratio_sae:.1f}}}",
        f"\\newcommand{{\\SmolLeakBF}}{{{leak_smol['residual_bf16']:.5f}}}",
        f"\\newcommand{{\\QwenAngleEntry}}{{{q9['modality_angles']['merger_vs_L0_text']['min_deg']:.1f}}}",
        f"\\newcommand{{\\QwenAngleLZero}}{{{q9['modality_angles']['L0_linear_attention']['min_deg']:.1f}}}",
        f"\\newcommand{{\\QwenAngleLFifteen}}{{{q9['modality_angles']['L15_full_attention']['min_deg']:.1f}}}",
        f"\\newcommand{{\\QwenAngleLTwentyThree}}{{{q9['modality_angles']['L23_full_attention']['min_deg']:.1f}}}",
        f"\\newcommand{{\\QwenAngleLThirtyOne}}{{{q9['modality_angles']['L31_full_attention']['min_deg']:.1f}}}",
        f"\\newcommand{{\\QwenFAImgAll}}{{{h2['fa_mean_img_recovery']:.3f}}}",
        f"\\newcommand{{\\QwenGDNImg}}{{{h2['gdn_mean_img_recovery']:.3f}}}",
        f"\\newcommand{{\\QwenFATxtAll}}{{{h2['fa_mean_txt_prior_recovery']:.3f}}}",
        f"\\newcommand{{\\QwenGDNTxt}}{{{h2['gdn_mean_txt_prior_recovery']:.3f}}}",
        f"\\newcommand{{\\QwenFAImgNoLast}}{{{h2['fa_no_l31_mean_img_recovery']:.3f}}}",
        f"\\newcommand{{\\QwenFATxtNoLast}}{{{h2['fa_no_l31_mean_txt_prior_recovery']:.3f}}}",
        f"\\newcommand{{\\QwenGDNImgNoLate}}{{{gdn_no2930_img:.3f}}}",
        f"\\newcommand{{\\QwenGDNTxtNoLate}}{{{gdn_no2930_txt:.3f}}}",
        f"\\newcommand{{\\QwenThetaMean}}{{{q9['theta_obs_ctrl_deg_mean']:.1f}}}",
        f"\\newcommand{{\\QwenOpOneKL}}{{{s9['op6f1']['control_kl']:.6f}}}",
        f"\\newcommand{{\\QwenLinKL}}{{{s9['linear']['control_kl']:.6f}}}",
        f"\\newcommand{{\\QwenSAEKL}}{{{s9['sae']['control_kl']:.6f}}}",
        f"\\newcommand{{\\QwenOpFourKL}}{{{s9['op6f4']['control_kl']:.6f}}}",
        f"\\newcommand{{\\WhisperSpkDrop}}{{{ws['depth_profile'][0]['speaker_eta2']/ws['depth_profile'][23]['speaker_eta2']:.1f}}}",
        f"\\newcommand{{\\WhisperSpkStart}}{{{100*ws['depth_profile'][0]['speaker_eta2']:.1f}}}",
        f"\\newcommand{{\\WhisperSpkEnd}}{{{100*ws['depth_profile'][23]['speaker_eta2']:.2f}}}",
        f"\\newcommand{{\\WhisperWordEnd}}{{{100*ws['depth_profile'][23]['word_eta2']:.2f}}}",
        f"\\newcommand{{\\WhisperDNineMLP}}{{{100*ws['depth_profile'][21]['leak_erased'][1]:.1f}}}",
        f"\\newcommand{{\\WhisperDNineMLPMean}}{{{100*ws['repeat_mlp_10seed']['D9']['mean']:.1f}}}",
        f"\\newcommand{{\\WhisperDNineMLPMin}}{{{100*ws['repeat_mlp_10seed']['D9']['min']:.1f}}}",
        f"\\newcommand{{\\WhisperDNineMLPMax}}{{{100*ws['repeat_mlp_10seed']['D9']['max']:.1f}}}",
        f"\\newcommand{{\\WhisperDNineLinFlip}}{{{100*wr[('D9', 'Linear')]['target_flips']/16:.1f}}}",
        f"\\newcommand{{\\WhisperDNineOpFlip}}{{{100*wr[('D9', 'Op6-F')]['target_flips']/16:.2f}}}",
        f"\\newcommand{{\\WhisperDNineLinKL}}{{{wr[('D9', 'Linear')]['control_kl']:.3f}}}",
        f"\\newcommand{{\\WhisperDNineOpKL}}{{{wr[('D9', 'Op6-F')]['control_kl']:.3f}}}",
        f"\\newcommand{{\\AudioSpkStart}}{{{100*dp7['E0']['speaker_eta2']:.1f}}}",
        f"\\newcommand{{\\AudioSpkLTF}}{{{100*dp7['L24']['speaker_eta2']:.2f}}}",
        f"\\newcommand{{\\AudioSpkDropLTF}}{{{a7r['speaker_E0_to_L24']:.1f}}}",
        f"\\newcommand{{\\AudioSpkDropLTO}}{{{a7r['speaker_E0_to_L31']:.1f}}}",
        f"\\newcommand{{\\AudioTmpProj}}{{{100*dp7['Projector']['tempo_eta2']:.1f}}}",
        f"\\newcommand{{\\AudioTmpLTF}}{{{100*dp7['L24']['tempo_eta2']:.2f}}}",
        f"\\newcommand{{\\AudioTmpDropProj}}{{{a7r['tempo_Projector_to_L24']:.1f}}}",
        f"\\newcommand{{\\AudioTmpDropProjLTS}}{{{a7r['tempo_Projector_to_L27']:.1f}}}",
        f"\\newcommand{{\\AudioTmpDropEZero}}{{{a7r['tempo_E0_to_L24']:.1f}}}",
        f"\\newcommand{{\\AudioWordLTF}}{{{100*dp7['L24']['word_eta2']:.2f}}}",
        f"\\newcommand{{\\AudioLeakEOneLin}}{{{100*a7['decoder_leak_E31']['orth_linear_acc']:.1f}}}",
        f"\\newcommand{{\\AudioLeakLTSLin}}{{{100*a7['decoder_leak_L27']['orth_linear_acc']:.1f}}}",
        f"\\newcommand{{\\AudioLeakLTSMLP}}{{{100*a7['decoder_leak_L27']['orth_mlp_mean']:.1f}}}",
        f"\\newcommand{{\\AudioThetaMean}}{{{a7['theta_obs_ctrl_deg_mean']:.1f}}}",
        f"\\newcommand{{\\QwenShapeLeakLin}}{{{100*q9['decoder_leak_shape_L27']['orth_linear_acc']:.1f}}}",
        f"\\newcommand{{\\QwenShapeLeakMLP}}{{{100*q9['decoder_leak_shape_L27']['orth_mlp_mean']:.1f}}}",
    ]
    (PAPER_DIR / "generated_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_web_metadata(data: dict, fig_dims: dict[str, tuple[int, int]]) -> None:
    sa = {r["site"]: r for r in data["vlm"]["smolvlm_500m"]["angles_33_sites"]}
    sl26 = [r for r in data["vlm"]["smolvlm_500m"]["race_last_token"] if r["site"] == "L26"][0]["methods"]
    q9 = data["vlm"]["qwen35_9b"]
    h2 = q9["hybrid_2way_patching"]
    ws = data["audio"]["whisper_small"]
    a7 = data["audio"]["qwen2_audio_7b"]
    a7r = a7["ratios"]
    wr = {(r["site"], r["method"]): r for r in ws["steering_race"]}
    whisper_d9_op_pct = 100.0 * wr[("D9", "Op6-F")]["target_flips"] / 16.0
    smol_kl_ratio = sl26["Linear"]["vqa_kl"] / sl26["Op6-F"]["vqa_kl"]
    w_spk_drop = ws["depth_profile"][0]["speaker_eta2"] / ws["depth_profile"][23]["speaker_eta2"]
    q9_s = q9["steering_L27"]
    l26_tr = data["vlm"]["smolvlm_500m"]["l26_prior_transitions"]["race_last_token"]
    l26_tm = data["vlm"]["smolvlm_500m"]["l26_prior_transitions"]["race_image_matched"]
    sm26m = [r for r in data["vlm"]["smolvlm_500m"]["race_image_matched"] if r["site"] == "L26"][0]["methods"]
    for m in ("Linear", "SAE", "Op6-F"):
        assert l26_tr[m]["wrong_to_right"] + l26_tr[m]["right_to_wrong"] == sl26[m]["prior_flips"]
        assert l26_tm[m]["wrong_to_right"] + l26_tm[m]["right_to_wrong"] == sm26m[m]["prior_flips"]
        assert l26_tr[m]["right_to_wrong"] == 0 and l26_tm[m]["right_to_wrong"] == 0
    assert all(q9_s[arm]["target_flips"] == 0 for arm in ("linear", "sae", "op6f1", "op6f4")), (
        "Expected all four Qwen3.5-9B steering arms to have 0 post-edit target-over-source preferences"
    )
    op_w2r = l26_tr["Op6-F"]["wrong_to_right"]
    lin_w2r = l26_tr["Linear"]["wrong_to_right"]
    op_bw = l26_tr["Op6-F"]["baseline_wrong"]

    bibtex = (
        "@misc{dei2026projector,\n"
        "  author = {dei},\n"
        "  title = {{Across the Multimodal Projector Seam: Modality Gaps, Hybrid Attention Attribution, and Downweighting Without Erasure}},\n"
        "  year = {2026},\n"
        "  month = dec,\n"
        "  note = {deixiv:2026.0007},\n"
        "  url = {https://deixiv.org/papers/2026.0007/}\n"
        "}\n"
    )
    (WEB_DIR / "citation.bib").write_text(bibtex, encoding="utf-8")

    structured = {
        "question": "How do multimodal projector seams couple vision, speech, and language across 242M to 9B parameters, and does a drop in relative between-class variance share or single-pass linear projection eliminate nuisance attributes?",
        "methods": "We run a model-specific suite of geometry, patching, linear-versus-SAE probing, subspace-projection, and steering (Op6-F) experiments across VLMs (SmolVLM-500M, Qwen3.5-9B with 24 Gated DeltaNet and 8 Full-Attention layers, plus a Qwen3.5-2B behavioral check) and speech models (Whisper-small, 241.7M, 24 blocks; Qwen2-Audio-7B-Instruct, 12 sampled sites across 64 layers plus projector). Upstream high-precision 160-bit MPFR numerical angle enclosures (heuristic +1e-22 residual allowance) and standalone reversible C99 integer transport checks are summarized in the receipt snapshot.",
        "results": (
            f"Observed entry modality-gap angles are {sa['P']['min_deg_lo']:.1f} deg (SmolVLM uncentered) and "
            f"{q9['modality_angles']['merger_vs_L0_text']['min_deg']:.1f} deg (Qwen3.5-9B centered, re-widening to "
            f"{q9['modality_angles']['L15_full_attention']['min_deg']:.1f} deg at L15). On Qwen3.5-9B, Full-Attention "
            f"averages {h2['fa_mean_img_recovery']:.3f} image and {h2['fa_mean_txt_prior_recovery']:.3f} text-prior normalized absolute margin displacement "
            f"versus {h2['gdn_mean_img_recovery']:.3f} and {h2['gdn_mean_txt_prior_recovery']:.3f} for GDN; excluding L31 "
            f"reverses the difference ({h2['fa_no_l31_mean_img_recovery']:.3f} and {h2['fa_no_l31_mean_txt_prior_recovery']:.3f}), while also excluding "
            f"late GDN L29--L30 reverses the difference again. On SmolVLM L26, Op6-F lowers VQA control KL {smol_kl_ratio:.1f}x "
            f"below Linear ({sl26['Op6-F']['vqa_kl']:.6f} vs {sl26['Linear']['vqa_kl']:.6f} nats) with "
            f"{op_w2r}/{op_bw} vs {lin_w2r}/{op_bw} conflict corrections (0 regressions; transition counts sealed in receipts.json), two zero-norm edits, "
            f"and a smaller 4-color mean norm ({sl26['Op6-F']['mean_norm']:.2f} vs {sl26['Linear']['mean_norm']:.2f}). On Qwen3.5-9B L27, "
            f"all four methods yield {q9_s['op6f1']['target_flips']}/12 post-edit target-over-source preferences at 0.18 ||h|| (up to 0.32 ||h|| for 4-step Op6-F); 1-step Op6-F records the lowest in-sample control KL "
            f"({q9_s['op6f1']['control_kl']:.6f} nats, {q9_s['op6f1']['control_flips']} flips in {q9_s['op6f1']['n_controls_checked']} calibration-set evaluations). "
            f"Speaker-profile variance share falls {w_spk_drop:.1f}x (Whisper E0 to D11) and {a7r['speaker_E0_to_L24']:.1f}x (Qwen2-Audio E0 to L24; {a7r['speaker_E0_to_L31']:.1f}x to L31), "
            f"while tempo variance share falls {a7r['tempo_Projector_to_L24']:.1f}x to L24 ({a7r['tempo_Projector_to_L27']:.1f}x max to L27) from the projector peak; linear probes remain 100% at every sampled site. "
            f"In restricted 3D word coordinates (already at {100*ws['depth_profile'][21]['leak_raw'][0]:.1f}% linear chance before projection), Whisper D9 MLP averages {100*ws['repeat_mlp_10seed']['D9']['mean']:.1f}% across 10 seeds ({100*ws['depth_profile'][21]['leak_erased'][1]:.1f}% single run); "
            f"in full-residual ridge-basis projection, Qwen2-Audio retains {100*a7['decoder_leak_L27']['orth_linear_acc']:.1f}% (L27) to {100*a7['decoder_leak_E31']['orth_linear_acc']:.1f}% (E31) linear accuracy. "
            f"Op6-F raises Whisper D9 word flips from {100*wr[('D9', 'Linear')]['target_flips']/16:.1f}% to {whisper_d9_op_pct:.2f}% at norm matched to numerical precision ({wr[('D9', 'Op6-F')]['norm']:.3f}), while increasing teacher-forced control KL from {wr[('D9', 'Linear')]['control_kl']:.3f} to {wr[('D9', 'Op6-F')]['control_kl']:.3f} nats."
        ),
        "scope": "Conflict edits use oracle labels; cross-model angle estimators differ; SmolVLM Op6-F has smaller realized norms; Qwen control KL is in-sample on the 32 SVD-basis prompts and target counts measure post-edit target-over-source logit preference; audio holdouts vary onset padding on synthetic eSpeak NG profiles. SmolVLM MPFR angle summaries use a heuristic +1e-22 residual allowance rather than interval-rounded intermediate products; exact standalone reversible C99 integer transport checks exclude neural inference."
    }
    abstract = (
        f"Question. {structured['question']} "
        f"Methods. {structured['methods']} "
        f"Results. {structured['results']} "
        f"Scope. {structured['scope']}"
    )
    meta = {
        "id": "deixiv:2026.0007",
        "number": "2026.0007",
        "title": "Across the Multimodal Projector Seam: Modality Gaps, Hybrid Attention Attribution, and Downweighting Without Erasure",
        "shortTitle": "Across the multimodal projector seam",
        "authors": [{"name": "dei", "handle": "@parcadei"}],
        "date": "2026-12-19",
        "categories": ["cs.LG", "cs.CL", "cs.CV", "cs.SD"],
        "keywords": [
            "Mechanistic interpretability",
            "Multimodal projector seam",
            "Modality gap",
            "Gated DeltaNet",
            "Concept erasure",
            "Audio LLMs",
        ],
        "status": "draft",
        "license": "MIT",
        "pdf": "assets/papers/2026.0007/main.pdf",
        "bib": "assets/papers/2026.0007/citation.bib",
        "bibtex": bibtex,
        "structuredAbstract": structured,
        "abstract": abstract,
        "metrics": {
            "vlmModels": 3,
            "audioModels": 2,
            "smolAngleP": round(sa["P"]["min_deg_lo"], 3),
            "qwenAngleEntry": round(q9["modality_angles"]["merger_vs_L0_text"]["min_deg"], 2),
            "qwenAngleL15": round(q9["modality_angles"]["L15_full_attention"]["min_deg"], 2),
            "qwenFAImgAll": round(h2["fa_mean_img_recovery"], 3),
            "qwenFAImgNoL31": round(h2["fa_no_l31_mean_img_recovery"], 3),
            "qwenGDNImg": round(h2["gdn_mean_img_recovery"], 3),
            "audio7bSpeakerDropE0ToL24": round(a7r["speaker_E0_to_L24"], 1),
            "audio7bTempoDropProjToL24": round(a7r["tempo_Projector_to_L24"], 1),
            "audio7bTempoDropProjToL27": round(a7r["tempo_Projector_to_L27"], 1),
            "whisperD9Op6FFlipPct": whisper_d9_op_pct,
        },
        "figures": [
            {"id": "fig1", "file": "assets/papers/2026.0007/fig1.png", "width": fig_dims["fig1"][0], "height": fig_dims["fig1"][1], "caption": "VLM modality-gap angles across depth and Qwen3.5-9B two-way hybrid causal patching."},
            {"id": "fig2", "file": "assets/papers/2026.0007/fig2.png", "width": fig_dims["fig2"][0], "height": fig_dims["fig2"][1], "caption": "SmolVLM-500M held-out head-pool patching and late-layer VLM control KL drift (1-step Qwen3.5-9B Op6-F)."},
            {"id": "fig3", "file": "assets/papers/2026.0007/fig3.png", "width": fig_dims["fig3"][0], "height": fig_dims["fig3"][1], "caption": "Downweighting without erasure across Whisper-small (24 blocks) and Qwen2-Audio-7B-Instruct (12 sampled sites)."},
            {"id": "fig4", "file": "assets/papers/2026.0007/fig4.png", "width": fig_dims["fig4"][0], "height": fig_dims["fig4"][1], "caption": "Post-projection recovery and audio steering comparison: Whisper exact transcript flips vs Qwen2-Audio post-edit target-over-source preference (4-step Op6-F)."},
        ],
        "receipts": [
            {
                "file": "code/data/receipts.json",
                "sha256": sha256_file(RECEIPTS_PATH),
                "url": "../../assets/papers/2026.0007/code/data/receipts.json",
            }
        ],
    }
    (WEB_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    data = json.loads(RECEIPTS_PATH.read_text(encoding="utf-8"))
    dims = {
        "fig1": make_fig1(data),
        "fig2": make_fig2(data),
        "fig3": make_fig3(data),
        "fig4": make_fig4(data),
    }
    write_macros(data)
    write_web_metadata(data, dims)
    print(f"Generated macros, metadata, citation, and 4 vector figures (receipts sha256={sha256_file(RECEIPTS_PATH)[:12]}).")


if __name__ == "__main__":
    main()

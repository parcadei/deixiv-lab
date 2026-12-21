"""Generate sealed master receipts, LaTeX macros, metadata, BibTeX, and 4 vector figures.

All numbers are loaded directly from strictly read-only Track G receipts and Lean sources.
Zero invented values, zero external network calls, byte-identical output across runs.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
AGY = ROOT.parent.parent
TRACK_G = AGY / "experiments" / "gb_neural_matter_phases"

SRC = {
    "master_receipt": TRACK_G / "receipts" / "track_g_neural_matter_receipt.json",
    "lean_source": TRACK_G / "lean" / "NeuralMatterPhases.lean",
    "lean_toolchain": TRACK_G / "lean" / "lean-toolchain",
    "lean_axioms_audit": ROOT / "code" / "data" / "lean_axioms_audit.json",
}

# Okabe-Ito colorblind-safe palette with pure black primary ink.
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_AMBER = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
INK_BLACK = "#000000"
INK_GRAY = "#555555"
GRID_GRAY = "#D0D0D0"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def upstream_canonical_bytes(payload: dict[str, Any]) -> bytes:
    rendered = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return rendered.encode("utf-8")


def strip_lean_comments(src: str) -> str:
    src = re.sub(r"/\-.*?\-/", "", src, flags=re.S)
    src = re.sub(r"--.*$", "", src, flags=re.M)
    return src


def audit_lean_file_with_captured_axioms(
    path: pathlib.Path,
    toolchain_path: pathlib.Path,
    axioms_audit_path: pathlib.Path,
) -> dict[str, Any]:
    """Verify Lean source statically and bind classifications to captured Lean #print axioms output."""
    raw = path.read_text(encoding="utf-8")
    source_sha = sha256_file(path)
    code = strip_lean_comments(raw)
    public_theorems = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", code, re.M)
    private_theorems = re.findall(r"^private\s+theorem\s+([A-Za-z0-9_']+)", code, re.M)
    sorry_n = len(re.findall(r"\bsorry\b", code))
    nd_n = len(re.findall(r"\bnative_decide\b", code))
    ax_n = len(re.findall(r"^\s*axiom\s+", code, re.M))
    tc = toolchain_path.read_text(encoding="utf-8").strip()

    cap = load_json(axioms_audit_path)
    if cap["lean_source_sha256"] != source_sha:
        raise RuntimeError("Captured lean_axioms_audit.json SHA-256 does not match Lean source.")
    if cap["toolchain"] != tc:
        raise RuntimeError("Captured lean_axioms_audit.json toolchain mismatch.")
    if cap["warning_as_error_exit_code"] != 0 or cap["axioms_query_exit_code"] != 0:
        raise RuntimeError("Captured Lean compiler audit reports nonzero exit code.")

    ax_map: dict[str, list[str]] = cap["axioms_by_theorem"]
    if set(ax_map.keys()) != set(public_theorems):
        raise RuntimeError("Captured lean_axioms_audit.json theorem set mismatch.")

    std_core = {"propext", "Classical.choice", "Quot.sound"}
    for name, ax_list in ax_map.items():
        unknown = set(ax_list) - std_core
        if unknown:
            raise RuntimeError(f"Non-standard Lean axiom(s) in {name}: {sorted(unknown)}")

    zero_ax = [t for t in public_theorems if ax_map[t] == []]
    propext_only = [t for t in public_theorems if ax_map[t] == ["propext"]]
    std_core_count = sum(1 for t in public_theorems if t not in zero_ax and t not in propext_only)

    return {
        "file": path.name,
        "sha256": source_sha,
        "toolchain": tc,
        "public_theorem_count": len(public_theorems),
        "private_helper_count": len(private_theorems),
        "public_theorems": public_theorems,
        "sorry_count": sorry_n,
        "native_decide_count": nd_n,
        "custom_axiom_count": ax_n,
        "captured_axioms_audit_file": "code/data/lean_axioms_audit.json",
        "captured_axioms_audit_sha256": sha256_file(axioms_audit_path),
        "zero_axiom_theorems": zero_ax,
        "propext_only_theorems": propext_only,
        "standard_core_only_count": std_core_count,
    }


def build_master_receipt() -> dict[str, Any]:
    master = load_json(SRC["master_receipt"])
    payload = master["payload"]
    recomputed_canon = hashlib.sha256(upstream_canonical_bytes(payload)).hexdigest()
    if recomputed_canon != master["canonical_sha256"]:
        raise RuntimeError(
            f"Upstream canonical_sha256 mismatch: {recomputed_canon} != {master['canonical_sha256']}"
        )

    lean_audit = audit_lean_file_with_captured_axioms(
        SRC["lean_source"], SRC["lean_toolchain"], SRC["lean_axioms_audit"]
    )
    if lean_audit["sha256"] != payload["module4_lean_formalization"]["sha256"]:
        raise RuntimeError("Upstream Lean SHA-256 mismatch against receipt payload.")
    if lean_audit["public_theorem_count"] != payload["module4_lean_formalization"]["public_theorem_count"]:
        raise RuntimeError("Upstream Lean public theorem count mismatch.")

    m1 = payload["module1_matter_phases"]
    m2 = payload["module2_nhse_pseudospectrum"]
    m3 = payload["module3_odd_elasticity"]

    total_2d_weights = sum(
        int(v["overall"]["matrix_count"]) for v in m1["weight_phase_audits"].values()
    )

    return {
        "paper_id": "deixiv:2026.0011",
        "schema_version": "paper11_receipts_v3",
        "source_hashes": {
            "track_g_receipt_file_sha256": sha256_file(SRC["master_receipt"]),
            "track_g_receipt_canonical_sha256": master["canonical_sha256"],
            "lean_source_sha256": lean_audit["sha256"],
            "lean_axioms_audit_sha256": lean_audit["captured_axioms_audit_sha256"],
        },
        "summary_counts": {
            "weight_audited_models": len(m1["weight_phase_audits"]),
            "live_audited_models": len(m1["live_read_control_correlations"]),
            "total_2d_weight_matrices": total_2d_weights,
            "qwen35_2d_weight_matrices": int(m1["weight_phase_audits"]["Qwen/Qwen3.5-0.8B"]["overall"]["matrix_count"]),
            "qwen35_linear_attn_layers": int(m1["qwen35_hybrid_architecture"]["linear_attention_layers"]),
            "qwen35_full_attn_layers": int(m1["qwen35_hybrid_architecture"]["full_attention_layers"]),
            "qwen35_total_layers": int(m1["qwen35_hybrid_architecture"]["num_hidden_layers"]),
            "nhse_subspace_dim": int(m2["live_model_jacobians"]["distilgpt2"]["subspace_dim"]),
            "odd_cycle_steps": int(m3["live_model_cycles_and_symplectic"]["distilgpt2"]["live_closed_loop"]["n_steps"]),
        },
        "lean_verification": lean_audit,
        "module1_matter_phases": m1,
        "module2_nhse_pseudospectrum": m2,
        "module3_odd_elasticity": m3,
    }


def fmt_sci(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0.0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(round(mant, digits)) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{digits}f}\\times 10^{{{exp}}}"


def fmt_sci_ceil(val: float, digits: int = 2) -> str:
    """Format an upward-rounded upper bound in LaTeX scientific notation so <= holds strictly."""
    if val == 0.0:
        return "0.0"
    exp = int(math.floor(math.log10(abs(val))))
    scale = 10.0 ** digits
    mant = math.ceil((abs(val) / (10.0 ** exp)) * scale) / scale
    if mant >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{digits}f}\\times 10^{{{exp}}}"


def fmt_sci_mpl(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0.0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(round(mant, digits)) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{digits}f}\\times 10^{{{exp}}}"


def fmt_signed(val: float, digits: int = 4) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):.{digits}f}"


def fmt_fixed(val: float, digits: int = 4) -> str:
    return f"{val:.{digits}f}"


def generate_macros(receipts: dict[str, Any]) -> str:
    m1 = receipts["module1_matter_phases"]
    m2 = receipts["module2_nhse_pseudospectrum"]
    m3 = receipts["module3_odd_elasticity"]
    lv = receipts["lean_verification"]
    sh = receipts["source_hashes"]
    sc = receipts["summary_counts"]

    q35 = m1["weight_phase_audits"]["Qwen/Qwen3.5-0.8B"]
    q35_lin = q35["by_block_family"]["linear_attention"]
    q35_full = q35["by_block_family"]["full_attention"]
    q35_mlp = q35["by_block_family"]["mlp"]
    q35_cmp_lf = q35["block_comparisons"]["linear_vs_full_attention"]
    q35_cmp_lm = q35["block_comparisons"]["linear_attention_vs_mlp"]
    q35_cmp_fm = q35["block_comparisons"]["full_attention_vs_mlp"]

    smol = m1["weight_phase_audits"]["HuggingFaceTB/SmolLM2-360M"]
    q3e = m1["weight_phase_audits"]["Qwen/Qwen3-Embedding-0.6B"]
    g2 = m1["weight_phase_audits"]["gpt2"]
    dg2 = m1["weight_phase_audits"]["distilgpt2"]

    rc_dg2 = m1["live_read_control_correlations"]["distilgpt2"]
    rc_g2 = m1["live_read_control_correlations"]["gpt2"]
    rc_q3e = m1["live_read_control_correlations"]["Qwen/Qwen3-Embedding-0.6B"]

    all_layer_thetas = [
        r["read_control_angle_deg"]
        for model_rc in (rc_dg2, rc_g2, rc_q3e)
        for r in model_rc["layers"]
    ]

    hn_sweep = {row["depth"]: row for row in m2["toeplitz_depth_sweep"]["sweep"]}
    hn4, hn8, hn12, hn16, hn20 = hn_sweep[4], hn_sweep[8], hn_sweep[12], hn_sweep[16], hn_sweep[20]
    max_ctrl_henrici = max(
        row["hermitian_control"]["henrici_departure_norm"]
        for row in m2["toeplitz_depth_sweep"]["sweep"]
    )

    def _span(model_id: str, label: str) -> dict[str, Any]:
        for sp in m2["live_model_jacobians"][model_id]["spans"]:
            if sp["span_label"] == label:
                return sp
        raise KeyError((model_id, label))

    dg_s1 = _span("distilgpt2", "single_layer_step")["live_jacobian"]
    dg_sm = _span("distilgpt2", "mid_block_propagation")["live_jacobian"]
    dg_sf = _span("distilgpt2", "full_depth_propagation")["live_jacobian"]
    g2_s1 = _span("gpt2", "single_layer_step")["live_jacobian"]
    g2_sm = _span("gpt2", "mid_block_propagation")["live_jacobian"]
    g2_sf = _span("gpt2", "full_depth_propagation")["live_jacobian"]
    q3_s1 = _span("Qwen/Qwen3-Embedding-0.6B", "single_layer_step")["live_jacobian"]
    q3_sm = _span("Qwen/Qwen3-Embedding-0.6B", "mid_block_propagation")["live_jacobian"]
    q3_sf_full = _span("Qwen/Qwen3-Embedding-0.6B", "full_depth_propagation")
    q3_sf = q3_sf_full["live_jacobian"]
    q3_sf_ctrl = q3_sf_full["hermitian_control"]

    lin_odd = m3["exact_linear_verification"]
    lin_disc_diff_pct = (
        100.0
        * abs(lin_odd["cycle_work"]["work_forward"] - lin_odd["cycle_work"]["analytic_linear_work"])
        / abs(lin_odd["cycle_work"]["analytic_linear_work"])
    )
    odd_dg = m3["live_model_cycles_and_symplectic"]["distilgpt2"]
    odd_g2 = m3["live_model_cycles_and_symplectic"]["gpt2"]
    odd_q3 = m3["live_model_cycles_and_symplectic"]["Qwen/Qwen3-Embedding-0.6B"]

    max_sym_ctrl = max(
        abs(odd_dg["live_closed_loop"]["symmetric_control_work"]),
        abs(odd_g2["live_closed_loop"]["symmetric_control_work"]),
        abs(odd_q3["live_closed_loop"]["symmetric_control_work"]),
    )
    max_anti_err = max(
        odd_dg["live_closed_loop"]["orientation_antisymmetry_error"],
        odd_g2["live_closed_loop"]["orientation_antisymmetry_error"],
        odd_q3["live_closed_loop"]["orientation_antisymmetry_error"],
    )

    pow2_p95_vals = [
        odd_dg["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"],
        odd_g2["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"],
        odd_q3["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"],
    ]
    pow2_mm_vals = [
        odd_dg["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"],
        odd_g2["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"],
        odd_q3["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"],
    ]
    pow2_fwd_max = max(
        odd_dg["symplectic_preconditioning"]["pow2_bit_exact"]["max_abs_forward_diff"],
        odd_g2["symplectic_preconditioning"]["pow2_bit_exact"]["max_abs_forward_diff"],
        odd_q3["symplectic_preconditioning"]["pow2_bit_exact"]["max_abs_forward_diff"],
    )
    pow2_dual_max = max(
        odd_dg["symplectic_preconditioning"]["pow2_bit_exact"]["max_dual_pairing_rel_error"],
        odd_g2["symplectic_preconditioning"]["pow2_bit_exact"]["max_dual_pairing_rel_error"],
        odd_q3["symplectic_preconditioning"]["pow2_bit_exact"]["max_dual_pairing_rel_error"],
    )
    cont_p95_vals = [
        odd_dg["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"],
        odd_g2["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"],
        odd_q3["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"],
    ]
    cont_mm_vals = [
        odd_dg["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"],
        odd_g2["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"],
        odd_q3["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"],
    ]
    cont_fwd_max = max(
        odd_dg["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"],
        odd_g2["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"],
        odd_q3["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"],
    )

    tc_ver = lv["toolchain"].split(":v")[-1] if ":v" in lv["toolchain"] else lv["toolchain"]

    macros: list[tuple[str, str]] = [
        ("PaperID", "deixiv:2026.0011"),
        ("LeanToolchain", f"Lean {tc_ver}"),
        ("LeanPublicCount", str(lv["public_theorem_count"])),
        ("LeanPrivateCount", str(lv["private_helper_count"])),
        ("LeanSorryCount", str(lv["sorry_count"])),
        ("LeanAxiomCount", str(lv["custom_axiom_count"])),
        ("LeanZeroAxCount", str(len(lv["zero_axiom_theorems"]))),
        ("LeanPropextOnlyCount", str(len(lv["propext_only_theorems"]))),
        ("LeanStdCoreCount", str(lv["standard_core_only_count"])),
        ("LeanHashShort", lv["sha256"][:16]),
        ("LeanAxiomAuditShort", lv["captured_axioms_audit_sha256"][:16]),
        ("TrackGCanonShort", sh["track_g_receipt_canonical_sha256"][:16]),
        ("TrackGFileShort", sh["track_g_receipt_file_sha256"][:16]),
        ("WeightModelsN", str(sc["weight_audited_models"])),
        ("LiveModelsN", str(sc["live_audited_models"])),
        ("TotalWeightMatrices", str(sc["total_2d_weight_matrices"])),
        ("SubspaceDim", str(sc["nhse_subspace_dim"])),
        ("OddCycleSteps", str(sc["odd_cycle_steps"])),
        # Module 1: Qwen3.5-0.8B hybrid architecture & block stats
        ("QHybridLayers", str(sc["qwen35_total_layers"])),
        ("QHybridLinLayers", str(sc["qwen35_linear_attn_layers"])),
        ("QHybridFullLayers", str(sc["qwen35_full_attn_layers"])),
        ("QHybridMatrices", str(sc["qwen35_2d_weight_matrices"])),
        ("QLinCount", str(q35_lin["matrix_count"])),
        ("QFullCount", str(q35_full["matrix_count"])),
        ("QMlpCount", str(q35_mlp["matrix_count"])),
        ("QLinEta", fmt_fixed(q35_lin["mean_spectral_order_eta"], 4)),
        ("QLinH", fmt_fixed(q35_lin["mean_spectral_entropy_norm"], 4)),
        ("QLinMP", fmt_fixed(q35_lin["mean_mp_bulk_excess"], 4)),
        ("QLinLind", fmt_fixed(q35_lin["mean_lindemann_ratio"], 4)),
        ("QLinLC", str(q35_lin["phase_counts"]["liquid_crystal"])),
        ("QLinAG", str(q35_lin["phase_counts"]["amorphous_glass"])),
        ("QFullEta", fmt_fixed(q35_full["mean_spectral_order_eta"], 4)),
        ("QFullH", fmt_fixed(q35_full["mean_spectral_entropy_norm"], 4)),
        ("QFullMP", fmt_fixed(q35_full["mean_mp_bulk_excess"], 4)),
        ("QFullLind", fmt_fixed(q35_full["mean_lindemann_ratio"], 4)),
        ("QFullLC", str(q35_full["phase_counts"]["liquid_crystal"])),
        ("QMlpEta", fmt_fixed(q35_mlp["mean_spectral_order_eta"], 4)),
        ("QMlpH", fmt_fixed(q35_mlp["mean_spectral_entropy_norm"], 4)),
        ("QMlpMP", fmt_fixed(q35_mlp["mean_mp_bulk_excess"], 4)),
        ("QMlpLind", fmt_fixed(q35_mlp["mean_lindemann_ratio"], 4)),
        ("QMlpLC", str(q35_mlp["phase_counts"]["liquid_crystal"])),
        ("QMlpAG", str(q35_mlp["phase_counts"]["amorphous_glass"])),
        ("QCmpLFDeltaH", fmt_signed(q35_cmp_lf["spectral_entropy_norm"]["diff_a_minus_b"], 4)),
        ("QCmpLFPH", fmt_fixed(q35_cmp_lf["spectral_entropy_norm"]["permutation_p_value"], 3)),
        ("QCmpLFDeltaMP", fmt_signed(q35_cmp_lf["mp_bulk_excess"]["diff_a_minus_b"], 4)),
        ("QCmpLFPMP", fmt_fixed(q35_cmp_lf["mp_bulk_excess"]["permutation_p_value"], 3)),
        ("QCmpLFDeltaEta", fmt_signed(q35_cmp_lf["spectral_order_eta"]["diff_a_minus_b"], 4)),
        ("QCmpLFPEta", fmt_fixed(q35_cmp_lf["spectral_order_eta"]["permutation_p_value"], 3)),
        ("QCmpLMDeltaEta", fmt_signed(q35_cmp_lm["spectral_order_eta"]["diff_a_minus_b"], 4)),
        ("QCmpLMPEta", fmt_fixed(q35_cmp_lm["spectral_order_eta"]["permutation_p_value"], 3)),
        ("QCmpFMDeltaEta", fmt_signed(q35_cmp_fm["spectral_order_eta"]["diff_a_minus_b"], 4)),
        ("QCmpFMPEta", fmt_fixed(q35_cmp_fm["spectral_order_eta"]["permutation_p_value"], 3)),
        # 5-model overall weight stats
        ("QHybridOvEta", fmt_fixed(q35["overall"]["mean_spectral_order_eta"], 4)),
        ("QHybridOvH", fmt_fixed(q35["overall"]["mean_spectral_entropy_norm"], 4)),
        ("QHybridOvMP", fmt_fixed(q35["overall"]["mean_mp_bulk_excess"], 4)),
        ("QHybridOvLind", fmt_fixed(q35["overall"]["mean_lindemann_ratio"], 4)),
        ("QHybridCryst", str(q35["overall"]["phase_counts"]["crystalline"])),
        ("QHybridLC", str(q35["overall"]["phase_counts"]["liquid_crystal"])),
        ("QHybridAG", str(q35["overall"]["phase_counts"]["amorphous_glass"])),
        ("SmolMatrices", str(smol["overall"]["matrix_count"])),
        ("SmolOvEta", fmt_fixed(smol["overall"]["mean_spectral_order_eta"], 4)),
        ("SmolOvH", fmt_fixed(smol["overall"]["mean_spectral_entropy_norm"], 4)),
        ("SmolOvMP", fmt_fixed(smol["overall"]["mean_mp_bulk_excess"], 4)),
        ("SmolOvLind", fmt_fixed(smol["overall"]["mean_lindemann_ratio"], 4)),
        ("SmolCryst", str(smol["overall"]["phase_counts"]["crystalline"])),
        ("SmolLC", str(smol["overall"]["phase_counts"]["liquid_crystal"])),
        ("SmolAG", str(smol["overall"]["phase_counts"]["amorphous_glass"])),
        ("SmolAttnEta", fmt_fixed(smol["by_block_family"]["full_attention"]["mean_spectral_order_eta"], 4)),
        ("SmolMlpEta", fmt_fixed(smol["by_block_family"]["mlp"]["mean_spectral_order_eta"], 4)),
        ("SmolCmpP", fmt_fixed(smol["block_comparisons"]["full_attention_vs_mlp"]["spectral_order_eta"]["permutation_p_value"], 3)),
        ("QEmbMatrices", str(q3e["overall"]["matrix_count"])),
        ("QEmbOvEta", fmt_fixed(q3e["overall"]["mean_spectral_order_eta"], 4)),
        ("QEmbOvH", fmt_fixed(q3e["overall"]["mean_spectral_entropy_norm"], 4)),
        ("QEmbOvMP", fmt_fixed(q3e["overall"]["mean_mp_bulk_excess"], 4)),
        ("QEmbOvLind", fmt_fixed(q3e["overall"]["mean_lindemann_ratio"], 4)),
        ("QEmbLC", str(q3e["overall"]["phase_counts"]["liquid_crystal"])),
        ("QEmbAG", str(q3e["overall"]["phase_counts"]["amorphous_glass"])),
        ("QEmbAttnEta", fmt_fixed(q3e["by_block_family"]["full_attention"]["mean_spectral_order_eta"], 4)),
        ("QEmbMlpEta", fmt_fixed(q3e["by_block_family"]["mlp"]["mean_spectral_order_eta"], 4)),
        ("QEmbCmpP", fmt_fixed(q3e["block_comparisons"]["full_attention_vs_mlp"]["spectral_order_eta"]["permutation_p_value"], 3)),
        ("GptMatrices", str(g2["overall"]["matrix_count"])),
        ("GptOvEta", fmt_fixed(g2["overall"]["mean_spectral_order_eta"], 4)),
        ("GptOvH", fmt_fixed(g2["overall"]["mean_spectral_entropy_norm"], 4)),
        ("GptOvMP", fmt_fixed(g2["overall"]["mean_mp_bulk_excess"], 4)),
        ("GptOvLind", fmt_fixed(g2["overall"]["mean_lindemann_ratio"], 4)),
        ("GptLC", str(g2["overall"]["phase_counts"]["liquid_crystal"])),
        ("DgptMatrices", str(dg2["overall"]["matrix_count"])),
        ("DgptOvEta", fmt_fixed(dg2["overall"]["mean_spectral_order_eta"], 4)),
        ("DgptOvH", fmt_fixed(dg2["overall"]["mean_spectral_entropy_norm"], 4)),
        ("DgptOvMP", fmt_fixed(dg2["overall"]["mean_mp_bulk_excess"], 4)),
        ("DgptOvLind", fmt_fixed(dg2["overall"]["mean_lindemann_ratio"], 4)),
        ("DgptLC", str(dg2["overall"]["phase_counts"]["liquid_crystal"])),
        # Module 1: Live Read-vs-Control angles (per-layer range AND model means) & correlations
        ("AllThetaMin", fmt_fixed(min(all_layer_thetas), 2)),
        ("AllThetaMax", fmt_fixed(max(all_layer_thetas), 2)),
        ("DgptProbeN", str(rc_dg2["probed_layer_count"])),
        ("DgptThetaMean", fmt_fixed(rc_dg2["mean_read_control_angle_deg"], 2)),
        ("DgptThetaMin", fmt_fixed(rc_dg2["min_read_control_angle_deg"], 2)),
        ("DgptThetaMax", fmt_fixed(rc_dg2["max_read_control_angle_deg"], 2)),
        ("DgptEtaThetaRho", fmt_signed(rc_dg2["correlations"]["eta_vs_read_control_angle"]["spearman_rho"], 3)),
        ("DgptEtaThetaP", fmt_fixed(rc_dg2["correlations"]["eta_vs_read_control_angle"]["spearman_perm_p"], 3)),
        ("DgptEtaDriftRho", fmt_signed(rc_dg2["correlations"]["eta_vs_off_target_drift"]["spearman_rho"], 3)),
        ("DgptEtaDriftP", fmt_fixed(rc_dg2["correlations"]["eta_vs_off_target_drift"]["spearman_perm_p"], 3)),
        ("DgptEtaCollRho", fmt_signed(rc_dg2["correlations"]["eta_vs_collateral_ratio"]["spearman_rho"], 3)),
        ("DgptEtaCollP", fmt_fixed(rc_dg2["correlations"]["eta_vs_collateral_ratio"]["spearman_perm_p"], 3)),
        ("GptProbeN", str(rc_g2["probed_layer_count"])),
        ("GptThetaMean", fmt_fixed(rc_g2["mean_read_control_angle_deg"], 2)),
        ("GptThetaMin", fmt_fixed(rc_g2["min_read_control_angle_deg"], 2)),
        ("GptThetaMax", fmt_fixed(rc_g2["max_read_control_angle_deg"], 2)),
        ("GptEtaThetaRho", fmt_signed(rc_g2["correlations"]["eta_vs_read_control_angle"]["spearman_rho"], 3)),
        ("GptEtaThetaP", fmt_fixed(rc_g2["correlations"]["eta_vs_read_control_angle"]["spearman_perm_p"], 3)),
        ("GptEtaDriftRho", fmt_signed(rc_g2["correlations"]["eta_vs_off_target_drift"]["spearman_rho"], 3)),
        ("GptEtaDriftP", fmt_fixed(rc_g2["correlations"]["eta_vs_off_target_drift"]["spearman_perm_p"], 3)),
        ("GptEtaCollRho", fmt_signed(rc_g2["correlations"]["eta_vs_collateral_ratio"]["spearman_rho"], 3)),
        ("GptEtaCollP", fmt_fixed(rc_g2["correlations"]["eta_vs_collateral_ratio"]["spearman_perm_p"], 3)),
        ("QEmbProbeN", str(rc_q3e["probed_layer_count"])),
        ("QEmbThetaMean", fmt_fixed(rc_q3e["mean_read_control_angle_deg"], 2)),
        ("QEmbThetaMin", fmt_fixed(rc_q3e["min_read_control_angle_deg"], 2)),
        ("QEmbThetaMax", fmt_fixed(rc_q3e["max_read_control_angle_deg"], 2)),
        ("QEmbEtaThetaRho", fmt_signed(rc_q3e["correlations"]["eta_vs_read_control_angle"]["spearman_rho"], 3)),
        ("QEmbEtaThetaP", fmt_fixed(rc_q3e["correlations"]["eta_vs_read_control_angle"]["spearman_perm_p"], 3)),
        ("QEmbEtaDriftRho", fmt_signed(rc_q3e["correlations"]["eta_vs_off_target_drift"]["spearman_rho"], 3)),
        ("QEmbEtaDriftP", fmt_fixed(rc_q3e["correlations"]["eta_vs_off_target_drift"]["spearman_perm_p"], 3)),
        ("QEmbEtaCollRho", fmt_signed(rc_q3e["correlations"]["eta_vs_collateral_ratio"]["spearman_rho"], 3)),
        ("QEmbEtaCollP", fmt_fixed(rc_q3e["correlations"]["eta_vs_collateral_ratio"]["spearman_perm_p"], 3)),
        # Module 2: Hatano-Nelson Toeplitz sweep
        ("HNRhoMin", fmt_fixed(hn4["non_normal"]["spectral_radius"], 4)),
        ("HNRhoMax", fmt_fixed(hn20["non_normal"]["spectral_radius"], 4)),
        ("HNFourPeak", fmt_fixed(hn4["non_normal"]["transient_peak_norm"], 2)),
        ("HNFourStep", str(hn4["non_normal"]["transient_peak_step"])),
        ("HNFourKreiss", fmt_fixed(hn4["non_normal"]["kreiss_unit_lower_bound"], 2)),
        ("HNFourPet", fmt_sci(hn4["non_normal"]["max_petermann_factor"], 2)),
        ("HNFourCond", fmt_fixed(hn4["non_normal"]["eigenvector_cond_numerical"], 1)),
        ("HNEightRho", fmt_fixed(hn8["non_normal"]["spectral_radius"], 4)),
        ("HNEightPeak", fmt_fixed(hn8["non_normal"]["transient_peak_norm"], 1)),
        ("HNEightStep", str(hn8["non_normal"]["transient_peak_step"])),
        ("HNEightKreiss", fmt_fixed(hn8["non_normal"]["kreiss_unit_lower_bound"], 1)),
        ("HNEightPet", fmt_sci(hn8["non_normal"]["max_petermann_factor"], 2)),
        ("HNEightCond", fmt_sci(hn8["non_normal"]["eigenvector_cond_numerical"], 2)),
        ("HNTwelveRho", fmt_fixed(hn12["non_normal"]["spectral_radius"], 4)),
        ("HNTwelvePeak", fmt_sci(hn12["non_normal"]["transient_peak_norm"], 2)),
        ("HNTwelveStep", str(hn12["non_normal"]["transient_peak_step"])),
        ("HNTwelveKreiss", fmt_sci(hn12["non_normal"]["kreiss_unit_lower_bound"], 2)),
        ("HNTwelvePet", fmt_sci(hn12["non_normal"]["max_petermann_factor"], 2)),
        ("HNTwelveCond", fmt_sci(hn12["non_normal"]["eigenvector_cond_numerical"], 2)),
        ("HNSixteenRho", fmt_fixed(hn16["non_normal"]["spectral_radius"], 4)),
        ("HNSixteenPeak", fmt_sci(hn16["non_normal"]["transient_peak_norm"], 2)),
        ("HNSixteenStep", str(hn16["non_normal"]["transient_peak_step"])),
        ("HNSixteenKreiss", fmt_sci(hn16["non_normal"]["kreiss_unit_lower_bound"], 2)),
        ("HNSixteenPet", fmt_sci(hn16["non_normal"]["max_petermann_factor"], 2)),
        ("HNSixteenCond", fmt_sci(hn16["non_normal"]["eigenvector_cond_numerical"], 2)),
        ("HNTwentyPeak", fmt_sci(hn20["non_normal"]["transient_peak_norm"], 4)),
        ("HNTwentyPeakShort", fmt_sci(hn20["non_normal"]["transient_peak_norm"], 2)),
        ("HNTwentyStep", str(hn20["non_normal"]["transient_peak_step"])),
        ("HNTwentyKreiss", fmt_sci(hn20["non_normal"]["kreiss_unit_lower_bound"], 4)),
        ("HNTwentyKreissShort", fmt_sci(hn20["non_normal"]["kreiss_unit_lower_bound"], 2)),
        ("HNTwentyPet", fmt_sci(hn20["non_normal"]["max_petermann_factor"], 4)),
        ("HNTwentyPetShort", fmt_sci(hn20["non_normal"]["max_petermann_factor"], 2)),
        ("HNTwentyCond", fmt_sci(hn20["non_normal"]["eigenvector_cond_numerical"], 3)),
        ("HNTwentySimCond", fmt_sci(hn20["analytic_similarity_cond"], 3)),
        ("HNTwentyOpNorm", fmt_fixed(hn20["non_normal"]["operator_norm"], 4)),
        ("HNTwentySingleGain", fmt_fixed(hn20["non_normal"]["single_step_amplification_ratio"], 3)),
        ("HNTwentyPseudoOne", fmt_fixed(hn20["non_normal"]["pseudospectral_radius_eps_1e_1"], 4)),
        ("HNMaxCtrlHenrici", fmt_sci(max_ctrl_henrici, 2)),
        # Module 2: Live model Jacobians (all 9 spans: single, mid, full)
        ("DgOneRho", fmt_fixed(dg_s1["spectral_radius"], 3)),
        ("DgOneOp", fmt_fixed(dg_s1["operator_norm"], 3)),
        ("DgOneComm", fmt_fixed(dg_s1["commutator_index"], 4)),
        ("DgOneGain", fmt_fixed(dg_s1["single_step_amplification_ratio"], 3)),
        ("DgOneIter", fmt_fixed(dg_s1["normalized_transient_peak"], 3)),
        ("DgOnePet", fmt_fixed(dg_s1["max_petermann_factor"], 2)),
        ("DgMidRho", fmt_fixed(dg_sm["spectral_radius"], 3)),
        ("DgMidOp", fmt_fixed(dg_sm["operator_norm"], 3)),
        ("DgMidComm", fmt_fixed(dg_sm["commutator_index"], 4)),
        ("DgMidGain", fmt_fixed(dg_sm["single_step_amplification_ratio"], 3)),
        ("DgMidIter", fmt_fixed(dg_sm["normalized_transient_peak"], 3)),
        ("DgMidPet", fmt_fixed(dg_sm["max_petermann_factor"], 2)),
        ("DgFullRho", fmt_fixed(dg_sf["spectral_radius"], 3)),
        ("DgFullOp", fmt_fixed(dg_sf["operator_norm"], 3)),
        ("DgFullComm", fmt_fixed(dg_sf["commutator_index"], 4)),
        ("DgFullGain", fmt_fixed(dg_sf["single_step_amplification_ratio"], 3)),
        ("DgFullIter", fmt_fixed(dg_sf["normalized_transient_peak"], 3)),
        ("DgFullPet", fmt_fixed(dg_sf["max_petermann_factor"], 2)),
        ("GptOneRho", fmt_fixed(g2_s1["spectral_radius"], 3)),
        ("GptOneOp", fmt_fixed(g2_s1["operator_norm"], 3)),
        ("GptOneComm", fmt_fixed(g2_s1["commutator_index"], 4)),
        ("GptOneGain", fmt_fixed(g2_s1["single_step_amplification_ratio"], 3)),
        ("GptOneIter", fmt_fixed(g2_s1["normalized_transient_peak"], 3)),
        ("GptOnePet", fmt_fixed(g2_s1["max_petermann_factor"], 2)),
        ("GptMidRho", fmt_fixed(g2_sm["spectral_radius"], 3)),
        ("GptMidOp", fmt_fixed(g2_sm["operator_norm"], 3)),
        ("GptMidComm", fmt_fixed(g2_sm["commutator_index"], 4)),
        ("GptMidGain", fmt_fixed(g2_sm["single_step_amplification_ratio"], 3)),
        ("GptMidIter", fmt_fixed(g2_sm["normalized_transient_peak"], 3)),
        ("GptMidPet", fmt_fixed(g2_sm["max_petermann_factor"], 2)),
        ("GptFullRho", fmt_fixed(g2_sf["spectral_radius"], 3)),
        ("GptFullOp", fmt_fixed(g2_sf["operator_norm"], 3)),
        ("GptFullComm", fmt_fixed(g2_sf["commutator_index"], 4)),
        ("GptFullGain", fmt_fixed(g2_sf["single_step_amplification_ratio"], 3)),
        ("GptFullIter", fmt_fixed(g2_sf["normalized_transient_peak"], 3)),
        ("GptFullPet", fmt_fixed(g2_sf["max_petermann_factor"], 2)),
        ("QEmbOneRho", fmt_fixed(q3_s1["spectral_radius"], 3)),
        ("QEmbOneOp", fmt_fixed(q3_s1["operator_norm"], 3)),
        ("QEmbOneComm", fmt_fixed(q3_s1["commutator_index"], 4)),
        ("QEmbOneGain", fmt_fixed(q3_s1["single_step_amplification_ratio"], 3)),
        ("QEmbOneIter", fmt_fixed(q3_s1["normalized_transient_peak"], 3)),
        ("QEmbOnePet", fmt_fixed(q3_s1["max_petermann_factor"], 2)),
        ("QEmbMidRho", fmt_fixed(q3_sm["spectral_radius"], 3)),
        ("QEmbMidOp", fmt_fixed(q3_sm["operator_norm"], 3)),
        ("QEmbMidComm", fmt_fixed(q3_sm["commutator_index"], 4)),
        ("QEmbMidGain", fmt_fixed(q3_sm["single_step_amplification_ratio"], 3)),
        ("QEmbMidIter", fmt_fixed(q3_sm["normalized_transient_peak"], 3)),
        ("QEmbMidPet", fmt_fixed(q3_sm["max_petermann_factor"], 2)),
        ("QEmbFullRho", fmt_fixed(q3_sf["spectral_radius"], 3)),
        ("QEmbFullOp", fmt_fixed(q3_sf["operator_norm"], 3)),
        ("QEmbFullComm", fmt_fixed(q3_sf["commutator_index"], 4)),
        ("QEmbFullGain", fmt_fixed(q3_sf["single_step_amplification_ratio"], 2)),
        ("QEmbFullGainThree", fmt_fixed(q3_sf["single_step_amplification_ratio"], 3)),
        ("QEmbFullIter", fmt_fixed(q3_sf["normalized_transient_peak"], 3)),
        ("QEmbFullRawPeak", fmt_sci(q3_sf["transient_peak_norm"], 2)),
        ("QEmbFullCtrlRawPeak", fmt_sci(q3_sf_ctrl["transient_peak_norm"], 2)),
        ("QEmbFullPet", fmt_fixed(q3_sf["max_petermann_factor"], 2)),
        ("QEmbFullHenrici", fmt_fixed(q3_sf["henrici_departure_norm"], 4)),
        ("QEmbFullKreissN", fmt_fixed(q3_sf["kreiss_normalized_lower_bound"], 3)),
        ("QEmbFullGridStep", fmt_fixed((q3_sf["operator_norm"] + 0.1 - q3_sf["spectral_radius"]) / 39.0, 2)),
        # Module 3: Odd elasticity linear benchmark + live cycles
        ("LinOddFwd", fmt_fixed(lin_odd["cycle_work"]["work_forward"], 6)),
        ("LinOddDisc", fmt_fixed(lin_odd["cycle_work"]["discrete_linear_work"], 6)),
        ("LinOddAnalytic", fmt_fixed(lin_odd["cycle_work"]["analytic_linear_work"], 6)),
        ("LinOddDiscGapPct", fmt_fixed(lin_disc_diff_pct, 3)),
        ("LinOddAntiErr", fmt_sci(lin_odd["cycle_work"]["orientation_antisymmetry_error"], 2)),
        ("LinOddSymCtrl", fmt_sci(lin_odd["cycle_work"]["symmetric_control_work"], 2)),
        ("LiveMaxSymCtrl", fmt_sci_ceil(max_sym_ctrl, 2)),
        ("LiveMaxAntiErrCeil", fmt_sci_ceil(max_anti_err, 2)),
        ("DgOddSpan", f"0\\to {odd_dg['end_layer']}"),
        ("DgOddFracPct", fmt_fixed(100.0 * odd_dg["decomposition"]["odd_energy_fraction"], 2)),
        ("DgOddRadius", fmt_fixed(odd_dg["live_closed_loop"]["radius"], 4)),
        ("DgOddFwd", fmt_fixed(odd_dg["live_closed_loop"]["work_forward"], 4)),
        ("DgOddRev", fmt_signed(odd_dg["live_closed_loop"]["work_reversed"], 4)),
        ("DgOddLinPred", fmt_fixed(odd_dg["live_closed_loop"]["analytic_linear_prediction"], 4)),
        ("DgOddDiscPred", fmt_fixed(odd_dg["live_closed_loop"]["discrete_linear_prediction"], 4)),
        ("DgOddMatchPct", fmt_fixed(100.0 * odd_dg["live_closed_loop"]["live_to_linear_ratio"], 1)),
        ("DgOddAntiErr", fmt_sci(odd_dg["live_closed_loop"]["orientation_antisymmetry_error"], 2)),
        ("DgOddSymCtrl", fmt_sci(odd_dg["live_closed_loop"]["symmetric_control_work"], 2)),
        ("GptOddSpan", f"0\\to {odd_g2['end_layer']}"),
        ("GptOddFracPct", fmt_fixed(100.0 * odd_g2["decomposition"]["odd_energy_fraction"], 2)),
        ("GptOddRadius", fmt_fixed(odd_g2["live_closed_loop"]["radius"], 4)),
        ("GptOddFwd", fmt_fixed(odd_g2["live_closed_loop"]["work_forward"], 4)),
        ("GptOddRev", fmt_signed(odd_g2["live_closed_loop"]["work_reversed"], 4)),
        ("GptOddLinPred", fmt_fixed(odd_g2["live_closed_loop"]["analytic_linear_prediction"], 4)),
        ("GptOddDiscPred", fmt_fixed(odd_g2["live_closed_loop"]["discrete_linear_prediction"], 4)),
        ("GptOddMatchPct", fmt_fixed(100.0 * odd_g2["live_closed_loop"]["live_to_linear_ratio"], 1)),
        ("GptOddAntiErr", fmt_sci(odd_g2["live_closed_loop"]["orientation_antisymmetry_error"], 2)),
        ("GptOddSymCtrl", fmt_sci(odd_g2["live_closed_loop"]["symmetric_control_work"], 2)),
        ("QEmbOddSpan", f"0\\to {odd_q3['end_layer']}"),
        ("QEmbOddFracPct", fmt_fixed(100.0 * odd_q3["decomposition"]["odd_energy_fraction"], 2)),
        ("QEmbOddRadius", fmt_fixed(odd_q3["live_closed_loop"]["radius"], 4)),
        ("QEmbOddFwd", fmt_fixed(odd_q3["live_closed_loop"]["work_forward"], 4)),
        ("QEmbOddRev", fmt_signed(odd_q3["live_closed_loop"]["work_reversed"], 4)),
        ("QEmbOddLinPred", fmt_fixed(odd_q3["live_closed_loop"]["analytic_linear_prediction"], 4)),
        ("QEmbOddDiscPred", fmt_fixed(odd_q3["live_closed_loop"]["discrete_linear_prediction"], 4)),
        ("QEmbOddMatchPct", fmt_fixed(100.0 * odd_q3["live_closed_loop"]["live_to_linear_ratio"], 1)),
        ("QEmbOddAntiErr", fmt_sci(odd_q3["live_closed_loop"]["orientation_antisymmetry_error"], 2)),
        ("QEmbOddSymCtrl", fmt_sci(odd_q3["live_closed_loop"]["symmetric_control_work"], 2)),
        # Module 3: Symplectic adjoint scale-preconditioning
        ("SympPowFwdMax", fmt_fixed(pow2_fwd_max, 1)),
        ("SympPowDualMax", fmt_fixed(pow2_dual_max, 1)),
        ("SympPowMinP", fmt_fixed(min(pow2_p95_vals), 2)),
        ("SympPowMaxP", fmt_fixed(max(pow2_p95_vals), 2)),
        ("SympPowMinMM", fmt_fixed(min(pow2_mm_vals), 2)),
        ("SympPowMaxMM", fmt_fixed(max(pow2_mm_vals), 2)),
        ("SympContMinP", fmt_fixed(min(cont_p95_vals), 2)),
        ("SympContMaxP", fmt_fixed(max(cont_p95_vals), 2)),
        ("SympContMinMM", fmt_fixed(min(cont_mm_vals), 2)),
        ("SympContMaxMM", fmt_fixed(max(cont_mm_vals), 2)),
        ("SympContMaxFwd", fmt_sci(cont_fwd_max, 2)),
        ("DgPowP", fmt_fixed(odd_dg["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"], 2)),
        ("DgPowMM", fmt_fixed(odd_dg["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"], 2)),
        ("DgContP", fmt_fixed(odd_dg["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"], 2)),
        ("DgContMM", fmt_fixed(odd_dg["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"], 2)),
        ("DgContFwd", fmt_sci(odd_dg["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"], 2)),
        ("DgContPairErr", fmt_sci(odd_dg["symplectic_preconditioning"]["continuous_exact"]["max_dual_pairing_rel_error"], 2)),
        ("GptPowP", fmt_fixed(odd_g2["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"], 2)),
        ("GptPowMM", fmt_fixed(odd_g2["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"], 2)),
        ("GptContP", fmt_fixed(odd_g2["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"], 2)),
        ("GptContMM", fmt_fixed(odd_g2["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"], 2)),
        ("GptContFwd", fmt_sci(odd_g2["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"], 2)),
        ("GptContPairErr", fmt_sci(odd_g2["symplectic_preconditioning"]["continuous_exact"]["max_dual_pairing_rel_error"], 2)),
        ("QEmbPowP", fmt_fixed(odd_q3["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"], 2)),
        ("QEmbPowMM", fmt_fixed(odd_q3["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"], 2)),
        ("QEmbContP", fmt_fixed(odd_q3["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"], 2)),
        ("QEmbContMM", fmt_fixed(odd_q3["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"], 2)),
        ("QEmbContFwd", fmt_sci(odd_q3["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"], 2)),
        ("QEmbContPairErr", fmt_sci(odd_q3["symplectic_preconditioning"]["continuous_exact"]["max_dual_pairing_rel_error"], 2)),
    ]

    lines = ["% Auto-generated from code/data/receipts.json by code/generate_artifacts.py"]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "text.color": INK_BLACK,
        "axes.labelcolor": INK_BLACK,
        "axes.edgecolor": INK_BLACK,
        "xtick.color": INK_BLACK,
        "ytick.color": INK_BLACK,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_dual(fig: plt.Figure, idx: int) -> None:
    pdf_path = ROOT / "paper" / "figures" / f"fig{idx}.pdf"
    png_path = ROOT / "deixiv" / f"fig{idx}.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None})
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06, metadata={"Software": "matplotlib"})
    plt.close(fig)


def make_fig1(receipts: dict[str, Any]) -> None:
    """Fig 1: Qwen3.5-0.8B block-family phases (a) and live layerwise phase-to-collateral variation (b)."""
    m1 = receipts["module1_matter_phases"]
    q35 = m1["weight_phase_audits"]["Qwen/Qwen3.5-0.8B"]
    fams = q35["by_block_family"]
    cmp_lf = q35["block_comparisons"]["linear_vs_full_attention"]
    cmp_lm = q35["block_comparisons"]["linear_attention_vs_mlp"]
    n_tot = int(q35["overall"]["matrix_count"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"wspace": 0.28})

    metrics = [
        ("Spectral order\n$\\eta_{\\mathrm{spec}}$", "mean_spectral_order_eta"),
        ("Spectral entropy\n$H_{\\mathrm{spec}}$", "mean_spectral_entropy_norm"),
        ("MP bulk escape\n$\\Delta L_{\\mathrm{therm}}$", "mean_mp_bulk_excess"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    lin_vals = [fams["linear_attention"][k] for _, k in metrics]
    full_vals = [fams["full_attention"][k] for _, k in metrics]
    mlp_vals = [fams["mlp"][k] for _, k in metrics]

    b1 = ax1.bar(x - w, lin_vals, width=w, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.7,
                 label=f"GDN linear attn (n={fams['linear_attention']['matrix_count']})")
    b2 = ax1.bar(x, full_vals, width=w, color=OI_GREEN, edgecolor=INK_BLACK, linewidth=0.7,
                 label=f"Full attn (n={fams['full_attention']['matrix_count']})")
    b3 = ax1.bar(x + w, mlp_vals, width=w, color=OI_VERMILION, edgecolor=INK_BLACK, linewidth=0.7,
                 label=f"MLP blocks (n={fams['mlp']['matrix_count']})")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.022, f"{h:.2f}", ha="center", va="baseline", fontsize=7.8, color=INK_BLACK)

    ax1.annotate(
        f"p = {cmp_lm['spectral_order_eta']['permutation_p_value']:.3f}\nvs MLP",
        xy=(0.25, 0.54), xytext=(0.25, 0.80),
        fontsize=7.8, ha="center", color=INK_BLACK,
        arrowprops={"arrowstyle": "->", "color": INK_BLACK, "lw": 0.7},
    )
    ax1.text(0.86, 1.09, f"GDN vs Full:\np = {cmp_lf['spectral_entropy_norm']['permutation_p_value']:.3f}", ha="center", va="center", fontsize=7.6, color=OI_BLUE)
    ax1.text(1.88, 0.62, f"GDN vs Full:\np = {cmp_lf['mp_bulk_excess']['permutation_p_value']:.3f}", ha="center", va="center", fontsize=7.6, color=OI_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylim(0.0, 1.32)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax1.set_ylabel("Observable value")
    ax1.set_title(f"(a) Qwen3.5-0.8B hybrid weight phases ({n_tot} matrices)", loc="left", pad=8)
    ax1.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.50, 1.01), fontsize=7.6, columnspacing=1.0)

    live = m1["live_read_control_correlations"]
    series = [
        ("distilgpt2", "distilgpt2", OI_VERMILION, "o"),
        ("gpt2", "gpt2", OI_BLUE, "s"),
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Emb-0.6B", OI_GREEN, "^"),
    ]
    for mid, lbl, col, mk in series:
        layers = live[mid]["layers"]
        n_l = int(live[mid]["probed_layer_count"])
        xs = np.array([r["mean_spectral_order_eta"] for r in layers], dtype=np.float64)
        ys = np.array([r["collateral_ratio"] for r in layers], dtype=np.float64)
        corr = live[mid]["correlations"]["eta_vs_collateral_ratio"]
        rho = corr["spearman_rho"]
        pval = corr["spearman_perm_p"]
        ax2.scatter(xs, ys, color=col, marker=mk, s=42, edgecolor=INK_BLACK, linewidth=0.6, zorder=4,
                    label=f"{lbl} (n={n_l}): $\\rho$={rho:+.3f}, p={pval:.3f}")
        slope, intercept = np.polyfit(xs, ys, 1)
        xg = np.linspace(float(np.min(xs)), float(np.max(xs)), 50)
        ax2.plot(xg, slope * xg + intercept, color=col, linewidth=1.4, linestyle="-", alpha=0.85, zorder=3)

    ax2.set_xlim(0.45, 0.78)
    ax2.set_xticks([0.45, 0.55, 0.65, 0.75])
    ax2.set_ylim(0.0, 0.064)
    ax2.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax2.set_xlabel("Layer mean spectral order $\\eta_{\\mathrm{spec}}$")
    ax2.set_ylabel("Surgical edit collateral ratio")
    ax2.set_title("(b) Phase-to-collateral correlation varies by checkpoint", loc="left", pad=8)
    ax2.grid(True, linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#BBBBBB", framealpha=0.96, loc="upper right", fontsize=7.6)

    save_dual(fig, 1)


def make_fig2(receipts: dict[str, Any]) -> None:
    """Fig 2: Hatano-Nelson NHSE explosion (a) and live projected-Jacobian non-normality growth (b)."""
    m2 = receipts["module2_nhse_pseudospectrum"]
    sweep = m2["toeplitz_depth_sweep"]["sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"wspace": 0.30})

    depths = [r["depth"] for r in sweep]
    rhos = [r["non_normal"]["spectral_radius"] for r in sweep]
    peaks = [r["non_normal"]["transient_peak_norm"] for r in sweep]
    kreiss = [r["non_normal"]["kreiss_unit_lower_bound"] for r in sweep]
    conds = [r["non_normal"]["eigenvector_cond_numerical"] for r in sweep]
    pets = [r["non_normal"]["max_petermann_factor"] for r in sweep]
    ctrl_peaks = [r["hermitian_control"]["transient_peak_norm"] for r in sweep]

    ax1.semilogy(depths, pets, color=OI_PURPLE, marker="D", markersize=5.0, linewidth=1.6)
    ax1.semilogy(depths, conds, color=OI_BLUE, marker="s", markersize=5.0, linewidth=1.6)
    ax1.semilogy(depths, peaks, color=OI_VERMILION, marker="o", markersize=5.2, linewidth=1.8)
    ax1.semilogy(depths, kreiss, color=OI_AMBER, marker="^", markersize=5.0, linewidth=1.5, linestyle="--")
    ax1.semilogy(depths, rhos, color=INK_BLACK, marker="v", markersize=4.8, linewidth=1.4)
    ax1.semilogy(depths, ctrl_peaks, color=OI_GREEN, linestyle=":", linewidth=1.4)

    # All direct labels computed strictly from plotted receipt endpoints.
    ax1.text(20.5, pets[-1] * 0.45, f"Petermann $K_j$\n(${fmt_sci_mpl(pets[-1], 2)}$)", fontsize=7.8, color=OI_PURPLE, va="center")
    ax1.text(20.5, conds[-1] * 1.4, f"$\\kappa(V)$\n(${fmt_sci_mpl(conds[-1], 2)}$)", fontsize=7.8, color=OI_BLUE, va="center")
    ax1.text(20.5, 2.2e11, f"Transient peak\n(${fmt_sci_mpl(peaks[-1], 2)}$)", fontsize=7.8, color=OI_VERMILION, va="center")
    ax1.text(20.5, 4.5e6, f"Kreiss LB\n(${fmt_sci_mpl(kreiss[-1], 2)}$)", fontsize=7.8, color="#A87000", va="center")
    ax1.text(20.5, 22.0, "$\\rho(A) < 1$ &\nHermitian ctrl", fontsize=7.6, color=INK_BLACK, va="center",
             bbox={"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})

    ax1.axhline(1.0, color=INK_GRAY, linestyle="--", linewidth=0.8)
    ax1.set_xlim(3.2, 26.8)
    ax1.set_xticks(depths)
    ax1.set_ylim(0.25, 1e38)
    ax1.set_yticks([1e0, 1e6, 1e12, 1e18, 1e24, 1e30, 1e36])
    ax1.set_xlabel("Chain sites $N$")
    ax1.set_ylabel("Amplification / conditioning (log scale)")
    ax1.set_title("(a) Open-boundary Hatano-Nelson NHSE ($\\rho < 1$)", loc="left", pad=8)
    ax1.grid(True, which="major", linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    live_jacs = m2["live_model_jacobians"]
    sub_d = int(live_jacs["distilgpt2"]["subspace_dim"])
    models_spec = [
        ("distilgpt2", "distilgpt2 (6L)", OI_VERMILION, "o"),
        ("gpt2", "gpt2 (12L)", OI_BLUE, "s"),
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Emb-0.6B (28L)", OI_GREEN, "^"),
    ]
    x_pos = np.array([0, 1, 2])
    ax2_r = ax2.twinx()

    for mid, lbl, col, mk in models_spec:
        spans = live_jacs[mid]["spans"]
        comms = [sp["live_jacobian"]["commutator_index"] for sp in spans]
        gains = [sp["live_jacobian"]["single_step_amplification_ratio"] for sp in spans]
        ax2.plot(x_pos, comms, color=col, marker=mk, markersize=5.8, linewidth=1.8, label=lbl)
        ax2_r.plot(x_pos, gains, color=col, marker=mk, markersize=4.5, linewidth=1.2, linestyle="--", alpha=0.85)

    # Annotate Hermitian baseline cleanly in open lower-right space and full-depth gain peak
    ax2_r.axhline(1.0, color=INK_GRAY, linestyle=":", linewidth=1.0)
    ax2_r.text(1.98, 1.08, "Hermitian control: gain = 1.00x, comm $\\approx$ 0", ha="right", fontsize=7.4, color=INK_GRAY)
    q_gain = live_jacs["Qwen/Qwen3-Embedding-0.6B"]["spans"][-1]["live_jacobian"]["single_step_amplification_ratio"]
    ax2_r.annotate(
        f"{q_gain:.2f}x single-pass\ngain (dashed)",
        xy=(2.0, q_gain), xytext=(1.15, 4.25),
        fontsize=7.8, color=OI_GREEN,
        arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 0.8},
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["Single step\n(0 -> 1)", "Mid depth\n(0 -> L/2)", "Full depth\n(0 -> L-1)"])
    ax2.set_ylim(0.0, 1.50)
    ax2.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    ax2.set_ylabel("Commutator index (solid lines)")
    ax2_r.set_ylim(0.8, 5.2)
    ax2_r.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    ax2_r.set_ylabel("Single-pass gain $\\|J_{\\mathrm{sub}}\\|_2/\\rho$ (dashed)", color=INK_GRAY)
    ax2_r.tick_params(axis="y", colors=INK_GRAY)
    ax2.set_title(f"(b) Live projected Jacobians (d={sub_d}): non-normality", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.0)

    save_dual(fig, 2)


def make_fig3(receipts: dict[str, Any]) -> None:
    """Fig 3: 5-model depth profiles of spectral order eta_spec (a) and live Petermann landscape (b)."""
    m1 = receipts["module1_matter_phases"]["weight_phase_audits"]
    m2 = receipts["module2_nhse_pseudospectrum"]["live_model_jacobians"]
    n_models = receipts["summary_counts"]["weight_audited_models"]
    n_weights = receipts["summary_counts"]["total_2d_weight_matrices"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"wspace": 0.28})

    model_styles = [
        ("Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B (24L hybrid)", OI_BLUE, "-", "o", 3.4),
        ("HuggingFaceTB/SmolLM2-360M", "SmolLM2-360M (32L)", OI_PURPLE, "-", None, 0.0),
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Emb-0.6B (28L)", OI_GREEN, "-", None, 0.0),
        ("gpt2", "gpt2 (12L)", OI_AMBER, "--", "s", 3.6),
        ("distilgpt2", "distilgpt2 (6L)", OI_VERMILION, ":", "^", 4.2),
    ]
    for mid, lbl, col, ls, mk, ms in model_styles:
        by_l = m1[mid]["by_layer"]
        idxs = sorted(int(k) for k in by_l.keys())
        max_l = max(idxs)
        xs = [i / float(max_l) for i in idxs]
        ys = [by_l[str(i)]["mean_spectral_order_eta"] for i in idxs]
        ax1.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=1.6, label=lbl)

    ax1.axhline(0.45, color=INK_GRAY, linestyle="--", linewidth=0.9)
    ax1.text(0.50, 0.434, "Order threshold ($\\eta = 0.45$; glass also requires $\\Delta L < 0.15$)", ha="center", va="top", fontsize=7.2, color=INK_GRAY)

    ax1.set_xlim(-0.02, 1.02)
    ax1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_ylim(0.40, 0.86)
    ax1.set_yticks([0.40, 0.50, 0.60, 0.70, 0.80])
    ax1.set_xlabel("Normalized layer depth $l / (L - 1)$")
    ax1.set_ylabel("Layer mean spectral order $\\eta_{\\mathrm{spec}}$")
    ax1.set_title(f"(a) Spectral order depth profiles ({n_models} models, {n_weights} weights)", loc="left", pad=8)
    ax1.grid(True, linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, loc="upper center", ncol=2, fontsize=7.0, columnspacing=0.8)

    live_specs = [
        ("distilgpt2", "distilgpt2", OI_VERMILION, "o"),
        ("gpt2", "gpt2", OI_BLUE, "s"),
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Emb-0.6B", OI_GREEN, "^"),
    ]
    n_spans = sum(len(m2[mid]["spans"]) for mid, _, _, _ in live_specs)
    ax2.scatter([0.0], [1.0], color=INK_BLACK, marker="X", s=70, zorder=5, label=f"Hermitian controls ({n_spans} spans: $\\approx$0, 1.0)")

    for mid, lbl, col, mk in live_specs:
        spans = m2[mid]["spans"]
        cs = [sp["live_jacobian"]["commutator_index"] for sp in spans]
        ps = [sp["live_jacobian"]["max_petermann_factor"] for sp in spans]
        asyms = [sp["live_jacobian"]["skin_localization_asymmetry"] for sp in spans]
        ax2.plot(cs, ps, color=col, linewidth=1.2, alpha=0.7, zorder=3)
        for idx, (c_val, p_val, a_val) in enumerate(zip(cs, ps, asyms)):
            sz = 36 + 220 * a_val
            ax2.scatter([c_val], [p_val], color=col, marker=mk, s=sz, edgecolor=INK_BLACK, linewidth=0.7, zorder=4,
                        label=(lbl if idx == 2 else None))
        end_lbl = f"0->{spans[-1]['end_layer']}"
        if mid == "distilgpt2":
            ax2.text(cs[-1] + 0.05, ps[-1] * 1.15, end_lbl, fontsize=7.8, color=col)
        elif mid == "gpt2":
            ax2.text(cs[-1] + 0.05, ps[-1] * 0.62, end_lbl, fontsize=7.8, color=col)
        else:
            ax2.text(cs[-1] - 0.14, ps[-1] * 1.42, end_lbl, fontsize=7.8, color=col)

    ax2.set_yscale("log")
    ax2.set_xlim(-0.08, 1.52)
    ax2.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    ax2.set_ylim(0.7, 250.0)
    ax2.set_yticks([1, 3, 10, 30, 100])
    ax2.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_xlabel("Non-normality commutator index $\\|[J, J^\\top]\\|_F / \\|J\\|_F^2$")
    ax2.set_ylabel("Max Petermann factor $K_j$ (log scale)")
    ax2.set_title("(b) Live non-normality vs. Petermann factor (size = PCA asym.)", loc="left", pad=8)
    ax2.grid(True, linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, loc="lower right", fontsize=7.5)

    save_dual(fig, 3)


def make_fig4(receipts: dict[str, Any]) -> None:
    """Fig 4: Live odd-elastic closed-loop work (a) and Symplectic Adjoint Preconditioning gains (b)."""
    m3 = receipts["module3_odd_elasticity"]["live_model_cycles_and_symplectic"]
    order = ["distilgpt2", "gpt2", "Qwen/Qwen3-Embedding-0.6B"]
    labels = [
        f"distilgpt2\n(0 -> {m3['distilgpt2']['end_layer']})",
        f"gpt2\n(0 -> {m3['gpt2']['end_layer']})",
        f"Qwen3-Emb-0.6B\n(0 -> {m3['Qwen/Qwen3-Embedding-0.6B']['end_layer']})",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"wspace": 0.28})

    x = np.arange(len(order))
    w = 0.24
    w_fwd = [m3[k]["live_closed_loop"]["work_forward"] for k in order]
    w_rev = [m3[k]["live_closed_loop"]["work_reversed"] for k in order]
    w_lin = [m3[k]["live_closed_loop"]["analytic_linear_prediction"] for k in order]
    match_pcts = [100.0 * m3[k]["live_closed_loop"]["live_to_linear_ratio"] for k in order]
    max_sym = max(abs(m3[k]["live_closed_loop"]["symmetric_control_work"]) for k in order)

    ax1.bar(x - w, w_fwd, width=w, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.7, label="Live forward $W_{\\mathrm{fwd}}$")
    ax1.bar(x, w_lin, width=w, color=OI_SKY, edgecolor=INK_BLACK, linewidth=0.7, hatch="///", label="Linear pred. $-2\\pi r^2(u^\\top\\Omega v)$")
    ax1.bar(x + w, w_rev, width=w, color=OI_VERMILION, edgecolor=INK_BLACK, linewidth=0.7, label="Live reversed $W_{\\mathrm{rev}}$")
    ax1.axhline(0.0, color=INK_BLACK, linewidth=0.9)

    for i in range(len(order)):
        ax1.text(x[i] - w, w_fwd[i] - 0.12, f"{w_fwd[i]:.2f}", ha="center", va="top", fontsize=7.7, color=INK_BLACK)
        ax1.text(x[i] + w, w_rev[i] + 0.12, f"+{w_rev[i]:.2f}", ha="center", va="baseline", fontsize=7.7, color=INK_BLACK)
        ax1.text(x[i], -2.54, f"{match_pcts[i]:.1f}% ratio", ha="center", va="center", fontsize=7.6, color=OI_BLUE)

    # Round upper bound conservatively upward so <= bound is strictly true.
    sym_ceil = math.ceil(max_sym * 1e18) / 1e18
    ax1.text(1.98, -1.35, f"Reciprocal control:\n$|W_{{\\mathrm{{sym}}}}| \\leq {fmt_sci_mpl(sym_ceil, 1)}$", ha="center", fontsize=7.6, color=OI_GREEN,
             bbox={"boxstyle": "square,pad=0.25", "facecolor": "white", "edgecolor": OI_GREEN, "lw": 0.7})

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(-2.8, 2.7)
    ax1.set_yticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    ax1.set_ylabel("Closed-loop work $\\oint F \\cdot dx$")
    ax1.set_title("(a) Live nonlinear odd-elastic work cycles", loc="left", pad=8)
    ax1.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.6)

    pow_p95 = [m3[k]["symplectic_preconditioning"]["pow2_bit_exact"]["p95_p05_conditioning_gain"] for k in order]
    cont_p95 = [m3[k]["symplectic_preconditioning"]["continuous_exact"]["p95_p05_conditioning_gain"] for k in order]
    pow_mm = [m3[k]["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"] for k in order]
    cont_mm = [m3[k]["symplectic_preconditioning"]["continuous_exact"]["max_min_conditioning_gain"] for k in order]
    pow_fwd_max = max(m3[k]["symplectic_preconditioning"]["pow2_bit_exact"]["max_abs_forward_diff"] for k in order)
    cont_fwd_max = max(m3[k]["symplectic_preconditioning"]["continuous_exact"]["max_abs_forward_diff"] for k in order)
    cont_fwd_ceil = math.ceil(cont_fwd_max * 1e5) / 1e5

    w2 = 0.19
    b_p1 = ax2.bar(x - 1.5 * w2, pow_p95, width=w2, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.7,
                   label=f"Pow2 p95/p05 ({pow_fwd_max:.1f} diff)")
    b_p2 = ax2.bar(x - 0.5 * w2, cont_p95, width=w2, color=OI_SKY, edgecolor=INK_BLACK, linewidth=0.7,
                   label=f"Cont. p95/p05 ($\\leq {fmt_sci_mpl(cont_fwd_ceil, 1)}$)")
    b_m1 = ax2.bar(x + 0.5 * w2, pow_mm, width=w2, color=OI_GREEN, edgecolor=INK_BLACK, linewidth=0.7,
                   label=f"Pow2 max/min ({pow_fwd_max:.1f} diff)")
    b_m2 = ax2.bar(x + 1.5 * w2, cont_mm, width=w2, color=OI_AMBER, edgecolor=INK_BLACK, linewidth=0.7,
                   label=f"Cont. max/min ($\\leq {fmt_sci_mpl(cont_fwd_ceil, 1)}$)")

    for bars in (b_p1, b_p2, b_m1, b_m2):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.0f}x" if h >= 20 else f"{h:.1f}x"
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h * 1.12, txt, ha="center", va="baseline", fontsize=7.2, color=INK_BLACK)

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([
        f"distilgpt2\n(L{m3['distilgpt2']['symplectic_preconditioning']['layer_index']})",
        f"gpt2\n(L{m3['gpt2']['symplectic_preconditioning']['layer_index']})",
        f"Qwen3-Emb\n(L{m3['Qwen/Qwen3-Embedding-0.6B']['symplectic_preconditioning']['layer_index']})",
    ])
    ax2.set_ylim(1.0, 450.0)
    ax2.set_yticks([1, 3, 10, 30, 100, 300])
    ax2.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_ylabel("Adjoint conditioning gain (ratio, log scale)")
    ax2.set_title("(b) Symplectic adjoint scale-preconditioning", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.2, columnspacing=0.8)

    save_dual(fig, 4)


def main() -> None:
    receipts = build_master_receipt()
    receipts_path = ROOT / "code" / "data" / "receipts.json"
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    receipts_str = canonical_json(receipts)
    receipts_path.write_text(receipts_str, encoding="utf-8")
    receipts_sha = hashlib.sha256(receipts_str.encode("utf-8")).hexdigest()

    macros_path = ROOT / "paper" / "generated_macros.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)
    macros_path.write_text(generate_macros(receipts), encoding="utf-8")

    m1 = receipts["module1_matter_phases"]
    m2 = receipts["module2_nhse_pseudospectrum"]
    m3 = receipts["module3_odd_elasticity"]
    lv = receipts["lean_verification"]
    hn20 = [r for r in m2["toeplitz_depth_sweep"]["sweep"] if r["depth"] == 20][0]["non_normal"]
    q3_sf = [s for s in m2["live_model_jacobians"]["Qwen/Qwen3-Embedding-0.6B"]["spans"] if s["span_label"] == "full_depth_propagation"][0]["live_jacobian"]
    pow2_mm_max = max(
        v["symplectic_preconditioning"]["pow2_bit_exact"]["max_min_conditioning_gain"]
        for v in m3["live_model_cycles_and_symplectic"].values()
    )
    pow2_fwd_max = max(
        v["symplectic_preconditioning"]["pow2_bit_exact"]["max_abs_forward_diff"]
        for v in m3["live_model_cycles_and_symplectic"].values()
    )

    metadata = {
        "id": "2026.0011",
        "deixiv_id": "deixiv:2026.0011",
        "title": "Phases of Neural Matter: Thermodynamic Weight Phases, Non-Hermitian Skin Pseudospectra, Odd Elasticity, and Symplectic Adjoint Preconditioning",
        "short_title": "Phases of Neural Matter",
        "author": "dei",
        "handle": "@parcadei",
        "date": "2026-12-19",
        "category": "cs.LG",
        "license": "MIT",
        "receipts_sha256": receipts_sha,
        "lean_theorem_count": lv["public_theorem_count"],
        "lean_sorry_count": lv["sorry_count"],
        "lean_custom_axiom_count": lv["custom_axiom_count"],
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "tags": [
            "neural-matter",
            "non-hermitian-skin-effect",
            "pseudospectra",
            "odd-elasticity",
            "symplectic-preconditioning",
            "lean4",
        ],
        "metrics": {
            "weight_audited_models": receipts["summary_counts"]["weight_audited_models"],
            "total_2d_weight_matrices": receipts["summary_counts"]["total_2d_weight_matrices"],
            "qwen35_gdn_entropy_p": round(m1["weight_phase_audits"]["Qwen/Qwen3.5-0.8B"]["block_comparisons"]["linear_vs_full_attention"]["spectral_entropy_norm"]["permutation_p_value"], 4),
            "hatano_nelson_n20_transient_peak": round(hn20["transient_peak_norm"], 2),
            "qwen3_emb_single_pass_gain_x": round(q3_sf["single_step_amplification_ratio"], 3),
            "pow2_max_min_conditioning_gain_max_x": round(pow2_mm_max, 2),
            "pow2_max_forward_drift": float(pow2_fwd_max),
            "lean_public_theorem_count": lv["public_theorem_count"],
        },
    }
    deixiv_dir = ROOT / "deixiv"
    deixiv_dir.mkdir(parents=True, exist_ok=True)
    (deixiv_dir / "metadata.json").write_text(canonical_json(metadata), encoding="utf-8")

    bib = (
        "@article{dei2026neuralmatter,\n"
        "  author = {dei},\n"
        "  title = {Phases of Neural Matter: Thermodynamic Weight Phases, Non-Hermitian Skin Pseudospectra, Odd Elasticity, and Symplectic Adjoint Preconditioning},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0011},\n"
        f"  note = {{MIT License. Receipt SHA-256: {receipts_sha[:16]}}}\n"
        "}\n"
    )
    (deixiv_dir / "citation.bib").write_text(bib, encoding="utf-8")

    configure_matplotlib()
    make_fig1(receipts)
    make_fig2(receipts)
    make_fig3(receipts)
    make_fig4(receipts)


if __name__ == "__main__":
    main()

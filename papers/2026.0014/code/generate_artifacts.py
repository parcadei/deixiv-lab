"""Deterministic artifact, macro, metadata, and figure generator for deixiv:2026.0014.

Reads the sealed Track H receipt strictly read-only, verifies its canonical SHA-256
and verify-twice flag, extracts Pillars 3a, 3b, and 4 into code/data/receipts.json,
and regenerates paper/generated_macros.tex, deixiv/metadata.json, deixiv/citation.bib,
and four publication-grade vector PDF + 300-DPI PNG figures.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM_RECEIPT = (
    ROOT.parent.parent
    / "experiments"
    / "gb_science_foundation_interp"
    / "receipts"
    / "h_science_foundation_receipt.json"
)
EXPECTED_UPSTREAM_SHA256 = (
    "836bfed398b01681ffbabb7cb39d3632ca6d2f264a9b9cfb0f5f25fd2ca79473"
)

PAPER_ID = "deixiv:2026.0014"
PAPER_NUM = "2026.0014"
PAPER_TITLE = (
    "Do Physical Symmetries Make Glass Brains? Equivariant Potentials, "
    "Complex Bragg Phase Dominance, and Non-Hermitian Forecast Instability"
)
PAPER_SHORT_TITLE = "Equivariant Physics, PDE & Dynamical Forecasters"
PAPER_DATE = "2026-12-19"

# Okabe-Ito colorblind-safe palette with pure black primary ink.
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#666666"
INK = "#000000"


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize payload deterministically to UTF-8 canonical JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exact_spearman_two_sided_p_no_ties(n: int, rho_obs: float) -> float:
    """Compute exact two-sided permutation p-value for Spearman rho under a no-ties null.

    Reconstructs the exact attainable integer squared-rank-difference numerator
    for a 6-decimal serialized rho before enumerating all n! permutations.
    """
    denom_int = n * (n * n - 1) // 6  # 56 for n=7; Spearman rho = 1 - d2 / denom_int
    # Exact two-sided threshold in integer |denom_int - d2| space (symmetric around 0):
    d2_obs = round((1.0 - abs(rho_obs)) * denom_int)
    rho_exact = 1.0 - (d2_obs / denom_int)
    if abs(rho_exact - abs(rho_obs)) > 1e-5:
        raise ValueError(
            f"Serialized rho={rho_obs} does not match an attainable no-ties Spearman value (nearest={rho_exact})"
        )
    target_num = denom_int - d2_obs
    total = 0
    extreme = 0
    for perm in itertools.permutations(range(n)):
        d2 = sum((i - p) ** 2 for i, p in enumerate(perm))
        total += 1
        if abs(denom_int - d2) >= target_num:
            extreme += 1
    return extreme / total


def verify_and_extract_receipts() -> tuple[dict[str, Any], str]:
    """Verify upstream Track H receipt and extract Pillars 3a, 3b, and 4."""
    if not UPSTREAM_RECEIPT.exists():
        raise FileNotFoundError(f"Missing upstream Track H receipt: {UPSTREAM_RECEIPT}")

    raw_up = UPSTREAM_RECEIPT.read_bytes()
    up_file_sha = sha256_bytes(raw_up)
    up = json.loads(raw_up.decode("utf-8"))

    if up.get("verify_twice_identical") is not True:
        raise ValueError("Upstream receipt verify_twice_identical must be True")
    if up.get("canonical_sha256") != EXPECTED_UPSTREAM_SHA256:
        raise ValueError(
            f"Upstream canonical_sha256 mismatch: {up.get('canonical_sha256')} != {EXPECTED_UPSTREAM_SHA256}"
        )

    core_payload = {
        "schema_version": up["schema_version"],
        "seed": up["seed"],
        "pillars": up["pillars"],
        "cross_domain_summary": up["cross_domain_summary"],
    }
    recomputed_sha = sha256_bytes(canonical_json_bytes(core_payload))
    if recomputed_sha != EXPECTED_UPSTREAM_SHA256:
        raise ValueError(
            f"Recomputed upstream canonical SHA-256 mismatch: {recomputed_sha} != {EXPECTED_UPSTREAM_SHA256}"
        )

    p3 = up["pillars"]["pillar_3_physics_pde"]
    p3a = p3["subexp_3a_conservative_e3_vs_mlp"]
    p3b = p3["subexp_3b_spectral_fno_vs_cnn"]
    p4 = up["pillars"]["pillar_4_timeseries"]

    e3 = p3a["conservative_e3_potential"]
    mlp = p3a["unconstrained_force_mlp"]
    fno = p3b["spectral_fno_1d"]
    cnn = p3b["spatial_cnn_1d"]

    e3_mse_red_pct = 100.0 * (mlp["force_test_mse"] - e3["force_test_mse"]) / mlp["force_test_mse"]
    fno_mse_red_pct = 100.0 * (cnn["pde_test_mse"] - fno["pde_test_mse"]) / cnn["pde_test_mse"]
    fno_param_ratio = fno["num_parameters"] / cnn["num_parameters"]
    fno_perm_amp_mult = (
        fno["bragg_spectral_phase_dominance"]["keep_phase_perm_amp_mse"]
        / fno["bragg_spectral_phase_dominance"]["clean_mse"]
    )
    reg_sum = p4["axis4_nhse_forecast_instability"]["per_regime_summary"]
    grow_perm_p = exact_spearman_two_sided_p_no_ties(
        7, reg_sum["driven_growing"]["within_regime_spearman_nhse"]
    )
    lor_perm_p = exact_spearman_two_sided_p_no_ties(
        7, reg_sum["lorenz_chaotic"]["within_regime_spearman_nhse"]
    )

    kalman_models = [
        ("e3_potential", e3["internal_read_vs_control"]),
        ("force_mlp", mlp["internal_read_vs_control"]),
        ("spectral_fno", fno["read_vs_control"]),
        ("spatial_cnn", cnn["read_vs_control"]),
    ]
    p4_rc_layers = p4["axis2_read_vs_control"]["per_layer"]
    all_rc_entries = [m[1] for m in kalman_models] + list(p4_rc_layers)

    max_bal_deg = max(r["kalman_balancing"]["theta_dom_gramian_bal_deg"] for r in all_rc_entries)
    max_dual_err = max(r["dual_pairing_rel_err"] for r in all_rc_entries)
    max_hankel_err = max(r["kalman_balancing"]["hankel_trace_rel_err"] for r in all_rc_entries)
    min_raw_gram_layer_deg = min(
        r["kalman_balancing"]["theta_dom_gramian_raw_deg"] for r in all_rc_entries
    )
    max_raw_gram_layer_deg = max(
        r["kalman_balancing"]["theta_dom_gramian_raw_deg"] for r in all_rc_entries
    )

    derived = {
        "paper_id": PAPER_ID,
        "title": PAPER_TITLE,
        "short_title": PAPER_SHORT_TITLE,
        "date": PAPER_DATE,
        "upstream_schema_version": up["schema_version"],
        "seed": up["seed"],
        "source_hashes": {
            "upstream_canonical_sha256": recomputed_sha,
            "upstream_file_sha256": up_file_sha,
            "verify_twice_identical": True,
            "verify_twice_sha256_run1": up["verify_twice_sha256_run1"],
            "verify_twice_sha256_run2": up["verify_twice_sha256_run2"],
        },
        "derived_metrics": {
            "e3_force_mse_reduction_pct": round(e3_mse_red_pct, 2),
            "fno_pde_mse_reduction_pct": round(fno_mse_red_pct, 2),
            "fno_to_cnn_param_ratio": round(fno_param_ratio, 2),
            "fno_perm_amp_vs_clean_mult": round(fno_perm_amp_mult, 2),
            "e3_theta_narrowing_deg": round(
                mlp["internal_read_vs_control"]["theta_read_vs_ctrl_raw_deg"]
                - e3["internal_read_vs_control"]["theta_read_vs_ctrl_raw_deg"],
                2,
            ),
            "fno_per_mode_phase_dominance_ratio": fno["bragg_spectral_phase_dominance"][
                "per_mode_phase_dominance_ratio"
            ],
            "fno_global_flat_vs_perm_phase_ratio": round(
                fno["bragg_spectral_phase_dominance"]["keep_phase_flat_amp_mse"]
                / fno["bragg_spectral_phase_dominance"]["keep_amp_perm_phase_mse"],
                2,
            ),
            "cnn_sign_dominance_ratio": cnn["bragg_sign_dominance"]["sign_dominance_ratio"],
            "within_regime_exact_perm_p_no_ties": {
                "n_per_regime": 7,
                "driven_growing": round(grow_perm_p, 6),
                "lorenz_chaotic": round(lor_perm_p, 6),
            },
        },
        "kalman_summary": {
            "max_theta_dom_bal_deg": max_bal_deg,
            "min_theta_dom_raw_layer_deg": round(min_raw_gram_layer_deg, 2),
            "max_theta_dom_raw_layer_deg": round(max_raw_gram_layer_deg, 2),
            "max_dual_pairing_rel_err": max_dual_err,
            "max_hankel_trace_rel_err": max_hankel_err,
        },
        "pillar_3a": p3a,
        "pillar_3b": p3b,
        "pillar_4": p4,
    }

    out_path = ROOT / "code" / "data" / "receipts.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(derived, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out_bytes = serialized.encode("utf-8")
    out_path.write_bytes(out_bytes)
    return derived, sha256_bytes(out_bytes)


def fmt_sci_tex(val: float, digits: int = 2) -> str:
    """Format float in clean LaTeX scientific notation."""
    if val == 0.0:
        return "0.0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    return f"{mant:.{digits}f}\\times 10^{{{exp}}}"


def write_generated_macros(rec: dict[str, Any], receipts_sha: str) -> None:
    """Write paper/generated_macros.tex directly from code/data/receipts.json."""
    p3a = rec["pillar_3a"]
    e3 = p3a["conservative_e3_potential"]
    mlp = p3a["unconstrained_force_mlp"]
    p3b = rec["pillar_3b"]
    fno = p3b["spectral_fno_1d"]
    cnn = p3b["spatial_cnn_1d"]
    p4 = rec["pillar_4"]
    dm = rec["derived_metrics"]
    ks = rec["kalman_summary"]
    sh = rec["source_hashes"]

    e3_phys = e3["physics_symmetry_audit"]
    mlp_phys = mlp["physics_symmetry_audit"]
    e3_rc = e3["internal_read_vs_control"]
    mlp_rc = mlp["internal_read_vs_control"]
    e3_gh = e3["internal_ghost_erasure"]
    mlp_gh = mlp["internal_ghost_erasure"]

    fno_br = fno["bragg_spectral_phase_dominance"]
    cnn_br = cnn["bragg_sign_dominance"]
    fno_nh = fno["nhse_jacobian_audit"]
    cnn_nh = cnn["nhse_jacobian_audit"]
    fno_rc = fno["read_vs_control"]
    cnn_rc = cnn["read_vs_control"]
    fno_sae = fno["fourier_linear_vs_sae"]
    cnn_sae = cnn["fourier_linear_vs_sae"]

    p4_a1 = p4["axis1_linear_vs_sae_chaotic"]["summary"]
    p4_a1_layers = p4["axis1_linear_vs_sae_chaotic"]["per_layer"]
    p4_damp = p4["axis1_linear_vs_sae_damped_final"]
    p4_a2 = p4["axis2_read_vs_control"]["summary"]
    p4_a2_layers = p4["axis2_read_vs_control"]["per_layer"]
    p4_gh = p4["axis3_ghost_erasure"]["chaotic_regime_erasure"]
    p4_nh = p4["axis4_nhse_forecast_instability"]
    p4_reg = p4_nh["per_regime_summary"]

    e3_rebound_min = min(r["post_erasure_linear_auroc"] for r in e3_gh["iterative_erasure_curve"][1:])

    macros: list[tuple[str, str]] = [
        ("PaperID", PAPER_ID),
        ("ReceiptSeed", str(rec["seed"])),
        ("UpstreamShaShort", sh["upstream_canonical_sha256"][:16]),
        ("UpstreamShaFull", sh["upstream_canonical_sha256"]),
        ("ReceiptsShaShort", receipts_sha[:16]),
        ("ReceiptsShaFull", receipts_sha),
        # Pillar 3a dataset & params
        ("ClusterNTrain", str(p3a["dataset"]["n_train"])),
        ("ClusterNTest", str(p3a["dataset"]["n_test"])),
        ("ClusterTrCompLo", f"{p3a['dataset']['train_compressed_rms_range'][0]:.3f}"),
        ("ClusterTrCompHi", f"{p3a['dataset']['train_compressed_rms_range'][1]:.3f}"),
        ("ClusterTeCompLo", f"{p3a['dataset']['test_compressed_rms_range'][0]:.3f}"),
        ("ClusterTeCompHi", f"{p3a['dataset']['test_compressed_rms_range'][1]:.3f}"),
        ("ClusterTrExpLo", f"{p3a['dataset']['train_expanded_rms_range'][0]:.3f}"),
        ("ClusterTrExpHi", f"{p3a['dataset']['train_expanded_rms_range'][1]:.3f}"),
        ("ClusterTeExpLo", f"{p3a['dataset']['test_expanded_rms_range'][0]:.3f}"),
        ("ClusterTeExpHi", f"{p3a['dataset']['test_expanded_rms_range'][1]:.3f}"),
        ("EThreeParams", f"{e3['num_parameters']:,}"),
        ("MlpParams", f"{mlp['num_parameters']:,}"),
        # Pillar 3a outputs & physics symmetry
        ("EThreeForceMSE", f"{e3['force_test_mse']:.4f}"),
        ("MlpForceMSE", f"{mlp['force_test_mse']:.4f}"),
        ("EThreeMSERedPct", f"{dm['e3_force_mse_reduction_pct']:.2f}\\%"),
        ("EThreeEquivMean", fmt_sci_tex(e3_phys["mean_e3_equivariance_rel_err"], 3)),
        ("EThreeEquivMax", fmt_sci_tex(e3_phys["max_e3_equivariance_rel_err"], 3)),
        ("MlpEquivMean", f"{mlp_phys['mean_e3_equivariance_rel_err']:.3f}"),
        ("MlpEquivMax", f"{mlp_phys['max_e3_equivariance_rel_err']:.3f}"),
        ("EThreeCurlMean", fmt_sci_tex(e3_phys["mean_force_jacobian_curl_asymmetry"], 3)),
        ("EThreeCurlMax", fmt_sci_tex(e3_phys["max_force_jacobian_curl_asymmetry"], 3)),
        ("MlpCurlMean", f"{mlp_phys['mean_force_jacobian_curl_asymmetry']:.4f}"),
        ("MlpCurlMax", f"{mlp_phys['max_force_jacobian_curl_asymmetry']:.3f}"),
        ("EThreeWorkMean", fmt_sci_tex(e3_phys["mean_closed_loop_odd_elastic_work"], 3)),
        ("EThreeWorkMax", fmt_sci_tex(e3_phys["max_closed_loop_odd_elastic_work"], 3)),
        ("MlpWorkMean", f"{mlp_phys['mean_closed_loop_odd_elastic_work']:.3f}"),
        ("MlpWorkMax", f"{mlp_phys['max_closed_loop_odd_elastic_work']:.4f}"),
        # Pillar 3a internal walls
        ("EThreeLinMean", f"{e3['internal_linear_vs_sae']['mean_linear_auroc']:.4f}"),
        ("EThreeSaeMean", f"{e3['internal_linear_vs_sae']['mean_sae_probe_auroc']:.4f}"),
        ("EThreeSingleSae", f"{e3['internal_linear_vs_sae']['mean_best_single_sae_auroc']:.4f}"),
        ("MlpLinMean", f"{mlp['internal_linear_vs_sae']['mean_linear_auroc']:.4f}"),
        ("MlpSaeMean", f"{mlp['internal_linear_vs_sae']['mean_sae_probe_auroc']:.4f}"),
        ("MlpSingleSae", f"{mlp['internal_linear_vs_sae']['mean_best_single_sae_auroc']:.4f}"),
        ("EThreeThetaRaw", f"{e3_rc['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("EThreeThetaBal", f"{e3_rc['theta_read_vs_ctrl_bal_covector_deg']:.2f}^\\circ"),
        ("EThreeGramRaw", f"{e3_rc['kalman_balancing']['theta_dom_gramian_raw_deg']:.2f}^\\circ"),
        ("EThreeGramBal", f"{e3_rc['kalman_balancing']['theta_dom_gramian_bal_deg']:.2f}^\\circ"),
        ("EThreeReadRTwo", f"{e3_rc['read_test_r2']:.4f}"),
        ("MlpThetaRaw", f"{mlp_rc['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("MlpThetaBal", f"{mlp_rc['theta_read_vs_ctrl_bal_covector_deg']:.2f}^\\circ"),
        ("MlpGramRaw", f"{mlp_rc['kalman_balancing']['theta_dom_gramian_raw_deg']:.2f}^\\circ"),
        ("MlpGramBal", f"{mlp_rc['kalman_balancing']['theta_dom_gramian_bal_deg']:.2f}^\\circ"),
        ("MlpReadRTwo", f"{mlp_rc['read_test_r2']:.4f}"),
        ("EThreeThetaNarrow", f"{dm['e3_theta_narrowing_deg']:.2f}^\\circ"),
        ("EThreeGhostWOne", f"{e3_gh['primary_w1_auroc']:.4f}"),
        ("EThreeGhostWTwo", f"{e3_gh['secondary_w2_auroc']:.4f}"),
        ("EThreeGhostWTwoBacc", f"{e3_gh['secondary_w2_bacc']:.3f}"),
        ("EThreeGhostRebound", f"{e3_rebound_min:.4f}"),
        ("EThreeGhostMlp", f"{e3_gh['erased_mlp_auroc']:.4f}"),
        ("EThreeGhostResid", fmt_sci_tex(e3_gh["rank1_max_residual_projection"], 2)),
        ("MlpGhostWTwo", f"{mlp_gh['secondary_w2_auroc']:.4f}"),
        ("MlpGhostWTwoBacc", f"{mlp_gh['secondary_w2_bacc']:.3f}"),
        ("MlpGhostMlp", f"{mlp_gh['erased_mlp_auroc']:.4f}"),
        # Pillar 3b Burgers PDE
        ("BurgersNTrain", str(p3b["dataset"]["n_train"])),
        ("BurgersNTest", str(p3b["dataset"]["n_test"])),
        ("FnoParams", f"{fno['num_parameters']:,}"),
        ("CnnParams", f"{cnn['num_parameters']:,}"),
        ("FnoParamRatio", f"{dm['fno_to_cnn_param_ratio']:.2f}{{\\times}}"),
        ("FnoPdeMSE", f"{fno['pde_test_mse']:.6f}"),
        ("CnnPdeMSE", f"{cnn['pde_test_mse']:.6f}"),
        ("FnoMSERedPct", f"{dm['fno_pde_mse_reduction_pct']:.2f}\\%"),
        ("FnoPermAmpMult", f"{dm['fno_perm_amp_vs_clean_mult']:.2f}{{\\times}}"),
        ("FnoLinMean", f"{fno_sae['mean_linear_auroc']:.4f}"),
        ("FnoSaeMean", f"{fno_sae['mean_sae_probe_auroc']:.4f}"),
        ("FnoSingleSae", f"{fno_sae['mean_best_single_sae_auroc']:.4f}"),
        ("CnnLinMean", f"{cnn_sae['mean_linear_auroc']:.4f}"),
        ("CnnSaeMean", f"{cnn_sae['mean_sae_probe_auroc']:.4f}"),
        ("CnnSingleSae", f"{cnn_sae['mean_best_single_sae_auroc']:.4f}"),
        ("FnoThetaRaw", f"{fno_rc['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("FnoThetaBal", f"{fno_rc['theta_read_vs_ctrl_bal_covector_deg']:.2f}^\\circ"),
        ("FnoGramRaw", f"{fno_rc['kalman_balancing']['theta_dom_gramian_raw_deg']:.2f}^\\circ"),
        ("FnoGramBal", f"{fno_rc['kalman_balancing']['theta_dom_gramian_bal_deg']:.2f}^\\circ"),
        ("FnoReadRTwo", f"{fno_rc['read_test_r2']:.4f}"),
        ("CnnThetaRaw", f"{cnn_rc['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("CnnThetaBal", f"{cnn_rc['theta_read_vs_ctrl_bal_covector_deg']:.2f}^\\circ"),
        ("CnnGramRaw", f"{cnn_rc['kalman_balancing']['theta_dom_gramian_raw_deg']:.2f}^\\circ"),
        ("CnnGramBal", f"{cnn_rc['kalman_balancing']['theta_dom_gramian_bal_deg']:.2f}^\\circ"),
        ("CnnReadRTwo", f"{cnn_rc['read_test_r2']:.4f}"),
        ("FnoNhseMean", f"{fno_nh['mean_nhse_non_normality']:.4f}"),
        ("FnoNhseMax", f"{fno_nh['max_nhse_non_normality']:.4f}"),
        ("FnoKreiss", f"{fno_nh['mean_kreiss_lower_bound']:.3f}"),
        ("FnoTransAmp", f"{fno_nh['mean_transient_amp_ratio']:.3f}"),
        ("CnnNhseMean", f"{cnn_nh['mean_nhse_non_normality']:.4f}"),
        ("CnnNhseMax", f"{cnn_nh['max_nhse_non_normality']:.4f}"),
        ("CnnKreiss", f"{cnn_nh['mean_kreiss_lower_bound']:.3f}"),
        ("CnnTransAmp", f"{cnn_nh['mean_transient_amp_ratio']:.3f}"),
        ("FnoCleanMSE", f"{fno_br['clean_mse']:.6f}"),
        ("FnoPermAmpMSE", f"{fno_br['keep_phase_perm_amp_mse']:.6f}"),
        ("FnoPerModeFlatMSE", f"{fno_br['keep_phase_per_mode_flat_amp_mse']:.6f}"),
        ("FnoPermPhaseMSE", f"{fno_br['keep_amp_perm_phase_mse']:.6f}"),
        ("FnoRandPhaseMSE", f"{fno_br['keep_amp_rand_phase_mse']:.6f}"),
        ("FnoGlobalFlatMSE", f"{fno_br['keep_phase_flat_amp_mse']:.4f}"),
        ("FnoPhaseDomRatio", f"{fno_br['per_mode_phase_dominance_ratio']:.2f}{{\\times}}"),
        ("CnnFlatMagMSE", f"{cnn_br['keep_sign_flat_mag_mse']:.6f}"),
        ("CnnPermMagMSE", f"{cnn_br['keep_sign_perm_mag_mse']:.6f}"),
        ("CnnPermSignMSE", f"{cnn_br['keep_mag_perm_sign_mse']:.6f}"),
        ("CnnRandSignMSE", f"{cnn_br['keep_mag_rand_sign_mse']:.6f}"),
        ("CnnSignDomRatio", f"{cnn_br['sign_dominance_ratio']:.2f}{{\\times}}"),
        # Pillar 4 Chronos-T5-Small
        ("ChronosParams", f"{p4['num_parameters']:,}"),
        ("ChronosNTrain", str(p4["dataset_audit"]["n_train"])),
        ("ChronosNTest", str(p4["dataset_audit"]["n_test"])),
        ("ChronosCtxLen", str(p4["dataset_audit"]["context_length"])),
        ("ChronosHorizon", str(p4["dataset_audit"]["forecast_horizon"])),
        ("ChronosJacDim", str(p4_nh["jacobian_subspace_dim"])),
        ("ChronosLinMean", f"{p4_a1['mean_linear_auroc']:.4f}"),
        ("ChronosSaeMean", f"{p4_a1['mean_sae_probe_auroc']:.4f}"),
        ("ChronosSingleSae", f"{p4_a1['mean_best_single_sae_auroc']:.4f}"),
        ("ChronosDampLin", f"{p4_damp['mean_linear_auroc']:.4f}"),
        ("ChronosDampSae", f"{p4_damp['mean_sae_probe_auroc']:.4f}"),
        ("ChronosDampSingleSae", f"{p4_damp['mean_best_single_sae_auroc']:.4f}"),
        ("ChronosDeltaSae", f"+{p4_a1['mean_delta_lin_minus_sae_probe']:.4f}"),
        ("ChronosLinLZero", f"{p4_a1_layers[0]['linear_auroc']:.4f}"),
        ("ChronosLinLThree", f"{p4_a1_layers[3]['linear_auroc']:.4f}"),
        ("ChronosLinLFive", f"{p4_a1_layers[5]['linear_auroc']:.4f}"),
        ("ChronosSaeLThree", f"{p4_a1_layers[3]['sae_probe_auroc']:.4f}"),
        ("ChronosSaeLFive", f"{p4_a1_layers[5]['sae_probe_auroc']:.4f}"),
        ("ChronosThetaRaw", f"{p4_a2['mean_theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("ChronosThetaRawLOne", f"{p4_a2_layers[0]['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("ChronosThetaRawLThree", f"{p4_a2_layers[1]['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("ChronosThetaRawLFive", f"{p4_a2_layers[2]['theta_read_vs_ctrl_raw_deg']:.2f}^\\circ"),
        ("ChronosThetaBal", f"{p4_a2['mean_theta_read_vs_ctrl_bal_covector_deg']:.2f}^\\circ"),
        ("ChronosGramRaw", f"{p4_a2['mean_theta_dom_gramian_raw_deg']:.2f}^\\circ"),
        ("ChronosGramMin", f"{min(r['kalman_balancing']['theta_dom_gramian_raw_deg'] for r in p4_a2_layers):.2f}^\\circ"),
        ("ChronosGramMax", f"{max(r['kalman_balancing']['theta_dom_gramian_raw_deg'] for r in p4_a2_layers):.2f}^\\circ"),
        ("ChronosGramBal", f"{p4_a2['max_theta_dom_kalman_bal_deg']:.2f}^\\circ"),
        ("ChronosReadRTwoMean", f"{p4_a2['mean_read_test_r2']:.4f}"),
        ("ChronosReadRTwoLOne", f"{p4_a2_layers[0]['read_test_r2']:.4f}"),
        ("ChronosReadRTwoLThree", f"{p4_a2_layers[1]['read_test_r2']:.4f}"),
        ("ChronosReadRTwoLFive", f"{p4_a2_layers[2]['read_test_r2']:.4f}"),
        ("ChronosGhostWOne", f"{p4_gh['primary_w1_auroc']:.4f}"),
        ("ChronosGhostWTwo", f"{p4_gh['secondary_w2_auroc']:.4f}"),
        ("ChronosGhostIterMin", f"{min(r['post_erasure_linear_auroc'] for r in p4_gh['iterative_erasure_curve'][1:]):.3f}"),
        ("ChronosGhostIterMax", f"{max(r['post_erasure_linear_auroc'] for r in p4_gh['iterative_erasure_curve'][1:]):.3f}"),
        ("ChronosGhostMlp", f"{p4_gh['erased_mlp_auroc']:.4f}"),
        ("ChronosGhostResid", fmt_sci_tex(p4_gh["rank1_max_residual_projection"], 2)),
        ("ChronosRhoNhse", f"+{p4_nh['spearman_nhse_vs_forecast_nrmse']:.4f}"),
        ("ChronosPNhse", f"{p4_nh['spearman_nhse_p_value']:.5f}"),
        ("ChronosRhoKreiss", f"{p4_nh['spearman_kreiss_vs_forecast_nrmse']:.4f}"),
        ("ChronosPKreiss", f"{p4_nh['spearman_kreiss_p_value']:.3f}"),
        ("ChronosRhoAmp", f"+{p4_nh['spearman_transient_amp_vs_forecast_nrmse']:.4f}"),
        ("ChronosPAmp", f"{p4_nh['spearman_transient_amp_p_value']:.3f}"),
        # Pillar 4 per-regime
        ("RegHarmNrmse", f"{p4_reg['harmonic']['mean_forecast_nrmse']:.4f}"),
        ("RegHarmNhse", f"{p4_reg['harmonic']['mean_nhse_non_normality']:.4f}"),
        ("RegHarmKreiss", f"{p4_reg['harmonic']['mean_kreiss_lower_bound']:.3f}"),
        ("RegHarmRho", f"{p4_reg['harmonic']['within_regime_spearman_nhse']:.4f}"),
        ("RegDampNrmse", f"{p4_reg['damped_pendulum']['mean_forecast_nrmse']:.4f}"),
        ("RegDampNhse", f"{p4_reg['damped_pendulum']['mean_nhse_non_normality']:.4f}"),
        ("RegDampKreiss", f"{p4_reg['damped_pendulum']['mean_kreiss_lower_bound']:.3f}"),
        ("RegDampRho", f"{p4_reg['damped_pendulum']['within_regime_spearman_nhse']:.4f}"),
        ("RegGrowNrmse", f"{p4_reg['driven_growing']['mean_forecast_nrmse']:.4f}"),
        ("RegGrowNhse", f"{p4_reg['driven_growing']['mean_nhse_non_normality']:.4f}"),
        ("RegGrowKreiss", f"{p4_reg['driven_growing']['mean_kreiss_lower_bound']:.3f}"),
        ("RegGrowRho", f"+{p4_reg['driven_growing']['within_regime_spearman_nhse']:.4f}"),
        ("RegGrowPermP", f"{dm['within_regime_exact_perm_p_no_ties']['driven_growing']:.3f}"),
        ("RegLorNrmse", f"{p4_reg['lorenz_chaotic']['mean_forecast_nrmse']:.4f}"),
        ("RegLorNhse", f"{p4_reg['lorenz_chaotic']['mean_nhse_non_normality']:.4f}"),
        ("RegLorKreiss", f"{p4_reg['lorenz_chaotic']['mean_kreiss_lower_bound']:.3f}"),
        ("RegLorRho", f"+{p4_reg['lorenz_chaotic']['within_regime_spearman_nhse']:.4f}"),
        ("RegLorPermP", f"{dm['within_regime_exact_perm_p_no_ties']['lorenz_chaotic']:.3f}"),
        # Global Kalman invariants
        ("MaxGramBalDeg", f"{ks['max_theta_dom_bal_deg']:.2f}^\\circ"),
        ("MinGramRawLayerDeg", f"{ks['min_theta_dom_raw_layer_deg']:.2f}^\\circ"),
        ("MaxGramRawLayerDeg", f"{ks['max_theta_dom_raw_layer_deg']:.2f}^\\circ"),
        ("MaxDualErr", fmt_sci_tex(ks["max_dual_pairing_rel_err"], 2)),
        ("MaxHankelErr", fmt_sci_tex(ks["max_hankel_trace_rel_err"], 2)),
    ]

    lines = [
        "% Auto-generated from code/data/receipts.json by code/generate_artifacts.py",
        "% Do not edit by hand.",
    ]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    out_path = ROOT / "paper" / "generated_macros.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_and_bib(rec: dict[str, Any], receipts_sha: str) -> None:
    """Write deixiv/metadata.json and deixiv/citation.bib from code/data/receipts.json."""
    p3a = rec["pillar_3a"]
    p3b = rec["pillar_3b"]
    p4 = rec["pillar_4"]

    meta = {
        "author": "dei",
        "category": "cs.LG",
        "date": PAPER_DATE,
        "deixiv_id": PAPER_ID,
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": PAPER_NUM,
        "license": "MIT",
        "metrics": {
            "chronos_ghost_mlp_auroc": p4["axis3_ghost_erasure"]["chaotic_regime_erasure"][
                "erased_mlp_auroc"
            ],
            "chronos_ghost_w2_auroc": p4["axis3_ghost_erasure"]["chaotic_regime_erasure"][
                "secondary_w2_auroc"
            ],
            "chronos_nhse_spearman_p": p4["axis4_nhse_forecast_instability"][
                "spearman_nhse_p_value"
            ],
            "chronos_nhse_spearman_rho": p4["axis4_nhse_forecast_instability"][
                "spearman_nhse_vs_forecast_nrmse"
            ],
            "e3_force_mse": p3a["conservative_e3_potential"]["force_test_mse"],
            "e3_internal_ghost_mlp_auroc": p3a["conservative_e3_potential"][
                "internal_ghost_erasure"
            ]["erased_mlp_auroc"],
            "e3_internal_theta_raw_deg": p3a["conservative_e3_potential"][
                "internal_read_vs_control"
            ]["theta_read_vs_ctrl_raw_deg"],
            "e3_max_odd_elastic_work": p3a["conservative_e3_potential"][
                "physics_symmetry_audit"
            ]["max_closed_loop_odd_elastic_work"],
            "fno_per_mode_phase_dominance_ratio": p3b["spectral_fno_1d"][
                "bragg_spectral_phase_dominance"
            ]["per_mode_phase_dominance_ratio"],
            "mlp_force_mse": p3a["unconstrained_force_mlp"]["force_test_mse"],
            "mlp_max_odd_elastic_work": p3a["unconstrained_force_mlp"][
                "physics_symmetry_audit"
            ]["max_closed_loop_odd_elastic_work"],
        },
        "receipts_sha256": receipts_sha,
        "short_title": PAPER_SHORT_TITLE,
        "tags": [
            "mechanistic-interpretability",
            "equivariant-potentials",
            "fourier-neural-operator",
            "bragg-phase-dominance",
            "non-hermitian-dynamics",
            "time-series-forecasting",
        ],
        "title": PAPER_TITLE,
        "upstream_receipt_sha256": rec["source_hashes"]["upstream_canonical_sha256"],
    }

    deixiv_dir = ROOT / "deixiv"
    deixiv_dir.mkdir(parents=True, exist_ok=True)
    (deixiv_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    bib = (
        "@article{dei2026physicalsymmetries,\n"
        "  author = {dei},\n"
        f"  title = {{{PAPER_TITLE}}},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        f"  volume = {{{PAPER_NUM}}},\n"
        f"  note = {{MIT License. Receipt SHA-256: {receipts_sha[:16]}}}\n"
        "}\n"
    )
    (deixiv_dir / "citation.bib").write_text(bib, encoding="utf-8")


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.edgecolor": INK,
            "legend.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "none",
            "svg.hashsalt": "deixiv-2026-0020",
        }
    )


def _save_fig(fig: plt.Figure, idx: int) -> None:
    pdf_dir = ROOT / "paper" / "figures"
    png_dir = ROOT / "deixiv"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        pdf_dir / f"fig{idx}.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None, "Producer": "matplotlib"},
    )
    fig.savefig(
        png_dir / f"fig{idx}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)


def generate_fig1(rec: dict[str, Any]) -> None:
    """Fig 1: Pillar 3a Output Symmetry (YES) vs Internal Hidden-Layer Walls (NO)."""
    p3a = rec["pillar_3a"]
    e3 = p3a["conservative_e3_potential"]
    mlp = p3a["unconstrained_force_mlp"]
    e3_p = e3["physics_symmetry_audit"]
    mlp_p = mlp["physics_symmetry_audit"]
    mse_red = rec["derived_metrics"]["e3_force_mse_reduction_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.06, 3.15), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.34)

    # Panel (a): Log-scale physical output invariants (explicitly labeling means vs max).
    labels_a = ["Mean O(3)\nEquiv. Err.", "Mean Jac.\nCurl Asym.", "Max Loop\nOdd Work"]
    e3_vals = [
        e3_p["mean_e3_equivariance_rel_err"],
        e3_p["mean_force_jacobian_curl_asymmetry"],
        e3_p["max_closed_loop_odd_elastic_work"],
    ]
    mlp_vals = [
        mlp_p["mean_e3_equivariance_rel_err"],
        mlp_p["mean_force_jacobian_curl_asymmetry"],
        mlp_p["max_closed_loop_odd_elastic_work"],
    ]

    x = np.arange(len(labels_a))
    w = 0.34
    b1 = ax1.bar(x - w / 2, e3_vals, width=w, color=OI_BLUE, edgecolor=INK, linewidth=0.6, label="Conservative E(3)")
    b2 = ax1.bar(x + w / 2, mlp_vals, width=w, color=OI_VERMILION, edgecolor=INK, linewidth=0.6, label="Force MLP")

    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 1e5)
    ax1.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0, 1e4])
    ax1.axhline(1e-15, color=OI_GRAY, linestyle="--", linewidth=0.75)
    ax1.text(
        0.02,
        0.23,
        "float64 floor",
        transform=ax1.transAxes,
        ha="left",
        va="baseline",
        fontsize=6.4,
        color=OI_GRAY,
        bbox={"boxstyle": "square,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
    )

    for rect, val in zip(b1, e3_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 3.4, f"{val:.3e}", ha="center", va="baseline", fontsize=6.1, color=INK)
    for rect, val in zip(b2, mlp_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 2.5, f"{val:.3f}", ha="center", va="baseline", fontsize=6.8, color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=7.4)
    ax1.set_ylabel("Physical Violation (log scale)")
    ax1.set_title("(a) Output Invariants (Compressed Subset)", loc="left", pad=6)
    ax1.grid(axis="y", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), framealpha=0.95, borderpad=0.3, handlelength=1.2)
    ax1.text(
        0.50,
        0.96,
        f"Test Force MSE: {e3['force_test_mse']:.4f} vs {mlp['force_test_mse']:.4f} (-{mse_red:.1f}%)",
        transform=ax1.transAxes,
        fontsize=6.9,
        ha="center",
        va="top",
        bbox={"boxstyle": "square,pad=0.24", "facecolor": "#F7F7F7", "edgecolor": INK, "linewidth": 0.5},
    )

    # Panel (b): Internal hidden-layer mechanistic walls.
    e3_rc = e3["internal_read_vs_control"]
    mlp_rc = mlp["internal_read_vs_control"]
    e3_gh = e3["internal_ghost_erasure"]
    mlp_gh = mlp["internal_ghost_erasure"]

    cats_b = ["Read-Ctrl\nShear", "Gramian\nRaw", "Linear w2\n(k=1)", "2-L MLP\n(k=1)"]
    e3_b = [
        e3_rc["theta_read_vs_ctrl_raw_deg"] / 90.0,
        e3_rc["kalman_balancing"]["theta_dom_gramian_raw_deg"] / 90.0,
        e3_gh["secondary_w2_auroc"],
        e3_gh["erased_mlp_auroc"],
    ]
    mlp_b = [
        mlp_rc["theta_read_vs_ctrl_raw_deg"] / 90.0,
        mlp_rc["kalman_balancing"]["theta_dom_gramian_raw_deg"] / 90.0,
        mlp_gh["secondary_w2_auroc"],
        mlp_gh["erased_mlp_auroc"],
    ]
    e3_lbl = [
        f"{e3_rc['theta_read_vs_ctrl_raw_deg']:.1f}°",
        f"{e3_rc['kalman_balancing']['theta_dom_gramian_raw_deg']:.1f}°",
        f"{e3_gh['secondary_w2_auroc']:.3f}",
        f"{e3_gh['erased_mlp_auroc']:.3f}",
    ]
    mlp_lbl = [
        f"{mlp_rc['theta_read_vs_ctrl_raw_deg']:.1f}°",
        f"{mlp_rc['kalman_balancing']['theta_dom_gramian_raw_deg']:.1f}°",
        f"{mlp_gh['secondary_w2_auroc']:.3f}",
        f"{mlp_gh['erased_mlp_auroc']:.3f}",
    ]

    xb = np.arange(len(cats_b))
    wb = 0.35
    r1 = ax2.bar(xb - wb / 2, e3_b, width=wb, color=OI_BLUE, edgecolor=INK, linewidth=0.6)
    r2 = ax2.bar(xb + wb / 2, mlp_b, width=wb, color=OI_VERMILION, edgecolor=INK, linewidth=0.6)

    ax2.axvline(1.5, color=INK, linestyle="-", linewidth=0.65, alpha=0.45)
    ax2.plot([1.5, 3.55], [0.5, 0.5], color=OI_GRAY, linestyle="--", linewidth=0.75)
    ax2.text(1.55, 0.58, "chance", ha="left", va="baseline", fontsize=6.0, color=OI_GRAY)

    for rect, lbl in zip(r1, e3_lbl):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.02, rect.get_height() + 0.028, lbl, ha="center", va="baseline", fontsize=6.2, color=INK)
    for rect, lbl in zip(r2, mlp_lbl):
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.02, rect.get_height() + 0.028, lbl, ha="center", va="baseline", fontsize=6.2, color=INK)

    ax2.set_ylim(0.0, 1.15)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.set_yticklabels(["0°", "22.5°", "45°", "67.5°", "90°"])
    ax2.set_ylabel("Internal Angle (left two)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats_b, fontsize=7.5)
    ax2.set_title("(b) Internal Layer 1: Shear & MLP Recovery", loc="left", pad=6)
    ax2.grid(axis="y", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)

    ax2r = ax2.twinx()
    ax2r.set_ylim(0.0, 1.15)
    ax2r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2r.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax2r.set_ylabel("Erased AUROC (right two)")
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_linewidth(0.8)

    _save_fig(fig, 1)


def generate_fig2(rec: dict[str, Any]) -> None:
    """Fig 2: Pillar 3b FNO Complex Bragg Phase Dominance vs CNN Sign Dominance."""
    p3b = rec["pillar_3b"]
    fno_br = p3b["spectral_fno_1d"]["bragg_spectral_phase_dominance"]
    cnn_br = p3b["spatial_cnn_1d"]["bragg_sign_dominance"]
    fno_nh = p3b["spectral_fno_1d"]["nhse_jacobian_audit"]
    cnn_nh = p3b["spatial_cnn_1d"]["nhse_jacobian_audit"]
    phase_ratio = fno_br["per_mode_phase_dominance_ratio"]
    sign_ratio = cnn_br["sign_dominance_ratio"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.06, 3.15), gridspec_kw={"width_ratios": [1.15, 0.95]})
    fig.subplots_adjust(wspace=0.46)

    fno_labels = [
        "Clean FNO",
        "Keep Phase,\nPerm. Amp (in-k)",
        "Keep Phase,\nFlat Amp (in-k)",
        "Keep Amp,\nPerm. Phase (in-k)",
        "Keep Amp,\nRand. Phase",
        "Keep Phase,\nLayer Flat Amp*",
    ]
    fno_vals = [
        fno_br["clean_mse"],
        fno_br["keep_phase_perm_amp_mse"],
        fno_br["keep_phase_per_mode_flat_amp_mse"],
        fno_br["keep_amp_perm_phase_mse"],
        fno_br["keep_amp_rand_phase_mse"],
        fno_br["keep_phase_flat_amp_mse"],
    ]
    fno_cols = [OI_GREEN, OI_BLUE, OI_SKY, OI_VERMILION, OI_ORANGE, OI_PURPLE]
    y1 = np.arange(len(fno_labels))
    bars1 = ax1.barh(y1, fno_vals, height=0.60, color=fno_cols, edgecolor=INK, linewidth=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-4, 40.0)
    ax1.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1])
    ax1.invert_yaxis()
    ax1.set_yticks(y1)
    ax1.set_yticklabels(fno_labels, fontsize=7.3)
    ax1.set_xlabel("Burgers PDE Test MSE (log scale)")
    ax1.set_title(f"(a) Spectral 1D FNO: {phase_ratio:.2f}× Phase Ratio", loc="left", pad=6)
    ax1.grid(axis="x", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for rect, val in zip(bars1, fno_vals):
        lbl = f"{val:.4f}" if val >= 0.01 else f"{val:.6f}"
        ax1.text(val * 1.22, rect.get_y() + rect.get_height() / 2, lbl, va="center", ha="left", fontsize=6.9, color=INK)

    ax1.annotate(
        f"{phase_ratio:.2f}×\nwithin-k",
        xy=(fno_br["keep_amp_perm_phase_mse"] * 0.95, 2.75),
        xytext=(0.75, 1.35),
        fontsize=7.2,
        color=INK,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.75, "connectionstyle": "arc3,rad=0.2"},
    )
    ax1.text(
        0.00,
        -0.24,
        "*Per-layer global RMS flattening across all k (honest boundary).",
        transform=ax1.transAxes,
        fontsize=6.5,
        color=OI_GRAY,
    )

    cnn_labels = [
        "Clean CNN",
        "Keep Sign,\nFlat Mag.",
        "Keep Sign,\nPerm. Mag.",
        "Keep Mag.,\nPerm. Sign",
        "Keep Mag.,\nRand. Sign",
    ]
    cnn_vals = [
        cnn_br["clean_mse"],
        cnn_br["keep_sign_flat_mag_mse"],
        cnn_br["keep_sign_perm_mag_mse"],
        cnn_br["keep_mag_perm_sign_mse"],
        cnn_br["keep_mag_rand_sign_mse"],
    ]
    cnn_cols = [OI_GREEN, OI_SKY, OI_BLUE, OI_VERMILION, OI_ORANGE]
    y2 = np.arange(len(cnn_labels))
    bars2 = ax2.barh(y2, cnn_vals, height=0.56, color=cnn_cols, edgecolor=INK, linewidth=0.6)
    ax2.set_xscale("log")
    ax2.set_xlim(1e-4, 100.0)
    ax2.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1])
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels(cnn_labels, fontsize=7.3)
    ax2.set_xlabel("Burgers PDE Test MSE (log scale)")
    ax2.set_title(f"(b) Spatial 1D CNN: {sign_ratio:.2f}× Sign Ratio", loc="left", pad=6)
    ax2.grid(axis="x", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for rect, val in zip(bars2, cnn_vals):
        lbl = f"{val:.4f}" if val >= 0.01 else f"{val:.6f}"
        ax2.text(val * 1.22, rect.get_y() + rect.get_height() / 2, lbl, va="center", ha="left", fontsize=6.9, color=INK)

    ax2.text(
        0.98,
        0.96,
        (
            f"Jacobian (FNO vs CNN, n=8)\n"
            f"Comm.: {fno_nh['mean_nhse_non_normality']:.4f} vs {cnn_nh['mean_nhse_non_normality']:.4f}\n"
            f"Kreiss: {fno_nh['mean_kreiss_lower_bound']:.3f} vs {cnn_nh['mean_kreiss_lower_bound']:.3f}\n"
            f"Amp: {fno_nh['mean_transient_amp_ratio']:.3f} vs {cnn_nh['mean_transient_amp_ratio']:.3f}"
        ),
        transform=ax2.transAxes,
        fontsize=6.2,
        ha="right",
        va="top",
        bbox={"boxstyle": "square,pad=0.22", "facecolor": "#F7F7F7", "edgecolor": INK, "linewidth": 0.5},
    )

    _save_fig(fig, 2)


def generate_fig3(rec: dict[str, Any]) -> None:
    """Fig 3: Pillar 4 Layerwise Linear vs SAE Readability & Iterative Ghost Erasure."""
    p4 = rec["pillar_4"]
    a1_sum = p4["axis1_linear_vs_sae_chaotic"]["summary"]
    layers_data = p4["axis1_linear_vs_sae_chaotic"]["per_layer"]
    p4_gh = p4["axis3_ghost_erasure"]["chaotic_regime_erasure"]
    e3_gh = rec["pillar_3a"]["conservative_e3_potential"]["internal_ghost_erasure"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.06, 3.05), gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.subplots_adjust(wspace=0.28)

    ls = [r["layer"] for r in layers_data]
    lin_auc = [r["linear_auroc"] for r in layers_data]
    sae_auc = [r["sae_probe_auroc"] for r in layers_data]
    sgl_auc = [r["best_single_sae_auroc"] for r in layers_data]

    ax1.plot(
        ls,
        lin_auc,
        marker="o",
        markersize=4.5,
        linewidth=1.6,
        color=OI_BLUE,
        label=f"Dense Linear ({a1_sum['mean_linear_auroc']:.3f})",
    )
    ax1.plot(
        ls,
        sae_auc,
        marker="s",
        markersize=4.2,
        linewidth=1.5,
        linestyle="--",
        color=OI_VERMILION,
        label=f"4× TopK SAE ({a1_sum['mean_sae_probe_auroc']:.3f})",
    )
    ax1.plot(
        ls,
        sgl_auc,
        marker="^",
        markersize=4.2,
        linewidth=1.3,
        linestyle=":",
        color=OI_GRAY,
        label=f"Best Single SAE ({a1_sum['mean_best_single_sae_auroc']:.3f})",
    )
    ax1.axhline(0.50, color=OI_GRAY, linestyle="-.", linewidth=0.7)

    ax1.set_xticks(ls)
    ax1.set_xticklabels([f"L{i}" for i in ls])
    ax1.set_ylim(0.38, 1.12)
    ax1.set_yticks([0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax1.set_xlabel("Chronos-T5-Small Encoder Layer")
    ax1.set_ylabel("Held-Out Chaos AUROC")
    ax1.set_title("(a) Linear vs 4× TopK SAE Readability", loc="left", pad=6)
    ax1.grid(axis="y", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.0, framealpha=0.95, borderpad=0.28, handlelength=1.4)

    ks = [0] + [r["erased_rank_k"] for r in p4_gh["iterative_erasure_curve"]]
    ch_curve = [p4_gh["primary_w1_auroc"]] + [
        r["post_erasure_linear_auroc"] for r in p4_gh["iterative_erasure_curve"]
    ]
    e3_curve = [e3_gh["primary_w1_auroc"]] + [
        r["post_erasure_linear_auroc"] for r in e3_gh["iterative_erasure_curve"]
    ]

    ax2.plot(ks, ch_curve, marker="o", markersize=4.5, linewidth=1.6, color=OI_BLUE, label="Chronos L5 Linear")
    ax2.plot(ks, e3_curve, marker="s", markersize=4.2, linewidth=1.4, linestyle="--", color=OI_GREEN, label="E(3) L1 Linear")
    ax2.scatter([1.0], [p4_gh["erased_mlp_auroc"]], marker="D", s=40, color=OI_VERMILION, edgecolor=INK, linewidth=0.7, zorder=5, label="Chronos k=1 MLP")
    ax2.scatter([1.0], [e3_gh["erased_mlp_auroc"]], marker="*", s=65, color=OI_ORANGE, edgecolor=INK, linewidth=0.6, zorder=5, label="E(3) k=1 MLP")
    ax2.axhline(0.50, color=OI_GRAY, linestyle="-.", linewidth=0.7)

    ax2.annotate(
        f"E(3) MLP {e3_gh['erased_mlp_auroc']:.3f}",
        xy=(1.0, e3_gh["erased_mlp_auroc"]),
        xytext=(2.15, 0.90),
        fontsize=6.8,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.65},
    )
    ax2.annotate(
        f"Chronos MLP {p4_gh['erased_mlp_auroc']:.3f}",
        xy=(1.0, p4_gh["erased_mlp_auroc"]),
        xytext=(2.25, 0.78),
        fontsize=6.8,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.65},
    )
    ax2.annotate(
        f"w2 {p4_gh['secondary_w2_auroc']:.3f}",
        xy=(1.0, p4_gh["secondary_w2_auroc"]),
        xytext=(0.05, 0.34),
        fontsize=6.9,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.65},
    )

    ax2.set_xticks(ks)
    ax2.set_xticklabels(["w1", "k=1", "k=2", "k=3", "k=4", "k=5"])
    ax2.set_ylim(0.28, 1.08)
    ax2.set_yticks([0.30, 0.50, 0.70, 0.90, 1.00])
    ax2.set_xlabel("Cumulative Linear Erasure Rank")
    ax2.set_ylabel("Post-Erasure Held-Out AUROC")
    ax2.set_title("(b) MLP Recovery After k=1 Projection", loc="left", pad=6)
    ax2.grid(axis="y", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=6.6, framealpha=0.95, borderpad=0.25, handlelength=1.2)

    _save_fig(fig, 3)


def generate_fig4(rec: dict[str, Any]) -> None:
    """Fig 4: Pillar 4 Commutator Non-Normality Association vs Kreiss Dissociation."""
    p4_nh = rec["pillar_4"]["axis4_nhse_forecast_instability"]
    reg = p4_nh["per_regime_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.06, 3.10), gridspec_kw={"width_ratios": [1.0, 1.1]})
    fig.subplots_adjust(wspace=0.48)

    order = ["harmonic", "damped_pendulum", "driven_growing", "lorenz_chaotic"]
    nice = ["Harmonic", "Damped Pend.", "Growing VdP", "Lorenz Chaos"]
    cols = [OI_SKY, OI_GREEN, OI_ORANGE, OI_VERMILION]
    xs = [reg[k]["mean_nhse_non_normality"] for k in order]
    ys = [reg[k]["mean_forecast_nrmse"] for k in order]

    for xv, yv, lbl, col in zip(xs, ys, nice, cols):
        ax1.scatter([xv], [yv], s=80, color=col, edgecolor=INK, linewidth=0.8, zorder=4)

    offsets = {
        "Harmonic": (0.0014, -0.01),
        "Damped Pend.": (0.0014, 0.08),
        "Growing VdP": (-0.0005, -0.19),
        "Lorenz Chaos": (-0.0018, 0.06),
    }
    ha_map = {
        "Harmonic": "left",
        "Damped Pend.": "left",
        "Growing VdP": "right",
        "Lorenz Chaos": "right",
    }
    for xv, yv, lbl in zip(xs, ys, nice):
        dx, dy = offsets[lbl]
        ax1.text(xv + dx, yv + dy, f"{lbl}\n({yv:.3f})", fontsize=6.9, ha=ha_map[lbl], va="center", color=INK)

    ax1.set_xlim(0.032, 0.062)
    ax1.set_xticks([0.035, 0.040, 0.045, 0.050, 0.055, 0.060])
    ax1.set_ylim(-0.08, 1.35)
    ax1.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax1.set_xlabel("Regime Mean Jacobian Non-Normality N(J)")
    ax1.set_ylabel("Regime Mean 12-Step NRMSE")
    ax1.set_title("(a) 4 Regime Means (Pooled N=28 Below)", loc="left", pad=6)
    ax1.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        0.04,
        0.56,
        (
            f"Pooled (N={p4_nh['n_test_trajectories']} traj.)\n"
            f"Spearman ρ = +{p4_nh['spearman_nhse_vs_forecast_nrmse']:.4f}\n"
            f"(p = {p4_nh['spearman_nhse_p_value']:.5f})"
        ),
        transform=ax1.transAxes,
        fontsize=6.7,
        ha="left",
        va="top",
        bbox={"boxstyle": "square,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": INK, "linewidth": 0.5},
    )

    corr_labels = [
        f"Comm. Pooled (N={p4_nh['n_test_trajectories']})*",
        "Comm.: Growing VdP",
        "Comm.: Lorenz Chaos",
        "Comm.: Harmonic",
        "Comm.: Damped Pend.",
        "Kreiss LB (Pooled)",
        "Trans. Amp (Pooled)",
    ]
    corr_vals = [
        p4_nh["spearman_nhse_vs_forecast_nrmse"],
        reg["driven_growing"]["within_regime_spearman_nhse"],
        reg["lorenz_chaotic"]["within_regime_spearman_nhse"],
        reg["harmonic"]["within_regime_spearman_nhse"],
        reg["damped_pendulum"]["within_regime_spearman_nhse"],
        p4_nh["spearman_kreiss_vs_forecast_nrmse"],
        p4_nh["spearman_transient_amp_vs_forecast_nrmse"],
    ]
    corr_cols = [OI_BLUE, OI_VERMILION, OI_ORANGE, OI_SKY, OI_GREEN, OI_GRAY, "#999999"]
    yb = np.arange(len(corr_labels))

    ax2.barh(yb, corr_vals, height=0.62, color=corr_cols, edgecolor=INK, linewidth=0.6)
    ax2.axvline(0.0, color=INK, linewidth=0.8)
    ax2.axhline(4.5, color=INK, linestyle="--", linewidth=0.65, alpha=0.55)
    ax2.invert_yaxis()
    ax2.set_yticks(yb)
    ax2.set_yticklabels(corr_labels, fontsize=7.1)
    ax2.set_xlim(-0.55, 0.92)
    ax2.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax2.set_xlabel("Spearman ρ vs 12-Step Forecast NRMSE")
    ax2.set_title("(b) Commutator vs Kreiss Rank Corr.", loc="left", pad=6)
    ax2.grid(axis="x", linestyle=":", color="#CCCCCC", linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for idx_y, val in enumerate(corr_vals):
        sign = "+" if val >= 0 else ""
        if val >= 0:
            ax2.text(val + 0.025, idx_y, f"{sign}{val:.3f}", va="center", ha="left", fontsize=6.9, color=INK)
        else:
            ax2.text(val - 0.025, idx_y, f"{val:.3f}", va="center", ha="right", fontsize=6.9, color=INK)

    ax2.text(
        0.00,
        -0.24,
        (
            f"*p = {p4_nh['spearman_nhse_p_value']:.5f}; "
            f"Kreiss p = {p4_nh['spearman_kreiss_p_value']:.3f}, "
            f"Amp p = {p4_nh['spearman_transient_amp_p_value']:.3f}."
        ),
        transform=ax2.transAxes,
        fontsize=6.5,
        color=OI_GRAY,
    )

    _save_fig(fig, 4)


def main() -> None:
    rec, receipts_sha = verify_and_extract_receipts()
    write_generated_macros(rec, receipts_sha)
    write_metadata_and_bib(rec, receipts_sha)
    _configure_mpl()
    generate_fig1(rec)
    generate_fig2(rec)
    generate_fig3(rec)
    generate_fig4(rec)
    print(
        json.dumps(
            {
                "paper_id": PAPER_ID,
                "receipts_sha256": receipts_sha,
                "upstream_canonical_sha256": rec["source_hashes"]["upstream_canonical_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

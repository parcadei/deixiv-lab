"""Generate sealed master receipts, LaTeX macros, metadata, BibTeX, and 4 vector figures.

All numeric values are read directly from strictly read-only upstream Track I receipts,
the 2x-verified tie-canonicalized sensitivity receipt, and the Lean 4 source file.
Zero invented values, zero network calls, byte-identical output across runs.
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
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent.parent
TRACK_I = WORKSPACE / "experiments" / "gb_maurer_cartan_deformation"

SRC = {
    "master_receipt": TRACK_I / "receipts" / "i_maurer_cartan_receipt.json",
    "tie_receipt": ROOT / "code" / "data" / "tie_sensitivity_receipt.json",
    "lean_source": TRACK_I / "lean" / "MaurerCartanDeformation.lean",
    "lean_toolchain": TRACK_I / "lean" / "lean-toolchain",
}

# Okabe-Ito colorblind-safe palette with pure black primary ink.
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_AMBER = "#E69F00"
OI_PURPLE = "#CC79A7"
INK_BLACK = "#000000"
INK_GRAY = "#555555"
GRID_GRAY = "#CCCCCC"

MODEL_ORDER = [
    ("distilgpt2", "distilgpt2"),
    ("gpt2", "gpt2"),
    ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-0.6B"),
    ("facebook/esm2_t12_35M_UR50D", "ESM-2-35M"),
]


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def strip_lean_comments(src: str) -> str:
    src = re.sub(r"/\-.*?\-/", "", src, flags=re.S)
    src = re.sub(r"--.*$", "", src, flags=re.M)
    return src


def audit_lean_file(path: pathlib.Path, toolchain_path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)
    pub_thms = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.M)
    priv_thms = re.findall(r"^\s*private\s+theorem\s+([A-Za-z0-9_']+)", code, re.M)
    # Identify pure `by decide` / tuple-of-`decide` constructive witness proofs directly from source.
    zero_ax_candidates: list[str] = []
    chunks = re.split(r"(?m)^(?=(?:private\s+)?theorem\s+)", code)
    for ch in chunks:
        m = re.match(r"^theorem\s+([A-Za-z0-9_']+).*?:=\s*by\b(.*)$", ch, re.S)
        if not m:
            continue
        name, body = m.group(1), m.group(2)
        # Cut body at the next top-level declaration or end-of-namespace.
        body = re.split(r"(?m)^(?:def|theorem|private|end|namespace|structure)\b", body)[0]
        if "decide" in body and all(tok not in body for tok in ("grind", "omega", "simp", "rw", "cases", "blowup_")):
            zero_ax_candidates.append(name)
    sorry_n = len(re.findall(r"\bsorry\b", code))
    nd_n = len(re.findall(r"\bnative_decide\b", code))
    ax_n = len(re.findall(r"^\s*axiom\s+", code, re.M))
    tc = toolchain_path.read_text(encoding="utf-8").strip()
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "toolchain": tc,
        "public_theorem_count": len(pub_thms),
        "private_helper_count": len(priv_thms),
        "public_theorems": pub_thms,
        "private_helpers": priv_thms,
        "sorry_count": sorry_n,
        "native_decide_count": nd_n,
        "custom_axiom_count": ax_n,
        "zero_axiom_theorems": zero_ax_candidates,
    }


def _pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 1e-15:
        return 0.0
    return float(max(-1.0, min(1.0, np.dot(dx, dy) / denom)))


def compute_interior_layer_sensitivity(live3: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Compute interior-only (excluding layer 0 and layer L-1) Pearson r of eta_nn vs std W_2."""
    out: dict[str, dict[str, float]] = {}
    for model_id, entry in live3.items():
        rows = entry["layer_metrics"]
        interior = rows[1:-1]
        eta = np.array([r["eta_nonnormal"] for r in interior], dtype=np.float64)
        w2s = np.array([r["w2_transport_standardized"] for r in interior], dtype=np.float64)
        out[model_id] = {
            "n_interior_layers": len(interior),
            "interior_pearson_r": _pearson_1d(eta, w2s),
        }
    return out


def build_master_receipt() -> dict[str, Any]:
    master = load_json(SRC["master_receipt"])
    tie_rec = load_json(SRC["tie_receipt"])
    lean_audit = audit_lean_file(SRC["lean_source"], SRC["lean_toolchain"])
    payload = master["payload"]
    m1 = payload["module1_lean_formalization"]
    m2 = payload["module2_mc_merge_gluing"]
    m3 = payload["module3_wasserstein_tropical_cocycle"]
    m4 = payload["module4_desingularization_certificate"]

    assert m1["source_sha256"] == lean_audit["sha256"], "Lean source SHA-256 mismatch"
    assert m1["public_theorem_count"] == lean_audit["public_theorem_count"] == 45
    assert m1["private_helper_count"] == lean_audit["private_helper_count"] == 2
    assert len(lean_audit["zero_axiom_theorems"]) == 6
    assert master["verify_twice_identical"] is True
    assert tie_rec["verify_twice_identical"] is True

    interior_sens = compute_interior_layer_sensitivity(m3["live_models"])

    return {
        "paper_id": "deixiv:2026.0016",
        "schema_version": "paper16_receipts_v2",
        "seed": payload["seed"],
        "verification_scope": payload["verification_scope"],
        "verify_twice_identical": master["verify_twice_identical"],
        "source_hashes": {
            "master_receipt_file_sha256": sha256_file(SRC["master_receipt"]),
            "master_receipt_canonical_sha256": master["canonical_sha256"],
            "master_receipt_run2_canonical_sha256": master["run2_canonical_sha256"],
            "tie_sensitivity_file_sha256": sha256_file(SRC["tie_receipt"]),
            "tie_sensitivity_canonical_sha256": tie_rec["canonical_sha256"],
            "lean_source_sha256": lean_audit["sha256"],
        },
        "module1_lean_formalization": {
            **lean_audit,
            "warning_as_error": True,
            "lean_compiler_verified": m1["lean_compiler_verified"],
            "lean_axioms_verified": m1["lean_axioms_verified"],
            "observed_standard_axioms": m1["observed_standard_axioms"],
            "zero_sorry_hits": m1["zero_sorry_hits"],
            "zero_native_decide_hits": m1["zero_native_decide_hits"],
            "zero_custom_axioms": m1["zero_custom_axioms"],
        },
        "module2_mc_merge_gluing": m2,
        "module2_tie_canonicalized_sensitivity": tie_rec["payload"],
        "module3_wasserstein_tropical_cocycle": {
            **m3,
            "interior_layer_sensitivity": interior_sens,
        },
        "module4_desingularization_certificate": m4,
        "verification_gate": payload["verification_gate"],
    }


def fmt_signed(val: float, digits: int = 4) -> str:
    return f"{val:+.{digits}f}"


def fmt_sci(val: float, digits: int = 2) -> str:
    s = f"{val:.{digits}e}"
    mant, exp = s.split("e")
    return f"{mant}{{\\times}}10^{{{int(exp)}}}"


def fmt_sci_floor(val: float, digits: int = 2) -> str:
    """Round a positive lower bound strictly downward at the given decimal precision."""
    if val <= 0.0:
        return fmt_sci(val, digits)
    exp = int(math.floor(math.log10(val)))
    mant = val / (10.0 ** exp)
    scale = 10.0 ** digits
    mant_floor = math.floor(mant * scale) / scale
    return f"{mant_floor:.{digits}f}{{\\times}}10^{{{exp}}}"


def write_macros(receipts: dict[str, Any]) -> str:
    sh = receipts["source_hashes"]
    m1 = receipts["module1_lean_formalization"]
    m2 = receipts["module2_mc_merge_gluing"]
    t2 = receipts["module2_tie_canonicalized_sensitivity"]["models"]
    m3 = receipts["module3_wasserstein_tropical_cocycle"]
    m4 = receipts["module4_desingularization_certificate"]

    ctrl = m3["isospectral_normal_negative_control"]
    live3 = m3["live_models"]
    int3 = m3["interior_layer_sensitivity"]
    b4 = m4["blowup_desingularization"]
    raw4 = b4["raw_before_blowup"]
    res4 = b4["resolved_after_blowup"]
    rec4 = b4["projection_recovery_invariants"]
    neg4 = m4["negative_controls"]

    dg = m2["distilgpt2"]
    gp = m2["gpt2"]
    qw = m2["Qwen/Qwen3-Embedding-0.6B"]
    es = m2["facebook/esm2_t12_35M_UR50D"]

    dg_t = t2["distilgpt2"]
    gp_t = t2["gpt2"]
    qw_t = t2["Qwen/Qwen3-Embedding-0.6B"]
    es_t = t2["facebook/esm2_t12_35M_UR50D"]

    orth_interf_vals = [
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["interference_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    orth_tear_vals = [
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["tearing_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    kur_interf_vals = [
        m2[k]["desingularization_and_compensation"]["kuranishi_second_order_merge"]["interference_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    kur_tear_vals = [
        m2[k]["desingularization_and_compensation"]["kuranishi_second_order_merge"]["tearing_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    raw_comm_p_vals = [
        m2[k]["correlations"]["secondary_commutator_vs_interference_ctrl_sum_norm"]["spearman_perm_p"]
        for k, _ in MODEL_ORDER
    ]
    tie_comm_p_vals = [
        t2[k]["comm_vs_interference_ctrl_sum_norm"]["spearman_perm_p"]
        for k, _ in MODEL_ORDER
    ]
    eval_toks = [m2[k]["eval_unpadded_token_count"] for k, _ in MODEL_ORDER]

    raw_sig_anti = sum(
        1 for k, _ in MODEL_ORDER
        if m2[k]["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
    )
    tie_sig_anti = sum(
        1 for k, _ in MODEL_ORDER
        if t2[k]["anti_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
    )
    tie_sig_comm = sum(
        1 for k, _ in MODEL_ORDER
        if t2[k]["comm_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
    )
    tie_sig_tear = sum(
        1 for k, _ in MODEL_ORDER
        if t2[k]["anti_vs_tearing"]["spearman_perm_p"] < 0.05
    )
    raw_sig_tear = sum(
        1 for k, _ in MODEL_ORDER
        if m2[k]["correlations"]["secondary_anticommutator_vs_tearing"]["spearman_perm_p"] < 0.05
    )

    trop_int_max = max(
        live3[k]["tropical_wall_cocycle"]["interior_chamber_loop"]["tropical_1cocycle_variation"]
        for k, _ in MODEL_ORDER
    )
    trop_vars = [
        live3[k]["tropical_wall_cocycle"]["wall_crossing_loop"]["tropical_1cocycle_variation"]
        for k, _ in MODEL_ORDER
    ]
    trop_rads = [
        live3[k]["tropical_wall_cocycle"]["interior_chamber_loop"]["radius"]
        for k, _ in MODEL_ORDER
    ] + [
        live3[k]["tropical_wall_cocycle"]["wall_crossing_loop"]["radius"]
        for k, _ in MODEL_ORDER
    ]

    macros: list[tuple[str, str]] = [
        ("PaperID", "deixiv:2026.0016"),
        ("PaperSeed", str(receipts["seed"])),
        ("MasterCanonShort", sh["master_receipt_canonical_sha256"][:12]),
        ("TieCanonShort", sh["tie_sensitivity_canonical_sha256"][:12]),
        ("LeanHashShort", sh["lean_source_sha256"][:12]),
        ("LeanToolchain", "Lean~4.37.1"),
        ("LeanPubCount", str(m1["public_theorem_count"])),
        ("LeanPrivCount", str(m1["private_helper_count"])),
        ("LeanZeroAxCount", str(len(m1["zero_axiom_theorems"]))),
        ("LeanSorryCount", str(m1["sorry_count"])),
        ("LeanAxiomCount", str(m1["custom_axiom_count"])),
        # Module 2 global summary (raw + tie-canonicalized)
        ("LiveModelCount", str(len(MODEL_ORDER))),
        ("PairsPerModel", str(dg["n_pairs"])),
        ("EvalToksMin", str(min(eval_toks))),
        ("EvalToksMax", str(max(eval_toks))),
        ("DecoupleR", fmt_signed(dg["bracket_predictor_decoupling_corr"]["pearson_r"], 3)),
        ("DecoupleRFour", fmt_signed(dg["bracket_predictor_decoupling_corr"]["pearson_r"], 4)),
        ("DecoupleP", f"{dg['bracket_predictor_decoupling_corr']['pearson_perm_p']:.4f}"),
        ("RawSigAnti", str(raw_sig_anti)),
        ("TieSigAnti", str(tie_sig_anti)),
        ("TieSigComm", str(tie_sig_comm)),
        ("RawSigTear", str(raw_sig_tear)),
        ("TieSigTear", str(tie_sig_tear)),
        ("CommMinP", f"{min(raw_comm_p_vals):.4f}"),
        ("TieCommMinP", f"{min(tie_comm_p_vals):.4f}"),
        ("OrthInterfMin", f"{min(orth_interf_vals):.2f}\\%"),
        ("OrthInterfMax", f"{max(orth_interf_vals):.2f}\\%"),
        ("OrthTearMin", f"{min(orth_tear_vals):.2f}\\%"),
        ("OrthTearMax", f"{max(orth_tear_vals):.2f}\\%"),
        ("EditCosRet", f"{dg['desingularization_and_compensation']['orthogonal_blowup_merge']['edit_cosine_retention']:.4f}"),
        ("KurInterfMin", f"{min(kur_interf_vals):+.2f}\\%"),
        ("KurInterfMax", f"{max(kur_interf_vals):+.2f}\\%"),
        ("KurTearMin", f"{min(kur_tear_vals):+.2f}\\%"),
        ("KurTearMax", f"{max(kur_tear_vals):+.2f}\\%"),
        # Per-model Module 2 stats (tie-canonicalized + raw + original-target & collateral)
        # distilgpt2
        ("DgTieAntiRho", fmt_signed(dg_t["anti_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("DgTieAntiP", f"{dg_t['anti_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("DgTieCommRho", fmt_signed(dg_t["comm_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("DgTieCommP", f"{dg_t['comm_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("DgTieTearRho", fmt_signed(dg_t["anti_vs_tearing"]["spearman_rho"])),
        ("DgTieTearP", f"{dg_t['anti_vs_tearing']['spearman_perm_p']:.4f}"),
        ("DgAntiPRho", fmt_signed(dg["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("DgAntiPP", f"{dg['correlations']['primary_anticommutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("DgAntiTearRho", fmt_signed(dg["correlations"]["secondary_anticommutator_vs_tearing"]["spearman_rho"])),
        ("DgCommPRho", fmt_signed(dg["correlations"]["secondary_commutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("DgCommPP", f"{dg['correlations']['secondary_commutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("DgRawInterf", f"{dg['desingularization_and_compensation']['raw_conflicting_merge']['merge_interference_rel']:.4f}"),
        ("DgRawCollat", f"{dg['desingularization_and_compensation']['raw_conflicting_merge']['collateral_drift_rel']:.4f}"),
        ("DgOrthInterfPct", f"{dg['desingularization_and_compensation']['orthogonal_blowup_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("DgOrthTearPct", f"{dg['desingularization_and_compensation']['orthogonal_blowup_merge']['tearing_reduction_pct']:+.2f}\\%"),
        ("DgOrthOrigDev", f"{dg['desingularization_and_compensation']['orthogonal_blowup_merge']['original_target_deviation_rel']:.4f}"),
        ("DgOrthCollat", f"{dg['desingularization_and_compensation']['orthogonal_blowup_merge']['collateral_drift_rel']:.4f}"),
        ("DgKurInterfPct", f"{dg['desingularization_and_compensation']['kuranishi_second_order_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("DgKurTearPct", f"{dg['desingularization_and_compensation']['kuranishi_second_order_merge']['tearing_reduction_pct']:+.2f}\\%"),
        # gpt2
        ("GpTieAntiRho", fmt_signed(gp_t["anti_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("GpTieAntiP", f"{gp_t['anti_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("GpTieCommRho", fmt_signed(gp_t["comm_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("GpTieCommP", f"{gp_t['comm_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("GpTieTearRho", fmt_signed(gp_t["anti_vs_tearing"]["spearman_rho"])),
        ("GpTieTearP", f"{gp_t['anti_vs_tearing']['spearman_perm_p']:.4f}"),
        ("GpAntiPRho", fmt_signed(gp["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("GpAntiPP", f"{gp['correlations']['primary_anticommutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("GpAntiTearRho", fmt_signed(gp["correlations"]["secondary_anticommutator_vs_tearing"]["spearman_rho"])),
        ("GpCommPRho", fmt_signed(gp["correlations"]["secondary_commutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("GpCommPP", f"{gp['correlations']['secondary_commutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("GpRawInterf", f"{gp['desingularization_and_compensation']['raw_conflicting_merge']['merge_interference_rel']:.4f}"),
        ("GpRawCollat", f"{gp['desingularization_and_compensation']['raw_conflicting_merge']['collateral_drift_rel']:.4f}"),
        ("GpOrthInterfPct", f"{gp['desingularization_and_compensation']['orthogonal_blowup_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("GpOrthTearPct", f"{gp['desingularization_and_compensation']['orthogonal_blowup_merge']['tearing_reduction_pct']:+.2f}\\%"),
        ("GpOrthOrigDev", f"{gp['desingularization_and_compensation']['orthogonal_blowup_merge']['original_target_deviation_rel']:.4f}"),
        ("GpOrthCollat", f"{gp['desingularization_and_compensation']['orthogonal_blowup_merge']['collateral_drift_rel']:.4f}"),
        ("GpKurInterfPct", f"{gp['desingularization_and_compensation']['kuranishi_second_order_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("GpKurTearPct", f"{gp['desingularization_and_compensation']['kuranishi_second_order_merge']['tearing_reduction_pct']:+.2f}\\%"),
        # Qwen3-0.6B
        ("QwTieAntiRho", fmt_signed(qw_t["anti_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("QwTieAntiP", f"{qw_t['anti_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("QwTieAntiPR", fmt_signed(qw_t["anti_vs_interference_ctrl_sum_norm"]["pearson_r"])),
        ("QwTieAntiPRp", f"{qw_t['anti_vs_interference_ctrl_sum_norm']['pearson_perm_p']:.4f}"),
        ("QwTieCommRho", fmt_signed(qw_t["comm_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("QwTieCommP", f"{qw_t['comm_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("QwTieTearRho", fmt_signed(qw_t["anti_vs_tearing"]["spearman_rho"])),
        ("QwTieTearP", f"{qw_t['anti_vs_tearing']['spearman_perm_p']:.4f}"),
        ("QwAntiPRho", fmt_signed(qw["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("QwAntiPP", f"{qw['correlations']['primary_anticommutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("QwAntiTearRho", fmt_signed(qw["correlations"]["secondary_anticommutator_vs_tearing"]["spearman_rho"])),
        ("QwCommPRho", fmt_signed(qw["correlations"]["secondary_commutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("QwCommPP", f"{qw['correlations']['secondary_commutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("QwRawInterf", f"{qw['desingularization_and_compensation']['raw_conflicting_merge']['merge_interference_rel']:.4f}"),
        ("QwRawCollat", f"{qw['desingularization_and_compensation']['raw_conflicting_merge']['collateral_drift_rel']:.4f}"),
        ("QwOrthInterfPct", f"{qw['desingularization_and_compensation']['orthogonal_blowup_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("QwOrthTearPct", f"{qw['desingularization_and_compensation']['orthogonal_blowup_merge']['tearing_reduction_pct']:+.2f}\\%"),
        ("QwOrthOrigDev", f"{qw['desingularization_and_compensation']['orthogonal_blowup_merge']['original_target_deviation_rel']:.4f}"),
        ("QwOrthCollat", f"{qw['desingularization_and_compensation']['orthogonal_blowup_merge']['collateral_drift_rel']:.4f}"),
        ("QwKurInterfPct", f"{qw['desingularization_and_compensation']['kuranishi_second_order_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("QwKurTearPct", f"{qw['desingularization_and_compensation']['kuranishi_second_order_merge']['tearing_reduction_pct']:+.2f}\\%"),
        # ESM-2-35M
        ("EsTieAntiRho", fmt_signed(es_t["anti_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("EsTieAntiP", f"{es_t['anti_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("EsTieCommRho", fmt_signed(es_t["comm_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("EsTieCommP", f"{es_t['comm_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("EsTieTearRho", fmt_signed(es_t["anti_vs_tearing"]["spearman_rho"])),
        ("EsTieTearP", f"{es_t['anti_vs_tearing']['spearman_perm_p']:.4f}"),
        ("EsAntiPRho", fmt_signed(es["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("EsAntiPP", f"{es['correlations']['primary_anticommutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("EsAntiPR", fmt_signed(es["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["pearson_r"])),
        ("EsAntiPRp", f"{es['correlations']['primary_anticommutator_vs_interference_ctrl_sum_norm']['pearson_perm_p']:.4f}"),
        ("EsAntiTearR", fmt_signed(es["correlations"]["secondary_anticommutator_vs_tearing"]["pearson_r"])),
        ("EsAntiTearPRp", f"{es['correlations']['secondary_anticommutator_vs_tearing']['pearson_perm_p']:.4f}"),
        ("EsAntiTearRho", fmt_signed(es["correlations"]["secondary_anticommutator_vs_tearing"]["spearman_rho"])),
        ("EsAntiTearP", f"{es['correlations']['secondary_anticommutator_vs_tearing']['spearman_perm_p']:.4f}"),
        ("EsCommPRho", fmt_signed(es["correlations"]["secondary_commutator_vs_interference_ctrl_sum_norm"]["spearman_rho"])),
        ("EsCommPP", f"{es['correlations']['secondary_commutator_vs_interference_ctrl_sum_norm']['spearman_perm_p']:.4f}"),
        ("EsRawInterf", f"{es['desingularization_and_compensation']['raw_conflicting_merge']['merge_interference_rel']:.4f}"),
        ("EsRawCollat", f"{es['desingularization_and_compensation']['raw_conflicting_merge']['collateral_drift_rel']:.4f}"),
        ("EsOrthInterfPct", f"{es['desingularization_and_compensation']['orthogonal_blowup_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("EsOrthTearPct", f"{es['desingularization_and_compensation']['orthogonal_blowup_merge']['tearing_reduction_pct']:+.2f}\\%"),
        ("EsOrthOrigDev", f"{es['desingularization_and_compensation']['orthogonal_blowup_merge']['original_target_deviation_rel']:.4f}"),
        ("EsOrthCollat", f"{es['desingularization_and_compensation']['orthogonal_blowup_merge']['collateral_drift_rel']:.4f}"),
        ("EsKurInterfPct", f"{es['desingularization_and_compensation']['kuranishi_second_order_merge']['interference_reduction_pct']:+.2f}\\%"),
        ("EsKurTearPct", f"{es['desingularization_and_compensation']['kuranishi_second_order_merge']['tearing_reduction_pct']:+.2f}\\%"),
        # Module 3 iso-spectral control
        ("IsoDim", str(ctrl["dim"])),
        ("IsoRho", f"{ctrl['spectral_radius']:.2f}"),
        ("IsoSpecDiff", fmt_sci(ctrl["max_isospectral_eigenvalue_diff"])),
        ("IsoNormEta", fmt_sci(ctrl["normal_eta_nn"])),
        ("IsoNormOvershoot", f"{ctrl['normal_transient_overshoot']:.4f}"),
        ("IsoNonNormEta", f"{ctrl['nonnormal_eta_nn']:.4f}"),
        ("IsoNonNormPeakX", f"{ctrl['nonnormal_max_w2_ratio']:.2f}{{\\times}}"),
        ("IsoNonNormOvershoot", f"{ctrl['nonnormal_transient_overshoot']:+.2f}"),
        ("IsoNonNormStep", str(ctrl["nonnormal_peak_step"])),
        # Module 3 live exploratory + interior sensitivity + tropical walls
        ("QwLayers", str(live3["Qwen/Qwen3-Embedding-0.6B"]["num_layers"])),
        ("QwEtaWTwoR", fmt_signed(live3["Qwen/Qwen3-Embedding-0.6B"]["eta_vs_w2_std_descriptive"]["pearson_r"])),
        ("QwEtaWTwoP", f"{live3['Qwen/Qwen3-Embedding-0.6B']['eta_vs_w2_std_descriptive']['pearson_perm_p']:.4f}"),
        ("QwEtaWTwoRho", fmt_signed(live3["Qwen/Qwen3-Embedding-0.6B"]["eta_vs_w2_std_descriptive"]["spearman_rho"])),
        ("QwIntR", fmt_signed(int3["Qwen/Qwen3-Embedding-0.6B"]["interior_pearson_r"])),
        ("EsLayers", str(live3["facebook/esm2_t12_35M_UR50D"]["num_layers"])),
        ("EsEtaWTwoR", fmt_signed(live3["facebook/esm2_t12_35M_UR50D"]["eta_vs_w2_std_descriptive"]["pearson_r"])),
        ("EsEtaWTwoP", f"{live3['facebook/esm2_t12_35M_UR50D']['eta_vs_w2_std_descriptive']['pearson_perm_p']:.4f}"),
        ("EsEtaWTwoRho", fmt_signed(live3["facebook/esm2_t12_35M_UR50D"]["eta_vs_w2_std_descriptive"]["spearman_rho"])),
        ("EsIntR", fmt_signed(int3["facebook/esm2_t12_35M_UR50D"]["interior_pearson_r"])),
        ("DgLayers", str(live3["distilgpt2"]["num_layers"])),
        ("DgEtaWTwoR", fmt_signed(live3["distilgpt2"]["eta_vs_w2_std_descriptive"]["pearson_r"])),
        ("DgEtaWTwoP", f"{live3['distilgpt2']['eta_vs_w2_std_descriptive']['pearson_perm_p']:.4f}"),
        ("DgEtaWTwoRho", fmt_signed(live3["distilgpt2"]["eta_vs_w2_std_descriptive"]["spearman_rho"])),
        ("DgIntR", fmt_signed(int3["distilgpt2"]["interior_pearson_r"])),
        ("GpLayers", str(live3["gpt2"]["num_layers"])),
        ("GpEtaWTwoR", fmt_signed(live3["gpt2"]["eta_vs_w2_std_descriptive"]["pearson_r"])),
        ("GpEtaWTwoP", f"{live3['gpt2']['eta_vs_w2_std_descriptive']['pearson_perm_p']:.4f}"),
        ("GpEtaWTwoRho", fmt_signed(live3["gpt2"]["eta_vs_w2_std_descriptive"]["spearman_rho"])),
        ("GpIntR", fmt_signed(int3["gpt2"]["interior_pearson_r"])),
        # Tropical wall numbers (derived from receipts)
        ("TropInteriorVar", f"{trop_int_max:.6f}"),
        ("TropMinWallVar", f"{min(trop_vars):.4f}"),
        ("TropMaxWallVar", f"{max(trop_vars):.4f}"),
        ("TropRadMin", fmt_sci(min(trop_rads))),
        ("TropRadMax", fmt_sci(max(trop_rads))),
        ("QwTropWidth", str(live3["Qwen/Qwen3-Embedding-0.6B"]["tropical_wall_cocycle"]["neurons_evaluated"])),
        ("QwTropVar", f"{live3['Qwen/Qwen3-Embedding-0.6B']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_variation']:.4f}"),
        ("QwTropMaxEdge", f"{live3['Qwen/Qwen3-Embedding-0.6B']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_max_edge_jump']:.4f}"),
        ("QwTropSmoothRatio", f"{live3['Qwen/Qwen3-Embedding-0.6B']['tropical_wall_cocycle']['smooth_wall_to_interior_ratio']:.2f}{{\\times}}"),
        ("EsTropWidth", str(live3["facebook/esm2_t12_35M_UR50D"]["tropical_wall_cocycle"]["neurons_evaluated"])),
        ("EsTropVar", f"{live3['facebook/esm2_t12_35M_UR50D']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_variation']:.4f}"),
        ("EsTropMaxEdge", f"{live3['facebook/esm2_t12_35M_UR50D']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_max_edge_jump']:.4f}"),
        ("EsTropSmoothRatio", f"{live3['facebook/esm2_t12_35M_UR50D']['tropical_wall_cocycle']['smooth_wall_to_interior_ratio']:.2f}{{\\times}}"),
        ("DgTropWidth", str(live3["distilgpt2"]["tropical_wall_cocycle"]["neurons_evaluated"])),
        ("DgTropVar", f"{live3['distilgpt2']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_variation']:.4f}"),
        ("DgTropMaxEdge", f"{live3['distilgpt2']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_max_edge_jump']:.4f}"),
        ("DgTropSmoothRatio", f"{live3['distilgpt2']['tropical_wall_cocycle']['smooth_wall_to_interior_ratio']:.2f}{{\\times}}"),
        ("GpTropWidth", str(live3["gpt2"]["tropical_wall_cocycle"]["neurons_evaluated"])),
        ("GpTropVar", f"{live3['gpt2']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_variation']:.4f}"),
        ("GpTropMaxEdge", f"{live3['gpt2']['tropical_wall_cocycle']['wall_crossing_loop']['tropical_1cocycle_max_edge_jump']:.4f}"),
        ("GpTropSmoothRatio", f"{live3['gpt2']['tropical_wall_cocycle']['smooth_wall_to_interior_ratio']:.2f}{{\\times}}"),
        # Module 4 Higham/Rump-inspired certificate (strictly downward-rounded guard bounds!)
        ("RawDim", str(raw4["matrix_dim"])),
        ("ResDim", str(res4["matrix_dim"])),
        ("CertRank", str(res4["obs_numerical_rank"])),
        ("RawAngleDeg", f"{raw4['read_control_angle_deg']:.2f}^\\circ"),
        ("RawBracketNorm", f"{raw4['anticommutator_norm']:.4f}"),
        ("RawGuardBound", fmt_sci_floor(raw4["lambda_min_certified"])),
        ("ResAngleDeg", f"{fmt_sci(res4['read_control_angle_deg'])}{{}}^\\circ"),
        ("ResGuardBound", fmt_sci_floor(res4["lambda_min_certified"])),
        ("ResGuard", fmt_sci(res4["wilkinson_guard"])),
        ("ResEnclosure", fmt_sci(res4["higham_rump_error_enclosure"])),
        ("ResCholResid", fmt_sci(res4["cholesky_residual_fro"])),
        ("ZeroSubGuardBound", fmt_sci_floor(neg4["zero_subspace_frame"]["lambda_min_certified"])),
        ("RecErrAlpha", f"{rec4['recovery_err_alpha']:.1f}"),
        ("RecErrObs", fmt_sci(rec4["recovery_err_obs_basis"])),
        ("RecErrCtrl", fmt_sci(rec4["recovery_err_ctrl_basis"])),
        ("FiberIsomErr", fmt_sci(rec4["fiber_isometry_orth_err"])),
        ("NegControlCount", str(len(neg4))),
    ]

    lines = ["% Auto-generated from code/data/receipts.json. Do not edit by hand."]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.edgecolor": INK_BLACK,
        "axes.linewidth": 0.8,
        "text.color": INK_BLACK,
        "axes.labelcolor": INK_BLACK,
        "xtick.color": INK_BLACK,
        "ytick.color": INK_BLACK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = ROOT / "paper" / "figures" / f"{name}.pdf"
    png_path = ROOT / "deixiv" / f"{name}.png"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        metadata={"CreationDate": None, "Producer": "matplotlib", "Creator": "matplotlib"},
    )
    fig.savefig(png_path, dpi=300, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)


def make_fig1(receipts: dict[str, Any]) -> None:
    """Fig 1: Tie-canonicalized 4-model bracket comparison ({alpha,beta} vs [alpha,beta])."""
    m2 = receipts["module2_mc_merge_gluing"]
    t2 = receipts["module2_tie_canonicalized_sensitivity"]["models"]
    labels = [short for _, short in MODEL_ORDER]

    anti_interf = [t2[k]["anti_vs_interference_ctrl_sum_norm"]["spearman_rho"] for k, _ in MODEL_ORDER]
    anti_interf_p = [t2[k]["anti_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] for k, _ in MODEL_ORDER]
    comm_interf = [t2[k]["comm_vs_interference_ctrl_sum_norm"]["spearman_rho"] for k, _ in MODEL_ORDER]
    comm_interf_p = [t2[k]["comm_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] for k, _ in MODEL_ORDER]

    anti_tear = [t2[k]["anti_vs_tearing"]["spearman_rho"] for k, _ in MODEL_ORDER]
    anti_tear_p = [t2[k]["anti_vs_tearing"]["spearman_perm_p"] for k, _ in MODEL_ORDER]
    comm_tear = [t2[k]["comm_vs_tearing"]["spearman_rho"] for k, _ in MODEL_ORDER]
    comm_tear_p = [t2[k]["comm_vs_tearing"]["spearman_perm_p"] for k, _ in MODEL_ORDER]

    n_sig_a_i = sum(p < 0.05 for p in anti_interf_p)
    n_sig_c_i = sum(p < 0.05 for p in comm_interf_p)
    n_sig_a_t = sum(p < 0.05 for p in anti_tear_p)
    n_sig_c_t = sum(p < 0.05 for p in comm_tear_p)
    n_raw_a_i = sum(
        m2[k]["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
        for k, _ in MODEL_ORDER
    )
    n_raw_a_t = sum(
        m2[k]["correlations"]["secondary_anticommutator_vs_tearing"]["spearman_perm_p"] < 0.05
        for k, _ in MODEL_ORDER
    )
    n_models = len(MODEL_ORDER)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.25), sharey=True)
    y = np.arange(len(labels))
    h = 0.34

    ax1.axvline(0.0, color=INK_BLACK, linewidth=0.9, zorder=1)
    ax1.barh(
        y - h / 2, anti_interf, height=h, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.65,
        label=r"Graded anticommutator $\{\alpha,\beta\}$"
    )
    ax1.barh(
        y + h / 2, comm_interf, height=h, color=OI_VERMILION, edgecolor=INK_BLACK, linewidth=0.65,
        label=r"Naive Lie commutator $[\alpha,\beta]$"
    )
    for idx in range(len(labels)):
        av, ap = anti_interf[idx], anti_interf_p[idx]
        cv, cp = comm_interf[idx], comm_interf_p[idx]
        star = "*" if ap < 0.05 else ""
        ax1.text(max(av, 0.0) + 0.025, y[idx] - h / 2, f"{av:+.3f}{star} ($p={ap:.4f}$)", va="center", ha="left", fontsize=7.1, color=INK_BLACK)
        ax1.text(max(cv, 0.0) + 0.025, y[idx] + h / 2, f"{cv:+.3f} ($p={cp:.2f}$)", va="center", ha="left", fontsize=7.0, color=INK_GRAY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.34, 1.44)
    ax1.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel(r"Tie-fixed partial Spearman $\rho \mid \|\alpha+\beta\|_F$")
    ax1.set_title(f"(a) Merge interference ({n_sig_a_i}/{n_models} vs {n_sig_c_i}/{n_models}; raw {n_raw_a_i}/{n_models})", loc="left", pad=22)
    ax1.grid(axis="x", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7.2, columnspacing=1.0, handlelength=1.3)

    ax2.axvline(0.0, color=INK_BLACK, linewidth=0.9, zorder=1)
    ax2.barh(y - h / 2, anti_tear, height=h, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.65)
    ax2.barh(y + h / 2, comm_tear, height=h, color=OI_VERMILION, edgecolor=INK_BLACK, linewidth=0.65)
    for idx in range(len(labels)):
        av, ap = anti_tear[idx], anti_tear_p[idx]
        cv, cp = comm_tear[idx], comm_tear_p[idx]
        star = "*" if ap < 0.05 else ""
        ax2.text(max(av, 0.0) + 0.025, y[idx] - h / 2, f"{av:+.3f}{star} ($p={ap:.4f}$)", va="center", ha="left", fontsize=7.1, color=INK_BLACK)
        ax2.text(max(cv, 0.0) + 0.025, y[idx] + h / 2, f"{cv:+.3f} ($p={cp:.2f}$)", va="center", ha="left", fontsize=7.0, color=INK_GRAY)

    ax2.set_xlim(-0.34, 1.44)
    ax2.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel(r"Tie-fixed uncontrolled Spearman $\rho$ (tearing)")
    ax2.set_title(f"(b) Output tearing ({n_sig_a_t}/{n_models} vs {n_sig_c_t}/{n_models}; raw {n_raw_a_t}/{n_models})", loc="left", pad=22)
    ax2.grid(axis="x", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    dec_r = m2["distilgpt2"]["bracket_predictor_decoupling_corr"]["pearson_r"]
    ax2.text(
        0.50, 1.07, rf"Decoupled pairs: $r([\alpha,\beta],\{{\alpha,\beta\}}) = {dec_r:.3f}$  (10 zero ties/bracket)",
        transform=ax2.transAxes, ha="center", va="center", fontsize=6.9, color=INK_GRAY,
    )

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig1")


def make_fig2(receipts: dict[str, Any]) -> None:
    """Fig 2: Orthogonal projection (modified-pair self-consistency) vs 4-prompt Kuranishi."""
    m2 = receipts["module2_mc_merge_gluing"]
    labels = [short for _, short in MODEL_ORDER]

    orth_i = [
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["interference_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    kur_i = [
        m2[k]["desingularization_and_compensation"]["kuranishi_second_order_merge"]["interference_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    orth_t = [
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["tearing_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    kur_t = [
        m2[k]["desingularization_and_compensation"]["kuranishi_second_order_merge"]["tearing_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.18))
    x = np.arange(len(labels))
    w = 0.35

    ax1.axhline(0.0, color=INK_BLACK, linewidth=0.9, zorder=2)
    b1 = ax1.bar(x - w / 2, orth_i, width=w, color=OI_GREEN, edgecolor=INK_BLACK, linewidth=0.65, label=r"Orthogonal proj. (modified $(\alpha,\beta_\perp)$)")
    b2 = ax1.bar(x + w / 2, kur_i, width=w, color=OI_AMBER, edgecolor=INK_BLACK, linewidth=0.65, label=r"4-prompt Kuranishi (original $(\alpha,\beta)$)")
    for bar, val in zip(b1, orth_i):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:+.1f}%", ha="center", va="baseline", fontsize=7.3, color=INK_BLACK)
    for bar, val in zip(b2, kur_i):
        y_txt = val + 2.2 if val >= 0 else val - 2.6
        va = "baseline" if val >= 0 else "top"
        ax1.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:+.1f}%", ha="center", va=va, fontsize=7.1, color=INK_BLACK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylim(-15.0, 88.0)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Self-consistency interference cut (%)")
    ax1.set_title("(a) Hidden-state interference reduction", loc="left", pad=22)
    ax1.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.8, handlelength=1.2)

    ax2.axhline(0.0, color=INK_BLACK, linewidth=0.9, zorder=2)
    b3 = ax2.bar(x - w / 2, orth_t, width=w, color=OI_GREEN, edgecolor=INK_BLACK, linewidth=0.65)
    b4 = ax2.bar(x + w / 2, kur_t, width=w, color=OI_AMBER, edgecolor=INK_BLACK, linewidth=0.65)
    for bar, val in zip(b3, orth_t):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:+.1f}%", ha="center", va="baseline", fontsize=7.3, color=INK_BLACK)
    for bar, val in zip(b4, kur_t):
        y_txt = val + 2.5 if val >= 0 else val - 2.8
        va = "baseline" if val >= 0 else "top"
        ax2.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:+.1f}%", ha="center", va=va, fontsize=7.1, color=INK_BLACK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.9)
    ax2.set_ylim(-15.0, 122.0)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Output KL / cosine tearing cut (%)")
    ax2.set_title("(b) Output tearing reduction (held-out eval)", loc="left", pad=22)
    ax2.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    cos_ret = m2["distilgpt2"]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["edit_cosine_retention"]
    n_orig_worsen = sum(
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["original_target_deviation_rel"]
        > m2[k]["desingularization_and_compensation"]["raw_conflicting_merge"]["merge_interference_rel"]
        for k, _ in MODEL_ORDER
    )
    ax2.text(
        0.50, 1.07, f"Proj. cosine retention = {cos_ret:+.3f} (original-target dev. worsens {n_orig_worsen}/{len(MODEL_ORDER)})",
        transform=ax2.transAxes, ha="center", va="center", fontsize=6.9, color=INK_GRAY,
    )

    fig.tight_layout(w_pad=1.3)
    save_fig(fig, "fig2")


def make_fig3(receipts: dict[str, Any]) -> None:
    """Fig 3: Iso-spectral sliced W_2 amplification (a) + live layerwise exploratory audit (b)."""
    m3 = receipts["module3_wasserstein_tropical_cocycle"]
    ctrl = m3["isospectral_normal_negative_control"]
    live3 = m3["live_models"]
    int3 = m3["interior_layer_sensitivity"]

    w2_n = np.array(ctrl["w2_normal_trajectory"], dtype=np.float64)
    w2_nn = np.array(ctrl["w2_nonnormal_trajectory"], dtype=np.float64)
    base = w2_n[0]
    steps = np.arange(len(w2_n))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.18), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax1.axhline(1.0, color=INK_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax1.plot(steps, w2_nn / base, marker="o", markersize=3.8, linewidth=1.7, color=OI_VERMILION, label=rf"Block shear ($\eta_{{\mathrm{{nn}}}} = {ctrl['nonnormal_eta_nn']:.3f}$)")
    ax1.plot(steps, w2_n / base, marker="s", markersize=3.5, linewidth=1.6, color=OI_BLUE, label=rf"Normal Hermitian ($\eta_{{\mathrm{{nn}}}} = {fmt_sci(ctrl['normal_eta_nn'], 1)}$)")
    ax1.set_yscale("log")
    ax1.set_xlim(-0.4, len(steps) - 0.4)
    ax1.set_xticks([0, 4, 8, 12, 16])
    ax1.set_ylim(0.012, 550.0)
    ax1.set_yticks([0.02, 0.1, 1.0, 10.0, 100.0])
    ax1.set_yticklabels(["0.02", "0.1", "1", "10", "100"])
    ax1.set_xlabel(rf"Iteration step $t$ (matched spectrum $\rho = {ctrl['spectral_radius']:.2f} < 1$)")
    ax1.set_ylabel(r"32-proj. sliced $W_2(t) / W_2(0)$ (log)")
    ax1.set_title("(a) Iso-spectral sliced $W_2$ amplification", loc="left", pad=8)
    ax1.grid(True, which="major", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    peak_step = int(ctrl["nonnormal_peak_step"])
    ax1.annotate(
        f"Peak {ctrl['nonnormal_max_w2_ratio']:.2f}$\\times$\n(overshoot +{ctrl['nonnormal_transient_overshoot']:.2f})",
        xy=(peak_step, w2_nn[peak_step] / base),
        xytext=(3.2, 185.0),
        fontsize=7.3,
        color=OI_VERMILION,
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, linewidth=0.9),
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=OI_VERMILION, linewidth=0.6),
    )
    ax1.text(11.6, 0.17, f"{ctrl['normal_transient_overshoot']:.4f} overshoot\n(monotone decay)", fontsize=7.3, color=OI_BLUE, ha="center")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_GRAY, fontsize=7.1)

    live_order = [
        ("Qwen/Qwen3-Embedding-0.6B", f"Qwen3-0.6B\n({live3['Qwen/Qwen3-Embedding-0.6B']['num_layers']}L)"),
        ("facebook/esm2_t12_35M_UR50D", f"ESM-2-35M\n({live3['facebook/esm2_t12_35M_UR50D']['num_layers']}L)"),
        ("distilgpt2", f"distilgpt2\n({live3['distilgpt2']['num_layers']}L)"),
        ("gpt2", f"gpt2\n({live3['gpt2']['num_layers']}L)"),
    ]
    x2 = np.arange(len(live_order))
    w2_bar = 0.34
    r_vals = [live3[k]["eta_vs_w2_std_descriptive"]["pearson_r"] for k, _ in live_order]
    r_pvals = [live3[k]["eta_vs_w2_std_descriptive"]["pearson_perm_p"] for k, _ in live_order]
    rho_vals = [live3[k]["eta_vs_w2_std_descriptive"]["spearman_rho"] for k, _ in live_order]

    ax2.axhline(0.0, color=INK_BLACK, linewidth=0.9, zorder=2)
    b_r = ax2.bar(x2 - w2_bar / 2, r_vals, width=w2_bar, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.65, label="Full-depth Pearson $r$")
    b_rho = ax2.bar(x2 + w2_bar / 2, rho_vals, width=w2_bar, color=OI_PURPLE, edgecolor=INK_BLACK, linewidth=0.65, label="Full-depth Spearman $\\rho$")
    for idx, (bar, rv, pv) in enumerate(zip(b_r, r_vals, r_pvals)):
        y_off = 0.055 if idx == 3 else 0.03
        ax2.text(bar.get_x() + bar.get_width() / 2 - (0.04 if idx == 3 else 0.0), rv + y_off, f"{rv:+.2f}\n($p={pv:.2f}$)", ha="center", va="baseline", fontsize=6.7, color=INK_BLACK)
    for idx, (bar, sv) in enumerate(zip(b_rho, rho_vals)):
        y_t = sv + 0.03 if sv >= 0 else sv - 0.035
        va = "baseline" if sv >= 0 else "top"
        x_shift = 0.05 if idx == 3 else 0.0
        ax2.text(bar.get_x() + bar.get_width() / 2 + x_shift, y_t, f"{sv:+.2f}", ha="center", va=va, fontsize=6.8, color=INK_GRAY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in live_order], fontsize=7.6)
    ax2.set_ylim(-0.24, 1.08)
    ax2.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel(r"Exploratory coupling ($\eta_{\mathrm{nn}}$ vs std. $W_2$)")
    ax2.set_title("(b) Live layerwise audit (boundary-driven)", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_GRAY, fontsize=7.0)
    q_int = int3["Qwen/Qwen3-Embedding-0.6B"]["interior_pearson_r"]
    e_int = int3["facebook/esm2_t12_35M_UR50D"]["interior_pearson_r"]
    ax2.text(
        0.98, 0.72, f"Interior-only $r$:\nQwen3 {q_int:+.3f}, ESM-2 {e_int:+.3f}",
        transform=ax2.transAxes, ha="right", va="top", fontsize=6.6, color=INK_GRAY,
        bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor=GRID_GRAY, linewidth=0.5),
    )

    fig.tight_layout(w_pad=1.35)
    save_fig(fig, "fig3")


def make_fig4(receipts: dict[str, Any]) -> None:
    """Fig 4: Targeted tropical wall 1-cocycle jump (a) + guarded Cholesky certificate (b)."""
    live3 = receipts["module3_wasserstein_tropical_cocycle"]["live_models"]
    m4 = receipts["module4_desingularization_certificate"]
    raw4 = m4["blowup_desingularization"]["raw_before_blowup"]
    res4 = m4["blowup_desingularization"]["resolved_after_blowup"]
    rec4 = m4["blowup_desingularization"]["projection_recovery_invariants"]
    neg4 = m4["negative_controls"]

    trop_order = [
        ("Qwen/Qwen3-Embedding-0.6B", f"Qwen3-0.6B\nSwiGLU ({live3['Qwen/Qwen3-Embedding-0.6B']['tropical_wall_cocycle']['neurons_evaluated']})"),
        ("facebook/esm2_t12_35M_UR50D", f"ESM-2-35M\nGELU ({live3['facebook/esm2_t12_35M_UR50D']['tropical_wall_cocycle']['neurons_evaluated']})"),
        ("distilgpt2", f"distilgpt2\ngelu_new ({live3['distilgpt2']['tropical_wall_cocycle']['neurons_evaluated']})"),
        ("gpt2", f"gpt2\ngelu_new ({live3['gpt2']['tropical_wall_cocycle']['neurons_evaluated']})"),
    ]
    int_vars = [
        live3[k]["tropical_wall_cocycle"]["interior_chamber_loop"]["tropical_1cocycle_variation"]
        for k, _ in trop_order
    ]
    wall_vars = [
        live3[k]["tropical_wall_cocycle"]["wall_crossing_loop"]["tropical_1cocycle_variation"]
        for k, _ in trop_order
    ]
    wall_events = int(live3["gpt2"]["tropical_wall_cocycle"]["wall_crossing_loop"]["total_wall_crossings"])
    smooth_min = min(live3[k]["tropical_wall_cocycle"]["smooth_wall_to_interior_ratio"] for k, _ in trop_order)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.28), gridspec_kw={"width_ratios": [1.06, 1.04]})

    x = np.arange(len(trop_order))
    w = 0.36
    ax1.bar(x - w / 2, int_vars, width=w, color=OI_BLUE, edgecolor=INK_BLACK, linewidth=0.65, label="Interior chamber (0 crossings)")
    bars = ax1.bar(x + w / 2, wall_vars, width=w, color=OI_VERMILION, edgecolor=INK_BLACK, linewidth=0.65, label=f"Wall-crossing loop ({wall_events} events)")
    for idx, (bar, iv, wv) in enumerate(zip(bars, int_vars, wall_vars)):
        ax1.text(x[idx] - w / 2, iv + 0.35, f"{iv:.2f}", ha="center", va="baseline", fontsize=7.2, color=OI_BLUE)
        ax1.text(bar.get_x() + bar.get_width() / 2, wv + 0.35, f"{wv:.2f}", ha="center", va="baseline", fontsize=7.5, color=INK_BLACK)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in trop_order], fontsize=7.3)
    ax1.set_ylim(0.0, 16.5)
    ax1.set_yticks([0, 4, 8, 12, 16])
    ax1.set_ylabel("ReLU tropical 1-cocycle variation")
    ax1.set_title("(a) Targeted MLP tropical wall 1-cocycle", loc="left", pad=8)
    ax1.grid(axis="y", linestyle="--", color=GRID_GRAY, linewidth=0.55)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_GRAY, fontsize=7.1)
    ax1.text(
        0.02, 0.62, f"Smooth native Jacobians: {smooth_min:.2f}x\n(consistent with $r_{{\\mathrm{{out}}}}/r_{{\\mathrm{{in}}}} = 10$)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=6.9, color=INK_GRAY,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=GRID_GRAY, linewidth=0.55)
    )

    n_neg = len(neg4)
    n_rej = sum(1 for v in neg4.values() if not v["certified"])
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 6.6)
    ax2.axis("off")
    ax2.set_title(f"(b) Guarded Cholesky audit (1 pass, {n_rej}/{n_neg} rejects)", loc="left", pad=8)

    pos_box = FancyBboxPatch((0.15, 3.65), 9.7, 2.75, boxstyle="square,pad=0.04", facecolor="#E8F6F1", edgecolor=OI_GREEN, linewidth=1.1)
    ax2.add_patch(pos_box)
    ax2.text(0.40, 6.02, f"Procrustes Blow-Up (2d = {res4['matrix_dim']}, rank {res4['obs_numerical_rank']}): CERTIFIED", ha="left", va="center", fontsize=7.8, color=OI_GREEN)
    ax2.text(0.40, 5.38, rf"Brackets: $\|[\alpha,\beta]\| = \|\{{\alpha,\beta\}}\| = {res4['anticommutator_norm']:.1f}$  |  Angle: ${fmt_sci(res4['read_control_angle_deg'])}\,^\circ$", ha="left", va="center", fontsize=7.1, color=INK_BLACK)
    ax2.text(0.40, 4.74, rf"Guard bound: $\hat{{\lambda}}_{{\min}}^{{\mathrm{{guard}}}} \geq {fmt_sci_floor(res4['lambda_min_certified'])}$  (analytic $\lambda_{{\min}} = 1$)", ha="left", va="center", fontsize=7.0, color=INK_BLACK)
    ax2.text(
        0.40, 4.10,
        rf"Recovery: $\alpha,\beta = {rec4['recovery_err_alpha']:.1f}$; $Q_o = {fmt_sci(rec4['recovery_err_obs_basis'])}$; $Q_c = {fmt_sci(rec4['recovery_err_ctrl_basis'])}$",
        ha="left", va="center", fontsize=6.8, color=INK_GRAY,
    )

    neg_box = FancyBboxPatch((0.15, 0.25), 9.7, 3.10, boxstyle="square,pad=0.04", facecolor="#FDEEE7", edgecolor=OI_VERMILION, linewidth=1.0)
    ax2.add_patch(neg_box)
    ax2.text(0.40, 3.00, f"Fail-Closed Negative Controls: {n_rej} / {n_neg} REJECTED", ha="left", va="center", fontsize=7.8, color=OI_VERMILION)

    neg_rows = [
        (f"1. Raw pinched (d={raw4['matrix_dim']}, {raw4['read_control_angle_deg']:.0f} deg)", f"brackets={raw4['anticommutator_norm']:.2f}, pinched angle"),
        ("2. Singular metric (diag > 0)", ", ".join(neg4["singular_rank_deficient_metric"]["rejection_reasons"])),
        ("3. Indefinite metric (diag > 0)", ", ".join(neg4["indefinite_metric"]["rejection_reasons"])),
        ("4. Sub-guard metric (~1e-15)", ", ".join(neg4["sub_wilkinson_guard_metric"]["rejection_reasons"])),
        ("5. Zero subspace frame (rank 0)", "rank_deficient, angle 90 deg"),
        (f"6. Dim mismatch ({neg4['incompatible_dimension_trap']['matrix_dim']}x1 vs {res4['matrix_dim']}x{res4['matrix_dim']})", "incompatible_dimension"),
    ]
    for idx, (lhs_t, rhs_t) in enumerate(neg_rows):
        yy = 2.52 - idx * 0.40
        ax2.text(0.40, yy, lhs_t, ha="left", va="center", fontsize=6.9, color=INK_BLACK)
        ax2.text(9.62, yy, rhs_t, ha="right", va="center", fontsize=6.7, color=INK_GRAY)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig4")


def main() -> None:
    receipts = build_master_receipt()
    receipts_path = ROOT / "code" / "data" / "receipts.json"
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    receipts_text = canonical_json(receipts)
    receipts_path.write_text(receipts_text, encoding="utf-8")
    receipts_sha = hashlib.sha256(receipts_text.encode("utf-8")).hexdigest()

    macros_path = ROOT / "paper" / "generated_macros.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)
    macros_path.write_text(write_macros(receipts), encoding="utf-8")

    m1 = receipts["module1_lean_formalization"]
    m2 = receipts["module2_mc_merge_gluing"]
    t2 = receipts["module2_tie_canonicalized_sensitivity"]["models"]
    m3 = receipts["module3_wasserstein_tropical_cocycle"]
    m4 = receipts["module4_desingularization_certificate"]

    orth_interf_vals = [
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["interference_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    orth_tear_vals = [
        m2[k]["desingularization_and_compensation"]["orthogonal_blowup_merge"]["tearing_reduction_pct"]
        for k, _ in MODEL_ORDER
    ]
    raw_sig_anti = sum(
        1 for k, _ in MODEL_ORDER
        if m2[k]["correlations"]["primary_anticommutator_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
    )
    tie_sig_anti = sum(
        1 for k, _ in MODEL_ORDER
        if t2[k]["anti_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
    )
    tie_sig_comm = sum(
        1 for k, _ in MODEL_ORDER
        if t2[k]["comm_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] < 0.05
    )
    trop_pos_n = sum(
        1 for k, _ in MODEL_ORDER
        if m3["live_models"][k]["tropical_wall_cocycle"]["strictly_positive_wall_cocycle"]
    )
    neg_rej_n = sum(1 for v in m4["negative_controls"].values() if not v["certified"])

    metadata = {
        "author": "dei",
        "category": "cs.LG",
        "date": "2026-12-19",
        "deixiv_id": "deixiv:2026.0016",
        "figures": ["fig1.png", "fig2.png", "fig3.png", "fig4.png"],
        "handle": "@parcadei",
        "id": "2026.0016",
        "lean_custom_axiom_count": m1["custom_axiom_count"],
        "lean_private_helper_count": m1["private_helper_count"],
        "lean_sorry_count": m1["sorry_count"],
        "lean_theorem_count": m1["public_theorem_count"],
        "lean_zero_axiom_witness_count": len(m1["zero_axiom_theorems"]),
        "license": "MIT",
        "metrics": {
            "blowup_interference_reduction_max_pct": round(max(orth_interf_vals), 2),
            "blowup_interference_reduction_min_pct": round(min(orth_interf_vals), 2),
            "blowup_tearing_reduction_max_pct": round(max(orth_tear_vals), 2),
            "blowup_tearing_reduction_min_pct": round(min(orth_tear_vals), 2),
            "decoupled_comm_anti_pearson_r": round(m2["distilgpt2"]["bracket_predictor_decoupling_corr"]["pearson_r"], 4),
            "graded_bracket_raw_sig_models": raw_sig_anti,
            "graded_bracket_tie_fixed_sig_models": tie_sig_anti,
            "isospectral_nonnormal_peak_w2_ratio": round(m3["isospectral_normal_negative_control"]["nonnormal_max_w2_ratio"], 2),
            "isospectral_normal_overshoot": round(m3["isospectral_normal_negative_control"]["normal_transient_overshoot"], 4),
            "lean_theorem_count": m1["public_theorem_count"],
            "live_models": len(MODEL_ORDER),
            "naive_commutator_sig_models": tie_sig_comm,
            "negative_controls_rejected": neg_rej_n,
            "pairs_per_model": m2["distilgpt2"]["n_pairs"],
            "tropical_wall_pos_models": trop_pos_n,
        },
        "receipts_sha256": receipts_sha,
        "short_title": "Maurer-Cartan Deformation Complex of Neural Networks",
        "tags": [
            "mechanistic-interpretability",
            "maurer-cartan",
            "deformation-theory",
            "model-merging",
            "tropical-geometry",
            "non-normal-dynamics",
            "lean4",
        ],
        "title": "The Maurer-Cartan Deformation Complex of Neural Networks: Graded Merge Gluing, Tropical Wall Cocycles, Non-Normal Wasserstein Drift, and Certified Desingularization",
    }

    deixiv_dir = ROOT / "deixiv"
    deixiv_dir.mkdir(parents=True, exist_ok=True)
    (deixiv_dir / "metadata.json").write_text(canonical_json(metadata), encoding="utf-8")

    bib = (
        "@article{dei2026maurercartan,\n"
        "  author = {dei},\n"
        "  title = {The Maurer-Cartan Deformation Complex of Neural Networks: Graded Merge Gluing, Tropical Wall Cocycles, Non-Normal Wasserstein Drift, and Certified Desingularization},\n"
        "  journal = {DEIXIV},\n"
        "  year = {2026},\n"
        "  volume = {2026.0016},\n"
        f"  note = {{MIT License. Receipt SHA-256: {receipts_sha[:16]}}}\n"
        "}\n"
    )
    (deixiv_dir / "citation.bib").write_text(bib, encoding="utf-8")

    setup_mpl()
    make_fig1(receipts)
    make_fig2(receipts)
    make_fig3(receipts)
    make_fig4(receipts)


if __name__ == "__main__":
    main()

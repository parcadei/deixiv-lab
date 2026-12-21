"""Authentic invariant tests over code/data/receipts.json and generated artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
RECEIPTS = ROOT / "code" / "data" / "receipts.json"
METADATA = ROOT / "deixiv" / "metadata.json"
MACROS = ROOT / "paper" / "generated_macros.tex"
TABLES = ROOT / "paper" / "generated_tables.tex"
MAIN_PDF = ROOT / "paper" / "main.pdf"


def load_receipts() -> dict:
    return json.loads(RECEIPTS.read_text(encoding="utf-8"))


def test_preregistration_precedes_live_collection() -> None:
    r = load_receipts()
    sealed = datetime.fromisoformat(r["provenance"]["predictions_sealed_utc"].replace("Z", "+00:00"))
    for model_id, entry in r["frontier"].items():
        started = datetime.fromisoformat(entry["started_utc"])
        assert sealed < started, f"{model_id} started before forecast seal"
        assert (started - sealed).total_seconds() > 4 * 3600
        assert r["scorecard"]["per_model"][model_id]["sealed_before_collection"] is True


def test_scorecard_exact_partition_and_holdouts() -> None:
    r = load_receipts()
    sc = r["scorecard"]
    assert sc["status"] == "SCORED"
    assert sc["total_sealed"] == 94
    assert sc["scored"] == 86
    assert sc["inside_95"] == 37
    assert sc["outside_95"] == 49
    assert sc["inside_95"] + sc["outside_95"] == sc["scored"]
    assert sc["kl_summary"] == {
        "abs_total": 18,
        "abs_inside": 1,
        "abs_outside": 17,
        "gap_total": 2,
        "gap_outside": 2,
    }

    # Verify both subblock and layer k80/k90 point forecasts invert k80 > k90
    for mid in ("deepseek-ai/DeepSeek-V3.2", "Amazon-FMR/Ergo"):
        ms = sc["metrics"][mid]
        assert ms["k80"]["point"] > ms["k90"]["point"]
        assert ms["k80_layers"]["point"] > ms["k90_layers"]["point"]
        assert "native_subset_probes" in r["frontier"][mid]

    cat_sum = sum(v["scored"] for v in sc["by_category"].values())
    cat_in = sum(v["inside_95"] for v in sc["by_category"].values())
    cat_out = sum(v["outside_95"] for v in sc["by_category"].values())
    assert (cat_sum, cat_in, cat_out) == (86, 37, 49)

    ds = sc["per_model"]["deepseek-ai/DeepSeek-V3.2"]
    er = sc["per_model"]["Amazon-FMR/Ergo"]
    assert (ds["inside_95"], ds["outside_95"]) == (20, 23)
    assert (er["inside_95"], er["outside_95"]) == (17, 26)
    for pm in (ds, er):
        assert pm["unscored"] == ["k80", "k90", "leakage", "theta_deg"]


def test_no_sae_crossover_and_frontier_kl_reversal() -> None:
    r = load_receipts()
    for row in r["ladder"]:
        m = row["metrics"]
        assert m["linear_accuracy"] >= m["sae_accuracy"] - 1e-12
        assert math.isclose(m["accuracy_gap"], m["linear_accuracy"] - m["sae_accuracy"], abs_tol=1e-12)
        assert math.isclose(m["kl_gap"], m["linear_kl"] - m["sae_kl"], abs_tol=1e-12)

    for model_id in ("deepseek-ai/DeepSeek-V3.2", "Amazon-FMR/Ergo"):
        m = r["frontier"][model_id]["metrics"]
        assert math.isclose(m["accuracy_gap"], 0.0625, abs_tol=1e-12)
        assert m["linear_kl"] < m["sae_kl"]
        assert m["linear_control_flip"] < m["sae_control_flip"]


def test_router_stiffness_and_single_expert_ablation_counts() -> None:
    r = load_receipts()
    ds = r["frontier"]["deepseek-ai/DeepSeek-V3.2"]
    er = r["frontier"]["Amazon-FMR/Ergo"]

    assert ds["routing"]["perturbation_jaccard"] > r["routing_35b"]["perturbation_jaccard"]
    assert er["routing"]["perturbation_jaccard"] < ds["routing"]["perturbation_jaccard"]

    # Exact specialist denominators
    assert math.isclose(
        ds["routing"]["specialist_fraction"],
        ds["routing"]["specialists"] / (ds["moe_layers"] * 256),
        abs_tol=1e-8,
    )
    assert math.isclose(
        er["routing"]["specialist_fraction"],
        er["routing"]["specialists"] / (er["moe_layers"] * 256),
        abs_tol=1e-8,
    )

    # Exact single-expert ablation flips (no rounding or conflation!)
    assert [a["flips"] for a in ds["routing"]["ablations"]] == [1, 1, 3]
    assert ds["routing"]["total_ablation_flips"] == 5
    assert ds["routing"]["total_ablation_trials"] == 96
    assert [a["flips"] for a in er["routing"]["ablations"]] == [0, 0, 0]
    assert er["routing"]["total_ablation_flips"] == 0
    assert er["routing"]["total_ablation_trials"] == 96


def test_fail_closed_angle_gate_and_rollback_witness() -> None:
    r = load_receipts()
    for mid, expected_r2 in [
        ("deepseek-ai/DeepSeek-V3.2", 0.7846290916204453),
        ("Amazon-FMR/Ergo", -0.31922197341918945),
    ]:
        ag = r["frontier"][mid]["angles_gate"]
        assert math.isclose(ag["held_out_r2"], expected_r2, abs_tol=1e-12)
        assert ag["held_out_r2"] < 0.95
        assert ag["validated"] is False
        assert ag["cap_all_passed"] is True
        assert ag["cap_precision_bits"] == 160
        assert r["scorecard"]["metrics"][mid]["theta_deg"]["observed"] is None
        assert r["scorecard"]["metrics"][mid]["leakage"]["observed"] is None

    for key in ("rollback_witness_224", "rollback_witness_225"):
        assert r["verification"][key]["xor"] == 0
        assert r["verification"][key]["rejected"] == 1024


def test_metadata_matches_receipts_and_artifacts_exist() -> None:
    r = load_receipts()
    meta = json.loads(METADATA.read_text(encoding="utf-8"))
    assert meta["id"] == "deixiv:2026.0005"
    assert meta["metrics"]["scoredMetrics"] == r["scorecard"]["scored"]
    assert meta["metrics"]["inside95"] == r["scorecard"]["inside_95"]
    assert meta["metrics"]["outside95"] == r["scorecard"]["outside_95"]
    receipt_sha = hashlib.sha256(RECEIPTS.read_bytes()).hexdigest()
    assert meta["receipts"][0]["sha256"] == receipt_sha
    assert MACROS.exists() and TABLES.exists()
    for name in ("fig1_leakage_scaling.pdf", "fig2_sae_vs_linear.pdf", "fig3_steering_collateral.pdf", "fig4_router_stiffness.pdf"):
        assert (ROOT / "paper" / "figures" / name).stat().st_size > 1000
    for name in ("fig1.png", "fig2.png", "fig3.png", "fig4.png"):
        assert (ROOT / "deixiv" / name).stat().st_size > 10000
    assert MAIN_PDF.exists() and MAIN_PDF.stat().st_size > 50000

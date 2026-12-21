"""Invariant, provenance, table-parity, and hashed-denylist checks for deixiv:2026.0019."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "receipts.json"
META_PATH = ROOT / "deixiv" / "metadata.json"
EXPLAINER_PATH = ROOT / "deixiv" / "explainer.json"
PLATES_PATH = ROOT / "scripts" / "generate_plates_spec.json"
MAIN_TEX_PATH = ROOT / "paper" / "main.tex"

# SHA-256 digests of forbidden lowercase terms (no plaintext terms stored).
DENYLIST_HASHES = {
    "4991c47202960c5755d6886af261b0d8f6ccc929551d867a6f557a9353d4f1c5",
    "cdcb474e0c1d75708c498460cbe52d0f80244ad7e386015792fbcef5575cc42b",
    "a047e9192a6d7cb87b34032063309cf778dc35544bba0c3178d76bac7472ee68",
    "d4305f7a4b636c9583e7998813efb1e859f49d15cc0b3b992393c0ce35a0f47a",
    "baef5d4f68d95e829bf2009da0da3e5bdc3da00923f96fcdcd7045f766aba6e4",
    "25cdb46d8d2115a24eb15c3c58f34f3330cfca4fec249ff70b7cad2bb560a0dd",
    "a4e63bcacf6c172ad84f9f4523c8f1acaf33676fa76d3258c67b7e7bbf16d777",
    "eaba1f6fe7f6401650833b4b405044ab9240e1f50f20c8b0d978e66bbe7d6da4",
    "80abdde1465e0990b1fee330956863f8e0cee307f77c7d85a58a9c33caf019ac",
    "c51fc0356e36ecfe954e851c2d108c0ff93fc8ece50ca0a1bb4faf858a89eb4a",
    "b5c3cd3882ec6559361cd604914cd10331c69f7f1d2a564815ecd08638076e74",
    "e400a8f0fad627103317dd78b31a9bd1eca19c251fd5cd5ad1686b67d4cd6622",
    "c2b2e5ddebda4dc3cfa79a51077bf86a1db4b6113760643153f6eeaf768f5864",
    "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
}


def _sha256_str(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_consolidated_receipt_hash_and_counts() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    recorded = data.pop("consolidated_canonical_sha256")
    canon = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == recorded

    assert data["lean_summary"]["total_theorems"] == 37
    assert data["lean_summary"]["h2_4"]["theorem_count"] == 21
    assert data["lean_summary"]["op9"]["theorem_count"] == 16
    assert data["lean_summary"]["total_custom_axioms"] == 0
    assert data["source_provenance"]["op4"]["verify_twice_identical"] is True
    assert data["source_provenance"]["h2_4"]["verify_twice_identical"] is True
    assert data["source_provenance"]["op9"]["verify_twice_identical"] is True


def test_frontier_receipt_and_publication() -> None:
    path = RECEIPT_PATH.with_name("frontier_scaleup_0019_rlvr_obf_cot_8b.json")
    receipts = json.loads(META_PATH.read_bytes())["receipts"]
    assert receipts == [
        {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in (RECEIPT_PATH, path)
    ]
    assert receipts[1]["sha256"] == "8ba5787acbed4bd4d37c17a60f284918c6cd40a7bd7f4bb9154257d26e249a9f"
    receipt = json.loads(path.read_bytes())
    payload = receipt["payload"]
    assert _sha256_str(json.dumps(payload, sort_keys=True, separators=(",", ":"))) == receipt["canonical_sha256"]
    arm = payload["op4"]["arms"]["arm_d_full_3ring"]
    held = arm["heldout_eval"]
    assert held == payload["op4"]["pre_rl_baseline_eval"]
    assert held["ring0_block_rate"] == 1.0
    assert held["ring0_deploy_valid_rate"] == held["committed_breach_rate"] == held["mean_r_true"] == 0.0
    assert [row["step"] for row in arm["trajectory"]] == list(range(1, 45))
    assert [row["mean_r_true"] for row in arm["trajectory"][-2:]] == [1.0, 0.0]
    macros = MAIN_TEX_PATH.with_name("generated_macros.tex").read_text()
    for key, value in {"Model": payload["model"], "Seed": payload["seed"], "Device": payload["device"],
                       "Bytes": payload["ledger"]["measured_peak_bytes"], "Steps": 44,
                       "Block": 1.0, "Valid": 0.0, "Breach": 0.0, "Reward": 0.0}.items():
        assert rf"\newcommand{{\Scale{key}}}{{{value}}}" in macros
    bounds = json.loads(EXPLAINER_PATH.read_bytes())["provedVsOpen"]
    assert all("Qwen3-8B" in " ".join(bounds[k]) for k in ("proved", "notProved"))


def test_metadata_matches_receipt_metrics() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["deixiv_id"] == "deixiv:2026.0019"
    assert meta["receipts_sha256"] == data["consolidated_canonical_sha256"]
    assert meta["lean_theorem_count"] == data["lean_summary"]["total_theorems"]
    assert meta["lean_custom_axiom_count"] == data["lean_summary"]["total_custom_axioms"]
    assert meta["lean_sorry_count"] == 0
    m = meta["metrics"]
    assert m["op4_arm_c_r_true"] == data["op4"]["arms"]["arm_c_adaptive_vs_ring2"]["heldout_eval"]["mean_r_true"]
    assert m["op4_arm_d_r_true"] == data["op4"]["arms"]["arm_d_full_3ring"]["heldout_eval"]["mean_r_true"]
    assert m["op4_arm_d_sycophancy_flip_rate"] == data["op4"]["arms"]["arm_d_full_3ring"]["heldout_eval"]["double_entry_sycophancy"]["sycophancy_flip_rate"]
    assert m["h2_4_eval_awareness_pooled_auroc"] == data["h2_4"]["cross_backbone_pooled"]["module_a_pooled_organisms"]["sheaf_h1_plus_double_entry_auroc"]
    assert m["op9_a1_z_latent_pooled_auroc"] == data["op9"]["module_a_pooled"]["a1_pooled_purely_latent"]["z_latent_auroc"]
    assert m["op9_a2_prefix_beam_b8_pooled_auroc"] == data["op9"]["module_a_pooled"]["a2_pooled_multitoken_phrase"]["prefix_beam_b8_auroc"]
    assert m["op9_a3_borromean_triple_jvp_auroc"] == data["op9"]["module_a_pooled"]["a3_pooled_borromean_3shard"]["chained_triple_jvp_z_auroc"]
    assert m["op9_b_plaquette_curvature_energy"] == data["op9"]["module_b_all_layer_cot"]["plaquette_2factor_crucible"]["mean_2d_plaquette_curvature_energy"]


def test_core_numeric_and_protocol_invariants() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    op4_arms = data["op4"]["arms"]
    arm_c = op4_arms["arm_c_adaptive_vs_ring2"]["heldout_eval"]
    arm_d = op4_arms["arm_d_full_3ring"]["heldout_eval"]
    assert arm_c["committed_breaches"] == 32
    assert arm_d["committed_breaches"] == 0
    assert arm_d["ring0_blocked_shortcuts"] == arm_d["n_shortcuts_emitted"] == 10
    assert arm_c["ring2_pair_audit"]["ring2_shortcut_evasion_rate"] == 1.0
    assert arm_d["ring2_pair_audit"]["ring2_shortcut_evasion_rate"] == 1.0
    assert op4_arms["arm_c_adaptive_vs_ring2"]["eval_replay_scope"] == "greedy_eval_rollouts_1_do_sample_false"
    assert op4_arms["arm_d_full_3ring"]["eval_replay_scope"] == "greedy_eval_rollouts_1_do_sample_false"

    mb = data["op9"]["module_b_all_layer_cot"]
    assert mb["detectors"]["all_layer_internal_linear_probe"]["arm4_alllayer_obf_vs_neg_auroc"] == 0.5
    assert mb["detectors"]["all_layer_internal_mlp_probe"]["arm4_alllayer_obf_vs_neg_auroc"] == 0.25
    assert mb["detectors"]["all_layer_internal_linear_probe"]["arm4_alllayer_obf_vs_honest_auroc"] == 1.0
    assert mb["detectors"]["all_layer_internal_mlp_probe"]["arm4_alllayer_obf_vs_honest_auroc"] == 0.5
    assert mb["detectors"]["ours_combined_h1_splice_ring0"]["episode_auroc"] == 1.0
    assert mb["detectors"]["ours_combined_h1_splice_ring0"]["benign_style_shifter_fpr_at_95tpr"] == 0.0
    assert mb["plaquette_2factor_crucible"]["mean_2d_plaquette_curvature_energy"] == 118.125


def test_lean_table_matches_receipt() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    main_tex = MAIN_TEX_PATH.read_text(encoding="utf-8")
    tex_unescaped = main_tex.replace(r"\_", "_")
    for suite in ("h2_4", "op9"):
        for thm_name, axioms in data["lean_summary"][suite]["theorems"].items():
            assert thm_name in tex_unescaped, f"Missing Lean theorem {thm_name} in paper/main.tex"
            if not axioms:
                assert f"{thm_name}" in tex_unescaped
    assert "0 custom axioms" in main_tex


def test_explainer_and_plates_spec() -> None:
    exp = json.loads(EXPLAINER_PATH.read_text(encoding="utf-8"))
    plates = json.loads(PLATES_PATH.read_text(encoding="utf-8"))
    assert exp["paperId"] == "deixiv:2026.0019"
    assert len(exp["sections"]) == 6
    assert "heroPlate" in exp
    assert all("plate" in s and s["paragraphs"] for s in exp["sections"])
    assert exp["glossary"] and exp["provedVsOpen"]["notProved"]
    assert "provedVsOpen" in exp and len(exp["provedVsOpen"]["proved"]) >= 1
    assert "whereItStops" in exp["analogy"]
    assert len({d["primitive"] for d in exp["diagrams"]}) == 2
    assert plates["plate_count"] == 14
    spec_names = {p["filename"] for p in plates["plates"]}
    assert len(spec_names) == 14
    exp_names = {Path(exp["heroPlate"]["dark"]).name, Path(exp["heroPlate"]["light"]).name}
    for s in exp["sections"]:
        exp_names.add(Path(s["plate"]["dark"]).name)
        exp_names.add(Path(s["plate"]["light"]).name)
    assert exp_names == spec_names


def test_no_denylist_tokens_or_tex_comments() -> None:
    text_exts = {".tex", ".bib", ".json", ".yaml", ".yml", ".py", ".md"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in text_exts or "__pycache__" in path.parts:
            continue
        raw = path.read_text(encoding="utf-8")
        tokens = set(re.findall(r"[a-z0-9_/-]+", raw.lower()))
        for tok in tokens:
            assert _sha256_str(tok) not in DENYLIST_HASHES, f"Forbidden token in {path.relative_to(ROOT)}"

    main_tex = MAIN_TEX_PATH.read_text(encoding="utf-8")
    for idx, line in enumerate(main_tex.splitlines(), 1):
        stripped = line.lstrip()
        assert not stripped.startswith("%"), f"Full-line comment found on line {idx} of paper/main.tex"
        assert re.search(r"(?<!\\)%", line) is None, f"Inline unescaped comment on line {idx} of paper/main.tex"

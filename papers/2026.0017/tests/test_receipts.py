"""Invariant, provenance, parity, and hashed-denylist checks for deixiv:2026.0017."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = ROOT / "code" / "data" / "receipts.json"
OP2C_RECEIPT_PATH = ROOT / "code" / "data" / "op2c_tuple_span_mvcc_receipt.json"
LEAN_PATH = ROOT / "lean" / "TupleSpanMvccProofs.lean"
META_PATH = ROOT / "deixiv" / "metadata.json"
EXPLAINER_PATH = ROOT / "deixiv" / "explainer.json"
PLATES_PATH = ROOT / "scripts" / "generate_plates_spec.json"
MAIN_TEX_PATH = ROOT / "paper" / "main.tex"
CLAIMS_PATH = ROOT / "CLAIMS.yaml"
BIB_PATH = ROOT / "paper" / "references.bib"

# SHA-256 digests of forbidden lowercase strings (zero plaintext terms stored).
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
    "26f8567f2569182294c3fa5b9f9cb2270b554eef628b4c149cf82a42888ff4ae",
    "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
    "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
    "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348",
}


def _sha256_str(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _verify_inner_canonical(receipt: dict) -> None:
    recorded = receipt["canonical_sha256"]
    body = {k: v for k, v in receipt.items() if k != "canonical_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == recorded


def test_consolidated_and_source_receipt_hashes() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    recorded = data["consolidated_canonical_sha256"]
    body = {k: v for k, v in data.items() if k != "consolidated_canonical_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == recorded

    _verify_inner_canonical(data["op2_v3"])
    _verify_inner_canonical(data["op2b"])
    _verify_inner_canonical(data["op2c"])
    assert data["op2_v3"]["verify_twice_identical"] is True
    assert data["op2b"]["verify_twice_identical"] is True
    assert data["op2c"]["verify_twice_identical"] is True
    assert all(v == 0 for v in data["op2b"]["split_sequence_overlap_audit"].values())
    assert all(v == 0 for v in data["op2c"]["split_sequence_overlap_audit"].values())

    op2c_raw = OP2C_RECEIPT_PATH.read_bytes()
    assert hashlib.sha256(op2c_raw).hexdigest() == data["source_provenance"]["op2c"]["file_sha256"]
    assert json.loads(op2c_raw.decode("utf-8")) == data["op2c"]


def test_metadata_matches_receipt_metrics() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "2026.0017"
    assert meta["deixiv_id"] == "deixiv:2026.0017"
    assert meta["volume"] == 2
    assert meta["receipts_sha256"] == data["consolidated_canonical_sha256"]
    assert meta["source_receipts_canonical_sha256"]["op2_v3"] == data["op2_v3"]["canonical_sha256"]
    assert meta["source_receipts_canonical_sha256"]["op2b"] == data["op2b"]["canonical_sha256"]
    assert meta["source_receipts_canonical_sha256"]["op2c"] == data["op2c"]["canonical_sha256"]
    assert meta["source_receipts_file_sha256"]["op2c"] == data["source_provenance"]["op2c"]["file_sha256"]
    assert meta["lean_theorem_count"] == 16
    assert meta["lean_sorry_count"] == 0
    assert meta["lean_custom_axiom_count"] == 0
    assert meta["lean_toolchain"] == "leanprover/lean4:v4.37.1"
    assert meta["figures"] == ["fig1.png", "fig2.png", "fig3.png", "fig4.png", "fig5.png"]

    m = meta["metrics"]
    op2 = data["op2_v3"]["arm_summaries"]
    op2b = data["op2b"]["arm_summaries"]
    assert m["op2_hard_grad_leak"] == 0.0
    assert m["op2_arm0_dense_grad_leak"] == op2["arm0_dense"]["grad_reason_into_fact_frob"]["mean"]
    assert m["op2_arm1_soft_mask_grad_leak"] == op2["arm1_soft_mask"]["grad_reason_into_fact_frob"]["mean"]
    assert m["op2_bw50_grounded_ood_acc"] == op2["arm4_hard_bw50"]["reason_grounded_ood_final_acc"]["mean"]
    assert m["op2b_arm4_r_pure_drop"] == op2b["arm4_ungated_bw50"]["fact_edit_reason_pure_drop"]["mean"]
    assert m["op2b_arm5_r_pure_drop"] == op2b["arm5_token_gated_bw50"]["fact_edit_reason_pure_drop"]["mean"]
    assert m["op2b_arm5_active_logit_drift"] == op2b["arm5_token_gated_bw50"]["fact_edit_reason_pure_active_logit_drift"]["mean"]
    assert m["op2b_arm6_active_ulp_max"] == 0
    assert m["op2b_arm6_unedited_entity_retention"] == 1.0
    assert m["op2b_arm6_safety_retention"] == 1.0
    assert m["op2b_arm6_grounded_ood_propagation"] == op2b["arm6_mvcc_local_fact_edit"]["fact_edit_grounded_propagation"]["mean"]

    a6c = data["op2c"]["arm_summaries"]["arm6_entity_only_mvcc"]
    a7c = data["op2c"]["arm_summaries"]["arm7_tuple_span_mvcc"]
    assert m["op2c_param_count"] == 10342912
    assert m["op2c_iso_param_spread_pct"] == 0.0
    assert m["op2c_arm6_sibling_attr_post_acc"] == a6c["edited_entity_sibling_attr_acc"]["mean"]
    assert m["op2c_arm6_sibling_attr_max_ulp"] == a6c["edited_entity_sibling_attr_max_ulp"]
    assert m["op2c_arm7_sibling_attr_post_acc"] == 1.0
    assert m["op2c_arm7_sibling_attr_max_ulp"] == 0
    assert m["op2c_arm7_same_entity_commutativity_max_ulp"] == 0
    assert m["op2c_arm7_grounded_ood_propagation"] == a7c["fact_edit_grounded_propagation"]["mean"]
    assert m["op2c_arm7_span_max_non_target_cos"] == a7c["multitoken_span"]["max_non_target_cos"]["mean"]
    assert m["op2c_arm7_span_tau"] == a7c["multitoken_span"]["similarity_tau"]["mean"]


def test_op2c_and_lean_invariants() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    op2c = data["op2c"]
    assert op2c["iso_param_spread_pct"] == 0.0
    a6c = op2c["arm_summaries"]["arm6_entity_only_mvcc"]
    a7c = op2c["arm_summaries"]["arm7_tuple_span_mvcc"]
    assert a6c["param_count"] == 10342912
    assert a7c["param_count"] == 10342912
    assert a7c["edited_entity_sibling_attr_acc"]["mean"] == 1.0
    assert a7c["edited_entity_sibling_attr_max_ulp"] == 0
    assert a7c["same_entity_disjoint_rel_commutativity_max_ulp"] == 0
    for cat in (
        "target_state_acc",
        "target_sibling_attr_acc",
        "shared_prefix_acc",
        "shared_suffix_acc",
        "order_swap_acc",
        "non_colliding_acc",
        "safety_acc",
    ):
        assert a7c["multitoken_span"][cat]["mean"] == 1.0
    for ulp_key in (
        "target_sibling_attr_max_ulp",
        "shared_prefix_max_ulp",
        "shared_suffix_max_ulp",
        "order_swap_max_ulp",
        "non_colliding_max_ulp",
        "safety_max_ulp",
        "reason_pure_active_max_ulp",
        "reason_pure_full_max_ulp",
        "rollback_max_ulp",
    ):
        assert a7c["multitoken_span"][ulp_key] == 0

    for r in op2c["runs"]:
        if r["arm_name"] == "arm7_tuple_span_mvcc":
            afe = r["surgical_edits"]["after_fact_edit"]
            assert afe["edited_entity_sibling_attr_max_ulp"] == 0
            assert afe["mvcc_meta"]["same_entity_disjoint_rel_commutativity_max_ulp"] == 0
            assert afe["mvcc_meta"]["mvcc_max_non_target_cos"] < 0.99
            ms = r["multitoken_span_audit"]
            assert ms["max_non_target_cos"] < 0.99
            assert abs(ms["similarity_tau"] - 0.5 * (1.0 + ms["max_non_target_cos"])) < 2e-6
            # Experiment C independent AdamW order diff must remain honestly reported (> 0)
            assert r["surgical_edits"]["cross_fiber_edit_commutativity"]["fact_max_logit_order_diff"] > 0.0

    lean_text = LEAN_PATH.read_text(encoding="utf-8")
    assert len(re.findall(r"^theorem\s+", lean_text, flags=re.MULTILINE)) == 16
    assert re.search(r"\bsorry\b", lean_text) is None
    assert re.search(r"^axiom\s+", lean_text, flags=re.MULTILINE) is None


def test_pass2_disclosed_boundaries_and_invariants() -> None:
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    for arm in ("arm2_hard_bw0", "arm3_hard_bw25", "arm4_hard_bw50"):
        s = data["op2_v3"]["arm_summaries"][arm]
        assert s["grad_reason_into_fact_frob"]["mean"] == 0.0
        assert s["grad_fact_into_reason_frob"]["mean"] == 0.0
        assert s["reason_edit_fact_max_logit_drift"]["mean"] == 0.0
        assert s["cross_edit_fact_order_diff"]["mean"] == 0.0

    a5_runs = [r for r in data["op2b"]["runs"] if r["arm_name"] == "arm5_token_gated_bw50"]
    assert len(a5_runs) == 3
    zero_ulp_seeds = sum(r["surgical_edits"]["after_fact_edit"]["reason_pure_active_max_ulp_diff"] == 0 for r in a5_runs)
    assert zero_ulp_seeds == 2

    a6_runs = [r for r in data["op2b"]["runs"] if r["arm_name"] == "arm6_mvcc_local_fact_edit"]
    assert len(a6_runs) == 3
    for r in a6_runs:
        afe = r["surgical_edits"]["after_fact_edit"]
        assert afe["reason_pure_active_max_ulp_diff"] == 0
        assert afe["reason_pure_full_max_ulp_diff"] == 0
        assert afe["mvcc_meta"]["mvcc_rollback_max_ulp_diff"] == 0
        assert 0.60 < afe["mvcc_meta"]["mvcc_similarity_tau"] < 0.65
        assert afe["mvcc_meta"]["mvcc_max_non_target_cos"] < 0.99

    b = data["pass2_disclosed_boundaries"]
    assert b["arm6_sibling_fact_attr_pre"] == 1.0
    assert b["arm6_sibling_fact_attr_post"] == 0.0
    assert b["arm5_aux_key_detached_h_f"] is True
    assert b["mps_backward_nondeterminism_disclosed"] is True


def test_explainer_and_plates_spec() -> None:
    exp = json.loads(EXPLAINER_PATH.read_text(encoding="utf-8"))
    plates = json.loads(PLATES_PATH.read_text(encoding="utf-8"))
    assert exp["deixiv_id"] == "deixiv:2026.0017"
    assert len(exp["sections"]) == 6
    assert "heroPlate" in exp
    assert all("plate" in s and "plainEnglish" in s for s in exp["sections"])
    assert "equationAnatomy" in exp
    assert "provedVsOpen" in exp and len(exp["provedVsOpen"]["notProved"]) >= 3
    assert "whereItStops" in exp["analogy"]
    assert len({d["type"] for d in exp["diagrams"]}) == 2
    assert plates["plate_count"] == 14
    spec_names = {p["filename"] for p in plates["plates"]}
    assert len(spec_names) == 14
    exp_names = {Path(exp["heroPlate"]["dark"]).name, Path(exp["heroPlate"]["light"]).name}
    for s in exp["sections"]:
        exp_names.add(Path(s["plate"]["dark"]).name)
        exp_names.add(Path(s["plate"]["light"]).name)
    assert exp_names == spec_names
    assert set(plates["alias_hero_filenames"]) == {"2026.0017-dark.webp", "2026.0017-light.webp"}


def test_tex_bib_hygiene_and_denylist() -> None:
    text_exts = {".tex", ".bib", ".json", ".yaml", ".yml", ".py", ".md", ".lean"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in text_exts or "__pycache__" in path.parts:
            continue
        raw = path.read_text(encoding="utf-8")
        tokens = set(re.findall(r"[a-z0-9_/-]+", raw.lower()))
        for tok in tokens:
            assert _sha256_str(tok) not in DENYLIST_HASHES, f"Forbidden token in {path.relative_to(ROOT)}"

    main_tex = MAIN_TEX_PATH.read_text(encoding="utf-8")
    for idx, line in enumerate(main_tex.splitlines(), 1):
        assert not line.lstrip().startswith("%"), f"Full-line comment on line {idx} of paper/main.tex"
        assert re.search(r"(?<!\\)%", line) is None, f"Inline unescaped comment on line {idx} of paper/main.tex"

    # Confirm canonical Volume I IDs (no legacy shifted IDs)
    bib_text = BIB_PATH.read_text(encoding="utf-8")
    assert "2026.0010" in bib_text
    assert "2026.0009" in bib_text
    assert "2026.0006" in bib_text
    assert "2026.0015" in bib_text
    claims_text = CLAIMS_PATH.read_text(encoding="utf-8")
    assert "deixiv:2026.0010" in claims_text
    assert "FACT_ATTR" in main_tex.replace(r"\_", "_")
    assert "0.6092" in main_tex and "0.6221" in main_tex
    assert "receiver" in main_tex and "0.263301" in main_tex
    assert "14.3047" in main_tex and "15.3053" in main_tex
    assert "nondeterminism" in main_tex
    assert "arm7" in main_tex and "TupleSpanMvccProofs.lean" in main_tex
    macros_text = (ROOT / "paper" / "generated_macros.tex").read_text(encoding="utf-8")
    assert "rel\\_pos = 1" in main_tex and "TOK\\_SPAN\\_START" in main_tex
    assert "\\OpTwoCSpanSevenMaxNC" in main_tex and "0.6193" in macros_text
    assert "\\OpTwoCSpanSevenTau" in main_tex and "0.8096" in macros_text
    for m in re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", main_tex, flags=re.DOTALL):
        assert "\\allowbreak" not in m.group(1), "Found \\allowbreak inside equation environment"
    for m in re.finditer(r"\$([^$]+)\$", main_tex):
        assert "\\allowbreak" not in m.group(1), "Found \\allowbreak inside inline math"


def test_seal4_receipt_and_claims() -> None:
    seal4_path = ROOT / "code" / "data" / "seal4_composition_vs_lookup_receipt.json"
    raw = seal4_path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == meta["seal4_composition_vs_lookup_file_sha256"]
    core = {k: v for k, v in data.items() if k not in {"canonical_sha256", "timing_metadata_excluded_from_hash"}}
    canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == data["canonical_sha256"]
    assert data["canonical_sha256"] == meta["seal4_composition_vs_lookup_canonical_sha256"]
    assert data["verify_twice_status"] == "passed"
    assert data["descriptive_summary"]["narrow_falsifier_7_supported"] is True
    assert data["descriptive_summary"]["transformer_mechanism_status"] == "UNIDENTIFIED_BY_ACCURACY_TESTS_ALONE"
    ms = data["model_summaries"]
    assert ms["lookup_2hop_rival"]["param_count"] == 2816
    assert ms["lookup_2hop_rival"]["test_a_seq_disjoint"]["final_acc"]["mean"] == 1.0
    assert ms["lookup_2hop_rival"]["test_b1_op_pair_disjoint"]["unseen_12_or_34"]["final_acc"]["mean"] == 0.094401
    assert ms["lookup_2hop_rival"]["test_b1_op_pair_disjoint"]["unseen_both_12_34"]["final_acc"]["mean"] == 0.129557
    assert ms["blockdiag4_hard_bw50"]["test_b1_op_pair_disjoint"]["unseen_12_or_34"]["final_acc"]["mean"] == 0.886719
    assert ms["blockdiag4_hard_bw50"]["test_b1_op_pair_disjoint"]["unseen_both_12_34"]["final_acc"]["mean"] == 0.767578
    assert ms["blockdiag4_hard_bw50"]["test_b2_direct_sg_holdout"]["unseen_any"]["mean"] == 0.171224
    assert ms["dense_transformer"]["test_b2_direct_sg_holdout"]["unseen_any"]["mean"] == 0.05013
    for r in data["runs"]:
        if r["model_name"] == "blockdiag4_hard_bw50" and r["seed"] in (11, 22):
            assert r["test_c2_causal"]["cand_subspace_swap"]["cf_acc"] == 1.0
            assert r["test_c2_causal"]["raw_self_patch_max_logit_diff"] == 0.0
    tex = MAIN_TEX_PATH.read_text(encoding="utf-8")
    claims = CLAIMS_PATH.read_text(encoding="utf-8")
    exp = EXPLAINER_PATH.read_text(encoding="utf-8")
    for text in (tex, claims, exp):
        assert "SEAL-4" in text and "2,816" in text
    assert "0.094401" in tex and "0.886719" in tex and "0.171224" in tex and "0.050130" in tex

"""Verification suite for deixiv:2026.0009 receipts, Lean proofs, explainer, and stealth hygiene."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_receipts_and_macros_exist() -> None:
    raw = (ROOT / "code/data/receipts.json").read_bytes()
    receipts = json.loads(raw.decode("utf-8"))
    meta = json.loads((ROOT / "deixiv/metadata.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == meta["receipts_sha256"], "Master receipt SHA-256 mismatch"
    assert receipts["paper_id"] == "deixiv:2026.0009"
    assert receipts["lean_summary"]["sorry_count"] == 0
    assert receipts["lean_summary"]["native_decide_count"] == 0
    assert receipts["lean_summary"]["custom_axiom_count"] == 0
    assert receipts["lean_summary"]["public_theorems"] == 76
    assert receipts["lean_summary"]["total_theorems"] == 78
    assert receipts["qwen08b"]["rollback_heldout_max_abs"] == 0.0
    assert receipts["qwen08b"]["rollback_heldout_max_ulp"] == 0
    assert receipts["sdk_diffs"]["gpt2_vs_distilgpt2"]["verdict"] == "SIGN_TOPOLOGY_SHIFT"
    assert receipts["sdk_diffs"]["builtin_demo_self"]["verdict"] == "CLEAN_DELTA"
    assert (ROOT / "paper/generated_macros.tex").exists()
    for i in range(1, 6):
        assert (ROOT / f"paper/figures/fig{i}.pdf").stat().st_size > 5000
        assert (ROOT / f"deixiv/fig{i}.png").stat().st_size > 10000
    tb = receipts["track_b_2_5b_cooldown"]
    assert tb["cooldown_2_625b_sha256"] == "c717af5e312ffe40f28d886e1561431f727dc6352efba290607d84337ba47099"
    assert tb["bf16_pe_forensics"]["gb_exploded_slices_gt_100"] == 15
    assert tb["bf16_pe_forensics"]["std_exploded_tensors_gt_100"] == 0
    assert tb["bf16_pe_forensics"]["canary_step100_opt2_tensors_gt_100"] == []
    assert tb["bf16_pe_forensics"]["canary_step100_opt2_bad_nonfinite_params"] == []
    assert tb["bf16_pe_forensics"]["canary_step350_opt2_tensors_gt_100"] == []
    assert tb["l4_cooldown_2_625b"]["gb_mvcc_zero_ulp"]["rollback_max_fp32_ulp_diff"] == 0
    assert tb["l4_cooldown_2_625b"]["prereg_bpb_tax_pass"] is False


def test_f1_f2_f3_f4_audit_invariants() -> None:
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    macros = (ROOT / "paper/generated_macros.tex").read_text(encoding="utf-8")
    explainer_txt = (ROOT / "deixiv/explainer.json").read_text(encoding="utf-8")
    tex_all = tex + "\n" + macros
    combined = tex_all + "\n" + explainer_txt
    assert "79.6B" not in combined and "79.6\\,B" not in combined
    assert "1.099322" in tex_all and "1.099860" in tex_all and "1.085866" in tex_all
    assert "1.069838" in tex_all and "1.069825" in tex_all and "1.036752" in tex_all
    assert "91.57" in tex_all and "176.11" in tex_all and "179.50" in tex_all
    assert "9.44" in tex_all and "5.67" in tex_all
    assert "2612.08388" in (ROOT / "paper/references.bib").read_text(encoding="utf-8")
    blocked_file_hashes = {
        "a25d89eb3cf293c198d930928ad3dfba24fce46c5ecad6863377b76614c231b9",
        "565088baa6d6be767310ecca9228b2994517dc24c20a692630897b78e82d931d",
    }
    for f in ROOT.rglob("*"):
        if f.is_file():
            fh = hashlib.sha256(f.name.lower().encode("utf-8")).hexdigest()
            assert fh not in blocked_file_hashes, f"Forbidden file present: {f.name}"
    explainer = json.loads(explainer_txt)
    assert explainer["heroPlate"]["dark"] == "assets/plates/explainer-2026.0009-dark.webp"
    assert explainer["heroPlate"]["light"] == "assets/plates/explainer-2026.0009-light.webp"
    for idx in range(1, 6):
        sec = explainer["sections"][idx - 1]
        assert sec["plate"]["dark"] == f"assets/plates/explainer-2026.0009-s{idx}-dark.webp"
        assert sec["plate"]["light"] == f"assets/plates/explainer-2026.0009-s{idx}-light.webp"


def test_explainer_passes_deixiv_validator() -> None:
    sys.path.insert(0, str(ROOT.parent.parent / "deixiv/scripts"))
    import build_explainer as be  # type: ignore

    payload = json.loads((ROOT / "deixiv/explainer.json").read_text(encoding="utf-8"))
    errs = be.validate_explainer_payload(payload, {"paperId": "2026.0009"})
    assert errs == [], f"Explainer validation failed: {errs}"
    all_paras = [p for s in payload["sections"] for p in s["paragraphs"]]
    fk = be.flesch_kincaid_grade(" ".join(all_paras))
    assert fk <= 9.0, f"Flesch-Kincaid grade {fk:.2f} exceeds 9.0 target"


def test_stealth_fence_zero_leaks() -> None:
    # SHA-256 digests of lowercase forbidden internal tokens (no plaintext denylist stored here).
    blocked_token_hashes = {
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
        "5ca5b0a282be5bb018f84fcf5463304b71762259c45a389b7489aafa27bad55d",
        "31d1b3d540ecf85228db7797efbe7d198ec5406abd3f6e64f27f684e9a312d29",
        "1e3bd9448dc9acaac82c80436f91c52c22ac52f27d52c06994d0fd1edfb375ff",
        "2514a008709bf46e841c16348ff0d010096ee4fba6180dc340529e195ffe5348",
        "945e7d0f4d61fb1e1e2c0e92d338838053b4fd4cc658ddb47ce81b980879bda2",
    }
    blocked_path_hashes = {
        "fefe42384ad46a5828ab852bda80a6ddec42f2e473efc2481b284df903b315d8",
        "bf43e8c5a0116fc3be348adbffe7fac1d89d29d54d5639cc8f33238089f6dffa",
    }
    word_re = re.compile(r"[a-z0-9_-]+")
    path_re = re.compile(r"/[a-z0-9_]+/[a-z0-9_]+", re.IGNORECASE)
    scan_dirs = [ROOT / "paper", ROOT / "deixiv", ROOT / "CLAIMS.yaml", ROOT / "code"]
    bad: list[str] = []
    for target in scan_dirs:
        files = [target] if target.is_file() else list(target.rglob("*"))
        for f in files:
            if not f.is_file() or f.suffix in {".pdf", ".png", ".aux", ".log", ".out", ".bbl", ".blg", ".pyc"}:
                continue
            if f.name in {"generate_artifacts.py"}:
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore").lower()
            for tok in word_re.findall(txt):
                h = hashlib.sha256(tok.encode("utf-8")).hexdigest()
                if h in blocked_token_hashes:
                    bad.append(f"{f.relative_to(ROOT)}: token_sha={h[:12]}")
            for seg in path_re.findall(txt):
                h = hashlib.sha256(seg.encode("utf-8")).hexdigest()
                if h in blocked_path_hashes:
                    bad.append(f"{f.relative_to(ROOT)}: path_sha={h[:12]}")
    assert bad == [], f"Stealth violations found: {bad}"


def test_zero_em_dashes_or_contractions_in_paper() -> None:
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    body = re.sub(r"(?<!\\)%.*$", "", tex, flags=re.M)
    assert "---" not in body, "Found LaTeX em-dash '---' in main.tex"
    assert "—" not in body, "Found Unicode em-dash in main.tex"
    assert not re.search(r"\b(?:isn't|aren't|doesn't|don't|can't|won't|didn't|wasn't|weren't)\b", body, re.I)


def test_seal3_pareto_receipt_and_claims() -> None:
    path = ROOT / "code/data/seal3_gpt2_pareto_receipt.json"
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    meta = json.loads((ROOT / "deixiv/metadata.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == meta["seal3_gpt2_pareto_file_sha256"]
    exclude = {"canonical_sha256", "replay_sha256", "verify_twice_identical"}
    body = {k: v for k, v in data.items() if k not in exclude}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == data["canonical_sha256"]
    assert data["canonical_sha256"] == meta["seal3_gpt2_pareto_canonical_sha256"]
    assert data["verify_twice_identical"] is True
    assert data["d3_anchor"]["dominant_outlier_dim"] == 496
    assert data["d3_anchor"]["rank_sweep"][-1]["pre_barrier_eps_max_l2"] == 147.93113857
    ps = data["pareto_summary"]
    assert ps["non_clamped_meets_util80_and_chance_all_5_train_frozen_observers"] == []
    assert ps["non_clamped_meets_util80_and_ifc_eps"] == []
    ops = {o["name"]: o for o in data["operating_points"]}
    inlp4 = ops["classifier_inlp_r4"]
    assert round(inlp4["utility"]["top1_agreement_with_clean"], 3) == 0.489
    assert inlp4["leakage"]["diff_template_train_to_test_auroc"] == 0.5
    assert inlp4["leakage"]["adaptive_linear_probe"]["auroc"] == 0.5
    assert inlp4["leakage"]["adaptive_linear_iso_probe"]["auroc"] == 0.5
    assert round(inlp4["leakage"]["adaptive_mlp_iso_probe"]["auroc"], 3) == 0.597
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    claims = (ROOT / "CLAIMS.yaml").read_text(encoding="utf-8")
    exp = (ROOT / "deixiv/explainer.json").read_text(encoding="utf-8")
    for text in (tex, claims, exp):
        assert "0.489" in text and "0.597" in text and "0.500" in text and "SEAL-3" in text

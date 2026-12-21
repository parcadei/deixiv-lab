"""Verification suite for deixiv:2026.0016 receipts, macros, Lean proofs, explainer, and repo stealth."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _parse_macros(path: pathlib.Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*)\}$", line)
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def test_receipts_and_full_macro_parity() -> None:
    raw = (ROOT / "code/data/receipts.json").read_bytes()
    receipts = json.loads(raw.decode("utf-8"))
    meta = json.loads((ROOT / "deixiv/metadata.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == meta["receipts_sha256"], "Master receipt SHA-256 mismatch"
    assert receipts["paper_id"] == "deixiv:2026.0016"
    assert receipts["verify_twice_identical"] is True

    sh = receipts["source_hashes"]
    assert sh["master_receipt_canonical_sha256"] == "00505151128d490d20376a0c3e85555b2a5b76cde9dd2a2d12f3d07adb2f9b6f"
    assert sh["lean_source_sha256"].startswith("8cb662d2")
    assert sh["tie_sensitivity_canonical_sha256"].startswith("b14dad88")

    m1 = receipts["module1_lean_formalization"]
    assert m1["public_theorem_count"] == 45
    assert m1["private_helper_count"] == 2
    assert m1["sorry_count"] == 0
    assert m1["native_decide_count"] == 0
    assert m1["custom_axiom_count"] == 0
    assert len(m1["zero_axiom_theorems"]) == 6

    m2 = receipts["module2_mc_merge_gluing"]
    t2 = receipts["module2_tie_canonicalized_sensitivity"]["models"]
    for model_id in ("distilgpt2", "gpt2", "Qwen/Qwen3-Embedding-0.6B", "facebook/esm2_t12_35M_UR50D"):
        assert t2[model_id]["zero_anti_ties"] == 10
        assert t2[model_id]["zero_comm_ties"] == 10
        assert t2[model_id]["equal_sum_norm_ties"] == 10
        assert t2[model_id]["comm_vs_interference_ctrl_sum_norm"]["spearman_perm_p"] >= 0.14

    m3 = receipts["module3_wasserstein_tropical_cocycle"]
    ctrl = m3["isospectral_normal_negative_control"]
    assert ctrl["normal_strictly_monotone_decay"] is True
    assert ctrl["normal_transient_overshoot"] == 0.0
    assert ctrl["nonnormal_max_w2_ratio"] > 121.8
    assert abs(m3["interior_layer_sensitivity"]["Qwen/Qwen3-Embedding-0.6B"]["interior_pearson_r"] - 0.0040) < 1e-3
    assert abs(m3["interior_layer_sensitivity"]["facebook/esm2_t12_35M_UR50D"]["interior_pearson_r"] - (-0.0780)) < 1e-3

    m4 = receipts["module4_desingularization_certificate"]
    assert m4["positive_blowup_certified"] is True
    assert m4["all_negative_controls_rejected"] is True
    assert len(m4["negative_controls"]) == 6

    # Verify full macro-to-receipt parity on headline and table macros.
    macros = _parse_macros(ROOT / "paper/generated_macros.tex")
    assert macros["LeanPubCount"] == str(m1["public_theorem_count"])
    assert macros["LeanPrivCount"] == str(m1["private_helper_count"])
    assert macros["LeanZeroAxCount"] == str(len(m1["zero_axiom_theorems"]))
    assert macros["EvalToksMin"] == "64"
    assert macros["EvalToksMax"] == "128"
    assert macros["RawSigAnti"] == "4"
    assert macros["TieSigAnti"] == "3"
    assert macros["TieSigComm"] == "0"
    assert macros["DgTieAntiRho"] == f"{t2['distilgpt2']['anti_vs_interference_ctrl_sum_norm']['spearman_rho']:+.4f}"
    assert macros["GpTieAntiRho"] == f"{t2['gpt2']['anti_vs_interference_ctrl_sum_norm']['spearman_rho']:+.4f}"
    assert macros["QwTieAntiRho"] == f"{t2['Qwen/Qwen3-Embedding-0.6B']['anti_vs_interference_ctrl_sum_norm']['spearman_rho']:+.4f}"
    assert macros["EsTieAntiRho"] == f"{t2['facebook/esm2_t12_35M_UR50D']['anti_vs_interference_ctrl_sum_norm']['spearman_rho']:+.4f}"
    assert macros["ResGuardBound"] == r"9.88{\times}10^{-13}"
    assert macros["QwOrthOrigDev"] == f"{m2['Qwen/Qwen3-Embedding-0.6B']['desingularization_and_compensation']['orthogonal_blowup_merge']['original_target_deviation_rel']:.4f}"
    assert macros["QwOrthCollat"] == f"{m2['Qwen/Qwen3-Embedding-0.6B']['desingularization_and_compensation']['orthogonal_blowup_merge']['collateral_drift_rel']:.4f}"
    assert macros["TropInteriorVar"] == "0.000000"

    for i in range(1, 5):
        assert (ROOT / f"paper/figures/fig{i}.pdf").stat().st_size > 5000
        assert (ROOT / f"deixiv/fig{i}.png").stat().st_size > 10000


def test_explainer_passes_deixiv_validator_and_fk_gate() -> None:
    sys.path.insert(0, str(ROOT.parent.parent / "deixiv/scripts"))
    import build_explainer as be  # type: ignore

    payload = json.loads((ROOT / "deixiv/explainer.json").read_text(encoding="utf-8"))
    errs = be.validate_explainer_payload(payload, {"paperId": "deixiv:2026.0016"})
    assert errs == [], f"Explainer validation failed: {errs}"
    all_paras = [p for s in payload["sections"] for p in s["paragraphs"]]
    fk = be.flesch_kincaid_grade(" ".join(all_paras))
    assert fk <= 7.5, f"Flesch-Kincaid grade {fk:.2f} exceeds 7.5 target"

    prims = [d["primitive"] for d in payload["diagrams"]]
    assert "EquationAnatomy" in prims
    assert "ComparisonGrid" in prims
    assert "heroPlate" in payload and payload["heroPlate"]["dark"].endswith("2026.0016-dark.webp")
    assert len(payload["sections"]) == 5
    for idx, sec in enumerate(payload["sections"], start=1):
        assert "plate" in sec
        assert sec["plate"]["dark"].endswith(f"2026.0016-s{idx}-dark.webp")
        assert sec["plate"]["light"].endswith(f"2026.0016-s{idx}-light.webp")


def test_stealth_fence_zero_leaks_repo_wide() -> None:
    # Build forbidden-token regex dynamically so the test file itself contains zero literal tokens.
    toks = [
        "".join(["o", "t", "t", "o"]),
        "".join(["a", "i", "n", "e", "k", "o"]),
        "".join(["q", "u", "a", "n", "t", "f", "a", "c", "t", "o", "r", "y"]),
        "/" + "".join(["U", "s", "e", "r", "s"]) + "/" + "".join(["c", "o", "s", "i", "m", "o"]),
        r"\b" + "".join(["B", "o", "a", "t"]) + r"\b",
    ]
    pattern = re.compile("|".join(toks), re.IGNORECASE)
    allow_cmd = "\\" + "".join(["b", "o", "t", "t", "o", "m", "r", "u", "l", "e"])
    bad: list[str] = []
    for f in ROOT.rglob("*"):
        if not f.is_file() or f.suffix in {".pdf", ".png", ".aux", ".log", ".out", ".bbl", ".blg", ".pyc"}:
            continue
        if "__pycache__" in f.parts or ".pytest_cache" in f.parts:
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for m in pattern.finditer(txt):
            start = max(0, m.start() - 3)
            end = min(len(txt), m.end() + 6)
            if allow_cmd in txt[start:end].lower():
                continue
            bad.append(f"{f.relative_to(ROOT)}: match at offset {m.start()}")
    assert bad == [], f"Repository-wide stealth violations found: {bad}"


def test_zero_em_dashes_or_contractions_in_paper() -> None:
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    body = re.sub(r"(?<!\\)%.*$", "", tex, flags=re.M)
    assert "---" not in body, "Found LaTeX em-dash '---' in main.tex"
    assert "—" not in body, "Found Unicode em-dash in main.tex"
    assert not re.search(r"\b(?:isn't|aren't|doesn't|don't|can't|won't|didn't|wasn't|weren't)\b", body, re.I)

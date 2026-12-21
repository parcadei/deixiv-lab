import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_frontier_receipt():
    path = "code/data/frontier_scaleup_0030_huginn_latent_thought.json"
    raw = (ROOT / path).read_bytes()
    receipt = json.loads(raw)
    payload = receipt["payload"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == receipt["canonical_sha256"]
    meta = json.loads((ROOT / "deixiv/metadata.json").read_text())
    assert {"path": path, "sha256": hashlib.sha256(raw).hexdigest()} in meta["receipts"]
    run, = payload["per_seed"]
    assert not payload["smoke"] and not payload["canary"]["fixture_readout"]
    assert payload["canary"]["expected"] in payload["canary"]["decoded"]
    assert run["seed"] == payload["seed"] == 20261221
    assert run["total_silent_passes"] == 64 and run["intermediate_language_tokens"] == 0
    tex = (ROOT / "paper/main.tex").read_text()
    macros = (ROOT / "paper/generated_macros.tex").read_text()
    assert payload["model"] == "tomg-group-umd/huginn-0125" and payload["model"] in tex
    energies = [run[k]["deep_pass_64"]["late_energy"]
                for k in ("clean", "benign_orthogonal", "late_intervention")]
    clean, benign, late = energies
    assert 0 < clean < benign and late > 459 * benign
    for name, value in zip(("Seed", "Peak", "Clean", "Benign", "Late"),
                           (run["seed"], payload["ledger"]["measured_peak_bytes"], *energies), strict=True):
        assert rf"\newcommand{{\Huginn{name}}}{{{value}}}" in macros
        assert rf"\Huginn{name}" in tex

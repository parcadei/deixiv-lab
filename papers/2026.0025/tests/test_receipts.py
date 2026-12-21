import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = "code/data/frontier_scaleup_0025_0026_transcoder_darkmatter_14b.json"


def test_frontier_receipt():
    raw = (ROOT / FILE).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "dda63ffc354a18400ce7095f5e0440a8382c811e53625cc7115920d1c23400ad"
    meta = json.loads((ROOT / "deixiv/metadata.json").read_text())
    assert {"path": FILE, "sha256": digest} in meta["receipts"]
    receipt = json.loads(raw)
    live = receipt["payload"]
    canonical = json.dumps(live, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == receipt["canonical_sha256"]
    assert live["smoke"] is False and live["canary"]["fixture_readout"] is False
    model = live["model"]
    path = live["module_a_clt_faithfulness"]["per_model"][model]
    assert path["has_affine_skip"] is False and path["cal_skip_shortcut_fraction"] == 0
    assert path["cal_path_commutator_rec_defect"] > 0.61
    routing = live["module_b_bilinear_qk_routing"]["per_model"][model]
    macros = (ROOT / "paper/generated_macros.tex").read_text()
    for value in (
        model, path["transcoder"], path["cal_path_commutator_norm_defect"],
        path["cal_path_commutator_recovery"], path["cal_path_commutator_rec_defect"],
        *routing["rope_displacement_ablation"].values(),
        *(row["factored_svd_live_prob_r2"] for row in routing["rank_sweep"]),
    ):
        assert f"{{{value}}}" in macros

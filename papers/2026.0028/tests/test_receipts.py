import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTIER = "code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json"


def test_receipts():
    metadata = json.loads((ROOT / "deixiv/metadata.json").read_text())
    hashes = {r["path"]: r["sha256"] for r in metadata["receipts"]}
    assert hashes[FRONTIER] == "771a90fe8957bcaf0c44b33a52a520cd9c858ef79785735195e506551ed6339c"
    assert hashes["code/data/v3_3_world_model_surgery_receipt.json"] == metadata["receipts_file_sha256"]
    for path, digest in hashes.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest


def test_frontier_frame_b():
    receipt = json.loads((ROOT / FRONTIER).read_text())
    payload = receipt["payload"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == receipt["canonical_sha256"]
    assert payload["smoke"] is False
    assert payload["model"] == "Qwen/Qwen3-14B"
    assert payload["seed"] == 20261221
    assert payload["device"] == "cuda:0"
    assert payload["ledger"]["measured_peak_bytes"] == 30505172992
    model = payload["domain_2_pretrained_llms"]["models"][payload["model"]]
    assert model["scenarios"]["container_transfer"] == {
        "n_eval_pairs_frame_b": 8,
        "frame_b_zero_shot_acc": 1.0,
        "frame_b_mean_surgery_margin_shift": 0.046875,
        "frame_b_flip_to_donor_rate": 0.0,
        "frame_b_surgery_comm_rate": 0.0,
    }

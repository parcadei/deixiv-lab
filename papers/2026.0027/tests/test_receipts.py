import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTIER = "code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json"


def test_receipt_manifest():
    expected = {
        "code/data/v3_2_agent_kv_receipt.json": "859e69c20c49f92f6797e6b49d872b9a22c11310dd78c1dda23336c2ed8d86b7",
        FRONTIER: "771a90fe8957bcaf0c44b33a52a520cd9c858ef79785735195e506551ed6339c",
    }
    metadata = json.loads((ROOT / "deixiv/metadata.json").read_bytes())
    assert metadata["receipts"] == [
        {"path": path, "sha256": digest} for path, digest in expected.items()
    ]
    for path, digest in expected.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest


def test_frontier_replay():
    receipt = json.loads((ROOT / FRONTIER).read_bytes())
    payload = receipt["payload"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == receipt["canonical_sha256"]
    assert payload["smoke"] is False
    assert payload["model"] == "Qwen/Qwen3-14B"
    run = payload["models"][payload["model"]]
    assert run["horizon_steps"] == len(run["trajectory"]) == 50
    assert [step["tool"] for step in run["trajectory"]] == ["A", "B"] * 25
    assert run["mvcc_rollback"] == {
        "replays": 50, "max_post_replay_ulp_diff": 0, "max_mvcc_logit_diff": 0,
    }

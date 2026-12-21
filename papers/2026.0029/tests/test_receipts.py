import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTIER = "code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json"


def test_frontier_receipt():
    entries = json.loads((ROOT / "deixiv/metadata.json").read_text())["receipts"]
    hashes = {item["path"]: item["sha256"] for item in entries}
    if hashes[FRONTIER] != "771a90fe8957bcaf0c44b33a52a520cd9c858ef79785735195e506551ed6339c":
        raise AssertionError("Frontier receipt pin changed")
    for path, digest in hashes.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Receipt mismatch: {path}")
    receipt = json.loads((ROOT / FRONTIER).read_text())
    canonical = json.dumps(receipt["payload"], sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != receipt["canonical_sha256"]:
        raise AssertionError("Frontier payload mismatch")

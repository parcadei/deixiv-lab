import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
meta = json.loads((root/"deixiv/metadata.json").read_text())
data = sorted((root/"code/data").glob("*.json"))


def test_receipts():
    assert len(data) == len(meta["receipts"]) == 8
    for f, record in zip(data, meta["receipts"]):
        assert root/record["file"] == f
        assert hashlib.sha256(f.read_bytes()).hexdigest() == record["sha256"]
        obj = json.loads(f.read_text())
        raw = json.dumps(obj.get("payload", obj), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == record["canonicalSha256"] == obj.get("canonical_sha256", digest)


def test_controls():
    cpu, gpt, horizon, ink, qwen, reset, adapter, oas = [
        d.get("payload", d) for d in (json.loads(f.read_text()) for f in data)]
    for model in (qwen, gpt, ink):
        assert [r["text"] for r in model["seal9"]["rows"]] == [r["text"] for r in cpu["seal9"]["rows"]]
    ctx = horizon["worldline_context_scaling"]
    assert max(map(int,ctx)) == 4096 and all(r["hard"] == 0 for r in ctx.values())
    arms = reset["arms"]
    assert round(arms["attn_only_hard"]["hidden_delta"], 2) == 14.49
    fixed = arms["attn_plus_conv_reset_hard"]["rows"]
    assert len(fixed) == 16 and all(r["suffix_equal"] and r["hidden_delta"] == 0 for r in fixed)
    assert adapter["after"]["digit_acc"] == adapter["after"]["bleed"] == adapter["last_loss"] == 0
    assert len(adapter["held_out"]) == 16
    assert [s["delta_accuracy"] for s in oas["readouts"]["final"]["sweep"]] == [0.390625,0.109375,0,-0.015625]


def test_lean_inventory():
    names = []
    for f in sorted((root/"lean").glob("*.lean")):
        src = f.read_text()
        assert not re.search(r"\b(sorry|native_decide|admit|axiom)\b", src)
        for ns, body in re.findall(r"^namespace (\w+)\n(.*?)^end \1$", src, re.M | re.S):
            names.extend(ns+"."+name for name in re.findall(r"^theorem (\w+)", body, re.M))
    assert names == meta["leanTheorems"] and len(set(names)) == 74


def test_release():
    pdf = root/"paper/main.pdf"
    assert pdf.read_bytes() == (root/"deixiv/main.pdf").read_bytes()
    info = subprocess.check_output(["pdfinfo", pdf], text=True)
    assert int(re.search(r"Pages:\s+(\d+)", info)[1]) == meta["pageCount"]
    assert meta["bibtex"] == (root/"deixiv/citation.bib").read_text()
    assert len(meta["figures"]) == 4
    for fig in meta["figures"]:
        assert (root/"paper/figures"/(fig["id"]+".pdf")).read_bytes().startswith(b"%PDF")
        png = (root/"deixiv"/Path(fig["file"]).name).read_bytes()
        assert struct.unpack_from(">IIB",png,png.index(b"pHYs")+4) == (11811,11811,1)
    guide = json.loads((root/"deixiv/explainer.json").read_text())
    assert guide["paperId"] == meta["id"] == "deixiv:2026.0038"
    assert all(d["afterSectionId"] in {s["id"] for s in guide["sections"]} for d in guide["diagrams"])


def test_distribution_scan():
    slash = chr(47)
    markers = (f"{slash}Users{slash}".encode(), f"{slash}home{slash}".encode())
    for f in root.rglob("*"):
        if any(p in ("__pycache__", ".pytest_cache") for p in f.parts):
            continue
        if f.is_file():
            raw = f.read_bytes()
            assert not any(m in raw for m in markers), f
    pdf_txt = subprocess.check_output(["pdftotext", root/"paper/main.pdf", "-"])
    assert not any(m in pdf_txt for m in markers)

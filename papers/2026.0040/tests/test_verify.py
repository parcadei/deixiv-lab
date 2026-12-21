import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT/"deixiv/metadata.json").read_text())


def test_hashes():
    files = sorted(ROOT.glob("code/data/*.json"))
    assert len(files) == 7
    for file, item in zip(files, META["receipts"], strict=True):
        assert file == ROOT/item["file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == item["sha256"]
        data = json.loads(file.read_text())
        raw = json.dumps(data["payload"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert hashlib.sha256(raw.encode()).hexdigest() == data["canonical_sha256"] == item["canonicalSha256"]


def test_proof():
    source = (ROOT/"lean/CryptoThreeLayer.lean").read_text()
    assert not re.search(r"\b(sorry|native_decide|admit|axiom)\b", source)
    names = re.findall(r"^theorem (\w+)", source, re.M)
    assert names == META["leanTheorems"] and len(names) == 12


def test_package():
    site = ROOT/"deixiv"
    pdf = site/"main.pdf"
    assert pdf.read_bytes() == (ROOT/"paper/main.pdf").read_bytes()
    info = subprocess.check_output(["pdfinfo",pdf], text=True)
    assert int(re.search(r"Pages:\s+(\d+)",info)[1]) == META["pageCount"]
    assert (site/"citation.bib").read_text() == META["bibtex"]
    guide = json.loads((site/"explainer.json").read_text())
    assert guide["paperId"] == META["id"] == "deixiv:2026.0040"
    for plate in [guide["heroPlate"]] + [s["plate"] for s in guide["sections"]]:
        for mode in ("dark","light"):
            assert (site/"plates"/Path(plate[mode]).name).is_file()
    assert len(META["figures"]) == 4
    for fig in META["figures"]:
        png = (site/Path(fig["file"]).name).read_bytes()
        offset = png.index(b"pHYs")+4
        assert png[offset:offset+9] == (11811).to_bytes(4,"big")*2+b"\x01"
        assert (ROOT/"paper/figures"/(fig["id"]+".pdf")).read_bytes().startswith(b"%PDF")


def test_release_vocabulary():
    slash = chr(47)
    markers = (f"{slash}Users{slash}".encode(), f"{slash}home{slash}".encode())
    for file in ROOT.rglob("*"):
        if any(p in ("__pycache__", ".pytest_cache", ".audit") for p in file.parts):
            continue
        if file.is_file():
            raw = file.read_bytes()
            assert not any(m in raw for m in markers), file

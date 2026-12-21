import hashlib
import json
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
meta = json.loads((root/"deixiv/metadata.json").read_bytes())
paths = sorted((root/"code/data").glob("*.json"))
docs = [json.loads(p.read_bytes()) for p in paths]
s, stage, t, last = [j["payload"] for j in docs]


def test_receipts():
    assert len(paths) == len(meta["receipts"]) == 4
    assert hashlib.sha256(b"".join(f.read_bytes() for f in paths)).hexdigest() == "6d157668edb971ed7ccfcc235f376bcde5bcb5b9c898934b289f480a863d88ac"
    for f, j, row in zip(paths, docs, meta["receipts"]):
        assert root/row["file"] == f
        assert hashlib.sha256(f.read_bytes()).hexdigest() == row["sha256"]
        raw = json.dumps(j["payload"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        assert hashlib.sha256(raw.encode()).hexdigest() == row["canonicalSha256"] == j["canonical_sha256"]
    assert stage["stage0_sha256"] == docs[0]["source_sha256"]
    assert stage["trials_sha256"] == t["stage1_sha256"]
    assert last["track1_sha256"] == docs[2]["canonical_sha256"]
    assert s["files"]["data/seal9_multilingual.jsonl"] == t["data_sha256"] == last["data_sha256"]
    k = s["integer_kernel"]
    assert k["tables"] * k["worlds"] == k["evaluations"] == 80640 and k["memcmp"] == 0


def test_stage_and_pairs():
    m = t["metrics"]
    assert stage["controlled"] == m["arm3a"]
    assert stage["live"]["verdict"] == m["arm3a"]["verdict"] == m["arm3b"]["verdict"] == "KILL"
    assert stage["live"]["G2"]["per_language"]["en"]["arms"]["arm3"]["caught"] == 0
    errors = {r["id"]:r["error"] for r in last["part_a"]["trials"]}
    for lang, old, new in [("en",6,52),("zh",46,43)]:
        rows = [r for r in t["trials"] if r["lang"] == lang]
        assert len(rows) == 120 and len({r["prompt"] for r in rows}) == 60
        assert all(x["labels"][0] != x["labels"][1] and
                   (x["arm3b"]=="YES") == ((x["raw"]=="YES")==x["labels"][0]) for x in rows)
        wrong = [r for r in rows if errors[r["id"]]]
        assert len(wrong) == 60
        for key, count in [("arm3a",old),("arm3b",new)]:
            v = m[key]["G2"]["per_language"][lang]["arms"]["arm3"]
            assert sum(r[key]=="NO" for r in wrong) == v["caught"] == count
            assert sum(r[key]=="YES" and not errors[r["id"]] for r in rows) == v["clean_accepted"]
        pair = m["arm3b_vs_arm3a"][lang]
        assert pair["wins"] == sum(r["arm3a"]=="YES" and r["arm3b"]=="NO" for r in wrong)
        assert pair["wins"]-pair["losses"] == new-old


def test_abstention():
    a,b = last["part_a"], last["part_b"]
    for key,n in zip(("track1","zh","en","dual"),(43,44,49,38)):
        v = a["metrics"][key]
        assert sum(r["error"] and r[key]=="FALSE" for r in a["trials"]) == v["caught"] == n
        assert sum(not r["error"] and r[key]=="TRUE" for r in a["trials"]) == v["accepted"] == n
    assert sum(r["dual"]=="GAP" for r in a["trials"]) == 34
    assert all(r["dual"]==(r["en"] if r["en"]==r["zh"] else "GAP") for r in a["trials"])
    u = [r for r in b["trials"] if not r["grounded"]]
    assert len(u)==20 and all(r["initial"]=="GAP" and r["post"]==r["gold"] for r in u)
    assert all(r["initial"]==r["forced"]==r["gold"] for r in b["trials"] if r["grounded"])
    assert sum(r["clarified"]==r["gold"] for r in u)==9
    missed = [r for r in u if r["forced"]=="GAP"]
    assert len(missed)==1 and missed[0]["forced_raw"].strip().endswith("**A**")


def test_package():
    names = []
    for f in sorted((root/"lean").glob("*.lean")):
        src = f.read_text()
        assert not re.search(r"\b(sorry|native_decide|admit|axiom)\b",src)
        ns = re.search(r"namespace (\w+)",src)[1]
        names += [ns+"."+n for n in re.findall(r"^theorem (\w+)",src,re.M)]
    assert len(names)==18 and names==meta["leanTheorems"]
    pdf = root/"deixiv/main.pdf"
    assert pdf.read_bytes()==(root/"paper/main.pdf").read_bytes()
    assert int(re.search(rb"Pages:\s+(\d+)",subprocess.check_output(["pdfinfo",pdf]))[1])==meta["pages"]
    assert json.loads((root/"deixiv/explainer.json").read_bytes())["paperId"]==meta["id"]
    assert len(meta["figures"])==4
    for i in range(1,5):
        assert (root/f"paper/figures/fig{i}.pdf").read_bytes().startswith(b"%PDF")
        png=(root/f"deixiv/fig{i}.png").read_bytes()
        pos=png.index(b"pHYs")+4
        assert png[pos:pos+9]==bytes.fromhex("00002e2300002e2301")


def test_stealth():
    slash = chr(47)
    markers = (f"{slash}Users{slash}".encode(), f"{slash}home{slash}".encode())
    for f in root.rglob("*"):
        if any(p in ("__pycache__", ".pytest_cache") for p in f.parts):
            continue
        if f.is_file():
            raw = f.read_bytes()
            assert not any(m in raw for m in markers), f
            if f.suffix == ".pdf":
                pdf_txt = subprocess.check_output(["pdftotext", f, "-"])
                assert not any(m in pdf_txt for m in markers), f

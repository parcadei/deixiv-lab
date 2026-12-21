import hashlib
import json
import re
import subprocess
from pathlib import Path

title = "Legible Reasoning by Construction: Hard Worldlines, DFA Proof Seams, Causal Introspection & OAS-KFAC Bongard"
bib = r"""@misc{dei_2026_0038,
  author = {dei},
  title = {{TITLE}},
  year = {2026},
  month = dec,
  note = {deixiv:2026.0038},
  url = {https://deixiv.org/papers/2026.0038/}
}
""".replace("TITLE", title.replace("&", r"\&"))
Path("deixiv/citation.bib").write_text(bib)
receipts = []
for f in sorted(Path("code/data").glob("*.json")):
    raw = f.read_bytes()
    d = json.loads(raw)
    canonical = json.dumps(d.get("payload", d), sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False).encode()
    receipts.append(dict(file=str(f), sha256=hashlib.sha256(raw).hexdigest(),
                         canonicalSha256=hashlib.sha256(canonical).hexdigest()))
theorems = []
for f in sorted(Path("lean").glob("*.lean")):
    for line in f.read_text().splitlines():
        if line.startswith("namespace "):
            ns = line.split()[1]
        if line.startswith("theorem "):
            theorems.append(ns+"."+line.split()[1])
tex = Path("paper/main.tex").read_text()
abstract = {k.lower(): v.replace(r"\%", "%") for k,v in re.findall(r"\\textbf\{(\w+)\.\} (.*)",tex)}
pages = int(re.search(r"Pages:\s+(\d+)", subprocess.check_output(["pdfinfo","paper/main.pdf"],text=True))[1])
base = "assets/papers/2026.0038/"
figures = [dict(id="fig"+i,file=base+"fig"+i+".png",caption=c.replace(r"\%","%"))
           for i,c in re.findall(r"\\plotpanel\{(\d)\}\{(.*)\}",tex)]
metadata = dict(id="deixiv:2026.0038",number="2026.0038",volume=4,title=title,
    shortTitle="Legible Reasoning by Construction",authors=[dict(name="dei",handle="@parcadei")],
    date="2026-12-21",categories=["cs.LG","cs.LO","cs.CL"],
    keywords=["worldlines","proof checking","causal introspection","OAS whitening","Bongard"],
    status="draft",license="MIT",pdf=base+"main.pdf",bib=base+"citation.bib",bibtex=bib,
    structuredAbstract=abstract,pageCount=pages,leanTheorems=theorems,
    metrics=dict(leanFileTheoremDecls=len(theorems),pageCount=pages),
    figures=figures,receipts=receipts)
Path("deixiv/metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")

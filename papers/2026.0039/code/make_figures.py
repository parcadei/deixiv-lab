"""Build exhibits from the archived payloads; run from the package root."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

web = Path("deixiv")
paper = Path("paper")
data = sorted(Path("code/data").glob("*.json"))
docs = [json.loads(f.read_bytes()) for f in data]
s, live, track, end = [j["payload"] for j in docs]
m = track["metrics"]
a, b = end["part_a"], end["part_b"]
unknown = [r for r in b["trials"] if not r["grounded"]]
figures = []
base = "assets/papers/2026.0039/"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "pdf.fonttype": 42})

def plot(caption, labels, scores, total, unit):
    name = f"fig{len(figures)+1}"
    fig, ax = plt.subplots(figsize=(7, 1.95))
    ax.set_position([.32, .28, .62, .69])
    ax.barh(labels, scores, height=.56, color=["#535f70", "#08796c"]*2)
    ax.invert_yaxis()
    ax.set(xlim=(0,total), xticks=range(0,total+1,total//4), xlabel=unit)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d7dcdf")
    for y,x in enumerate(scores):
        ax.text(x+total*.018,y,str(x),va="center",weight="bold")
    fig.savefig(paper/"figures"/(name+".pdf"),metadata={"CreationDate":None},bbox_inches="tight")
    fig.savefig(web/(name+".png"),dpi=300,bbox_inches="tight")
    plt.close(fig)
    figures.append(dict(id=name,file=base+name+".png",caption=caption))

def langs(run):
    return run["G2"]["per_language"]

rows = []
for split in ("controlled","live"):
    for lang,r in langs(live[split]).items():
        for arm,v in r["arms"].items():
            rows.append(f"{split.title()} & {lang.upper()} & {arm[-1]} & {v['caught']}/{r['errors']} & {v['clean_accepted']}/{r['clean']} & {v['binary_auc']:.3f}")
def table(name):
    (paper/name).write_text("".join(row+r" \\"+"\n" for row in rows))
table("stage.tex")
l = langs(live["live"])
plot("Live Stage 1. The YES/NO check missed every English error. Each bar counts errors caught, with different totals by language.",
     [f"{lang.upper()} ({r['errors']} errors) · {method}" for lang,r in l.items() for method in ("self","blind")],
     [r["arms"][key]["caught"] for r in l.values() for key in ("arm2","arm3")],
     max(r["errors"] for r in l.values())//4*4+4,"Errors caught")
rows = []
for lang,r in m["arm3b_vs_arm3a"].items():
    v = langs(m["arm3b"])[lang]["arms"]["arm3"]
    rows.append(f"{lang.upper()} & {v['caught']} & {v['clean_accepted']} & {r['wins']} & {r['losses']} & {r['lift_pp']:+.2f} & {r['mcnemar_exact_p']:.4g}")
table("paired.tex")
n = s["cases"]["trap"]
plot("Track 1. Asking about a case rather than a proposed rule helped English but not Chinese. Both comparisons use controlled errors.",
     ["English · original","English · case","Chinese · original","Chinese · case"],
     [langs(m[k])[lang]["arms"]["arm3"]["caught"] for lang in ("en","zh") for k in ("arm3a","arm3b")],n,"Errors caught")
plot("Track 5A. The English view caught the most errors. Requiring agreement left some cases unanswered, with no credit for those cases.",
     ["Chinese · Track 1","Chinese · new labels","English pivot","Both must agree"],
     [a["metrics"][k]["caught"] for k in ("track1","zh","en","dual")],n,"Errors caught")
plot("Track 5B. On rules missing a definition, the first pair counts recorded decisions and the second counts correct answers after clarification.",
     ["Forced · parsed","Guarded · decisions","Model · correct","Simulator · correct"],
     [sum(r[k]!="GAP" for r in unknown) for k in ("forced","initial")]+
     [sum(r[k]==r["gold"] for r in unknown) for k in ("clarified","post")],len(unknown),"Cases")
(paper/"generated_macros.tex").write_text("".join(
    r"\expandafter\def\csname cap"+f["id"]+r"\endcsname{"+f["caption"]+"}\n" for f in figures))

if "--metadata" in sys.argv:
    tex = (paper/"main.tex").read_text()
    title = re.search(r"\\title\{(.*?)\}",tex)[1]
    bib = """@misc{dei_2026_0039,
  author = {dei},
  title = {{%s}},
  year = {2026},
  month = dec,
  note = {deixiv:2026.0039},
  url = {https://deixiv.org/papers/2026.0039/}
}
""" % title
    (web/"citation.bib").write_text(bib)
    pages = int(re.search(r"Pages:\s+(\d+)",subprocess.check_output(["pdfinfo",web/"main.pdf"],text=True))[1])
    names = []
    for f in sorted(Path("lean").glob("*.lean")):
        src = f.read_text()
        ns = re.search(r"namespace (\w+)",src)[1]
        names.extend(ns+"."+t for t in re.findall(r"^theorem (\w+)",src,re.M))
    meta = dict(id="deixiv:2026.0039",number="2026.0039",volume=4,date="2026-12-21",
        title=title.replace(r"\&","&"),shortTitle="Typed Causal Interlingua",
        authors=[dict(name="dei",handle="@parcadei")],categories=["cs.CL","cs.LO"],
        keywords=["SEAL-9","Differential witnesses","Belnap F4"],status="draft",license="MIT",
        pdf=base+"main.pdf",bib=base+"citation.bib",bibtex=bib,pages=pages,pageCount=pages,
        structuredAbstract={k.lower():v for k,v in re.findall(r"\\textbf\{(\w+)\.\} (.*)",tex.split(r"\end{abstract}")[0])},
        metrics=dict(leanFileTheoremDecls=len(names),evaluations=s["integer_kernel"]["evaluations"],
                     stage1=live["controlled"]["verdict"],track1=m["arm3b_vs_arm3a"],
                     pivot=a["metrics"],ambiguity=b["metrics"]),leanTheorems=names,figures=figures,
        receipts=[dict(file=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                       canonicalSha256=j["canonical_sha256"]) for f,j in zip(data,docs)])
    (web/"metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n")

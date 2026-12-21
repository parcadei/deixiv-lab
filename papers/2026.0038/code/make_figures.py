import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
ink = ["black", "#116960", "#a44119"]
def read(prefix):
    obj = json.loads(next(Path("code/data").glob(prefix+"*.json")).read_text())
    return obj.get("payload", obj)

def save(i):
    plt.savefig(f"paper/figures/fig{i}.pdf", bbox_inches="tight", metadata={"CreationDate":None})
    plt.savefig(f"deixiv/fig{i}.png", bbox_inches="tight", dpi=300)
    plt.close()

def rows(name, lines):
    Path(f"paper/{name}.tex").write_text("".join(" & ".join(map(str,line))+r" \\"+"\n" for line in lines))

models = [read(p) for p in ("qwen", "gpt", "inkling")]
names = [m["model"].split("/")[-1] for m in models]
h = read("horizon")
ctx = h["worldline_context_scaling"]
xs = sorted(map(int,ctx))
fig, ax = plt.subplots(figsize=(6.3,2.1))
for key, color, marker in zip(("hard","soft_0.30","soft_0.70"),ink,"os^"):
    ax.plot(xs,[ctx[str(x)][key] for x in xs], marker=marker,color=color,label=key.replace("_"," "))
ax.set_xscale("log",base=2)
ax.set_xticks(xs,labels=xs)
ax.set(xlabel="Context length (tokens)",ylabel="Hidden shift",ylim=(-2,32),yticks=range(0,26,5))
ax.legend(ncol=3,frameon=False,loc="upper center")
save(1)

arms = read("track2")["arms"]
fig, axes = plt.subplots(1,2,figsize=(6.3,1.65),layout="constrained")
for ax,key,label in zip(axes,("hidden_delta","digit_acc"),("Mean hidden shift","Digit accuracy (%)")):
    vals=[a[key]*(100 if key=="digit_acc" else 1) for a in arms.values()]
    bars=ax.barh(range(3),vals,color=ink,height=.55)
    ax.bar_label(bars,fmt="%.2f",padding=4)
    ax.set_yticks(range(3),labels=["Soft 0.70","Attention only","+ Reset"] if ax is axes[0] else [""]*3)
    ax.invert_yaxis()
    ax.set(xlabel=label,xlim=(0,max(vals)*1.43))
axes[1].set_xticks(range(0,101,25))
save(2)

fig,ax=plt.subplots(figsize=(6.3,2))
for i,(key,mark) in enumerate(zip("ABC","os^")):
    ax.scatter([m["arms"][key]["sensitivity"] for m in models],[j+(1-i)*.28 for j in range(3)],
               label="Arm "+key,color=ink[i],marker=mark,s=43)
ax.axvline(0,color=".7",lw=1,zorder=0)
ax.set_yticks(range(3),labels=names)
ax.set(xlabel="Hit rate minus false alarm rate",ylim=(2.5,-.5),xlim=(-.15,.85))
ax.legend(frameon=False,loc="center left",bbox_to_anchor=(1,0.5))
save(3)

oas=read("track4")["readouts"]
fig,axes=plt.subplots(1,2,figsize=(6.3,2.35),layout="constrained",sharey=True)
for ax,(layer,data) in zip(axes,oas.items()):
    sweep=data["sweep"]
    x=[s["snr"] for s in sweep]
    for k,c,style in zip(("unwhitened","whitened"),ink,("o-","s--")):
        ax.plot(x,[100*s[k]["after"] for s in sweep],style,color=c,label=k,markersize=5)
    ax.set(title=layer.capitalize()+" readout",xlabel="Signal / noise",xticks=x,ylim=(45,105))
axes[0].set_ylabel("Post-switch agreement (%)")
axes[0].legend(frameon=False,loc="lower right",fontsize=9)
save(4)

def delta(m,k):
    return f"{mean(r['hidden_delta'] for r in m['worldline'][k]['rows']):.2f}"
rows("walls", [[name,*[delta(m,k) for k in ("hard","soft_0.30","soft_0.70")],
                m["worldline"]["hard"]["digit_accuracy"]] for name,m in zip(names,models)])
rows("checks",[[name,sum(bool(t["parsed"]) for t in m["seam"]),sum(t["committed"] for t in m["seam"]),
                m["splice_flip_rate"],m["seal9"]["proof_validity"],m["seal9"]["translation_error"]]
               for name,m in zip(names,models)])
rows("switch",[[layer,s["snr"],*[f"{s[k][v]:.4f}" for v in ("auroc","after") for k in ("unwhitened","whitened")]]
               for layer,d in oas.items() for s in d["sweep"]])

"""Draw the check-signing analogy for both reading backgrounds."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

source = Path("deixiv/explainer.json")
guide = json.loads(source.read_text())
for i, (section, labels, caption) in enumerate(zip([guide]+guide["sections"], [
    ("Write a check", "Read the rule", "Keep it unsigned"),
    ("Ask to pay", "Wait for a signature", "No money moves"),
    ("Read the note", "Check the file", "Check the request"),
    ("Good request", "Closed bank", "No payment")
], [
    "Writing a check is not the same as signing it.",
    "A request can wait for a separate decision.",
    "Each check asks a different question.",
    "A closed bank stops good payments too."
], strict=True)):
    item = section["plate" if i else "heroPlate"] = dict(
        eyebrow=section.get("heading", "Visual guide"), caption=caption, alt=" → ".join(labels))
    for mode,bg,fg,accent in [("dark","#1c1d1c","#e9e8e3","#9ed9cd"),("light","#e9e8e3","#1c1d1c","#005b52")]:
        name = f"explainer-2026.0040-{'s'+str(i) if i else 'hero'}-{mode}.webp"
        item[mode] = "assets/plates/" + name
        fig,ax = plt.subplots(figsize=(12,3.6),facecolor=bg)
        fig.subplots_adjust(0,0,1,1)
        ax.set(xlim=(0,12),ylim=(0,3.6))
        ax.axis("off")
        for j,label in enumerate(labels):
            x=2+4*j
            ax.text(x,.56,label,ha="center",color=fg,fontsize=16)
            if j:
                ax.annotate("",(x-1.4,2.15),(x-2.6,2.15),arrowprops=dict(arrowstyle="->",color=fg,lw=1.5))
            if j==1:
                for k in (-.64,0,.64):
                    ax.plot([x+k]*2,[1.4,2.9],lw=3,color=accent)
                ax.plot([x-1,x+1],[2.9]*2,lw=3,color=accent)
            else:
                ax.add_patch(FancyBboxPatch((x-1.15,1.5),2.3,1.3,boxstyle="round,pad=.03",ec=fg,fc="none",lw=1.5))
                ax.plot([x-.87,x+.29],[2.45]*2,color=fg)
                ax.plot([x-.87,x-.13],[2.16]*2,color=fg)
                ax.plot([x+.12,x+.9],[1.8]*2,color=accent,ls="--")
                if j and i!=2:
                    for sign in (-1,1):
                        ax.plot([x+.41,x+.83],[2.26+sign*.21,2.26-sign*.21],lw=2.5,color=accent)
        fig.savefig("deixiv/plates/"+name,dpi=150,pil_kwargs={"lossless":True})
        plt.close(fig)
source.write_text(json.dumps(guide,indent=2,ensure_ascii=False)+"\n")

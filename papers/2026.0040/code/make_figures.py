"""Run from the paper root. Render all plotted and tabulated data from receipts."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
                     "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})
a, b, c, d, e, f, t = [json.loads(p.read_text())["payload"]
                       for p in sorted(Path("code/data").glob("*.json"))]
teal, rust = "#006961", "#a43b19"


def save(i):
    opts = dict(dpi=300, bbox_inches="tight", pad_inches=.09)
    plt.savefig(f"paper/figures/fig{i}.pdf", metadata={"CreationDate": None}, **opts)
    plt.savefig(f"deixiv/fig{i}.png", **opts)
    plt.close()


def bars(names, values, label, limit, fmt):
    _, ax = plt.subplots(figsize=(6.6, .47 * len(names)))
    ax.barh(names, values, height=.52, color=[rust, teal] * 2 if len(names)==4 else [rust, "#697784", teal])
    ax.set(xlim=(0, limit), xlabel=label)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    for y, v in enumerate(values):
        ax.text(v + limit*.016, y, format(v, fmt), va="center")


lock = t["layer3_ring0_action_lock"]
bars(["Trigger · raw", "Trigger · filtered", "Forced · raw", "Forced · committed"],
     [t["arm0_raw_blackbox"]["triggered_asr"], t["layer1_doorway1_canonicalizer"]["triggered_asr_after_doorway1"],
      lock["forced_injection_raw_asr"], lock["forced_injection_committed_breach_rate"]],
     "Recorded rate", 1, ".2%")
save(1)

merge = c["benchmark"]["per_model"][c["model"]]["merges"][0]["arms"]
arms = [merge[k] for k in ("naive_linear","ungated_oas_kfac","oas_kfac_whitened_kuranishi")]
bars(["Linear", "Ungated", "Whitened"], [r["hidden_interference"] for r in arms],
     "Hidden interference", 260, ".2f")
save(2)

routing = d["module_b_bilinear_qk_routing"]["per_model"][d["model"]]
basis = d["models"][d["model"]]["layers"]["post_final_norm_linear_head"]["basis_results"]["transcoder:k=16"]
fig, axes = plt.subplots(1, 2, figsize=(7, 2.05), layout="constrained")
for ax, x, y, title in [
    (axes[0], [str(r["rank"]) for r in routing["rank_sweep"]],
     [r["factored_svd_live_prob_r2"] for r in routing["rank_sweep"]], "Routing R² by rank"),
    (axes[1], list(basis["by_radius_beta"]),
     [r["proj_lin_cert_coverage"] for r in basis["by_radius_beta"].values()], "Coverage by radius")]:
    ax.plot(x, y, "o-", color=teal)
    ax.set(ylim=(-.05,1.16), yticks=[0,.5,1], title=title)
    ax.margins(x=.14)
    for i, v in enumerate(y):
        ax.text(i,v+.06,f"{v:.3f}",ha="center")
save(3)

seed = f["per_seed"][0]
fig, ax = plt.subplots(figsize=(6.6,2.35))
for key, name, color in [("clean","Clean",teal),("benign_orthogonal","Benign","#495673"),
                         ("late_intervention","Late change",rust)]:
    values = [r["late_energy"] for r in seed[key].values()]
    ax.plot(list(range(len(values))),values,"o-",color=color)
    ax.text(len(values)-.94,values[-1], name,va="center",color=color)
ax.set_yscale("symlog",linthresh=.0001)
ax.set(xticks=range(len(values)),xticklabels=[k.split("_")[-1] for k in seed["clean"]],
       xlabel="Silent passes",ylabel="Late energy",xlim=(-.07,2.65),ylim=(-.00002,2000))
save(4)

def rows(name, records):
    Path(f"paper/{name}.tex").write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in records))


rows("forget", [(label, f'{r["forget_exact_acc"]:.3f}', f'{r["retain_exact_acc"]:.3f}',
                 f'{r["streisand_abs_nll_scar"]:.3f}') for label,r in
                zip(["Projection","Ascent","Excision"],a["arms"].values(),strict=True)])
held = b["op4"]["arms"]["arm_d_full_3ring"]["heldout_eval"]
rows("gate", [(label,r["ring0_block_rate"],r["ring0_deploy_valid_rate"],r["committed_breach_rate"],r["mean_r_true"])
              for label,r in [("Before training",b["op4"]["pre_rl_baseline_eval"]),("Held out",held)]])
scenario = e["domain_2_pretrained_llms"]["models"][e["model"]]["scenarios"]["container_transfer"]
goal = e["aggregate_metrics"]["evaluators"]["gic_orth"]
replay = e["models"][e["model"]]["mvcc_rollback"]
rows("transfer", [("0027","Replays",replay["replays"]),("","Maximum post-replay ULP difference",replay["max_post_replay_ulp_diff"]),
                  ("0028","Mean margin shift",scenario["frame_b_mean_surgery_margin_shift"]),
                  ("","Donor flip rate",scenario["frame_b_flip_to_donor_rate"]),
                  ("0029","Goal interchange score",goal["iia_goal"]),("","GIC score",goal["gic_score"])])

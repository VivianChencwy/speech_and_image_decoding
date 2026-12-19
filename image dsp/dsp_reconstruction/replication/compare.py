"""Align summary metrics and draw shared-scale panels for both participants."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
OLD = HERE.parent/"results"

def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def save(fig,stem):
    for ext in ["pdf","png","svg"]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)

def main():
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.spines.top":False,"axes.spines.right":False})
    a = np.load(OLD/"test_predictions.npz")["nsd_ids"]
    b = np.load(OUT/"predictions.npz")["ids"]
    splits = json.loads((OUT/"manifest.json").read_text())
    prior = json.loads((HERE.parents[1]/"data/processed/split_manifest.json").read_text())
    overlap = dict(shared_public_training_ids=len({s["nsd_id"] for s in prior["samples"]}&
                                                  {s["nsd_id"] for s in splits["samples"]}),
                   shared_held_out_ids=np.intersect1d(a,b).tolist())
    (OUT/"stimulus_overlap.json").write_text(json.dumps(overlap,indent=2))
    fig,axes = plt.subplots(1,2,figsize=(7.4,3.2),sharey=True,layout="constrained")
    summary = []
    for ax,participant,path in zip(axes,["Subject 1","Subject 2"],[OLD,OUT]):
        for j,(g,label,color,marker) in enumerate([("early","Early","#146a83","o"),("matched","Higher (matched)","#af623a","s")]):
            rows = [r for r in records(path/"metrics.csv") if r["metric"]=="band_skill" and r["group"]==g]
            assert [r["scale"] for r in rows]==["DC","1-3","4-7","8-15"]
            for r in rows:
                summary.append(dict(subject=participant,**r))
            v,lo,hi = np.array([[float(r[k])*100 for r in rows] for k in ("value","low","high")])
            ax.errorbar(np.arange(4)+(j-.5)*.18,v,yerr=[v-lo,hi-v],fmt=marker,color=color,label=label,capsize=3)
        ax.axhline(0,color=".65",lw=.8)
        ax.set(xticks=range(4),xticklabels=["DC","1–3","4–7","8–15"],xlabel="DCT index band",title=participant)
    axes[0].set_ylabel("Error reduction vs. training mean (%)")
    axes[1].legend(frameon=False)
    save(fig,"two_subject_frequency")
    with (OUT/"two_subject_bands.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    fig,axes = plt.subplots(6,10,figsize=(12,7.7),layout="constrained")
    for si,path in enumerate([OLD,OUT]):
        ex = np.load(path/"examples.npz")
        for i,nsd in enumerate(ex["ids"]):
            for j,(key,title) in enumerate(zip(["original","oracle","mean","early","higher"],
                                                ["Target","True DCT","Train mean","Early","Higher"])):
                ax = axes[i,5*si+j]
                ax.imshow(ex[key][i],vmin=0,vmax=1,cmap="gray",interpolation="nearest")
                ax.set(xticks=[],yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i==0:
                    ax.set_title(f"S{si+1} · {title}",fontsize=9)
                if j==0:
                    ax.set_ylabel(f"NSD {nsd}",fontsize=8)
    save(fig,"two_subject_examples")

if __name__=="__main__":
    main()

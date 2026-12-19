"""Plot frozen evaluation outputs. All images share a fixed linear grayscale."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent / "results"
plt.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42,"font.size":9,
                     "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})
with (OUT / "metrics.csv").open() as f:
    rows = list(csv.DictReader(f))

def series(metric,group):
    selected = [r for r in rows if r["metric"] == metric and r["group"] == group]
    return np.array([[float(r[k]) for r in selected] for k in ("value","low","high")])

def save(fig,name):
    for ext in ("svg","png","pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)

fig,(a,b) = plt.subplots(1,2,figsize=(8.6,3.35),layout="constrained")
styles = [("early","Early","#146a83","o"),("matched","Higher (matched)","#af623a","s"),
          ("mean","Training mean","#646464","^"),("oracle","True coefficients","#84987a","D")]
for i,(g,label,color,marker) in enumerate(styles):
    y,lo,hi = series("pixel_mse",g)
    x = np.arange(3)+(i-1.5)*.045
    a.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker=marker,ms=4,capsize=2,label=label)
    if i<2:
        y,lo,hi = series("band_skill",g)
        b.errorbar(np.arange(4)+(i-.5)*.18,y,yerr=[y-lo,hi-y],ls="none",color=color,
                   marker=marker,ms=5,capsize=3)
a.set(xticks=range(3),xticklabels=["4 × 4","8 × 8","16 × 16"],xlabel="Retained DCT block",ylabel="Pixel MSE",ylim=(0,None))
a.legend(fontsize=8)
b.axhline(0,color=".65",lw=.8)
b.set(xticks=range(4),xticklabels=["DC","1–3","4–7","8–15"],xlabel="Largest DCT index along either axis",ylabel="Error reduction vs. training mean")
b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
a.set_title("a   Whole-image reconstruction",loc="left",fontsize=10)
b.set_title("b   Prediction within each band",loc="left",fontsize=10)
save(fig,"frequency_results")

ex = np.load(OUT / "examples.npz")
fig,axes = plt.subplots(len(ex["ids"]),5,figsize=(6,7.2),layout="constrained")
for i,nsd in enumerate(ex["ids"]):
    for j,(key,title) in enumerate(zip(["original","oracle","mean","early","higher"],
                                  ["Target","True DCT","Train mean","Early","Higher"])):
        ax=axes[i,j]
        ax.imshow(ex[key][i],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i==0:
            ax.set_title(title,fontsize=10)
        if j==0:
            ax.set_ylabel(f"NSD {nsd}",fontsize=8)
save(fig,"reconstruction_examples")

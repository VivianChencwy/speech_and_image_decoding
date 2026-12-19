"""Report outer held-out errors, paired contrasts and frequency contributions."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent/"results"

def write(out,name,data):
    with (out/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

def main(out=OUT):
    data = np.load(out/"oof.npz")
    mse = data["pixel_mse"]
    assert mse.shape==(4,7841,4) and np.isfinite(mse).all()
    assert np.all(mse>=0) and np.allclose(mse[:,:,0],mse[0,:,0])
    fold = data["fold"]
    groups = ["Early","Higher (matched)"]
    losses = [mse[0],mse[1:].mean(axis=0)]
    gains = data["band_gain"]
    bands = ["DC","1–3","4–7","8–15"]
    by_band = [gains[0],gains[1:].mean(axis=0)]
    rng = np.random.default_rng(20261209)
    methods = list(data["methods"])
    rows,contrasts,parts = [],[],[]
    for g,loss,band in zip(groups,losses,by_band):
        scores = np.column_stack([loss,loss[:,1]-loss[:,2],loss[:,3]-loss[:,2],band])
        draws = []
        # Same bootstrap draw for every column, preserving all method pairs.
        for _ in range(40):
            selected = rng.integers(0,len(loss),size=(50,len(loss)))
            draws.append(scores[selected].mean(axis=1))
        lo,hi = np.quantile(np.concatenate(draws),[.025,.975],axis=0)
        for i,name in enumerate(methods+["hard_minus_shrink","mean_filled_hard_minus_shrink"]+bands):
            row = dict(group=g,measure=name,mean=scores[:,i].mean(),low=lo[i],high=hi[i])
            for f in [1,2,3]:
                row[f"fold{f}"] = scores[fold==f,i].mean()
            (rows if i<4 else contrasts if i<6 else parts).append(row)
    write(out,"pixel_mse.csv",rows)
    write(out,"paired_gains.csv",contrasts)
    write(out,"band_contributions.csv",parts)

    plt.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,
                         "axes.spines.right":False,"font.size":9})
    fig,(a,b) = plt.subplots(1,2,figsize=(8.3,3.4),layout="constrained")
    for j,(g,color,marker) in enumerate(zip(groups,["#146a83","#af623a"],["o","s"])):
        for ax,table,scale in [(a,rows,1),(b,parts,1000)]:
            series = [r for r in table if r["group"]==g]
            y = np.array([r["mean"] for r in series])*scale
            lo = np.array([r["low"] for r in series])*scale
            hi = np.array([r["high"] for r in series])*scale
            ax.errorbar(np.arange(4)+(j-.5)*.15,y,yerr=[y-lo,hi-y],color=color,marker=marker,
                        ls="none",capsize=3,label=g)
    a.set(xticks=range(4),xticklabels=["Train\nmean","Hard\ncutoff","Band\nshrinkage","Mean-filled\nhard"],ylabel="Pixel MSE")
    a.legend(frameon=False,fontsize=8)
    b.set(xticks=range(4),xticklabels=bands,ylabel="Hard − shrinkage MSE (×10⁻³)",xlabel="DCT index band")
    b.axhline(0,lw=.8,color=".65")
    a.set_title("a   Out-of-fold reconstruction error",loc="left",fontsize=10)
    b.set_title("b   Contribution to error reduction",loc="left",fontsize=10)
    for ext in ["png","pdf","svg"]:
        fig.savefig(out/f"shrinkage_comparison.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    main()

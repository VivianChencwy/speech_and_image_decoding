"""Demo for a T15 brain-to-voice run: listening file + figure.

Listening file: trials at evenly spaced WER quantiles (best -> worst). Each trial plays a short beep, then the
synthesized voice (and, if present, the stethoscope recording of the participant's residual speech).
Figure: (a) per-block/session median WER by condition with the null; (b) WER distribution.
Usage: python -m speechdec.b2v.make_demo <out_dir> <tag> [n_examples]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

OUT, TAG = Path(sys.argv[1]), sys.argv[2]
NEX = int(sys.argv[3]) if len(sys.argv) > 3 else 8
SR = 16000
d = pd.read_csv(OUT / f"asr_{TAG}.csv")
man = pd.read_csv(OUT / f"manifest_{TAG}.csv").set_index("id")
conds = list(d.cond.unique())
COL = {"neural": "#2a78d6", "stethoscope": "#eb6834", "closedloop": "#1baf7a", "null": "#8a8984"}
LAB = {"neural": "Synthesized from neural activity", "stethoscope": "Residual speech (stethoscope mic)",
       "closedloop": "Authors' real-time (closed-loop) audio", "null": "Null: scored against another trial's cue"}
DEMO = OUT / "demo"; DEMO.mkdir(exist_ok=True)

# ---- listening file
nd = d[d.cond == "neural"].sort_values("wer", kind="stable").reset_index(drop=True)
pick = nd.iloc[np.linspace(0, len(nd) - 1, NEX).round().astype(int)]
t = np.arange(int(0.15 * SR)) / SR
beep = (0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
gap = np.zeros(int(0.4 * SR), np.float32)
segs, lines = [], []
for k, r in enumerate(pick.itertuples(), 1):
    segs += [beep, gap]
    lines.append(f"{k}. [{r.id}] cue: {r.ref}")
    for c in conds:
        w, _ = sf.read(OUT / man.loc[r.id, c], dtype="float32")
        w = w / (np.abs(w).max() + 1e-9) * 0.8
        segs += [w, gap]
        h = d[(d.cond == c) & (d.id == r.id)].iloc[0]
        lines.append(f"   {c:12s} Whisper: {h.hyp if isinstance(h.hyp, str) else ''!s:40s} WER {h.wer:.2f}")
    segs.append(gap)
sf.write(DEMO / f"examples_{TAG}.wav", np.concatenate(segs), SR)
(DEMO / f"examples_{TAG}.txt").write_text(
    "Order per example: beep, then " + ", then ".join(conds) + "\n\n" + "\n".join(lines) + "\n")

# ---- figure
grp = "block" if d.block.nunique() > 1 else "session"
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[2.2, 1]))
g = sorted(d[grp].unique())
x = np.arange(len(g))
series = [(c, d[d.cond == c].groupby(grp).wer.median().reindex(g)) for c in conds]
series.append(("null", d[d.cond == "neural"].groupby(grp).wer_null.median().reindex(g)))
w = 0.8 / len(series)
for i, (c, v) in enumerate(series):
    ax[0].bar(x + (i - (len(series) - 1) / 2) * w, v.values, w * 0.9, color=COL[c], label=LAB[c])
ax[0].set_xticks(x); ax[0].set_xticklabels([str(v).replace("t15_", "") for v in g], fontsize=8,
                                           rotation=0 if grp == "block" else 45)
ax[0].set_xlabel("held-out block" if grp == "block" else "session"); ax[0].set_ylabel("median WER (Whisper)")
ax[0].set_ylim(0, 1.25); ax[0].axhline(1, color="#c3c2b7", lw=0.8, zorder=0)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
ax[0].set_title("a  Word error rate per " + grp, loc="left", fontsize=10)
bins = np.linspace(0, 1.5, 16)
for c in conds:
    ax[1].hist(d[d.cond == c].wer.clip(upper=1.5), bins=bins, color=COL[c], alpha=0.75, label=c)
ax[1].set_xlabel("sentence WER (clipped at 1.5)"); ax[1].set_ylabel("sentences")
ax[1].set_title("b  Distribution over sentences", loc="left", fontsize=10)
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(DEMO / f"wer_{TAG}.png", dpi=150)
print("DEMO_DONE", DEMO)

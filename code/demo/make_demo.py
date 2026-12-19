"""Build the speech-decoding demo: word identification scores, figures and listening files.

Word identification (Dutch): which of the participant's 100 words was spoken? For trial i the decoded
mel is cut at its OWN energy onset (estimated from the decoded spectrogram, no ground truth), the true
mel of every trial j at the true onset; 0.75-s windows are compared by Pearson correlation of the
per-band z-scored spectrograms; rank of j = i (chance top-1 = 1 %, top-5 = 5 %).

Listening files (results/demo/audio): for the best and the median participant by MLP spectral
correlation, the FIRST 10 words (no selection): original, 0.4 s pause, decoded MLP, 0.4 s pause,
decoded unit selection, 1 s pause.
Usage: python make_demo.py <decode_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

D = Path(sys.argv[1])
ROOT = Path("/share/naplab/users/wc2973/Computer_and_brain")
OUT = ROOT / "results" / "demo"; (OUT / "audio").mkdir(parents=True, exist_ok=True)
SR, FR, SEG = 24000, 24000 / 256, 2.0
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "legend.frameon": False, "figure.dpi": 150})
METHODS = {"mlp": "MLP regression", "mlp_us": "MLP + unit selection", "ridge": "ridge regression"}

subs = sorted(p.stem for p in D.glob("sub-*.npz"))
met = pd.read_csv(D / "metrics.csv").groupby("sub").mean(numeric_only=True)
Z = {s: np.load(D / f"{s}.npz", allow_pickle=True) for s in subs}


# ------------------------------------------------------------------ word identification
def onset(seg):
    e = seg.mean(1)
    thr = np.quantile(e, 0.1) + 0.5 * (np.quantile(e, 0.9) - np.quantile(e, 0.1))
    i = np.argmax(e > thr)
    return max(0, i - 10)


def windows(mel, onsets_s, mu, sd, n=70):
    out = []
    for o in onsets_s:
        a = int(o * FR); seg = (mel[a:a + int(SEG * FR)] - mu) / sd
        b = onset(seg); w = seg[b:b + n]
        out.append(np.pad(w, ((0, n - len(w)), (0, 0)), mode="edge").ravel())
    w = np.array(out); w -= w.mean(1, keepdims=True)
    return w / np.linalg.norm(w, axis=1, keepdims=True)


rows = []
for s in subs:
    z = Z[s]; mel = z["mel"].astype(np.float32); mu, sd = mel.mean(0), mel.std(0) + 1e-6
    T = windows(mel, z["onset_s"], mu, sd)
    for m in METHODS:
        P = windows(z[m].astype(np.float32), z["onset_s"], mu, sd)
        sim = P @ T.T
        rank = (sim > np.diag(sim)[:, None]).sum(1)
        rows.append(dict(sub=s, method=m, top1=np.mean(rank < 1), top5=np.mean(rank < 5), median_rank=np.median(rank) + 1,
                         n_words=len(rank)))
ident = pd.DataFrame(rows); ident.to_csv(OUT / "dutch_word_identification.csv", index=False)
from scipy.stats import binomtest, wilcoxon
sig = []
for m in METHODS:
    d = ident[ident.method == m]
    hits5 = int(round((d.top5 * d.n_words).sum())); hits1 = int(round((d.top1 * d.n_words).sum())); n = int(d.n_words.sum())
    sig.append(dict(method=m, pooled_top1=hits1 / n, p_top1=binomtest(hits1, n, 0.01, alternative="greater").pvalue,
                    pooled_top5=hits5 / n, p_top5=binomtest(hits5, n, 0.05, alternative="greater").pvalue,
                    participants_above_chance_top5=int((d.top5 > 0.05).sum()),
                    p_wilcoxon_median_rank=wilcoxon(d.median_rank - 50.5, alternative="less").pvalue))
sig = pd.DataFrame(sig)

asr = pd.read_csv(D / "asr_trials.csv"); st = pd.read_csv(D / "stoi.csv")
best = met["r_mlp"].idxmax()
med = met["r_mlp"].sort_values().index[len(met) // 2]

# ------------------------------------------------------------------ figure 1: spectrograms, best participant
def spec_figure(s, fname):
    z = Z[s]; on = z["onset_s"][:6]; words = z["words"][:6]
    rows_ = [("original recording", "mel"), ("decoded: MLP regression", "mlp"), ("decoded: MLP + unit selection", "mlp_us")]
    fig, axes = plt.subplots(len(rows_), 1, figsize=(12, 6.2), sharex=True)
    mel = z["mel"].astype(np.float32); vmin, vmax = np.quantile(mel, 0.05), np.quantile(mel, 0.995)
    for ax, (lab, key) in zip(axes, rows_):
        x = np.concatenate([z[key].astype(np.float32)[int(o * FR):int(o * FR) + int(SEG * FR)] for o in on])
        ax.imshow(x.T, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax,
                  extent=[0, len(on) * SEG, 0, 100], interpolation="nearest")
        ax.set_ylabel("mel band"); ax.set_title(lab, loc="left", fontsize=10, pad=18 if key == "mel" else 6)
        for i in range(1, len(on)):
            ax.axvline(i * SEG, color=SURF, lw=2)
        ax.grid(False)
    for i, w in enumerate(words):
        axes[0].text(i * SEG + 0.05, 101, w, fontsize=10, va="bottom", color=INK, fontweight="bold")
    axes[-1].set_xlabel("time (s); six consecutive 2-s trials, the first six words of the session")
    r = met.loc[s]
    fig.suptitle(f"Dutch sEEG word production, {s}: spectral correlation MLP r = {r.r_mlp:.2f}, "
                 f"unit selection r = {r.r_mlp_us:.2f} (out-of-fold)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


spec_figure(best, "demo1_dutch_spectrograms_best.png")
spec_figure(med, "demo1b_dutch_spectrograms_median.png")

# ------------------------------------------------------------------ figure 2: summary across participants
order = met["r_mlp"].sort_values(ascending=False).index.tolist()
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
x = np.arange(len(order))
ax = axes[0]
for j, (col, lab) in enumerate([("r_ridge", "ridge"), ("r_mlp", "MLP"), ("r_mlp_us", "MLP + unit selection")]):
    ax.plot(x + (j - 1) * 0.2, met.loc[order, col], "o", color=C[j], ms=6, label=lab)
ax.set_xticks(x); ax.set_xticklabels([o[-2:] for o in order]); ax.set_xlabel("participant")
ax.set_title("Spectral correlation with the true mel", loc="left", fontsize=10); ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
for j, m in enumerate(["ridge", "mlp", "mlp_us"]):
    v = ident[ident.method == m].set_index("sub").loc[order, "top5"]
    ax.plot(x + (j - 1) * 0.2, v, "o", color=C[j], ms=6, label=METHODS[m])
ax.axhline(0.05, color=INK2, ls="--", lw=1); ax.text(-0.4, 0.015, "chance 0.05", ha="left", fontsize=8, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([o[-2:] for o in order]); ax.set_xlabel("participant"); ax.set_ylim(0, 1)
ax.set_title("Which of the 100 words? (top-5 accuracy)", loc="left", fontsize=10)
ax = axes[2]
conds = [("original", "original recording"), ("ceiling", "true mel → vocoder"), ("mlp", "decoded, MLP"),
         ("mlp_us", "decoded, unit selection")]
acc = asr.groupby(["cond", "sub"]).correct.mean().unstack(0)
for j, (c, lab) in enumerate(conds):
    v = acc.loc[order, c]
    ax.bar(j, v.mean(), 0.6, color=C[j] if j < 2 else C[j], label=None)
    ax.scatter(np.full(len(v), j), v, s=8, color=INK, alpha=0.5, zorder=3)
    ax.text(j, v.mean() + 0.015, f"{v.mean():.0%}", ha="center", fontsize=9, color=INK)
ax.axhline(asr[asr.cond == "mlp"].chance_correct.mean() + 1e-4, color=INK2, ls="--", lw=1)
ax.set_xticks(range(len(conds))); ax.set_xticklabels([l for _, l in conds], rotation=12, fontsize=8)
ax.set_title("Whisper recognises the prompted word", loc="left", fontsize=10); ax.set_ylim(0, 0.6)
fig.tight_layout(); fig.savefig(OUT / "demo2_dutch_summary.png"); plt.close(fig)

# ------------------------------------------------------------------ figure 3: Podcast ECoG
pc = ROOT / "data" / "podcast_cache" / "targets" / "mel.npy"
pooled = pd.concat(pd.read_csv(f) for f in sorted((ROOT / "results" / "podcast").glob("nn_main_?_pooled.csv")))
pooled = pooled[(pooled.target == "mel") & (pooled.loss == "mse")].set_index("sub")
ps = pooled["top1_pool"].idxmax()
pred_f = next((ROOT / "results" / "podcast" / "pred").glob(f"nn_main_?/{ps}_mel.npy"))
true = np.load(pc).astype(np.float32); pred = np.load(pred_f).astype(np.float32)
a = 60 * 50                                                  # minute 1, 12 s
fig = plt.figure(figsize=(14, 4.8)); gs = fig.add_gridspec(2, 2, width_ratios=[2.4, 1])
vmin, vmax = np.quantile(true, 0.05), np.quantile(true, 0.995)
for i, (x_, lab) in enumerate([(true, "podcast audio (what the participant heard)"), (pred, f"decoded from ECoG, {ps} (conv+GRU)")]):
    ax = fig.add_subplot(gs[i, 0]); ax.grid(False)
    ax.imshow(x_[a:a + 600].T, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax, extent=[60, 72, 0, 80])
    ax.set_title(lab, loc="left", fontsize=10); ax.set_ylabel("mel band")
    if i == 1:
        ax.set_xlabel("time in the podcast (s)")
ax = fig.add_subplot(gs[:, 1])
mu, sd = true.mean(0), true.std(0) + 1e-6
seg = lambda m: ((m - mu) / sd)[:600 * 150].reshape(600, -1)
P_, T_ = seg(pred), seg(true)
P_ -= P_.mean(1, keepdims=True); T_ -= T_.mean(1, keepdims=True)
P_ /= np.linalg.norm(P_, axis=1, keepdims=True); T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
S = (P_ @ T_.T)[:40, :40]
ax.imshow(S, cmap="Blues", origin="upper"); ax.grid(False)
ax.set_xlabel("true 3-s segment"); ax.set_ylabel("decoded 3-s segment")
ax.set_title(f"Matching 3-s segments, first 2 min\n(top-1 among all 600: {pooled.loc[ps, 'top1_pool']:.2f}; chance 0.002)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "demo3_podcast_ecog.png"); plt.close(fig)

# ------------------------------------------------------------------ listening files
lines = []
for tag, s in [("best", best), ("median", med)]:
    z = Z[s]; w = {c: sf.read(D / f"{s}_{c}.wav", dtype="float32")[0] for c in ["original", "ceiling", "mlp", "mlp_us"]}
    seq, ceil = [], []
    gap = lambda t: np.zeros(int(t * SR), np.float32)
    for o, word in zip(z["onset_s"][:10], z["words"][:10]):
        cut = lambda c: w[c][int(o * SR):int((o + SEG) * SR)]
        seq += [cut("original"), gap(0.4), cut("mlp"), gap(0.4), cut("mlp_us"), gap(1.0)]
        ceil += [cut("original"), gap(0.4), cut("ceiling"), gap(1.0)]
    sf.write(OUT / "audio" / f"dutch_{tag}_{s}_original-mlp-unitselection.wav", np.concatenate(seq), SR)
    sf.write(OUT / "audio" / f"dutch_{tag}_{s}_original-vocoderceiling.wav", np.concatenate(ceil), SR)
    lines.append(f"{tag} participant {s} (MLP spectral r = {met.loc[s, 'r_mlp']:.2f}); first 10 words: " + ", ".join(z["words"][:10]))
(OUT / "audio" / "README.txt").write_text(
    "Each word: 2 s original recording | 0.4 s pause | 2 s decoded (MLP regression) | 0.4 s pause | 2 s decoded "
    "(MLP + unit selection) | 1 s pause.\nThe *_vocoderceiling files instead pair the original with the TRUE mel "
    "passed through the same vocoder (upper bound of the synthesis step).\n\n" + "\n".join(lines) + "\n")

# ------------------------------------------------------------------ summary table
g = ident.groupby("method")[["top1", "top5", "median_rank"]].agg(["mean", "min", "max"]).round(3)
a_ = asr.groupby("cond")[["correct", "cer", "chance_correct"]].mean().round(3)
s_ = st.groupby("cond")[["stoi", "estoi"]].mean().round(3)
txt = ["# Dutch sEEG demo summary (10 participants)", "", "## Spectral correlation (mean over participants)",
       met[[c for c in met.columns if c.startswith("r_")]].mean().round(3).to_string(), "",
       "## Word identification among 100 words (chance: top-1 0.01, top-5 0.05, median rank 50.5)", g.to_string(), "",
       "pooled over participants, one-sided binomial tests; Wilcoxon across participants on median rank vs 50.5",
       sig.round(5).to_string(), "", "## Whisper word recognition", a_.to_string(), "",
       "## STOI / ESTOI vs original (full session)", s_.to_string(), "", f"best = {best}, median = {med}",
       f"Podcast ECoG figure subject: {ps}"]
(OUT / "demo_summary.md").write_text("\n".join(txt) + "\n")
print("\n".join(txt))

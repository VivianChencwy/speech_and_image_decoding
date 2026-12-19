"""HB02 (English ECoG) demo: figures, listening files and a blind listening kit.

Usage: python make_demo_hb02.py <decode_dir>
"""
import shutil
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
OUT = ROOT / "results" / "hb02"; (OUT / "audio").mkdir(parents=True, exist_ok=True)
SR, FS = 24000, 125
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "legend.frameon": False, "figure.dpi": 150})

z = np.load(D / "pred.npz", allow_pickle=True); wl = np.load(D / "word_level.npz", allow_pickle=True)
labels = [str(x) for x in z["labels"]]; predw = [str(x) for x in wl["predicted_word"]]
asr = pd.concat([pd.read_csv(D / "asr_original_ceiling_seq_ridge.csv"),
                 pd.read_csv(D / "asr_trial_ridge_word_template_word_exemplar.csv")])
asr = asr[asr.word != "e"]
cls = pd.read_csv(D / "classify_nested.csv")
cv = cls[cls.split == "cv5"]; off = cls[cls.split == "official"]

# ---------------- figure 1: first 8 test trials ----------------
K = [k for k in range(len(labels)) if labels[k] != "e"][:8]
rows = [("original recording", z["true"]), ("frame-wise reconstruction (conv + BiGRU, no word labels)", z["seq"]),
        ("decode the word, then synthesise it (classifier + training exemplar)", wl["word_exemplar"])]
vmin, vmax = np.quantile(z["true"], 0.05), np.quantile(z["true"], 0.995)
fig, axes = plt.subplots(3, 1, figsize=(13, 6.4), sharex=True)
for ri, (ax, (lab, M)) in enumerate(zip(axes, rows)):
    x = np.concatenate([M[k] for k in K])
    ax.imshow(x.T, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax, extent=[0, len(K) * 1.024, 0, 100],
              interpolation="nearest")
    for i in range(1, len(K)):
        ax.axvline(i * 1.024, color=SURF, lw=2)
    ax.set_title(lab, loc="left", fontsize=10, pad=18 if ri == 0 else 6); ax.set_ylabel("mel band"); ax.grid(False)
for i, k in enumerate(K):
    axes[0].text(i * 1.024 + 0.03, 101, labels[k], fontsize=10, va="bottom", fontweight="bold")
    mark = "correct" if predw[k] == labels[k] else "wrong"
    axes[2].text(i * 1.024 + 0.03, 92, f"→ {predw[k]} ({mark})", fontsize=8, va="top",
                 color=INK, bbox=dict(facecolor=SURF, edgecolor="none", alpha=0.8, pad=1))
axes[-1].set_xlabel("time (s); the first 8 test trials of the official split (no selection), each window starts 256 ms before speech onset")
fig.suptitle(f"English ECoG word production (HB02): spectral correlation, frame-wise = {float(z['r_seq']):.2f}",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "hb02_1_spectrograms.png"); plt.close(fig)

# ---------------- figure 2: summary ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 1.6]))
ax = axes[0]
vals = [(cv["rank"] < 1).mean(), (cv["rank"] < 5).mean()]
ax.bar([0, 1], vals, 0.55, color=C[0])
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.0%}", ha="center", fontsize=10)
ax.plot([-0.3, 0.3], [0.02, 0.02], color=INK2, ls="--", lw=1); ax.plot([0.7, 1.3], [0.10, 0.10], color=INK2, ls="--", lw=1)
ax.text(-0.3, 0.035, "chance 2%", ha="left", fontsize=8, color=INK2); ax.text(0.7, 0.115, "chance 10%", ha="left", fontsize=8, color=INK2)
ax.set_xticks([0, 1]); ax.set_xticklabels(["top-1", "top-5"]); ax.set_ylim(0, 0.7)
ax.set_title(f"Which of 50 words? ECoG classifier\n(5-fold nested CV, {len(cv)} trials)", loc="left", fontsize=10)
ax = axes[1]
conds = [("original", "original\nrecording"), ("ceiling", "true mel\n→ vocoder"), ("seq", "frame-wise\nreconstruction"),
         ("trial_ridge", "window-level\nridge"), ("word_exemplar", "decode word,\nthen synthesise")]
for j, (c, lab) in enumerate(conds):
    g = asr[asr.cond == c]
    v = (g.closed_rank < 1).mean(); vo = g.open_correct.mean()
    ax.bar(j - 0.18, v, 0.34, color=C[0], label="50-way forced choice" if j == 0 else None)
    ax.bar(j + 0.18, vo, 0.34, color=C[2], label="free transcription" if j == 0 else None)
    ax.text(j - 0.18, v + 0.015, f"{v:.0%}", ha="center", fontsize=8); ax.text(j + 0.18, vo + 0.015, f"{vo:.0%}", ha="center", fontsize=8)
ax.axhline(0.02, color=INK2, ls="--", lw=1); ax.text(4.45, 0.035, "chance (forced choice)", ha="right", fontsize=8, color=INK2)
ax.set_xticks(range(len(conds))); ax.set_xticklabels([l for _, l in conds], fontsize=8); ax.set_ylim(0, 1.05)
ax.set_title(f"Whisper recognises the spoken word (official test split, {asr.trial.nunique()} words)", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "hb02_2_summary.png"); plt.close(fig)

# ---------------- listening files ----------------
gap = lambda t: np.zeros(int(t * SR), np.float32)
rd = lambda c, k: sf.read(D / "wav" / c / f"{k:02d}.wav", dtype="float32")[0]
test_k = [k for k in range(len(labels)) if labels[k] != "e"]
seq_all, corr = [], []
for k in test_k:
    seq_all += [rd("original", k), gap(0.3), rd("seq", k), gap(0.3), rd("word_exemplar", k), gap(0.8)]
    if predw[k] == labels[k]:
        corr += [rd("original", k), gap(0.3), rd("word_exemplar", k), gap(0.8)]
sf.write(OUT / "audio" / "hb02_all_test_words_original-reconstruction-decodedword.wav", np.concatenate(seq_all), SR)
sf.write(OUT / "audio" / "hb02_correctly_decoded_words_original-decodedword.wav", np.concatenate(corr), SR)
blind = OUT / "audio" / "blind_reconstruction"; blind.mkdir(exist_ok=True)
perm = np.random.default_rng(7).permutation(test_k)
key = []
for i, k in enumerate(perm):
    shutil.copy(D / "wav" / "seq" / f"{k:02d}.wav", blind / f"clip_{i + 1:02d}.wav")
    key.append(dict(clip=f"clip_{i + 1:02d}.wav", word=labels[k]))
vocab = sorted(set(cls.word))
(blind / "vocabulary_50_words.txt").write_text("\n".join(vocab) + "\n")
pd.DataFrame(key).to_csv(OUT / "audio" / "blind_reconstruction_ANSWER_KEY.csv", index=False)
right = [labels[k] for k in test_k if predw[k] == labels[k]]
(OUT / "audio" / "README.txt").write_text(
    "hb02_all_test_words_original-reconstruction-decodedword.wav: all 49 test words of the official split, in order; each = "
    "original (1 s) | 0.3 s | frame-wise reconstruction from ECoG (no word labels) | 0.3 s | decode-then-synthesise "
    "(the classifier's word, played from one of the participant's own training repetitions) | 0.8 s.\n"
    f"hb02_correctly_decoded_words_original-decodedword.wav: ONLY the {len(right)} test words the classifier got right "
    f"(a selected subset): {', '.join(right)}.\n"
    "blind_reconstruction/: the 49 frame-wise reconstructions in shuffled order; guess each from vocabulary_50_words.txt "
    "before opening ../blind_reconstruction_ANSWER_KEY.csv (chance = 1 in 50).\n")

summary = [f"classifier 5-fold nested CV: top1 {(cv['rank'] < 1).mean():.3f}, top5 {(cv['rank'] < 5).mean():.3f} (n={len(cv)})",
           f"classifier official split: top1 {(off['rank'] < 1).mean():.3f}, top5 {(off['rank'] < 5).mean():.3f} (n={len(off)})",
           f"spectral r (official test): frame-wise {float(z['r_seq']):.3f}, ridge {float(z['r_ridge']):.3f}"]
for c in ["original", "ceiling", "seq", "ridge", "trial_ridge", "word_template", "word_exemplar"]:
    g = asr[asr.cond == c]
    summary.append(f"{c}: free transcription {g.open_correct.mean():.3f}, forced choice top1 {(g.closed_rank < 1).mean():.3f} "
                   f"top5 {(g.closed_rank < 5).mean():.3f}; control top1 {(g.control_rank < 1).mean():.3f}")
summary.append("correctly decoded test words: " + ", ".join(right))
(OUT / "hb02_summary.md").write_text("\n".join(summary) + "\n")
print("\n".join(summary))

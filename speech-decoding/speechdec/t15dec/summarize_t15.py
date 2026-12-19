"""Compare the T15 decoder with the earlier decoders on every dataset; writes results/t15dec_comparison.md.
Usage: python -m speechdec.t15dec.summarize_t15
"""
import glob
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from speechdec.paths import RESULTS as R

P = R / "podcast"
lines = ["# T15 decoder vs earlier decoders", "",
         "T15 = speechdec/t15dec/voiceformer.py: the PyTorch port of the T15 brain-to-voice decoder (every transformer "
         "block ends with T15's final LayerNorm; weights start from Keras's defaults, Glorot-uniform with zero "
         "biases). A first port lacked both; its results are superseded and not reported.", ""]


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1) / np.sqrt(len(v)):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def pval(a, b):
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return np.nan


# ---------------------------------------------------------------- Podcast
def podcast_sets():
    out = {}
    old = pd.concat([pd.read_csv(P / f"nn_main_{x}.csv") for x in "abc"])
    oldp = pd.concat([pd.read_csv(P / f"nn_main_{x}_pooled.csv") for x in "abc"])
    rid, ridp = pd.read_csv(P / "ridge_main.csv"), pd.read_csv(P / "ridge_main_pooled.csv")
    rid["loss"] = "ridge"; ridp["loss"] = "ridge"
    new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(P / "t15_[ab].csv")))])
    newp = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(P / "t15_[ab]_pooled.csv")))])
    for name, d, dp, ren in (("ridge", rid, ridp, {}), ("Conv+GRU", old, oldp, {}), ("T15", new, newp, {})):
        fm = d.groupby(["target", "loss", "sub"])[["r", "acc_true", "acc_pred"]].mean().reset_index()
        m = fm.merge(dp[["sub", "target", "loss", "top10_pool"]], on=["sub", "target", "loss"])
        m["decoder"] = name
        out[name] = m
    return pd.concat(out.values())


if (P / "t15_a_pooled.csv").exists() and (P / "t15_b_pooled.csv").exists():
    d = podcast_sets()
    d["model"] = d.decoder + " (" + d.loss.replace({"mse": "regression", "huber": "regression", "ce": "cross-entropy",
                                                    "clip": "contrastive", "ridge": "-"}) + ")"
    # a training that died (constant output for every input: r = 0 for every subject) is marked, and left out of ranges
    rmax = d.groupby(["decoder", "target", "loss"]).r.transform(lambda v: v.abs().max())
    d["collapsed"] = (d.decoder == "T15") & (rmax < 0.01)
    d.loc[d.collapsed, "model"] += " — collapsed: constant output"
    lines += ["## Podcast ECoG (9 subjects, mean ± SEM; out-of-fold)", "",
              "| target | decoder | r | clip top-10 of 600 | phoneme acc (true-feature probe) | phoneme acc (pred probe) |",
              "|---|---|---|---|---|---|"]
    for t in ["mel", "phoneme", "hubert:1", "hubert:9", "wav2vec2:7", "whisper:12"]:
        for mdl, g in d[d.target == t].groupby("model", sort=False):
            g = g.sort_values("sub")
            lines.append(f"| {t} | {mdl} | {ms(g.r)} | {ms(g.top10_pool)} | {ms(g.acc_true)} | {ms(g.acc_pred)} |")
    lines += ["", "Paired Wilcoxon over subjects, T15 vs the earlier decoder with the same kind of loss:", "",
              "| target | comparison | metric | earlier | T15 | p |", "|---|---|---|---|---|---|"]
    for t in ["mel", "phoneme", "hubert:1", "hubert:9", "wav2vec2:7", "whisper:12"]:
        pairs = [("ce", "ce")] if t == "phoneme" else [("mse", "huber"), ("clip", "clip")]
        for lo, ln in pairs:
            a = d[(d.decoder == "Conv+GRU") & (d.target == t) & (d.loss == lo)].sort_values("sub")
            b = d[(d.decoder == "T15") & (d.target == t) & (d.loss == ln)].sort_values("sub")
            if len(a) and len(a) == len(b):
                for met in ["top10_pool", "acc_true", "r"]:
                    lines.append(f"| {t} | Conv+GRU {lo} vs T15 {ln} | {met} | {a[met].mean():.3f} | {b[met].mean():.3f} | "
                                 f"{pval(a[met].values, b[met].values):.4f} |")
    lines.append("")
    old_clip = d[(d.decoder == "Conv+GRU") & (d.loss == "clip")].groupby("target").top10_pool.mean()
    new_clip = d[(d.decoder == "T15") & (d.loss == "clip")].groupby("target").top10_pool.mean()
    old_acc = d[d.decoder.isin(["ridge", "Conv+GRU"])].groupby(["decoder", "target", "loss"]).acc_true.mean()
    new_acc = d[(d.decoder == "T15") & ~d.collapsed].groupby(["target", "loss"]).acc_true.mean()
    dead = sorted(set(d[d.collapsed].target))
    lines += [f"Range over targets, contrastive clip top-10: Conv+GRU {old_clip.min():.2f}–{old_clip.max():.2f}, "
              f"T15 {new_clip.min():.2f}–{new_clip.max():.2f}",
              f"Range, phoneme read-out (true-feature probe): earlier {old_acc.min():.3f}–{old_acc.max():.3f}, "
              f"T15 {new_acc.min():.3f}–{new_acc.max():.3f} without the collapsed trainings (chance 0.026)",
              f"Collapsed (T15 regression; the last 512-unit hidden layer dies early in training, so the output is the "
              f"same for every input): {', '.join(dead) if dead else 'none'}", ""]
if (P / "resynth" / "resynth_t15.csv").exists():
    old = pd.read_csv(P / "resynth" / "resynth_scores.csv"); new = pd.read_csv(P / "resynth" / "resynth_t15.csv")
    grp = lambda c: old[old.cond.str.startswith(c)]  # noqa: E731
    lines += ["### Podcast resynthesis (Griffin-Lim, Whisper-small WER over the whole podcast; mean over subjects)", "",
              "| condition | WER | ESTOI |", "|---|---|---|"]
    for name, g in [("original audio", grp("original")), ("true mel (ceiling)", grp("ceiling")),
                    ("time-averaged mel (null)", grp("null")), ("ridge", grp("ridge_")), ("Conv+GRU", grp("nn_")),
                    ("T15", new)]:
        lines.append(f"| {name} | {g.wer.mean():.3f} | {g.estoi.mean():.3f} |")
    lines.append("")

# ---------------------------------------------------------------- HB02
H = R / "hb02"
if (H / "t15" / "asr_t15.csv").exists():
    old = pd.read_csv(H / "data" / "asr_original_ceiling_seq_ridge.csv"); new = pd.read_csv(H / "t15" / "asr_t15.csv")
    d = pd.concat([old, new])
    afc = lambda r, k: comb(49 - r, k - 1) / comb(49, k - 1)  # noqa: E731
    lines += ["## HB02 ECoG reconstruction (official test split; Whisper large-v3-turbo)", "",
              "| condition | open transcription | 50-way top-1 | 2AFC | 2AFC control | p | 4AFC | 4AFC control |",
              "|---|---|---|---|---|---|---|---|"]
    for c in ["original", "ceiling", "ridge", "seq", "t15"]:
        g = d[d.cond == c].sort_values("trial").reset_index(drop=True)
        labs = g.word.values
        other = np.array([labs[(k + 25) % len(labs)] for k in range(len(labs))])
        m = (labs != "e") & (other != "e") & (other != labs)
        t2 = np.array([afc(int(x), 2) for x in g.closed_rank[m]]); c2 = np.array([afc(int(x), 2) for x in g.control_rank[m]])
        t4 = np.array([afc(int(x), 4) for x in g.closed_rank[m]]); c4 = np.array([afc(int(x), 4) for x in g.control_rank[m]])
        w = g[g.word != "e"]
        name = {"seq": "Conv+GRU", "t15": "T15"}.get(c, c)
        lines.append(f"| {name} | {w.open_correct.mean():.3f} | {(w.closed_rank < 1).mean():.3f} | {t2.mean():.3f} | "
                     f"{c2.mean():.3f} | {wilcoxon(t2, c2, alternative='greater').pvalue:.4f} | {t4.mean():.3f} | {c4.mean():.3f} |")
    z = np.load(H / "t15" / "pred.npz")
    zo = np.load(H / "data" / "pred.npz")
    lines += ["", f"Spectral r: ridge {float(zo['r_ridge']):.3f}, Conv+GRU {float(zo['r_seq']):.3f}, T15 {float(z['r_t15']):.3f} "
              f"(T15 window start {int(z['window_start_ms'])} ms, chosen on validation)", ""]
    a = d[d.cond == "seq"].sort_values("trial"); b = d[d.cond == "t15"].sort_values("trial")
    m = a.word.values != "e"
    for k in (2, 4):
        x = np.array([afc(int(r), k) for r in a.closed_rank[m]]); y = np.array([afc(int(r), k) for r in b.closed_rank[m]])
        lines.append(f"- {k}AFC, T15 vs Conv+GRU paired over the {m.sum()} test words: {y.mean():.3f} vs {x.mean():.3f}, "
                     f"two-sided Wilcoxon p = {wilcoxon(y, x).pvalue:.3f}; T15 better on {(y > x).sum()}, worse on {(y < x).sum()}")
    lines.append("")
if (H / "t15" / "classify_t15.csv").exists():
    new = pd.read_csv(H / "t15" / "classify_t15.csv"); nest = pd.read_csv(H / "data" / "classify_nested.csv")
    cv = pd.read_csv(H / "data" / "classify_cv5.csv"); off = pd.read_csv(H / "data" / "classify_official.csv")
    lines += ["## HB02 word classification (50 words; chance top-1 2 %, top-5 10 %)", "",
              "| model | 5-fold CV top-1 | top-5 | official test top-1 | top-5 |", "|---|---|---|---|---|"]
    rows = [("linear, nested CV (reported)", nest[nest.split == "cv5"], nest[nest.split == "official"]),
            ("Conv+GRU", cv[cv.model == "seq"], off[off.model == "seq"]),
            ("T15", new[new.split == "cv5"], new[new.split == "official"])]
    for name, a, b in rows:
        lines.append(f"| {name} | {(a['rank'] < 1).mean():.3f} | {(a['rank'] < 5).mean():.3f} | "
                     f"{(b['rank'] < 1).mean():.3f} | {(b['rank'] < 5).mean():.3f} |")
    lines.append("")

# ---------------------------------------------------------------- LibriBrain
L = R / "libribrain"
if (L / "t15").exists():
    lines += ["## LibriBrain MEG phonemes (39 classes, balanced accuracy, chance 0.026; mean ± SD over seeds)", "",
              "| setting | official CNN | T15 | p (Mann-Whitney over seeds) |", "|---|---|---|---|"]
    for lab, pat in [("k = 100", "k100_seed[0-9].json"), ("k = 10", "k10_seed[0-9].json"),
                     ("k = 1 (k=100 models on single windows)", "k100_seed[0-9].json"), ("shuffled-label control, k = 100", "k100null_seed*.json")]:
        cells, vs = [], []
        for sub in ("avg", "t15"):
            fs = sorted(glob.glob(str(L / sub / pat)))
            key = "test_single_sample" if "k = 1 " in lab else "test"
            v = [json.load(open(f))[key]["bal_acc"] for f in fs]
            vs.append(v)
            cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f} (n={len(v)})" if v else "—")
        p = f"{mannwhitneyu(vs[0], vs[1]).pvalue:.3f}" if min(map(len, vs)) >= 3 else "—"
        lines.append(f"| {lab} | {cells[0]} | {cells[1]} | {p} |")
    for f in sorted(glob.glob(str(L / "t15" / "k*_seed0_aug*.json"))):
        j = json.load(open(f)); lines.append(f"- {Path(f).name}: best val loss {j['best_val_loss']:.4f}, test {j['test']['bal_acc']:.3f}")
    lines.append("")

(R / "t15dec_comparison.md").write_text("\n".join(lines))
print("\n".join(lines))

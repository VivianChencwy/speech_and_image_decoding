"""Collect all result CSVs into summary tables (markdown) and figures (PNG)."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path("/share/naplab/users/wc2973/Computer_and_brain")
R = ROOT / "results"
P = R / "podcast"
FIG = R / "figures"; FIG.mkdir(exist_ok=True)
out = []

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150})
KEY = ["mel", "phoneme", "hubert:1", "hubert:9", "wav2vec2:7", "whisper:12"]
LAB = {"mel": "mel\n(A)", "phoneme": "phoneme\n(B)", "hubert:1": "HuBERT L1\n(C)", "hubert:9": "HuBERT L9\n(C)",
       "wav2vec2:7": "wav2vec2 L7\n(C)", "whisper:12": "Whisper L12\n(C)"}
METRICS = ["r", "top1_pool", "top10_pool", "top10_dm_pool", "acc_true", "acc_pred", "acc_true_m", "acc_ceil"]


def per_sub(tag, kind="ridge"):
    """One row per (subject, target[, loss]): fold-averaged metrics merged with pooled retrieval."""
    fs = [f for f in sorted(glob.glob(str(P / f"{kind}_{tag}.csv"))) if not f.endswith("_pooled.csv")]
    if not fs:
        return None
    d = pd.concat(pd.read_csv(f) for f in fs)
    p = pd.concat(pd.read_csv(f.replace(".csv", "_pooled.csv")) for f in fs)
    keys = ["sub", "target"] + (["loss"] if "loss" in d else [])
    return d.groupby(keys).mean(numeric_only=True).reset_index().merge(
        p.drop(columns=[c for c in p if c in ("n_ch",)]), on=keys)


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1) / np.sqrt(len(x)):.3f}"


def table(df, rows, cols=METRICS, index="target"):
    lines = ["| " + index + " | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in rows:
        s = df[df[index] == r]
        if len(s):
            lines.append(f"| {r} | " + " | ".join(ms(s[c]) for c in cols) + " |")
    return "\n".join(lines)


def wil(a, b):
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return float("nan")


# ------------------------------------------------------------------ main comparison
ridge = per_sub("main")
nn = per_sub("main_*", "nn")
null = per_sub("null")
out.append("## Podcast ECoG: main comparison (mean ± SEM over 9 subjects)\n")
out.append("Metrics: r = mean Pearson r over target dimensions; top1/top10_pool = 3-s segment identification among "
           "all 600 segments (chance 0.0017 / 0.0167); top10_dm_pool = same after removing each segment's mean; "
           "acc_true / acc_pred = balanced 39-way phoneme read-out from the predicted representation (chance 0.0256); "
           "acc_true_m = 5-way manner class (chance 0.2); acc_ceil = read-out from the true representation.\n")
out.append("### Ridge, six key targets\n" + table(ridge, KEY))
if null is not None:
    out.append("\n### Ridge, brain and stimulus misaligned by 15 min (null)\n" + table(null, KEY))
if nn is not None:
    for loss, name in [("mse", "regression loss"), ("clip", "contrastive loss"), ("ce", "cross-entropy")]:
        s = nn[nn["loss"] == loss]
        if len(s):
            out.append(f"\n### Conv+GRU network, {name} (n subjects = {s['sub'].nunique()})\n" + table(s, KEY))

# paired tests across subjects (Wilcoxon signed-rank, two-sided, n = 9; smallest possible p = 0.0039)
out.append("\n### Paired Wilcoxon tests across subjects (ridge)\n")
piv = {m: ridge.pivot(index="sub", columns="target", values=m) for m in METRICS}
lines = ["| comparison | metric | mean diff | p |", "|---|---|---|---|"]
for a, b in [("hubert:1", "mel"), ("hubert:9", "mel"), ("wav2vec2:7", "mel"), ("whisper:12", "mel"),
             ("hubert:1", "hubert:9"), ("phoneme", "mel")]:
    for m in ["top10_pool", "top10_dm_pool", "acc_true"]:
        x, y = piv[m][a], piv[m][b]
        lines.append(f"| {a} vs {b} | {m} | {np.mean(x - y):+.3f} | {wil(x, y):.4f} |")
out.append("\n".join(lines))
if nn is not None:
    out.append("\n### Network vs ridge (paired over subjects present in both)\n")
    lines = ["| target | metric | ridge | net (mse/ce) | net (clip) | p mse-vs-ridge | p clip-vs-ridge |", "|---|---|---|---|---|---|---|"]
    for t in KEY:
        for m in ["r", "top10_pool", "acc_true"]:
            a = ridge[ridge.target == t].set_index("sub")[m]
            b = nn[(nn.target == t) & nn.loss.isin(["mse", "ce"])].set_index("sub")[m]
            c = nn[(nn.target == t) & (nn.loss == "clip")].set_index("sub")[m]
            i = a.index.intersection(b.index)
            row = f"| {t} | {m} | {a[i].mean():.3f} | {b[i].mean():.3f} | "
            row += (f"{c[i].mean():.3f} | {wil(b[i], a[i]):.4f} | {wil(c[i], a[i]):.4f} |" if len(c)
                    else f"n/a | {wil(b[i], a[i]):.4f} | n/a |")
            lines.append(row)
    out.append("\n".join(lines))

# figure 1: key targets x decoder, two metrics (one axis each)
series = [("ridge", ridge, None)]
if nn is not None:
    series += [("conv+GRU, regression / CE", nn[nn.loss.isin(["mse", "ce"])], None), ("conv+GRU, contrastive", nn[nn.loss == "clip"], None)]
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for ax, (m, ttl, ch) in zip(axes, [("top10_pool", "3-s segment identification, top-10 of 600", 10 / 600),
                                   ("acc_true", "Phoneme read-out from predicted representation\n(balanced 39-way accuracy)", 1 / 39)]):
    w = 0.26
    for j, (name, df, _) in enumerate(series):
        for i, t in enumerate(KEY):
            v = df[df.target == t][m].values
            if len(v):
                x = i + (j - (len(series) - 1) / 2) * w
                ax.bar(x, v.mean(), w - 0.03, color=C[j], label=name if i == 0 else None)
                ax.scatter(np.full(len(v), x), v, s=7, color=INK, alpha=0.45, linewidths=0, zorder=3)
    ax.axhline(ch, color=INK2, lw=1, ls="--"); ax.text(len(KEY) - 0.5, ch, " chance", va="bottom", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(KEY))); ax.set_xticklabels([LAB[t] for t in KEY]); ax.set_title(ttl, loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
axes[0].legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "fig1_main.png"); plt.close(fig)

# ------------------------------------------------------------------ layer sweep (ridge)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
panels = [("top10_pool", "Segment identification\n(top-10 of 600)"), ("top10_dm_pool", "Same, segment mean removed"),
          ("acc_true", "Phoneme read-out from\npredicted representation"), ("acc_ceil", "Phoneme read-out from\nTRUE representation (ceiling)")]
out.append("\n## Layer sweep (ridge), mean over subjects\n")
lines = ["| layer | " + " | ".join(f"{mo} {m}" for mo in ("wav2vec2", "hubert", "whisper") for m in ("top10_pool", "acc_true", "acc_ceil")) + " |",
         "|" + "---|" * 10]
for l in range(13):
    lines.append(f"| {l} | " + " | ".join(f"{ridge[ridge.target == f'{mo}:{l}'][m].mean():.3f}"
                                           for mo in ("wav2vec2", "hubert", "whisper") for m in ("top10_pool", "acc_true", "acc_ceil")) + " |")
out.append("\n".join(lines))
for ax, (m, ttl) in zip(axes, panels):
    for j, mo in enumerate(["wav2vec2", "hubert", "whisper"]):
        g = [ridge[ridge.target == f"{mo}:{l}"][m] for l in range(13)]
        mu = np.array([x.mean() for x in g]); se = np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in g])
        ax.plot(range(13), mu, color=C[j], lw=2, marker="o", ms=4, label={"wav2vec2": "wav2vec 2.0 base", "hubert": "HuBERT base", "whisper": "Whisper small enc."}[mo])
        ax.fill_between(range(13), mu - se, mu + se, color=C[j], alpha=0.15, lw=0)
    v = ridge[ridge.target == "mel"][m].mean()
    ax.axhline(v, color=INK2, lw=1.2, ls=":"); ax.text(12, v, "mel ", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_title(ttl, loc="left", fontsize=10); ax.set_xlabel("layer (0 = CNN / embedding output)"); ax.set_xticks(range(0, 13, 2))
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig2_layers.png"); plt.close(fig)

# ------------------------------------------------------------------ data-amount curve
fr = {0.167: per_sub("frac0.167"), 0.333: per_sub("frac0.333"), 0.667: per_sub("frac0.667"), 1.0: ridge}
if all(v is not None for v in fr.values()):
    mins = {f: v["n_train"].mean() / 50 / 60 for f, v in fr.items()}
    out.append("\n## Data-amount curve (ridge), mean over subjects\n")
    for m in ["top10_pool", "acc_true", "r"]:
        lines = [f"| {m}: target | " + " | ".join(f"{mins[f]:.1f} min" for f in fr) + " |", "|" + "---|" * (len(fr) + 1)]
        for t in KEY:
            lines.append(f"| {t} | " + " | ".join(f"{fr[f][fr[f].target == t][m].mean():.3f}" for f in fr) + " |")
        out.append("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, (m, ttl, ch) in zip(axes, [("top10_pool", "Segment identification (top-10 of 600)", 10 / 600),
                                       ("acc_true", "Phoneme read-out (balanced 39-way)", 1 / 39)]):
        for j, t in enumerate(KEY):
            ax.plot([mins[f] for f in fr], [fr[f][fr[f].target == t][m].mean() for f in fr], color=C[j], lw=2, marker="o", ms=4,
                    label=LAB[t].replace("\n", " "))
        ax.axhline(ch, color=INK2, lw=1, ls="--")
        ax.set_xlabel("training data per subject (min)"); ax.set_title(ttl, loc="left", fontsize=10); ax.set_xticks([round(v, 1) for v in mins.values()])
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig3_data_amount.png"); plt.close(fig)

# ------------------------------------------------------------------ electrode ablation
aud, non = per_sub("aud"), per_sub("nonaud")
if aud is not None and non is not None:
    out.append("\n## Electrode-region ablation (ridge)\n")
    out.append(f"Auditory = STG / Heschl / planum temporale / planum polare (Harvard-Oxford). Electrodes per subject: "
               f"auditory {aud.groupby('sub')['n_ch'].first().astype(int).tolist()}, other {non.groupby('sub')['n_ch'].first().astype(int).tolist()}.\n")
    for m in ["top10_pool", "acc_true", "r"]:
        lines = [f"| {m}: target | all electrodes | auditory only | non-auditory only |", "|---|---|---|---|"]
        for t in KEY:
            lines.append(f"| {t} | " + " | ".join(ms(d[d.target == t][m]) for d in (ridge, aud, non)) + " |")
        out.append("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for j, (name, d) in enumerate([("all electrodes", ridge), ("auditory only", aud), ("non-auditory only", non)]):
        for i, t in enumerate(KEY):
            v = d[d.target == t]["top10_pool"].values
            x = i + (j - 1) * 0.26
            ax.bar(x, v.mean(), 0.23, color=C[j], label=name if i == 0 else None)
            ax.scatter(np.full(len(v), x), v, s=7, color=INK, alpha=0.45, linewidths=0, zorder=3)
    ax.axhline(10 / 600, color=INK2, lw=1, ls="--")
    ax.set_xticks(range(len(KEY))); ax.set_xticklabels([LAB[t] for t in KEY]); ax.grid(axis="x", visible=False)
    ax.set_title("Segment identification (top-10 of 600) by electrode subset", loc="left", fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig4_electrodes.png"); plt.close(fig)

# per-subject table
out.append("\n## Per-subject ridge results (top10_pool)\n")
pv = ridge[ridge.target.isin(KEY)].pivot(index="sub", columns="target", values="top10_pool")[KEY]
nch = ridge.groupby("sub")["n_ch"].first()
lines = ["| sub | n electrodes | " + " | ".join(KEY) + " |", "|" + "---|" * (len(KEY) + 2)]
for s in pv.index:
    lines.append(f"| {s} | {int(nch[s])} | " + " | ".join(f"{pv.loc[s, t]:.2f}" for t in KEY) + " |")
out.append("\n".join(lines))

# ------------------------------------------------------------------ resynthesis
f = P / "resynth" / "resynth_scores.csv"
if f.exists():
    d = pd.read_csv(f)
    out.append("\n## Resynthesis from decoded mel (Griffin-Lim): intelligibility\n")
    lines = ["| condition | ESTOI | Whisper WER |", "|---|---|---|"]
    for c in ["original_audio", "ceiling_true", "null_meanmel"]:
        s = d[d.cond == c]
        if len(s):
            lines.append(f"| {c} | {s.estoi.iloc[0]:.3f} | {s.wer.iloc[0]:.3f} |")
    for k in ["ridge", "nn"]:
        s = d[d.cond.str.startswith(k + "_")]
        if len(s):
            lines.append(f"| {k} decoded (n={len(s)} subjects; mean, best) | {s.estoi.mean():.3f}, {s.estoi.max():.3f} | {s.wer.mean():.3f}, {s.wer.min():.3f} |")
    out.append("\n".join(lines))

# ------------------------------------------------------------------ Dutch reproduction
f = R / "dutch" / "linearResults.npy"
if f.exists():
    off = np.load(f)                      # [10 subjects, 10 folds, 23 bins]
    rnd = np.load(R / "dutch" / "randomResults.npy")
    out.append("\n## Reproduction 1: Verwoert et al. 2022 (official code, unmodified)\n")
    lines = ["| sub | official script: mean r | random baseline (mean, 95th pct) |", "|---|---|---|"]
    for i in range(10):
        lines.append(f"| sub-{i + 1:02d} | {off[i].mean():.3f} | {rnd[i].mean():.3f}, {np.percentile(rnd[i].mean(1), 95):.3f} |")
    lines.append(f"| **mean** | **{off.mean():.3f}** (range {off.mean((1, 2)).min():.3f}-{off.mean((1, 2)).max():.3f}) | {rnd.mean():.3f} |")
    out.append("\n".join(lines))
f = R / "dutch" / "extension.csv"
if f.exists():
    d = pd.read_csv(f).groupby("sub")[["official", "ridge", "mlp"]].mean()
    out.append("\n### Extension: same features and folds, three decoders (mean r)\n")
    lines = ["| sub | PCA50+OLS (our re-implementation) | ridge, all features | MLP |", "|---|---|---|---|"]
    for s, r in d.iterrows():
        lines.append(f"| {s} | {r.official:.3f} | {r.ridge:.3f} | {r.mlp:.3f} |")
    lines.append(f"| **mean** | **{d.official.mean():.3f}** | **{d.ridge.mean():.3f}** | **{d.mlp.mean():.3f}** |")
    lines.append(f"\nWilcoxon (n={len(d)}): ridge vs PCA+OLS p={wil(d.ridge, d.official):.4f}; MLP vs ridge p={wil(d.mlp, d.ridge):.4f}; MLP vs PCA+OLS p={wil(d.mlp, d.official):.4f}")
    out.append("\n".join(lines))

# ------------------------------------------------------------------ LibriBrain
f = R / "libribrain" / "baseline.json"
if f.exists():
    d = json.load(open(f))
    out.append("\n## LibriBrain: Colab tutorial model (Sherlock1 sessions 1-9 only; NOT the paper reference model)\n")
    lines = ["| split | n | F1-macro | F1-macro of random predictions | accuracy |", "|---|---|---|---|---|"]
    for k, v in d.items():
        lines.append(f"| {k} | {v['n']} | {v['f1_macro']:.4f} | {v['f1_random']:.4f} | {v['acc']:.4f} |")
    out.append("\n".join(lines))

# ------------------------------------------------------------------ LibriBrain paper reference model
fs = sorted(glob.glob(str(R / "libribrain" / "avg" / "*.json")))
runs = {}
if fs:
    import collections
    runs = collections.defaultdict(list)
    for f in fs:
        d = json.load(open(f)); runs[Path(f).name.split("_seed")[0]].append(d)
    names = {"k100": "k=100, cross-entropy (official config)", "k100w": "k=100, class-weighted cross-entropy",
             "k10": "k=10, cross-entropy", "k100null": "k=100, training labels shuffled (null)"}
    out.append("\n## Reproduction 2: LibriBrain phoneme reference model (libribrain-experiments input-avg config, all 52 h)\n")
    out.append("Mean ± SD over seeds. test = complete k-groups of the public test run (drop_remaining, as in the official "
               "experiments); test+rem = incomplete remainder groups added (competition-style); single = the same model on "
               "single 0.5-s windows. Published: dataset paper, balanced accuracy > 60% at k=100; competition paper, "
               "F1-macro 60.39% on the private holdout.\n")
    lines = ["| setting | seeds | val F1 | val bal. acc | test F1 | test bal. acc | test+rem F1 | single-window F1 | single-window bal. acc |",
             "|---|---|---|---|---|---|---|---|---|"]
    sd = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"
    for t in ["k100", "k100w", "k10", "k100null"]:
        ds = runs.get(t, [])
        if ds:
            g = lambda part, m: sd([d[part][m] for d in ds])
            lines.append(f"| {names[t]} | {len(ds)} | {g('val', 'f1_macro')} | {g('val', 'bal_acc')} | {g('test', 'f1_macro')} | "
                         f"{g('test', 'bal_acc')} | {g('test_with_remainder', 'f1_macro')} | {g('test_single_sample', 'f1_macro')} | "
                         f"{g('test_single_sample', 'bal_acc')} |")
    rnd = [d["test_random"]["f1_macro"] for d in runs["k100"]]
    lines.append(f"\nRandom predictions on the k=100 test groups: F1-macro {np.mean(rnd):.3f}. Test groups: "
                 f"{runs['k100'][0]['test']['n']} (k=100), {runs['k10'][0]['test']['n'] if runs.get('k10') else 'n/a'} (k=10).")
    out.append("\n".join(lines))

# ------------------------------------------------------------------ Podcast ECoG with averaging
fa, fn = P / "avg_phoneme.csv", P / "avg_phoneme_null.csv"
if fa.exists() and fn.exists():
    da = pd.read_csv(fa).groupby(["sub", "k"])[["bal_acc", "f1_macro", "n_groups"]].mean().reset_index()
    dn = pd.read_csv(fn).groupby(["sub", "k"])[["bal_acc", "f1_macro"]].mean().reset_index()
    out.append("\n## Podcast ECoG: phoneme classification with test-time averaging of k tokens (linear classifier)\n")
    lines = ["| k | test groups per fold | bal. acc (mean ± SEM, 9 subj) | best subject | null bal. acc | F1-macro | null F1-macro | Wilcoxon vs null |",
             "|---|---|---|---|---|---|---|---|"]
    for k in sorted(da.k.unique()):
        a, n = da[da.k == k].set_index("sub"), dn[dn.k == k].set_index("sub")
        lines.append(f"| {k} | {a.n_groups.mean():.0f} | {ms(a.bal_acc)} | {a.bal_acc.max():.3f} ({a.bal_acc.idxmax()}) | {ms(n.bal_acc)} | "
                     f"{ms(a.f1_macro)} | {ms(n.f1_macro)} | p={wil(a.bal_acc, n.bal_acc.reindex(a.index)):.4f} |")
    out.append("\n".join(lines) + "\n\nChance (balanced accuracy, 39 classes) = 0.026.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    if runs:
        xs, mu_, sd_ = [], [], []
        for k, t in [(1, "k10"), (10, "k10"), (100, "k100")]:
            v = [d["test_single_sample" if k == 1 else "test"]["bal_acc"] for d in runs[t]]
            xs.append(k); mu_.append(np.mean(v)); sd_.append(np.std(v, ddof=1))
        ax.errorbar(xs, mu_, yerr=sd_, color=C[0], lw=2, marker="o", ms=5, capsize=3, label="trained model (mean ± SD over seeds)")
        vn = [d["test"]["bal_acc"] for d in runs["k100null"]]
        ax.scatter([100], [np.mean(vn)], color=C[1], marker="s", s=30, zorder=3, label="shuffled training labels")
        ax.axhline(0.6, color=INK2, lw=1, ls=":"); ax.text(1.05, 0.62, "dataset paper: > 0.60 at k = 100", fontsize=8, color=INK2)
    ax.set_title("LibriBrain MEG (1 subject, 52 h training)", loc="left", fontsize=10)
    ax2 = axes[1]
    for sub, g in da.groupby("sub"):
        ax2.plot(g.k, g.bal_acc, color=INK2, lw=0.8, alpha=0.5)
    m = da.groupby("k").bal_acc.mean(); mn = dn.groupby("k").bal_acc.mean()
    ax2.plot(m.index, m.values, color=C[0], lw=2.5, marker="o", ms=5, label="mean of 9 subjects (grey: each subject)")
    ax2.plot(mn.index, mn.values, color=C[1], lw=2, marker="s", ms=4, label="brain-stimulus misaligned (null)")
    ax2.set_title("Podcast ECoG (9 subjects, 18 min training each)", loc="left", fontsize=10)
    for a_ in axes:
        a_.set_xscale("log"); a_.set_xlabel("tokens of the same phoneme averaged at test time (k)")
        a_.set_ylabel("balanced accuracy, 39 phonemes"); a_.axhline(1 / 39, color=INK2, lw=1, ls="--")
        a_.legend(fontsize=8, loc="upper left")
    axes[0].set_xticks([1, 10, 100]); axes[0].set_xticklabels(["1", "10", "100"]); axes[0].set_ylim(0, 0.75)
    axes[0].legend(fontsize=8, loc="center left")
    axes[1].set_xticks([1, 5, 10, 20, 50]); axes[1].set_xticklabels(["1", "5", "10", "20", "50"]); axes[1].set_ylim(0, 0.45)
    fig.tight_layout(); fig.savefig(FIG / "fig5_averaging.png"); plt.close(fig)

(R / "summary_tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

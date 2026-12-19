"""Does phoneme identity become decodable from Podcast ECoG once trials are averaged (as in LibriBrain)?

Per subject, 5-fold contiguous-block CV (same folds as the main experiments):
  token   = every aligned phoneme onset (39 classes, silence excluded)
  input   = high-gamma, frames [onset, onset + 25) (0-500 ms at 50 Hz), averaged into 5 bins of 100 ms,
            standardised with training-frame statistics
  model   = linear least-squares classifier on single training tokens (one-hot targets), ridge penalty
            chosen on the validation block; class scores calibrated on validation-block predictions
  test    = test-block tokens grouped per phoneme in time order, k consecutive tokens averaged
            (complete groups only, like LibriBrain's drop_remaining); for a linear model this equals
            averaging the k single-token scores
Metrics: balanced accuracy and macro F1 over the 39 classes. Null control: neural data circularly
shifted by 15 min before everything else.
Usage: python avg_phoneme.py <out_csv> [--null]
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import numpy as np
import pandas as pd
import torch

from common import CACHE, FPS, PHONES, SUBJECTS, T, folds, load_neural
from ridge_exp import Ridge, zfit

dev = "cuda"
KS = [1, 5, 10, 20, 50]
W, NB = 25, 5
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5]
out_csv, NULL = sys.argv[1], "--null" in sys.argv

seg = pd.read_csv(CACHE / "targets" / "phoneme_segments.tsv", sep="\t")
on = np.round(seg["start"].values * FPS).astype(int)
lab = np.array([PHONES.index(p) for p in seg["phone"]]) - 1          # 0..38
keep = on + W <= T
on, lab = on[keep], lab[keep]
oh = torch.eye(39, device=dev)


def feats(x, onsets):
    idx = torch.as_tensor(onsets, device=dev)[:, None] + torch.arange(W, device=dev)
    w = x[idx]                                                       # [n, W, C]
    return w.reshape(len(onsets), NB, W // NB, -1).mean(2).flatten(1)  # [n, NB*C]


def groups(y, k):
    """time-ordered consecutive groups of k tokens per class, complete groups only."""
    out = []
    for c in np.unique(y):
        ii = np.nonzero(y == c)[0]
        out += [ii[j:j + k] for j in range(0, len(ii) - k + 1, k)]
    return out


def metrics(pred, true):
    cls = np.unique(true)
    rec = [np.mean(pred[true == c] == c) for c in cls]
    f1 = []
    for c in range(39):
        tp = np.sum((pred == c) & (true == c)); fp = np.sum((pred == c) & (true != c)); fn = np.sum((pred != c) & (true == c))
        if tp + fp + fn > 0:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(rec)), float(np.mean(f1))


rows = []
for sub in SUBJECTS:
    x = torch.from_numpy(load_neural(sub)).to(dev)
    if NULL:
        x = torch.roll(x, T // 2, 0)
    for f, (tr, va, te) in enumerate(folds()):
        inset = lambda fr: np.isin(on, fr) & np.isin(on + W - 1, fr)
        itr, iva, ite = inset(tr), inset(va), inset(te)
        m, s = zfit(x[tr])
        xs = ((x - m) / s).clamp(-10, 10)
        Xtr, Xva, Xte = feats(xs, on[itr]), feats(xs, on[iva]), feats(xs, on[ite])
        fm, fs = zfit(Xtr)
        Xtr, Xva, Xte = (Xtr - fm) / fs, (Xva - fm) / fs, (Xte - fm) / fs
        ytr, yva, yte = lab[itr], lab[iva], lab[ite]
        R = Ridge(Xtr)
        Ytr = oh[torch.as_tensor(ytr, device=dev)]
        ym = Ytr.mean(0, keepdim=True)
        R.fit(Ytr - ym)
        best = None
        for a in ALPHAS:                                             # alpha by validation balanced accuracy (single tokens)
            wgt = R.weights(a)
            sv = Xva @ wgt
            cm, cs = zfit(sv)
            ba = metrics(((sv - cm) / cs).argmax(1).cpu().numpy(), yva)[0]
            if best is None or ba > best[0]:
                best = (ba, a, wgt, cm, cs)
        _, a, wgt, cm, cs = best
        ste = ((Xte @ wgt - cm) / cs).cpu().numpy()                  # calibrated single-token scores
        for k in KS:
            g = groups(yte, k)
            if len(g) == 0:
                continue
            sc = np.stack([ste[ii].mean(0) for ii in g])
            yt = np.array([yte[ii[0]] for ii in g])
            ba, f1 = metrics(sc.argmax(1), yt)
            rows.append(dict(sub=sub, fold=f, k=k, n_groups=len(g), n_classes=len(np.unique(yt)), alpha=a,
                             bal_acc=ba, f1_macro=f1, n_train_tokens=int(itr.sum())))
    d = pd.DataFrame(rows)
    print(sub, d[d["sub"] == sub].groupby("k")[["bal_acc", "f1_macro", "n_groups"]].mean().round(3).to_dict("index"), flush=True)
    d.to_csv(out_csv, index=False)

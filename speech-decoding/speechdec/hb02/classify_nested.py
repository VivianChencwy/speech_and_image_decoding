"""Nested cross-validation for the linear 50-word classifier on HB02.

Outer: the same 5 word-stratified folds as speechdec.hb02.classify (reporting only).
Inner: 5 folds inside each outer training set choose the feature configuration and ridge penalty:
  bins per window in {8, 16, 32}  x  window end in {768 ms, 1024 ms after onset} (start fixed at -256 ms)
  penalty in {1e1, ..., 1e5}
The chosen configuration is refit on the whole outer training set and scored once on the outer test fold.
The official split (last 50 trials) is scored the same way (inner CV on its 321 training trials).
Usage: python -m speechdec.hb02.classify_nested <HB02.h5> <out_dir>
"""
import itertools
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

H5, OUT = sys.argv[1], Path(sys.argv[2])
dev = "cuda"
PRE = 32
f = h5py.File(H5, "r")
ecog = f["ecog_alldataset"][:].astype(np.float32); ecog = ecog[:, ecog.std(0) > 1e-6]
labels = np.array([x.decode() for x in f["label_alldataset"][:]])
onsets = f["start_ind_re_valid_alldataset"][:]
T = len(ecog); X = torch.from_numpy(ecog).to(dev)
ok = labels != "e"; vocab = sorted(set(labels[ok])); w2i = {w: i for i, w in enumerate(vocab)}
y = np.array([w2i.get(l, -1) for l in labels])
CONFIGS = list(itertools.product([8, 16, 32], [96, 128]))      # (bins, frames after the window start - PRE)
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5]


def feats(idx, bins, length):
    L = PRE + length; L -= L % bins
    fr = torch.as_tensor(onsets[idx][:, None] - PRE + np.arange(L)[None], device=dev).clamp(0, T - 1)
    return X[fr].reshape(len(idx), bins, L // bins, -1).mean(2).flatten(1)


def fit_predict(tr, te, bins, length, alphas):
    A, E = feats(tr, bins, length), feats(te, bins, length)
    m, s = A.mean(0), A.std(0) + 1e-6; A, E = (A - m) / s, (E - m) / s
    Y1 = torch.eye(50, device=dev)[torch.as_tensor(y[tr], device=dev)]
    ev, evec = torch.linalg.eigh((A.T @ A).double()); vxy = evec.T @ (A.T @ (Y1 - Y1.mean(0))).double()
    return {a: (E @ (evec @ (vxy / (ev[:, None] + a))).float()).cpu().numpy() for a in alphas}


def strat_folds(idx, k, seed):
    rng = np.random.default_rng(seed); fo = np.zeros(len(idx), int)
    for w in np.unique(y[idx]):
        ii = rng.permutation(np.nonzero(y[idx] == w)[0]); fo[ii] = (np.arange(len(ii)) + rng.integers(k)) % k
    return [(idx[fo != j], idx[fo == j]) for j in range(k)]


def choose(tr):
    acc = {}
    for (bins, length) in CONFIGS:
        hits = {a: 0 for a in ALPHAS}
        for itr, ite in strat_folds(tr, 5, 1):
            sc = fit_predict(itr, ite, bins, length, ALPHAS)
            for a in ALPHAS:
                hits[a] += (sc[a].argmax(1) == y[ite]).sum()
        for a in ALPHAS:
            acc[(bins, length, a)] = hits[a] / len(tr)
    best = max(acc, key=acc.get)
    return best, acc[best]


rows = []
n = len(labels); allidx = np.nonzero(ok)[0]
rng = np.random.default_rng(0); fold_of = np.zeros(n, int)
for w in set(labels):                                           # identical folds to speechdec.hb02.classify
    ii = rng.permutation(np.nonzero(labels == w)[0]); fold_of[ii] = (np.arange(len(ii)) + rng.integers(5)) % 5
splits = [("official", 0, np.arange(n - 50), np.arange(n - 50, n))] + \
         [("cv5", k, np.nonzero(fold_of != k)[0], np.nonzero(fold_of == k)[0]) for k in range(5)]
for split, k, tr, te in splits:
    tr, te = tr[ok[tr]], te[ok[te]]
    (bins, length, a), inner = choose(tr)
    sc = fit_predict(tr, te, bins, length, [a])[a]
    order = np.argsort(-sc, 1)
    for j, t in enumerate(te):
        rows.append(dict(split=split, fold=k, trial=t, word=labels[t], bins=bins, window_ms=int((PRE + length) * 8 - 256),
                         alpha=a, inner_acc=inner, pred=vocab[order[j, 0]], rank=int(np.nonzero(order[j] == y[t])[0][0])))
    d = pd.DataFrame(rows); d = d[(d.split == split) & (d.fold == k)]
    print(split, k, f"chosen bins={bins} window_end={(length - 0) * 8} ms alpha={a:g} inner acc={inner:.3f} -> "
          f"test top1 {(d['rank'] < 1).mean():.3f} top5 {(d['rank'] < 5).mean():.3f}", flush=True)
d = pd.DataFrame(rows); d.to_csv(OUT / "classify_nested.csv", index=False)
for split, g in d.groupby("split"):
    print(split, "OVERALL n", len(g), "top1 %.3f top5 %.3f" % ((g['rank'] < 1).mean(), (g['rank'] < 5).mean()))

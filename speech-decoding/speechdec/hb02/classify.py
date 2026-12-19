"""Which of the 50 words was spoken? Direct classification from HB02 ECoG (Moses et al. 2021 style).

Input: ECoG window [onset - 256 ms, onset + 768 ms) (128 frames x 128 channels), standardised with
training statistics. Labels: the 50 nouns (the single trial labelled "e" is dropped).
Models
  linear  mean high-gamma in 16 bins of 64 ms -> standardised -> ridge classifier (one-hot least squares),
          penalty chosen on a validation split of the training trials
  seq     the reconstruction network's encoder (linear, 3 dilated conv blocks, 2-layer BiGRU) + attention
          pooling + linear head; cross-entropy; window jitter / channel dropout / noise augmentation;
          early stopping on validation; ensemble of 5 seeds (averaged softmax)
Evaluations: (1) the official test split (last 50 trials); (2) 5-fold cross-validation over all trials,
folds stratified by word (each word's repetitions spread over folds).
Outputs <out>/classify_<split>.csv with per-trial probabilities' ranks and top-1 predictions.
Usage: python -m speechdec.hb02.classify <HB02.h5> <out_dir>
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

H5, OUT = sys.argv[1], Path(sys.argv[2])
dev = "cuda"
PRE, LEN, PAD = 32, 128, 16
f = h5py.File(H5, "r")
ecog = f["ecog_alldataset"][:].astype(np.float32)
ecog = ecog[:, ecog.std(0) > 1e-6]
labels = np.array([x.decode() for x in f["label_alldataset"][:]])
onsets = f["start_ind_re_valid_alldataset"][:]
ok = labels != "e"
vocab = sorted(set(labels[ok])); w2i = {w: i for i, w in enumerate(vocab)}
y_all = np.array([w2i.get(l, -1) for l in labels])
T = len(ecog); X = torch.from_numpy(ecog).to(dev)


def win(idx, mx, sx, shift=None):
    s = onsets[idx] - PRE + (0 if shift is None else shift)
    xi = torch.as_tensor(s[:, None] - PAD + np.arange(LEN + 2 * PAD)[None], device=dev).clamp(0, T - 1)
    return (X[xi] - mx) / sx


def stats(idx):
    fr = np.unique(np.concatenate([np.arange(o - PRE - PAD, o - PRE + LEN + PAD) for o in onsets[idx]]))
    fr = fr[(fr >= 0) & (fr < T)]
    return X[fr].mean(0), X[fr].std(0) + 1e-6


def linear(tr, te, rng):
    mx, sx = stats(tr)
    feat = lambda idx: win(idx, mx, sx)[:, PAD:PAD + LEN].reshape(len(idx), 16, 8, -1).mean(2).flatten(1)
    va = rng.choice(tr, len(tr) // 8, replace=False); fit = np.setdiff1d(tr, va)
    best = None
    for idx_fit, idx_eval, final in ((fit, va, False), (tr, te, True)):
        A = feat(idx_fit); m, s = A.mean(0), A.std(0) + 1e-6; A = (A - m) / s
        Yo = torch.eye(50, device=dev)[torch.as_tensor(y_all[idx_fit], device=dev)]
        ev, evec = torch.linalg.eigh((A.T @ A).double()); vxy = evec.T @ (A.T @ (Yo - Yo.mean(0))).double()
        E = (feat(idx_eval) - m) / s
        if not final:
            for al in [1e1, 1e2, 1e3, 1e4, 1e5]:
                w = (evec @ (vxy / (ev[:, None] + al))).float()
                acc = ((E @ w).argmax(1).cpu().numpy() == y_all[idx_eval]).mean()
                if best is None or acc > best[0]:
                    best = (acc, al)
        else:
            w = (evec @ (vxy / (ev[:, None] + best[1]))).float()
            return (E @ w).cpu().numpy()                                          # class scores


class Block(nn.Module):
    def __init__(self, d, dil):
        super().__init__()
        self.c = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil); self.n = nn.BatchNorm1d(d); self.p = nn.Dropout(0.2)

    def forward(self, x):
        return x + self.p(nn.functional.gelu(self.n(self.c(x))))


class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.inp = nn.Linear(c, 128); self.drop = nn.Dropout(0.3)
        self.blocks = nn.Sequential(Block(128, 1), Block(128, 2), Block(128, 4))
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.att = nn.Linear(128, 1); self.head = nn.Linear(128, 50)

    def forward(self, x):
        h = self.drop(nn.functional.gelu(self.inp(x)))
        h = self.gru(self.blocks(h.transpose(1, 2)).transpose(1, 2))[0]
        a = self.att(h).softmax(1)
        return self.head(self.drop((a * h).sum(1)))


def seq(tr, te, seed):
    torch.manual_seed(seed); r = np.random.default_rng(seed)
    mx, sx = stats(tr)
    va = r.choice(tr, len(tr) // 8, replace=False); fit = np.setdiff1d(tr, va)
    net = Net(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
    xv, yv = win(va, mx, sx), torch.as_tensor(y_all[va], device=dev)
    best, state, bad = np.inf, None, 0
    for ep in range(400):
        net.train()
        perm = r.permutation(fit)
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            x = win(b, mx, sx, shift=r.integers(-8, 9, len(b)))
            x = x * (torch.rand(x.shape[0], 1, x.shape[2], device=dev) > 0.15) + 0.2 * torch.randn_like(x)
            loss = nn.functional.cross_entropy(net(x), torch.as_tensor(y_all[b], device=dev), label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.cross_entropy(net(xv), yv).item()
        if v < best - 1e-4:
            best, state, bad = v, {k: x_.clone() for k, x_ in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 30:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return net(win(te, mx, sx)).softmax(1).cpu().numpy()


def evaluate(split, folds):
    rows = []
    for k, (tr, te) in enumerate(folds):
        tr, te = tr[ok[tr]], te[ok[te]]
        s_lin = linear(tr, te, np.random.default_rng(k))
        s_seq = np.mean([seq(tr, te, 10 * k + s) for s in range(5)], 0)
        for name, s in (("linear", s_lin), ("seq", s_seq)):
            order = np.argsort(-s, 1)
            for j, t in enumerate(te):
                rows.append(dict(split=split, fold=k, trial=t, word=labels[t], model=name,
                                 pred=vocab[order[j, 0]], rank=int(np.nonzero(order[j] == y_all[t])[0][0])))
        d = pd.DataFrame(rows); d = d[d.fold == k]
        print(split, "fold", k, d.groupby("model").apply(lambda g: f"top1 {(g['rank'] < 1).mean():.3f} top5 {(g['rank'] < 5).mean():.3f}").to_dict(), flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / f"classify_{split}.csv", index=False)
    print(split, "OVERALL", d.groupby("model").apply(lambda g: f"n {len(g)} top1 {(g['rank'] < 1).mean():.3f} top5 {(g['rank'] < 5).mean():.3f}").to_dict(), flush=True)


n = len(labels)
evaluate("official", [(np.arange(n - 50), np.arange(n - 50, n))])
rng = np.random.default_rng(0)
fold_of = np.zeros(n, int)
for w in set(labels):
    ii = rng.permutation(np.nonzero(labels == w)[0]); fold_of[ii] = (np.arange(len(ii)) + rng.integers(5)) % 5
evaluate("cv5", [(np.nonzero(fold_of != k)[0], np.nonzero(fold_of == k)[0]) for k in range(5)])

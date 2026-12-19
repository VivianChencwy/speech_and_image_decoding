"""Extension of reproduction 1 (Verwoert et al. 2022, sEEG speech production -> mel spectrogram).

Uses the features written by the official extract_features.py and the official evaluation
(10 unshuffled folds, mean Pearson r over the 23 log-mel bins), and compares
  official  PCA(50) + ordinary least squares      (re-implementation of reconstruction_minimal.py)
  ridge     ridge regression on all stacked features, alpha chosen on an inner validation split
  mlp       2-hidden-layer MLP on the same stacked features, early-stopped on the same split
Usage: python -m speechdec.dutch.extension <features_dir> <out_csv>
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

dev = "cuda"
feat_dir, out_csv = sys.argv[1], sys.argv[2]
NF = 10


def pearson(p, y):
    p = p - p.mean(0); y = y - y.mean(0)
    return ((p * y).sum(0) / (p.norm(dim=0) * y.norm(dim=0) + 1e-8)).mean().item()


def fit_mlp(xtr, ytr, xva, yva, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(xtr.shape[1], 512), nn.GELU(), nn.Dropout(0.5),
                        nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.5), nn.Linear(512, ytr.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state, bad = -1, None, 0
    for ep in range(200):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = nn.functional.mse_loss(net(xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            r = pearson(net(xva), yva)
        if r > best + 1e-4:
            best, state, bad = r, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(state); net.eval()
    return net


rows = []
for s in range(1, 11):
    pt = f"sub-{s:02d}"
    X = torch.from_numpy(np.load(f"{feat_dir}/{pt}_feat.npy")).float().to(dev)
    Y = torch.from_numpy(np.load(f"{feat_dir}/{pt}_spec.npy")).float().to(dev)
    n = len(X)
    edges = [(k * (n // NF) + min(k, n % NF), (k + 1) * (n // NF) + min(k + 1, n % NF)) for k in range(NF)]  # = sklearn KFold
    for k, (a, b) in enumerate(edges):
        te = torch.arange(a, b, device=dev)
        tr_all = torch.cat([torch.arange(0, a, device=dev), torch.arange(b, n, device=dev)])
        mu, sd = X[tr_all].mean(0), X[tr_all].std(0)
        Xn = (X - mu) / sd
        res = dict(sub=pt, fold=k, n_feat=X.shape[1], n_frames=n)
        # official: PCA(50) + OLS on all training frames
        _, _, V = torch.pca_lowrank(Xn[tr_all], q=50, center=True, niter=6)
        ztr, zte = Xn[tr_all] @ V, Xn[te] @ V
        A = torch.cat([ztr, torch.ones(len(ztr), 1, device=dev)], 1)
        W = torch.linalg.lstsq(A, Y[tr_all]).solution
        res["official"] = pearson(torch.cat([zte, torch.ones(len(zte), 1, device=dev)], 1) @ W, Y[te])
        # inner split: last 10 % of the training frames = validation
        nv = len(tr_all) // 10
        tr, va = tr_all[:-nv], tr_all[-nv:]
        my, sy = Y[tr].mean(0), Y[tr].std(0)
        Yn = (Y - my) / sy
        g = (Xn[tr].T @ Xn[tr]).double(); ev, evec = torch.linalg.eigh(g)
        vxy = evec.T @ (Xn[tr].T @ Yn[tr]).double()
        best = (-1, None)
        for al in [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]:
            w = (evec @ (vxy / (ev[:, None] + al))).float()
            r = pearson(Xn[va] @ w, Yn[va])
            if r > best[0]:
                best = (r, w, al)
        res["ridge"], res["ridge_alpha"] = pearson(Xn[te] @ best[1], Yn[te]), best[2]
        net = fit_mlp(Xn[tr], Yn[tr], Xn[va], Yn[va], seed=k)
        with torch.no_grad():
            res["mlp"] = pearson(net(Xn[te]), Yn[te])
        rows.append(res)
    d = pd.DataFrame(rows)
    print(pt, d[d["sub"] == pt][["official", "ridge", "mlp"]].mean().round(3).to_dict(), flush=True)
    d.to_csv(out_csv, index=False)

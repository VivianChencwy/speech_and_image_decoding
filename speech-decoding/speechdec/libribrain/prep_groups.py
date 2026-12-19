"""Fast, memory-light re-implementation of the LibriBrain phoneme data pipeline.

Replicates pnpl.datasets.LibriBrainPhoneme + GroupedDataset as used in
neural-processing-lab/libribrain-experiments (configs/phoneme/input-avg):
  * samples  = events with kind == "phoneme", excluding "sil" and "oov_S"; label = segment before "_"
  * window   = data[:, int(onset * 250) : +125]  (tmin 0, tmax 0.5 s)
  * standardise with channel mean / std pooled over ALL TRAINING runs, then clip to +-10
  * groups   = for each phoneme, consecutive samples in dataset order, k per group (GroupedDataset,
               shuffle=False); averaged. Train / val / test use drop_remaining=True as in the official
               experiments; for val / test the incomplete last group of each phoneme is also saved
               (flag `complete` = 0), which is how the competition holdout was built.
Single-sample windows of val / test are saved too. Instead of reading one 0.5-s window at a time
from disk (the reason the tutorial run took two hours), each run is loaded once onto the GPU, and
every sample is added into its group's running sum on the GPU (group id = rank of the sample within
its phoneme // k), so nothing large passes through host memory (the job has 16 GB RAM).

Usage: python -m speechdec.libribrain.prep_groups <data_dir> <out_dir> k1 [k2 ...]
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from pnpl.datasets.libribrain2025.constants import (PHONEME_LABELS_SORTED, RUN_KEYS, TEST_RUN_KEYS,
                                                    VALIDATION_RUN_KEYS)

data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
KS = [int(k) for k in sys.argv[3:]]
out_dir.mkdir(parents=True, exist_ok=True)
dev = "cuda"
SF, L, CLIP = 250, 125, 10.0
PH2ID = {p: i for i, p in enumerate(PHONEME_LABELS_SORTED)}
PREP = "bads+headpos+sss+notch+bp+ds"

val_keys = {tuple(k) for k in VALIDATION_RUN_KEYS}
test_keys = {tuple(k) for k in TEST_RUN_KEYS}
parts = {"train": [tuple(k) for k in RUN_KEYS if tuple(k) not in val_keys | test_keys],
         "val": [tuple(k) for k in RUN_KEYS if tuple(k) in val_keys],
         "test": [tuple(k) for k in RUN_KEYS if tuple(k) in test_keys]}


def paths(key):
    s, ses, task, run = key
    stem = f"sub-{s}_ses-{ses}_task-{task}_run-{run}"
    return (data_dir / task / "derivatives" / "serialised" / f"{stem}_proc-{PREP}_meg.h5",
            data_dir / task / "derivatives" / "events" / f"{stem}_events.tsv")


def events(key):
    ev = pd.read_csv(paths(key)[1], sep="\t")
    ev = ev[(ev["kind"] == "phoneme") & (ev["segment"] != "oov_S") & (ev["segment"] != "sil")]
    return ev["timemeg"].values, np.array([PH2ID[s.split("_")[0]] for s in ev["segment"].values])


def load(key):
    with h5py.File(paths(key)[0], "r") as f:
        return f["data"][:]


# ---- 1. pooled standardisation statistics over the training runs (StandardizationMixin) ----
if (out_dir / "stats.npz").exists():
    st = np.load(out_dir / "stats.npz"); mu, sd = st["mean"], st["std"]
else:
    means, stds, ns = [], [], []
    for key in parts["train"]:
        x = torch.from_numpy(load(key)).to(dev, torch.float64)
        means.append(x.mean(1).cpu().numpy()); stds.append(x.std(1, unbiased=False).cpu().numpy()); ns.append(x.shape[1])
        del x
    means, stds, ns = np.array(means), np.array(stds), np.array(ns, float)
    mu = np.average(means, axis=0, weights=ns)
    sd = np.sqrt(((stds ** 2) * ns[:, None]).sum(0) / ns.sum() + (((means - mu) ** 2) * ns[:, None]).sum(0) / ns.sum())
    np.savez(out_dir / "stats.npz", mean=mu, std=sd)
mu_t = torch.from_numpy(mu).float().to(dev)[:, None]
sd_t = torch.from_numpy(sd).float().to(dev)[:, None]
print("stats from", len(parts["train"]), "train runs", flush=True)

# ---- 2. stream every partition, accumulate averaged groups on the GPU ----
summary = {}
for part, keys in parts.items():
    # pass A (events only): number of usable samples per phoneme, to size the group buffers
    ev = {}
    for key in keys:
        on, lab = events(key)
        with h5py.File(paths(key)[0], "r") as f:
            T = f["data"].shape[1]
        st = np.maximum(0, (on * SF).astype(int))          # int() truncation as in pnpl
        ok = st + L <= T                                   # drop windows running past the end
        ev[key] = (st[ok], lab[ok], int((~ok).sum()))
    n_per_class = np.bincount(np.concatenate([v[1] for v in ev.values()]), minlength=39)
    # group g of class c holds samples with rank r in [g*k, (g+1)*k); global ids: offset[c] + r // k
    offs = {k: np.concatenate([[0], np.cumsum(-(-n_per_class // k))]) for k in KS}
    G = {k: torch.zeros(int(offs[k][-1]), 306, L, device=dev) for k in KS}
    seen = np.zeros(39, int)
    singles = []
    for key in keys:
        st, lab, _ = ev[key]
        x = torch.from_numpy(load(key)).to(dev)
        x = ((x - mu_t) / sd_t).clamp(-CLIP, CLIP)
        rank = np.zeros(len(lab), int)
        for c in np.unique(lab):                           # rank within phoneme in dataset order
            m = lab == c
            rank[m] = seen[c] + np.arange(m.sum())
            seen[c] += m.sum()
        for i in range(0, len(lab), 4096):
            idx = torch.as_tensor(st[i:i + 4096], device=dev)[:, None] + torch.arange(L, device=dev)
            w = x[:, idx].permute(1, 0, 2)                 # [n, 306, L]
            if part != "train":
                singles.append(w.half().cpu())
            for k in KS:
                gid = torch.as_tensor(offs[k][lab[i:i + 4096]] + rank[i:i + 4096] // k, device=dev)
                G[k].index_add_(0, gid, w)
        del x
        print(part, key, "samples", len(lab), flush=True)
    for k in KS:
        size = np.concatenate([np.full(-(-n // k), k) for n in n_per_class])
        size[np.cumsum(-(-n_per_class // k))[n_per_class > 0] - 1] = \
            np.where(n_per_class % k == 0, k, n_per_class % k)[n_per_class > 0]
        ycls = np.concatenate([np.full(-(-n // k), c) for c, n in enumerate(n_per_class)])
        complete = size == k
        keep = np.ones(len(size), bool) if part != "train" else complete
        X = np.lib.format.open_memmap(out_dir / f"{part}_k{k}_x.npy", mode="w+", dtype=np.float16,
                                      shape=(int(keep.sum()), 306, L))
        sel = np.nonzero(keep)[0]
        for j in range(0, len(sel), 2048):
            s_ = torch.as_tensor(sel[j:j + 2048], device=dev)
            X[j:j + 2048] = (G[k][s_] / torch.as_tensor(size[sel[j:j + 2048]], device=dev)[:, None, None]).half().cpu().numpy()
        X.flush(); del X
        np.save(out_dir / f"{part}_k{k}_y.npy", ycls[keep])
        np.save(out_dir / f"{part}_k{k}_complete.npy", complete[keep].astype(int))
        del G[k]
        torch.cuda.empty_cache()
    if part != "train":
        np.save(out_dir / f"{part}_k1_x.npy", torch.cat(singles).numpy())
        np.save(out_dir / f"{part}_k1_y.npy", np.concatenate([v[1] for v in ev.values()]))
    summary[part] = dict(runs=len(keys), samples=int(n_per_class.sum()),
                         dropped_windows=int(sum(v[2] for v in ev.values())),
                         complete_groups={k: int((-(-n_per_class // k) - (n_per_class % k > 0)).sum()) for k in KS})
    print(part, summary[part], flush=True)
json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
print("PREP_DONE", flush=True)

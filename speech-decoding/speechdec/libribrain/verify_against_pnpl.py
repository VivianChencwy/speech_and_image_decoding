"""Check that prep_groups.py reproduces pnpl exactly: compare single-sample windows and labels of the
validation and test partitions with pnpl.datasets.LibriBrainPhoneme (given the same train statistics),
and the first complete k-group of a few phonemes with pnpl's GroupedDataset logic.
Usage: python -m speechdec.libribrain.verify_against_pnpl <data_dir> <groups_dir>
"""
import sys

import numpy as np
from pnpl.datasets import LibriBrainPhoneme

data_dir, gdir = sys.argv[1], sys.argv[2]
st = np.load(f"{gdir}/stats.npz")
rng = np.random.default_rng(0)
ok = True
for part, name in [("validation", "val"), ("test", "test")]:
    ds = LibriBrainPhoneme(data_path=data_dir, partition=part, tmin=0.0, tmax=0.5,
                           channel_means=st["mean"], channel_stds=st["std"])
    X = np.load(f"{gdir}/{name}_k1_x.npy", mmap_mode="r")
    Y = np.load(f"{gdir}/{name}_k1_y.npy")
    print(name, "pnpl samples", len(ds), "ours", len(Y))
    ok &= len(ds) == len(Y)
    for i in rng.choice(len(Y), 200, replace=False):
        x, y = ds[i]
        d = np.abs(np.asarray(x, np.float32) - X[i].astype(np.float32)).max()
        if d > 0.02 or int(y) != int(Y[i]):
            print("MISMATCH", name, i, d, int(y), int(Y[i])); ok = False
    # first complete group of 10 for three phonemes, following GroupedDataset (dataset order)
    G = np.load(f"{gdir}/{name}_k10_x.npy", mmap_mode="r")
    GY = np.load(f"{gdir}/{name}_k10_y.npy")
    for c in np.unique(Y)[:3]:
        idx = np.nonzero(Y == c)[0][:10]
        ref = np.mean([np.asarray(ds[i][0], np.float32) for i in idx], 0)
        j = np.nonzero(GY == c)[0][0]
        d = np.abs(ref - G[j].astype(np.float32)).max()
        print(name, "group check class", c, "max abs diff", round(float(d), 4))
        ok &= d < 0.02
print("VERIFY_OK" if ok else "VERIFY_FAILED")

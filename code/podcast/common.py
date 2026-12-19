"""Shared constants and helpers for the Podcast ECoG experiments."""
import os
from pathlib import Path

import numpy as np

ROOT = Path("/share/naplab/users/wc2973/Computer_and_brain")
RAW = ROOT / "data" / "podcast"            # downloaded OpenNeuro ds005574 subset
# derived arrays; the shared volume reads at only a few MB/s, so experiments point this at
# node-local disk via $PODCAST_CACHE and the arrays are mirrored back to data/podcast_cache
CACHE = Path(os.environ.get("PODCAST_CACHE", ROOT / "data" / "podcast_cache"))
RESULTS = ROOT / "results" / "podcast"

FPS = 50                # common frame rate (Hz) for neural data and all targets
DUR = 1800              # stimulus duration (s)
T = FPS * DUR           # 90000 frames
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 10)]

ARPABET = ["B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R",
           "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH", "AA", "AE", "AH", "AO", "AW",
           "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]
PHONES = ["sil"] + ARPABET   # class 0 = silence / non-speech

N_FOLDS = 5
GAP = 5 * FPS           # frames dropped from train on each side of a test block
SEG = 3 * FPS           # 3-s segments for retrieval


def folds(n_folds=N_FOLDS, t=T, gap=GAP):
    """Contiguous-block CV. Yields (train_idx, val_idx, test_idx).

    The validation block is the block following the test block (cyclic); it is
    used for hyper-parameter selection / early stopping only. Train frames within
    `gap` of the test or validation block are dropped to limit temporal leakage.
    """
    edges = np.linspace(0, t, n_folds + 1).astype(int)
    for k in range(n_folds):
        te = (edges[k], edges[k + 1])
        kv = (k + 1) % n_folds
        va = (edges[kv], edges[kv + 1])
        mask = np.ones(t, bool)
        for a, b in (te, va):
            mask[max(0, a - gap):min(t, b + gap)] = False
        yield np.nonzero(mask)[0], np.arange(*va), np.arange(*te)


def load_neural(sub):
    return np.load(CACHE / "neural" / f"{sub}.npy")


def load_target(name):
    """name: 'mel', 'phoneme', or '<model>:<layer>' e.g. 'hubert:9'."""
    if name == "mel":
        return np.load(CACHE / "targets" / "mel.npy").astype(np.float32)
    if name == "phoneme":
        lab = np.load(CACHE / "targets" / "phoneme.npy")
        return np.eye(len(PHONES), dtype=np.float32)[lab]
    model, layer = name.split(":")
    arr = np.load(CACHE / "targets" / f"{model}.npy", mmap_mode="r")
    return np.asarray(arr[int(layer)], dtype=np.float32)

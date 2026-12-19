"""High-gamma envelope (512 Hz .fif) -> 50 Hz float32 array [T, C] per subject."""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import json

import mne
import numpy as np
import pandas as pd

from common import CACHE, FPS, RAW, SUBJECTS, T

out = CACHE / "neural"
out.mkdir(parents=True, exist_ok=True)
summary = {}
for sub in SUBJECTS:
    f = RAW / "derivatives" / "ecogprep" / sub / "ieeg" / f"{sub}_task-podcast_desc-highgamma_ieeg.fif"
    raw = mne.io.read_raw_fif(f, preload=True, verbose="error")
    raw.pick("ecog", exclude="bads")
    sf, dur = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
    raw.resample(FPS, verbose="error")          # anti-aliased
    x = raw.get_data().T.astype(np.float64)     # [T, C]
    x = x[:T] if len(x) >= T else np.pad(x, ((0, T - len(x)), (0, 0)), mode="edge")
    # scale only (no centring statistics that matter): divide by per-channel median so
    # values are O(1); real standardisation happens inside each CV fold.
    x = x / np.median(x, axis=0, keepdims=True)
    np.save(out / f"{sub}.npy", x.astype(np.float32))
    el = pd.read_csv(RAW / sub / "ieeg" / f"{sub}_space-MNI152NLin2009aSym_electrodes.tsv", sep="\t")
    el = el.set_index("name").reindex(raw.ch_names).reset_index()
    el.to_csv(out / f"{sub}_electrodes.tsv", sep="\t", index=False)
    summary[sub] = dict(n_ch=len(raw.ch_names), sfreq_in=sf, dur_s=dur,
                        n_unlocalized=int(el["x"].isna().sum()), nan=int(np.isnan(x).sum()))
    print(sub, summary[sub], flush=True)
json.dump(summary, open(out / "summary.json", "w"), indent=1)

"""Intelligibility of the decoded Dutch words.

For every trial (word onset .. +2 s) and condition (original recording, ceiling = true mel through the
vocoder, decoded ridge / MLP, with and without variance matching, and two unit-selection variants):
  * Whisper large-v3-turbo transcription (language fixed to Dutch); a trial counts as recognised when
    the normalised prompted word appears among the transcribed tokens; character error rate vs the word
  * chance: the same transcriptions scored against the word of a different trial (shifted by 50)
Per participant and condition: STOI and extended STOI of the full session against the original.
Usage: python -m speechdec.dutch.evaluate <decode_dir>
"""
import re
import sys
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from pystoi import stoi
from transformers import pipeline

D = Path(sys.argv[1])
SR, SEG = 24000, 2.0
CONDS = ["original", "ceiling", "ridge", "mlp", "ridge_vm", "mlp_vm", "mlp_us", "neural_us"]
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=0,
               torch_dtype=torch.float16)


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t)).strip()


rows, srows = [], []
subs = sorted(p.stem for p in D.glob("sub-*.npz"))
for sub in subs:
    z = np.load(D / f"{sub}.npz", allow_pickle=True)
    words, onsets = [norm(w) for w in z["words"]], z["onset_s"]
    wavs = {c: sf.read(D / f"{sub}_{c}.wav", dtype="float32")[0] for c in CONDS}
    n = min(len(w) for w in wavs.values())
    for c in CONDS[1:]:
        srows.append(dict(sub=sub, cond=c, stoi=stoi(wavs["original"][:n], wavs[c][:n], SR),
                          estoi=stoi(wavs["original"][:n], wavs[c][:n], SR, extended=True)))
    for c in CONDS:
        segs = [{"raw": wavs[c][int(o * SR):int((o + SEG) * SR)], "sampling_rate": SR} for o in onsets]
        hyp = [norm(h["text"]) for h in asr(segs, batch_size=32, generate_kwargs={"language": "dutch", "task": "transcribe"})]
        for i, (w, h) in enumerate(zip(words, hyp)):
            other = words[(i + 50) % len(words)]
            rows.append(dict(sub=sub, cond=c, trial=i, word=w, hyp=h, correct=int(w in h.split()),
                             cer=min(1.0, jiwer.cer(w, h)) if h else 1.0,
                             chance_correct=int(other in h.split()), chance_cer=min(1.0, jiwer.cer(other, h)) if h else 1.0))
    d = pd.DataFrame(rows)
    print(sub, d[d["sub"] == sub].groupby("cond")[["correct", "cer", "chance_correct"]].mean().round(3).to_dict("index"), flush=True)
    d.to_csv(D / "asr_trials.csv", index=False)
    pd.DataFrame(srows).to_csv(D / "stoi.csv", index=False)
print("EVAL_DONE")

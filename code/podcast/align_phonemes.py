"""Frame-level (50 Hz) phoneme labels for the podcast stimulus.

The dataset gives word onsets/offsets but no phoneme timing. We get pronunciations with
g2p_en (CMUdict + neural fallback) and place phoneme boundaries inside each word by CTC
forced alignment with a wav2vec2 phoneme recogniser (charsiu/en_w2v2_ctc_libris_and_cv).
Output: targets/phoneme.npy [T] int (0 = silence, 1..39 = ARPAbet) and phoneme_segments.tsv
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import json
import re

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF
from g2p_en import G2p
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2ForCTC

from common import CACHE, DUR, FPS, PHONES, RAW, T

SR = 16000
out = CACHE / "targets"
dev = "cuda"
vocab = json.load(open(hf_hub_download("charsiu/tokenizer_en_cmu", "vocab.json")))
BLANK = vocab["[PAD]"]
model = Wav2Vec2ForCTC.from_pretrained("charsiu/en_w2v2_ctc_libris_and_cv").to(dev).eval()

wav, sr = sf.read(out / "podcast_16k.wav", dtype="float32")
assert sr == SR
wav = torch.from_numpy(wav)

# emissions over the whole file, 20-s windows with 5-s margins
emis = torch.zeros(T, len(vocab))
keep, margin = 20, 5
with torch.no_grad():
    for s in range(0, DUR, keep):
        a, b = max(0, s - margin), min(DUR, s + keep + margin)
        w = wav[a * SR:b * SR]
        w = (w - w.mean()) / (w.std() + 1e-7)
        lp = model(w[None].to(dev)).logits[0].log_softmax(-1).cpu()
        lo = (s - a) * FPS
        seg = lp[lo:lo + keep * FPS]
        emis[s * FPS:s * FPS + len(seg)] = seg
        if len(seg) < keep * FPS:
            emis[s * FPS + len(seg):s * FPS + keep * FPS] = seg[-1]

words = pd.read_csv(RAW / "stimuli" / "podcast_transcript.csv")
g2p = G2p()
labels = np.zeros(T, np.int64)
rows, n_fallback, n_empty = [], 0, 0
for wi, r in words.iterrows():
    if not (np.isfinite(r.start) and np.isfinite(r.end)) or r.end <= r.start:
        n_empty += 1
        continue
    phs = [re.sub(r"\d", "", p) for p in g2p(str(r.word)) if re.sub(r"\d", "", p) in vocab and p.strip()]
    phs = [p for p in phs if p in PHONES]
    if not phs:
        n_empty += 1
        continue
    f0, f1 = int(np.floor(r.start * FPS)), min(T, int(np.ceil(r.end * FPS)))
    f1 = max(f1, f0 + 1)
    n = f1 - f0
    ids = torch.tensor([[vocab[p] for p in phs]])
    need = len(phs) + sum(phs[i] == phs[i - 1] for i in range(1, len(phs)))
    if n >= need:
        ali, _ = AF.forced_align(emis[None, f0:f1], ids, blank=BLANK)
        ali = ali[0].numpy()
        # start frame of each token = first frame where the token index advances
        # (CTC puts a blank between repeated tokens, so "non-blank and != previous" is exact)
        starts, prev = [], BLANK
        for t, a in enumerate(ali):
            if a != BLANK and a != prev:
                starts.append(t)
            prev = a
        if len(starts) != len(phs):
            starts = None
    else:
        starts = None
    if starts is None:
        n_fallback += 1
        starts = list(np.floor(np.linspace(0, n, len(phs) + 1)[:-1]).astype(int))
    starts[0] = 0
    bounds = starts + [n]
    for p, a, b in zip(phs, bounds[:-1], bounds[1:]):
        if b > a:
            labels[f0 + a:f0 + b] = PHONES.index(p)
        rows.append(dict(word_idx=wi, word=r.word, phone=p, start=(f0 + a) / FPS, end=(f0 + b) / FPS))

np.save(out / "phoneme.npy", labels)
pd.DataFrame(rows).to_csv(out / "phoneme_segments.tsv", sep="\t", index=False)
cnt = np.bincount(labels, minlength=len(PHONES))
print("words", len(words), "skipped", n_empty, "uniform-fallback", n_fallback)
print("silence fraction", cnt[0] / T)
print({p: int(c) for p, c in zip(PHONES, cnt)})

# sanity check: agreement between aligned labels and the recogniser's own framewise argmax
inv = {v: k for k, v in vocab.items()}
am = emis[:, [vocab[p] for p in PHONES[1:]]].argmax(1).numpy() + 1
sp = labels > 0
print("framewise agreement with recogniser argmax over non-blank phones (speech frames):",
      float((am[sp] == labels[sp]).mean()))

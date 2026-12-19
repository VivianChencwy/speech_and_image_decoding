"""Intelligibility of the HB02 test words.

For each test trial and condition (original audio, ceiling = true mel through the vocoder, decoded):
  open      Whisper large-v3-turbo transcription (English); correct if the target word is a token of it
  closed    50-alternative forced choice: for each of the 50 vocabulary words, the log-probability that
            Whisper transcribes the clip as exactly that word (variants " word", " Word", " Word." and
            end-of-text; log-sum-exp over variants); rank of the target (chance top-1 2 %, top-5 10 %)
  control   the same closed-set ranking scored against the word of another trial (shifted by 25)
The trial labelled "e" (not a vocabulary word) is excluded from word metrics.
Usage: python -m speechdec.hb02.evaluate <decode_dir> <cond1> [cond2 ...]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

D = Path(sys.argv[1]); CONDS = sys.argv[2:]
dev = "cuda"
NAME = "openai/whisper-large-v3-turbo"
proc = WhisperProcessor.from_pretrained(NAME)
model = WhisperForConditionalGeneration.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
tok = proc.tokenizer
z = np.load(D / "pred.npz", allow_pickle=True)
labels = [str(l) for l in z["labels"]]
vocab = sorted(set(l for l in labels) | set(pd.read_csv(D / "vocab.txt", header=None)[0]) if (D / "vocab.txt").exists() else set(labels))
vocab = [w for w in vocab if w != "e"]
prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
eot = tok.eos_token_id
seqs, owner = [], []
for wi, w in enumerate(vocab):
    for v in (f" {w}", f" {w.capitalize()}", f" {w.capitalize()}."):
        seqs.append(prefix + tok.encode(v, add_special_tokens=False) + [eot]); owner.append(wi)
L = max(len(s) for s in seqs)
ids = torch.full((len(seqs), L), eot, dtype=torch.long)
mask = torch.zeros(len(seqs), L)
for i, s in enumerate(seqs):
    ids[i, :len(s)] = torch.tensor(s); mask[i, len(prefix):len(s)] = 1           # score word tokens + eot
ids, mask, owner = ids.to(dev), mask.to(dev), torch.tensor(owner, device=dev)


def load16(path):
    w, sr = sf.read(path, dtype="float32")
    return torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy()


@torch.no_grad()
def closed_scores(audio):
    feat = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(dev, torch.float16)
    enc = model.model.encoder(feat).last_hidden_state
    out = []
    for i in range(0, len(ids), 75):
        b = ids[i:i + 75]
        logits = model(encoder_outputs=(enc.expand(len(b), -1, -1),), decoder_input_ids=b[:, :-1]).logits.float()
        lp = logits.log_softmax(-1).gather(2, b[:, 1:, None])[..., 0]
        out.append((lp * mask[i:i + 75, 1:]).sum(1))
    s = torch.cat(out)
    word = torch.full((len(vocab),), -1e9, device=dev)
    for wi in range(len(vocab)):
        word[wi] = torch.logsumexp(s[owner == wi], 0)
    return word.cpu().numpy()


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()


rows = []
for cond in CONDS:
    for k, lab in enumerate(labels):
        audio = load16(D / "wav" / cond / f"{k:02d}.wav")
        feat = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(dev, torch.float16)
        with torch.no_grad():
            gen = model.generate(feat, language="en", task="transcribe", max_new_tokens=20)
        hyp = norm(tok.decode(gen[0], skip_special_tokens=True))
        sc = closed_scores(audio)
        order = np.argsort(-sc)
        rank = lambda w: int(np.nonzero(np.array(vocab)[order] == w)[0][0]) if w in vocab else -1
        other = labels[(k + 25) % len(labels)]
        rows.append(dict(cond=cond, trial=k, word=lab, hyp=hyp, open_correct=int(lab in hyp.split()),
                         closed_pick=vocab[order[0]], closed_rank=rank(lab), control_rank=rank(other)))
    d = pd.DataFrame(rows); d = d[(d.cond == cond) & (d.word != "e")]
    print(cond, "n", len(d), "open %.3f" % d.open_correct.mean(), "closed top1 %.3f top5 %.3f" % ((d.closed_rank < 1).mean(), (d.closed_rank < 5).mean()),
          "| control top1 %.3f top5 %.3f" % ((d.control_rank < 1).mean(), (d.control_rank < 5).mean()), flush=True)
pd.DataFrame(rows).to_csv(D / f"asr_{'_'.join(CONDS)}.csv", index=False)

"""Resynthesise audio from decoded mel spectrograms and score intelligibility.

predicted 50-Hz log-mel -> linear x2 upsampling in time -> pseudo-inverse mel filterbank ->
Griffin-Lim (n_fft 400, hop 160) -> waveform. Scores: ESTOI against the original audio and
Whisper-small word error rate against the transcript. Conditions:
  ceiling_true   the TRUE mel through the identical pipeline (upper bound of the vocoder)
  ridge / nn     out-of-fold decoded mel of each subject
  null_meanmel   the time-averaged mel repeated (what a decoder with no information outputs)
Usage: python resynth.py <out_dir>
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import re

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from pystoi import stoi
from transformers import pipeline

from common import CACHE, RAW, RESULTS, SUBJECTS

out = RESULTS / "resynth"; out.mkdir(parents=True, exist_ok=True)
dev, SR = "cuda", 16000
fb = torchaudio.functional.melscale_fbanks(201, 0, 8000, 80, SR, norm=None, mel_scale="htk").to(dev)  # [201, 80]
fb_pinv = torch.linalg.pinv(fb.T)                                                                    # [201, 80]
gl = torchaudio.transforms.GriffinLim(n_fft=400, win_length=400, hop_length=160, power=2.0, n_iter=60).to(dev)


def vocode(logmel):
    m = torch.from_numpy(np.asarray(logmel, dtype=np.float32)).to(dev)            # [T, 80] @ 50 Hz
    m = torch.nn.functional.interpolate(m.T[None], scale_factor=2, mode="linear", align_corners=False)[0]
    spec = (fb_pinv @ (m.exp() - 1e-5).clamp(min=0)).clamp(min=1e-10)
    w = torch.cat([gl(spec[:, i:i + 3000]) for i in range(0, spec.shape[1], 3000)])   # 30-s pieces
    return (w / w.abs().max() * 0.9).cpu().numpy()


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()


ref_wav, _ = sf.read(CACHE / "targets" / "podcast_16k.wav", dtype="float32")
ref_txt = norm(" ".join(pd.read_csv(RAW / "stimuli" / "podcast_transcript.csv")["word"].astype(str)))
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0, chunk_length_s=30)


def score(name, wav, save=True):
    n = min(len(wav), len(ref_wav))
    e = np.mean([stoi(ref_wav[i:i + 30 * SR], wav[i:i + 30 * SR], SR, extended=True)
                 for i in range(0, n - 30 * SR + 1, 30 * SR)])
    hyp = norm(asr({"raw": wav[:n], "sampling_rate": SR}, generate_kwargs={"language": "en", "task": "transcribe"})["text"])
    row = dict(cond=name, estoi=float(e), wer=float(jiwer.wer(ref_txt, hyp)) if hyp else 1.0, n_hyp_words=len(hyp.split()))
    if save:
        sf.write(out / f"{name}_min05-06.wav", wav[5 * 60 * SR:6 * 60 * SR], SR)   # 1-minute listening sample
    print(row, flush=True)
    return row


mel = np.load(CACHE / "targets" / "mel.npy")
rows = [score("original_audio", ref_wav, save=True),
        score("ceiling_true", vocode(mel)),
        score("null_meanmel", vocode(np.repeat(mel.mean(0, keepdims=True), len(mel), 0)), save=False)]
for kind, d in [("ridge", RESULTS / "pred" / "ridge_main")] + [("nn", RESULTS / "pred" / f"nn_main_{x}") for x in "abc"]:
    for sub in SUBJECTS:
        f = d / f"{sub}_mel.npy"
        if f.exists():
            rows.append(dict(sub=sub, **score(f"{kind}_{sub}", vocode(np.load(f).astype(np.float32)))))
            pd.DataFrame(rows).to_csv(out / "resynth_scores.csv", index=False)

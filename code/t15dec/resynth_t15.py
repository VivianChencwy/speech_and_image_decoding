"""Resynthesise and score the T15 decoder's out-of-fold Podcast mel predictions with exactly the pipeline of
code/podcast/resynth.py (2x upsampling, pseudo-inverse mel filterbank, Griffin-Lim; ESTOI and Whisper-small
WER against the transcript). Usage: python resynth_t15.py <pred_tag>   (reads results/podcast/pred/t15_<tag>)
Writes results/podcast/resynth/resynth_t15.csv.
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

tag = sys.argv[1]
out = RESULTS / "resynth"; out.mkdir(parents=True, exist_ok=True)
dev, SR = "cuda", 16000
fb = torchaudio.functional.melscale_fbanks(201, 0, 8000, 80, SR, norm=None, mel_scale="htk").to(dev)
fb_pinv = torch.linalg.pinv(fb.T)
gl = torchaudio.transforms.GriffinLim(n_fft=400, win_length=400, hop_length=160, power=2.0, n_iter=60).to(dev)


def vocode(logmel):
    m = torch.from_numpy(np.asarray(logmel, dtype=np.float32)).to(dev)
    m = torch.nn.functional.interpolate(m.T[None], scale_factor=2, mode="linear", align_corners=False)[0]
    spec = (fb_pinv @ (m.exp() - 1e-5).clamp(min=0)).clamp(min=1e-10)
    w = torch.cat([gl(spec[:, i:i + 3000]) for i in range(0, spec.shape[1], 3000)])
    return (w / w.abs().max() * 0.9).cpu().numpy()


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", t.lower())).strip()


ref_wav, _ = sf.read(CACHE / "targets" / "podcast_16k.wav", dtype="float32")
ref_txt = norm(" ".join(pd.read_csv(RAW / "stimuli" / "podcast_transcript.csv")["word"].astype(str)))
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0, chunk_length_s=30)
rows = []
for sub in SUBJECTS:
    wav = vocode(np.load(RESULTS / "pred" / f"t15_{tag}" / f"{sub}_mel.npy").astype(np.float32))
    n = min(len(wav), len(ref_wav))
    e = np.mean([stoi(ref_wav[i:i + 30 * SR], wav[i:i + 30 * SR], SR, extended=True)
                 for i in range(0, n - 30 * SR + 1, 30 * SR)])
    hyp = norm(asr({"raw": wav[:n], "sampling_rate": SR}, generate_kwargs={"language": "en", "task": "transcribe"})["text"])
    rows.append(dict(cond=f"t15_{sub}", sub=sub, estoi=float(e), wer=float(jiwer.wer(ref_txt, hyp)) if hyp else 1.0,
                     n_hyp_words=len(hyp.split())))
    sf.write(out / f"t15_{sub}_min05-06.wav", wav[5 * 60 * SR:6 * 60 * SR], SR)
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "resynth_t15.csv", index=False)
print("RESYNTH_T15_DONE", flush=True)

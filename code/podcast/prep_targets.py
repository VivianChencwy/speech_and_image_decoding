"""Stimulus audio -> decoding targets at 50 Hz.

mel.npy       [T, 80]      log-mel spectrogram
wav2vec2.npy  [13, T, 768] facebook/wav2vec2-base hidden states (0 = CNN/embedding output)
hubert.npy    [13, T, 768] facebook/hubert-base-ls960
whisper.npy   [13, T, 768] openai/whisper-small encoder
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import numpy as np
import soundfile as sf
import torch
import torchaudio

from common import CACHE, DUR, FPS, RAW, T

SR = 16000
HOP = SR // FPS  # 320
out = CACHE / "targets"
out.mkdir(parents=True, exist_ok=True)
dev = "cuda"

wav, sr = sf.read(RAW / "stimuli" / "podcast.wav", dtype="float32", always_2d=True)
wav = torch.from_numpy(wav.mean(1))
wav = torchaudio.functional.resample(wav, sr, SR)
wav = wav[:DUR * SR]
wav = torch.nn.functional.pad(wav, (0, DUR * SR - len(wav)))
sf.write(out / "podcast_16k.wav", wav.numpy(), SR)
print("audio", sr, wav.shape, flush=True)

# ---- mel ----
if not (out / "mel.npy").exists():
    melf = torchaudio.transforms.MelSpectrogram(SR, n_fft=400, win_length=400, hop_length=HOP,
                                                n_mels=80, f_min=0, f_max=8000, center=True)
    mel = torch.log(melf(wav) + 1e-5).T[:T].numpy()
    np.save(out / "mel.npy", mel.astype(np.float32))
    print("mel", mel.shape, flush=True)


def chunked(fn, n_layers, dim, keep=20, margin=5):
    """Run fn(chunk_wave)->[L, frames, D] over overlapping windows, keep the centre part."""
    res = np.zeros((n_layers, T, dim), np.float16)
    for s in range(0, DUR, keep):
        a, b = max(0, s - margin), min(DUR, s + keep + margin)
        h = fn(wav[a * SR:b * SR])                      # frames start at time a
        lo, hi = (s - a) * FPS, (min(DUR, s + keep) - a) * FPS
        h = h[:, lo:hi]
        n = h.shape[1]
        res[:, s * FPS:s * FPS + n] = h.float().cpu().numpy()
        if n < hi - lo:                                  # conv front-end drops the last frame
            res[:, s * FPS + n:s * FPS + (hi - lo)] = h[:, -1:].float().cpu().numpy()
    return res


from transformers import AutoFeatureExtractor, AutoModel, WhisperFeatureExtractor, WhisperModel

for name, hf in [("wav2vec2", "facebook/wav2vec2-base"), ("hubert", "facebook/hubert-base-ls960")]:
    if (out / f"{name}.npy").exists():
        continue
    model = AutoModel.from_pretrained(hf).to(dev).eval()

    @torch.no_grad()
    def fn(w):
        w = (w - w.mean()) / (w.std() + 1e-7)            # both base models use utterance norm
        hs = model(w[None].to(dev), output_hidden_states=True).hidden_states
        return torch.cat(hs, 0)

    arr = chunked(fn, 13, 768)
    np.save(out / f"{name}.npy", arr)
    print(name, arr.shape, float(np.abs(arr).mean()), flush=True)
    del model

if not (out / "whisper.npy").exists():
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    enc = WhisperModel.from_pretrained("openai/whisper-small").encoder.to(dev).eval()

    @torch.no_grad()
    def fn(w):
        n = len(w) // HOP
        feats = fe(w.numpy(), sampling_rate=SR, return_tensors="pt").input_features.to(dev)
        hs = enc(feats, output_hidden_states=True).hidden_states
        return torch.cat(hs, 0)[:, :n]

    arr = chunked(fn, 13, 768)
    np.save(out / "whisper.npy", arr)
    print("whisper", arr.shape, float(np.abs(arr).mean()), flush=True)

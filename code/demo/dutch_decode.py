"""Audible speech-decoding demo on the Dutch sEEG word-production data (Verwoert et al. 2022).

Per participant:
  neural  high-gamma exactly as the official extractHG (detrend; 70-170 Hz band-pass; 100 / 150 Hz
          band-stop; Hilbert envelope; 50-ms window means), but with windows centred on the frame
          times of the vocoder (hop 256 @ 24 kHz = 93.75 Hz); stacked with +-4 frames of context taken
          every 5 frames, as the official stackFeatures (about +-213 ms)
  target  the 100-band log-mel spectrogram of the pretrained universal neural vocoder Vocos
          (charactr/vocos-mel-24khz), computed with the vocoder's own feature extractor
  decoder ridge regression and a 2-hidden-layer MLP; 10 contiguous folds (as the official
          KFold(shuffle=False)); the last 10 % of each training set selects the ridge penalty /
          early-stops the MLP
  vm      variance matching (decided before looking at test results): regression shrinks predictions
          towards the mean, so each band of the test prediction is rescaled around the validation-set
          prediction mean by SD(true) / SD(predicted), both measured on the validation 10 % of the
          training set; no test data is used
  us      unit selection (both variants fixed before seeing their test results), which replaces each test
          frame by a REAL mel frame from the same participant's training data, so the output keeps the
          sharp spectra of real speech instead of the regression's averaged spectra; test words never
          occur in training (every word is produced once), so they must be assembled from other words
            mlp_us     nearest training frame (Euclidean) to the variance-matched MLP prediction,
                       matched on 5-frame windows (+-2 frames, ~53 ms) and taking the centre frame
            neural_us  nearest training frame in standardised high-gamma feature space (cosine), its
                       mel taken directly; no regression at all (as in Herff et al. 2019)
  audio   decoded mel -> Vocos -> 24-kHz waveform. "ceiling" = the TRUE mel through the same vocoder.
Outputs: <out>/<sub>.npz (true / predicted mel, trial onsets and words), <out>/<sub>_*.wav (full
session, 24 kHz), <out>/metrics.csv (per fold spectral correlation).
Usage: python dutch_decode.py <bids_dir> <out_dir> [sub-01 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.fftpack
import scipy.signal
import soundfile as sf
import torch
import torchaudio
from pynwb import NWBHDF5IO
from torch import nn
from vocos import Vocos

BIDS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SUBS = sys.argv[3:] or [f"sub-{i:02d}" for i in range(1, 11)]
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"
SR, HOP, EEG_SR = 24000, 256, 1024
ORDER, STEP, NF = 4, 5, 10
torch.manual_seed(0)
vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()


def high_gamma(eeg, n_frames):
    eeg = scipy.signal.detrend(eeg, axis=0)
    for band, kind in [([70, 170], "bandpass"), ([98, 102], "bandstop"), ([148, 152], "bandstop")]:
        sos = scipy.signal.iirfilter(4, [b / (EEG_SR / 2) for b in band], btype=kind, output="sos")
        eeg = scipy.signal.sosfiltfilt(sos, eeg, axis=0)
    env = np.abs(scipy.signal.hilbert(eeg, scipy.fftpack.next_fast_len(len(eeg)), axis=0)[:len(eeg)])
    cs = np.concatenate([np.zeros((1, env.shape[1])), np.cumsum(env, 0)])
    t = np.arange(n_frames) * HOP / SR                       # vocoder frame centres (center=True)
    a = np.clip(np.round((t - 0.025) * EEG_SR).astype(int), 0, len(env) - 1)
    b = np.clip(np.round((t + 0.025) * EEG_SR).astype(int), a + 1, len(env))
    return (cs[b] - cs[a]) / (b - a)[:, None]


def stack(f):
    idx = np.clip(np.arange(len(f))[:, None] + np.arange(-ORDER, ORDER + 1) * STEP, 0, len(f) - 1)
    return f[idx].reshape(len(f), -1)


def pearson(p, y):
    p = p - p.mean(0); y = y - y.mean(0)
    return ((p * y).sum(0) / (p.norm(dim=0) * y.norm(dim=0) + 1e-8)).mean().item()


def ridge(xtr, ytr, xva, yva):
    g = (xtr.T @ xtr).double(); ev, evec = torch.linalg.eigh(g)
    vxy = evec.T @ (xtr.T @ ytr).double()
    best = None
    for al in [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]:
        w = (evec @ (vxy / (ev[:, None] + al))).float()
        r = pearson(xva @ w, yva)
        if best is None or r > best[0]:
            best = (r, w)
    return best[1]


def mlp(xtr, ytr, xva, yva, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(xtr.shape[1], 512), nn.GELU(), nn.Dropout(0.5),
                        nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.5), nn.Linear(512, ytr.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state, bad = -1, None, 0
    for ep in range(200):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            loss = nn.functional.mse_loss(net(xtr[j]), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            r = pearson(net(xva), yva)
        if r > best + 1e-4:
            best, state, bad = r, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(state); net.eval()
    return net


@torch.no_grad()
def vocode(mel):
    return vocos.decode(torch.as_tensor(mel, dtype=torch.float32, device=dev).T[None])[0].cpu().numpy()


rows = []
for sub in SUBS:
    with NWBHDF5IO(str(BIDS / sub / "ieeg" / f"{sub}_task-wordProduction_ieeg.nwb"), "r") as io:
        nwb = io.read()
        eeg = nwb.acquisition["iEEG"].data[:].astype(np.float64)
        audio = nwb.acquisition["Audio"].data[:].astype(np.float32)
        words = np.array(nwb.acquisition["Stimulus"].data[:], dtype=str)
    wav = torchaudio.functional.resample(torch.from_numpy(audio), 48000, SR)
    wav = wav / (wav.abs().quantile(0.999) * 2)               # robust peak normalisation to ~0.5
    with torch.no_grad():
        mel = vocos.feature_extractor(wav[None].to(dev))[0].T.cpu().numpy()   # [frames, 100]
    n = min(len(mel), int(len(eeg) / EEG_SR * SR / HOP))
    mel = mel[:n]
    X = stack(high_gamma(eeg, n)).astype(np.float32)
    # trials: first sample of each run of a non-empty word label
    on = np.nonzero((words != "") & (np.r_[True, words[1:] != words[:-1]]))[0]
    trials = pd.DataFrame(dict(word=words[on], onset_s=on / EEG_SR))
    Xt, Yt = torch.from_numpy(X).to(dev), torch.from_numpy(mel).to(dev)
    P = {m: torch.zeros_like(Yt) for m in ("ridge", "mlp", "ridge_vm", "mlp_vm", "mlp_us", "neural_us")}
    edges = np.linspace(0, n, NF + 1).astype(int)
    for k in range(NF):
        te = torch.arange(edges[k], edges[k + 1], device=dev)
        tr_all = torch.cat([torch.arange(0, edges[k], device=dev), torch.arange(edges[k + 1], n, device=dev)])
        nv = len(tr_all) // 10
        tr, va = tr_all[:-nv], tr_all[-nv:]
        mx, sx = Xt[tr].mean(0), Xt[tr].std(0) + 1e-6
        my, sy = Yt[tr].mean(0), Yt[tr].std(0) + 1e-6
        Xn, Yn = (Xt - mx) / sx, (Yt - my) / sy
        w = ridge(Xn[tr], Yn[tr], Xn[va], Yn[va])
        net = mlp(Xn[tr], Yn[tr], Xn[va], Yn[va], seed=k)
        with torch.no_grad():
            for m, f in (("ridge", lambda x: x @ w), ("mlp", net)):
                pv, pt = f(Xn[va]), f(Xn[te])
                P[m][te] = pt * sy + my
                c = pv.mean(0)
                P[m + "_vm"][te] = (c + (pt - c) * (Yn[va].std(0) / (pv.std(0) + 1e-6))) * sy + my
                if m == "mlp":
                    vm = c + (pt - c) * (Yn[va].std(0) / (pv.std(0) + 1e-6))
            # unit selection in mel space on +-2-frame windows (training frames only)
            win = lambda A: A[torch.clamp(torch.arange(len(A), device=dev)[:, None] + torch.arange(-2, 3, device=dev), 0, len(A) - 1)].flatten(1)
            pool = tr_all[(tr_all < edges[k] - 2) | (tr_all >= edges[k + 1] + 2)]   # windows must not touch the test block
            cb = win(Yn)[pool]
            pred_full = torch.zeros_like(Yn); pred_full[te] = vm
            q = win(pred_full)[te]
            idx = torch.cat([torch.cdist(q[i:i + 1024], cb).argmin(1) for i in range(0, len(q), 1024)])
            P["mlp_us"][te] = Yn[pool][idx] * sy + my
            # unit selection in neural feature space (cosine)
            A = nn.functional.normalize(Xn[tr_all], dim=1); B = nn.functional.normalize(Xn[te], dim=1)
            idx = torch.cat([(B[i:i + 1024] @ A.T).argmax(1) for i in range(0, len(B), 1024)])
            P["neural_us"][te] = Yn[tr_all][idx] * sy + my
        rows.append(dict(sub=sub, fold=k, n_channels=eeg.shape[1],
                         **{f"r_{m}": pearson(P[m][te], Yt[te]) for m in P}))
    np.savez_compressed(OUT / f"{sub}.npz", mel=mel.astype(np.float16), ridge=P["ridge"].cpu().numpy().astype(np.float16),
                        mlp=P["mlp"].cpu().numpy().astype(np.float16),
                        ridge_vm=P["ridge_vm"].cpu().numpy().astype(np.float16), mlp_vm=P["mlp_vm"].cpu().numpy().astype(np.float16),
                        mlp_us=P["mlp_us"].cpu().numpy().astype(np.float16), neural_us=P["neural_us"].cpu().numpy().astype(np.float16),
                        onset_s=trials.onset_s.values,
                        words=trials.word.values)
    sf.write(OUT / f"{sub}_original.wav", wav.numpy(), SR)
    sf.write(OUT / f"{sub}_ceiling.wav", vocode(mel), SR)
    for m in P:
        sf.write(OUT / f"{sub}_{m}.wav", vocode(P[m].cpu().numpy()), SR)
    d = pd.DataFrame(rows)
    print(sub, "channels", eeg.shape[1], "frames", n, "trials", len(trials),
          d[d["sub"] == sub][[f"r_{m}" for m in P]].mean().round(3).to_dict(), flush=True)
    d.to_csv(OUT / "metrics.csv", index=False)
print("DECODE_DONE")

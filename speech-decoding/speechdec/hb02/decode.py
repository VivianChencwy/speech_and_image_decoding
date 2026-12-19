"""English ECoG -> speech on HB02 (Chen et al. 2024, Flinker lab; Mendeley doi:10.17632/fp4bv9gtwk.2).

Data: 225-channel hybrid-density ECoG high-gamma at 125 Hz (128 non-empty channels), 16-kHz audio,
372 word-production trials (50 nouns x 6-8 repetitions across 5 tasks). Official split: the last 50
trials are the test set (configs/train_param_production.json, TestNum = 5 x 10).

Reconstruction (no word labels are used anywhere in this script):
  target   100-band log-mel of the universal vocoder Vocos (charactr/vocos-mel-24khz), computed on the
           audio resampled to 24 kHz, then linearly interpolated onto the 125-Hz ECoG frame grid
  window   target frames [onset - 256 ms, onset + 768 ms) (128 frames, as the official SeqLen / ahead_onset);
           the network sees ECoG with 256 ms extra on both sides
  models   ridge: frame-wise, ECoG stacked over +-200 ms (baseline)
           seq:   linear 128->256, 3 dilated residual conv blocks, 2-layer bidirectional GRU, linear ->100;
                  loss = L1 + L1 on first temporal differences (counters over-smoothing); AdamW; random
                  +-96 ms window jitter, channel dropout and noise as augmentation; 10 % of the training
                  trials for early stopping; ensemble of 5 seeds with different validation subsets
  audio    predicted mel -> interpolate to the vocoder frame rate -> Vocos -> 24 kHz.
           ceiling = true mel through the identical interpolation + vocoder.
Outputs <out>/pred.npz and <out>/wav/<cond>/<trial>.wav for the test trials.
Usage: python -m speechdec.hb02.decode <HB02.h5> <out_dir>
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch import nn
from vocos import Vocos

H5, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"
FS, SR, HOP = 125, 24000, 256
PRE, LEN, PAD = 32, 128, 32
NTEST, SEEDS = 50, 5

f = h5py.File(H5, "r")
ecog = f["ecog_alldataset"][:].astype(np.float32)
keep = ecog.std(0) > 1e-6
ecog = ecog[:, keep]
wave16 = torch.from_numpy(f["wave_re_alldataset"][:, 0].astype(np.float32))
labels = np.array([x.decode() for x in f["label_alldataset"][:]])
onsets = f["start_ind_re_valid_alldataset"][:]
T = len(ecog)
print("channels", keep.sum(), "frames", T, "trials", len(labels), flush=True)

vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
wav24 = torchaudio.functional.resample(wave16, 16000, SR)
wav24 = wav24 / (float(np.quantile(wav24.abs().numpy()[::4], 0.999)) * 2)
with torch.no_grad():
    mel_v = torch.cat([vocos.feature_extractor(wav24[i:i + SR * 60][None].to(dev))[0, :, :-1].T.cpu()
                       for i in range(0, len(wav24), SR * 60)]).numpy()          # [frames @ 93.75 Hz, 100]
tv = np.arange(len(mel_v)) * HOP / SR
te_ = np.arange(T) / FS
mel = np.stack([np.interp(te_, tv, mel_v[:, b]) for b in range(100)], 1).astype(np.float32)   # [T, 100] @ 125 Hz


def to_vocoder_rate(m):
    """[n, 100] @ 125 Hz -> [n', 100] @ 93.75 Hz"""
    n = int(len(m) / FS * SR / HOP)
    t = np.arange(n) * HOP / SR
    return np.stack([np.interp(t, np.arange(len(m)) / FS, m[:, b]) for b in range(m.shape[1])], 1)


@torch.no_grad()
def vocode(m):
    return vocos.decode(torch.as_tensor(to_vocoder_rate(m), dtype=torch.float32, device=dev).T[None])[0].cpu().numpy()


test_idx = np.arange(len(labels) - NTEST, len(labels))
train_idx = np.arange(len(labels) - NTEST)
X = torch.from_numpy(ecog).to(dev); Y = torch.from_numpy(mel).to(dev)
# standardise with statistics of the training trials' windows only
tr_frames = np.unique(np.concatenate([np.arange(o - PRE - PAD, o - PRE + LEN + PAD) for o in onsets[train_idx]]))
tr_frames = tr_frames[(tr_frames >= 0) & (tr_frames < T)]
mx, sx = X[tr_frames].mean(0), X[tr_frames].std(0) + 1e-6
my, sy = Y[tr_frames].mean(0), Y[tr_frames].std(0) + 1e-6
Xn, Yn = (X - mx) / sx, (Y - my) / sy


def windows(idx, shift=None):
    s = onsets[idx] - PRE + (shift if shift is not None else 0)
    xi = torch.as_tensor(s[:, None] - PAD + np.arange(LEN + 2 * PAD)[None], device=dev).clamp(0, T - 1)
    yi = torch.as_tensor(s[:, None] + np.arange(LEN)[None], device=dev).clamp(0, T - 1)
    return Xn[xi], Yn[yi]


# ---------------- ridge baseline (frame-wise, +-200 ms context) ----------------
CTX = np.arange(-25, 26, 5)


def stack_frames(frames):
    fi = torch.as_tensor(np.clip(frames[:, None] + CTX[None], 0, T - 1), device=dev)
    return Xn[fi].flatten(1)


def trial_frames(idx):
    return np.concatenate([onsets[i] - PRE + np.arange(LEN) for i in idx])


rng = np.random.default_rng(0)
val_r = rng.choice(train_idx, len(train_idx) // 10, replace=False)
fit_r = np.setdiff1d(train_idx, val_r)
A, B = stack_frames(trial_frames(fit_r)), Yn[torch.as_tensor(trial_frames(fit_r), device=dev)]
Av, Bv = stack_frames(trial_frames(val_r)), Yn[torch.as_tensor(trial_frames(val_r), device=dev)]
ev, evec = torch.linalg.eigh((A.T @ A).double()); vxy = evec.T @ (A.T @ B).double()
best = None
for al in [1e1, 1e2, 1e3, 1e4, 1e5]:
    w = (evec @ (vxy / (ev[:, None] + al))).float()
    err = (Av @ w - Bv).abs().mean().item()
    if best is None or err < best[0]:
        best = (err, al)
ridge_alpha = best[1]
# refit on all training trials with the penalty chosen on the validation split
A = stack_frames(trial_frames(train_idx)); B = Yn[torch.as_tensor(trial_frames(train_idx), device=dev)]
ev, evec = torch.linalg.eigh((A.T @ A).double()); vxy = evec.T @ (A.T @ B).double()
w_ridge = (evec @ (vxy / (ev[:, None] + ridge_alpha))).float()
del A, B, Av, Bv


class Block(nn.Module):
    def __init__(self, d, dil):
        super().__init__()
        self.c = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil); self.n = nn.BatchNorm1d(d); self.p = nn.Dropout(0.2)

    def forward(self, x):
        return x + self.p(nn.functional.gelu(self.n(self.c(x))))


class Seq(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.inp = nn.Linear(c, 256)
        self.blocks = nn.Sequential(Block(256, 1), Block(256, 2), Block(256, 4))
        self.gru = nn.GRU(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(256, 100)

    def forward(self, x):
        h = nn.functional.gelu(self.inp(x))
        h = self.blocks(h.transpose(1, 2)).transpose(1, 2)
        return self.out(self.gru(h)[0])[:, PAD:PAD + LEN]


def loss_fn(p, y):
    return (p - y).abs().mean() + (p.diff(dim=1) - y.diff(dim=1)).abs().mean()


def train_seq(seed):
    torch.manual_seed(seed); r = np.random.default_rng(seed)
    va = r.choice(train_idx, len(train_idx) // 10, replace=False); tr = np.setdiff1d(train_idx, va)
    net = Seq(Xn.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    xv, yv = windows(va)
    best_, state, bad = np.inf, None, 0
    for ep in range(600):
        net.train()
        perm = r.permutation(tr)
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            x, y = windows(b, shift=r.integers(-12, 13, len(b)))
            x = x * (torch.rand(x.shape[0], 1, x.shape[2], device=dev) > 0.1) + 0.1 * torch.randn_like(x)
            loss = loss_fn(net(x), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(xv), yv).item()
        if v < best_ - 1e-4:
            best_, state, bad = v, {k: x_.clone() for k, x_ in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 40:
                break
    net.load_state_dict(state); net.eval()
    print("seed", seed, "epochs", ep + 1, "val loss %.3f" % best_, flush=True)
    return net


xt, yt = windows(test_idx)
preds = []
for s in range(SEEDS):
    net = train_seq(s)
    with torch.no_grad():
        preds.append(net(xt))
P_seq = torch.stack(preds).mean(0)
P_ridge = (stack_frames(trial_frames(test_idx)) @ w_ridge).reshape(len(test_idx), LEN, 100)


def pearson_bins(p, y):
    p = p.reshape(-1, 100); y = y.reshape(-1, 100)
    p = p - p.mean(0); y = y - y.mean(0)
    return ((p * y).sum(0) / (p.norm(dim=0) * y.norm(dim=0) + 1e-8)).mean().item()


print("test spectral r: ridge %.3f  seq(single seed 0) %.3f  seq ensemble %.3f" % (
    pearson_bins(P_ridge, yt), pearson_bins(preds[0], yt), pearson_bins(P_seq, yt)), flush=True)

unstd = lambda p: (p * sy + my).cpu().numpy()
true_m, seq_m, ridge_m = unstd(yt), unstd(P_seq), unstd(P_ridge)
np.savez_compressed(OUT / "pred.npz", true=true_m, seq=seq_m, ridge=ridge_m, labels=labels[test_idx], trial=test_idx,
                    r_seq=pearson_bins(P_seq, yt), r_ridge=pearson_bins(P_ridge, yt))
for cond in ["original", "ceiling", "seq", "ridge"]:
    (OUT / "wav" / cond).mkdir(parents=True, exist_ok=True)
for k, i in enumerate(test_idx):
    a = int((onsets[i] - PRE) / FS * SR)
    sf.write(OUT / "wav" / "original" / f"{k:02d}.wav", wav24[a:a + int(LEN / FS * SR)].numpy(), SR)
    sf.write(OUT / "wav" / "ceiling" / f"{k:02d}.wav", vocode(true_m[k]), SR)
    sf.write(OUT / "wav" / "seq" / f"{k:02d}.wav", vocode(seq_m[k]), SR)
    sf.write(OUT / "wav" / "ridge" / f"{k:02d}.wav", vocode(ridge_m[k]), SR)
print("DECODE_DONE", flush=True)

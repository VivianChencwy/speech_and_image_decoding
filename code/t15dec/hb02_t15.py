"""T15 decoder (voiceformer.py) on HB02 ECoG (one subject, one recording -> one input embedding).

recon     frame-wise: for every 8-ms frame of a trial window [onset - 256 ms, onset + 768 ms) predict the
          100-band Vocos log-mel from 74 ECoG frames (592 ms; pooled x2 -> 37 transformer steps, T15: 30).
          Window placement is chosen on the validation trials of seed 0 between T15's causal window
          (the 592 ms before the frame) and a centred one. Huber loss on standardised mel, ensemble of
          5 seeds with different validation subsets (as the Conv+GRU model). Same data, split, vocoder and
          files as decode_hb02.py: writes <out>/pred.npz and <out>/wav/t15/<k>.wav for eval_hb02.py.
classify  which of the 50 words: the trial window (128 frames, pooled x4 -> 32 steps) -> 50 logits;
          cross-entropy; official split and the same word-stratified 5 folds as classify_hb02.py;
          ensemble of 5 seeds. Writes <out>/classify_t15.csv.
Training: T15 recipe (Adam 5e-4, batch up to 1024, augmentation); with few training trials an epoch is
only a few steps, so training runs up to 4000 steps with early stopping after 10 validations without
improvement, keeping the best-validation checkpoint. recon validates every epoch (~36 steps); classify
(one step per epoch) validates every 50 steps.
Usage: python hb02_t15.py <HB02.h5> <out_dir> recon|classify
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/t15dec")
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from voiceformer import BATCH, Voiceformer, augment, huber, make_optimizer

H5, OUT, PART = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"
FS, SR, HOP = 125, 24000, 256
PRE, LEN = 32, 128
NTEST, SEEDS = 50, 5
MAX_STEPS, PATIENCE = 4000, 10

f = h5py.File(H5, "r")
ecog = f["ecog_alldataset"][:].astype(np.float32)
ecog = ecog[:, ecog.std(0) > 1e-6]
labels = np.array([x.decode() for x in f["label_alldataset"][:]])
onsets = f["start_ind_re_valid_alldataset"][:]
T = len(ecog)
X = torch.from_numpy(ecog).to(dev)
n = len(labels)
print("channels", ecog.shape[1], "frames", T, "trials", n, flush=True)


def trial_frames(idx):
    return np.concatenate([onsets[i] - PRE + np.arange(LEN) for i in idx])


def stats(idx, pad=40):
    fr = np.unique(np.concatenate([np.arange(o - PRE - pad, o - PRE + LEN + pad) for o in onsets[idx]]))
    fr = fr[(fr >= 0) & (fr < T)]
    return fr


def fit_loop(model, step_fn, val_fn, n_train, batch, seed, min_eval_steps=1):
    """Train with the T15 optimiser; validate every epoch, but at most every `min_eval_steps` steps
    (classification has one step per epoch, so it validates every 50 steps); keep the best checkpoint."""
    torch.manual_seed(seed)
    opt = make_optimizer(model)
    best, state, bad, step, last_eval = np.inf, None, 0, 0, 0
    rng = np.random.default_rng(seed)
    while step < MAX_STEPS:
        model.train()
        perm = rng.permutation(n_train)
        for i in range(0, n_train, batch):
            loss = step_fn(perm[i:i + batch])
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step - last_eval < min_eval_steps and step < MAX_STEPS:
            continue
        last_eval = step
        model.eval()
        with torch.no_grad():
            v = val_fn()
        if v < best - 1e-4:
            best, state, bad = v, {k: x.clone() for k, x in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state); model.eval()
    return best, step


# ------------------------------------------------------------------ reconstruction
def recon():
    from vocos import Vocos
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
    wave16 = torch.from_numpy(f["wave_re_alldataset"][:, 0].astype(np.float32))
    wav24 = torchaudio.functional.resample(wave16, 16000, SR)
    wav24 = wav24 / (float(np.quantile(wav24.abs().numpy()[::4], 0.999)) * 2)
    with torch.no_grad():
        mel_v = torch.cat([vocos.feature_extractor(wav24[i:i + SR * 60][None].to(dev))[0, :, :-1].T.cpu()
                           for i in range(0, len(wav24), SR * 60)]).numpy()
    tv = np.arange(len(mel_v)) * HOP / SR
    mel = np.stack([np.interp(np.arange(T) / FS, tv, mel_v[:, b]) for b in range(100)], 1).astype(np.float32)

    def to_vocoder_rate(m):
        k = int(len(m) / FS * SR / HOP)
        t = np.arange(k) * HOP / SR
        return np.stack([np.interp(t, np.arange(len(m)) / FS, m[:, b]) for b in range(m.shape[1])], 1)

    @torch.no_grad()
    def vocode(m):
        return vocos.decode(torch.as_tensor(to_vocoder_rate(m), dtype=torch.float32, device=dev).T[None])[0].cpu().numpy()

    test_idx = np.arange(n - NTEST, n); train_idx = np.arange(n - NTEST)
    fr = stats(train_idx)
    Y = torch.from_numpy(mel).to(dev)
    mx, sx = X[fr].mean(0), X[fr].std(0) + 1e-6
    my, sy = Y[fr].mean(0), Y[fr].std(0) + 1e-6
    Xn, Yn = (X - mx) / sx, (Y - my) / sy
    W = 74

    def windows(frames, lag0):
        ii = torch.as_tensor(frames, device=dev)[:, None] + torch.arange(lag0, lag0 + W, device=dev)[None]
        return Xn[ii.clamp(0, T - 1)]

    def train_one(seed, lag0):
        r = np.random.default_rng(seed)
        va = r.choice(train_idx, len(train_idx) // 10, replace=False); tr = np.setdiff1d(train_idx, va)
        ftr, fva = trial_frames(tr), trial_frames(va)
        model = Voiceformer([Xn.shape[1]], 100, W, pool=2).to(dev)

        def step(b):
            fb = ftr[b]
            return huber(model(augment(windows(fb, lag0))), Yn[torch.as_tensor(fb, device=dev)])

        def val():
            p = torch.cat([model(windows(fva[i:i + 4096], lag0)) for i in range(0, len(fva), 4096)])
            return huber(p, Yn[torch.as_tensor(fva, device=dev)]).item()

        best, steps = fit_loop(model, step, val, len(ftr), BATCH, seed)
        print(f"seed {seed} lag0 {lag0} steps {steps} val huber {best:.4f}", flush=True)
        return model, best

    # window placement on seed 0's validation trials: causal (T15) vs centred
    cand = {}
    for lag0 in (-(W - 1), -(W // 2)):
        cand[lag0] = train_one(0, lag0)
    lag0 = min(cand, key=lambda k: cand[k][1])
    print("chosen window start (frames):", lag0, "=", lag0 * 8, "ms", flush=True)
    models = [cand[lag0][0]] + [train_one(s, lag0)[0] for s in range(1, SEEDS)]
    fte = trial_frames(test_idx)
    with torch.no_grad():
        P = torch.stack([torch.cat([m(windows(fte[i:i + 4096], lag0)) for i in range(0, len(fte), 4096)])
                         for m in models]).mean(0).reshape(NTEST, LEN, 100)
    yt = Yn[torch.as_tensor(fte, device=dev)].reshape(NTEST, LEN, 100)

    def pearson_bins(p, y):
        p = p.reshape(-1, 100); y = y.reshape(-1, 100)
        p = p - p.mean(0); y = y - y.mean(0)
        return ((p * y).sum(0) / (p.norm(dim=0) * y.norm(dim=0) + 1e-8)).mean().item()

    r = pearson_bins(P, yt)
    print("test spectral r (t15 ensemble) %.3f" % r, flush=True)
    true_m, t15_m = (yt * sy + my).cpu().numpy(), (P * sy + my).cpu().numpy()
    np.savez_compressed(OUT / "pred.npz", true=true_m, t15=t15_m, labels=labels[test_idx], trial=test_idx,
                        r_t15=r, window_start_ms=lag0 * 8)
    (OUT / "wav" / "t15").mkdir(parents=True, exist_ok=True)
    for k in range(NTEST):
        sf.write(OUT / "wav" / "t15" / f"{k:02d}.wav", vocode(t15_m[k]), SR)
    print("RECON_DONE", flush=True)


# ------------------------------------------------------------------ classification
def classify():
    ok = labels != "e"
    vocab = sorted(set(labels[ok])); w2i = {w: i for i, w in enumerate(vocab)}
    y_all = np.array([w2i.get(l, -1) for l in labels])

    def win(idx, mx, sx, shift=None):
        s = onsets[idx] - PRE + (0 if shift is None else shift)
        xi = torch.as_tensor(s[:, None] + np.arange(LEN)[None], device=dev).clamp(0, T - 1)
        return (X[xi] - mx) / sx

    def one_seed(tr, te, seed):
        r = np.random.default_rng(seed)
        va = r.choice(tr, max(1, len(tr) // 10), replace=False); fit = np.setdiff1d(tr, va)
        fr = stats(fit); mx, sx = X[fr].mean(0), X[fr].std(0) + 1e-6
        model = Voiceformer([X.shape[1]], 50, LEN, pool=4).to(dev)
        yv = torch.as_tensor(y_all[va], device=dev)

        def step(b):
            idx = fit[b]
            return F.cross_entropy(model(augment(win(idx, mx, sx))), torch.as_tensor(y_all[idx], device=dev))

        def val():
            return F.cross_entropy(model(win(va, mx, sx)), yv).item()

        fit_loop(model, step, val, len(fit), BATCH, seed, min_eval_steps=50)
        with torch.no_grad():
            return model(win(te, mx, sx)).softmax(1).cpu().numpy()

    rows = []
    rng = np.random.default_rng(0); fold_of = np.zeros(n, int)
    for w in set(labels):                                       # identical folds to classify_hb02.py
        ii = rng.permutation(np.nonzero(labels == w)[0]); fold_of[ii] = (np.arange(len(ii)) + rng.integers(5)) % 5
    splits = [("official", 0, np.arange(n - 50), np.arange(n - 50, n))] + \
             [("cv5", k, np.nonzero(fold_of != k)[0], np.nonzero(fold_of == k)[0]) for k in range(5)]
    for split, k, tr, te in splits:
        tr, te = tr[ok[tr]], te[ok[te]]
        s = np.mean([one_seed(tr, te, 10 * k + j) for j in range(SEEDS)], 0)
        order = np.argsort(-s, 1)
        for j, t in enumerate(te):
            rows.append(dict(split=split, fold=k, trial=t, word=labels[t], model="t15",
                             pred=vocab[order[j, 0]], rank=int(np.nonzero(order[j] == y_all[t])[0][0])))
        d = pd.DataFrame(rows); d = d[(d.split == split) & (d.fold == k)]
        print(split, k, "top1 %.3f top5 %.3f" % ((d['rank'] < 1).mean(), (d['rank'] < 5).mean()), flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "classify_t15.csv", index=False)
    for split, g in d.groupby("split"):
        print(split, "OVERALL n", len(g), "top1 %.3f top5 %.3f" % ((g['rank'] < 1).mean(), (g['rank'] < 5).mean()), flush=True)
    print("CLASSIFY_DONE", flush=True)


recon() if PART == "recon" else classify()

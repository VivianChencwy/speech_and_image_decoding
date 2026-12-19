"""Word-scale decoding-and-synthesis variants for HB02 (official split: last 50 trials are test).

Features: mean high-gamma in BINS time bins over [onset - 256 ms, onset + 768 ms) x 128 channels,
standardised with training statistics. BINS and the classifier penalty come from the nested
cross-validation on the official training trials (speechdec.hb02.classify_nested: 8 bins, penalty 100).
Target: the whole 128-frame window of the Vocos log-mel (standardised per band, flattened).
  trial_ridge    ridge regression from features to the whole-window mel (no word labels used); output is
                 a learned linear combination of training spectrograms, so it is word-shaped rather than
                 frame-wise averaged; penalty chosen on a validation split of the training trials
  word_template  linear word classifier (as speechdec.hb02.classify) -> softmax (temperature chosen on the
                 validation split) -> probability-weighted average of each word's mean training mel
  word_exemplar  the most probable word -> its training repetition whose features are most similar
                 (cosine) to the test trial -> that repetition's mel
word_template / word_exemplar use the word labels of the training trials: they decode the word first and
then synthesise it from the participant's own training recordings. Audible correctness is therefore
bounded by classification accuracy; they are not frame-wise reconstructions.
Writes <out>/wav/<variant>/<k>.wav for the test trials and <out>/word_level.npz.
Usage: python -m speechdec.hb02.word_level <HB02.h5> <out_dir>
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos

H5, OUT = sys.argv[1], Path(sys.argv[2])
dev = "cuda"
FS, SR, HOP, PRE, LEN = 125, 24000, 256, 32, 128
BINS, ALPHA_CLS = 8, 100.0
f = h5py.File(H5, "r")
ecog = f["ecog_alldataset"][:].astype(np.float32); ecog = ecog[:, ecog.std(0) > 1e-6]
labels = np.array([x.decode() for x in f["label_alldataset"][:]])
onsets = f["start_ind_re_valid_alldataset"][:]
T = len(ecog)
vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
wav24 = torchaudio.functional.resample(torch.from_numpy(f["wave_re_alldataset"][:, 0].astype(np.float32)), 16000, SR)
wav24 = wav24 / (float(np.quantile(wav24.abs().numpy()[::4], 0.999)) * 2)
with torch.no_grad():
    mel_v = torch.cat([vocos.feature_extractor(wav24[i:i + SR * 60][None].to(dev))[0, :, :-1].T.cpu()
                       for i in range(0, len(wav24), SR * 60)]).numpy()
tv = np.arange(len(mel_v)) * HOP / SR
mel = np.stack([np.interp(np.arange(T) / FS, tv, mel_v[:, b]) for b in range(100)], 1).astype(np.float32)

n = len(labels); test = np.arange(n - 50, n); train = np.arange(n - 50)
train = train[labels[train] != "e"]
X = torch.from_numpy(ecog).to(dev); M = torch.from_numpy(mel).to(dev)
fr = lambda idx: torch.as_tensor(onsets[idx][:, None] - PRE + np.arange(LEN)[None], device=dev).clamp(0, T - 1)
F_raw = lambda idx: X[fr(idx)].reshape(len(idx), BINS, LEN // BINS, -1).mean(2).flatten(1)
Ftr = F_raw(train); fm, fs = Ftr.mean(0), Ftr.std(0) + 1e-6
F = lambda idx: (F_raw(idx) - fm) / fs
Mtr = M[fr(train)]; mm, ms = Mtr.reshape(-1, 100).mean(0), Mtr.reshape(-1, 100).std(0) + 1e-6
Mw = lambda idx: ((M[fr(idx)] - mm) / ms).flatten(1)
vocab = sorted(set(labels[train])); w2i = {w: i for i, w in enumerate(vocab)}
ytr = np.array([w2i[l] for l in labels[train]])

rng = np.random.default_rng(0)
va = rng.choice(len(train), len(train) // 8, replace=False); fit = np.setdiff1d(np.arange(len(train)), va)


def ridge_fit(A, B, alphas, Aval=None, score=None):
    ev, evec = torch.linalg.eigh((A.T @ A).double()); vxy = evec.T @ (A.T @ B).double()
    ws = {a: (evec @ (vxy / (ev[:, None] + a))).float() for a in alphas}
    return ws


A_all, B_all, Y1 = F(train), Mw(train), torch.eye(len(vocab), device=dev)[torch.as_tensor(ytr, device=dev)]
alphas = [1e1, 1e2, 1e3, 1e4, 1e5]
# trial_ridge: choose alpha by validation reconstruction error
ws = ridge_fit(A_all[fit], B_all[fit] - B_all[fit].mean(0), alphas)
err = {a: ((A_all[va] @ w + B_all[fit].mean(0)) - B_all[va]).pow(2).mean().item() for a, w in ws.items()}
a_rec = min(err, key=err.get)
# classifier: choose alpha by validation accuracy, temperature by validation cross-entropy
wc = ridge_fit(A_all[fit], Y1[fit] - Y1[fit].mean(0), alphas)
acc = {a: ((A_all[va] @ w).argmax(1).cpu().numpy() == ytr[va]).mean() for a, w in wc.items()}
a_cls = ALPHA_CLS                      # from nested CV (inner folds of the official training set)
sv = A_all[va] @ wc[a_cls]
temps = [1, 3, 10, 30, 100, 300]
ce = {t: torch.nn.functional.cross_entropy(sv * t, torch.as_tensor(ytr[va], device=dev)).item() for t in temps}
temp = min(ce, key=ce.get)
print("alpha rec", a_rec, "alpha cls", a_cls, "val acc %.3f" % acc[a_cls], "temperature", temp, flush=True)

# refit on all training trials
w_rec = ridge_fit(A_all, B_all - B_all.mean(0), [a_rec])[a_rec]
w_cls = ridge_fit(A_all, Y1 - Y1.mean(0), [a_cls])[a_cls]
At = F(test)
rec = At @ w_rec + B_all.mean(0)
prob = (At @ w_cls * temp).softmax(1)
templates = torch.stack([B_all[torch.as_tensor(ytr == i, device=dev)].mean(0) for i in range(len(vocab))])
tmpl = prob @ templates
best_word = prob.argmax(1).cpu().numpy()
An = torch.nn.functional.normalize(A_all, dim=1); Bn = torch.nn.functional.normalize(At, dim=1)
exem = torch.zeros_like(rec)
for k in range(len(test)):
    cand = np.nonzero(ytr == best_word[k])[0]
    j = cand[(An[torch.as_tensor(cand, device=dev)] @ Bn[k]).argmax().item()]
    exem[k] = B_all[j]


def vocode(m_std):
    m = (m_std.reshape(LEN, 100) * ms + mm).cpu().numpy()
    nv = int(LEN / FS * SR / HOP); t = np.arange(nv) * HOP / SR
    mv = np.stack([np.interp(t, np.arange(LEN) / FS, m[:, b]) for b in range(100)], 1)
    with torch.no_grad():
        return vocos.decode(torch.as_tensor(mv, dtype=torch.float32, device=dev).T[None])[0].cpu().numpy()


out = {}
for name, P in (("trial_ridge", rec), ("word_template", tmpl), ("word_exemplar", exem)):
    (OUT / "wav" / name).mkdir(parents=True, exist_ok=True)
    for k in range(len(test)):
        sf.write(OUT / "wav" / name / f"{k:02d}.wav", vocode(P[k]), SR)
    Y = Mw(test).reshape(-1, 100); Pp = P.reshape(-1, 100)
    Yc, Pc = Y - Y.mean(0), Pp - Pp.mean(0)
    r = ((Yc * Pc).sum(0) / (Yc.norm(dim=0) * Pc.norm(dim=0) + 1e-8)).mean().item()
    out[name] = (P.reshape(len(test), LEN, 100) * ms + mm).cpu().numpy(); out["r_" + name] = r
    print(name, "test spectral r %.3f" % r, flush=True)
np.savez_compressed(OUT / "word_level.npz", **out, predicted_word=np.array(vocab)[best_word], labels=labels[test])
ok = labels[test] != "e"
print("classifier top-1 on official test: %.3f" % (np.array(vocab)[best_word][ok] == labels[test][ok]).mean())
print("WORD_LEVEL_DONE")

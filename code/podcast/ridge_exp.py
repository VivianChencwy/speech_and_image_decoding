"""Time-lagged ridge decoding of every target representation from ECoG high-gamma.

For each subject and CV fold the lagged neural design matrix is eigendecomposed once and
reused for all targets, so sweeping ~40 targets is cheap.

Metrics (all on the held-out test block):
  r            mean Pearson r over target dimensions
  top1/top10   3-s segment identification among the non-overlapping segments of the test block
  acc_*        phoneme read-out from the *predicted* representation (see probe())
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import CACHE, FPS, PHONES, RESULTS, SEG, SUBJECTS, T, folds, load_neural, load_target

dev = "cuda"
LAGS = list(range(-4, 31, 2))            # neural at t+lag predicts stimulus at t: -80..+600 ms
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]


def lagged(x):
    """x [T, C] (torch) -> [T, C*len(LAGS)], zero padded at the edges."""
    t, c = x.shape
    out = torch.zeros(t, c * len(LAGS), device=x.device, dtype=x.dtype)
    for i, l in enumerate(LAGS):
        if l >= 0:
            out[:t - l, i * c:(i + 1) * c] = x[l:]
        else:
            out[-l:, i * c:(i + 1) * c] = x[:t + l]
    return out


def zfit(a):
    m, s = a.mean(0, keepdim=True), a.std(0, keepdim=True)
    return m, torch.where(s < 1e-6, torch.ones_like(s), s)


def pearson(p, y):
    p = p - p.mean(0); y = y - y.mean(0)
    return (p * y).sum(0) / (p.norm(dim=0) * y.norm(dim=0) + 1e-8)


def _ranks(P, Y):
    P = P.flatten(1); Y = Y.flatten(1)
    P = P / (P.norm(dim=1, keepdim=True) + 1e-8); Y = Y / (Y.norm(dim=1, keepdim=True) + 1e-8)
    sim = P @ Y.T
    return (sim > sim.diag()[:, None]).sum(1)          # 0 = correct


def retrieval(p, y, seg=SEG):
    """p, y [Tte, D] standardised. Rank of the true 3-s segment among all candidate segments.

    The *_dm variant removes each segment's per-dimension mean from prediction and candidates
    first, so only structure faster than the segment length (not slowly varying context such
    as speaker, music or position in the story) can identify the segment.
    """
    n = len(p) // seg
    P = p[:n * seg].reshape(n, seg, -1); Y = y[:n * seg].reshape(n, seg, -1)
    out = dict(nseg=n)
    for suf, (a, b) in {"": (P, Y), "_dm": (P - P.mean(1, keepdim=True), Y - Y.mean(1, keepdim=True))}.items():
        rank = _ranks(a, b)
        out["top1" + suf] = (rank < 1).float().mean().item()
        out["top10" + suf] = (rank < 10).float().mean().item()
        out["medrank" + suf] = rank.float().median().item() + 1
    return out


class Ridge:
    """Multi-output ridge with shared eigendecomposition of X'X."""

    def __init__(self, x):
        g = (x.T @ x).double()
        self.s, self.v = torch.linalg.eigh(g)
        self.x = x

    def fit(self, y):
        self.vxy = self.v.T @ (self.x.T @ y).double()
        return self

    def weights(self, alpha):
        return (self.v @ (self.vxy / (self.s[:, None] + alpha))).float()


def best_ridge(R, y_tr, x_va, y_va, score):
    R.fit(y_tr)
    best = None
    for a in ALPHAS:
        w = R.weights(a)
        sc = score(x_va @ w, y_va)
        if best is None or sc > best[0]:
            best = (sc, a, w)
    return best[1], best[2]


def calibrate(scores_ref):
    """Per-class z-scoring of classifier scores, estimated on held-out (validation) scores.

    Ridge / least-squares predictions are shrunk towards the class prior, so a raw argmax
    collapses onto the most frequent class. Calibrating each class score and reporting
    balanced accuracy makes the read-out independent of class frequencies.
    """
    m, s = zfit(scores_ref)
    return lambda sc: (sc - m) / s


_MANNER = {"plosive": "B D G K P T", "fricative": "CH JH DH F HH S SH TH V Z ZH", "nasal": "M N NG",
           "approximant": "L R W Y"}          # everything else = vowel
MANNER = torch.tensor([0] + [next((i for i, v in enumerate(_MANNER.values()) if p in v.split()), 4)
                             for p in PHONES[1:]])


def bal_acc(scores, lab, manner=False):
    """Balanced accuracy on speech frames: 39-way phoneme (chance 1/39) or, with manner=True,
    the predicted phoneme mapped to 5 manner classes (plosive / fricative+affricate / nasal /
    approximant / vowel; chance 1/5)."""
    sp = lab > 0
    pred, true = scores[sp][:, 1:].argmax(1) + 1, lab[sp]
    if manner:
        m = MANNER.to(lab.device)
        pred, true = m[pred], m[true]
    hit = (pred == true).float()
    n = torch.zeros(len(PHONES), device=lab.device).index_add_(0, true, torch.ones_like(hit))
    h = torch.zeros(len(PHONES), device=lab.device).index_add_(0, true, hit)
    ok = n > 0
    return (h[ok] / n[ok]).mean().item()


def probe(f_tr, f_va, lab_tr, lab_va):
    """Least-squares linear phoneme classifier on features; alpha chosen on f_va."""
    m, s = zfit(f_tr)
    oh = torch.eye(len(PHONES), device=dev)
    R = Ridge((f_tr - m) / s)
    ym = oh[lab_tr].mean(0, keepdim=True)

    def score(p, l):
        return bal_acc(calibrate(p)(p), l)
    a, w = best_ridge(R, oh[lab_tr] - ym, (f_va - m) / s, lab_va, score)
    return lambda f: ((f - m) / s) @ w


def phoneme_metrics(p_te, p_va, y_tr, y_va, y_te, lab_tr, lab_va, lab_te, is_ph):
    """Phoneme read-out from predicted representations (all inputs standardised, on GPU).

    acc_true  probe trained on TRUE features, applied to predicted features
    acc_pred  probe trained on PREDICTED features (first half of the validation block)
    acc_ceil  the acc_true probe applied to the true test features
    Class scores are always calibrated on validation-block predictions, never on test data.
    """
    out = {}

    def put(key, scores):
        out[key] = bal_acc(scores, lab_te)
        out[key + "_m"] = bal_acc(scores, lab_te, manner=True)
    if is_ph:
        put("acc_true", calibrate(p_va)(p_te))
        out["acc_ceil"] = out["acc_ceil_m"] = 1.0
    else:
        f = probe(y_tr, y_va, lab_tr, lab_va)
        put("acc_true", calibrate(f(p_va))(f(p_te)))
        put("acc_ceil", calibrate(f(y_va))(f(y_te)))
    h = len(p_va) // 2
    f2 = probe(p_va[:h], p_va[h:], lab_va[:h], lab_va[h:])
    put("acc_pred", calibrate(f2(p_va[h:]))(f2(p_te)))
    return out


def pooled_retrieval(pred, y):
    """Segment identification among ALL 3-s segments of the recording (600 candidates),
    using the out-of-fold prediction of every frame. pred, y: [T, D] in original units."""
    m, s = zfit(y)
    return {k + "_pool": v for k, v in retrieval((pred - m) / s, (y - m) / s).items()}


def run(args):
    labels = torch.from_numpy(np.load(CACHE / "targets" / "phoneme.npy")).to(dev)
    rows, prows = [], []
    for sub in args.subs:
        x = torch.from_numpy(load_neural(sub)).to(dev)
        if args.elec != "all":
            reg = pd.read_csv(CACHE / "neural" / f"{sub}_regions.tsv", sep="\t")
            keep = torch.from_numpy((reg["auditory"].values == 1) == (args.elec == "aud")).to(dev)
            if keep.sum() == 0:
                print(sub, "no electrodes in subset", args.elec); continue
            x = x[:, keep]
        if args.null:
            x = torch.roll(x, T // 2, 0)                 # misalign brain and stimulus
        n_ch = x.shape[1]
        full = {}                                        # out-of-fold predictions, original units
        for k, (tr, va, te) in enumerate(folds()):
            if args.train_frac < 1:
                tr = tr[:int(len(tr) * args.train_frac)]
            t0 = time.time()
            mx, sx = zfit(x[tr])
            xl = lagged(((x - mx) / sx).clamp(-10, 10))
            x_tr, x_va, x_te = xl[tr], xl[va], xl[te]
            R = Ridge(x_tr)
            for name in args.targets:
                y = torch.from_numpy(load_target(name)).to(dev)
                my, sy = zfit(y[tr])
                y = (y - my) / sy
                a, w = best_ridge(R, y[tr], x_va, y[va], lambda p, yy: pearson(p, yy).mean().item())
                p_te, p_va = x_te @ w, x_va @ w
                row = dict(sub=sub, fold=k, target=name, n_ch=n_ch, n_train=len(tr), alpha=a,
                           r=pearson(p_te, y[te]).mean().item(), **retrieval(p_te, y[te]),
                           **phoneme_metrics(p_te, p_va, y[tr], y[va], y[te], labels[tr], labels[va],
                                             labels[te], name == "phoneme"))
                rows.append(row)
                full.setdefault(name, torch.zeros(T, y.shape[1], dtype=torch.float16))[te] = \
                    (p_te * sy + my).cpu().half()
                del y
            print(sub, "fold", k, f"{time.time() - t0:.0f}s",
                  " ".join(f"{r['target']}:r={r['r']:.3f},t10={r['top10']:.2f},acc={r['acc_true']:.3f}"
                           for r in rows[-len(args.targets):][:4]), flush=True)
            del R, xl, x_tr, x_va, x_te
            torch.cuda.empty_cache()
        for name, pred in full.items():
            y = torch.from_numpy(load_target(name)).to(dev)
            prows.append(dict(sub=sub, target=name, n_ch=n_ch, **pooled_retrieval(pred.to(dev).float(), y)))
            if args.save_pred and name in args.save_pred:
                d = RESULTS / "pred" / f"ridge_{args.tag}"; d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{sub}_{name.replace(':', '-')}.npy", pred.numpy())
        pd.DataFrame(rows).to_csv(RESULTS / f"ridge_{args.tag}.csv", index=False)
        pd.DataFrame(prows).to_csv(RESULTS / f"ridge_{args.tag}_pooled.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--subs", nargs="+", default=SUBJECTS)
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--elec", default="all", choices=["all", "aud", "nonaud"])
    ap.add_argument("--save_pred", nargs="*", default=None)
    args = ap.parse_args()
    if args.targets is None:
        args.targets = ["mel", "phoneme"] + [f"{m}:{l}" for m in ("wav2vec2", "hubert", "whisper") for l in range(13)]
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    run(args)

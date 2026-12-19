"""Non-linear decoder (dilated conv + BiGRU) for the same targets / folds / metrics as ridge_exp.

loss = mse   regression on standardised targets
loss = clip  segment-level contrastive loss (Defossez et al. 2023 style, cosine + temperature)
loss = ce    frame-wise cross-entropy (phoneme target only)
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CACHE, PHONES, RESULTS, SEG, SUBJECTS, T, folds, load_neural, load_target
from ridge_exp import bal_acc, calibrate, pearson, phoneme_metrics, pooled_retrieval, retrieval, zfit

dev = "cuda"
MARGIN = 32          # context frames on each side of a 3-s segment
HID = 256


class Block(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.c = nn.Conv1d(HID, HID, 3, padding=d, dilation=d)
        self.n = nn.BatchNorm1d(HID)
        self.p = nn.Dropout(p)

    def forward(self, x):
        return x + self.p(F.gelu(self.n(self.c(x))))


class Decoder(nn.Module):
    def __init__(self, n_ch, n_out, p=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Conv1d(n_ch, HID, 1))
        self.blocks = nn.Sequential(*[Block(d, p) for d in (1, 2, 4, 8, 16)])
        self.gru = nn.GRU(HID, HID // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(HID, n_out)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07)))

    def forward(self, x):                 # x [B, Tw, C] -> [B, Tw, D]
        h = self.blocks(self.inp(x.transpose(1, 2))).transpose(1, 2)
        h, _ = self.gru(h)
        return self.out(h)


def seg_starts(idx, offset=0):
    """Start frames of non-overlapping 3-s segments fully inside the contiguous runs of idx."""
    brk = np.nonzero(np.diff(idx) != 1)[0] + 1
    out = []
    for run in np.split(idx, brk):
        a, b = run[0] + offset, run[-1] + 1
        out += list(range(a, b - SEG + 1, SEG))
    return np.array(out)


def windows(x, starts):
    """Neural windows [B, SEG + 2*MARGIN, C] (zero padded outside the recording)."""
    ar = torch.arange(-MARGIN, SEG + MARGIN, device=x.device)
    ii = torch.as_tensor(starts, device=x.device)[:, None] + ar[None]
    ok = (ii >= 0) & (ii < len(x))
    return x[ii.clamp(0, len(x) - 1)] * ok[..., None]


def targets(y, starts):
    ar = torch.arange(SEG, device=y.device)
    return y[torch.as_tensor(starts, device=y.device)[:, None] + ar[None]]


def clip_loss(p, y, logit_scale):
    p = F.normalize(p.flatten(1), dim=1); y = F.normalize(y.flatten(1), dim=1)
    logits = logit_scale.exp().clamp(max=100) * p @ y.T
    lab = torch.arange(len(p), device=p.device)
    return F.cross_entropy(logits, lab)


def loss_fn(kind, model, p, y):
    if kind == "mse":
        return F.mse_loss(p, y)
    if kind == "clip":
        return clip_loss(p, y, model.logit_scale)
    return F.cross_entropy(p.flatten(0, 1), y.flatten(0, 1))


@torch.no_grad()
def predict(model, x, starts, bs=256):
    model.eval()
    return torch.cat([model(windows(x, starts[i:i + bs]))[:, MARGIN:MARGIN + SEG]
                      for i in range(0, len(starts), bs)])


def train_one(x, y, tr, va, kind, n_out, seed, max_epochs=300, bs=64, patience=8):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Decoder(x.shape[1], n_out).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    va_starts = seg_starts(va)
    best, best_state, bad = np.inf, None, 0
    for ep in range(max_epochs):
        model.train()
        st = seg_starts(tr, offset=np.random.randint(SEG))
        np.random.shuffle(st)
        for i in range(0, len(st) - bs // 2, bs):
            b = st[i:i + bs]
            loss = loss_fn(kind, model, model(windows(x, b))[:, MARGIN:MARGIN + SEG], targets(y, b))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep % 4 == 3:
            with torch.no_grad():
                pv = predict(model, x, va_starts)
                v = loss_fn(kind, model, pv, targets(y, va_starts)).item()
            if v < best - 1e-4:
                best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model, ep + 1


def run(args):
    labels = torch.from_numpy(np.load(CACHE / "targets" / "phoneme.npy")).to(dev)
    out_csv = RESULTS / f"nn_{args.tag}.csv"
    rows, prows = [], []
    ycache = {}
    for sub in args.subs:
        x0 = torch.from_numpy(load_neural(sub)).to(dev)
        if args.null:
            x0 = torch.roll(x0, T // 2, 0)
        full = {}
        for k, (tr, va, te) in enumerate(folds()):
            if args.train_frac < 1:
                tr = tr[:int(len(tr) * args.train_frac)]
            mx, sx = zfit(x0[tr])
            x = ((x0 - mx) / sx).clamp(-10, 10)
            te_starts, va_starts = seg_starts(te), seg_starts(va)
            ar = torch.arange(SEG, device=dev)
            te_fr = (torch.as_tensor(te_starts, device=dev)[:, None] + ar).flatten()
            va_fr = (torch.as_tensor(va_starts, device=dev)[:, None] + ar).flatten()
            for name in args.targets:
                is_ph = name == "phoneme"
                for kind in (["ce"] if is_ph else args.losses):
                    t0 = time.time()
                    if name not in ycache:
                        ycache[name] = torch.from_numpy(load_target(name)).to(dev)
                    y = ycache[name]
                    my, sy = zfit(y[tr])
                    ys = (y - my) / sy
                    model, n_ep = train_one(x, labels if is_ph else ys, tr, va, kind,
                                            len(PHONES) if is_ph else y.shape[1], seed=k)
                    p_te = predict(model, x, te_starts).flatten(0, 1)
                    p_va = predict(model, x, va_starts).flatten(0, 1)
                    if is_ph:      # log-posteriors act as class scores; calibrated like the ridge ones
                        p_te, p_va = p_te.log_softmax(-1), p_va.log_softmax(-1)
                    row = dict(sub=sub, fold=k, target=name, loss=kind, n_ch=x.shape[1], n_train=len(tr),
                               epochs=n_ep, r=pearson(p_te.exp() if is_ph else p_te, ys[te_fr]).mean().item(),
                               **retrieval(((p_te.exp() - my) / sy) if is_ph else p_te, ys[te_fr]),
                               **phoneme_metrics(p_te, p_va, ys[tr], ys[va_fr], ys[te_fr], labels[tr],
                                                 labels[va_fr], labels[te_fr], is_ph))
                    rows.append(row)
                    pred_orig = p_te.exp() if is_ph else p_te * sy + my
                    full.setdefault((name, kind), torch.zeros(T, y.shape[1], dtype=torch.float16))[te_fr.cpu()] = \
                        pred_orig.cpu().half()
                    print(sub, k, name, kind, f"ep={n_ep} r={row['r']:.3f} top1={row['top1']:.2f} "
                          f"top10={row['top10']:.2f} acc_true={row['acc_true']:.3f} "
                          f"acc_pred={row['acc_pred']:.3f} {time.time() - t0:.0f}s", flush=True)
        for (name, kind), pred in full.items():
            prows.append(dict(sub=sub, target=name, loss=kind,
                              **pooled_retrieval(pred.to(dev).float(), ycache[name])))
            if args.save_pred and name in args.save_pred and kind in ("mse", "ce"):
                d = RESULTS / "pred" / f"nn_{args.tag}"; d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{sub}_{name.replace(':', '-')}.npy", pred.numpy())
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        pd.DataFrame(prows).to_csv(RESULTS / f"nn_{args.tag}_pooled.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--subs", nargs="+", default=SUBJECTS)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--losses", nargs="+", default=["mse", "clip"])
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--save_pred", nargs="*", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    run(args)

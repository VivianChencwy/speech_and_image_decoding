"""T15 decoder (voiceformer.py) on Podcast ECoG, with the folds, targets and metrics of ridge_exp / nn_exp.

One model per fold x target x loss. The transformer is shared by the 9 subjects; each subject has its
own input embedding (T15: one per session) and every batch comes from one subject. The window is
30 frames (600 ms at 50 Hz, no pooling needed) of high-gamma from -80 to +520 ms around the target
frame: during listening the cortical response follows the sound.
Losses: huber (T15's regression loss), clip (segment-level contrastive loss of nn_exp, for comparison
with the contrastive Conv+GRU network), ce (phoneme target).
Usage: python podcast_t15.py --tag main --targets mel phoneme --losses huber clip
Split run (one fold per job, e.g. on several GPUs), then combine:
       python podcast_t15.py --tag a --targets mel phoneme --folds 0     (... one job per fold)
       python podcast_t15.py --tag a --merge
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/t15dec")

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import CACHE, PHONES, RESULTS, SEG, SUBJECTS, T, folds, load_neural, load_target
from ridge_exp import pearson, phoneme_metrics, pooled_retrieval, retrieval, zfit
from voiceformer import BATCH, EPOCHS, Voiceformer, augment, huber, make_optimizer

dev = "cuda"
LAG0, W = -4, 30
PARTS = RESULTS / "parts"  # per-fold outputs of split runs (--folds), combined with --merge
SEG_BATCH = 16             # 3-s segments per contrastive batch (16 x 150 windows)
PATIENCE = 3               # T15 uses 10; 3 keeps 55 trainings affordable (best checkpoint is kept either way)


def seg_starts(idx, offset=0):
    brk = np.nonzero(np.diff(idx) != 1)[0] + 1
    out = []
    for run in np.split(idx, brk):
        a, b = run[0] + offset, run[-1] + 1
        out += list(range(a, b - SEG + 1, SEG))
    return np.array(out, dtype=np.int64)


def windows(x, frames):
    """x [T, C] on GPU, frames LongTensor [N] -> [N, W, C], zero outside the recording."""
    ii = frames[:, None] + torch.arange(LAG0, LAG0 + W, device=dev)[None]
    ok = (ii >= 0) & (ii < len(x))
    return x[ii.clamp(0, len(x) - 1)] * ok[..., None]


def clip_loss(p, y, scale):
    p = F.normalize(p.flatten(1), dim=1); y = F.normalize(y.flatten(1), dim=1)
    logits = scale.exp().clamp(max=100) * p @ y.T
    return F.cross_entropy(logits, torch.arange(len(p), device=dev))


@torch.no_grad()
def predict(model, x, frames, s, bs=4096):
    model.eval()
    return torch.cat([model(windows(x, frames[i:i + bs]), s) for i in range(0, len(frames), bs)])


def frame_loss(kind, p, y):
    return F.cross_entropy(p, y) if kind == "ce" else huber(p, y)


def train(xs, y, tr, va, kind, n_out, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Voiceformer([x.shape[1] for x in xs], n_out, W).to(dev)
    opt = make_optimizer(model)
    tr_t = torch.as_tensor(tr, device=dev)
    va_t = torch.as_tensor(va[::2], device=dev)      # every 2nd validation frame for the loss
    va_seg = seg_starts(va)
    best, state, bad = np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        if kind == "clip":
            jobs = []
            for s in range(len(xs)):
                st = seg_starts(tr, offset=int(rng.integers(SEG)))
                rng.shuffle(st)
                jobs += [(s, st[i:i + SEG_BATCH]) for i in range(0, len(st) - SEG_BATCH // 2, SEG_BATCH)]
        else:
            jobs = []
            for s in range(len(xs)):
                perm = tr_t[torch.randperm(len(tr_t), device=dev)]
                jobs += [(s, perm[i:i + BATCH]) for i in range(0, len(perm), BATCH)]
        rng.shuffle(jobs)
        for s, b in jobs:
            if kind == "clip":
                fr = (torch.as_tensor(b, device=dev)[:, None] + torch.arange(SEG, device=dev)[None]).flatten()
                p = model(augment(windows(xs[s], fr)), s).view(len(b), SEG, -1)
                loss = clip_loss(p, y[fr].view(len(b), SEG, -1), model.logit_scale)
            else:
                loss = frame_loss(kind, model(augment(windows(xs[s], b)), s), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        # validation loss over all subjects
        with torch.no_grad():
            vl = []
            for s in range(len(xs)):
                if kind == "clip":
                    for i in range(0, len(va_seg), SEG_BATCH):
                        b = torch.as_tensor(va_seg[i:i + SEG_BATCH], device=dev)
                        fr = (b[:, None] + torch.arange(SEG, device=dev)[None]).flatten()
                        p = predict(model, xs[s], fr, s).view(len(b), SEG, -1)
                        vl.append(clip_loss(p, y[fr].view(len(b), SEG, -1), model.logit_scale).item())
                else:
                    vl.append(frame_loss(kind, predict(model, xs[s], va_t, s), y[va_t]).item())
            v = float(np.mean(vl))
        if v < best - 1e-4:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        print(f"  ep {ep + 1} val {v:.4f}", flush=True)
    model.load_state_dict(state)
    return model, ep + 1


def run(args):
    labels = torch.from_numpy(np.load(CACHE / "targets" / "phoneme.npy")).to(dev)
    x0s = [torch.from_numpy(load_neural(s)).to(dev) for s in SUBJECTS]
    if args.null:
        x0s = [torch.roll(x, T // 2, 0) for x in x0s]
    rows, prows, full, ycache = [], [], {}, {}
    out = RESULTS / f"t15_{args.tag}.csv"
    if args.folds is not None:                      # one part of a split run; merged later with --merge
        out = PARTS / f"t15_{args.tag}" / f"fold{'_'.join(map(str, args.folds))}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
    done_idx = []
    for k, (tr, va, te) in enumerate(folds()):
        if args.folds is not None and k not in args.folds:
            continue
        xs = []
        for x0 in x0s:
            mx, sx = zfit(x0[tr])
            xs.append(((x0 - mx) / sx).clamp(-10, 10))
        ar = torch.arange(SEG, device=dev)
        te_fr = (torch.as_tensor(seg_starts(te), device=dev)[:, None] + ar).flatten()
        va_fr = (torch.as_tensor(seg_starts(va), device=dev)[:, None] + ar).flatten()
        for name in args.targets:
            is_ph = name == "phoneme"
            if name not in ycache:
                ycache[name] = torch.from_numpy(load_target(name)).to(dev)
            y = ycache[name]
            my, sy = zfit(y[tr])
            ys = (y - my) / sy
            for kind in (["ce"] if is_ph else args.losses):
                t0 = time.time()
                model, n_ep = train(xs, labels if is_ph else ys, tr, va, kind,
                                    len(PHONES) if is_ph else y.shape[1], seed=k)
                for s, sub in enumerate(SUBJECTS):
                    p_te, p_va = predict(model, xs[s], te_fr, s), predict(model, xs[s], va_fr, s)
                    if is_ph:
                        p_te, p_va = p_te.log_softmax(-1), p_va.log_softmax(-1)
                    row = dict(sub=sub, fold=k, target=name, loss=kind, n_ch=xs[s].shape[1], n_train=len(tr),
                               epochs=n_ep, r=pearson(p_te.exp() if is_ph else p_te, ys[te_fr]).mean().item(),
                               **retrieval(((p_te.exp() - my) / sy) if is_ph else p_te, ys[te_fr]),
                               **phoneme_metrics(p_te, p_va, ys[tr], ys[va_fr], ys[te_fr], labels[tr],
                                                 labels[va_fr], labels[te_fr], is_ph))
                    rows.append(row)
                    pred = p_te.exp() if is_ph else p_te * sy + my
                    full.setdefault((sub, name, kind), torch.zeros(T, y.shape[1], dtype=torch.float16))[te_fr.cpu()] = \
                        pred.cpu().half()
                d = pd.DataFrame(rows)
                cur = d[(d.fold == k) & (d.target == name) & (d.loss == kind)]
                print(f"fold {k} {name} {kind} ep={n_ep} r={cur.r.mean():.3f} top10={cur.top10.mean():.3f} "
                      f"acc_true={cur.acc_true.mean():.3f} acc_pred={cur.acc_pred.mean():.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
                d.to_csv(out, index=False)
                del model; torch.cuda.empty_cache()
        done_idx.append(te_fr.cpu())
    if args.folds is not None:                      # save this part's test predictions for --merge
        idx = torch.cat(done_idx)
        pdir = out.with_suffix("")
        pdir.mkdir(parents=True, exist_ok=True)
        for (sub, name, kind), pred in full.items():
            np.savez(pdir / f"{sub}__{name.replace(':', '-')}__{kind}.npz", idx=idx.numpy().astype(np.int32),
                     pred=pred[idx].numpy())
        (pdir / "DONE").touch()
        print("PODCAST_T15_PART_DONE", flush=True)
        return
    finish(args.tag, full, ycache, prows, args.null)


def finish(tag, full, ycache, prows, null=False):
    for (sub, name, kind), pred in full.items():
        prows.append(dict(sub=sub, target=name, loss=kind, **pooled_retrieval(pred.to(dev).float(), ycache[name])))
        if name == "mel" and kind == "huber" and not null:
            dd = RESULTS / "pred" / f"t15_{tag}"; dd.mkdir(parents=True, exist_ok=True)
            np.save(dd / f"{sub}_mel.npy", pred.numpy())
    pd.DataFrame(prows).to_csv(RESULTS / f"t15_{tag}_pooled.csv", index=False)
    print("PODCAST_T15_DONE", flush=True)


def merge(args):
    """Combine the parts of a split run (--folds) into t15_<tag>.csv / _pooled.csv, as a single run writes them."""
    pdir = PARTS / f"t15_{args.tag}"
    parts = sorted(p for p in pdir.iterdir() if p.is_dir() and (p / "DONE").exists())
    covered = sorted(int(k) for p in parts for k in p.name[4:].split("_"))
    assert covered == list(range(len(list(folds())))), f"folds covered: {covered}"
    pd.concat([pd.read_csv(p.with_suffix(".csv")) for p in parts]).sort_values(["fold"], kind="stable") \
        .to_csv(RESULTS / f"t15_{args.tag}.csv", index=False)
    full, ycache = {}, {}
    for p in parts:
        for f in sorted(p.glob("*.npz")):
            sub, name, kind = f.stem.split("__"); name = name.replace("-", ":")
            z = np.load(f)
            if name not in ycache:
                ycache[name] = torch.from_numpy(load_target(name)).to(dev)
            full.setdefault((sub, name, kind), torch.zeros(T, z["pred"].shape[1], dtype=torch.float16))[
                torch.from_numpy(z["idx"].astype(np.int64))] = torch.from_numpy(z["pred"])
    finish(args.tag, full, ycache, [], args.null)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--losses", nargs="+", default=["huber", "clip"])
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--folds", nargs="+", type=int, help="run only these folds (one part of a split run)")
    ap.add_argument("--merge", action="store_true", help="combine the parts written with --folds")
    args = ap.parse_args()
    merge(args) if args.merge else run(args)

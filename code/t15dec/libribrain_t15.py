"""T15 decoder (voiceformer.py) as the LibriBrain phoneme classifier, in place of the official CNN.

Data, groups, splits, model selection and scores are those of code/libribrain/train_avg.py:
averaged groups of k same-phoneme 0.5-s MEG windows (306 channels x 125 samples at 250 Hz),
39 classes, best checkpoint by validation loss, test on complete groups, plus the same model
applied to single (k = 1) test windows.
Decoder: window pooled x4 -> 31 transformer steps (T15: 30), one input embedding (one subject),
50 % dropout, 39-way output; cross-entropy; T15 optimiser, batch 1024; up to 4000 steps with validation
every 100 steps and early stopping after 10 validations without improvement (at k = 100 an epoch is only
~16 steps, so per-epoch patience stopped training before the model left the class-prior phase);
best-validation checkpoint.
--aug on|off: T15's augmentation (noise sd 1.2) is scaled for single-trial data, while averaging k
windows shrinks the noise by sqrt(k); run_libribrain_t15.sh picks on/off from seed 0's validation loss.
Usage: python libribrain_t15.py <groups_dir> <k> <seed> <out_json> --aug on|off [--shuffle_labels]
"""
import json
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/t15dec")

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics import Accuracy, F1Score

from voiceformer import BATCH, Voiceformer, augment, make_optimizer

gdir, K, SEED, out_json = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
AUG = sys.argv[sys.argv.index("--aug") + 1] == "on"
SHUFFLE = "--shuffle_labels" in sys.argv
MAX_STEPS, PATIENCE, EVAL_EVERY = 4000, 10, 100   # validate every 100 steps; stop after 10 without improvement
dev = "cuda"
torch.manual_seed(SEED); np.random.seed(SEED)


def to_gpu(path):
    m = np.load(path, mmap_mode="r")
    out = torch.empty(m.shape, dtype=torch.float16, device=dev)
    for i in range(0, len(m), 10000):
        out[i:i + 10000] = torch.from_numpy(np.ascontiguousarray(m[i:i + 10000])).to(dev)
    return out


def load(part):
    x = to_gpu(f"{gdir}/{part}_k{K}_x.npy")
    y = torch.from_numpy(np.load(f"{gdir}/{part}_k{K}_y.npy")).to(dev)
    c = torch.from_numpy(np.load(f"{gdir}/{part}_k{K}_complete.npy")).to(dev).bool()
    return x, y, c


xtr, ytr, _ = load("train")
if SHUFFLE:
    ytr = ytr[torch.randperm(len(ytr), device=dev)]
xva, yva, cva = load("val")
xte, yte, cte = load("test")
model = Voiceformer([306], 39, 125, pool=4).to(dev)
opt = make_optimizer(model)


def inp(x):                                   # [B, 306, 125] fp16 -> [B, 125, 306] fp32
    return x.float().transpose(1, 2)


@torch.no_grad()
def logits(x):
    model.eval()
    return torch.cat([model(inp(x[i:i + 2048])) for i in range(0, len(x), 2048)])


def scores(lg, y):
    f1 = F1Score(task="multiclass", num_classes=39, average="macro").to(dev)
    ba = Accuracy(task="multiclass", num_classes=39, average="macro").to(dev)
    ac = Accuracy(task="multiclass", num_classes=39, average="micro").to(dev)
    p = lg.argmax(1)
    return dict(n=len(y), f1_macro=f1(p, y).item(), bal_acc=ba(p, y).item(), acc=ac(p, y).item())


best, state, hist, bad, step, ep, done = np.inf, None, [], 0, 0, 0, False
while step < MAX_STEPS and not done:
    model.train(); ep += 1
    perm = torch.randperm(len(xtr), device=dev)
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        x = inp(xtr[b])
        loss = F.cross_entropy(model(augment(x) if AUG else x), ytr[b])
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % EVAL_EVERY == 0 or step >= MAX_STEPS:
            lv = logits(xva[cva])
            vl = F.cross_entropy(lv, yva[cva]).item()
            hist.append(dict(epoch=ep, step=step, val_loss=vl, **{f"val_{k}": v for k, v in scores(lv, yva[cva]).items()}))
            if vl < best - 1e-4:
                best, state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
            model.train()
            if bad >= PATIENCE or step >= MAX_STEPS:
                done = True
                break
model.load_state_dict(state)

g = torch.Generator(device="cpu").manual_seed(1000 + SEED)
res = dict(decoder="t15", k=K, seed=SEED, aug=AUG, shuffled_labels=SHUFFLE, n_train=len(ytr), steps=step,
           best_epoch=int(np.argmin([h["val_loss"] for h in hist]) + 1), best_val_loss=best,
           val=scores(logits(xva[cva]), yva[cva]), test=scores(logits(xte[cte]), yte[cte]),
           test_with_remainder=scores(logits(xte), yte),
           test_random=scores(torch.randn(int(cte.sum()), 39, generator=g).to(dev), yte[cte]), history=hist)
del xtr
x1 = to_gpu(f"{gdir}/test_k1_x.npy")
res["test_single_sample"] = scores(logits(x1), torch.from_numpy(np.load(f"{gdir}/test_k1_y.npy")).to(dev))
json.dump(res, open(out_json, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "history"}), flush=True)

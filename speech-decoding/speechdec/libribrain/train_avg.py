"""Train / evaluate the official LibriBrain phoneme model on averaged inputs.

Model, optimiser and schedule follow libribrain-experiments configs/phoneme/input-avg/base-config.yaml:
conv(306->128,k7) -> resnet[elu,conv k3,elu,conv k1] -> elu -> conv(k50,s25) -> elu -> conv(k7) -> elu
-> conv(128->512,k4) -> relu -> dropout .5 -> conv(512->39,k1); Adam lr 2.5e-4, batch 256, 30 epochs,
checkpoint with the lowest validation loss evaluated on test. Validation / test use complete groups
(drop_remaining=True, as in the official experiments); test is also scored with the incomplete remainder
groups added (competition-style holdout construction).
--weighted adds inverse-frequency class weights to the cross-entropy (as in the competition paper).
--shuffle_labels permutes the training labels (null control: test scores must fall to chance).

Usage: python -m speechdec.libribrain.train_avg <groups_dir> <k> <seed> <out_json> [--weighted]
"""
import json
import sys

import numpy as np
import torch
from torch import nn
from torchmetrics import Accuracy, F1Score

gdir, K, SEED, out_json = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
WEIGHTED = "--weighted" in sys.argv
SHUFFLE = "--shuffle_labels" in sys.argv
dev = "cuda"
torch.manual_seed(SEED); np.random.seed(SEED)


def to_gpu(path):
    """memmap -> GPU in 1-GB pieces (the job has 16 GB of host RAM)."""
    m = np.load(path, mmap_mode="r")
    out = torch.empty(m.shape, dtype=torch.float16, device=dev)
    for i in range(0, len(m), 10000):
        out[i:i + 10000] = torch.from_numpy(np.ascontiguousarray(m[i:i + 10000])).to(dev)
    return out


def load(part):
    x = to_gpu(f"{gdir}/{part}_k{K}_x.npy")                                                  # fp16 on GPU
    y = torch.from_numpy(np.load(f"{gdir}/{part}_k{K}_y.npy")).to(dev)
    c = torch.from_numpy(np.load(f"{gdir}/{part}_k{K}_complete.npy")).to(dev).bool()
    return x, y, c


xtr, ytr, _ = load("train")
if SHUFFLE:
    ytr = ytr[torch.randperm(len(ytr), device=dev)]
xva, yva, cva = load("val")
xte, yte, cte = load("test")


class Res(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.Sequential(nn.ELU(), nn.Conv1d(128, 128, 3, padding="same"), nn.ELU(), nn.Conv1d(128, 128, 1, padding="same"))

    def forward(self, x):
        return x + self.b(x)


model = nn.Sequential(nn.Conv1d(306, 128, 7, padding="same"), Res(), nn.ELU(), nn.Conv1d(128, 128, 50, stride=25), nn.ELU(),
                      nn.Conv1d(128, 128, 7, padding="same"), nn.ELU(), nn.Conv1d(128, 512, 4), nn.ReLU(), nn.Dropout(0.5),
                      nn.Conv1d(512, 39, 1), nn.Flatten()).to(dev)
cnt = torch.bincount(ytr, minlength=39).float()
weight = (cnt.sum() / (39 * cnt.clamp(min=1))) if WEIGHTED else None
lossf = nn.CrossEntropyLoss(weight=weight)
opt = torch.optim.Adam(model.parameters(), lr=2.5e-4)


@torch.no_grad()
def logits(x):
    model.eval()
    return torch.cat([model(x[i:i + 1024].float()) for i in range(0, len(x), 1024)])


def scores(lg, y):
    f1 = F1Score(task="multiclass", num_classes=39, average="macro").to(dev)
    ba = Accuracy(task="multiclass", num_classes=39, average="macro").to(dev)
    ac = Accuracy(task="multiclass", num_classes=39, average="micro").to(dev)
    p = lg.argmax(1)
    return dict(n=len(y), f1_macro=f1(p, y).item(), bal_acc=ba(p, y).item(), acc=ac(p, y).item())


best, state, hist = np.inf, None, []
for ep in range(30):
    model.train()
    perm = torch.randperm(len(xtr), device=dev)
    for i in range(0, len(perm), 256):
        b = perm[i:i + 256]
        loss = lossf(model(xtr[b].float()), ytr[b])
        opt.zero_grad(); loss.backward(); opt.step()
    lv = logits(xva[cva])
    vl = nn.functional.cross_entropy(lv, yva[cva]).item()     # model selection on unweighted val loss
    hist.append(dict(epoch=ep + 1, val_loss=vl, **{f"val_{k}": v for k, v in scores(lv, yva[cva]).items()}))
    if vl < best:
        best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(state)

g = torch.Generator(device="cpu").manual_seed(1000 + SEED)
res = dict(k=K, seed=SEED, weighted=WEIGHTED, shuffled_labels=SHUFFLE, n_train=len(ytr), best_epoch=int(np.argmin([h["val_loss"] for h in hist]) + 1),
           val=scores(logits(xva[cva]), yva[cva]), test=scores(logits(xte[cte]), yte[cte]),
           test_with_remainder=scores(logits(xte), yte),
           test_random=scores(torch.randn(int(cte.sum()), 39, generator=g).to(dev), yte[cte]),
           history=hist)
# single-sample evaluation of the same model (trained on averages) for reference
del xtr
x1 = to_gpu(f"{gdir}/test_k1_x.npy")
res["test_single_sample"] = scores(logits(x1), torch.from_numpy(np.load(f"{gdir}/test_k1_y.npy")).to(dev))
json.dump(res, open(out_json, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "history"}), flush=True)

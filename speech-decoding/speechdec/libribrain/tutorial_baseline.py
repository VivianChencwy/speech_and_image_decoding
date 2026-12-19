"""LibriBrain competition tutorial model (a first attempt; NOT the paper's reference model, see train_avg.py).

Follows docs/LibriBrain_Competition_Phoneme_Classification.ipynb of the pnpl repository:
same data (train = Sherlock1 sessions 1-9, official validation / test partitions, 0-0.5 s
after phoneme onset), same model, optimiser (Adam 5e-4), batch size 16, 15 epochs, seed 42,
training on 100-sample averages. Added here: evaluation on validation AND test, each with
single samples and with 100-sample averages (the competition metric).
Usage: python -m speechdec.libribrain.tutorial_baseline <data_dir> <out_json>
"""
import json
import sys

import lightning as L
import torch
from pnpl.datasets import GroupedDataset, LibriBrainPhoneme
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics import F1Score

data_path, out_json = sys.argv[1], sys.argv[2]
kw = dict(data_path=data_path, tmin=0.0, tmax=0.5)
train = LibriBrainPhoneme(include_run_keys=[("0", str(i), "Sherlock1", "1") for i in range(1, 10)], **kw)
val = LibriBrainPhoneme(partition="validation", **kw)
test = LibriBrainPhoneme(partition="test", **kw)
avg_train = GroupedDataset(train, grouped_samples=100)
print("train", len(train), "avg_train", len(avg_train), "val", len(val), "test", len(test), flush=True)


class PhonemeClassificationModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Conv1d(306, 128, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16000, 39))
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.criterion(self(x), y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("val_loss", self.criterion(self(x), y))

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=0.0005)


L.seed_everything(42)
model = PhonemeClassificationModel()
trainer = L.Trainer(devices=1, max_epochs=15, enable_checkpointing=False, logger=False, enable_progress_bar=False)
trainer.fit(model, DataLoader(avg_train, batch_size=16, shuffle=True, num_workers=0),
            DataLoader(val, batch_size=16, shuffle=False, num_workers=0))


@torch.no_grad()
def f1(ds):
    model.eval().cuda()
    f = F1Score(task="multiclass", average="macro", num_classes=39).cuda()
    P, Y = [], []
    for x, y in DataLoader(ds, batch_size=256, shuffle=False, num_workers=0):
        P.append(model(x.cuda()).argmax(1)); Y.append(y.cuda())
    P, Y = torch.cat(P), torch.cat(Y)
    return dict(n=len(Y), f1_macro=f(P, Y).item(), f1_random=f(torch.randint(0, 39, Y.shape, device="cuda"), Y).item(),
                acc=(P == Y).float().mean().item())


res = {"val_single": f1(val), "test_single": f1(test),
       "val_avg100": f1(GroupedDataset(val, grouped_samples=100)),
       "test_avg100": f1(GroupedDataset(test, grouped_samples=100))}
print(json.dumps(res, indent=1))
json.dump(res, open(out_json, "w"), indent=1)

"""Image identification from fMRI (report: Table 1 and section 4.1). Subject 1 only.

Same seed-42 split, ROI groups and frozen fMRI transforms (training-only standardization + 256-component
randomized PCA) as the DSP experiment, read from dsp_reconstruction/fit/*_transform.joblib, so run
`python dsp_reconstruction/experiment.py fit` first (run.py does).

Target: the 512-d global-average-pooled features of an ImageNet-pretrained ResNet-18 (torchvision
IMAGENET1K_V1; RGB image resized to 224 x 224, ImageNet normalization), z-scored with training statistics.
Decoder: ridge regression from the 256 PCA scores, alpha from the DSP grid chosen by validation MSE (ties to the
larger alpha). Identification: cosine similarity between each predicted vector and the true vectors of the
1,000 held-out images; top-1 = the correct image ranks first. Higher (matched) = per-image mean over the three
vertex-matched subsets. Intervals: 2,000 paired stimulus bootstrap draws.

Usage: python retrieval/run.py           -> retrieval/results/{top1.csv, paired.csv}
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from roi import read_roi  # noqa: E402

P = json.loads((ROOT / "dsp_reconstruction/protocol.json").read_text())
M = json.loads((ROOT / "data/processed/split_manifest.json").read_text())
FIT = ROOT / "dsp_reconstruction/fit"
SUBJECT = ROOT / "data/raw" / P["subject"]
GROUPS = ["early", "higher_matched_seed42", "higher_matched_seed43", "higher_matched_seed44"]
OUT = Path(__file__).resolve().parent / "results"
FEATURES = ROOT / "data/processed" / f"resnet18_{P['subject']}.npy"


def resnet_features():
    """512-d ResNet-18 features of every training-release image, cached in data/processed/."""
    if FEATURES.exists():
        return np.load(FEATURES)
    import torch
    import torchvision
    from PIL import Image
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    net = torchvision.models.resnet18(weights=weights).eval()
    net.fc = torch.nn.Identity()
    prep = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224), antialias=True),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    paths = [ROOT / s["image"] for s in M["samples"]]
    feats = []
    with torch.inference_mode():
        for i in range(0, len(paths), 64):
            batch = torch.stack([prep(Image.open(p).convert("RGB")) for p in paths[i:i + 64]])
            feats.append(net(batch).numpy())
    feats = np.concatenate(feats).astype(np.float32)
    assert feats.shape == (len(paths), 512)
    np.save(FEATURES, feats)
    return feats


def scores(group, rows):
    vertices, scaler, pca = joblib.load(FIT / f"{group}_transform.joblib")
    return pca.transform(scaler.transform(read_roi(SUBJECT, rows, vertices))).astype(float)


def main():
    OUT.mkdir(exist_ok=True)
    feats = resnet_features()
    idx = {k: np.array(M["indices"][k]) for k in ("train", "validation", "test")}
    mu, sd = feats[idx["train"]].mean(0), feats[idx["train"]].std(0) + 1e-8
    y = {k: (feats[v] - mu) / sd for k, v in idx.items()}
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
    target = unit(y["test"])
    hits, rows = {}, []
    for g in GROUPS:
        z = {k: scores(g, v) for k, v in idx.items()}
        fits = []
        for alpha in P["alphas"]:
            model = Ridge(alpha=alpha, solver="cholesky").fit(z["train"], y["train"])
            fits.append((float(np.mean((model.predict(z["validation"]) - y["validation"]) ** 2)), -alpha, model))
        mse, neg_alpha, model = min(fits, key=lambda t: t[:2])
        sim = unit(model.predict(z["test"])) @ target.T          # [query image, candidate image]
        hits[g] = (sim.argmax(axis=1) == np.arange(len(sim))).astype(float)
        print(g, "alpha", -neg_alpha, "top-1", hits[g].mean(), flush=True)
    hits["matched"] = np.mean([hits[g] for g in GROUPS[1:]], axis=0)
    boot = np.random.default_rng(P["seed"]).integers(0, len(target), size=(2000, len(target)))
    for g, h in hits.items():
        lo, hi = np.quantile(h[boot].mean(axis=1), [.025, .975])
        rows.append(dict(group=g, top1=h.mean(), low=lo, high=hi, chance=1 / len(target)))
    d = hits["matched"] - hits["early"]
    lo, hi = np.quantile(d[boot].mean(axis=1), [.025, .975])
    for path, recs in [(OUT / "top1.csv", rows),
                       (OUT / "paired.csv", [dict(contrast="matched_minus_early", value=d.mean(), low=lo, high=hi)])]:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=recs[0].keys())
            w.writeheader()
            w.writerows(recs)
    print("matched - early:", d.mean(), (lo, hi))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()

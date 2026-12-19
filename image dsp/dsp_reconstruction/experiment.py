"""Run fit, then evaluate, using the original project's local data and frozen fMRI transforms."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
from roi import read_roi, sha

P = json.loads((HERE / "protocol.json").read_text())
MANIFEST = ROOT / "data/processed/split_manifest.json"
M = json.loads(MANIFEST.read_text())
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
GROUPS = P["groups"]
K = P["cutoffs"][-1]
SIZE = P["size"]
AXES = (-2, -1)
OUT = HERE / "results"
FIT = HERE / "fit"
SUBJECT = ROOT / "data/raw" / P["subject"]


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def targets(split):
    rows = np.array(M["indices"][split])
    images = []
    for row in rows:
        sample = M["samples"][row]
        assert sample["row"] == row and sample["split"] == split
        with Image.open(ROOT / sample["image"]) as im:
            images.append(np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS)))
    pixels = np.array(images, dtype=float) / 255
    coeff = dctn(pixels, axes=AXES, norm="ortho")
    np.testing.assert_allclose(idctn(coeff, axes=AXES, norm="ortho"), pixels, atol=1e-12)
    return rows, coeff


def project(name, rows):
    path = FIT / (name + "_transform.joblib")
    if np.array_equal(rows, M["indices"]["train"]):
        groups = json.loads((ROOT / "data/processed/roi_indices.json").read_text())["groups"]
        vertices = np.array(groups[name.split("_")[0]])
        if "_matched_" in name:
            rng = np.random.default_rng(int(name.split("seed")[1]))
            vertices = np.sort(rng.choice(vertices, len(groups["early"]), replace=False))
        scaler = StandardScaler(copy=False)
        x = scaler.fit_transform(read_roi(SUBJECT, rows, vertices))
        pca = PCA(n_components=256, svd_solver="randomized", iterated_power=4, random_state=42)
        pca.fit(x)
        joblib.dump((vertices, scaler, pca), path)
        return pca.transform(x).astype(float)
    vertices, scaler, pca = joblib.load(path)
    x = scaler.transform(read_roi(SUBJECT, rows, vertices))
    return pca.transform(x).astype(float)


def fit():
    FIT.mkdir(exist_ok=True)
    tr, train = targets("train")
    va, val = targets("validation")
    np.save(FIT / "mean.npy", train.mean(axis=0))
    y = train[:, :K, :K].reshape(len(tr), -1)
    v = val[:, :K, :K].reshape(len(va), -1)
    log = []
    for name in GROUPS:
        x, z = project(name, tr), project(name, va)
        scored = []
        for alpha in P["alphas"]:
            model = Ridge(alpha=alpha, solver="cholesky").fit(x, y)
            pred = model.predict(z)
            score = float(np.mean((pred-v)**2))
            scored.append((score, -alpha, model))
            log.append(dict(group=name, alpha=alpha, validation_coefficient_mse=score))
        score, neg_alpha, best = min(scored, key=lambda item: item[:2])
        path = FIT / (name + ".joblib")
        joblib.dump(best, path)
        np.testing.assert_allclose(joblib.load(path).predict(z[:8]), best.predict(z[:8]))
        print(name, -neg_alpha, score, flush=True)
    write_csv(FIT / "validation.csv", log)
    files = [HERE / "protocol.json", HERE / "experiment.py", FIT / "mean.npy", FIT / "validation.csv"]
    files.extend(FIT / (g + ".joblib") for g in GROUPS)
    files.extend(FIT.glob("*_transform.joblib"))
    lock = {str(p.relative_to(HERE)): sha(p) for p in files}
    (FIT / "freeze.json").write_text(json.dumps(lock, indent=2))


def reconstruct(c, k):
    full = np.zeros((len(c), SIZE, SIZE))
    full[:, :k, :k] = c[:, :k, :k]
    return idctn(full, axes=AXES, norm="ortho")


def evaluate():
    for name, digest in json.loads((FIT / "freeze.json").read_text()).items():
        assert sha(HERE / name) == digest
    OUT.mkdir(exist_ok=True)
    rows, truth = targets("test")
    ids = np.array([M["samples"][i]["nsd_id"] for i in rows])
    mean = np.load(FIT / "mean.npy")
    baseline = np.square(truth - mean)
    n = len(rows)
    pred = {g: joblib.load(FIT / (g + ".joblib")).predict(project(g, rows)).reshape(n,K,K) for g in GROUPS}
    rng = np.random.default_rng(P["seed"])
    boot = rng.integers(0, n, size=(2000,n))
    metrics, paired, details = [], [], []
    def report(metric, scale, values, denom=None):
        # Values are per-image errors. Aggregate ratio uses summed errors across images.
        stats = {}
        for g, v in values.items():
            point = v.mean()
            draws = v[boot].mean(axis=1)
            if denom is not None:
                point = 1 - point / denom.mean()
                draws = 1 - draws / denom[boot].mean(axis=1)
            stats[g] = point, draws
            lo, hi = np.quantile(draws, [.025,.975])
            metrics.append(dict(metric=metric, scale=scale, group=g, value=point, low=lo, high=hi))
        diff = stats["early"][0] - stats["matched"][0]
        draws = stats["early"][1] - stats["matched"][1]
        lo, hi = np.quantile(draws,[.025,.975])
        paired.append(dict(metric=metric,scale=scale,early_minus_matched=diff,low=lo,high=hi))
    def add_matched(values):
        values["matched"] = np.mean([values[g] for g in GROUPS if "_matched_" in g],axis=0)
    pix = idctn(truth,axes=AXES,norm="ortho")
    sq = {g:np.square(c-truth[:,:K,:K]) for g,c in pred.items()}
    for k in P["cutoffs"]:
        oracle = np.square(truth[:,k:,:]).sum(axis=AXES) + np.square(truth[:,:k,k:]).sum(axis=AXES)
        values = {}
        for g,c in pred.items():
            decoded_error = sq[g][:,:k,:k].sum(axis=AXES)
            v = (decoded_error + oracle)/SIZE**2
            np.testing.assert_allclose(v, np.square(reconstruct(c,k)-pix).mean(axis=AXES), atol=1e-12)
            values[g] = v
            details.extend(dict(nsd_id=i,group=g,cutoff=k,coefficient_mse=a/SIZE**2,truncation_mse=b/SIZE**2,pixel_mse=t) for i,a,b,t in zip(ids,decoded_error,oracle,v))
        add_matched(values)
        values.update(oracle=oracle/SIZE**2, mean=baseline.mean(axis=AXES))
        report("pixel_mse",k,values)
    freq = np.maximum.outer(np.arange(K),np.arange(K))
    for label, mask in zip(["DC","1-3","4-7","8-15"],[freq==0,(freq>=1)&(freq<4),(freq>=4)&(freq<8),freq>=8]):
        values = {g:e[:,mask].sum(axis=1) for g,e in sq.items()}
        add_matched(values)
        report("band_skill",label,values,baseline[:,:K,:K][:,mask].sum(axis=1))
    write_csv(OUT / "metrics.csv",metrics)
    write_csv(OUT / "paired.csv",paired)
    write_csv(OUT / "error_decomposition.csv",details)
    # Only the cross term in squared error changes when pairs are permuted.
    tc = truth[:,:8,:8].reshape(n,-1)
    perms = np.stack([rng.permutation(n) for _ in range(999)])
    shuffle = []
    cross = {g:c[:,:8,:8].reshape(n,-1) @ tc.T for g,c in pred.items()}
    add_matched(cross)
    for g,matrix in cross.items():
        observed = matrix.diagonal().mean()
        null = matrix[np.arange(n),perms].mean(axis=1)
        shuffle.append(dict(group=g,p_one_sided=(1+int(np.sum(null>=observed)))/1000,
                            shuffled_minus_correct_mse=2*(observed-null.mean())/SIZE**2))
    write_csv(OUT / "permutation.csv",shuffle)
    ix = np.argsort(ids)[:6]
    np.savez_compressed(OUT / "examples.npz",ids=ids[ix],original=pix[ix],oracle=reconstruct(truth[ix],8),
                        mean=np.broadcast_to(idctn(mean,norm="ortho"),(len(ix),SIZE,SIZE)),
                        early=reconstruct(pred["early"][ix],8),higher=reconstruct(pred[GROUPS[1]][ix],8))
    np.savez_compressed(OUT / "test_predictions.npz",nsd_ids=ids,rows=rows,**pred)
    print("Evaluation complete; all Parseval and round-trip checks passed.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit","evaluate"])
    stage = parser.parse_args().stage
    assert M["subject"] == P["subject"]
    with threadpool_limits(limits=4):
        if stage == "fit":
            if (FIT / "freeze.json").exists():
                raise SystemExit("Existing frozen fit. Use a separate working copy for a new fit.")
            fit()
        else:
            evaluate()

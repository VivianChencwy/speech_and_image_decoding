"""Independent checks of split membership, coefficient endpoints and example alignment."""
import csv
import json
import numpy as np
from replicate import OUT,HERE,targets,LABELS,nested,dsp

def main():
    manifest = json.loads((OUT/"manifest.json").read_text())
    samples = manifest["samples"]
    splits = [set(manifest["splits"][k]) for k in ("train","validation","test")]
    assert [len(s) for s in splits]==[7841,1000,1000] and len(set.union(*splits))==9841
    cv = np.load(OUT/"nested/oof.npz")
    assert set(cv["rows"])==splits[0]
    assert np.array_equal(cv["nsd_ids"],[samples[i]["nsd_id"] for i in cv["rows"]])
    with (OUT/"nested/folds.json").open() as f:
        folds = json.load(f)
    for i,fold in enumerate(folds,1):
        hold = set(fold["outer_hold_rows"])
        assert hold==set(cv["rows"][cv["fold"]==i])
        inner = [set(v) for v in fold["inner_hold_rows"]]
        assert set.union(*inner)==splits[0]-hold and sum(map(len,inner))==len(splits[0]-hold)
    p = np.load(OUT/"predictions.npz")
    assert set(p["rows"])==splits[2]
    target = targets(samples,p["rows"])[:,:16,:16].reshape(-1,256)
    mean = np.load(OUT/"train_mean.npy")[:16,:16].ravel()
    with (OUT/"metrics.csv").open() as f:
        met = {(r["group"],r["scale"]):float(r["value"]) for r in csv.DictReader(f)}
    for mask,band in zip(nested.BANDS,LABELS):
        base = np.linalg.norm(target[:,mask]-mean[mask])**2
        values = []
        for g in nested.GROUPS:
            v = 1-np.linalg.norm(p[g][:,mask]-target[:,mask])**2/base
            np.testing.assert_allclose(met[g,band],v,atol=1e-12)
            values.append(v)
        np.testing.assert_allclose(met["early_minus_matched",band],values[0]-np.mean(values[1:]),atol=1e-12)
    ex = np.load(OUT/"examples.npz")
    lowest = np.argsort(p["ids"])[:6]
    assert np.array_equal(p["ids"][lowest],ex["ids"])
    score = cv["pixel_mse"]
    np.testing.assert_allclose(cv["band_gain"].sum(axis=-1),score[:,:,1]-score[:,:,2],atol=1e-12)
    assert np.isfinite(score).all()
    for path,h in json.loads((OUT/"freeze.json").read_text()).items():
        assert dsp.sha(HERE/path)==h
    print("Passed independent endpoint, artifact, split, fold, frequency decomposition and example-ID checks.")

if __name__=="__main__":
    main()

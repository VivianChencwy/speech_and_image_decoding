"""Subject-specific prospective replication. Execute primary and secondary analyses."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import experiment as dsp
from nested_cv import run as nested

SUB = dsp.ROOT/"data/raw/subj02"
OUT = HERE/"results"
LABELS = ["DC","1-3","4-7","8-15"]


def extract():
    archive = dsp.ROOT.parent/"subj02.zip"
    with archive.open("rb") as f:
        assert hashlib.file_digest(f,"md5").hexdigest()=="5b70acfe2385b266c547385327e39181"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(("subj02/training_split/","subj02/roi_masks/")):
                assert ".." not in Path(name).parts
                z.extract(name,SUB.parent)


def prepare():
    files = sorted((SUB/"training_split/training_images").glob("*.png"))
    assert len(files)==9841
    samples = []
    for row,p in enumerate(files):
        m = re.fullmatch(r"train-(\d+)_nsd-(\d+)\.png",p.name)
        assert m and int(m[1])==row+1
        samples.append(dict(nsd_id=int(m[2]),image=str(p.relative_to(dsp.ROOT))))
    assert len(set(s["nsd_id"] for s in samples))==len(files)
    order = np.random.default_rng(42).permutation(len(files))
    splits = {k:np.sort(v) for k,v in zip(["train","validation","test"],np.split(order,[7841,8841]))}
    groups = {g:[] for g in ["early","higher"]}
    cfg = json.loads((dsp.ROOT/"configs/experiment.json").read_text())
    shapes = {}
    for hemi in ["lh","rh"]:
        shape = np.load(SUB/f"training_split/training_fmri/{hemi}_training_fmri.npy",mmap_mode="r").shape
        assert shape[0]==len(files)
        shapes[hemi] = shape
        for g in groups:
            masks = [np.load(SUB/f"roi_masks/{hemi}.{roi}_challenge_space.npy") for roi in cfg["roi_groups"][g]]
            assert all(m.shape==(shape[1],) for m in masks)
            groups[g].append(np.logical_or.reduce([m>0 for m in masks]))
    rois = {g:np.flatnonzero(np.concatenate(parts)) for g,parts in groups.items()}
    assert 256<len(rois["early"])<=len(rois["higher"])
    manifest = dict(samples=samples,splits={k:v.tolist() for k,v in splits.items()},shapes=shapes,
                    counts={g:len(v) for g,v in rois.items()},overlap=len(np.intersect1d(*rois.values())))
    OUT.mkdir(exist_ok=True)
    (OUT/"manifest.json").write_text(json.dumps(manifest))
    return samples,splits,rois


def targets(samples,rows):
    images = []
    for i in rows:
        with Image.open(dsp.ROOT/samples[i]["image"]) as im:
            images.append(np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS)))
    pixels = np.array(images,dtype=float)/255
    c = dctn(pixels,axes=(-2,-1),norm="ortho")
    np.testing.assert_allclose(idctn(c,axes=(-2,-1),norm="ortho"),pixels,atol=1e-12)
    return c


def fit(samples,splits,rois):
    train,val = splits["train"],splits["validation"]
    t = targets(samples,train)
    v = targets(samples,val)[:,:16,:16].reshape(len(val),256)
    mean = t.mean(axis=0)
    y = t[:,:16,:16].reshape(len(train),256)
    np.save(OUT/"train_mean.npy",mean)
    logs = []
    for g in nested.GROUPS:
        vertices = rois["early"]
        if g!="early":
            seed = int(g.split("seed")[1])
            vertices = np.sort(np.random.default_rng(seed).choice(rois["higher"],len(vertices),replace=False))
        scaler = StandardScaler(copy=False)
        x = scaler.fit_transform(dsp.read_roi(SUB,train,vertices))
        pca = PCA(n_components=256,svd_solver="randomized",iterated_power=4,random_state=42).fit(x)
        z = pca.transform(x).astype(float)
        b = pca.transform(scaler.transform(dsp.read_roi(SUB,val,vertices))).astype(float)
        candidates = []
        for alpha in dsp.P["alphas"]:
            model = Ridge(alpha=alpha,solver="cholesky").fit(z,y)
            score = float(np.square(model.predict(b)-v).mean())
            candidates.append((score,-alpha,model))
            logs.append(dict(group=g,alpha=alpha,validation_mse=score))
        _,a,best = min(candidates,key=lambda x:x[:2])
        joblib.dump((vertices,scaler,pca,best),OUT/(g+".joblib"))
        print(g,"frozen alpha",-a,flush=True)
    dsp.write_csv(OUT/"validation.csv",logs)
    paths = [HERE/"protocol.md",HERE/"replicate.py",OUT/"manifest.json",OUT/"train_mean.npy",OUT/"validation.csv",
             *(OUT/(g+".joblib") for g in nested.GROUPS)]
    (OUT/"freeze.json").write_text(json.dumps({str(p.relative_to(HERE)):dsp.sha(p) for p in paths},indent=2))


def evaluate(samples,rows):
    lock = json.loads((OUT/"freeze.json").read_text())
    assert all(dsp.sha(HERE/p)==h for p,h in lock.items())
    c = targets(samples,rows)
    ids = np.array([samples[i]["nsd_id"] for i in rows])
    mean = np.load(OUT/"train_mean.npy")
    truth = c[:,:16,:16].reshape(len(c),256)
    pred = {}
    for g in nested.GROUPS:
        vertices,scaler,pca,model = joblib.load(OUT/(g+".joblib"))
        z = pca.transform(scaler.transform(dsp.read_roi(SUB,rows,vertices))).astype(float)
        pred[g] = model.predict(z)
    np.savez_compressed(OUT/"predictions.npz",rows=rows,ids=ids,**pred)
    draws = np.random.default_rng(dsp.P["seed"]).integers(0,len(c),size=(2000,len(c)))
    metrics = []
    for label,mask in zip(LABELS,nested.BANDS):
        base = np.square(truth[:,mask]-mean[:16,:16].ravel()[mask]).sum(axis=1)
        losses = {g:np.square(p[:,mask]-truth[:,mask]).sum(axis=1) for g,p in pred.items()}
        losses["matched"] = np.mean([losses[g] for g in nested.GROUPS[1:]],axis=0)
        effects = {g:1-v.mean()/base.mean() for g,v in losses.items()}
        spread = {g:1-v[draws].mean(axis=1)/base[draws].mean(axis=1) for g,v in losses.items()}
        effects["early_minus_matched"] = effects["early"]-effects["matched"]
        spread["early_minus_matched"] = spread["early"]-spread["matched"]
        for g,e in effects.items():
            lo,hi = np.quantile(spread[g],[.025,.975])
            metrics.append(dict(metric="band_skill",scale=label,group=g,value=e,low=lo,high=hi))
    dsp.write_csv(OUT/"metrics.csv",metrics)
    ix = np.argsort(ids)[:6]
    def image(g):
        return dsp.reconstruct(pred[g][ix].reshape(-1,16,16),8)
    np.savez_compressed(OUT/"examples.npz",ids=ids[ix],original=dsp.reconstruct(c[ix],32),
                        oracle=dsp.reconstruct(c[ix],8),early=image("early"),higher=image(nested.GROUPS[1]),
                        mean=np.repeat(idctn(mean,norm="ortho")[None],6,axis=0))
    print("Primary evaluation complete",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["extract","primary","secondary"])
    stage = parser.parse_args().stage
    if stage=="extract":
        extract()
    else:
        samples,splits,rois = prepare()
        with threadpool_limits(limits=4):
            if stage=="primary":
                if not (OUT/"freeze.json").exists():
                    fit(samples,splits,rois)
                evaluate(samples,splits["test"])
            else:
                rows = splits["train"]
                nested.run_subject(rows,targets(samples,rows),samples,rois,SUB,OUT/"nested")
                from nested_cv.summarize import main as summarize
                summarize(OUT/"nested")

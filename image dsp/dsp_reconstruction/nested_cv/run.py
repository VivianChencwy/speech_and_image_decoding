"""Nested CV using only the original train rows. Run from any directory."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.fft import idctn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import experiment as original

CFG = json.loads((HERE/"protocol.json").read_text())
OUT = HERE/"results"
GROUPS = CFG["groups"]
ALPHAS = original.P["alphas"]
CUTOFFS = original.P["cutoffs"]
METHODS = ["mean","hard","shrink","mean_filled_hard"]
idx = np.maximum.outer(np.arange(16),np.arange(16)).ravel()
BANDS = [idx==0,(idx>0)&(idx<4),(idx>=4)&(idx<8),idx>=8]


def folds(indices, n, seed):
    return [(indices[a], indices[b]) for a,b in KFold(n,shuffle=True,random_state=seed).split(indices)]


def scores(x, train, hold):
    assert not np.intersect1d(train,hold).size
    scaler = StandardScaler(copy=False)
    a = scaler.fit_transform(x[train])
    b = scaler.transform(x[hold])
    pca = PCA(n_components=256,svd_solver="randomized",iterated_power=4,random_state=42)
    pca.fit(a)
    return pca.transform(a).astype(float), pca.transform(b).astype(float)


def predict(z, hold, y, alpha):
    return Ridge(alpha=alpha,solver="cholesky").fit(z,y).predict(hold)


def cutoff(pred,truth,center):
    return min(CUTOFFS,key=lambda k: np.square(np.where(idx<k,pred,center)-truth).sum())


def calibrate(x,y,inner,train):
    # Index inner predictions by original pool index to enforce one prediction per stimulus.
    allpred = np.empty((len(ALPHAS),len(train),256))
    centers = np.empty_like(allpred[0])
    pos = {int(row):i for i,row in enumerate(train)}
    seen = np.zeros(len(train),int)
    for fit,hold in inner:
        slot = np.array([pos[int(i)] for i in hold])
        z,b = scores(x,fit,hold)
        for j,alpha in enumerate(ALPHAS):
            allpred[j,slot] = predict(z,b,y[fit],alpha)
        centers[slot] = y[fit].mean(axis=0)
        seen[slot] += 1
    assert np.all(seen==1)
    truth = y[train]
    j = min(range(len(ALPHAS)),key=lambda j:(np.square(allpred[j]-truth).sum(),-ALPHAS[j]))
    p = allpred[j]
    d = p-centers
    target = truth-centers
    weights = []
    for mask in BANDS:
        den = np.square(d[:,mask]).sum()
        weights.append(float(np.clip((target[:,mask]*d[:,mask]).sum()/den,0,1)) if den else 0.)
    return ALPHAS[j],cutoff(p,truth,0),cutoff(p,truth,centers),weights


def main():
    rows, full = original.targets("train")
    rois = json.loads((original.ROOT/"data/processed/roi_indices.json").read_text())["groups"]
    run_subject(rows, full, original.M["samples"], rois, original.SUBJECT, OUT)


def run_subject(rows, full, samples, rois, subject, out):
    out.mkdir(parents=True,exist_ok=True)
    assert len(rows)==len(set(rows))==7841
    assert len({samples[r]["nsd_id"] for r in rows})==len(rows)
    full = full.reshape(-1,32,32)
    y = full[:,:16,:16].reshape(-1,256)
    tail = full.copy()
    tail[:,:16,:16] = 0
    tail_loss = np.square(tail).sum(axis=(1,2))
    allrows = np.arange(len(rows))
    outer = folds(allrows,CFG["outer_folds"],CFG["split_seed"])
    assert np.array_equal(np.sort(np.concatenate([b for a,b in outer])),allrows)
    splitlog = []
    for f,(tr,te) in enumerate(outer):
        inner = folds(tr,CFG["inner_folds"],CFG["split_seed"]+1+f)
        splitlog.append({"outer_hold_rows":rows[te].tolist(),"inner_hold_rows":[rows[b].tolist() for a,b in inner]})
    (out/"folds.json").write_text(json.dumps(splitlog))
    settings = []
    loss = np.zeros((len(GROUPS),len(rows),len(METHODS)))
    band_gain = np.zeros((len(GROUPS),len(rows),len(BANDS)))
    foldid = np.zeros(len(rows),int)
    for j,g in enumerate(GROUPS):
        vertices = np.array(rois["early" if j==0 else "higher"])
        if j:
            seed = int(g.split("seed")[1])
            vertices = np.sort(np.random.default_rng(seed).choice(vertices,len(rois["early"]),replace=False))
        x = original.read_roi(subject,rows,vertices)
        for f,(tr,te) in enumerate(outer):
            inner = folds(tr,CFG["inner_folds"],CFG["split_seed"]+1+f)
            alpha,k,k_mean,weights = calibrate(x,y,inner,tr)
            z,b = scores(x,tr,te)
            p = predict(z,b,y[tr],alpha)
            center = y[tr].mean(axis=0)
            w = np.zeros(256)
            for mask,value in zip(BANDS,weights):
                w[mask] = value
            soft = center+(p-center)*w
            hard = np.where(idx<k,p,0)
            models = [hard,soft,np.where(idx<k_mean,p,center)]
            baseline = full[tr].mean(axis=0)
            loss[j,te,0] = np.square(full[te]-baseline).mean(axis=(1,2))
            for m,c in enumerate(models,1):
                loss[j,te,m] = (np.square(c-y[te]).sum(axis=1)+tail_loss[te])/1024
                check = np.zeros((5,32,32))
                check[:,:16,:16] = c[:5].reshape(-1,16,16)
                pixel = idctn(check-full[te[:5]],axes=(-2,-1),norm="ortho")
                np.testing.assert_allclose(np.square(pixel).mean(axis=(1,2)),loss[j,te[:5],m])
            diff = np.square(hard-y[te])-np.square(soft-y[te])
            band_gain[j,te] = np.stack([diff[:,mask].sum(axis=1)/1024 for mask in BANDS],axis=1)
            np.testing.assert_allclose(band_gain[j,te].sum(axis=1),loss[j,te,1]-loss[j,te,2],atol=1e-12)
            foldid[te] = f+1
            settings.append(dict(group=g,fold=f+1,alpha=alpha,cutoff=k,mean_filled_cutoff=k_mean,
                                 **dict(zip(["dc","band1_3","band4_7","band8_15"],weights))))
            print(g,"fold",f+1,"complete",flush=True)
    original.write_csv(out/"settings.csv",settings)
    np.savez_compressed(out/"oof.npz",rows=rows,fold=foldid,groups=GROUPS,methods=METHODS,
                        nsd_ids=[samples[r]["nsd_id"] for r in rows],pixel_mse=loss,band_gain=band_gain)
    print("All folds complete.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()

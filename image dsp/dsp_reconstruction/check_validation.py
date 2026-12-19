"""Exercise transform, error decomposition and mean baseline on validation images."""
import json
import numpy as np
from experiment import AXES, FIT, K, SIZE, HERE, targets, reconstruct, project, joblib

def main():
    rows,c = targets("validation")
    pixels = reconstruct(c,SIZE)
    mean = np.load(FIT / "mean.npy")
    pixel_mse = np.mean((pixels-reconstruct(mean[None],SIZE))**2)
    np.testing.assert_allclose(pixel_mse,np.mean((c-mean)**2))
    pred = joblib.load(FIT / "early.joblib").predict(project("early",rows)).reshape(-1,K,K)
    checks = []
    for k in [4,8,16]:
        oracle = np.square(pixels-reconstruct(c,k)).mean()
        retained = np.square(pred[:,:k,:k]-c[:,:k,:k]).sum(axis=AXES).mean()/SIZE**2
        total = np.square(pixels-reconstruct(pred,k)).mean()
        np.testing.assert_allclose(total,oracle+retained,atol=1e-12)
        checks.append(dict(k=k,oracle=oracle,prediction=retained,total=total))
    assert all(a["oracle"]>=b["oracle"] for a,b in zip(checks,checks[1:]))
    (HERE / "fit/validation_checks.json").write_text(json.dumps(
        dict(train_mean_validation_mse=pixel_mse,early=checks),indent=2))
    print("Validation baseline and reconstruction checks passed.")

if __name__=="__main__":
    main()

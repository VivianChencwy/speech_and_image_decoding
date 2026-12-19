"""Label every electrode with a Harvard-Oxford cortical region from its MNI coordinate.

Subdural electrodes sit just outside the cortical ribbon, so each electrode takes the label of
the nearest labelled atlas voxel within 10 mm. `auditory` = superior temporal gyrus (anterior or
posterior), Heschl's gyrus, planum temporale or planum polare.
"""
import sys
sys.path.insert(0, "/share/naplab/users/wc2973/Computer_and_brain/code/podcast")

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets
from scipy.spatial import cKDTree

from common import CACHE, SUBJECTS

atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", data_dir=str(CACHE / "atlas"))
img = atlas.maps if hasattr(atlas.maps, "affine") else nib.load(atlas.maps)
lab = np.asarray(img.dataobj)
ijk = np.argwhere(lab > 0)
xyz = nib.affines.apply_affine(img.affine, ijk)
tree = cKDTree(xyz)
names = np.array(atlas.labels)
AUD = ("Superior Temporal Gyrus", "Heschl", "Planum Temporale", "Planum Polare")

tot = []
for sub in SUBJECTS:
    el = pd.read_csv(CACHE / "neural" / f"{sub}_electrodes.tsv", sep="\t")
    d, i = tree.query(el[["x", "y", "z"]].values)
    reg = names[lab[tuple(ijk[i].T)]]
    reg = np.where(d <= 10, reg, "unlabelled")
    el["region"], el["dist_mm"] = reg, d
    el["auditory"] = [int(any(a in r for a in AUD)) for r in reg]
    el.to_csv(CACHE / "neural" / f"{sub}_regions.tsv", sep="\t", index=False)
    tot.append(el.assign(sub=sub))
    print(sub, "n", len(el), "auditory", el["auditory"].sum(), "unlabelled", (reg == "unlabelled").sum())
tot = pd.concat(tot)
print(tot["region"].value_counts().head(15))

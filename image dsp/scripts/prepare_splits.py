"""Freeze image-level splits and audited ROI indices before model fitting."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_once(path, text):
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"Refusing to replace existing protocol artifact: {path}")
    else:
        path.write_text(text)


def main():
    cfg = json.loads((ROOT / "configs/experiment.json").read_text())
    audit_path = ROOT / "logs/data_audit.json"
    audit = json.loads(audit_path.read_text())
    assert audit["status"] == "passed"
    subject = ROOT / "data/raw" / cfg["subject"]
    images = sorted((subject / "training_split/training_images").glob("*.png"))
    rows = []
    for i, p in enumerate(images):
        match = re.fullmatch(r"train-(\d+)_nsd-(\d+)\.png", p.name)
        assert match and int(match[1]) == i + 1
        rows.append({"row": i, "nsd_id": int(match[2]), "image": str(p.relative_to(ROOT))})
    assert len(rows) == sum(cfg["split_counts"].values()) == 9841
    assert len({r["nsd_id"] for r in rows}) == len(rows)
    perm = np.random.default_rng(cfg["seed"]).permutation(len(rows))
    splits, start = {}, 0
    for name in ("train", "validation", "test"):
        count = cfg["split_counts"][name]
        ids = np.sort(perm[start:start + count]).tolist()
        splits[name] = ids
        for i in ids:
            rows[i]["split"] = name
        start += count
    sets = [set(x) for x in splits.values()]
    assert len(set.union(*sets)) == 9841
    assert all(not sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3))
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"subject": cfg["subject"], "seed": cfg["seed"],
                "algorithm": "numpy.default_rng(seed).permutation, train then validation then test; sorted rows within each split",
                "numpy_version": np.__version__, "counts": cfg["split_counts"],
                "source_image_digest": audit["images"]["ordered_content_sha256"],
                "indices": splits, "samples": rows}
    text = json.dumps(manifest, indent=2) + "\n"
    write_once(out / "split_manifest.json", text)
    manifest_sha = hashlib.sha256(text.encode()).hexdigest()
    roi = {"hemisphere_order": ["lh", "rh"], "right_offset": 19004, "groups": {}}
    for group, classes in cfg["roi_groups"].items():
        parts = []
        for hemi, n in [("lh", 19004), ("rh", 20544)]:
            mask = np.zeros(n, dtype=bool)
            for name in classes:
                labels = np.load(subject / "roi_masks" / f"{hemi}.{name}_challenge_space.npy", allow_pickle=False)
                assert labels.shape == (n,)
                mask |= labels > 0
            parts.append(mask)
        indices = np.flatnonzero(np.concatenate(parts)).tolist()
        assert len(indices) == audit["roi_vertex_totals"][group]
        roi["groups"][group] = indices
    early, higher = set(roi["groups"]["early"]), set(roi["groups"]["higher"])
    assert set(roi["groups"]["combined"]) == early | higher
    assert len(early & higher) == audit["roi_vertex_totals"]["overlap"]
    write_once(out / "roi_indices.json", json.dumps(roi, indent=2) + "\n")
    summary = {"status": "passed", "manifest_sha256": manifest_sha,
               "counts": cfg["split_counts"], "disjoint_image_ids": True,
               "roi_counts": {k: len(v) for k, v in roi["groups"].items()},
               "roi_overlap": len(early & higher), "models_fitted": False}
    (ROOT / "logs/split_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Audit the official Subject 1 release; never train or silently accept partial data."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["prf-visualrois", "floc-bodies", "floc-faces", "floc-places", "floc-words"]


def audit(subject):
    report = {"subject_path": str(subject), "status": "failed", "errors": [],
              "images": {}, "fmri": {}, "roi": {}}
    errors = report["errors"]
    image_paths = sorted((subject / "training_split/training_images").glob("*.png"))
    report["images"]["count"] = len(image_paths)
    if len(image_paths) != 9841:
        errors.append(f"Expected 9841 images, found {len(image_paths)}")
    indices, nsd_ids = [], []
    digest = hashlib.sha256()
    for path in image_paths:
        match = re.fullmatch(r"train-(\d+)_nsd-(\d+)\.png", path.name)
        if not match:
            errors.append(f"Invalid image filename: {path.name}")
            continue
        indices.append(int(match[1])); nsd_ids.append(int(match[2]))
        try:
            with Image.open(path) as image:
                image.verify()
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        except Exception as exc:
            errors.append(f"Invalid image {path.name}: {exc}")
    if indices != list(range(1, 9842)):
        errors.append("Image row indices are not exactly 1..9841 in filename order")
    if len(set(nsd_ids)) != len(nsd_ids) or any(i < 0 or i >= 73000 for i in nsd_ids):
        errors.append("NSD image IDs are duplicated or out of range")
    report["images"]["ordered_content_sha256"] = digest.hexdigest()
    totals = {"early": 0, "higher": 0, "combined": 0, "overlap": 0}
    for hemi, vertices in [("lh", 19004), ("rh", 20544)]:
        path = subject / "training_split/training_fmri" / f"{hemi}_training_fmri.npy"
        try:
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if data.shape != (9841, vertices):
                raise ValueError(f"Unexpected shape {data.shape}")
            if not np.issubdtype(data.dtype, np.floating):
                raise ValueError(f"Unexpected dtype {data.dtype}")
            for start in range(0, len(data), 256):
                if not np.isfinite(data[start:start + 256]).all():
                    raise ValueError(f"Nonfinite values near row {start}")
            with path.open("rb") as file:
                sha = hashlib.file_digest(file, "sha256").hexdigest()
            report["fmri"][hemi] = {"shape": list(data.shape), "dtype": str(data.dtype),
                                     "sha256": sha, "bytes": path.stat().st_size}
        except Exception as exc:
            errors.append(f"{hemi} fMRI: {exc}")
        masks = {}
        for name in CLASSES:
            path = subject / "roi_masks" / f"{hemi}.{name}_challenge_space.npy"
            try:
                labels = np.load(path, allow_pickle=False)
                if labels.shape != (vertices,) or not np.issubdtype(labels.dtype, np.integer):
                    raise ValueError("Wrong ROI dimensions or dtype")
                # Only the dictionaries shipped in the trusted official release use pickle.
                mapping_path = subject / "roi_masks" / f"mapping_{name}.npy"
                mapping = np.load(mapping_path, allow_pickle=True).item()
                if not isinstance(mapping, dict) or not all(isinstance(v, str) for v in mapping.values()):
                    raise ValueError("Invalid label dictionary")
                if not set(np.unique(labels)).issubset(mapping):
                    raise ValueError("ROI labels missing from dictionary")
                if mapping.get(0, "").lower() != "unknown":
                    raise ValueError("Expected background label 0 = Unknown")
                masks[name] = labels > 0
                report["roi"][f"{hemi}.{name}"] = {
                    mapping[int(k)]: int((labels == k).sum()) for k in np.unique(labels)}
            except Exception as exc:
                errors.append(f"{hemi}.{name}: {exc}")
        if len(masks) == len(CLASSES):
            early = masks[CLASSES[0]]
            higher = np.logical_or.reduce([masks[name] for name in CLASSES[1:]])
            for name, mask in {"early": early, "higher": higher,
                               "combined": early | higher, "overlap": early & higher}.items():
                totals[name] += int(mask.sum())
    report["roi_vertex_totals"] = totals
    if not errors:
        report["status"] = "passed"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-dir", type=Path, default=ROOT / "data/raw/subj01")
    args = parser.parse_args()
    report = audit(args.subject_dir.resolve())
    output = ROOT / "logs/data_audit.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "image_count": report["images"]["count"],
                      "error_count": len(report["errors"]), "report": str(output)}, indent=2))
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()

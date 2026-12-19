import hashlib
import numpy as np

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_roi(subject, rows, vertices):
    """Select rows/columns before loading data, never materialize test fMRI."""
    result = np.empty((len(rows), len(vertices)), dtype=np.float32)
    left_n = np.load(subject / "training_split/training_fmri/lh_training_fmri.npy", mmap_mode="r").shape[1]
    for hemi, mask, offset in [("lh", vertices < left_n, 0),
                                ("rh", vertices >= left_n, left_n)]:
        data = np.load(subject / "training_split/training_fmri" / f"{hemi}_training_fmri.npy", mmap_mode="r")
        columns = vertices[mask] - offset
        positions = np.flatnonzero(mask)
        for start in range(0, len(rows), 256):
            stop = min(start + 256, len(rows))
            result[start:stop, positions] = data[np.ix_(rows[start:stop], columns)]
    assert np.isfinite(result).all()
    return result



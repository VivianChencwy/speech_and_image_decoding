"""Run the two-subject DSP project with Python 3.12.

Install with python -m pip install -r requirements.txt
Extract the official Algonauts 2023 training data to data/raw/subj01 and
data/raw/subj02, each containing roi_masks and training_split.
https://algonautsproject.com/2023/challenge.html
Run python run.py from a clean copy. Combined figures and tables are written
to dsp_reconstruction/replication/results. Use a fresh copy for a new fit.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DSP = ROOT / "dsp_reconstruction"


def run(script, *args):
    print(script.name, *args, flush=True)
    subprocess.run([sys.executable, str(script), *args], cwd=ROOT, check=True)


def main():
    for subject in ("subj01", "subj02"):
        for folder in ("roi_masks", "training_split/training_images", "training_split/training_fmri"):
            path = ROOT / "data/raw" / subject / folder
            if not path.is_dir():
                raise SystemExit(f"Missing {path}\n{__doc__}")
    run(ROOT / "scripts/audit_data.py")
    run(ROOT / "scripts/prepare_splits.py")
    if not (DSP / "fit/freeze.json").exists():
        run(DSP / "experiment.py", "fit")
    run(DSP / "check_validation.py")
    run(DSP / "experiment.py", "evaluate")
    run(DSP / "figures.py")
    run(DSP / "nested_cv/run.py")
    run(DSP / "nested_cv/summarize.py")
    run(DSP / "replication/replicate.py", "primary")
    run(DSP / "replication/replicate.py", "secondary")
    run(DSP / "replication/compare.py")
    run(DSP / "replication/verify.py")


if __name__ == "__main__":
    main()

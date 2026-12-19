# Speech and image decoding from brain activity

Code, result tables and a reproduction notebook for the report **"What Can Be Recovered from Brain Activity? A
Frequency-Domain Study of Image and Speech Decoding"** (ELEN E4810 Digital Signal Processing, Fall 2026, Columbia
University; Weiyu Chen, Shuyang Lyu, Weiye Han).

- [ELEN4810_Final_Project_Report.pdf](ELEN4810_Final_Project_Report.pdf): the report.
- [reproduce_report.ipynb](reproduce_report.ipynb): regenerates the report's results, tables and figures in order
  (Fig. 1–6, Tables 1–2 and the numbers in the text). It is committed with its outputs.

## Repository layout

| Path | Content |
|---|---|
| `reproduce_report.ipynb` | the reproduction notebook |
| `environment.yml` | conda environment for the notebook |
| `image dsp/` | fMRI image experiments (NSD / Algonauts 2023): DCT reconstruction, band shrinkage, nested CV, Subject 2 replication (`dsp_reconstruction/`), ResNet-18 identification (`retrieval/`) |
| `speech-decoding/` | speech experiments on five datasets: Python package `speechdec`, one run script per dataset in `scripts/`, result tables in `results/`, detailed write-up `REPORT.md` and its own [README](speech-decoding/README.md) |
| `code/`, `results/`, `logs/` | original working copy of the speech code and its outputs (superseded by `speech-decoding/`; kept for the record) |
| `report.md`, `report_english_datasets.md`, `STATUS.md`, `speech_decoding_plan.md` | working notes (partly in Chinese) |
| `Decoding_English_Speech_from_the_Brain.pptx` | slides |

No data is included. Datasets, environments, model files, predictions and audio are ignored by git (see
`.gitignore`).

## 1. Environment

```bash
micromamba create -p "$PWD/envs/notebook" -f environment.yml     # or conda / mamba; use an absolute path
```

The notebook downloads the ImageNet ResNet-18 weights through `torchvision` on first use. If that fails with an
SSL error, fetch the file manually:

```bash
mkdir -p ~/.cache/torch/hub/checkpoints
curl -L -o ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
```

## 2. Data

Paths are relative to the repository root.

### Needed to run the notebook

| Dataset | Used for | Download | Put it here |
|---|---|---|---|
| NSD / Algonauts 2023 challenge data, subjects 1 and 2 (zipped) | images: Table 1, Fig. 2–3, Table 2, sections 4.1–4.3 | Google Drive folder [`algnauts_2023_challenge_data`](https://drive.google.com/drive/folders/17RyBAnvDhrrt18Js2VZqSVi_nZ7bn3G3?usp=share_link), files `train_data/subj01.zip` and `train_data/subj02.zip` (about 4.6 GB each); official page: [algonautsproject.com/2023](https://algonautsproject.com/2023/challenge.html) (terms of use / registration) | `image dsp/data/raw/subj01/` and `image dsp/data/raw/subj02/` |
| SingleWordProductionDutch-iBIDS (Verwoert et al. 2022) | Fig. 1 (only `sub-06` is read) | OSF [nrgx6](https://osf.io/nrgx6/); `bash speech-decoding/scripts/download_dutch.sh` downloads and unpacks it | `data/dutch/SingleWordProductionDutch-iBIDS/` |

The Algonauts archives need only `roi_masks/` and `training_split/` (the test split is not used). Some `unzip`
versions reject these archives as a "zip bomb", so extract them with Python:

```bash
# subj01.zip and subj02.zip in the repository root
md5sum subj01.zip subj02.zip   # a60ef39f8e1469aaf6ed363958ea0652, 5b70acfe2385b266c547385327e39181
python - <<'EOF'
import zipfile
for s in ("subj01", "subj02"):
    with zipfile.ZipFile(f"{s}.zip") as z:
        z.extractall("image dsp/data/raw",
                     [n for n in z.namelist() if n.startswith((f"{s}/roi_masks/", f"{s}/training_split/"))])
EOF
```

Expected layout:

```
image dsp/data/raw/subj01/roi_masks/*.npy                                   (32 files)
image dsp/data/raw/subj01/training_split/training_fmri/{lh,rh}_training_fmri.npy
image dsp/data/raw/subj01/training_split/training_images/train-0001_nsd-*.png  (9,841 images)
image dsp/data/raw/subj02/...                                               (same structure)
data/dutch/SingleWordProductionDutch-iBIDS/sub-06/ieeg/sub-06_task-wordProduction_ieeg.nwb
```

The Google Drive folder [`algonauts_2023_tutorial_data`](https://drive.google.com/drive/folders/1DUf3nGNNFk6YjRjQtZPfAY5N105GoGJb?usp=share_link)
holds the same data unzipped, for the Colab tutorial of the challenge. It is not needed here.

### Needed only to rerun the speech pipelines

The speech figures and numbers in the notebook are computed from the committed tables in
`speech-decoding/results/`. To regenerate those tables, download the datasets below and set `RERUN_SPEECH = True`
in the notebook, or run the scripts directly (details, environments and run times:
[speech-decoding/README.md](speech-decoding/README.md)). `speech-decoding/data` is a link to the root `data/`
folder.

| Dataset | Download | Put it here |
|---|---|---|
| Podcast ECoG, OpenNeuro ds005574 | [openneuro.org/datasets/ds005574](https://openneuro.org/datasets/ds005574); `bash speech-decoding/scripts/download_podcast.sh` | `data/podcast/` |
| LibriBrain MEG | [huggingface.co/datasets/pnpl/LibriBrain](https://huggingface.co/datasets/pnpl/LibriBrain); downloaded by `speech-decoding/scripts/run_libribrain.sh` | `data/libribrain/` |
| SingleWordProductionDutch-iBIDS | [osf.io/nrgx6](https://osf.io/nrgx6/) | `data/dutch/SingleWordProductionDutch-iBIDS/` |
| HB02 ECoG (Chen et al. 2024) | [Mendeley Data doi:10.17632/fp4bv9gtwk.2](https://data.mendeley.com/datasets/fp4bv9gtwk/2); `bash speech-decoding/scripts/download_hb02.sh` | `data/hb02/HB02.h5` |
| T15 brain-to-voice (Wairagkar et al. 2025) | [Dryad doi:10.5061/dryad.2280gb64f](https://doi.org/10.5061/dryad.2280gb64f) (browser download; scripted downloads need a login token) | `data/t15/t15_control_experiment/`, `data/t15/t15_neural_data/t15_day*/` |

## 3. Run

```bash
envs/notebook/bin/jupyter lab reproduce_report.ipynb          # interactive
# or, headless:
envs/notebook/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 reproduce_report.ipynb
```

Start Jupyter in the repository root. The first run fits the image models on CPU (`image dsp/run.py`, both
subjects including nested CV) and extracts ResNet-18 features for 9,841 images. A fresh clone took 17 min end to
end on our cluster node and up to 30 min under load. Later runs reuse the outputs in `image dsp/`, skip the fitting
and finish in under a minute. To refit from scratch, delete `image dsp/data/processed/`, `image dsp/logs/`,
`image dsp/dsp_reconstruction/{fit,results}/`, `image dsp/dsp_reconstruction/nested_cv/results/`,
`image dsp/dsp_reconstruction/replication/results/` and `image dsp/retrieval/results/`.

## What is recomputed where

| Report item | Computed in the notebook from | Produced by |
|---|---|---|
| Fig. 1 (high-gamma filter and envelope) | raw Dutch sEEG | `speechdec/dsp.py` |
| Table 1, NSD row; section 4.1 image retrieval | raw fMRI + images | `image dsp/retrieval/run.py` |
| Fig. 2–3, section 4.2 | raw fMRI + images | `image dsp/run.py` (`dsp_reconstruction/experiment.py`, `replication/replicate.py`) |
| Table 2, section 4.3 | raw fMRI + images | `image dsp/dsp_reconstruction/nested_cv/`, `replication/replicate.py secondary` |
| Podcast numbers (Table 1, 4.1, 4.4, 4.5), Fig. 4 right | `speech-decoding/results/podcast/` | `speech-decoding/scripts/run_podcast.sh` |
| LibriBrain (Table 1, 4.4), Fig. 4 left | `speech-decoding/results/libribrain/avg/` | `speech-decoding/scripts/run_libribrain.sh` |
| Dutch (Table 1, 4.5) | `speech-decoding/results/dutch/`, `results/demo/data/` | `speech-decoding/scripts/run_dutch.sh official extension demo` |
| HB02 (Table 1, 4.5), Fig. 5 | `speech-decoding/results/hb02/data/` | `speech-decoding/scripts/run_hb02.sh` |
| T15 (Table 1, 4.5), Fig. 6 | `speech-decoding/results/b2v/` | `speech-decoding/scripts/run_t15.sh` |
| T15 architecture on other datasets | `speech-decoding/results/t15dec_comparison.md` | `speech-decoding/scripts/run_t15dec.sh` |

## Data credits

NSD (Allen et al. 2022) via the Algonauts Project 2023 (Gifford et al. 2023); Podcast ECoG (Zada et al. 2025);
LibriBrain (Özdogan et al. 2025); SingleWordProductionDutch (Verwoert et al. 2022); HB02 (Chen et al. 2024); T15
(Wairagkar et al. 2025). Full references are in the report. The datasets are not redistributed here; use them
under their providers' terms.

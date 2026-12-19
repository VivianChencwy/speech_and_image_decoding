# Decoding speech from brain recordings

Speech decoding experiments on five public datasets: clinical ECoG, sEEG, MEG and intracortical microelectrode
arrays. The question is how much of the speech a person hears or says can be recovered from the recording, and
whether the reconstructed audio can be understood.

- **[REPORT.md](REPORT.md)**: methods, all results (including the negative ones), signal-processing details,
  limitations.
- **This file**: how to reproduce the main positive results from scratch.
- [docs/Decoding_English_Speech_from_the_Brain.pptx](docs/Decoding_English_Speech_from_the_Brain.pptx): slides.

## Results reproduced by this guide

| # | Dataset | Result | Value | Chance / control |
|---|---|---|---|---|
| 1 | Podcast ECoG (9 patients, listening) | identify the 3-s segment heard among 600, top-10: ridge regression | 0.26–0.73 by target | 0.017; misaligned control ≤ 0.021 |
| 1 | | same, conv + BiGRU with contrastive loss | 0.69–0.78 | |
| 1 | | phoneme classification after averaging 50 tokens (balanced accuracy, 39 classes) | 0.158, best patient 0.378 | 0.026; control 0.023 |
| 2 | LibriBrain MEG (1 listener, 52 h) | phoneme classification after averaging 100 tokens | 0.604 ± 0.035 (paper: "over 60 %") | 0.026; shuffled labels 0.038 |
| 3 | Dutch sEEG (10 patients, speaking) | spectrogram correlation: official code of Verwoert et al. 2022 | 0.694 | random baseline ≈ 0 |
| 3 | | same features: ridge / MLP | 0.712 / 0.748 | |
| 4 | HB02 ECoG (1 patient, 50 words) | word classification, nested 5-fold CV, top-1 / top-5 | 21.0 % / 46.1 % | 2 % / 10 % |
| 4 | | frame-wise reconstruction, 2-alternative test with Whisper | 0.727 | control 0.657 (p = 0.024) |
| 5 | T15 intracortical (1 person with ALS) | synthesized sentences, median word error rate (Whisper): 50-word control experiment | 33.3 % | 100 % |
| 5 | | same, 964 held-out open-vocabulary sentences | 50.0 % | 100 % |

Experiments whose outcome was negative (resynthesis of the Podcast decoding, intelligibility of the Dutch and HB02
reconstructions, the T15 decoder architecture retrained on the other datasets) are described in the report and
are not part of this guide; see [Not covered here](#not-covered-here).

## Repository layout

```
speechdec/            Python package (python -m speechdec.<dataset>.<script>)
  paths.py            data / results locations (overridable with environment variables)
  dsp.py              high-gamma extraction: band-pass, band-stop, Hilbert envelope, window means
  dsp_figure.py       figure of that signal chain on real sEEG
  podcast/            Podcast ECoG: preparation, ridge and conv + BiGRU decoders, averaging, resynthesis
  libribrain/         LibriBrain MEG: download, fast data pipeline, official phoneme model
  dutch/              Dutch sEEG: decoder comparison, vocoder demo
  hb02/               HB02 ECoG: word classification, reconstruction, Whisper evaluation
  b2v/                T15 brain-to-voice: synthesis with the authors' decoders, Whisper evaluation
  t15dec/             PyTorch port of the T15 decoder and its runs on the other datasets
  analyze.py          builds results/summary_tables.md and results/figures/
scripts/              environment setup, downloads, one run script per dataset
results/              tables (CSV / JSON / Markdown) and figures behind the report
docs/                 slides
```

Not in the repository (see `.gitignore`): `data/`, `third_party/`, Python environments, predictions and audio.

## Requirements

- Linux, one NVIDIA GPU. Everything was run on a single A40 (48 GB); the largest step (LibriBrain k = 10
  groups) needs about 30 GB of GPU memory.
- 16 GB of RAM, about 120 GB of disk for all five datasets (LibriBrain 56 GB, T15 27 GB + extracted copy, the
  others about 20 GB with derived arrays).
- `micromamba`, `mamba` or `conda`; `git`, `curl`, `unzip`; a C toolchain for LPCNet (installed by the T15 setup
  script through conda).

## Setup

```bash
git clone <this repository> && cd <repository>
bash scripts/setup_env.sh            # main environment: Python 3.11, PyTorch 2.5.1, this package (editable)
bash scripts/fetch_third_party.sh    # official code of Verwoert et al. 2022 and Wairagkar et al. 2025, pinned commits
```

Two more environments are needed only for the datasets that run third-party code:

```bash
bash scripts/setup_env_dutch.sh      # Dutch sEEG: 2022-era NumPy / SciPy for the official scripts
bash scripts/setup_env_b2v.sh        # T15: TensorFlow 2.10 for the authors' decoders, builds the LPCNet vocoder
```

All locations are set in [scripts/config.sh](scripts/config.sh) and can be overridden from the environment:

| Variable | Default | Content |
|---|---|---|
| `SPEECHDEC_ENVS` | `<repo>/envs` | Python environments and LPCNet |
| `SPEECHDEC_DATA` | `<repo>/data` | downloaded datasets |
| `SPEECHDEC_WORK` | `<repo>/work` | large intermediate files |
| `SPEECHDEC_RESULTS` | `<repo>/results` | tables, figures, predictions, audio |
| `PODCAST_CACHE` | `<data>/podcast_cache` | derived Podcast arrays (6 GB) |
| `PY` | `$SPEECHDEC_ENVS/main/bin/python` | interpreter of the main environment |

On a cluster with a slow shared file system, put the environments, `SPEECHDEC_WORK` and `PODCAST_CACHE` on
node-local disk. The commands below use `$PY`; set it once in your shell:

```bash
source scripts/config.sh
```

The repository already contains the result tables of the original runs. To check a reproduction against them
without overwriting them, send the new outputs elsewhere, e.g. `export SPEECHDEC_RESULTS=/tmp/results_check`.

## Data

| Dataset | Licence | Size | How to get it | Destination |
|---|---|---|---|---|
| Podcast ECoG, OpenNeuro ds005574 | CC0 | 5 GB (subset) | `bash scripts/download_podcast.sh` | `data/podcast/` |
| LibriBrain, HuggingFace `pnpl/LibriBrain` | see dataset card | 56 GB | downloaded by `scripts/run_libribrain.sh` | `data/libribrain/` |
| SingleWordProductionDutch, OSF `nrgx6` | see OSF page | 6 GB | `bash scripts/download_dutch.sh` | `data/dutch/` |
| HB02, Mendeley Data `fp4bv9gtwk` v2 | CC BY 4.0 | 1.2 GB | `bash scripts/download_hb02.sh`, or a browser if the host refuses scripted requests | `data/hb02/HB02.h5` |
| T15 brain-to-voice, Dryad `10.5061/dryad.2280gb64f` | CC0 | 27 GB | browser download (Dryad requires a login token for scripted downloads), then unpack as below | `data/t15/` |

T15, after downloading `t15_control_experiment.zip` and `t15_neural_data.zip` from Dryad into `data/t15/`:

```bash
cd data/t15
unzip -q t15_control_experiment.zip        # -> t15_control_experiment/
unzip -q t15_neural_data.zip               # -> Dryad_T15_all/t15_day*/
mv Dryad_T15_all t15_neural_data
```

## Reproducing the results

Each run script takes optional stage names, so a failed or interrupted run can be resumed at a stage
(`bash scripts/run_podcast.sh nn avg`). Times are for one A40.

### 1. Podcast ECoG

```bash
bash scripts/download_podcast.sh
bash scripts/run_podcast.sh              # stages: prep ridge nn avg
$PY -m speechdec.analyze
```

| Stage | What it does | Time | Output in `results/podcast/` |
|---|---|---|---|
| `prep` | 50-Hz high-gamma arrays; mel, wav2vec 2.0, HuBERT and Whisper targets; phoneme alignment; electrode regions | 10 min | (`$PODCAST_CACHE`) |
| `ridge` | time-lagged ridge for 41 targets; misaligned control; 3 / 6 / 12 min of training data; auditory / other electrodes | 1 h | `ridge_*.csv` |
| `nn` | conv + BiGRU, regression and contrastive losses, six targets | 1–2 h | `nn_main_[abc]*.csv` |
| `avg` | phoneme classification with averaging, and its control | 1 min | `avg_phoneme*.csv` |

Expected, in `results/summary_tables.md` (figures 1–5 in `results/figures/`):

- "Ridge, six key targets", column `top10_pool`: mel 0.488, phoneme 0.262, hubert:1 0.637, hubert:9 0.501,
  wav2vec2:7 0.523, whisper:12 0.730; the "misaligned" table below it: ≤ 0.021.
- "Conv+GRU network, contrastive loss", `top10_pool`: 0.694–0.779.
- "Layer sweep", "Data-amount curve", "Electrode-region ablation": as in REPORT.md, section 4.
- "Podcast ECoG: phoneme classification with test-time averaging": 0.040 at k = 1 up to 0.158 at k = 50
  (best participant 0.378); control 0.023–0.027.

### 2. LibriBrain MEG

```bash
bash scripts/run_libribrain.sh           # stages: download prep verify train
$PY -m speechdec.analyze
```

| Stage | What it does | Time | Output |
|---|---|---|---|
| `download` | preprocessed MEG and event files, all 7 books | 6 min on a fast connection | `data/libribrain/` |
| `prep` | averaged groups of k = 100 and k = 10 same-phoneme windows | 8 min | `$SPEECHDEC_WORK/libribrain_groups/` |
| `verify` | compares windows, labels and groups with the official `pnpl` loader; must print `VERIFY_OK` | minutes | |
| `train` | official model: k = 100 (10 seeds), class-weighted (3), shuffled labels (2), k = 10 (3) | 10 min | `results/libribrain/avg/*.json` |

Expected, in `results/summary_tables.md`, "Reproduction 2": test balanced accuracy 0.604 ± 0.035 at k = 100
(macro-F1 0.566 ± 0.034), 0.153 at k = 10, 0.050 for single windows, 0.038 with shuffled training labels. The test
set has only 98 groups at k = 100, so single seeds vary by about ± 0.03.

### 3. Dutch sEEG

```bash
bash scripts/download_dutch.sh
bash scripts/run_dutch.sh                # stages: official extension
$PY -m speechdec.analyze
```

| Stage | What it does | Time | Output |
|---|---|---|---|
| `official` | unmodified `extract_features.py` and `reconstruction_minimal.py` of the authors | 25 min | `results/dutch/*.npy` |
| `extension` | same features and folds: PCA + least squares, ridge, MLP | 6 min | `results/dutch/extension.csv` |

Expected, in `results/summary_tables.md`, "Reproduction 1": mean correlation 0.694 over 10 participants (range
0.520–0.862) for the official scripts; 0.692 / 0.712 / 0.748 for PCA + least squares / ridge / MLP.

Optional: `bash scripts/run_dutch.sh dsp` draws the signal-processing figure of REPORT.md (section 3), and
`bash scripts/run_dutch.sh demo` builds the audible vocoder demo (spectral correlation 0.62–0.66, listening files
in `results/demo/audio/`).

### 4. HB02 ECoG

```bash
bash scripts/download_hb02.sh
bash scripts/run_hb02.sh                 # stages: classify recon evaluate demo
```

| Stage | What it does | Output in `results/hb02/` |
|---|---|---|
| `classify` | linear 50-word classifier, nested cross-validation | `data/classify_nested.csv` |
| `recon` | frame-wise ridge and conv + BiGRU (5 seeds) reconstructions, word-level variants, Vocos audio | `data/pred.npz`, `data/wav/` |
| `evaluate` | Whisper large-v3-turbo: free transcription and 50-way forced choice; 2- and 4-alternative scores | `data/asr_*.csv`, `data/afc.csv` |
| `demo` | figures, listening files, blind listening kit | `hb02_*.png`, `hb02_summary.md`, `audio/` |

Expected:

- `hb02_summary.md`: classifier, nested 5-fold CV: top-1 0.210, top-5 0.461 (n = 371); official test split: 0.163 /
  0.367 (n = 49).
- `data/afc.csv`: `seq` (frame-wise conv + BiGRU): `afc2` 0.727 against `afc2_control` 0.657, p = 0.024;
  `word_exemplar` (classify, then play back a training recording): 0.781 against 0.653; `original`: 0.986.
- The network trainings are seeded, but small differences between GPUs can move single test words; the test set
  has 49 words, so one word is 2 percentage points.

### 5. T15 brain-to-voice

```bash
bash scripts/run_t15.sh                  # stages: control sessions
```

| Stage | What it does | Time | Output in `results/b2v/` |
|---|---|---|---|
| `control` | day 482: synthesis of 240 sentences with the block-held-out decoders, stethoscope recordings, Whisper evaluation | 20 min | `control/asr_summary_control.csv`, `control/demo/` |
| `sessions` | all evaluation trials of the sessions that ship a decoder; offline synthesis and the stored real-time audio | about 2 h | `sessions/asr_summary_sessions_by_type.csv`, `sessions/demo/` |

Expected:

- `control/asr_summary_control.csv`: `neural` median sentence WER 0.333 (pooled 0.410, median PER 0.375, 16 % of
  sentences fully correct); `stethoscope` 1.0; `median_wer_null` 1.0.
- `sessions/asr_summary_sessions_by_type.csv`, rows `Evaluation trial` (n = 964): `neural` median WER 0.500,
  sentence pairs 0.533, pooled 0.572, median PER 0.455; `closedloop` 0.500 / 0.500 / 0.575 / 0.450; null 1.0.

`$PY -m speechdec.b2v.evaluate <dir> <manifest> --summary-only` recomputes the summaries from an existing
`asr_*.csv` without running Whisper.

## Checking a reproduction

`results/` in this repository holds the tables of the original runs. After re-running any part into another
`SPEECHDEC_RESULTS` directory, compare the CSV files, or run `$PY -m speechdec.analyze` there and diff
`summary_tables.md` against the committed one.

Status of this code version (after the reorganisation of the repository): 

| Part | Check on the reorganised code | Outcome |
|---|---|---|
| Podcast | targets, alignment and neural arrays regenerated from the raw data; ridge (2 participants, 4 targets), conv + BiGRU (1 participant, mel), averaging (all) re-run | identical to the committed results |
| LibriBrain | full pipeline re-run: download, groups, `VERIFY_OK`, all 18 trainings | k = 100: 0.582 ± 0.037 (committed 0.604 ± 0.035); k = 10: 0.160 (0.153); shuffled labels 0.042 (0.038). Training is not bit-reproducible on GPU; the difference is within seed-to-seed variation |
| Dutch sEEG | official scripts and decoder comparison re-run for all participants | identical (0.694; 0.692 / 0.712 / 0.748) |
| T15 | control experiment and two of the nine sessions (days 193, 195) re-synthesized and re-transcribed | identical word error rates |
| HB02 | not re-run: the data host refused scripted downloads at the time | only imports and documentation changed in this code; summaries recomputed from the stored transcripts are identical |
| Environment scripts | `setup_env.sh`, `setup_env_dutch.sh`, `setup_env_b2v.sh` run from scratch | all three succeed |

Known external issue: the Podcast `prep` stage fetches the Harvard-Oxford atlas through `nilearn` from nitrc.org,
which at the time of writing answered scripted requests with a web page. If that step fails, the script prints a
warning and skips only the two electrode-subset runs (`ridge_aud*`, `ridge_nonaud*`, figure 4).

## Not covered here

The following experiments are documented in REPORT.md and their code is in the repository, but they are not part
of the reproduction above:

| Experiment | Report | How to run |
|---|---|---|
| Griffin–Lim resynthesis of the Podcast decoding and its word error rate | section 4 | `bash scripts/run_podcast.sh resynth` |
| Audible Dutch demo: Whisper and ESTOI evaluation | section 6 | `bash scripts/run_dutch.sh demo` |
| T15 decoder architecture retrained on Podcast, HB02 and LibriBrain | section 9 | `bash scripts/run_t15dec.sh` |
| LibriBrain tutorial model (first attempt) | section 5 | `$PY -m speechdec.libribrain.tutorial_baseline <data_dir> <out.json>` |

## Data and code credits

- Podcast ECoG: Zada et al. 2025, OpenNeuro ds005574.
- LibriBrain: Özdogan et al. 2025; data loader and reference configuration from the `pnpl` package and
  `neural-processing-lab/libribrain-experiments`.
- SingleWordProductionDutch: Verwoert et al. 2022; official code `neuralinterfacinglab/SingleWordProductionDutch`.
- HB02: Chen et al. 2024, Mendeley Data doi:10.17632/fp4bv9gtwk.2.
- T15: Wairagkar et al. 2025, Dryad doi:10.5061/dryad.2280gb64f; decoders and inference utilities from
  `Neuroprosthetics-Lab/brain-to-voice-2025`; vocoder `xiph/LPCNet`.
- Pretrained models: wav2vec 2.0 base, HuBERT base, Whisper (small, large-v3-turbo), Vocos (`charactr/vocos-mel-24khz`),
  Charsiu phoneme aligner (`charsiu/en_w2v2_ctc_libris_and_cv`).

Full references are in REPORT.md, section 12.

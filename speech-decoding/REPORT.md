# Decoding speech from brain recordings: what can be recovered, and from which signals

Weiyu Chen · December 2026

Code and reproduction steps: [README.md](README.md). All numbers in this report are in
[results/summary_tables.md](results/summary_tables.md), [results/t15dec_comparison.md](results/t15dec_comparison.md)
and the CSV / JSON files under [results/](results/).

## 1. Summary

**Question.** Can speech be reconstructed from brain signals well enough for a listener to understand it, and if
not, where does it break?

**Answer.** Of five public datasets, only the one recorded with intracortical microelectrode arrays in a person
with ALS attempting to speak (T15, Wairagkar et al. 2025) yields intelligible synthesized speech: on 964 held-out
open-vocabulary sentences, the median word error rate of an automatic transcription is 50 %, the same as for the
audio produced by the authors' real-time system (the paper reports 43.75 % for human listeners). Clinical ECoG,
sEEG and MEG carry enough information to identify which 3-second clip was heard or which of 50 words was spoken,
but phonetic detail in a single trial is too weak, and the reconstructed audio is not understood.

| Dataset | Signal and task | What can be decoded | Intelligible audio? |
|---|---|---|---|
| Podcast ECoG | clinical ECoG, 9 patients listening to a 30-min podcast | which 3-s segment was heard: top-10 of 600 = 0.69–0.78 (chance 0.017) | no: Whisper word error rate 0.99 |
| LibriBrain MEG | MEG, 1 listener, 52 h of audiobooks | phonemes after averaging 100 tokens: balanced accuracy 0.604 of 39 classes (single token 0.050, chance 0.026) | not attempted |
| Dutch sEEG | sEEG, 10 patients reading 100 words aloud | spectrogram correlation 0.69–0.75; word identity weakly above chance | audible, but 0 of 1000 words recognised |
| HB02 ECoG | 128-electrode ECoG, 1 patient saying 50 nouns | which of 50 words: 21 % top-1 (chance 2 %); reconstructions beat a control in 2- and 4-alternative tests | no: 50-way choice at chance |
| T15 | 256 intracortical electrodes, 1 person with ALS attempting sentences | open-vocabulary sentences | **yes: median word error rate 50 %** (control 100 %) |

Other findings:

1. **Pretrained speech representations are usually easier targets than the mel spectrogram, but it depends on the
   layer** (Podcast ECoG, section 4). The gain comes mostly from the geometry of the retrieval space: the phoneme
   information read out from the decoded representation is the same for every target.
2. **Phoneme information is present but buried in noise** (section 5). Averaging k tokens of the same phoneme
   raises accuracy steadily in both MEG and ECoG while the controls stay at chance.
3. **A non-linear decoder mainly helps through the contrastive loss** (section 4).
4. **Swapping in the decoder that works on T15 does not make the other datasets intelligible** (section 9).
5. **Reproductions.** Three published results were reproduced: Verwoert et al. 2022 (mean spectral correlation
   0.694), the LibriBrain phoneme reference model (0.604 vs "over 60 %"), and the T15 brain-to-voice synthesis.

The datasets differ in signal type, task (listening vs speaking), participant, amount of data and vocabulary all
at once, so this work shows where intelligibility appears, not which single factor produces it (section 10).

## 2. Approach

Each step was chosen to answer the question left open by the previous one.

| Step | Dataset | Signal | Participants | Task | Data per person | Question |
|---|---|---|---|---|---|---|
| 1 | Podcast ECoG (Zada et al. 2025) | clinical ECoG, high-gamma | 9 epilepsy patients | listening to a 30-min English podcast | about 18 min of training data | What can be decoded from single trials? Can the audio be rebuilt? |
| 2 | LibriBrain MEG (Özdogan et al. 2025) | MEG, 306 channels | 1 healthy adult | listening to English audiobooks | 52 h | Are phonemes missing from the signal, or hidden by noise? |
| 3 | SingleWordProductionDutch (Verwoert et al. 2022) | sEEG | 10 epilepsy patients | reading 100 Dutch words aloud | about 5 min | Does speech production give audible reconstructions? |
| 4 | HB02 (Chen et al. 2024) | ECoG, 128 electrodes | 1 epilepsy patient | saying 50 English nouns | 372 trials | Can single English words be reconstructed? |
| 5 | T15 (Wairagkar et al. 2025) | 4 Utah arrays, 256 electrodes | 1 person with ALS | attempting to say sentences | months, thousands of trials | Does the same evaluation detect intelligibility where the literature reports it? |

**Controls.** Every dataset has a condition in which brain signal and content do not match: the neural data
shifted by 15 minutes, training labels shuffled, or the output scored against the cue of a different trial. Only
results clearly above their control are counted.

**Intelligibility.** Reconstructed audio is judged by an automatic speech recogniser (Whisper), never by the
author's ear: free transcription for sentences, and for single words also a forced choice among the vocabulary.
HB02 and T15 use the same model (Whisper large-v3-turbo), so they can be compared directly.

## 3. Signal processing

Every experiment is a chain of digital signal processing steps around a learned decoder:
neural recording → band-limited amplitude features at a low frame rate → decoder → speech features → waveform.
This section describes the chain; the code is in [speechdec/dsp.py](speechdec/dsp.py) and the preparation scripts
of each dataset.

### 3.1 Neural front end: from field potentials to high-gamma features

Speech-related activity in ECoG and sEEG is carried by the amplitude of the high-gamma band (70–170 Hz), not by
the waveform itself. The feature extraction is therefore amplitude demodulation:

![High-gamma signal chain](results/figures/fig_dsp_highgamma.png)

*Figure 1. The high-gamma chain on one sEEG channel (Dutch dataset, participant 6). (a) Effective magnitude
response of the filter cascade. (b) Power spectrum before and after filtering; the raw spectrum falls roughly as
1/f and has mains harmonics at 50, 150 and 250 Hz. (c) Ten seconds of word production: microphone, raw sEEG,
high-gamma envelope with the 50-ms window means used as decoder input, and a 0.25-s zoom. The channel is the one
whose high-gamma amplitude follows the speech energy best (r = 0.60 over the session); it was selected for
illustration.*

1. **Detrend**, then **band-pass 70–170 Hz** with a 4th-order Butterworth IIR design. The filter is applied forward
   and backward (`sosfiltfilt`), which cancels the phase response, so the envelope is not delayed relative to the
   audio, and squares the magnitude response (Figure 1a). Second-order sections keep the narrow filters
   numerically stable.
2. **Band-stop filters at 98–102 and 148–152 Hz** remove the mains harmonics that fall inside the pass band (the
   Dutch data were recorded on a 50-Hz grid; Figure 1b).
3. **Hilbert transform.** The magnitude of the analytic signal is the instantaneous amplitude of the band-limited
   signal (Figure 1c, bottom). The FFT length is padded to a fast size.
4. **Window averaging and decimation.** The envelope is averaged over 50-ms windows centred on the output frames.
   The moving average is a low-pass filter (first spectral null at 20 Hz), which limits aliasing when the rate
   drops from 1024 Hz to about 100 Hz.

The other datasets enter the chain at different points:

| Dataset | Input as distributed | Processing done here | Decoder input |
|---|---|---|---|
| Dutch sEEG | raw sEEG at 1024 Hz, audio at 48 kHz | steps 1–4 above | 50-ms window means every 10 ms (official) or every 10.7 ms (vocoder frames), ±4 context frames |
| Podcast ECoG | high-gamma envelope at 512 Hz (70–200 Hz band-pass + Hilbert, notch-filtered, by the dataset authors) | anti-aliased resampling to 50 Hz; per-channel scaling; z-scoring inside each fold; clipping at ±10 SD | 50 Hz, lags from −80 to +600 ms |
| HB02 ECoG | high-gamma at 125 Hz, audio at 16 kHz | z-scoring with training-trial statistics | 125 Hz, 1-s windows around speech onset |
| LibriBrain MEG | 306 channels at 250 Hz (Maxwell-filtered, notch-filtered, band-passed, downsampled by the authors) | z-scoring with training-set statistics; clipping at ±10 SD; 0.5-s windows after phoneme onset | 125 samples × 306 channels |
| T15 | spike-band power and threshold crossings of 256 electrodes in 10-ms bins | none (the authors' features and decoders are used as they are) | 600-ms sliding window, 512 features |

### 3.2 Speech targets: from waveform to frames

The decoders predict speech features at the neural frame rate, so the audio has to be brought to the same clock.

- **Sample-rate conversion.** Audio is resampled with band-limited (windowed-sinc or polyphase) interpolation:
  48 kHz → 24 kHz (Dutch), 16 kHz → 24 kHz (HB02), 30 kHz → 16 kHz for the T15 stethoscope microphone
  (`resample_poly`, up 8 / down 15).
- **Mel spectrogram.** Short-time Fourier transform (Podcast: 25-ms Hann window, 400-point FFT, hop 320 samples
  at 16 kHz = one frame per 20 ms), then a mel filterbank (80 triangular filters, 0–8 kHz) and a logarithm. The hop
  is chosen so that the frame rate equals the neural frame rate (50 Hz). For the neural vocoder the target is its
  own 100-band log-mel at 24 kHz with hop 256 (93.75 Hz); for HB02 it is linearly interpolated onto the 125-Hz
  neural grid and back.
- **Learned representations.** wav2vec 2.0, HuBERT and the Whisper encoder all produce one vector per 20 ms, the
  same 50-Hz clock. The 30-minute stimulus is processed in 20-s chunks with 5-s margins so that no frame is
  computed at a chunk edge.
- **Phoneme labels.** The dataset has word timing only. Phoneme boundaries inside each word come from CTC forced
  alignment with a wav2vec 2.0 phoneme recogniser.

### 3.3 Decoders as filters

- **Time-lagged ridge regression** is a multichannel FIR filter estimated by regularised least squares (a Wiener
  filter): the prediction at time t is a weighted sum of every electrode at 18 lags from −80 to +600 ms (the
  cortical response follows the sound during listening). The lagged design matrix is eigendecomposed once per
  fold, so the solutions for all penalties and all 41 targets cost one matrix product each.
- **Conv + BiGRU network.** A 1×1 convolution over electrodes, five residual dilated convolutions (dilations
  1–16), a bidirectional GRU and a linear output. Losses: mean squared error, a contrastive loss over 3-s segments
  (Défossez et al. 2023), or cross-entropy for phonemes.
- **Regression low-pass filters the output.** A least-squares predictor outputs the conditional mean, which
  smooths the spectrogram in time: in the Dutch demo the frame-to-frame variation of the decoded mel is 40 % of
  that of real speech. Variance matching and unit selection were tested as remedies (section 6).

### 3.4 Back to a waveform

| Vocoder | Principle | Used for |
|---|---|---|
| Griffin–Lim | pseudo-inverse of the mel filterbank, then iterative phase estimation that makes the STFT consistent (60 iterations) | Podcast resynthesis; the official Dutch pipeline |
| Vocos | neural network that predicts STFT magnitude and phase, followed by an inverse STFT; 24 kHz | Dutch demo, HB02 |
| LPCNet | source–filter model: 18 Bark-scale cepstral coefficients define the spectral envelope (converted to linear-prediction coefficients), 2 pitch parameters drive the excitation, which a small recurrent network generates sample by sample; 16 kHz, 10-ms frames | T15 |

In every case the **true** features are also passed through the same vocoder ("ceiling"). This separates what the
vocoder loses from what the decoder loses: Vocos keeps intelligibility almost intact (ESTOI 0.95; Whisper
recognises 76 % of the HB02 words against 78 % in the original recordings), so in sections 6 and 7 the vocoder is
not the bottleneck.

### 3.5 Averaging and signal-to-noise ratio

If a response is the same on every repetition and the noise is independent, averaging k repetitions keeps the
signal and divides the noise amplitude by √k. Section 5 uses this as a measurement tool: if phoneme information is
present but below the single-trial noise floor, classification accuracy must rise with k, and it does.

### 3.6 Evaluation

- **Spectral correlation**: Pearson r per mel band between decoded and true spectrogram, averaged over bands.
  Easy to compute but dominated by the speech / silence envelope (section 7.4).
- **Segment identification**: the decoded 3-s segment is compared with all 600 true segments by cosine
  similarity; top-10 accuracy.
- **STOI / ESTOI**: correlation of short-time band envelopes between reference and decoded audio.
- **Automatic transcription**: Whisper word error rate against the cue, phoneme error rate after
  grapheme-to-phoneme conversion, and forced choice among the vocabulary from the recogniser's log-probabilities.

## 4. Podcast ECoG: the segment can be identified, phonemes cannot, the audio is not understood

**Data.** Nine patients each listened to the same 30-minute podcast; 72–235 electrodes per patient. Five
contiguous blocks give 5-fold cross-validation: three blocks (about 18 min) for training, one for
hyper-parameters, one for testing, with 5-s gaps between blocks.

**Targets** at 50 Hz: (A) 80-band log-mel; (B) frame-wise phoneme labels (39 phonemes + silence); (C) the hidden
states of wav2vec 2.0 base, HuBERT base and the Whisper-small encoder (13 layers each).

**Metrics.** Pearson r; identification of the 3-s segment among all 600 segments of the recording from
out-of-fold predictions; and a phoneme read-out that is independent of the target space: a linear probe trained
on the true representation is applied to the decoded one, and balanced 39-way accuracy is reported.

![Podcast main comparison](results/figures/fig1_main.png)

Ridge regression, mean ± s.e.m. over 9 participants:

| Target | Pearson r | Segment top-10 | Phoneme read-out | Read-out from the true representation |
|---|---|---|---|---|
| mel (A) | 0.371 ± 0.026 | 0.488 ± 0.059 | 0.033 ± 0.002 | 0.148 |
| phoneme (B) | 0.054 ± 0.006 | 0.262 ± 0.047 | 0.037 ± 0.003 | 1.000 |
| HuBERT layer 1 (C) | 0.123 ± 0.010 | 0.637 ± 0.079 | 0.044 ± 0.004 | 0.376 |
| HuBERT layer 9 (C) | 0.123 ± 0.009 | 0.501 ± 0.058 | 0.043 ± 0.003 | 0.664 |
| wav2vec 2.0 layer 7 (C) | 0.103 ± 0.008 | 0.523 ± 0.067 | 0.042 ± 0.003 | 0.657 |
| Whisper layer 12 (C) | 0.100 ± 0.009 | 0.730 ± 0.073 | 0.042 ± 0.004 | 0.699 |
| control: brain shifted by 15 min | ≤ 0.006 | 0.003–0.021 | 0.026 | — |

Chance: segment top-10 0.017, phoneme read-out 0.026. Pearson r is not comparable across targets.

Segment top-10 by decoder:

| Target | Ridge | Network, regression / cross-entropy | Network, contrastive |
|---|---|---|---|
| mel | 0.488 | 0.523 | 0.694 |
| phoneme | 0.262 | 0.386 | — |
| HuBERT layer 1 | 0.637 | 0.589 | 0.750 |
| HuBERT layer 9 | 0.501 | 0.511 | 0.749 |
| wav2vec 2.0 layer 7 | 0.523 | 0.494 | 0.748 |
| Whisper layer 12 | 0.730 | 0.727 | 0.779 |

- **The segment can be identified.** The best participants exceed 0.9; the misaligned control is at chance.
- **Target matters for retrieval, not for phonemes.** HuBERT layer 1 and Whisper layer 12 beat mel (p = 0.004,
  Wilcoxon, n = 9); HuBERT layer 9 and wav2vec 2.0 layer 7 do not. The phoneme read-out is 0.03–0.05 for every
  target and decoder.
- **The contrastive loss is what helps.** With a regression loss the network matches ridge on retrieval; with the
  contrastive loss every continuous target reaches 0.69–0.78 (p ≤ 0.008 vs ridge) and the targets become nearly
  equal.

### Layer sweep

![Layer sweep](results/figures/fig2_layers.png)

The probe ceiling rises with depth, so deeper layers are more phonetic, but the phoneme read-out after decoding
is flat (0.040–0.045). Retrieval is best near layer 1 and drops in the last layers of wav2vec 2.0 and HuBERT. The
last Whisper layer is an exception that remains after removing each segment's mean and is absent in the control;
no mechanism was identified.

### Amount of data

![Data amount](results/figures/fig3_data_amount.png)

| Segment top-10 | 3 min | 6 min | 12 min | 18 min |
|---|---|---|---|---|
| mel | 0.324 | 0.377 | 0.435 | 0.488 |
| HuBERT layer 1 | 0.296 | 0.401 | 0.547 | 0.637 |
| HuBERT layer 9 | 0.239 | 0.356 | 0.468 | 0.501 |
| Whisper layer 12 | 0.374 | 0.549 | 0.677 | 0.730 |

The advantage of pretrained targets grows with data instead of shrinking; with 3 minutes mel is as good as most
of them. No curve has saturated at 18 minutes.

### Electrodes

![Electrode subsets](results/figures/fig4_electrodes.png)

Each participant has 2–21 electrodes over auditory cortex (superior temporal gyrus, Heschl's gyrus, planum
temporale / polare). These alone keep most of the performance (mel 0.43 vs 0.49). The remaining electrodes are
also far above chance (0.34), but the atlas is coarse, so this does not show speech information outside auditory
areas.

### Resynthesis (negative result)

Decoded mel → Griffin–Lim → Whisper-small:

| Condition | Word error rate |
|---|---|
| original audio | 0.364 |
| true mel through the same vocoder (ceiling) | 0.447 |
| ridge, mean / best participant | 0.990 / 0.989 |
| network, mean / best participant | 0.988 / 0.986 |
| time-averaged mel (no information) | 0.990 |

The decoded audio is as unintelligible as a signal that carries no information. (The original audio scores 0.36
because of music, overlapping speakers and transcript normalisation; only differences matter. ESTOI is 0.03 even
for the ceiling, so it did not work in this pipeline and is not used.)

## 5. Phoneme information is there, but needs averaging

**Method.** Classify the phoneme from the response to one token; at test time average the responses to k tokens
of the same phoneme first (section 3.5). Grouping requires the true labels, so this measures information, it is
not a usable decoder.

- **LibriBrain MEG.** Reproduction of the reference model with the authors' configuration: all 52 h, 0.5-s
  windows, official network, Adam (2.5e-4), batch 256, 30 epochs, model selection on validation loss. The official
  loader reads one window at a time from disk; it was replaced by a loader that streams each run through the GPU,
  checked sample by sample against the original (identical counts and labels; values equal to float16 precision).
- **Podcast ECoG.** A linear classifier on five 100-ms bins of high-gamma after phoneme onset, same folds as in
  section 4.

![Averaging](results/figures/fig5_averaging.png)

| Tokens averaged (k) | LibriBrain MEG (52 h; 10 seeds) | Podcast ECoG (18 min; mean of 9) |
|---|---|---|
| 1 | 0.050 | 0.040 |
| 10 | 0.153 | 0.075 |
| 50 | — | 0.158 (best participant 0.378) |
| 100 | **0.604 ± 0.035** (paper: "over 60 %") | — |
| control | shuffled training labels: 0.038 | brain shifted by 15 min: 0.023 |

Balanced accuracy over 39 phonemes; chance 0.026.

- **The reproduction succeeds**: 0.604 at k = 100. Macro-F1 is 0.566; the competition's 60.39 % was measured on a
  private hold-out with a class-weighted loss, so it is of the same order but not a digit-for-digit match.
- **The information is in the signal**: accuracy rises with k in both datasets, the controls do not.
- **Single trials stay near chance** even with 52 hours of data, so in listening tasks with MEG or sparse clinical
  electrodes the limit is single-trial signal-to-noise ratio.
- A first attempt with the competition's tutorial model (one 1×1 convolution, 9 of the 88 runs) reached only
  0.085 macro-F1 at k = 100; that model is a teaching example, not the reference model.

## 6. Dutch sEEG word production: reproduction and an audible demo

**Reproduction.** The official scripts of Verwoert et al. 2022, unmodified, on the official data (high-gamma as
in section 3.1 → PCA → linear regression → 23-band log-mel; 10-fold cross-validation):

| | Mean spectral correlation over 10 participants |
|---|---|
| official scripts | 0.694 (range 0.520–0.862) |
| PCA(50) + least squares, re-implemented | 0.692 |
| ridge regression on all features | 0.712 |
| two-layer MLP | 0.748 |

All pairwise differences are significant (p ≤ 0.004, Wilcoxon, n = 10). The values were not compared number by
number with the figure in the paper.

**Audible demo.** The same high-gamma features, with the 100-band mel of the Vocos vocoder as target:

![Dutch spectrograms](results/demo/demo1_dutch_spectrograms_best.png)

![Dutch summary](results/demo/demo2_dutch_summary.png)

| Condition | Spectral correlation | Words recognised by Whisper | ESTOI | Word among 100, top-5 (chance 0.05) |
|---|---|---|---|---|
| original recording | — | 33.3 % | — | — |
| true mel → vocoder (ceiling) | 1 | 31.6 % | 0.946 | — |
| ridge | 0.623 | 0 % | 0.025 | 0.090 |
| MLP | 0.660 | 0 % | 0.025 | 0.107 |
| MLP + unit selection | 0.636 | 0 % | 0.026 | 0.112 |

- **Audible, not intelligible.** The decoded speech has the right timing, duration, loudness contour and coarse
  spectral shape (best participant r = 0.80), but Whisper recognises none of the 1000 decoded words.
- **The vocoder is not the bottleneck** (ceiling row).
- **Word identity is weakly present**: matching each decoded spectrogram against the 100 true ones gives top-5
  0.09–0.11 (pooled p < 0.001; 8–10 of 10 participants above chance). Word length may contribute.
- **Unit selection** (replacing each decoded frame by the nearest real training frame) restores sharp spectra and
  sounds more speech-like, but the words are still wrong. Variance matching and nearest-neighbour search in neural
  space, both fixed in advance, did not help either.
- **Not checked: acoustic contamination.** In production data the microphone signal can leak into the recording
  (Roussel et al. 2020), and the fundamental frequency of a male voice lies inside the 70–170 Hz band.

![Podcast example](results/demo/demo3_podcast_ecog.png)

For comparison, the Podcast decoding follows the presence and envelope of speech but shows no phonetic detail.

## 7. HB02: single English words

**Data.** One patient, 128 active ECoG electrodes, 372 trials: 50 nouns, each said 6–8 times across five tasks.
Official split: the last 50 trials are the test set (49 usable). Every test word also occurs in training, so this
measures recognition of known words.

![HB02 summary](results/hb02/hb02_2_summary.png)

### 7.1 Classifying the word: ten times chance

Linear classifier on time-binned high-gamma; number of bins, window length and penalty are chosen by inner
cross-validation.

| Evaluation | Top-1 | Top-5 |
|---|---|---|
| 5-fold nested cross-validation (371 trials) | **21.0 %** | 46.1 % |
| official test set (49 trials) | 16.3 % | 36.7 % |
| chance | 2 % | 10 % |

A conv + BiGRU classifier reaches only 12.4 % in the same cross-validation.

### 7.2 Reconstructing the audio: the 50-way choice is at chance

![HB02 spectrograms](results/hb02/hb02_1_spectrograms.png)

| Method | Uses word labels | 50-way forced choice | Free transcription |
|---|---|---|---|
| original recording | — | 92 % | 78 % |
| true mel → vocoder (ceiling) | — | 92 % | 76 % |
| frame-wise ridge | no | 2 % | 0 % |
| frame-wise conv + BiGRU, 5-seed ensemble | no | 2 % | 0 % |
| frame-wise T15-style transformer (section 9) | no | 4 % | 0 % |
| classify the word, then play the participant's own training recording of it | yes | 16 % | 12 % |

The last row is understandable, but it is classification plus playback: its accuracy equals the classifier's.

### 7.3 Two- and four-alternative tests: above the control

The reconstruction literature usually reports tests with few alternatives. The 50-way ranks were converted to
expected 2- and 4-alternative accuracy (a post-hoc analysis). Whisper prefers some words regardless of the audio:
scoring the original recording against a wrong word already gives about 65 % in the 2-alternative test, so the
reference is that control, not 50 %.

| Method | 2 alternatives | control | p (one-sided Wilcoxon, n = 48) | 4 alternatives | control |
|---|---|---|---|---|---|
| original recording | 0.986 | 0.641 | < 0.001 | 0.969 | 0.318 |
| frame-wise conv + BiGRU | 0.727 | 0.657 | 0.024 | 0.455 | 0.348 |
| frame-wise T15-style transformer | 0.747 | 0.645 | 0.004 | 0.504 | 0.350 |
| frame-wise ridge | 0.665 | 0.657 | 0.38 | 0.365 | 0.352 |
| classify, then play back | 0.781 | 0.653 | 0.002 | 0.554 | 0.339 |

Both network reconstructions beat the control without using word labels, and they do not differ from each other
(p = 0.27 and 0.10, paired over words). No correction for multiple comparisons was applied.

### 7.4 Spectral correlation cannot be compared across papers

Computed as in Chen et al. 2024 (who report 0.806; whole spectrogram of each trial flattened), the frame-wise
reconstruction scores 0.917, and the average spectrogram of the other trials, which uses no brain signal at all,
scores 0.902. The measure mostly reflects the fixed shape of a word-length spectrogram.

### 7.5 Where this stands in the literature

| Study | Signal and participants | Material | Intelligibility | Chance |
|---|---|---|---|---|
| Herff et al. 2019 | ECoG, epilepsy | words | listeners, 4 alternatives: 66.1 % | 25 % |
| Berezutskaya et al. 2023 | high-density ECoG, epilepsy, 12 words × 10 | words | listeners, 2 alternatives: median 58–67 % | 50 % |
| Akbari et al. 2019 | auditory-cortex ECoG, listening | digits | listeners: 75 % | 10 % |
| Anumanchipalli et al. 2019 | ECoG, epilepsy | sentences | transcription from 25- / 50-word pools: median WER 31 % / 53 % | — |
| Metzger et al. 2023 | 253-channel ECoG, 1 person with paralysis | sentences | free transcription, median WER 8.2 % (50 sentences) to 54.4 % (1024 words) | — |
| Wairagkar et al. 2025 | 256 intracortical electrodes, ALS | sentences, instantaneous | 6 alternatives: 94 %; free transcription, median WER 43.75 % | 17 % |

Published reconstructions from the same kind of data as HB02 (epilepsy patients, tens to hundreds of single-word
trials) are also only above chance in tests with few alternatives; 0.73–0.75 against a control of 0.65 is in that
range. Open-vocabulary speech that is understood in free transcription comes from chronically implanted
participants with large amounts of data.

## 8. T15: reproducing intelligible synthesis

**Data.** Wairagkar et al. 2025: four Utah arrays (256 electrodes) in the left ventral precentral gyrus of a man
with ALS, who attempts to say sentences shown on a screen, one word at a time.

**Method.** No model was trained. The authors' decoders map a 600-ms window of neural features to 20 LPCNet
features every 10 ms; LPCNet turns them into 16-kHz audio (section 3.4). The decoder of each evaluation session
was trained on earlier sessions only. The audio is transcribed with Whisper large-v3-turbo and compared with the
cue (word and phoneme error rate). Control: the transcript is scored against the cue of another trial.

### 8.1 Control experiment: the voice comes from the brain, not from residual speech

On day 482 the authors recorded 10 blocks of 24 sentences from a 50-word vocabulary; each block is decoded by a
model that never saw it. A stethoscope microphone recorded the participant's residual vocalisation.

![T15 control](results/b2v/control/demo/wer_control.png)

| Audio (240 sentences) | Median WER | Pooled WER | Median PER | Sentences fully correct |
|---|---|---|---|---|
| synthesized from neural activity | **33.3 %** | 41.0 % | 37.5 % | 16.2 % |
| residual speech (stethoscope) | 100 % | — | — | 0 % |
| control: scored against another sentence | 100 % | — | — | — |
| paper (30 sentences, human listeners) | 43.6 % | — | 37.1 % | — |

The median WER of the ten blocks is 29–55 %.

### 8.2 Main evaluation: 964 open-vocabulary sentences

Eight sessions (days 172–195), 964 evaluation trials (the paper counts 956). The dataset also stores the audio
synthesized in real time during the experiment, scored here in the same way.

![T15 sessions](results/b2v/sessions/demo/wer_sessions.png)

| Audio (964 sentences) | Median WER | Median WER of sentence pairs | Pooled WER | Median PER | Fully correct |
|---|---|---|---|---|---|
| synthesized offline here | **50.0 %** | 53.3 % | 57.2 % | 45.5 % | 6.2 % |
| authors' real-time audio | 50.0 % | 50.0 % | 57.5 % | 45.0 % | 4.8 % |
| control: scored against another sentence | 100 % | — | — | — | — |
| paper (human listeners) | 43.75 % | — | — | — | — |

- The median WER per session is 43–63 %. Pairs of consecutive sentences are scored as in the paper, to avoid the
  coarse WER steps of short sentences.
- Other trial types: preliminary evaluation on day 110, 40 %; mimed (silent) speech, 60 %; free responses, 67 %;
  spelling, 100 % (Whisper is not suited to single letters).
- Typical errors keep the sentence frame and miss a content word: "give me a call when you have the time" is
  transcribed exactly; "i love this music very much" becomes "i love this amazing bear".

**Conclusions.** (1) The offline synthesis matches the authors' real-time audio, so the pipeline is reproduced.
(2) The 6-point gap to the paper is most likely machine versus human transcription; this was not tested with
listeners. (3) The evaluation is sensitive: the same recogniser that finds no words in the HB02 reconstructions
recovers about half the words here.

## 9. The T15 decoder on the other datasets (negative result)

The T15 decoder was ported from Keras to PyTorch ([speechdec/t15dec/voiceformer.py](speechdec/t15dec/voiceformer.py))
with the original architecture (per-recording input layers, 8 transformer blocks, 600-ms window, one output
frame per window), initialisation and training recipe (Huber loss, Adam 5e-4, batch 1024, noise / offset /
random-walk augmentation), and trained on the other datasets with their data, splits, metrics and controls
unchanged.

| Dataset | Metric | Original decoder | T15-style decoder | Better? |
|---|---|---|---|---|
| Podcast | segment top-10, contrastive loss, 5 targets | conv + BiGRU 0.69–0.78 | 0.51–0.78 | no (worse for mel and HuBERT layer 9, p < 0.05) |
| Podcast | segment top-10, regression on HuBERT / wav2vec 2.0 / Whisper | 0.49–0.73 | training collapsed to a constant output | no |
| Podcast | phoneme read-out | 0.032–0.051 | 0.028–0.041 | no |
| Podcast | resynthesis WER | 0.99 | 0.99 | no |
| LibriBrain | k = 100, 10 seeds | official CNN 0.604 | 0.572 | no (p = 0.045) |
| LibriBrain | k = 10 / single token | 0.153 / 0.050 | 0.156 / 0.037 | no |
| HB02 | word classification, top-1 / top-5 | linear 21.0 % / 46.1 % | 12.4 % / 36.9 % | no |
| HB02 | reconstruction, 2 / 4 alternatives | conv + BiGRU 0.727 / 0.455 | 0.747 / 0.504 | no significant difference (p = 0.27 / 0.10) |

- **Collapse.** With a regression loss on 768-dimensional model features, four trainings collapse within about 40
  steps: all 512 units of the last ReLU layer die and the output becomes constant. A diagnostic run traced this to
  the zero-bias (Keras-default) initialisation: with weak signals, predicting the mean is the fastest way to lower
  the loss. The original settings were kept, because changing them after seeing the result would be selecting
  the method on the test outcome.
- **Correction.** A first port lacked the last LayerNorm of each block and used PyTorch's default initialisation.
  It suggested an improvement on HB02 (2 alternatives 0.78, p = 0.005) that disappeared after the port was fixed.
  Only the corrected results are reported.
- **Conclusion.** The decoder that is intelligible on T15 gives no gain on clinical ECoG or MEG. The decoder alone
  does not cross the threshold; this does not show that the decoder is unimportant for T15.

## 10. Discussion

| | Podcast ECoG | LibriBrain MEG | Dutch sEEG | HB02 ECoG | T15 |
|---|---|---|---|---|---|
| Task | listening | listening | reading words aloud | saying words | attempting sentences |
| Decodable | which segment | phonemes after averaging 100 tokens | spectrogram envelope | which of 50 words (21 %) | open-vocabulary sentences |
| Single-trial detail | phonemes near chance; WER 0.99 | 0.05 (chance 0.026) | 0 of 1000 words recognised | 50-way at chance; 2 alternatives above control | **intelligible: median WER 50 %** |

1. **Between "information is present" and "speech is understood" lies a threshold.** Listening data contain
   phoneme information that appears only after averaging tens to hundreds of tokens. Production data from clinical
   electrodes allow word classification and coarse spectral reconstruction, but not recognisable words.
2. **The clinical-electrode results match the published range** (section 7.5).
3. **The data that cross the threshold share three properties**: intracortical electrodes in speech motor cortex,
   attempted speech, and months of data from one person.

**What cannot be concluded.** These factors change together, so their contributions cannot be separated here. The
T15 result uses the authors' trained decoders; the decoders developed in this project have not been trained on
T15.

**Suggested next step.** Train ridge and conv + BiGRU decoders on T15 with an increasing number of sessions. If
they also become intelligible, the limit is the data rather than the algorithm, and the curve shows how much data
is needed.

## 11. Limitations

- **Evaluation.** Intelligibility is measured by machine transcription only. Whisper differs from human listeners
  on degraded speech and has word preferences (section 7.3).
- **Podcast.** Listening, not speaking; 30 minutes per participant; sparse and variable auditory coverage
  (segment top-10 ranges from 0.2 to 0.95 across participants). Phoneme labels come from automatic alignment and
  were not checked by hand. The network was run with one architecture, one set of hyper-parameters and one seed
  per fold. The four key layers were chosen after seeing the ridge results.
- **LibriBrain.** One participant; 98 test groups at k = 100; seed-to-seed standard deviation 0.03.
- **Dutch sEEG.** About 5 minutes per participant; no contamination check; no blind listening test.
- **HB02.** One participant, 49 test words; the 2- and 4-alternative analysis is post hoc and uncorrected; an early
  configuration of the frame-wise model was looked at once on the official test set (spectral correlation only).
- **T15.** Inference only. 964 evaluation trials here versus 956 in the paper; the paper's 90 human-rated
  sentences could not be matched to trials, so the comparison is not on identical sentences.
- **T15-style decoder.** Hyper-parameters are those tuned for T15. Early stopping on Podcast uses a patience of 3
  epochs instead of 10 to limit compute. The window position (HB02) and the augmentation switch (LibriBrain) were
  chosen on validation data.

## 12. References

- Akbari et al. 2019. Towards reconstructing intelligible speech from the human auditory cortex. *Sci Rep*.
- Anumanchipalli, Chartier & Chang 2019. Speech synthesis from neural decoding of spoken sentences. *Nature*.
- Baevski et al. 2020. wav2vec 2.0. *NeurIPS*. · Hsu et al. 2021. HuBERT. *IEEE/ACM TASLP*. · Radford et al. 2023. Whisper. *ICML*.
- Berezutskaya et al. 2023. Direct speech reconstruction from sensorimotor brain activity with optimized deep learning models. *J Neural Eng*.
- Chen et al. 2024. A neural speech decoding framework leveraging deep learning and speech synthesis. *Nat Mach Intell*. doi:10.1038/s42256-024-00824-8. Data: doi:10.17632/fp4bv9gtwk.2.
- Défossez et al. 2023. Decoding speech perception from non-invasive brain recordings. *Nat Mach Intell*. doi:10.1038/s42256-023-00714-5.
- Griffin & Lim 1984. Signal estimation from modified short-time Fourier transform. *IEEE TASSP*.
- Herff et al. 2019. Generating natural, intelligible speech from brain activity in motor, premotor, and inferior frontal cortices. *Front Neurosci*.
- Jensen & Taal 2016. An algorithm for predicting the intelligibility of speech masked by modulated noise maskers (ESTOI). *IEEE/ACM TASLP*.
- Landau et al. 2025. The 2025 PNPL competition: speech detection and phoneme classification in the LibriBrain dataset. arXiv:2506.10165.
- Metzger et al. 2023. A high-performance neuroprosthesis for speech decoding and avatar control. *Nature*.
- Özdogan et al. 2025. LibriBrain: over 50 hours of within-subject MEG to improve speech decoding methods at scale. Data: huggingface.co/datasets/pnpl/LibriBrain.
- Roussel et al. 2020. Observation and assessment of acoustic contamination of electrophysiological brain signals during speech production and sound perception. *J Neural Eng*.
- Siuzdak 2023. Vocos: closing the gap between time-domain and Fourier-based neural vocoders. · Valin & Skoglund 2019. LPCNet. *ICASSP*.
- Verwoert et al. 2022. Dataset of speech production in intracranial electroencephalography. *Sci Data*. doi:10.1038/s41597-022-01542-9. Data: osf.io/nrgx6.
- Wairagkar et al. 2025. An instantaneous voice synthesis neuroprosthesis. *Nature*. doi:10.1038/s41586-025-09127-3. Data: doi:10.5061/dryad.2280gb64f.
- Zada et al. 2025. The "Podcast" ECoG dataset for modeling neural activity during natural language comprehension. *Sci Data*. Data: OpenNeuro ds005574.

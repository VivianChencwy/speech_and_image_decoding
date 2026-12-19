## Podcast ECoG: main comparison (mean ± SEM over 9 subjects)

Metrics: r = mean Pearson r over target dimensions; top1/top10_pool = 3-s segment identification among all 600 segments (chance 0.0017 / 0.0167); top10_dm_pool = same after removing each segment's mean; acc_true / acc_pred = balanced 39-way phoneme read-out from the predicted representation (chance 0.0256); acc_true_m = 5-way manner class (chance 0.2); acc_ceil = read-out from the true representation.

### Ridge, six key targets
| target | r | top1_pool | top10_pool | top10_dm_pool | acc_true | acc_pred | acc_true_m | acc_ceil |
|---|---|---|---|---|---|---|---|---|
| mel | 0.371 ± 0.026 | 0.208 ± 0.045 | 0.488 ± 0.059 | 0.498 ± 0.057 | 0.033 ± 0.002 | 0.033 ± 0.001 | 0.219 ± 0.006 | 0.148 ± 0.000 |
| phoneme | 0.054 ± 0.006 | 0.096 ± 0.022 | 0.262 ± 0.047 | 0.321 ± 0.050 | 0.037 ± 0.003 | 0.035 ± 0.002 | 0.222 ± 0.006 | 1.000 ± 0.000 |
| hubert:1 | 0.123 ± 0.010 | 0.327 ± 0.080 | 0.637 ± 0.079 | 0.646 ± 0.073 | 0.044 ± 0.004 | 0.037 ± 0.003 | 0.235 ± 0.008 | 0.376 ± 0.000 |
| hubert:9 | 0.123 ± 0.009 | 0.192 ± 0.039 | 0.501 ± 0.058 | 0.466 ± 0.056 | 0.043 ± 0.003 | 0.036 ± 0.002 | 0.230 ± 0.007 | 0.664 ± 0.000 |
| wav2vec2:7 | 0.103 ± 0.008 | 0.229 ± 0.052 | 0.523 ± 0.067 | 0.619 ± 0.069 | 0.042 ± 0.003 | 0.038 ± 0.003 | 0.230 ± 0.007 | 0.657 ± 0.000 |
| whisper:12 | 0.100 ± 0.009 | 0.437 ± 0.086 | 0.730 ± 0.073 | 0.717 ± 0.066 | 0.042 ± 0.004 | 0.038 ± 0.003 | 0.230 ± 0.007 | 0.699 ± 0.000 |

### Ridge, brain and stimulus misaligned by 15 min (null)
| target | r | top1_pool | top10_pool | top10_dm_pool | acc_true | acc_pred | acc_true_m | acc_ceil |
|---|---|---|---|---|---|---|---|---|
| mel | 0.006 ± 0.004 | 0.001 ± 0.000 | 0.013 ± 0.002 | 0.016 ± 0.002 | 0.026 ± 0.001 | 0.026 ± 0.000 | 0.200 ± 0.001 | 0.148 ± 0.000 |
| phoneme | 0.000 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.001 | 0.021 ± 0.001 | 0.026 ± 0.001 | 0.026 ± 0.000 | 0.200 ± 0.001 | 1.000 ± 0.000 |
| hubert:1 | 0.001 ± 0.001 | 0.001 ± 0.000 | 0.006 ± 0.001 | 0.018 ± 0.002 | 0.026 ± 0.001 | 0.026 ± 0.000 | 0.200 ± 0.000 | 0.376 ± 0.000 |
| hubert:9 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.005 ± 0.001 | 0.017 ± 0.002 | 0.026 ± 0.001 | 0.027 ± 0.001 | 0.201 ± 0.001 | 0.664 ± 0.000 |
| wav2vec2:7 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.003 ± 0.001 | 0.015 ± 0.001 | 0.026 ± 0.001 | 0.027 ± 0.001 | 0.201 ± 0.001 | 0.657 ± 0.000 |
| whisper:12 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.009 ± 0.002 | 0.017 ± 0.002 | 0.026 ± 0.000 | 0.026 ± 0.000 | 0.201 ± 0.001 | 0.699 ± 0.000 |

### Conv+GRU network, regression loss (n subjects = 9)
| target | r | top1_pool | top10_pool | top10_dm_pool | acc_true | acc_pred | acc_true_m | acc_ceil |
|---|---|---|---|---|---|---|---|---|
| mel | 0.442 ± 0.030 | 0.254 ± 0.061 | 0.523 ± 0.076 | 0.573 ± 0.082 | 0.032 ± 0.003 | 0.034 ± 0.002 | 0.223 ± 0.007 | 0.148 ± 0.000 |
| hubert:1 | 0.173 ± 0.014 | 0.296 ± 0.087 | 0.589 ± 0.084 | 0.599 ± 0.087 | 0.041 ± 0.004 | 0.037 ± 0.004 | 0.229 ± 0.010 | 0.376 ± 0.000 |
| hubert:9 | 0.172 ± 0.013 | 0.211 ± 0.061 | 0.511 ± 0.072 | 0.507 ± 0.080 | 0.041 ± 0.004 | 0.036 ± 0.003 | 0.223 ± 0.007 | 0.664 ± 0.000 |
| wav2vec2:7 | 0.155 ± 0.013 | 0.213 ± 0.058 | 0.494 ± 0.079 | 0.578 ± 0.078 | 0.040 ± 0.003 | 0.036 ± 0.003 | 0.222 ± 0.006 | 0.657 ± 0.000 |
| whisper:12 | 0.152 ± 0.013 | 0.420 ± 0.089 | 0.727 ± 0.078 | 0.701 ± 0.077 | 0.046 ± 0.005 | 0.039 ± 0.003 | 0.231 ± 0.008 | 0.699 ± 0.000 |

### Conv+GRU network, contrastive loss (n subjects = 9)
| target | r | top1_pool | top10_pool | top10_dm_pool | acc_true | acc_pred | acc_true_m | acc_ceil |
|---|---|---|---|---|---|---|---|---|
| mel | 0.364 ± 0.030 | 0.454 ± 0.096 | 0.694 ± 0.082 | 0.701 ± 0.081 | 0.036 ± 0.003 | 0.037 ± 0.002 | 0.226 ± 0.007 | 0.148 ± 0.000 |
| hubert:1 | 0.155 ± 0.014 | 0.476 ± 0.101 | 0.750 ± 0.076 | 0.767 ± 0.070 | 0.045 ± 0.005 | 0.040 ± 0.004 | 0.243 ± 0.011 | 0.376 ± 0.000 |
| hubert:9 | 0.146 ± 0.013 | 0.466 ± 0.086 | 0.749 ± 0.071 | 0.769 ± 0.066 | 0.048 ± 0.005 | 0.040 ± 0.003 | 0.236 ± 0.009 | 0.664 ± 0.000 |
| wav2vec2:7 | 0.133 ± 0.012 | 0.465 ± 0.086 | 0.748 ± 0.071 | 0.777 ± 0.064 | 0.048 ± 0.005 | 0.039 ± 0.003 | 0.238 ± 0.009 | 0.657 ± 0.000 |
| whisper:12 | 0.138 ± 0.013 | 0.510 ± 0.090 | 0.779 ± 0.070 | 0.757 ± 0.072 | 0.051 ± 0.005 | 0.039 ± 0.003 | 0.237 ± 0.009 | 0.699 ± 0.000 |

### Conv+GRU network, cross-entropy (n subjects = 9)
| target | r | top1_pool | top10_pool | top10_dm_pool | acc_true | acc_pred | acc_true_m | acc_ceil |
|---|---|---|---|---|---|---|---|---|
| phoneme | 0.076 ± 0.007 | 0.170 ± 0.043 | 0.386 ± 0.064 | 0.466 ± 0.068 | 0.045 ± 0.004 | 0.038 ± 0.003 | 0.237 ± 0.009 | 1.000 ± 0.000 |

### Paired Wilcoxon tests across subjects (ridge)

| comparison | metric | mean diff | p |
|---|---|---|---|
| hubert:1 vs mel | top10_pool | +0.149 | 0.0039 |
| hubert:1 vs mel | top10_dm_pool | +0.149 | 0.0039 |
| hubert:1 vs mel | acc_true | +0.011 | 0.0039 |
| hubert:9 vs mel | top10_pool | +0.013 | 0.8203 |
| hubert:9 vs mel | top10_dm_pool | -0.032 | 0.1289 |
| hubert:9 vs mel | acc_true | +0.010 | 0.0039 |
| wav2vec2:7 vs mel | top10_pool | +0.036 | 0.3008 |
| wav2vec2:7 vs mel | top10_dm_pool | +0.121 | 0.0078 |
| wav2vec2:7 vs mel | acc_true | +0.009 | 0.0039 |
| whisper:12 vs mel | top10_pool | +0.242 | 0.0039 |
| whisper:12 vs mel | top10_dm_pool | +0.219 | 0.0039 |
| whisper:12 vs mel | acc_true | +0.009 | 0.0039 |
| hubert:1 vs hubert:9 | top10_pool | +0.136 | 0.0078 |
| hubert:1 vs hubert:9 | top10_dm_pool | +0.181 | 0.0039 |
| hubert:1 vs hubert:9 | acc_true | +0.001 | 0.6523 |
| phoneme vs mel | top10_pool | -0.225 | 0.0039 |
| phoneme vs mel | top10_dm_pool | -0.177 | 0.0039 |
| phoneme vs mel | acc_true | +0.004 | 0.0391 |

### Network vs ridge (paired over subjects present in both)

| target | metric | ridge | net (mse/ce) | net (clip) | p mse-vs-ridge | p clip-vs-ridge |
|---|---|---|---|---|---|---|
| mel | r | 0.371 | 0.442 | 0.364 | 0.0039 | 0.4258 |
| mel | top10_pool | 0.488 | 0.523 | 0.694 | 0.1289 | 0.0039 |
| mel | acc_true | 0.033 | 0.032 | 0.036 | 0.7344 | 0.0039 |
| phoneme | r | 0.054 | 0.076 | n/a | 0.0039 | n/a |
| phoneme | top10_pool | 0.262 | 0.386 | n/a | 0.0117 | n/a |
| phoneme | acc_true | 0.037 | 0.045 | n/a | 0.0039 | n/a |
| hubert:1 | r | 0.123 | 0.173 | 0.155 | 0.0039 | 0.0039 |
| hubert:1 | top10_pool | 0.637 | 0.589 | 0.750 | 0.3008 | 0.0039 |
| hubert:1 | acc_true | 0.044 | 0.041 | 0.045 | 0.1641 | 0.3594 |
| hubert:9 | r | 0.123 | 0.172 | 0.146 | 0.0039 | 0.0117 |
| hubert:9 | top10_pool | 0.501 | 0.511 | 0.749 | 0.8203 | 0.0039 |
| hubert:9 | acc_true | 0.043 | 0.041 | 0.048 | 0.3594 | 0.0078 |
| wav2vec2:7 | r | 0.103 | 0.155 | 0.133 | 0.0039 | 0.0039 |
| wav2vec2:7 | top10_pool | 0.523 | 0.494 | 0.748 | 0.3594 | 0.0039 |
| wav2vec2:7 | acc_true | 0.042 | 0.040 | 0.048 | 0.2031 | 0.0039 |
| whisper:12 | r | 0.100 | 0.152 | 0.138 | 0.0039 | 0.0039 |
| whisper:12 | top10_pool | 0.730 | 0.727 | 0.779 | 0.9609 | 0.0078 |
| whisper:12 | acc_true | 0.042 | 0.046 | 0.051 | 0.2500 | 0.0039 |

## Layer sweep (ridge), mean over subjects

| layer | wav2vec2 top10_pool | wav2vec2 acc_true | wav2vec2 acc_ceil | hubert top10_pool | hubert acc_true | hubert acc_ceil | whisper top10_pool | whisper acc_true | whisper acc_ceil |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.560 | 0.044 | 0.382 | 0.536 | 0.044 | 0.358 | 0.137 | 0.039 | 0.284 |
| 1 | 0.594 | 0.045 | 0.389 | 0.637 | 0.044 | 0.376 | 0.530 | 0.041 | 0.345 |
| 2 | 0.543 | 0.043 | 0.434 | 0.562 | 0.044 | 0.386 | 0.545 | 0.042 | 0.385 |
| 3 | 0.469 | 0.044 | 0.486 | 0.524 | 0.043 | 0.427 | 0.581 | 0.043 | 0.446 |
| 4 | 0.483 | 0.042 | 0.559 | 0.490 | 0.043 | 0.444 | 0.611 | 0.044 | 0.499 |
| 5 | 0.524 | 0.042 | 0.623 | 0.523 | 0.042 | 0.548 | 0.641 | 0.044 | 0.537 |
| 6 | 0.516 | 0.042 | 0.652 | 0.542 | 0.042 | 0.597 | 0.653 | 0.043 | 0.615 |
| 7 | 0.523 | 0.042 | 0.657 | 0.535 | 0.043 | 0.648 | 0.352 | 0.043 | 0.629 |
| 8 | 0.491 | 0.043 | 0.660 | 0.533 | 0.043 | 0.661 | 0.446 | 0.043 | 0.687 |
| 9 | 0.496 | 0.043 | 0.673 | 0.501 | 0.043 | 0.664 | 0.436 | 0.043 | 0.698 |
| 10 | 0.466 | 0.043 | 0.621 | 0.517 | 0.043 | 0.676 | 0.503 | 0.043 | 0.708 |
| 11 | 0.380 | 0.040 | 0.430 | 0.496 | 0.041 | 0.668 | 0.542 | 0.043 | 0.701 |
| 12 | 0.181 | 0.040 | 0.392 | 0.365 | 0.041 | 0.660 | 0.730 | 0.042 | 0.699 |

## Data-amount curve (ridge), mean over subjects

| top10_pool: target | 3.0 min | 5.9 min | 11.9 min | 17.9 min |
|---|---|---|---|---|
| mel | 0.324 | 0.377 | 0.435 | 0.488 |
| phoneme | 0.147 | 0.204 | 0.259 | 0.262 |
| hubert:1 | 0.296 | 0.401 | 0.547 | 0.637 |
| hubert:9 | 0.239 | 0.356 | 0.468 | 0.501 |
| wav2vec2:7 | 0.219 | 0.349 | 0.478 | 0.523 |
| whisper:12 | 0.374 | 0.549 | 0.677 | 0.730 |

| acc_true: target | 3.0 min | 5.9 min | 11.9 min | 17.9 min |
|---|---|---|---|---|
| mel | 0.029 | 0.030 | 0.032 | 0.033 |
| phoneme | 0.030 | 0.033 | 0.035 | 0.037 |
| hubert:1 | 0.032 | 0.037 | 0.041 | 0.044 |
| hubert:9 | 0.032 | 0.035 | 0.039 | 0.043 |
| wav2vec2:7 | 0.032 | 0.036 | 0.039 | 0.042 |
| whisper:12 | 0.032 | 0.035 | 0.039 | 0.042 |

| r: target | 3.0 min | 5.9 min | 11.9 min | 17.9 min |
|---|---|---|---|---|
| mel | 0.297 | 0.337 | 0.363 | 0.371 |
| phoneme | 0.033 | 0.041 | 0.049 | 0.054 |
| hubert:1 | 0.080 | 0.099 | 0.115 | 0.123 |
| hubert:9 | 0.080 | 0.099 | 0.115 | 0.123 |
| wav2vec2:7 | 0.061 | 0.079 | 0.095 | 0.103 |
| whisper:12 | 0.061 | 0.078 | 0.092 | 0.100 |


## Electrode-region ablation (ridge)

Auditory = STG / Heschl / planum temporale / planum polare (Harvard-Oxford). Electrodes per subject: auditory [10, 2, 21, 18, 9, 15, 7, 8, 20], other [89, 88, 214, 125, 150, 151, 109, 64, 168].

| top10_pool: target | all electrodes | auditory only | non-auditory only |
|---|---|---|---|
| mel | 0.488 ± 0.059 | 0.427 ± 0.082 | 0.336 ± 0.038 |
| phoneme | 0.262 ± 0.047 | 0.249 ± 0.059 | 0.181 ± 0.022 |
| hubert:1 | 0.637 ± 0.079 | 0.552 ± 0.107 | 0.448 ± 0.057 |
| hubert:9 | 0.501 ± 0.058 | 0.408 ± 0.080 | 0.342 ± 0.035 |
| wav2vec2:7 | 0.523 ± 0.067 | 0.436 ± 0.089 | 0.350 ± 0.044 |
| whisper:12 | 0.730 ± 0.073 | 0.590 ± 0.101 | 0.594 ± 0.062 |

| acc_true: target | all electrodes | auditory only | non-auditory only |
|---|---|---|---|
| mel | 0.033 ± 0.002 | 0.031 ± 0.003 | 0.029 ± 0.001 |
| phoneme | 0.037 ± 0.003 | 0.039 ± 0.004 | 0.033 ± 0.001 |
| hubert:1 | 0.044 ± 0.004 | 0.043 ± 0.004 | 0.038 ± 0.002 |
| hubert:9 | 0.043 ± 0.003 | 0.044 ± 0.005 | 0.036 ± 0.002 |
| wav2vec2:7 | 0.042 ± 0.003 | 0.043 ± 0.004 | 0.035 ± 0.002 |
| whisper:12 | 0.042 ± 0.004 | 0.043 ± 0.005 | 0.036 ± 0.002 |

| r: target | all electrodes | auditory only | non-auditory only |
|---|---|---|---|
| mel | 0.371 ± 0.026 | 0.327 ± 0.037 | 0.311 ± 0.019 |
| phoneme | 0.054 ± 0.006 | 0.057 ± 0.008 | 0.042 ± 0.004 |
| hubert:1 | 0.123 ± 0.010 | 0.120 ± 0.013 | 0.092 ± 0.008 |
| hubert:9 | 0.123 ± 0.009 | 0.119 ± 0.011 | 0.093 ± 0.008 |
| wav2vec2:7 | 0.103 ± 0.008 | 0.102 ± 0.010 | 0.076 ± 0.007 |
| whisper:12 | 0.100 ± 0.009 | 0.094 ± 0.011 | 0.078 ± 0.007 |


## Per-subject ridge results (top10_pool)

| sub | n electrodes | mel | phoneme | hubert:1 | hubert:9 | wav2vec2:7 | whisper:12 |
|---|---|---|---|---|---|---|---|
| sub-01 | 99 | 0.35 | 0.20 | 0.60 | 0.54 | 0.58 | 0.82 |
| sub-02 | 90 | 0.33 | 0.20 | 0.39 | 0.28 | 0.26 | 0.44 |
| sub-03 | 235 | 0.61 | 0.30 | 0.88 | 0.68 | 0.71 | 0.95 |
| sub-04 | 143 | 0.61 | 0.30 | 0.80 | 0.57 | 0.57 | 0.77 |
| sub-05 | 159 | 0.21 | 0.12 | 0.25 | 0.25 | 0.21 | 0.35 |
| sub-06 | 166 | 0.76 | 0.54 | 0.91 | 0.73 | 0.78 | 0.94 |
| sub-07 | 116 | 0.63 | 0.42 | 0.87 | 0.62 | 0.72 | 0.94 |
| sub-08 | 72 | 0.47 | 0.15 | 0.51 | 0.37 | 0.41 | 0.67 |
| sub-09 | 188 | 0.41 | 0.14 | 0.52 | 0.47 | 0.48 | 0.70 |

## Resynthesis from decoded mel (Griffin-Lim): intelligibility

| condition | ESTOI | Whisper WER |
|---|---|---|
| original_audio | 1.000 | 0.364 |
| ceiling_true | 0.031 | 0.447 |
| null_meanmel | -0.001 | 0.990 |
| ridge decoded (n=9 subjects; mean, best) | 0.002, 0.007 | 0.990, 0.989 |
| nn decoded (n=9 subjects; mean, best) | 0.004, 0.009 | 0.988, 0.986 |

## Reproduction 1: Verwoert et al. 2022 (official code, unmodified)

| sub | official script: mean r | random baseline (mean, 95th pct) |
|---|---|---|
| sub-01 | 0.520 | -0.005, 0.420 |
| sub-02 | 0.632 | -0.008, 0.490 |
| sub-03 | 0.837 | 0.000, 0.379 |
| sub-04 | 0.780 | 0.003, 0.510 |
| sub-05 | 0.532 | -0.000, 0.436 |
| sub-06 | 0.862 | -0.011, 0.499 |
| sub-07 | 0.707 | 0.006, 0.327 |
| sub-08 | 0.715 | -0.001, 0.537 |
| sub-09 | 0.657 | 0.005, 0.432 |
| sub-10 | 0.693 | 0.004, 0.254 |
| **mean** | **0.694** (range 0.520-0.862) | -0.001 |

### Extension: same features and folds, three decoders (mean r)

| sub | PCA50+OLS (our re-implementation) | ridge, all features | MLP |
|---|---|---|---|
| sub-01 | 0.518 | 0.579 | 0.619 |
| sub-02 | 0.631 | 0.643 | 0.670 |
| sub-03 | 0.837 | 0.838 | 0.866 |
| sub-04 | 0.778 | 0.795 | 0.838 |
| sub-05 | 0.533 | 0.541 | 0.608 |
| sub-06 | 0.861 | 0.867 | 0.894 |
| sub-07 | 0.704 | 0.744 | 0.782 |
| sub-08 | 0.715 | 0.715 | 0.740 |
| sub-09 | 0.653 | 0.698 | 0.745 |
| sub-10 | 0.694 | 0.695 | 0.720 |
| **mean** | **0.692** | **0.712** | **0.748** |

Wilcoxon (n=10): ridge vs PCA+OLS p=0.0039; MLP vs ridge p=0.0020; MLP vs PCA+OLS p=0.0020

## LibriBrain: Colab tutorial model (Sherlock1 sessions 1-9 only; NOT the paper reference model)

| split | n | F1-macro | F1-macro of random predictions | accuracy |
|---|---|---|---|---|
| val_single | 11289 | 0.0262 | 0.0204 | 0.0496 |
| test_single | 12051 | 0.0263 | 0.0208 | 0.0523 |
| val_avg100 | 133 | 0.1256 | 0.0145 | 0.2030 |
| test_avg100 | 137 | 0.0851 | 0.0121 | 0.1898 |

## Reproduction 2: LibriBrain phoneme reference model (libribrain-experiments input-avg config, all 52 h)

Mean ± SD over seeds. test = complete k-groups of the public test run (drop_remaining, as in the official experiments); test+rem = incomplete remainder groups added (competition-style); single = the same model on single 0.5-s windows. Published: dataset paper, balanced accuracy > 60% at k=100; competition paper, F1-macro 60.39% on the private holdout.

| setting | seeds | val F1 | val bal. acc | test F1 | test bal. acc | test+rem F1 | single-window F1 | single-window bal. acc |
|---|---|---|---|---|---|---|---|---|
| k=100, cross-entropy (official config) | 10 | 0.678 ± 0.033 | 0.718 ± 0.030 | 0.566 ± 0.034 | 0.604 ± 0.035 | 0.441 ± 0.027 | 0.040 ± 0.002 | 0.050 ± 0.002 |
| k=100, class-weighted cross-entropy | 3 | 0.542 ± 0.008 | 0.600 ± 0.015 | 0.540 ± 0.032 | 0.577 ± 0.033 | 0.479 ± 0.003 | 0.036 ± 0.001 | 0.048 ± 0.000 |
| k=10, cross-entropy | 3 | 0.167 ± 0.011 | 0.169 ± 0.012 | 0.148 ± 0.011 | 0.153 ± 0.008 | 0.140 ± 0.011 | 0.046 ± 0.001 | 0.051 ± 0.001 |
| k=100, training labels shuffled (null) | 2 | 0.014 ± 0.009 | 0.038 ± 0.005 | 0.013 ± 0.008 | 0.038 ± 0.005 | 0.008 ± 0.005 | 0.013 ± 0.003 | 0.026 ± 0.002 |

Random predictions on the k=100 test groups: F1-macro 0.016. Test groups: 98 (k=100), 1187 (k=10).

## Podcast ECoG: phoneme classification with test-time averaging of k tokens (linear classifier)

| k | test groups per fold | bal. acc (mean ± SEM, 9 subj) | best subject | null bal. acc | F1-macro | null F1-macro | Wilcoxon vs null |
|---|---|---|---|---|---|---|---|
| 1 | 3703 | 0.040 ± 0.003 | 0.059 (sub-06) | 0.025 ± 0.001 | 0.033 ± 0.002 | 0.021 ± 0.000 | p=0.0039 |
| 5 | 725 | 0.059 ± 0.008 | 0.101 (sub-06) | 0.024 ± 0.001 | 0.047 ± 0.007 | 0.020 ± 0.001 | p=0.0039 |
| 10 | 353 | 0.075 ± 0.012 | 0.156 (sub-06) | 0.023 ± 0.001 | 0.057 ± 0.010 | 0.018 ± 0.001 | p=0.0039 |
| 20 | 166 | 0.103 ± 0.020 | 0.238 (sub-06) | 0.027 ± 0.002 | 0.074 ± 0.015 | 0.018 ± 0.001 | p=0.0039 |
| 50 | 58 | 0.158 ± 0.035 | 0.378 (sub-06) | 0.023 ± 0.004 | 0.096 ± 0.027 | 0.012 ± 0.003 | p=0.0039 |

Chance (balanced accuracy, 39 classes) = 0.026.

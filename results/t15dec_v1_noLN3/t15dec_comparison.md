# T15 decoder vs earlier decoders

## Podcast ECoG (9 subjects, mean ± SEM; out-of-fold)

| target | decoder | r | clip top-10 of 600 | phoneme acc (true-feature probe) | phoneme acc (pred probe) |
|---|---|---|---|---|---|
| mel | ridge (-) | 0.371 ± 0.026 | 0.488 ± 0.059 | 0.033 ± 0.002 | 0.033 ± 0.001 |
| mel | Conv+GRU (contrastive) | 0.364 ± 0.030 | 0.694 ± 0.082 | 0.036 ± 0.003 | 0.037 ± 0.002 |
| mel | Conv+GRU (regression) | 0.442 ± 0.030 | 0.523 ± 0.076 | 0.032 ± 0.003 | 0.034 ± 0.002 |
| mel | T15 (contrastive) | 0.292 ± 0.025 | 0.536 ± 0.065 | 0.027 ± 0.001 | 0.029 ± 0.001 |
| mel | T15 (regression) | 0.407 ± 0.027 | 0.445 ± 0.048 | 0.028 ± 0.001 | 0.031 ± 0.001 |
| phoneme | ridge (-) | 0.054 ± 0.006 | 0.262 ± 0.047 | 0.037 ± 0.003 | 0.035 ± 0.002 |
| phoneme | Conv+GRU (cross-entropy) | 0.076 ± 0.007 | 0.386 ± 0.064 | 0.045 ± 0.004 | 0.038 ± 0.003 |
| phoneme | T15 (cross-entropy) | 0.070 ± 0.004 | 0.241 ± 0.025 | 0.040 ± 0.001 | 0.034 ± 0.002 |
| hubert:1 | ridge (-) | 0.123 ± 0.010 | 0.637 ± 0.079 | 0.044 ± 0.004 | 0.037 ± 0.003 |
| hubert:1 | Conv+GRU (contrastive) | 0.155 ± 0.014 | 0.750 ± 0.076 | 0.045 ± 0.005 | 0.040 ± 0.004 |
| hubert:1 | Conv+GRU (regression) | 0.173 ± 0.014 | 0.589 ± 0.084 | 0.041 ± 0.004 | 0.037 ± 0.004 |
| hubert:1 | T15 (contrastive) | 0.126 ± 0.008 | 0.752 ± 0.066 | 0.038 ± 0.001 | 0.034 ± 0.001 |
| hubert:1 | T15 (regression) | 0.155 ± 0.009 | 0.644 ± 0.058 | 0.039 ± 0.002 | 0.034 ± 0.002 |
| hubert:9 | ridge (-) | 0.123 ± 0.009 | 0.501 ± 0.058 | 0.043 ± 0.003 | 0.036 ± 0.002 |
| hubert:9 | Conv+GRU (contrastive) | 0.146 ± 0.013 | 0.749 ± 0.071 | 0.048 ± 0.005 | 0.040 ± 0.003 |
| hubert:9 | Conv+GRU (regression) | 0.172 ± 0.013 | 0.511 ± 0.072 | 0.041 ± 0.004 | 0.036 ± 0.003 |
| hubert:9 | T15 (contrastive) | 0.119 ± 0.008 | 0.672 ± 0.060 | 0.037 ± 0.002 | 0.033 ± 0.001 |
| hubert:9 | T15 (regression) | 0.162 ± 0.010 | 0.524 ± 0.052 | 0.040 ± 0.002 | 0.032 ± 0.001 |
| wav2vec2:7 | ridge (-) | 0.103 ± 0.008 | 0.523 ± 0.067 | 0.042 ± 0.003 | 0.038 ± 0.003 |
| wav2vec2:7 | Conv+GRU (contrastive) | 0.133 ± 0.012 | 0.748 ± 0.071 | 0.048 ± 0.005 | 0.039 ± 0.003 |
| wav2vec2:7 | Conv+GRU (regression) | 0.155 ± 0.013 | 0.494 ± 0.079 | 0.040 ± 0.003 | 0.036 ± 0.003 |
| wav2vec2:7 | T15 (contrastive) | 0.113 ± 0.008 | 0.722 ± 0.060 | 0.040 ± 0.001 | 0.034 ± 0.001 |
| wav2vec2:7 | T15 (regression) | 0.134 ± 0.009 | 0.505 ± 0.049 | 0.039 ± 0.001 | 0.033 ± 0.001 |
| whisper:12 | ridge (-) | 0.100 ± 0.009 | 0.730 ± 0.073 | 0.042 ± 0.004 | 0.038 ± 0.003 |
| whisper:12 | Conv+GRU (contrastive) | 0.138 ± 0.013 | 0.779 ± 0.070 | 0.051 ± 0.005 | 0.039 ± 0.003 |
| whisper:12 | Conv+GRU (regression) | 0.152 ± 0.013 | 0.727 ± 0.078 | 0.046 ± 0.005 | 0.039 ± 0.003 |
| whisper:12 | T15 (contrastive) | 0.116 ± 0.009 | 0.774 ± 0.059 | 0.041 ± 0.002 | 0.035 ± 0.001 |
| whisper:12 | T15 (regression) | 0.136 ± 0.009 | 0.712 ± 0.059 | 0.042 ± 0.002 | 0.034 ± 0.001 |

Paired Wilcoxon over subjects, T15 vs the earlier decoder with the same kind of loss:

| target | comparison | metric | earlier | T15 | p |
|---|---|---|---|---|---|
| mel | Conv+GRU mse vs T15 huber | top10_pool | 0.523 | 0.445 | 0.0391 |
| mel | Conv+GRU mse vs T15 huber | acc_true | 0.032 | 0.028 | 0.0742 |
| mel | Conv+GRU mse vs T15 huber | r | 0.442 | 0.407 | 0.0078 |
| mel | Conv+GRU clip vs T15 clip | top10_pool | 0.694 | 0.536 | 0.0039 |
| mel | Conv+GRU clip vs T15 clip | acc_true | 0.036 | 0.027 | 0.0039 |
| mel | Conv+GRU clip vs T15 clip | r | 0.364 | 0.292 | 0.0039 |
| phoneme | Conv+GRU ce vs T15 ce | top10_pool | 0.386 | 0.241 | 0.0039 |
| phoneme | Conv+GRU ce vs T15 ce | acc_true | 0.045 | 0.040 | 0.3594 |
| phoneme | Conv+GRU ce vs T15 ce | r | 0.076 | 0.070 | 0.4258 |
| hubert:1 | Conv+GRU mse vs T15 huber | top10_pool | 0.589 | 0.644 | 0.1289 |
| hubert:1 | Conv+GRU mse vs T15 huber | acc_true | 0.041 | 0.039 | 0.9102 |
| hubert:1 | Conv+GRU mse vs T15 huber | r | 0.173 | 0.155 | 0.0078 |
| hubert:1 | Conv+GRU clip vs T15 clip | top10_pool | 0.750 | 0.752 | 0.8203 |
| hubert:1 | Conv+GRU clip vs T15 clip | acc_true | 0.045 | 0.038 | 0.2500 |
| hubert:1 | Conv+GRU clip vs T15 clip | r | 0.155 | 0.126 | 0.0039 |
| hubert:9 | Conv+GRU mse vs T15 huber | top10_pool | 0.511 | 0.524 | 0.7344 |
| hubert:9 | Conv+GRU mse vs T15 huber | acc_true | 0.041 | 0.040 | 0.8203 |
| hubert:9 | Conv+GRU mse vs T15 huber | r | 0.172 | 0.162 | 0.0391 |
| hubert:9 | Conv+GRU clip vs T15 clip | top10_pool | 0.749 | 0.672 | 0.0078 |
| hubert:9 | Conv+GRU clip vs T15 clip | acc_true | 0.048 | 0.037 | 0.0039 |
| hubert:9 | Conv+GRU clip vs T15 clip | r | 0.146 | 0.119 | 0.0039 |
| wav2vec2:7 | Conv+GRU mse vs T15 huber | top10_pool | 0.494 | 0.505 | 0.6523 |
| wav2vec2:7 | Conv+GRU mse vs T15 huber | acc_true | 0.040 | 0.039 | 0.8203 |
| wav2vec2:7 | Conv+GRU mse vs T15 huber | r | 0.155 | 0.134 | 0.0039 |
| wav2vec2:7 | Conv+GRU clip vs T15 clip | top10_pool | 0.748 | 0.722 | 0.2031 |
| wav2vec2:7 | Conv+GRU clip vs T15 clip | acc_true | 0.048 | 0.040 | 0.2500 |
| wav2vec2:7 | Conv+GRU clip vs T15 clip | r | 0.133 | 0.113 | 0.0078 |
| whisper:12 | Conv+GRU mse vs T15 huber | top10_pool | 0.727 | 0.712 | 0.4609 |
| whisper:12 | Conv+GRU mse vs T15 huber | acc_true | 0.046 | 0.042 | 0.7344 |
| whisper:12 | Conv+GRU mse vs T15 huber | r | 0.152 | 0.136 | 0.0273 |
| whisper:12 | Conv+GRU clip vs T15 clip | top10_pool | 0.779 | 0.774 | 0.7969 |
| whisper:12 | Conv+GRU clip vs T15 clip | acc_true | 0.051 | 0.041 | 0.0742 |
| whisper:12 | Conv+GRU clip vs T15 clip | r | 0.138 | 0.116 | 0.0039 |

Range over targets, contrastive clip top-10: Conv+GRU 0.69–0.78, T15 0.54–0.77
Range, phoneme read-out (true-feature probe): earlier 0.032–0.051, T15 0.027–0.042 (chance 0.026)

### Podcast resynthesis (Griffin-Lim, Whisper-small WER over the whole podcast; mean over subjects)

| condition | WER | ESTOI |
|---|---|---|
| original audio | 0.364 | 1.000 |
| true mel (ceiling) | 0.447 | 0.031 |
| time-averaged mel (null) | 0.990 | -0.001 |
| ridge | 0.990 | 0.002 |
| Conv+GRU | 0.988 | 0.004 |
| T15 | 0.990 | -0.001 |

## HB02 ECoG reconstruction (official test split; Whisper large-v3-turbo)

| condition | open transcription | 50-way top-1 | 2AFC | 2AFC control | p | 4AFC | 4AFC control |
|---|---|---|---|---|---|---|---|
| original | 0.776 | 0.918 | 0.986 | 0.641 | 0.0000 | 0.969 | 0.318 |
| ceiling | 0.755 | 0.918 | 0.986 | 0.643 | 0.0000 | 0.968 | 0.315 |
| ridge | 0.000 | 0.020 | 0.665 | 0.657 | 0.3771 | 0.365 | 0.352 |
| Conv+GRU | 0.000 | 0.020 | 0.727 | 0.657 | 0.0239 | 0.455 | 0.348 |
| T15 | 0.000 | 0.020 | 0.783 | 0.654 | 0.0005 | 0.539 | 0.349 |

Spectral r: ridge 0.410, Conv+GRU 0.512, T15 0.525 (T15 window start -296 ms, chosen on validation)

## HB02 word classification (50 words; chance top-1 2 %, top-5 10 %)

| model | 5-fold CV top-1 | top-5 | official test top-1 | top-5 |
|---|---|---|---|---|
| linear, nested CV (reported) | 0.210 | 0.461 | 0.163 | 0.367 |
| Conv+GRU | 0.124 | 0.377 | 0.102 | 0.347 |
| T15 | 0.097 | 0.348 | 0.061 | 0.347 |

## LibriBrain MEG phonemes (39 classes, balanced accuracy, chance 0.026; mean ± SD over seeds)

| setting | official CNN | T15 |
|---|---|---|
| k = 100 | 0.604 ± 0.033 (n=10) | 0.518 ± 0.046 (n=10) |
| k = 10 | 0.153 ± 0.007 (n=3) | 0.152 ± 0.001 (n=3) |
| k = 1 (k=100 models on single windows) | 0.050 ± 0.002 (n=10) | 0.035 ± 0.003 (n=10) |
| shuffled-label control, k = 100 | 0.038 ± 0.003 (n=2) | 0.034 ± 0.000 (n=1) |
- k100_seed0_augoff.json: best val loss 1.0347, test 0.637
- k100_seed0_augon.json: best val loss 0.9739, test 0.561
- k10_seed0_augoff.json: best val loss 2.6199, test 0.152
- k10_seed0_augon.json: best val loss 2.8492, test 0.100

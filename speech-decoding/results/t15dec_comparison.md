# T15 decoder vs earlier decoders

T15 = speechdec/t15dec/voiceformer.py: the PyTorch port of the T15 brain-to-voice decoder (every transformer block ends with T15's final LayerNorm; weights start from Keras's defaults, Glorot-uniform with zero biases). A first port lacked both; its results are superseded and not reported.

## Podcast ECoG (9 subjects, mean ± SEM; out-of-fold)

| target | decoder | r | clip top-10 of 600 | phoneme acc (true-feature probe) | phoneme acc (pred probe) |
|---|---|---|---|---|---|
| mel | ridge (-) | 0.371 ± 0.026 | 0.488 ± 0.059 | 0.033 ± 0.002 | 0.033 ± 0.001 |
| mel | Conv+GRU (contrastive) | 0.364 ± 0.030 | 0.694 ± 0.082 | 0.036 ± 0.003 | 0.037 ± 0.002 |
| mel | Conv+GRU (regression) | 0.442 ± 0.030 | 0.523 ± 0.076 | 0.032 ± 0.003 | 0.034 ± 0.002 |
| mel | T15 (contrastive) | 0.283 ± 0.024 | 0.514 ± 0.062 | 0.029 ± 0.000 | 0.030 ± 0.002 |
| mel | T15 (regression) | 0.391 ± 0.028 | 0.418 ± 0.047 | 0.028 ± 0.001 | 0.031 ± 0.001 |
| phoneme | ridge (-) | 0.054 ± 0.006 | 0.262 ± 0.047 | 0.037 ± 0.003 | 0.035 ± 0.002 |
| phoneme | Conv+GRU (cross-entropy) | 0.076 ± 0.007 | 0.386 ± 0.064 | 0.045 ± 0.004 | 0.038 ± 0.003 |
| phoneme | T15 (cross-entropy) | 0.063 ± 0.004 | 0.187 ± 0.015 | 0.034 ± 0.001 | 0.033 ± 0.001 |
| hubert:1 | ridge (-) | 0.123 ± 0.010 | 0.637 ± 0.079 | 0.044 ± 0.004 | 0.037 ± 0.003 |
| hubert:1 | Conv+GRU (contrastive) | 0.155 ± 0.014 | 0.750 ± 0.076 | 0.045 ± 0.005 | 0.040 ± 0.004 |
| hubert:1 | Conv+GRU (regression) | 0.173 ± 0.014 | 0.589 ± 0.084 | 0.041 ± 0.004 | 0.037 ± 0.004 |
| hubert:1 | T15 (contrastive) | 0.131 ± 0.009 | 0.762 ± 0.064 | 0.038 ± 0.002 | 0.035 ± 0.001 |
| hubert:1 | T15 (regression) — collapsed: constant output | -0.000 ± 0.000 | 0.000 ± 0.000 | 0.026 ± 0.000 | 0.026 ± 0.000 |
| hubert:9 | ridge (-) | 0.123 ± 0.009 | 0.501 ± 0.058 | 0.043 ± 0.003 | 0.036 ± 0.002 |
| hubert:9 | Conv+GRU (contrastive) | 0.146 ± 0.013 | 0.749 ± 0.071 | 0.048 ± 0.005 | 0.040 ± 0.003 |
| hubert:9 | Conv+GRU (regression) | 0.172 ± 0.013 | 0.511 ± 0.072 | 0.041 ± 0.004 | 0.036 ± 0.003 |
| hubert:9 | T15 (contrastive) | 0.123 ± 0.009 | 0.694 ± 0.060 | 0.039 ± 0.001 | 0.034 ± 0.001 |
| hubert:9 | T15 (regression) — collapsed: constant output | 0.000 ± 0.000 | 0.003 ± 0.000 | 0.026 ± 0.000 | 0.026 ± 0.000 |
| wav2vec2:7 | ridge (-) | 0.103 ± 0.008 | 0.523 ± 0.067 | 0.042 ± 0.003 | 0.038 ± 0.003 |
| wav2vec2:7 | Conv+GRU (contrastive) | 0.133 ± 0.012 | 0.748 ± 0.071 | 0.048 ± 0.005 | 0.039 ± 0.003 |
| wav2vec2:7 | Conv+GRU (regression) | 0.155 ± 0.013 | 0.494 ± 0.079 | 0.040 ± 0.003 | 0.036 ± 0.003 |
| wav2vec2:7 | T15 (contrastive) | 0.114 ± 0.008 | 0.724 ± 0.061 | 0.041 ± 0.002 | 0.036 ± 0.002 |
| wav2vec2:7 | T15 (regression) — collapsed: constant output | -0.000 ± 0.000 | 0.002 ± 0.000 | 0.026 ± 0.000 | 0.026 ± 0.000 |
| whisper:12 | ridge (-) | 0.100 ± 0.009 | 0.730 ± 0.073 | 0.042 ± 0.004 | 0.038 ± 0.003 |
| whisper:12 | Conv+GRU (contrastive) | 0.138 ± 0.013 | 0.779 ± 0.070 | 0.051 ± 0.005 | 0.039 ± 0.003 |
| whisper:12 | Conv+GRU (regression) | 0.152 ± 0.013 | 0.727 ± 0.078 | 0.046 ± 0.005 | 0.039 ± 0.003 |
| whisper:12 | T15 (contrastive) | 0.116 ± 0.009 | 0.776 ± 0.061 | 0.041 ± 0.002 | 0.035 ± 0.002 |
| whisper:12 | T15 (regression) — collapsed: constant output | -0.000 ± 0.000 | 0.005 ± 0.000 | 0.026 ± 0.000 | 0.026 ± 0.000 |

Paired Wilcoxon over subjects, T15 vs the earlier decoder with the same kind of loss:

| target | comparison | metric | earlier | T15 | p |
|---|---|---|---|---|---|
| mel | Conv+GRU mse vs T15 huber | top10_pool | 0.523 | 0.418 | 0.0078 |
| mel | Conv+GRU mse vs T15 huber | acc_true | 0.032 | 0.028 | 0.2031 |
| mel | Conv+GRU mse vs T15 huber | r | 0.442 | 0.391 | 0.0039 |
| mel | Conv+GRU clip vs T15 clip | top10_pool | 0.694 | 0.514 | 0.0039 |
| mel | Conv+GRU clip vs T15 clip | acc_true | 0.036 | 0.029 | 0.0195 |
| mel | Conv+GRU clip vs T15 clip | r | 0.364 | 0.283 | 0.0039 |
| phoneme | Conv+GRU ce vs T15 ce | top10_pool | 0.386 | 0.187 | 0.0039 |
| phoneme | Conv+GRU ce vs T15 ce | acc_true | 0.045 | 0.034 | 0.0117 |
| phoneme | Conv+GRU ce vs T15 ce | r | 0.076 | 0.063 | 0.0039 |
| hubert:1 | Conv+GRU mse vs T15 huber | top10_pool | 0.589 | 0.000 | 0.0039 |
| hubert:1 | Conv+GRU mse vs T15 huber | acc_true | 0.041 | 0.026 | 0.0039 |
| hubert:1 | Conv+GRU mse vs T15 huber | r | 0.173 | -0.000 | 0.0039 |
| hubert:1 | Conv+GRU clip vs T15 clip | top10_pool | 0.750 | 0.762 | 0.9102 |
| hubert:1 | Conv+GRU clip vs T15 clip | acc_true | 0.045 | 0.038 | 0.0977 |
| hubert:1 | Conv+GRU clip vs T15 clip | r | 0.155 | 0.131 | 0.0039 |
| hubert:9 | Conv+GRU mse vs T15 huber | top10_pool | 0.511 | 0.003 | 0.0039 |
| hubert:9 | Conv+GRU mse vs T15 huber | acc_true | 0.041 | 0.026 | 0.0078 |
| hubert:9 | Conv+GRU mse vs T15 huber | r | 0.172 | 0.000 | 0.0039 |
| hubert:9 | Conv+GRU clip vs T15 clip | top10_pool | 0.749 | 0.694 | 0.0156 |
| hubert:9 | Conv+GRU clip vs T15 clip | acc_true | 0.048 | 0.039 | 0.0273 |
| hubert:9 | Conv+GRU clip vs T15 clip | r | 0.146 | 0.123 | 0.0039 |
| wav2vec2:7 | Conv+GRU mse vs T15 huber | top10_pool | 0.494 | 0.002 | 0.0039 |
| wav2vec2:7 | Conv+GRU mse vs T15 huber | acc_true | 0.040 | 0.026 | 0.0039 |
| wav2vec2:7 | Conv+GRU mse vs T15 huber | r | 0.155 | -0.000 | 0.0039 |
| wav2vec2:7 | Conv+GRU clip vs T15 clip | top10_pool | 0.748 | 0.724 | 0.1641 |
| wav2vec2:7 | Conv+GRU clip vs T15 clip | acc_true | 0.048 | 0.041 | 0.1289 |
| wav2vec2:7 | Conv+GRU clip vs T15 clip | r | 0.133 | 0.114 | 0.0039 |
| whisper:12 | Conv+GRU mse vs T15 huber | top10_pool | 0.727 | 0.005 | 0.0039 |
| whisper:12 | Conv+GRU mse vs T15 huber | acc_true | 0.046 | 0.026 | 0.0039 |
| whisper:12 | Conv+GRU mse vs T15 huber | r | 0.152 | -0.000 | 0.0039 |
| whisper:12 | Conv+GRU clip vs T15 clip | top10_pool | 0.779 | 0.776 | 0.7344 |
| whisper:12 | Conv+GRU clip vs T15 clip | acc_true | 0.051 | 0.041 | 0.0273 |
| whisper:12 | Conv+GRU clip vs T15 clip | r | 0.138 | 0.116 | 0.0039 |

Range over targets, contrastive clip top-10: Conv+GRU 0.69–0.78, T15 0.51–0.78
Range, phoneme read-out (true-feature probe): earlier 0.032–0.051, T15 0.028–0.041 without the collapsed trainings (chance 0.026)
Collapsed (T15 regression; the last 512-unit hidden layer dies early in training, so the output is the same for every input): hubert:1, hubert:9, wav2vec2:7, whisper:12

### Podcast resynthesis (Griffin-Lim, Whisper-small WER over the whole podcast; mean over subjects)

| condition | WER | ESTOI |
|---|---|---|
| original audio | 0.364 | 1.000 |
| true mel (ceiling) | 0.447 | 0.031 |
| time-averaged mel (null) | 0.990 | -0.001 |
| ridge | 0.990 | 0.002 |
| Conv+GRU | 0.988 | 0.004 |
| T15 | 0.990 | 0.003 |

## HB02 ECoG reconstruction (official test split; Whisper large-v3-turbo)

| condition | open transcription | 50-way top-1 | 2AFC | 2AFC control | p | 4AFC | 4AFC control |
|---|---|---|---|---|---|---|---|
| original | 0.776 | 0.918 | 0.986 | 0.641 | 0.0000 | 0.969 | 0.318 |
| ceiling | 0.755 | 0.918 | 0.986 | 0.643 | 0.0000 | 0.968 | 0.315 |
| ridge | 0.000 | 0.020 | 0.665 | 0.657 | 0.3771 | 0.365 | 0.352 |
| Conv+GRU | 0.000 | 0.020 | 0.727 | 0.657 | 0.0239 | 0.455 | 0.348 |
| T15 | 0.000 | 0.041 | 0.747 | 0.645 | 0.0036 | 0.504 | 0.350 |

Spectral r: ridge 0.410, Conv+GRU 0.512, T15 0.513 (T15 window start -296 ms, chosen on validation)

- 2AFC, T15 vs Conv+GRU paired over the 49 test words: 0.749 vs 0.728, two-sided Wilcoxon p = 0.266; T15 better on 26, worse on 16
- 4AFC, T15 vs Conv+GRU paired over the 49 test words: 0.505 vs 0.455, two-sided Wilcoxon p = 0.098; T15 better on 26, worse on 16

## HB02 word classification (50 words; chance top-1 2 %, top-5 10 %)

| model | 5-fold CV top-1 | top-5 | official test top-1 | top-5 |
|---|---|---|---|---|
| linear, nested CV (reported) | 0.210 | 0.461 | 0.163 | 0.367 |
| Conv+GRU | 0.124 | 0.377 | 0.102 | 0.347 |
| T15 | 0.124 | 0.369 | 0.061 | 0.286 |

## LibriBrain MEG phonemes (39 classes, balanced accuracy, chance 0.026; mean ± SD over seeds)

| setting | official CNN | T15 | p (Mann-Whitney over seeds) |
|---|---|---|---|
| k = 100 | 0.604 ± 0.033 (n=10) | 0.572 ± 0.039 (n=10) | 0.045 |
| k = 10 | 0.153 ± 0.007 (n=3) | 0.156 ± 0.001 (n=3) | 1.000 |
| k = 1 (k=100 models on single windows) | 0.050 ± 0.002 (n=10) | 0.037 ± 0.002 (n=10) | 0.000 |
| shuffled-label control, k = 100 | 0.038 ± 0.003 (n=2) | 0.034 ± 0.000 (n=1) | — |
- k100_seed0_augoff.json: best val loss 0.9608, test 0.554
- k100_seed0_augon.json: best val loss 1.0562, test 0.587
- k10_seed0_augoff.json: best val loss 2.6093, test 0.157
- k10_seed0_augon.json: best val loss 2.9458, test 0.078

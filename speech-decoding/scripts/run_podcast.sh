#!/bin/bash
# Podcast ECoG experiments (REPORT.md, section 4). Stages, run in this order by default:
#   prep    50-Hz high-gamma arrays, decoding targets (mel, wav2vec2, HuBERT, Whisper), phoneme alignment, electrode regions
#   ridge   time-lagged ridge: all 41 targets (layer sweep), misaligned control, data-amount curve, electrode subsets
#   nn      conv + BiGRU network with regression and contrastive losses on the six key targets
#   avg     phoneme classification with test-time averaging, and its misaligned control
# Optional, not run by default:
#   resynth Griffin-Lim resynthesis of the decoded mel + Whisper word error rate (needs ridge and nn)
# Usage: bash scripts/run_podcast.sh [stage ...]        then: $PY -m speechdec.analyze
set -e
source "$(dirname "$0")/config.sh"; cd "$ROOT"; R="$SPEECHDEC_RESULTS"
M="$PY -m speechdec.podcast"
TG="mel phoneme hubert:1 hubert:9 wav2vec2:7 whisper:12"      # the six key targets

prep() {
  $M.prep_neural
  $M.prep_targets
  $M.align_phonemes
  # atlas download (nilearn, from nitrc.org); only the electrode-subset runs depend on it
  $M.electrode_regions || echo "WARNING: electrode_regions failed; the auditory / non-auditory runs will be skipped"
}
ridge() {
  $M.ridge_exp --tag main --save_pred mel phoneme             # mel, phoneme, 3 models x 13 layers
  $M.ridge_exp --tag null --null                              # brain and stimulus misaligned by 15 min
  for f in 0.167 0.333 0.667; do $M.ridge_exp --tag frac$f --train_frac $f --targets $TG; done
  if [ -f "${PODCAST_CACHE:-$SPEECHDEC_DATA/podcast_cache}/neural/sub-01_regions.tsv" ]; then
    $M.ridge_exp --tag aud --elec aud --targets $TG
    $M.ridge_exp --tag nonaud --elec nonaud --targets $TG
  fi
}
nn() {  # three tags only so that the three calls can be run in parallel on one GPU
  $M.nn_exp --tag main_a --subs sub-01 sub-02 sub-03 --targets $TG --save_pred mel phoneme
  $M.nn_exp --tag main_b --subs sub-04 sub-05 sub-06 --targets $TG --save_pred mel phoneme
  $M.nn_exp --tag main_c --subs sub-07 sub-08 sub-09 --targets $TG --save_pred mel phoneme
}
avg() {
  mkdir -p $R/podcast
  $M.avg_phoneme $R/podcast/avg_phoneme.csv
  $M.avg_phoneme $R/podcast/avg_phoneme_null.csv --null
}
resynth() { $M.resynth; }

for s in ${@:-prep ridge nn avg}; do echo "== podcast: $s"; $s; done
echo PODCAST_DONE

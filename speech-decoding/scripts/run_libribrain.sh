#!/bin/bash
# LibriBrain MEG phoneme classification with averaging (REPORT.md, section 5). Stages, in this order by default:
#   download  preprocessed MEG + event files of all 7 books from HuggingFace (about 56 GB)
#   prep      averaged groups of k same-phoneme windows for k = 100 and k = 10 (k = 10 needs about 30 GB of GPU memory)
#   verify    compare the fast data pipeline with the official pnpl loader
#   train     official model: k=100 x 10 seeds, class-weighted x 3, shuffled-label control x 2, k=10 x 3 seeds
# Usage: bash scripts/run_libribrain.sh [stage ...]     then: $PY -m speechdec.analyze
set -e
source "$(dirname "$0")/config.sh"; cd "$ROOT"; R="$SPEECHDEC_RESULTS"
D="$SPEECHDEC_DATA/libribrain"; G="$SPEECHDEC_WORK/libribrain_groups"; O=$R/libribrain/avg
M="$PY -m speechdec.libribrain"

download() { $M.download "$D"; }
prep() { $M.prep_groups "$D" "$G" 100; $M.prep_groups "$D" "$G" 10; }
verify() { $M.verify_against_pnpl "$D" "$G"; }
train() {
  mkdir -p $O
  for s in 0 1 2 3 4 5 6 7 8 9; do $M.train_avg "$G" 100 $s $O/k100_seed$s.json; done
  for s in 0 1 2; do $M.train_avg "$G" 100 $s $O/k100w_seed$s.json --weighted; done
  for s in 0 1; do $M.train_avg "$G" 100 $s $O/k100null_seed$s.json --shuffle_labels; done
  for s in 0 1 2; do $M.train_avg "$G" 10 $s $O/k10_seed$s.json; done
}

for s in ${@:-download prep verify train}; do echo "== libribrain: $s"; $s; done
echo LIBRIBRAIN_DONE

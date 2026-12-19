#!/bin/bash
# HB02 English word production, ECoG (REPORT.md, section 7). Stages, in this order by default:
#   classify  which of 50 words: linear classifier with nested cross-validation
#   recon     frame-wise reconstruction (ridge, conv + BiGRU) and word-level variants -> mel -> Vocos -> wav
#   evaluate  Whisper open transcription + 50-way forced choice of every condition; 2- and 4-alternative scores
#   demo      figures, listening files and the blind listening kit
# Optional, not run by default:
#   classify_net  fixed-configuration linear and conv + BiGRU word classifiers (comparison only)
# Usage: bash scripts/run_hb02.sh [stage ...]
set -e
source "$(dirname "$0")/config.sh"; cd "$ROOT"; R="$SPEECHDEC_RESULTS"
H5="$SPEECHDEC_DATA/hb02/HB02.h5"; O=$R/hb02/data
M="$PY -m speechdec.hb02"
mkdir -p $O

classify() { $M.classify_nested "$H5" $O; }
classify_net() { $M.classify "$H5" $O; }
recon() { $M.decode "$H5" $O; $M.word_level "$H5" $O; }
evaluate() {
  $M.evaluate $O original ceiling seq ridge
  $M.evaluate $O trial_ridge word_template word_exemplar
  $M.afc
}
demo() { $M.make_demo $O; }

for s in ${@:-classify recon evaluate demo}; do echo "== hb02: $s"; $s; done
echo HB02_DONE

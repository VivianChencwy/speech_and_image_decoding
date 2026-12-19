#!/bin/bash
# Dutch sEEG word production (REPORT.md, section 6). Stages, in this order by default:
#   official   the unmodified scripts of Verwoert et al. 2022 (feature extraction + PCA/linear reconstruction)
#   extension  the same features and folds with three decoders (PCA + least squares, ridge, MLP)
# Optional, not run by default:
#   demo       audible resynthesis with the Vocos vocoder: decoding, Whisper / STOI evaluation, figures, audio
#   dsp        results/figures/fig_dsp_highgamma.png (the high-gamma signal chain on real data)
# Usage: bash scripts/run_dutch.sh [stage ...]          then: $PY -m speechdec.analyze
set -e
source "$(dirname "$0")/config.sh"; cd "$ROOT"; R="$SPEECHDEC_RESULTS"
BIDS="$SPEECHDEC_DATA/dutch/SingleWordProductionDutch-iBIDS"
REPO="$ROOT/third_party/SingleWordProductionDutch"
W="$SPEECHDEC_WORK/dutch_official"; WD="$SPEECHDEC_WORK/dutch_demo"

official() {  # the official scripts read ./SingleWordProductionDutch-iBIDS and write ./features and ./results
  mkdir -p "$W" $R/dutch && ln -sfn "$BIDS" "$W/SingleWordProductionDutch-iBIDS"
  (cd "$W" && "$PY_DUTCH" "$REPO/extract_features.py" && "$PY_DUTCH" "$REPO/reconstruction_minimal.py")
  cp "$W"/results/*Results.npy "$W"/results/explainedVariance.npy $R/dutch/
}
extension() { $PY -m speechdec.dutch.extension "$W/features" $R/dutch/extension.csv; }
demo() {
  mkdir -p "$WD" $R/demo/data
  $PY -m speechdec.dutch.decode "$BIDS" "$WD"
  $PY -m speechdec.dutch.evaluate "$WD"
  $PY -m speechdec.dutch.make_demo "$WD"
  cp "$WD"/*.npz "$WD"/*.csv $R/demo/data/
}
dsp() { $PY -m speechdec.dsp_figure "$BIDS"; }

for s in ${@:-official extension}; do echo "== dutch: $s"; $s; done
echo DUTCH_DONE

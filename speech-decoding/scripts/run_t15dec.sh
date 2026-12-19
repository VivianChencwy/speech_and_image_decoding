#!/bin/bash
# The T15 decoder architecture (speechdec/t15dec/voiceformer.py) re-trained on the other three datasets
# (REPORT.md, section 9; no improvement over the original decoders). Needs the outputs of run_podcast.sh,
# run_hb02.sh and run_libribrain.sh. Stages, in this order by default: podcast hb02 libribrain summarize
# Usage: bash scripts/run_t15dec.sh [stage ...]         -> results/t15dec_comparison.md
set -e
source "$(dirname "$0")/config.sh"; cd "$ROOT"; R="$SPEECHDEC_RESULTS"
M="$PY -m speechdec.t15dec"
H5="$SPEECHDEC_DATA/hb02/HB02.h5"; G="$SPEECHDEC_WORK/libribrain_groups"; O=$R/libribrain/t15

podcast() {  # each call can be split over GPUs with --folds K and combined with --merge (see podcast_t15.py)
  $M.podcast_t15 --tag a --targets mel phoneme hubert:1
  $M.podcast_t15 --tag b --targets hubert:9 wav2vec2:7 whisper:12
  $M.resynth_t15 a
}
hb02() {
  $M.hb02_t15 "$H5" $R/hb02/t15 recon
  $PY -m speechdec.hb02.evaluate $R/hb02/t15 t15
  $M.hb02_t15 "$H5" $R/hb02/t15 classify
}
libribrain() {
  # For each k: seed 0 with the T15 augmentation on and off; the setting with the lower validation loss is used for
  # the other seeds (k=100: 10 seeds, k=10: 3 seeds) and for a shuffled-label control at k=100.
  mkdir -p $O
  for k in 100 10; do
    for a in on off; do [ -f $O/k${k}_seed0_aug$a.json ] || $M.libribrain_t15 "$G" $k 0 $O/k${k}_seed0_aug$a.json --aug $a; done
    A=$($PY -c "import json; v = {a: json.load(open('$O/k${k}_seed0_aug' + a + '.json'))['best_val_loss'] for a in ('on', 'off')}; print('on' if v['on'] <= v['off'] else 'off')")
    echo "k=$k augmentation chosen on validation: $A"
    cp $O/k${k}_seed0_aug$A.json $O/k${k}_seed0.json
    if [ $k = 100 ]; then S="1 2 3 4 5 6 7 8 9"; else S="1 2"; fi
    for s in $S; do [ -f $O/k${k}_seed$s.json ] || $M.libribrain_t15 "$G" $k $s $O/k${k}_seed$s.json --aug $A; done
    if [ $k = 100 ]; then [ -f $O/k100null_seed0.json ] || $M.libribrain_t15 "$G" 100 0 $O/k100null_seed0.json --aug $A --shuffle_labels; fi
  done
}
summarize() { $M.summarize_t15; }

for s in ${@:-podcast hb02 libribrain summarize}; do echo "== t15dec: $s"; $s; done
echo T15DEC_DONE

#!/bin/bash
# Ideas 2 and 3: data-amount curve and electrode-region ablation (ridge decoder).
source /share/naplab/users/wc2973/Computer_and_brain/code/env.sh
cd /share/naplab/users/wc2973/Computer_and_brain
TG="mel phoneme hubert:1 hubert:9 wav2vec2:7 whisper:12"
for f in 0.167 0.333 0.667; do
  $PY code/podcast/ridge_exp.py --tag frac$f --train_frac $f --targets $TG
done
$PY code/podcast/ridge_exp.py --tag aud --elec aud --targets $TG
$PY code/podcast/ridge_exp.py --tag nonaud --elec nonaud --targets $TG
echo EXTRAS_DONE

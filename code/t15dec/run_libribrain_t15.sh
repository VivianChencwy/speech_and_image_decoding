#!/bin/bash
# LibriBrain with the T15 decoder: for each k, seed 0 with augmentation on and off; the setting with the lower
# validation loss is used for the other seeds (k=100: 10 seeds, k=10: 3 seeds, as the official-CNN runs) and
# for a label-shuffled control at k=100.  Usage: run_libribrain_t15.sh <groups_dir> <python> <k> [<k> ...]
G=$1; PY=$2; shift 2; KS="$@"
cd /share/naplab/users/wc2973/Computer_and_brain
O=results/libribrain/t15; mkdir -p $O
P="$PY -I code/t15dec/libribrain_t15.py"
pick() {  # $1 = k -> prints on|off
  $PY -I -c "import json; a=json.load(open('$O/k$1_seed0_augon.json'))['best_val_loss']; b=json.load(open('$O/k$1_seed0_augoff.json'))['best_val_loss']; print('on' if a <= b else 'off')"
}
for k in $KS; do
  for a in on off; do [ -f $O/k${k}_seed0_aug$a.json ] || $P $G $k 0 $O/k${k}_seed0_aug$a.json --aug $a; done
  A=$(pick $k); echo "k=$k augmentation chosen on validation: $A"
  cp $O/k${k}_seed0_aug$A.json $O/k${k}_seed0.json
  if [ $k = 100 ]; then S="1 2 3 4 5 6 7 8 9"; else S="1 2"; fi
  for s in $S; do [ -f $O/k${k}_seed$s.json ] || $P $G $k $s $O/k${k}_seed$s.json --aug $A; done
  if [ $k = 100 ]; then [ -f $O/k100null_seed0.json ] || $P $G 100 0 $O/k100null_seed0.json --aug $A --shuffle_labels; fi
done
echo LIBRIBRAIN_T15_DONE

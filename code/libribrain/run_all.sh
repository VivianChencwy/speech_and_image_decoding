#!/bin/bash
# LibriBrain phoneme reproduction: k=100 x 10 seeds, class-weighted k=100 x 3 seeds,
# label-shuffled null x 2 seeds, k=10 x 3 seeds.
source /share/naplab/users/wc2973/Computer_and_brain/code/env.sh
cd /share/naplab/users/wc2973/Computer_and_brain
G=$LOCAL/libribrain/groups; O=results/libribrain/avg; P="$LOCAL/env_pnpl/bin/python -I code/libribrain/train_avg.py"
for s in 1 2 3 4 5 6 7 8 9; do $P $G 100 $s $O/k100_seed$s.json; done
for s in 0 1 2; do $P $G 100 $s $O/k100w_seed$s.json --weighted; done
for s in 0 1; do $P $G 100 $s $O/k100null_seed$s.json --shuffle_labels; done
for s in 0 1 2; do $P $G 10 $s $O/k10_seed$s.json; done
echo RUN_ALL_DONE

#!/bin/bash
# Podcast ECoG (Zada et al. 2025; OpenNeuro ds005574, CC0): the parts used here (high-gamma derivatives, stimuli,
# electrode tables), about 5 GB. Files that are already complete are skipped.
# Usage: bash scripts/download_podcast.sh     -> $SPEECHDEC_DATA/podcast
set -u
source "$(dirname "$0")/config.sh"
OUT="$SPEECHDEC_DATA/podcast"
BASE=https://s3.amazonaws.com/openneuro.org
list() { curl -s "$BASE?list-type=2&prefix=$1" | tr '<' '\n' | grep '^Key>' | sed 's/^Key>//'; }
{
  list ds005574/stimuli/ | grep -v gpt2-xl/features
  list ds005574/derivatives/ecogprep/ | grep -E 'desc-highgamma|\.json|\.tsv'
  list ds005574/code/
  for s in 01 02 03 04 05 06 07 08 09; do list ds005574/sub-$s/ieeg/ | grep -E '\.tsv|\.json'; done
  echo ds005574/README; echo ds005574/participants.tsv; echo ds005574/dataset_description.json
} | while read k; do
  f="$OUT/${k#ds005574/}"; mkdir -p "$(dirname "$f")"
  [ -s "$f" ] || curl -s -f --retry 5 -C - -o "$f" "$BASE/$k" || echo "FAIL $k"
done
echo DONE

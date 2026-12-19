#!/bin/bash
# SingleWordProductionDutch (Verwoert et al. 2022; https://osf.io/nrgx6): 10 participants, sEEG + audio, about 6 GB.
# Usage: bash scripts/download_dutch.sh       -> $SPEECHDEC_DATA/dutch/SingleWordProductionDutch-iBIDS
set -e
source "$(dirname "$0")/config.sh"
D="$SPEECHDEC_DATA/dutch"; mkdir -p "$D"
curl -L -f --retry 10 -C - -o "$D/SingleWordProductionDutch-iBIDS.zip" https://osf.io/download/g6q5m/
unzip -q -n "$D/SingleWordProductionDutch-iBIDS.zip" -d "$D"
ls "$D/SingleWordProductionDutch-iBIDS" | head -3 && echo DUTCH_OK

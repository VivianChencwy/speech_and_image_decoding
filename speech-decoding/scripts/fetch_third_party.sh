#!/bin/bash
# Clone the third-party repositories this project runs or ports from, at the commits used for the report.
#   SingleWordProductionDutch   official feature extraction + linear reconstruction (run unmodified; scripts/run_dutch.sh)
#   brain-to-voice-2025         T15 decoder definition and inference utilities (speechdec/b2v/synth.py imports them)
# Usage: bash scripts/fetch_third_party.sh
set -e
source "$(dirname "$0")/config.sh"
mkdir -p "$ROOT/third_party" && cd "$ROOT/third_party"
get() {  # url commit
  local d; d=$(basename "$1" .git)
  [ -d "$d/.git" ] || git clone "$1" "$d"
  git -C "$d" checkout -q "$2" && echo "$d @ $2"
}
get https://github.com/neuralinterfacinglab/SingleWordProductionDutch.git cfb563696a8d44207532e3777ba6c5aabaf68805
get https://github.com/Neuroprosthetics-Lab/brain-to-voice-2025.git cff4875decd35ff0f98a944035377a25b43ba79c

#!/bin/bash
# T15 brain-to-voice (Wairagkar et al. 2025): synthesis with the authors' decoders + Whisper evaluation
# (REPORT.md, section 8). Stages, in this order by default:
#   control   day 482, 10 held-out blocks, 50-word vocabulary; neural synthesis vs the participant's residual speech
#   sessions  every evaluation trial of the sessions that ship a decoder; offline synthesis vs the stored closed-loop audio
# Data (Dryad doi:10.5061/dryad.2280gb64f, downloaded in a browser) is expected as
#   $SPEECHDEC_DATA/t15/t15_control_experiment/   and   $SPEECHDEC_DATA/t15/t15_neural_data/t15_day*/
# Usage: bash scripts/run_t15.sh [stage ...]
set -e
source "$(dirname "$0")/config.sh"; cd "$ROOT"; R="$SPEECHDEC_RESULTS"
D="$SPEECHDEC_DATA/t15"
synth() { env LD_LIBRARY_PATH="$B2V_ENV/lib" TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true "$B2V_ENV/bin/python" speechdec/b2v/synth.py \
              "$1" "$D" "$R/b2v/$1" third_party/brain-to-voice-2025 "$LPCNET_DIR"; }

control() {
  synth control
  $PY -m speechdec.b2v.evaluate $R/b2v/control $R/b2v/control/manifest_control.csv neural stethoscope
  $PY -m speechdec.b2v.make_demo $R/b2v/control control 8
}
sessions() {  # resumable: finished sessions are skipped (results/b2v/sessions/parts)
  synth sessions
  $PY -m speechdec.b2v.evaluate $R/b2v/sessions $R/b2v/sessions/manifest_sessions.csv neural closedloop
  $PY -m speechdec.b2v.make_demo $R/b2v/sessions sessions 8
}

for s in ${@:-control sessions}; do echo "== t15: $s"; $s; done
echo T15_DONE

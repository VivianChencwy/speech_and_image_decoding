# Sourced by every script in this directory. Override any variable in the environment before calling a script,
# e.g.  SPEECHDEC_ENVS=/local/envs SPEECHDEC_WORK=/local/work bash scripts/run_podcast.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SPEECHDEC_ENVS="${SPEECHDEC_ENVS:-$ROOT/envs}"      # Python environments built by scripts/setup_env*.sh
export SPEECHDEC_DATA="${SPEECHDEC_DATA:-$ROOT/data}"      # downloaded datasets
export SPEECHDEC_RESULTS="${SPEECHDEC_RESULTS:-$ROOT/results}"   # tables, figures, predictions, audio
export SPEECHDEC_WORK="${SPEECHDEC_WORK:-$ROOT/work}"      # bulky intermediate files (features, groups, full-session audio)
export PY="${PY:-$SPEECHDEC_ENVS/main/bin/python}"         # main environment (PyTorch)
export PY_DUTCH="${PY_DUTCH:-$SPEECHDEC_ENVS/dutch/bin/python}"   # 2022-era environment for the official Verwoert scripts
export B2V_ENV="${B2V_ENV:-$SPEECHDEC_ENVS/b2v}"           # TensorFlow 2.10 environment for the T15 decoders
export LPCNET_DIR="${LPCNET_DIR:-$SPEECHDEC_ENVS/LPCNet/LPCNet-master}"   # directory that contains lpcnet_demo
MAMBA="${MAMBA:-$(command -v micromamba || command -v mamba || command -v conda)}"

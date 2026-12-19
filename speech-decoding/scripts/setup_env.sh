#!/bin/bash
# Main Python environment (Python 3.11, PyTorch 2.5.1 + CUDA 12.1) used by every experiment except the two
# third-party pipelines (scripts/setup_env_dutch.sh, scripts/setup_env_b2v.sh).
# Usage: bash scripts/setup_env.sh            -> $SPEECHDEC_ENVS/main   (default <repo>/envs/main)
# On a cluster with a slow shared file system, point SPEECHDEC_ENVS at node-local disk first.
set -e
source "$(dirname "$0")/config.sh"
P="$SPEECHDEC_ENVS/main"
"$MAMBA" create -y -p "$P" -c conda-forge python=3.11 pip
"$P/bin/pip" install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# wheels only (old systems cannot build e.g. contourpy from source), except the three packages that ship no wheel
"$P/bin/pip" install --no-cache-dir --only-binary=:all: --no-binary=encodec,g2p-en,distance -r "$ROOT/requirements.txt"
"$P/bin/pip" install --no-cache-dir --no-deps -e "$ROOT"
"$P/bin/python" -c "import torch, vocos, pnpl, speechdec; print('ENV_OK', torch.__version__, torch.cuda.is_available())"

#!/bin/bash
# Environment for the unmodified official scripts of Verwoert et al. 2022 (third_party/SingleWordProductionDutch).
# They rely on APIs removed from current NumPy / SciPy, so they get 2022-era versions.
# Usage: bash scripts/setup_env_dutch.sh      -> $SPEECHDEC_ENVS/dutch
set -e
source "$(dirname "$0")/config.sh"
P="$SPEECHDEC_ENVS/dutch"
"$MAMBA" create -y -p "$P" -c conda-forge python=3.9 pip
"$P/bin/pip" install --no-cache-dir --only-binary=:all: "numpy==1.21.6" "scipy==1.7.3" "scikit-learn==1.0.2" \
    "pandas==1.3.5" "pynwb==2.0.1" "hdmf==3.3.1" "h5py==3.6.0" matplotlib
"$P/bin/python" -c "import pynwb, sklearn; print('ENV_DUTCH_OK')"

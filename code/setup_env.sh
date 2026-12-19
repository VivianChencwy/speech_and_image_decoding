#!/bin/bash
# Build the Python environment. Usage: setup_env.sh <env_prefix>
# The shared NFS volume is very slow for many small files, so the prefix should be on node-local disk.
set -e
P=$1
export CONDA_PKGS_DIRS=$(dirname "$P")/mamba_pkgs
micromamba create -y -p "$P" -c conda-forge python=3.11 pip
"$P/bin/pip" install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# --only-binary: the node runs CentOS 7 (glibc 2.17); let pip pick versions that still ship compatible wheels
"$P/bin/pip" install --no-cache-dir --only-binary=:all: numpy scipy scikit-learn pandas h5py mne matplotlib "transformers==4.46.3" soundfile \
    librosa pynwb pystoi jiwer tqdm pyyaml omegaconf editdistance nltk nilearn
# pure-python sdists (need numpy already installed)
"$P/bin/pip" install --no-cache-dir distance g2p_en
"$P/bin/python" -c "import torch;print('ENV_OK', torch.__version__, torch.cuda.is_available())"

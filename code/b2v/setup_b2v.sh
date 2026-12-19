#!/bin/bash
# Environment for the Wairagkar 2025 brain-to-voice code (TF 2.10) + LPCNet vocoder, on node-local disk.
# Usage: setup_b2v.sh <prefix_dir>   (creates <prefix_dir>/env_b2v and <prefix_dir>/LPCNet)
set -e
D=$1; P=$D/env_b2v
export CONDA_PKGS_DIRS=$D/mamba_pkgs
micromamba create -y -p "$P" -c conda-forge python=3.9.16 "cudatoolkit=11.2" "cudnn=8.1.0" ffmpeg libtool automake autoconf make
# TF 2.10 GPU wheels are no longer on conda-forge; official recipe: conda CUDA 11.2 + cuDNN 8.1, pip tensorflow<2.11
"$P/bin/pip" install --no-cache-dir --only-binary=:all: "tensorflow==2.10.1" "numpy==1.23.5" "scipy==1.10.0" "h5py==3.8.0" \
    "librosa==0.9.2" soundfile matplotlib pyyaml pandas
"$P/bin/pip" install --no-cache-dir "keras-self-attention==0.51.0"   # sdist only
mkdir -p "$P/etc/conda/activate.d"
LD_LIBRARY_PATH=$P/lib "$P/bin/python" -c "import tensorflow as tf;print('TF_OK', tf.__version__, tf.config.list_physical_devices('GPU'))"
# LPCNet (xiph master, as in the repo's config path LPCNet/LPCNet-master)
mkdir -p $D/LPCNet && cd $D/LPCNet
wget -q -O master.zip https://github.com/xiph/LPCNet/archive/refs/heads/master.zip
rm -rf LPCNet-master && "$P/bin/python" -c "import zipfile;zipfile.ZipFile('master.zip').extractall('.')" && chmod +x LPCNet-master/*.sh
cd LPCNet-master
export PATH=$P/bin:$PATH
./autogen.sh
./configure --disable-shared CFLAGS="-O3 -march=native -std=gnu99"
make -j4
ls -la lpcnet_demo && echo LPCNET_OK

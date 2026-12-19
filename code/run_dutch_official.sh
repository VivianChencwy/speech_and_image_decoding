#!/bin/bash
# Reproduction 1: run the unmodified official scripts of Verwoert et al. 2022.
# They rely on APIs removed from current NumPy/SciPy, so they get their own environment with
# 2022-era versions (python 3.9, numpy 1.21, scipy 1.7, scikit-learn 1.0, pynwb 2.0).
source /share/naplab/users/wc2973/Computer_and_brain/code/env.sh
REPO=/share/naplab/users/wc2973/Computer_and_brain/third_party/SingleWordProductionDutch
cd $LOCAL/dutch_run
$LOCAL/env_dutch/bin/python $REPO/extract_features.py && $LOCAL/env_dutch/bin/python $REPO/reconstruction_minimal.py
echo OFFICIAL_DONE

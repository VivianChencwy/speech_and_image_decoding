#!/bin/bash
# T15 brain-to-voice, all sessions: wait for upload -> sha256 -> extract to local disk -> synthesize -> Whisper eval.
# Every stage is idempotent / resumable: re-running this script skips what is already done
# (markers in results/b2v/sessions/stages/, per-session parts in results/b2v/sessions/parts/).
# Usage: nohup setsid bash code/b2v/run_sessions.sh > results/b2v/sessions/chain.log 2>&1 &
set -e
R=/share/naplab/users/wc2973/Computer_and_brain
source $R/code/env.sh
ZIP=$R/data/t15_neural_data.zip
SIZE=26158469306
SHA=26e40f7aa693345a181ad175d9f0b3dbadadc45a82a9461711da2fdc0e1292dc
OUT=$R/results/b2v/sessions
ST=$OUT/stages; mkdir -p $ST
DATA=$LOCAL/b2v_data
log() { echo "[$(date '+%F %T')] $*"; }

# 1. wait for upload (size reached and no growth for 2 min)
while [ "$(stat -c %s $ZIP 2>/dev/null || echo 0)" -lt $SIZE ]; do sleep 60; done
log "upload size reached"; sleep 120

# 2. checksum (marker on shared disk, tied to file mtime)
M=$(stat -c %Y $ZIP)
if [ "$(cat $ST/sha_ok 2>/dev/null)" != "$M" ]; then
  log "sha256 ..."; got=$(sha256sum $ZIP | cut -d' ' -f1)
  if [ "$got" != "$SHA" ]; then log "SHA_MISMATCH $got"; echo "CHAIN_FAILED sha"; exit 1; fi
  echo $M > $ST/sha_ok; log "sha256 OK"
fi

# 3. extract to local disk (marker on local disk: /tmp is wiped on a node change)
if [ ! -f $DATA/.neural_extracted ]; then
  log "extracting ..."; mkdir -p $DATA
  $LOCAL/env_b2v/bin/python -I -c "import zipfile,sys;z=zipfile.ZipFile(sys.argv[1]);z.extractall(sys.argv[2]);print(len(z.namelist()),'files')" $ZIP $DATA
  touch $DATA/.neural_extracted; log "extracted"
fi
# the zip top-level folder is Dryad_T15_all/ (sessions t15_dayXXX/ inside)
[ -e $DATA/t15_neural_data ] || ln -sfn "$(dirname "$(find $DATA -maxdepth 3 -type d -name "t15_day*" | grep -v -e control -e __MACOSX | head -1)")" $DATA/t15_neural_data
find $DATA/t15_neural_data -maxdepth 2 | sort | head -80 > $OUT/data_tree.txt
ls $DATA/t15_neural_data | wc -l | xargs echo "session dirs:"
ls $DATA/t15_neural_data/*/brain2voice_*.h5 2>/dev/null | wc -l | xargs echo "decoders:"

# 4. synthesis (resumable per session)
if [ ! -f $ST/synth_ok ]; then
  log "synthesis ..."
  cd $R
  env LD_LIBRARY_PATH=$LOCAL/env_b2v/lib TF_CPP_MIN_LOG_LEVEL=2 $LOCAL/env_b2v/bin/python -I code/b2v/synth_b2v.py \
      sessions $DATA $OUT $R/third_party/brain-to-voice-2025 $R/tools
  touch $ST/synth_ok; log "synthesis done"
fi

# 5. Whisper evaluation
if [ ! -f $ST/eval_ok ]; then
  log "eval ..."
  cd $R; export HF_HOME NLTK_ALLOW_PROXIED_URLOPEN
  $PY code/b2v/eval_b2v.py $OUT $OUT/manifest_sessions.csv neural
  touch $ST/eval_ok; log "eval done"
fi
echo "CHAIN_DONE"

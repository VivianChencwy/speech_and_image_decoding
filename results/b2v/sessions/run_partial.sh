# partial-download run (7 decoder sessions present); resumable per session
set -e
source /share/naplab/users/wc2973/Computer_and_brain/code/env.sh; cd /share/naplab/users/wc2973/Computer_and_brain
env LD_LIBRARY_PATH=$LOCAL/env_b2v/lib TF_CPP_MIN_LOG_LEVEL=2 $LOCAL/env_b2v/bin/python -I code/b2v/synth_b2v.py sessions $LOCAL/b2v_partial /share/naplab/users/wc2973/Computer_and_brain/results/b2v/sessions /share/naplab/users/wc2973/Computer_and_brain/third_party/brain-to-voice-2025 /share/naplab/users/wc2973/Computer_and_brain/tools
export HF_HOME NLTK_ALLOW_PROXIED_URLOPEN
$PY code/b2v/eval_b2v.py /share/naplab/users/wc2973/Computer_and_brain/results/b2v/sessions /share/naplab/users/wc2973/Computer_and_brain/results/b2v/sessions/manifest_sessions.csv neural closedloop
echo PARTIAL_DONE

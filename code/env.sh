# source this before running anything
export LOCAL=${LOCAL:-/tmp/$USER/speechdec}   # node-local disk for environments and caches
export PY="$LOCAL/env/bin/python -I"
export PODCAST_CACHE=$LOCAL/podcast_cache
export HF_HOME=$LOCAL/hf
export NLTK_ALLOW_PROXIED_URLOPEN=1

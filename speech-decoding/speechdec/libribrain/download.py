"""Download the preprocessed LibriBrain MEG (serialised .h5) and event files for all 7 books."""
import sys
from huggingface_hub import snapshot_download

snapshot_download("pnpl/LibriBrain", repo_type="dataset", local_dir=sys.argv[1], max_workers=4,
                  allow_patterns=["Sherlock*/derivatives/serialised/*bads+headpos+sss+notch+bp+ds_meg.h5",
                                  "Sherlock*/derivatives/events/*.tsv"])
print("DOWNLOAD_DONE", flush=True)

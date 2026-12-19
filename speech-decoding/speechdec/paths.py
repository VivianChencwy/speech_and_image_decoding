"""Project paths.

Everything lives under the repository root by default. Each location can be moved with an
environment variable, e.g. to keep large arrays on a fast local disk:

  SPEECHDEC_DATA      downloaded datasets                      (default <repo>/data)
  SPEECHDEC_RESULTS   tables, figures, predictions, audio      (default <repo>/results)
  PODCAST_CACHE       derived 50-Hz Podcast arrays (about 6 GB) (default <data>/podcast_cache)
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("SPEECHDEC_ROOT", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("SPEECHDEC_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("SPEECHDEC_RESULTS", ROOT / "results"))
THIRD_PARTY = Path(os.environ.get("SPEECHDEC_THIRD_PARTY", ROOT / "third_party"))

PODCAST_RAW = DATA / "podcast"                                    # OpenNeuro ds005574 subset
PODCAST_CACHE = Path(os.environ.get("PODCAST_CACHE", DATA / "podcast_cache"))

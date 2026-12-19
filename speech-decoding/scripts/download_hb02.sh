#!/bin/bash
# HB02 (Chen et al. 2024; Mendeley Data doi:10.17632/fp4bv9gtwk.2, CC BY 4.0): one HDF5 file (1.2 GB) with ECoG and audio.
# Usage: bash scripts/download_hb02.sh        -> $SPEECHDEC_DATA/hb02/HB02.h5
# The host sometimes answers scripted requests with a browser challenge (HTTP 403). In that case download HB02.h5
# in a browser from https://data.mendeley.com/datasets/fp4bv9gtwk/2 into that folder and re-run this script,
# which then only verifies the checksum.
source "$(dirname "$0")/config.sh"
D="$SPEECHDEC_DATA/hb02"; mkdir -p "$D"
[ -s "$D/HB02.h5" ] || curl -L -f --retry 3 -o "$D/HB02.h5" \
  "https://data.mendeley.com/public-files/datasets/fp4bv9gtwk/files/1360e65e-9f66-49c7-8f42-b0ea9c677a6b/file_downloaded" \
  || { rm -f "$D/HB02.h5"; echo "Scripted download refused: fetch HB02.h5 in a browser from https://data.mendeley.com/datasets/fp4bv9gtwk/2 into $D"; exit 1; }
echo "018294464a291521a6f6c14878ec04dd95ac3e953123dfe3c54a75d1f9c8aa5d  $D/HB02.h5" | sha256sum -c

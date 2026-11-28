#!/usr/bin/env bash
# The meadow README pipeline end to end on KCLOUD.
#   usage: [EA=--edge-aware] [BLEND=--poisson] [SB=--shared-background] [FROM=DIR | ANCHORS=DIR] scripts/meadow_pipeline.sh OUT
# FROM reuses anchors/world/completed of an earlier run with the same EA and SB (only expansion reruns).
# ANCHORS reuses only the SDXL anchors of an earlier run (they do not depend on any option).
set -eo pipefail
source ~/worldgen/runs/gsplat_activate.sh   # conda activation is not nounset-safe
source ~/models/paths.env                  # SDXL_DIR, DA2_DIR (DA2 Metric Outdoor Large)
set -u
cd "$(dirname "$0")/.." && export PYTHONPATH=$PWD
O=$1; EA=${EA:-}; BLEND=${BLEND:-}; SB=${SB:-}; mkdir -p "$O"
if [ -n "${FROM:-}" ]; then
  cp -r "$FROM/anchors" "$FROM/world" "$FROM/completed" "$FROM/candidates" "$O/"
else
  if [ -n "${ANCHORS:-}" ]; then cp -r "$ANCHORS/anchors" "$O/"; else
    python -m reconstruction.meadow_sdxl --model "$SDXL_DIR" --seeds 241113 --output "$O/anchors"; fi
  python -m reconstruction.meadow_world $EA $SB --model "$SDXL_DIR" --depth "$DA2_DIR" --anchors "$O/anchors" --seed 241113 --output "$O/world"
  python -m reconstruction.meadow_disocclusion $EA --source "$O/world" --output "$O/completed"
  mkdir -p "$O/candidates" && cp "$O/anchors/sampling.json" "$O/candidates/sampling.json"
fi
python -m reconstruction.meadow_expand $EA $BLEND --root "$O" --model "$SDXL_DIR" --depth "$DA2_DIR" --output "$O/expanded"
python -m reconstruction.meadow_expand_viewer --root "$O" --output "$O/expanded"
python -m reconstruction.meadow_expand_gaps $EA --root "$O" --source "$O/expanded" --output "$O/expanded/refined"
python -m reconstruction.meadow_expand_viewer --root "$O" --output "$O/expanded" --repair "$O/expanded/refined"
python -m reconstruction.meadow_expand_gaps $EA --root "$O" --source "$O/expanded" --output "$O/expanded/explore" --background
python -m reconstruction.meadow_expand_viewer --root "$O" --output "$O/expanded" --repair "$O/expanded/explore"
echo PIPELINE_DONE

#!/usr/bin/env bash
# The meadow README pipeline end to end on KCLOUD.  usage: [EA=--edge-aware] scripts/meadow_pipeline.sh OUT
set -euo pipefail
source ~/worldgen/runs/gsplat_activate.sh
source ~/models/paths.env            # SDXL_DIR, DA2_DIR (DA2 Metric Outdoor Large)
cd "$(dirname "$0")/.." && export PYTHONPATH=$PWD
O=$1; EA=${EA:-}; mkdir -p "$O"
python -m reconstruction.meadow_sdxl --model "$SDXL_DIR" --seeds 241113 --output "$O/anchors"
python -m reconstruction.meadow_world $EA --model "$SDXL_DIR" --depth "$DA2_DIR" --anchors "$O/anchors" --seed 241113 --output "$O/world"
python -m reconstruction.meadow_disocclusion $EA --source "$O/world" --output "$O/completed"
mkdir -p "$O/candidates" && cp "$O/anchors/sampling.json" "$O/candidates/sampling.json"
python -m reconstruction.meadow_expand $EA --root "$O" --model "$SDXL_DIR" --depth "$DA2_DIR" --output "$O/expanded"
python -m reconstruction.meadow_expand_viewer --root "$O" --output "$O/expanded"
python -m reconstruction.meadow_expand_gaps $EA --root "$O" --source "$O/expanded" --output "$O/expanded/refined"
python -m reconstruction.meadow_expand_viewer --root "$O" --output "$O/expanded" --repair "$O/expanded/refined"
python -m reconstruction.meadow_expand_gaps $EA --root "$O" --source "$O/expanded" --output "$O/expanded/explore" --background
python -m reconstruction.meadow_expand_viewer --root "$O" --output "$O/expanded" --repair "$O/expanded/explore"
echo PIPELINE_DONE

#!/usr/bin/env bash
# Score one meadow run the way docs/meadow-inpainting/README.md does, plus the submission's cameras.
#   usage: scripts/meadow_eval.sh runs/OUT   (on KCLOUD; needs ~/worldgen-submission for the cameras)
# Writes runs/OUT/eval/{dust,seams.json,inspect/}.
set -eo pipefail
source ~/worldgen/runs/gsplat_activate.sh
set -u
cd "$(dirname "$0")/.." && export PYTHONPATH=$PWD
O=$1; BASE=${BASE:-runs/meadow-base}; E=$O/eval; mkdir -p "$E"
W=$O/expanded/explore
python -m reconstruction.meadow_dust --world $W/world.npz --path $W/world.json \
  --anchor-rgbd $BASE/world/Front-rgbd.npz --boxes-from $BASE/expanded/explore/world.npz \
  --frames 15 41 45 61 102 123 --seam-every 6 --output $E/dust
python -m reconstruction.meadow_seam_by_station --run $O --output $E/seams.json
python -m reconstruction.meadow_inspect --submission ~/worldgen-submission \
  --world base=$BASE/expanded/explore/world.npz --world "$(basename $O)=$W/world.npz" --output $E/inspect
echo EVAL_DONE

#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s MODEL_DIRECTORY NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

submission_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
model_dir="$(cd -- "$1" && pwd)"
python "$submission_dir/models.py" "$model_dir"
mkdir -- "$2"
output_dir="$(cd -- "$2" && pwd)"

cd -- "$submission_dir/src"
pipeline=(python -m reconstruction.map_guided)
settings=(
    --variant baseline
    --sdxl "$model_dir/SDXL"
    --da3 "$model_dir/DA3METRIC-LARGE"
    --ground-segmenter "$model_dir/segmenter"
    --steps 26 --cfg 6.5 --group-offload --separate-sky
)

"${pipeline[@]}" generate "$submission_dir/inputs/plan.json" "${settings[@]}" \
    --views View00.center View02.center View05.center View08.center View11.center View14.center \
    --output "$output_dir/initial"

"${pipeline[@]}" generate "$submission_dir/inputs/repair-plan.json" "${settings[@]}" \
    --repair-holes --state "$output_dir/initial/world.npz" \
    --views View00.center View04.center View07.center View10.center View14.center \
    --output "$output_dir/repaired"

"${pipeline[@]}" render "$submission_dir/inputs/plan.json" \
    --state "$output_dir/repaired/world.npz" --rgb-only --output "$output_dir/rendered"

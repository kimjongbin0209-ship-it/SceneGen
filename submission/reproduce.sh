#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s MODEL_DIRECTORY NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

package_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
model_dir="$(cd -- "$1" && pwd)"
python "$package_dir/models.py" "$model_dir"
mkdir -- "$2"
output_dir="$(cd -- "$2" && pwd)"

export PYTHONPATH="$package_dir/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -m reconstruction.meadow_sdxl --model "$model_dir/SDXL" \
    --seeds 241110 241111 241112 241113 --output "$output_dir/candidates"
python -m reconstruction.meadow_world --model "$model_dir/SDXL" --depth "$model_dir/DA2" \
    --anchors "$output_dir/candidates" --seed 241113 --output "$output_dir/world"
python -m reconstruction.meadow_disocclusion --source "$output_dir/world" --output "$output_dir/completed"
python -m reconstruction.meadow_expand --root "$output_dir" --model "$model_dir/SDXL" \
    --depth "$model_dir/DA2" --output "$output_dir/expanded"
python -m reconstruction.meadow_expand_viewer --root "$output_dir" --output "$output_dir/expanded"
python -m reconstruction.meadow_expand_gaps --root "$output_dir" --source "$output_dir/expanded" \
    --output "$output_dir/expanded/refined"
python -m reconstruction.meadow_expand_viewer --root "$output_dir" --output "$output_dir/expanded" \
    --repair "$output_dir/expanded/refined"
python -m reconstruction.meadow_expand_gaps --root "$output_dir" --source "$output_dir/expanded" \
    --output "$output_dir/expanded/explore" --background
python -m reconstruction.meadow_expand_viewer --root "$output_dir" --output "$output_dir/expanded" \
    --repair "$output_dir/expanded/explore"

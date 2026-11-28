#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: %s MODEL_DIRECTORY NEW_OUTPUT_DIRECTORY [detailed|simple]\n' "$0" >&2
    exit 2
fi

submission_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
experiment="${3:-detailed}"
case "$experiment" in
    detailed)
        plan="$submission_dir/inputs/plan.json"
        repair_plan="$submission_dir/inputs/repair-plan.json"
        ;;
    simple)
        plan="$submission_dir/inputs/simple-plan.json"
        repair_plan="$plan"
        ;;
    *)
        printf 'Expected detailed or simple, received %s\n' "$experiment" >&2
        exit 2
        ;;
esac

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
    --group-offload --separate-sky
)

"${pipeline[@]}" generate "$plan" "${settings[@]}" --steps 26 --cfg 6.5 \
    --views View00.center View02.center View05.center View08.center View11.center View14.center \
    --output "$output_dir/initial"

"${pipeline[@]}" generate "$repair_plan" "${settings[@]}" --steps 26 --cfg 6.5 \
    --repair-holes --state "$output_dir/initial/world.npz" \
    --views View00.center View04.center View07.center View10.center View14.center \
    --output "$output_dir/repaired"

world="$output_dir/repaired/world.npz"
if [[ "$experiment" == simple ]]; then
    "${pipeline[@]}" render "$plan" \
        --state "$output_dir/initial/world.npz" --rgb-only --output "$output_dir/before-rendered"

    "${pipeline[@]}" generate "$submission_dir/inputs/simple-appearance-plan.json" \
        "${settings[@]}" --steps 28 --cfg 7.0 --repair-holes --state "$output_dir/initial/world.npz" \
        --views View07.center View10.center --output "$output_dir/appearance"

    "${pipeline[@]}" refine-repair "$plan" --initial "$output_dir/initial" \
        --repair "$output_dir/repaired" --appearance "$output_dir/appearance" \
        --view View07.center --output "$output_dir/refined"
    world="$output_dir/refined/world.npz"
fi

"${pipeline[@]}" render "$plan" --state "$world" --rgb-only --output "$output_dir/rendered"

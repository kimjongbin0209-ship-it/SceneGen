#!/usr/bin/env bash
set -eEuo pipefail
batch="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname -- "$batch")"
. ./runtime.sh
distill="$job/da2-distillation.yjlKf0"
prior="$job/da2-sixsteps.E8BvFN"
masked="$job/da2-solver-mask.YOLL2t"
rollout="$job/da2-rollout.Mbllvf"
prefix="$job/da2-prefix-ab.c7p7EZ"
common="$job/da2-lcm.peTZXy/study"
export PATH="/run/cs378-village-panorama.zRueaZxC/bin:$PATH"
export PYTHONPATH="$batch:$masked:$prior:$rollout:$prefix:$common:$distill/study:$verified/runtime:$source:$source/src:$runtime/site"

status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee "$batch/status"; }
stamp() { date -u +%FT%TZ > "$batch/$1"; }
trap 'status "FAILED on line $LINENO"' ERR

train=(
    "$batch/train_residual_head.py" --output "$batch" --manifest "$batch/residual_train_inputs.json"
    --source "$source" --sdxl "$runtime/model-cache/SDXL" --cache "$batch/teacher-cache"
    --old-manifest "$distill/study/distillation_inputs.json" --holdout "$prior/rollout_holdout.json"
    --adapter "$prior/train/mse-rgb/adapter.safetensors"
)
evaluate=(
    "$batch/evaluate_residual_head.py" --batch "$batch" --prior "$prior" --masked "$masked"
    --source "$source" --sdxl "$runtime/model-cache/SDXL" --cache "$distill/cache"
    --manifest "$distill/study/distillation_inputs.json"
    --depth "$verified/models/DA2-small" --cuda-bootstrap "$bootstrap"
)
case "${1:?Specify train or evaluate}" in
    train)
        stamp training.started
        if ! test -s "$batch/teacher-cache/cache-report.json"; then
            status "generating 19-step teachers for the 16 train-only prompts and seeds"
            "$python" -u "$bootstrap" "$distill/study/cache_teacher.py" --manifest "$batch/residual_train_inputs.json" \
                --settings "$source/inputs/unified-scene.json" --sdxl "$runtime/model-cache/SDXL" --output "$batch/teacher-cache"
        fi
        if ! test -s "$batch/prefix-cache/index.json"; then
            status "caching frozen five-step proposals and comparing native prefix"
            "$python" -u "$bootstrap" "${train[@]}"
        fi
        for head in head-one head-matched head-two; do
            status "training $head"
            if ! test -s "$batch/train/$head/training.json"; then
                "$python" -u "$bootstrap" "${train[@]}" --case "$head"
            fi
        done
        stamp training.done
        status "residual training complete"
        ;;
    evaluate)
        test -s "$batch/training.done"
        stamp evaluation.started
        status "generating paired 5-step residual and 6-step masked cases"
        "$python" -u "${evaluate[@]}"
        stamp generation.done
        status "scoring and exporting matched views"
        "$python" -u "$bootstrap" "${evaluate[@]}" --score
        stamp experiment.done
        status "residual evaluation complete"
        ;;
    *)
        printf 'Invalid phase\n' >&2
        exit 2
        ;;
esac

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
test -s "$prior/experiment.done"
test -s "$masked/experiment.done"
common_args=(
    --source "$source" --cache "$distill/cache" --manifest "$distill/study/distillation_inputs.json"
    --sdxl "$runtime/model-cache/SDXL" --prior "$prior"
)
train=("$batch/train_masked_detail.py" "${common_args[@]}" --output "$batch")
evaluate=(
    "$batch/evaluate_masked_detail.py" "${common_args[@]}" --batch "$batch" --masked "$masked"
    --depth "$verified/models/DA2-small" --cuda-bootstrap "$bootstrap"
)
case "${1:?Specify train or evaluate}" in
    train)
        stamp training.started
        if ! test -s "$batch/preparation/calibration.json"; then
            status "calibrating RGB detail with eight training examples"
            "$python" -u "$bootstrap" "${train[@]}"
        fi
        if ! test -s "$batch/pilot.done"; then
            for arm in continue-loss detail; do
                status "$arm: first paired optimizer update"
                "$python" -u "$bootstrap" "${train[@]}" --case "$arm" --stop-after 1
            done
            stamp pilot.done
        fi
        for arm in continue-loss detail; do
            status "$arm: continuing to paired update ten"
            "$python" -u "$bootstrap" "${train[@]}" --case "$arm" --stop-after 10
        done
        stamp training.done
        status "paired training complete"
        ;;
    evaluate)
        test -s "$batch/training.done"
        stamp evaluation.started
        status "generating matched development scenes"
        "$python" -u "${evaluate[@]}"
        stamp generation.done
        status "scoring and exporting matched views"
        "$python" -u "$bootstrap" "${evaluate[@]}" --score
        stamp experiment.done
        status "development evaluation complete"
        ;;
    *)
        printf 'Invalid phase\n' >&2
        exit 2
        ;;
esac

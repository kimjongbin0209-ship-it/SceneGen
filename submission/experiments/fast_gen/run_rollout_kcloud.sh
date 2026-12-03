#!/usr/bin/env bash
set -eEuo pipefail
batch="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname -- "$batch")"
. ./runtime.sh
previous="$PWD/da2-distillation.yjlKf0"
prior="$PWD/da2-prefix-ab.c7p7EZ"
common="$PWD/da2-lcm.peTZXy/study"
sdxl="$runtime/model-cache/SDXL"
depth="$verified/models/DA2-small"
manifest="$previous/study/distillation_inputs.json"
endpoint="$previous/train/endpoint/adapter.safetensors"
export PATH="/run/cs378-village-panorama.zRueaZxC/bin:$PATH"
export PYTHONPATH="$batch:$prior:$common:$verified/runtime:$source:$source/src:$runtime/site"
holdout_sha=6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2

stamp() { date -u +%FT%TZ > "$batch/$1"; }
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$batch/status"; }
trap 'stage "FAILED line $LINENO"' ERR
printf '%s  %s\n' "$holdout_sha" "$batch/rollout_holdout.json" | sha256sum --check --status
if [[ ! -s "$batch/holdout.locked" ]]; then
    chmod a-w "$batch/rollout_holdout.json"
    stamp holdout.locked
fi
training=(
    --source "$source" --sdxl "$sdxl" --cache "$previous/cache" --manifest "$manifest"
    --suffix "$endpoint" --start-checkpoint "$prior/train/prefix/checkpoint.pt"
    --output "$batch" --holdout-sha "$holdout_sha"
)
phase="${1:?Specify pilot, train, or evaluate}"
case "$phase" in
    pilot)
        if [[ ! -s "$batch/preparation/calibration.json" ]]; then
            stage prep
            stamp pilot.started
            "$python" -u "$bootstrap" "$batch/train_rollout.py" "${training[@]}"
        fi
        for condition in c0 c1 c2; do
            stage "pilot $condition"
            "$python" -u "$bootstrap" "$batch/train_rollout.py" "${training[@]}" --case "$condition" --stop-after 10
        done
        stamp pilot.done
        stage pilot_done
        ;;
    train)
        test -s "$batch/pilot.done"
        stamp train.started
        for condition in c0 c1 c2; do
            stage "train $condition"
            "$python" -u "$bootstrap" "$batch/train_rollout.py" "${training[@]}" --case "$condition" --stop-after 50
        done
        stamp train.done
        stage training_done
        ;;
    evaluate)
        test -s "$batch/train.done"
        stamp evaluation.started
        stage development_generation
        "$python" -u "$batch/run_rollout_development.py" --source "$source" --sdxl "$sdxl" --depth "$depth" \
            --cuda-bootstrap "$bootstrap" --cache "$previous/cache" --manifest "$manifest" \
            --endpoint "$endpoint" --batch "$batch"
        stamp generation.done
        stage development_comparison
        "$python" -u "$bootstrap" "$batch/compare_rollout.py" --source "$source" --depth "$depth" \
            --cache "$previous/cache" --batch "$batch" --output "$batch/evidence"
        stamp experiment.done
        stage done
        ;;
    *)
        printf 'Invalid phase %s\n' "$phase" >&2
        exit 2
        ;;
esac

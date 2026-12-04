#!/usr/bin/env bash
set -eEuo pipefail
batch="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname -- "$batch")"
. ./runtime.sh
previous="$job/da2-distillation.yjlKf0"
prior="$job/da2-sixsteps.E8BvFN"
prefix="$job/da2-prefix-ab.c7p7EZ"
rollout="$job/da2-rollout.Mbllvf"
common="$job/da2-lcm.peTZXy/study"
export PATH="/run/cs378-village-panorama.zRueaZxC/bin:$PATH"
export PYTHONPATH="$batch:$prior:$rollout:$prefix:$common:$previous/study:$verified/runtime:$source:$source/src:$runtime/site"

status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee "$batch/status"; }
stamp() { date -u +%FT%TZ > "$batch/$1"; }
trap 'status "FAILED on line $LINENO"' ERR
holdout=6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2
printf '%s  %s\n' "$holdout" "$prior/rollout_holdout.json" | sha256sum --check --status
test -s "$prior/experiment.done"
args=(
    "$batch/evaluate_solver_mask.py" --batch "$batch" --prior "$prior" --source "$source"
    --cache "$previous/cache" --manifest "$previous/study/distillation_inputs.json"
    --sdxl "$runtime/model-cache/SDXL" --depth "$verified/models/DA2-small" --cuda-bootstrap "$bootstrap"
)
case "${1:?Specify pilot or evaluate}" in
    pilot)
        stamp pilot.started
        status "pilot: render paired solver and mask conditions"
        "$python" -u "${args[@]}" --pilot
        status "pilot: audit outputs, latents and fixed-pose scores"
        "$python" -u "$bootstrap" "${args[@]}" --pilot --score
        test -s "$batch/pilot-evidence/summary.json"
        stamp pilot.done
        status "pilot passed"
        ;;
    evaluate)
        test -s "$batch/pilot.done"
        stamp evaluation.started
        status "development: render all eight inputs and two reverse timing groups"
        "$python" -u "${args[@]}"
        stamp generation.done
        status "development: score poses and write comparison sheets"
        "$python" -u "$bootstrap" "${args[@]}" --score
        stamp experiment.done
        status "done"
        ;;
    *)
        printf 'Invalid phase\n' >&2
        exit 2
        ;;
esac

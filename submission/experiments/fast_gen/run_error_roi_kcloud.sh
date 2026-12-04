#!/usr/bin/env bash
set -eEuo pipefail
batch="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname -- "$batch")"
. ./runtime.sh
distill="$job/da2-distillation.yjlKf0"
six="$job/da2-sixsteps.E8BvFN"
masked="$job/da2-solver-mask.YOLL2t"
residual="$job/da2-residual-head.LmVRHB"
detail="$job/da2-masked-detail.vJjdgq"
export PATH="/run/cs378-village-panorama.zRueaZxC/bin:$PATH"
export PYTHONPATH="$batch:$detail:$residual:$masked:$six:$job/da2-rollout.Mbllvf:$job/da2-prefix-ab.c7p7EZ:$job/da2-lcm.peTZXy/study:$distill/study:$verified/runtime:$source:$source/src:$runtime/site"

status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee "$batch/status"; }
stamp() { date -u +%FT%TZ > "$batch/$1"; }
trap 'status "FAILED on line $LINENO"' ERR
holdout=6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2
printf '%s  %s\n' "$holdout" "$six/rollout_holdout.json" | sha256sum --check --status
test -s "$residual/experiment.done"

common=(
    --source "$source" --sdxl "$runtime/model-cache/SDXL" --depth "$verified/models/DA2-small"
    --batch "$batch" --cuda-bootstrap "$bootstrap"
)
evaluate=(
    "$batch/evaluate_error_roi.py" "${common[@]}" --prior "$six" --masked "$masked"
    --residual "$residual" --cache "$distill/cache" --manifest "$distill/study/distillation_inputs.json"
)
case "${1:?Specify train, evaluate or demo}" in
    train)
        status "fitting the error map on 16 training-only frozen proposals and checking held families"
        "$python" -u "$bootstrap" "$batch/train_roi_policy.py" --cached "$residual/prefix-cache" \
            --manifest "$residual/residual_train_inputs.json" --adapter "$six/train/mse-rgb/adapter.safetensors" \
            --output "$batch/policy"
        stamp training.done
        status "training complete"
        ;;
    evaluate)
        test -s "$batch/policy/training.json"
        stamp development.started
        status "generating matched development scenes"
        "$python" -u "${evaluate[@]}"
        stamp generation.done
        status "scoring camera views, crop boundaries and timings"
        "$python" -u "$bootstrap" "${evaluate[@]}" --score
        stamp development.done
        status "development results and selection sealed"
        ;;
    demo)
        test -s "$batch/development.done"
        demo=("$batch/replay_roi_baseline.py" "${common[@]}" --six "$six" --distill "$distill"
              --reference "$verified/results/shared")
        stamp demo.started
        status "replaying the three original 97-frame baseline scenes"
        "$python" -u "${demo[@]}"
        status "building same-camera demo comparisons"
        "$python" -u "$bootstrap" "${demo[@]}" --score
        stamp experiment.done
        status "experiment and baseline replay complete"
        ;;
    *)
        printf 'Invalid phase\n' >&2
        exit 2
        ;;
esac

#!/usr/bin/env bash
# Run the team LCM training and paired camera comparisons on one KCLOUD GPU.
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source="${1:?Pass the frozen submission source directory}"
sdxl="${2:?Pass the allowed SDXL Base checkpoint directory}"
depth="${3:?Pass the DA2 checkpoint directory}"
bootstrap="${4:?Pass the KCLOUD CUDA bootstrap}"
batch="${5:?Pass the LCM output directory}"
previous="${6:?Pass the preceding distillation output directory}"
python="${7:?Pass the KCLOUD Python executable}"
mode="${8:-all}"
revision=b3ee82c0f94499b1a2557aeabd71c466f5e2c323

export PYTHONPATH="$study:$source:$source/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$batch"
case "$mode" in all|train|evaluate) ;; *) exit 2 ;; esac

if [[ "$mode" != evaluate ]]; then
  date -u +%FT%TZ > "$batch/training.started"
  common=(--cache "$previous/cache" --sdxl "$sdxl" --updates 500)
  "$python" -u "$bootstrap" "$study/train_lcm.py" "${common[@]}" \
    --output "$batch/train/mse" --loss mse --save-fork 400
  "$python" -u "$bootstrap" "$study/train_lcm.py" "${common[@]}" \
    --output "$batch/train/huber" --loss huber --fork "$batch/train/mse/fork.pt"
  date -u +%FT%TZ > "$batch/training.done"
fi

if [[ "$mode" != train ]]; then
  date -u +%FT%TZ > "$batch/evaluation.started"
  previous_adapter="$previous/train/consistency/adapter.safetensors"
  mse="$batch/train/mse/adapter.safetensors"
  huber="$batch/train/huber/adapter.safetensors"
  "$python" -u "$bootstrap" "$study/evaluate_lcm_dev.py" --source "$source" --sdxl "$sdxl" \
    --depth "$depth" --cache "$previous/cache" --output "$batch/dev" \
    --previous "$previous_adapter" --mse "$mse" --huber "$huber"
  run_scene() {
    local scene="$1" name="$2" solver="$3" adapter="$4" bank="$5"
    local output="$batch/inference/$name"
    local folder="$output/$scene/4"
    if [[ -s "$folder/$scene/report.json" && -s "$folder/timing.json" ]] &&
      "$python" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["exit_code"])' "$folder/timing.json"; then
      return
    fi
    "$python" -u "$study/run.py" --source "$source" --sdxl "$sdxl" --depth "$depth" \
      --cuda-bootstrap "$bootstrap" --output "$output" --scene "$scene" --steps 4 \
      --teacher-indices 0 6 12 17 --solver "$solver" --adapter "$adapter" --renoise-bank "$bank"
  }
  for scene in anime-indigo-lane ghibli-tea-valley meadow; do
    run_scene "$scene" consistency euler "$previous_adapter" 0
    for bank in 0 1 2; do
      run_scene "$scene" "lcm-matched-$bank" lcm-matched "$previous_adapter" "$bank"
      if ((bank % 2 == 0)); then
        run_scene "$scene" "lcm-mse-$bank" lcm-distilled "$mse" "$bank"
        run_scene "$scene" "lcm-huber-$bank" lcm-distilled "$huber" "$bank"
      else
        run_scene "$scene" "lcm-huber-$bank" lcm-distilled "$huber" "$bank"
        run_scene "$scene" "lcm-mse-$bank" lcm-distilled "$mse" "$bank"
      fi
    done
  done
  "$python" -u "$bootstrap" "$study/compare_lcm.py" --source "$source" --sdxl "$sdxl" \
    --batch "$batch" --previous "$previous" --output "$batch/evidence/final" --revision "$revision"
  date -u +%FT%TZ > "$batch/experiment.done"
fi

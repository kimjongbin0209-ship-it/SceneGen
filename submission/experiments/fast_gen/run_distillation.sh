#!/usr/bin/env bash
# Run the DA2 comparisons sequentially on the single KCLOUD GPU.
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source="${1:?Pass the frozen submission directory}"
sdxl="${2:?Pass the SDXL Base checkpoint directory}"
depth="${3:?Pass the DA2 checkpoint directory}"
bootstrap="${4:?Pass the KCLOUD CUDA bootstrap}"
batch="${5:?Pass the experiment output directory}"
references="${6:?Pass the 12/19-step archived runs directory}"
grid_archive="${7:?Pass the archived selected 4-step Euler runs directory}"
python="${8:?Pass the KCLOUD Python executable}"
memory="${9:?Pass the verified training memory mode}"
zero_adapter="${10:?Pass the initial zero-change adapter file}"

revision=b3ee82c0f94499b1a2557aeabd71c466f5e2c323
scenes=(anime-indigo-lane ghibli-tea-valley meadow)
common=(--source "$source" --sdxl "$sdxl" --depth "$depth" --depth-backend da2 --cuda-bootstrap "$bootstrap")
grid=(--teacher-indices 0 6 12 17)
export PYTHONPATH="$study${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$batch/inference" "$batch/train" "$batch/evidence"
test -f "$batch/replay.done"
test -s "$batch/cache.done"
test -s "$zero_adapter"

stamp() {
    date -u +%FT%TZ
}

infer() {
    local arm="$1" steps="$2" scene="$3"
    shift 3
    local marker="$batch/inference/$arm/$scene/$steps/done"
    if [[ ! -s "$marker" ]]; then
        "$python" -u "$study/run.py" "${common[@]}" --output "$batch/inference/$arm" \
            --solver euler --scene "$scene" --steps "$steps" "$@"
        stamp > "$marker"
    fi
}

verify_replay() {
    local archived="$1" candidate="$2" record="$3"
    local filename
    : > "$record"
    for filename in anchor.png panorama.png protected-mask.npy world.npz; do
        cmp "$archived/$filename" "$candidate/$filename"
        (cd "$candidate" && sha256sum "$filename") >> "$record"
    done
}

train() {
    local arm="$1"
    shift
    local folder="$batch/train/$arm"
    if [[ ! -s "$folder/done" ]]; then
        mkdir -p "$folder"
        echo "Training $arm at $(stamp)"
        "$python" -u "$bootstrap" "$study/train_distillation.py" --cache "$batch/cache" --sdxl "$sdxl" \
            --output "$folder" --objective "$arm" --updates 500 --memory "$memory" "$@" \
            2>&1 | tee -a "$folder/training.log"
        stamp > "$folder/done"
    fi
    local scene
    for scene in "${scenes[@]}"; do
        infer "$arm" 4 "$scene" "${grid[@]}" --adapter "$folder/adapter.safetensors"
    done
}

compare() {
    local phase="$1"
    if [[ ! -s "$batch/evidence/stage-$phase/done" ]]; then
        "$python" -u "$bootstrap" "$study/compare_distillation.py" --source "$source" --batch "$batch" \
            --output "$batch/evidence/stage-$phase" --revision "$revision" --phase "$phase" --updates 500
        stamp > "$batch/evidence/stage-$phase/done"
    fi
}

for scene in "${scenes[@]}"; do
    infer euler4 4 "$scene" "${grid[@]}"
    verify_replay "$grid_archive/$scene/4/$scene" "$batch/inference/euler4/$scene/4/$scene" \
        "$batch/replay/$scene-euler4.sha256"
    infer karras12 12 "$scene"
    verify_replay "$references/$scene/12/$scene" "$batch/inference/karras12/$scene/12/$scene" \
        "$batch/replay/$scene-karras12.sha256"
done
scene="${scenes[0]}"
infer zero-adapter 4 "$scene" "${grid[@]}" --adapter "$zero_adapter"
verify_replay "$grid_archive/$scene/4/$scene" "$batch/inference/zero-adapter/$scene/4/$scene" \
    "$batch/replay/$scene-zero-adapter.sha256"

train endpoint --fork-step 400
train consistency
compare 3
train cached-direction --resume "$batch/train/endpoint/fork.pt"
train student-direction --resume "$batch/train/endpoint/fork.pt"
compare 4
stamp > "$batch/experiment.done"

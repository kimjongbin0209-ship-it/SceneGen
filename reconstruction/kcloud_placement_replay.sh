#!/usr/bin/env bash
# Activate the KCLOUD project's CUDA environment before invoking this script.
set -euo pipefail
: "${PY:?Python executable}" "${SDXL:?SDXL base directory}" "${DA3:?metric DA3 directory}"
: "${DA3BASE:?posed DA3-BASE directory}" "${ADAPTER:?team LoRA directory}"
: "${RUN_ROOT:?prepared inputs, benchmark and models directory}"
cd "$RUN_ROOT"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
common=(--inputs inputs --model "$SDXL" --adapter "$ADAPTER")
sample=(--device cuda --offload sequential --vae-tile 384 --limit 1)
"$PY" -u -m reconstruction.harbor_pose_sampling "${common[@]}" "${sample[@]}" --output anchor
"$PY" -u -m reconstruction.harbor_kcloud_placement "${common[@]}" --anchor anchor --depth models/da2-outdoor --output world
bench=(--world world --output ablation --models models --benchmark benchmark --da3 "$DA3" --da3base "$DA3BASE")
"$PY" -u -m reconstruction.harbor_kcloud_depth_suite hypersim "${bench[@]}"
"$PY" -u -m reconstruction.harbor_kcloud_depth_suite harbor "${bench[@]}"
"$PY" -u -m reconstruction.harbor_pose_sampling "${common[@]}" "${sample[@]}" --output anchor-repeat
"$PY" -u -m reconstruction.harbor_kcloud_verify --world world --anchor anchor --repeat anchor-repeat
"$PY" -m reconstruction.harbor_kcloud_report .

#!/usr/bin/env bash
set -eEuo pipefail
batch="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname -- "$batch")"
. ./runtime.sh
previous="$job/da2-distillation.yjlKf0"
rollout="$job/da2-rollout.Mbllvf"
prior="$job/da2-prefix-ab.c7p7EZ"
common="$job/da2-lcm.peTZXy/study"
sdxl="$runtime/model-cache/SDXL"
depth="$verified/models/DA2-small"
manifest="$previous/study/distillation_inputs.json"
export PATH="/run/cs378-village-panorama.zRueaZxC/bin:$PATH"
export PYTHONPATH="$batch:$rollout:$prior:$common:$previous/study:$verified/runtime:$source:$source/src:$runtime/site"
holdout=6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2

status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee "$batch/status"; }
stamp() { date -u +%FT%TZ > "$batch/$1"; }
trap 'status "FAILED on line $LINENO"' ERR
printf '%s  %s\n' "$holdout" "$batch/rollout_holdout.json" | sha256sum --check --status
if [[ ! -s "$batch/holdout.locked" ]]; then
    chmod a-w "$batch/rollout_holdout.json"
    stamp holdout.locked
fi
args=(--source "$source" --sdxl "$sdxl" --cache "$previous/cache" --manifest "$manifest")
train=("$python" -u "$bootstrap" "$batch/train_six_steps.py" "${args[@]}" --output "$batch")
evaluate=("$python" -u "$batch/evaluate_six_steps.py" "${args[@]}" --batch "$batch"
          --depth "$depth" --cuda-bootstrap "$bootstrap")
case "${1:?Specify pilot, train, or evaluate}" in
    pilot)
        stamp pilot.started
        if [[ ! -s "$batch/preparation/calibration.json" ]]; then
            status "prepare six-step teacher targets and gradient weights"
            "${train[@]}"
        fi
        for condition in mse mse-rgb; do
            status "pilot $condition"
            "${train[@]}" --case "$condition" --stop-after 10
        done
        python3 - "$batch" <<'PY'
import json
from math import isfinite
from pathlib import Path
import sys

batch = Path(sys.argv[1])
cal = json.loads((batch / "preparation" / "calibration.json").read_text())
assert cal["float_vae_parity"]["protected_core_equal"]
assert cal["native_parity"]["protected_core_equal"]
assert max(cal["native_parity"]["max_abs"].values()) <= 2e-5
assert isfinite(cal["rgb_weight"]) and cal["rgb_weight"] > 0
conditions = {}
order = None
for name in ("mse", "mse-rgb"):
    report = json.loads((batch / "train" / name / "training.json").read_text())
    updates = report["updates"]
    observed = [step["examples"] for step in updates]
    assert report["status"] == "pilot_passed" and len(updates) == 10
    assert order is None or order == observed
    order = observed
    assert all(report["config"][key] == value for key, value in cal["inputs"].items())
    assert updates[0]["first_parameter_change_norm"] > 0
    for step in updates:
        assert isfinite(step["weighted_loss"]) and step["preclip_gradient_norm"] > 0
        assert 0 < step["vram"]["sampled_device_peak_bytes"] <= 20_000_000_000
        assert step["student_unet_calls_per_example"] == 12
        assert step["replay_unet_calls_per_example"] == 12
    audit = [updates[0], updates[9]]
    for step in audit:
        grad = step["loss_gradients"]
        assert grad["terminal_mse_norm"] > 0 and grad["rgb_norm"] > 0
        assert (grad["weighted_rgb_norm"] > 0) == (name == "mse-rgb")
        assert -1 <= grad["cosine"] <= 1
    conditions[name] = {"audits": audit, "optimizer_seconds": report["optimizer_seconds"],
                        "dev_at_10": report["dev"]["10"]}
(batch / "pilot-summary.json").write_text(json.dumps({"status": "passed", "rgb_weight": cal["rgb_weight"],
    "float_vae_parity": cal["float_vae_parity"], "cases": conditions}, indent=2) + "\n")
PY
        stamp pilot.done
        status "pilot passed"
        ;;
    train)
        test -s "$batch/pilot.done"
        stamp train.started
        for condition in mse mse-rgb; do
            status "train $condition through update 25"
            "${train[@]}" --case "$condition" --stop-after 25
        done
        stamp train.done
        status "training completed"
        ;;
    evaluate)
        test -s "$batch/train.done"
        stamp evaluation.started
        status "render paired scenes on KCLOUD"
        "${evaluate[@]}"
        stamp generation.done
        status "compare rendered scenes and paired timings"
        "$python" -u "$bootstrap" "$batch/evaluate_six_steps.py" "${args[@]}" --batch "$batch" \
            --depth "$depth" --cuda-bootstrap "$bootstrap" --score
        stamp experiment.done
        status "done"
        ;;
    *)
        printf 'Invalid experiment phase\n' >&2
        exit 2
        ;;
esac

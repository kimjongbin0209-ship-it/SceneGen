#!/usr/bin/env bash
set -eEuo pipefail
batch="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname -- "$batch")"
. ./runtime.sh
rollout="$job/da2-rollout.Mbllvf"
previous="$job/da2-distillation.yjlKf0"
prior="$job/da2-prefix-ab.c7p7EZ"
common="$job/da2-lcm.peTZXy/study"
sdxl="$runtime/model-cache/SDXL"
depth="$verified/models/DA2-small"
manifest="$previous/study/distillation_inputs.json"
endpoint="$previous/train/endpoint/adapter.safetensors"
export PATH="/run/cs378-village-panorama.zRueaZxC/bin:$PATH"
export PYTHONPATH="$batch:$rollout:$prior:$common:$verified/runtime:$source:$source/src:$runtime/site"
holdout=6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2
memory="${TERMINAL_MEMORY:-retained}"

stamp() { date -u +%FT%TZ > "$batch/$1"; }
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$batch/status"; }
trap 'stage "FAILED line $LINENO"' ERR
printf '%s  %s\n' "$holdout" "$batch/rollout_holdout.json" | sha256sum --check --status
if [[ ! -s "$batch/holdout.locked" ]]; then
    chmod a-w "$batch/rollout_holdout.json"
    stamp holdout.locked
fi
training=(
    --source "$source" --sdxl "$sdxl" --cache "$previous/cache" --manifest "$manifest"
    --suffix "$endpoint" --prefix "$rollout/train/c0/adapter.safetensors" --rollout "$rollout"
    --output "$batch" --holdout-sha "$holdout" --memory "$memory"
)

phase="${1:?Specify pilot, train, or evaluate}"
case "$phase" in
    pilot)
        stamp pilot.started
        if [[ ! -s "$batch/preparation/calibration.json" ]]; then
            stage preparation
            "$python" -u "$bootstrap" "$batch/train_terminal.py" "${training[@]}"
        fi
        for condition in terminal terminal-mid; do
            stage "pilot $condition"
            "$python" -u "$bootstrap" "$batch/train_terminal.py" "${training[@]}" --case "$condition" --stop-after 10
        done
        python3 - "$batch" <<'PY'
import json
from pathlib import Path
from sys import argv

root = Path(argv[1])
cases = ("terminal", "terminal-mid")
reports = {case: json.loads((root / "train" / case / "training.json").read_text()) for case in cases}
calibration = json.loads((root / "preparation" / "calibration.json").read_text())
baseline_order = [step["examples"] for step in reports[cases[0]]["updates"]]
summary = {}
assert calibration["native_parity"]["protected_rgb_core_verified"]
assert max(calibration["native_parity"]["max_abs"].values()) <= 2e-5
for case, report in reports.items():
    updates = report["updates"]
    assert report["status"] == "pilot_passed" and len(updates) == 10
    assert [step["examples"] for step in updates] == baseline_order
    assert all(report["inputs"][k] == v for k, v in calibration["inputs"].items())
    audit = [updates[0], updates[9]]
    for update in audit:
        assert update["loss_gradients"]["terminal_prefix_norm"] > 0
        assert update["loss_gradients"]["terminal_suffix_norm"] > 0
        assert update["vram"]["sampled_device_peak_bytes"] <= 20_000_000_000
        assert (update["loss_gradients"]["weighted_handoff_prefix_norm"] > 0) == (case == "terminal-mid")
    assert all(value > 0 for value in audit[0]["bank_update_norm"].values())
    summary[case] = {"audited_updates": audit, "optimizer_seconds": report["optimizer_seconds"],
                     "peak_device_bytes": report["invocations"][0]["vram"]["device_used_peak_bytes"]}
(root / "pilot-summary.json").write_text(json.dumps({
    "status": "passed", "handoff_weight": calibration["handoff_weight"],
    "native_max_abs": calibration["native_parity"]["max_abs"], "conditions": summary,
}, indent=2) + "\n")
PY
        stamp pilot.done
        stage pilot_done
        ;;
    train)
        test -s "$batch/pilot.done"
        stamp train.started
        for condition in terminal terminal-mid; do
            stage "train $condition"
            "$python" -u "$bootstrap" "$batch/train_terminal.py" "${training[@]}" --case "$condition" --stop-after 50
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
            --endpoint "$endpoint" --batch "$batch" --terminal
        stamp generation.done
        stage development_comparison
        "$python" -u "$bootstrap" "$batch/compare_rollout.py" --source "$source" --depth "$depth" \
            --cache "$previous/cache" --batch "$batch" --output "$batch/evidence" --terminal
        stamp experiment.done
        stage done
        ;;
    *)
        printf 'Invalid phase %s\n' "$phase" >&2
        exit 2
        ;;
esac

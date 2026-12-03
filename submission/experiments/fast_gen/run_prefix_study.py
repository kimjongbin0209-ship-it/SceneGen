"""Run two order-balanced repetitions of the approved prefix experiment."""

import argparse
from pathlib import Path

from compare_steps import read
from probe_schedules import check_grid
from reconstruction.scene_io import checksum, write_record
from run import run_scene
from verify_prefix import GRIDS, HANDOFF


def run_paths(batch, repeat, case, scene, grids=GRIDS):
    run = batch / "inference" / f"repeat-{repeat}" / case / scene / str(len(grids[case]))
    return run, run / scene


def check_run(batch, repeat, case, record, reference, expected, grids=GRIDS, uses_prefix=None):
    run, result = run_paths(batch, repeat, case, record["id"], grids)
    if uses_prefix is None:
        uses_prefix = case == "b"
    timing = read(run / "timing.json")
    report = read(result / "report.json")
    schedule = read(result / "schedule.json")
    check_grid(schedule, record["schedule"], grids[case])
    count = len(grids[case])
    if (timing["exit_code"] != 0 or timing["steps"] != count or timing["depth_backend"] != "da2"
            or timing["solver"] != "euler" or len(report["frames"]) != 97
            or schedule["captured_index"] != HANDOFF or schedule["unet_calls"] != 2 * count
            or schedule["condition_samples"] != 4 * count or schedule["anchor_unet_calls"] != 33
            or schedule["total_unet_calls"] != 33 + 2 * count or schedule["adapter_sha256"] != expected["endpoint"]
            or schedule.get("prefix_adapter_sha256") != (expected["prefix"] if uses_prefix else None)
            or schedule.get("prefix_unet_calls", 0) != (2 if uses_prefix else 0)):
        raise ValueError(f"Invalid {case} repeat {repeat} schedule for {record['id']}.")
    if (report["anchor_sha256"] != checksum(reference / "anchor.png")
            or report["source_code_sha256"] != expected["source"]
            or report["settings_sha256"] != expected["settings"]):
        raise ValueError(f"Unpaired source, anchor or settings for {record['id']}.")
    return timing, report, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdxl", "depth", "cuda-bootstrap", "cache", "manifest", "endpoint", "prefix", "batch"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    manifest_sha = checksum(args.manifest)
    cache = read(args.cache / "cache-report.json")
    examples = [row for row in read(args.manifest)["examples"] if row["split"] == "dev"]
    records = {row["id"]: row for row in cache["records"] if row["split"] == "dev"}
    if manifest_sha != cache["manifest_sha256"] or len(examples) != 8 or {r["id"] for r in examples} != records.keys():
        raise ValueError("Use the existing eight paired development samples.")
    weights = {"manifest": manifest_sha, "endpoint": checksum(args.endpoint), "prefix": checksum(args.prefix),
               "source": checksum(args.source / "synchronized_scene.py")}
    trained = read(args.prefix.with_name("training.json"))
    if (trained["status"] != "completed" or trained["settings"]["updates"] != 100
            or trained["settings"]["objective"] != "prefix" or trained["settings"]["manifest_sha256"] != manifest_sha
            or trained["settings"]["initial_adapter_sha256"] != weights["endpoint"]
            or trained["adapter_sha256"] != weights["prefix"]):
        raise ValueError("Expected the approved 100-update prefix LoRA.")
    source = read(args.source / "inputs" / "unified-scene.json")
    inputs = args.batch / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    index = []
    for number, example in enumerate(examples):
        key = example["id"]
        config = inputs / f"{key}.json"
        write_record(config, source | {
            "scenes": {key: example | {"title": key, "title_ko": key}},
            "synchronization": source["synchronization"] | {"seed": example["outpaint_seed"]},
        })
        expected = weights | {"settings": checksum(config)}
        order = ("a", "b") if number % 2 == 0 else ("b", "a")
        for repeat, cases in enumerate((order, order[::-1]), 1):
            for case in cases:
                run, result = run_paths(args.batch, repeat, case, key)
                if not ((run / "timing.json").is_file() and (result / "report.json").is_file()
                        and read(run / "timing.json")["exit_code"] == 0):
                    options = argparse.Namespace(
                        source=args.source, sdxl=args.sdxl, depth=args.depth, cuda_bootstrap=args.cuda_bootstrap,
                        input=config, output=args.batch / "inference" / f"repeat-{repeat}" / case,
                        depth_backend="da2", solver="euler", adapter=args.endpoint, teacher_indices=GRIDS[case],
                        prefix_adapter=args.prefix if case == "b" else None, capture_index=HANDOFF, renoise_bank=0,
                    )
                    if not run_scene(options, key, len(GRIDS[case])):
                        raise RuntimeError(f"The native run failed at {key}, {case}, repeat {repeat}.")
                check_run(args.batch, repeat, case, records[key], args.cache / key, expected)
            index.append({"scene": key, "repeat": repeat, "order": cases, "settings_sha256": expected["settings"]})
    write_record(args.batch / "inference" / "index.json", {"hashes": weights, "pairs": index})


if __name__ == "__main__":
    main()

"""Generate matched development scenes for all three fixed-suffix loss conditions."""

import argparse
from pathlib import Path
from time import time_ns

from compare_steps import read
from reconstruction.scene_io import checksum, write_record
from run import run_scene
from run_prefix_study import check_run, run_paths
from verify_prefix import GRIDS as PREFIX_GRIDS, HANDOFF


CASES = ("c0", "c1", "c2")
GRIDS = dict.fromkeys(CASES, PREFIX_GRIDS["b"])


def cases_and_hashes(args, manifest_sha):
    checkpoint_dir = args.batch / "train"
    paths = {case: checkpoint_dir / case / "adapter.safetensors" for case in CASES}
    hashes = {case: checksum(path) for case, path in paths.items()}
    inputs = read(args.batch / "preparation" / "calibration.json")["inputs"]
    for case in CASES:
        trained = read(checkpoint_dir / case / "training.json")
        if (trained["status"] != "completed" or len(trained["updates"]) != 50
                or any(trained["inputs"][key] != value for key, value in inputs.items())
                or trained["inputs"]["case"] != case or trained["adapter_sha256"] != hashes[case]):
            raise ValueError(f"{case} must have fifty matched continuations.")
    if inputs["manifest_sha256"] != manifest_sha or inputs["suffix_sha256"] != checksum(args.endpoint):
        raise ValueError("The evaluation must use the same manifest and frozen suffix.")
    return paths, hashes, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sdxl", "depth", "cuda-bootstrap", "cache", "manifest", "endpoint", "batch"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    manifest_sha = checksum(args.manifest)
    cache = read(args.cache / "cache-report.json")
    examples = [row for row in read(args.manifest)["examples"] if row["split"] == "dev"]
    records = {row["id"]: row for row in cache["records"] if row["split"] == "dev"}
    if manifest_sha != cache["manifest_sha256"] or len(examples) != 8 or {r["id"] for r in examples} != records.keys():
        raise ValueError("Use the fixed eight development scenes.")
    prefix, prefix_hashes, provenance = cases_and_hashes(args, manifest_sha)
    hashes = {"manifest": manifest_sha, "endpoint": checksum(args.endpoint),
              "source": checksum(args.source / "synchronized_scene.py")}
    source = read(args.source / "inputs" / "unified-scene.json")
    inputs = args.batch / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    pairs = []
    for index, example in enumerate(examples):
        scene = example["id"]
        config = inputs / f"{scene}.json"
        write_record(config, source | {
            "scenes": {scene: example | {"title": scene, "title_ko": scene}},
            "synchronization": source["synchronization"] | {"seed": example["outpaint_seed"]},
        })
        config_hash = checksum(config)
        offset = index % len(CASES)
        order = CASES[offset:] + CASES[:offset]
        for repeat, cases in enumerate((order, order[::-1]), 1):
            for case in cases:
                run, result = run_paths(args.batch, repeat, case, scene, GRIDS)
                if not ((run / "timing.json").is_file() and (result / "report.json").is_file()
                        and read(run / "timing.json")["exit_code"] == 0):
                    if run.exists():
                        retry = args.batch / "retries" / f"{scene}-{case}-repeat{repeat}-{time_ns()}"
                        retry.parent.mkdir(exist_ok=True)
                        run.rename(retry)
                    options = argparse.Namespace(
                        source=args.source, sdxl=args.sdxl, depth=args.depth, cuda_bootstrap=args.cuda_bootstrap,
                        input=config, output=args.batch / "inference" / f"repeat-{repeat}" / case,
                        depth_backend="da2", solver="euler", adapter=args.endpoint, teacher_indices=GRIDS[case],
                        prefix_adapter=prefix[case], capture_index=HANDOFF, renoise_bank=0,
                    )
                    if not run_scene(options, scene, len(GRIDS[case])):
                        raise RuntimeError(f"The native run failed at {scene}, {case}, repeat {repeat}.")
                expected = hashes | {"settings": config_hash, "prefix": prefix_hashes[case]}
                check_run(args.batch, repeat, case, records[scene], args.cache / scene, expected, GRIDS,
                          uses_prefix=True)
            pairs.append({"scene": scene, "repeat": repeat, "order": cases, "settings_sha256": config_hash})
    write_record(args.batch / "inference" / "index.json", {
        "hashes": hashes, "prefix_hashes": prefix_hashes, "training": provenance, "pairs": pairs,
    })


if __name__ == "__main__":
    main()

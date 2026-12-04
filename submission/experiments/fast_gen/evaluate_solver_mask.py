"""Evaluate six-step ODE solvers and a masked terminal restart on KCLOUD."""

import argparse
from pathlib import Path
import shutil
from statistics import mean, median
from time import time_ns

import torch

from compare_steps import read
from evaluate_six_steps import (REFINED, audit, config_path, inputs as previous_inputs,
                                render_metrics, run_paths, summarize, timing_pairs)
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.scene_io import checksum, write_record
from run import run_scene


PILOT = ("paris-boulevard-photo-0", "times-square-photo-0")
ARCHIVED = ("teacher", "karras12")
CASES = ("base6", "dpm6", "mse-rgb", "dpm-rgb6", "masked-rgb6")
LABELS = dict(zip(
    ARCHIVED + CASES,
    ("19 teacher", "12 Karras", "6 Euler base", "6 DPM++ base", "6 Euler LoRA",
     "6 DPM++ LoRA", "6 masked Euler LoRA"),
    strict=True,
))
SOLVERS = {"dpm6": "dpmpp-2m", "dpm-rgb6": "dpmpp-2m"}
PAIRS = {"dpm6": ("base6",), "dpm-rgb6": ("mse-rgb",), "masked-rgb6": ("mse-rgb",)}
TIMING_REFS = {case: PAIRS.get(case, ()) for case in ARCHIVED + CASES}
IDENTICAL_OUTPUTS = ("panorama_sha256", "world_sha256", "path_coverage")


def study_inputs(args):
    previous = argparse.Namespace(**(vars(args) | {"batch": args.prior}))
    examples, records, settings, previous_adapters, previous_hashes = previous_inputs(previous)
    archived_index = args.prior / "inference" / "index.json"
    index = read(archived_index)
    if index["hashes"] != previous_hashes or not set(PILOT).issubset(records):
        raise ValueError("The completed six-step study, caches or development split do not match.")
    config_hashes = {pair["scene"]: pair["config_sha256"] for pair in index["pairs"] if pair["repeat"] == 1}
    if config_hashes.keys() != examples.keys():
        raise ValueError("The earlier study does not contain the eight matched configurations.")

    adapters = dict.fromkeys(ARCHIVED + CASES)
    for case in ("mse-rgb", "dpm-rgb6", "masked-rgb6"):
        adapters[case] = previous_adapters["mse-rgb"]
    hashes = previous_hashes | {
        "adapters": {case: checksum(path) if path is not None else None for case, path in adapters.items()},
        "prior_inference_index": checksum(archived_index),
        "instrumentation": checksum(Path(__file__).with_name("stage.py")),
    }
    selected = [scene for scene in examples if not args.pilot or scene in PILOT]
    return previous, records, settings, adapters, hashes, config_hashes, selected


def fresh_audit(args, cfg, record, repeat, case, hashes):
    run = audit(args, cfg, record, repeat, case, hashes, steps=6, solver=SOLVERS.get(case, "euler"))
    schedule = run["schedule"]
    if (len(schedule["shared_input_latents_sha256"]) != 6
            or ("masked_restart" in schedule) != (case == "masked-rgb6")):
        raise ValueError(f"Expected six latent inputs and the intended mask mode for {case}.")
    return run


def check_round(items):
    for candidate, references in PAIRS.items():
        control, = references
        original = items[control]["schedule"]
        changed = items[candidate]["schedule"]
        if (changed["shared_input_latents_sha256"][0] != original["shared_input_latents_sha256"][0]
                or changed["first_crop_unet_inputs_sha256"] != original["first_crop_unet_inputs_sha256"]):
            raise ValueError(f"{candidate} and {control} did not start from the same latent.")
    native = items["mse-rgb"]["schedule"]["shared_input_latents_sha256"]
    masked = items["masked-rgb6"]["schedule"]
    restart = masked["masked_restart"]
    if (masked["shared_input_latents_sha256"][:5] != native[:5] or restart["pre_restart_sha256"] != native[5]
            or restart["post_restart_sha256"] != masked["shared_input_latents_sha256"][5]
            or restart["post_restart_sha256"] == native[5] or restart["restart_teacher_index"] != 17
            or restart["source_teacher_index"] != 12 or restart["sigma"] != masked["active_sigmas"][-2]
            or not restart["protected_latent_equal"]):
        raise ValueError("The masked restart must change only the intended last editable latent.")


def generate(args, previous, records, adapters, hashes, config_hashes, selected):
    (args.batch / "inputs").mkdir(exist_ok=True)
    scene_order = {name: number for number, name in enumerate(records)}
    pairs = []
    for scene in selected:
        record = records[scene]
        cfg = config_path(args.batch, scene)
        prior_cfg = config_path(previous.batch, scene)
        if checksum(prior_cfg) != config_hashes[scene]:
            raise ValueError(f"Archived generation inputs changed for {scene}.")
        if cfg.is_file():
            if checksum(cfg) != config_hashes[scene]:
                raise ValueError(f"Unpaired generation settings for {scene}.")
        else:
            shutil.copyfile(prior_cfg, cfg)
        offset = scene_order[scene] % len(CASES)
        forward = CASES[offset:] + CASES[:offset]
        orders = (forward, forward[::-1]) if not args.pilot and scene in PILOT else (forward,)
        for repeat, order in enumerate(orders, 1):
            items = {}
            for case in order:
                run, result = run_paths(args.batch, repeat, case, scene, steps=6)
                if not ((run / "timing.json").is_file() and (result / "report.json").is_file()
                        and read(run / "timing.json")["exit_code"] == 0):
                    if run.exists():
                        retry = args.batch / "retries" / f"{scene}-{case}-{repeat}-{time_ns()}"
                        retry.parent.mkdir(exist_ok=True)
                        run.rename(retry)
                    options = argparse.Namespace(
                        source=args.source, input=cfg, sdxl=args.sdxl, depth=args.depth,
                        cuda_bootstrap=args.cuda_bootstrap, depth_backend="da2", solver=SOLVERS.get(case, "euler"),
                        adapter=adapters[case], prefix_adapter=None, capture_index=None, renoise_bank=0,
                        teacher_indices=REFINED, record_latents=True, masked_restart=case == "masked-rgb6",
                        output=args.batch / "inference" / f"repeat-{repeat}" / case,
                    )
                    if not run_scene(options, scene, 6):
                        raise RuntimeError(f"Scene {scene}/{case}/{repeat} failed. See {run / 'pipeline.log'}.")
                items[case] = fresh_audit(args, cfg, record, repeat, case, hashes)
            check_round(items)
            pairs.append({"scene": scene, "repeat": repeat, "order": order, "config_sha256": config_hashes[scene]})
            write_record(args.batch / "inference" / "index.json", {"hashes": hashes, "pairs": pairs})
            print(f"Validated {scene} repeat {repeat}, {len(pairs)} groups", flush=True)


def measure(args, previous, record, pairs, settings, renderer, meter, hashes, output):
    scene = record["id"]
    cfg = config_path(args.batch, scene)
    repeats = {1, 2} if not args.pilot and scene in PILOT else {1}
    if len(pairs) != len(repeats) or {pair["repeat"] for pair in pairs} != repeats:
        raise ValueError(f"Missing or duplicate runs for {scene}.")
    timings = {}
    for pair in pairs:
        repeat = pair["repeat"]
        if (set(pair["order"]) != set(CASES) or len(pair["order"]) != len(CASES)
                or pair["config_sha256"] != checksum(cfg)):
            raise ValueError(f"Invalid paired run index for {scene}.")
        items = {case: fresh_audit(args, cfg, record, repeat, case, hashes) for case in pair["order"]}
        check_round(items)
        timings[repeat] = {"order": pair["order"], "conditions": items}
    current = timings[1]["conditions"]
    if 2 in timings:
        for case in CASES:
            other = timings[2]["conditions"][case]
            if any(current[case][key] != other[key] for key in IDENTICAL_OUTPUTS):
                raise ValueError(f"Reverse execution order changed the output for {scene}/{case}.")

    old = {case: audit(previous, cfg, record, 1, case, hashes)
           for case in (*ARCHIVED, "base6", "mse-rgb")}
    previous_euler_equal = {
        case: all(current[case][key] == old[case][key] for key in IDENTICAL_OUTPUTS)
        for case in ("base6", "mse-rgb")
    }
    if not all(previous_euler_equal.values()):
        raise ValueError(f"Euler parity against the original six-step study failed for {scene}.")
    timings[1]["conditions"] = {case: old[case] for case in ARCHIVED} | current
    if any(item["depth"] != old["teacher"]["depth"] for row in timings.values() for item in row["conditions"].values()):
        raise ValueError(f"DA2 changed for {scene}.")
    results = {case: run_paths(previous.batch, 1, case, scene)[1] for case in ARCHIVED}
    results.update({case: run_paths(args.batch, 1, case, scene, steps=6)[1] for case in CASES})
    directory = output / scene
    directory.mkdir(parents=True, exist_ok=True)
    poses, metrics = render_metrics(args.cache / scene / "anchor.png", settings, results, LABELS,
                                    renderer, meter, directory)
    report = {"scene": scene, "poses": poses, "metrics": metrics, "timing_repeats": timings,
              "prior_euler_byte_parity": previous_euler_equal, "archived_quality_references": list(ARCHIVED)}
    write_record(directory / "measurements.json", report)
    print(f"Saved paired views, crops and metrics for {scene}", flush=True)
    return report


def score(args, previous, records, settings, hashes, selected):
    index = read(args.batch / "inference" / "index.json")
    expected = len(selected) + (0 if args.pilot else len(PILOT))
    if index["hashes"] != hashes or len(index["pairs"]) != expected:
        raise ValueError("The run index is incomplete or belongs to a different ablation.")
    renderer = Renderer(160)
    output = args.batch / ("pilot-evidence" if args.pilot else "evidence")
    with MemoryBudget(BUDGET_BYTES) as meter:
        measured = [measure(args, previous, records[scene], [pair for pair in index["pairs"] if pair["scene"] == scene],
                            settings, renderer, meter, hashes, output) for scene in selected]
    summary = summarize(measured, ARCHIVED + CASES, timing_references=TIMING_REFS)
    for candidate, references in PAIRS.items():
        control, = references
        pair = summary[candidate]["paired_timing"][control]
        value = timing_pairs(measured, candidate, control, "outpaint_cuda_seconds", 1)
        pair["outpaint_delta_seconds"] = value
        pair["median_outpaint_delta_seconds"] = median(value)
        differences = [
            row["metrics"][candidate]["views"]["return"]["depth_absrel"]
            - row["metrics"][control]["views"]["return"]["depth_absrel"]
            for row in measured
        ]
        pair["mean_return_absrel_delta"] = mean(differences)
        pair["return_absrel_improved_count"] = sum(delta < 0 for delta in differences)
    report = {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "gsplat": renderer.version,
        "hashes": hashes, "scenes": selected, "archived_quality_references": list(ARCHIVED),
        "fresh_primary_runs": len(selected) * len(CASES),
        "additional_reverse_scenes": [] if args.pilot else list(PILOT),
        "measurements": meter.report(), "conditions": summary,
    }
    write_record(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "cache", "manifest", "batch", "prior", "depth", "cuda-bootstrap"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    previous, records, settings, adapters, hashes, config_hashes, selected = study_inputs(args)
    if args.score:
        score(args, previous, records, settings, hashes, selected)
    else:
        generate(args, previous, records, adapters, hashes, config_hashes, selected)


if __name__ == "__main__":
    main()

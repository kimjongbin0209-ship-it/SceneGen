"""Score paired masked Euler loss variants against the original KCLOUD runs."""

import argparse
from math import isclose
from pathlib import Path
import shutil
from statistics import mean, median
from time import time_ns

import torch

from compare_steps import read
from evaluate_six_steps import (REFINED, audit, config_path, inputs as six_inputs, render_metrics,
                                run_paths, summarize, timing_pairs)
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.scene_io import checksum, write_record
from run import run_scene
from train_masked_detail import CASES, CHECKS

ARCHIVED = ("teacher", "karras12", "masked-rgb6")
LABELS = dict(zip(ARCHIVED + CASES,
                  ("19 teacher", "12 Karras", "6 masked / start", "6 masked / old loss",
                   "6 masked / detail"), strict=True))
DETAIL_REGIONS = {
    "times-square-photo-0": (
        ("Car / panorama", "panorama", (1325, 456, 1540, 572)),
        ("Car / right", "right", (700, 323, 850, 431)),
    ),
    "paris-boulevard-photo-1": (
        ("Windows / panorama", "panorama", (1324, 226, 1484, 396)),
        ("Windows / right", "right", (747, 147, 919, 286)),
    ),
}
REVERSE = {"paris-boulevard-photo-1", "times-square-photo-0"}


def study(args):
    prior = argparse.Namespace(**(vars(args) | {"batch": args.prior}))
    masked = argparse.Namespace(**(vars(args) | {"batch": args.masked}))
    _, records, settings, old_adapters, hashes = six_inputs(prior)
    masked_index = read(args.masked / "inference" / "index.json")
    hashes["adapters"]["masked-rgb6"] = hashes["adapters"]["mse-rgb"]
    if (masked_index["hashes"]["source"] != hashes["source"]
            or masked_index["hashes"]["manifest"] != hashes["manifest"]
            or masked_index["hashes"]["adapters"]["masked-rgb6"] != hashes["adapters"]["masked-rgb6"]):
        raise ValueError("The masked reference came from different paired inputs or weights.")
    config_hashes = {row["scene"]: row["config_sha256"] for row in masked_index["pairs"] if row["repeat"] == 1}
    if config_hashes.keys() != records.keys() or not REVERSE.issubset(records):
        raise ValueError("Expected all eight development configurations.")
    calibration_path = args.batch / "preparation" / "calibration.json"
    calibration = read(calibration_path)
    adapters = {}
    reports = {}
    for case in CASES:
        folder = args.batch / "train" / case
        adapters[case] = folder / "adapter.safetensors"
        report = read(folder / "training.json")
        hashes["adapters"][case] = checksum(adapters[case])
        config = report["config"]
        weight = calibration["detail_weight"] if case == "detail" else 0.
        if (report["status"] != "complete" or report["adapter_sha256"] != hashes["adapters"][case]
                or len(report["updates"]) != CHECKS[-1] or config["case"] != case
                or config["detail_weight"] != weight
                or config["initial_adapter_sha256"] != checksum(old_adapters["mse-rgb"])
                or config["calibration_sha256"] != checksum(calibration_path)
                or config["manifest_sha256"] != hashes["manifest"] or config["source_sha256"] != hashes["source"]
                or max(report["native_parity"]["max_abs"].values()) > 2e-5):
            raise ValueError(f"Invalid continued adapter {case}.")
        reports[case] = report
    first, second = (reports[case]["updates"] for case in CASES)
    forward_losses = ("terminal_mse", "pooled_rgb", "detail")
    if ([row["examples"] for row in first] != [row["examples"] for row in second]
            or not all(isclose(first[0][key], second[0][key], rel_tol=1e-6, abs_tol=1e-9)
                       for key in forward_losses)):
        raise ValueError("The arms must share the same data order and starting forward losses.")
    hashes.update(masked_index=checksum(args.masked / "inference" / "index.json"),
                  continuation_calibration=checksum(calibration_path),
                  instrumentation=checksum(Path(__file__).with_name("stage.py")),
                  evaluator=checksum(Path(__file__)))
    return prior, masked, records, settings, adapters, hashes, config_hashes


def check_pair(items, reference):
    initial = reference["schedule"]
    for case, item in items.items():
        schedule = item["schedule"]
        restart = schedule["masked_restart"]
        if (len(schedule["shared_input_latents_sha256"]) != 6
                or initial["shared_input_latents_sha256"][0] != schedule["shared_input_latents_sha256"][0]
                or initial["first_crop_unet_inputs_sha256"] != schedule["first_crop_unet_inputs_sha256"]
                or schedule["shared_input_latents_sha256"][-1] != restart["post_restart_sha256"]
                or restart["pre_restart_sha256"] == restart["post_restart_sha256"]
                or restart["source_teacher_index"] != 12 or restart["restart_teacher_index"] != 17
                or restart["sigma"] != initial["masked_restart"]["sigma"]
                or not restart["protected_latent_equal"] or item["depth"] != reference["depth"]):
            raise ValueError(f"{case} changed the start, solver setup, mask or DA2.")


def evaluate(args, renderer=None, meter=None):
    prior, masked, records, settings, adapters, hashes, config_hashes = study(args)
    (args.batch / "inputs").mkdir(exist_ok=True)
    score_dir = args.batch / "evidence"
    if args.score:
        score_dir.mkdir(exist_ok=True)
    pairs, details = [], []
    for index, (scene, record) in enumerate(records.items()):
        archived = config_path(masked.batch, scene)
        cfg = config_path(args.batch, scene)
        if checksum(archived) != config_hashes[scene]:
            raise ValueError(f"Changed original input for {scene}.")
        if not cfg.exists() and not args.score:
            shutil.copyfile(archived, cfg)
        if checksum(cfg) != config_hashes[scene]:
            raise ValueError(f"Unpaired input for {scene}.")
        original = audit(masked, cfg, record, 1, "masked-rgb6", hashes, steps=6)
        order = CASES if index % 2 == 0 else CASES[::-1]
        orders = (order, order[::-1]) if scene in REVERSE else (order,)
        timings = {}
        for repeat, order in enumerate(orders, 1):
            items = {}
            for case in order:
                run, result = run_paths(args.batch, repeat, case, scene, steps=6)
                done = ((run / "timing.json").is_file() and (result / "report.json").is_file()
                        and read(run / "timing.json")["exit_code"] == 0)
                if not done and not args.score:
                    if run.exists():
                        retry = args.batch / "retries" / f"{scene}-{case}-{repeat}-{time_ns()}"
                        retry.parent.mkdir(exist_ok=True)
                        run.rename(retry)
                    options = argparse.Namespace(
                        source=args.source, input=cfg, sdxl=args.sdxl, depth=args.depth, cuda_bootstrap=args.cuda_bootstrap,
                        depth_backend="da2", solver="euler", adapter=adapters[case], prefix_adapter=None,
                        capture_index=None, renoise_bank=0, teacher_indices=REFINED, record_latents=True,
                        masked_restart=True, output=args.batch / "inference" / f"repeat-{repeat}" / case,
                    )
                    if not run_scene(options, scene, 6):
                        raise RuntimeError(f"Scene {scene}/{case}/{repeat} failed. See {run / 'pipeline.log'}.")
                items[case] = audit(args, cfg, record, repeat, case, hashes, steps=6)
            check_pair(items, original)
            timings[repeat] = {"order": order, "conditions": items}
            pairs.append({"scene": scene, "repeat": repeat, "order": order, "config_sha256": checksum(cfg)})
            if not args.score:
                write_record(args.batch / "inference" / "index.json", {"hashes": hashes, "pairs": pairs})
                print(f"validated {scene} repeat {repeat}", flush=True)
        if args.score:
            if len(timings) == 2:
                for case in CASES:
                    first = timings[1]["conditions"][case]
                    second = timings[2]["conditions"][case]
                    if any(first[key] != second[key] for key in
                           ("panorama_sha256", "world_sha256", "path_coverage")):
                        raise ValueError(f"Execution order changed {scene}/{case} outputs.")
            past = {case: audit(prior, cfg, record, 1, case, hashes) for case in ARCHIVED[:2]}
            timings[1]["conditions"].update(past | {"masked-rgb6": original})
            results = {case: run_paths(prior.batch, 1, case, scene)[1] for case in ARCHIVED[:2]}
            results["masked-rgb6"] = run_paths(masked.batch, 1, "masked-rgb6", scene, steps=6)[1]
            results.update({case: run_paths(args.batch, 1, case, scene, steps=6)[1] for case in CASES})
            output = score_dir / scene
            output.mkdir(exist_ok=True)
            poses, metrics = render_metrics(args.cache / scene / "anchor.png", settings, results, LABELS,
                                            renderer, meter, output,
                                            detail_regions=DETAIL_REGIONS.get(scene, ()))
            report = {"scene": scene, "poses": poses, "metrics": metrics, "timing_repeats": timings,
                      "score_vram": meter.report()["stages"][scene]}
            write_record(output / "measurements.json", report)
            details.append(report)
            print(f"saved {scene} views and detail scores", flush=True)
    if args.score:
        index = read(args.batch / "inference" / "index.json")
        if index != {"hashes": hashes, "pairs": [row | {"order": list(row["order"])} for row in pairs]}:
            raise ValueError("Generation and evaluation records differ.")
        summarize_detail(score_dir, details, hashes)


def summarize_detail(output, rows, hashes):
    cases = ARCHIVED + CASES
    references = {case: () for case in cases} | {"detail": ("continue-loss",)}
    summary = summarize(rows, cases, timing_references=references)
    for case in cases:
        summary[case]["editable_gradient_mae_8bit"] = mean(
            row["metrics"][case]["editable_gradient_mae_8bit"] for row in rows)
    chrono = summary["detail"]["paired_timing"]["continue-loss"]
    outpaint = timing_pairs(rows, "detail", "continue-loss", "outpaint_cuda_seconds", 1)
    chrono["outpaint_delta_seconds"] = outpaint
    chrono["median_outpaint_delta_seconds"] = median(outpaint)
    regions = {row["scene"]: {case: row["metrics"][case]["detail_regions"] for case in cases}
               for row in rows if row["scene"] in DETAIL_REGIONS}
    write_record(output / "summary.json", {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "hashes": hashes,
        "scenes": [row["scene"] for row in rows], "archived_quality_references": list(ARCHIVED),
        "fresh_primary_runs": len(rows) * len(CASES), "reverse_scenes": sorted(REVERSE),
        "conditions": summary, "detail_regions": regions,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "cache", "manifest", "batch", "prior", "masked", "depth", "cuda-bootstrap"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        renderer = Renderer(160)
        with MemoryBudget(BUDGET_BYTES) as meter:
            evaluate(args, renderer, meter)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

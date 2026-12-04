"""Run and score the five paired conditions on the eight development scenes."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import time_ns

import numpy as np
from PIL import Image, ImageOps
import torch

from compare_steps import gradient_error, psnr, read, rgb, view_metrics
from probe_schedules import PAIRED_INPUTS, check_grid, masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.geometry import camera_at, camera_path
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record
from run import run_scene
from train_six_steps import CASES as TRAINED, REFINED, UPDATES


CASES = ("teacher", "karras12", "base6", *TRAINED)
STEPS = {"teacher": 19, "karras12": 12, **dict.fromkeys(CASES[2:], 6)}
LABELS = dict(zip(CASES, ("19 teacher", "12 Karras", "6 untrained", "6 MSE", "6 MSE + RGB"), strict=True))
POSES = ("left", "right", "forward", "return")
REVERSE_REPEATS = {"paris-boulevard-photo-0", "times-square-photo-0"}
STAGES = ("synchronized_panorama", "single_rgbd_lift", "matched_route")


def inputs(args):
    manifest_hash = checksum(args.manifest)
    manifest = read(args.manifest)
    examples = {row["id"]: row for row in manifest["examples"] if row["split"] == "dev"}
    cache = read(args.cache / "cache-report.json")
    records = {row["id"]: row for row in cache["records"] if row["split"] == "dev"}
    if len(examples) != 8 or examples.keys() != records.keys() or manifest_hash != cache["manifest_sha256"]:
        raise ValueError("Use the original eight development scenes and teacher cache.")
    calibration_path = args.batch / "preparation" / "calibration.json"
    calibration = read(calibration_path)
    if calibration["inputs"]["manifest_sha256"] != manifest_hash:
        raise ValueError("The gradient calibration used a different manifest.")
    settings = read(args.source / "inputs" / "unified-scene.json")
    source_hash = checksum(args.source / "synchronized_scene.py")
    adapters = dict.fromkeys(CASES)
    hashes = dict.fromkeys(CASES)
    order = None
    for case in TRAINED:
        folder = args.batch / "train" / case
        report = read(folder / "training.json")
        path = folder / "adapter.safetensors"
        adapter_sha = checksum(path)
        if (report["status"] != "completed" or len(report["updates"]) != UPDATES
                or report["adapter_sha256"] != adapter_sha
                or report["config"]["source_sha256"] != source_hash
                or report["config"]["calibration_sha256"] != checksum(calibration_path)
                or report["config"]["case"] != case
                or max(report["native_parity"]["max_abs"].values()) > 2e-5):
            raise ValueError(f"Invalid trained checkpoint for {case}.")
        seen = [row["examples"] for row in report["updates"]]
        if order is not None and order != seen:
            raise ValueError("Trained conditions saw different examples.")
        order = seen
        adapters[case], hashes[case] = path, adapter_sha
    return examples, records, settings, adapters, {
        "source": source_hash, "manifest": manifest_hash, "adapters": hashes, "calibration": checksum(calibration_path),
    }


def run_paths(batch, repeat, case, scene, *, steps=None):
    updates = STEPS[case] if steps is None else steps
    path = batch / "inference" / f"repeat-{repeat}" / case / scene / str(updates)
    return path, path / scene


def audit(args, config, record, repeat, case, hashes, *, steps=None, solver="euler", teacher_indices=None):
    scene = record["id"]
    run, result = run_paths(args.batch, repeat, case, scene, steps=steps)
    timing = read(run / "timing.json")
    report = read(result / "report.json")
    schedule = read(result / "schedule.json")
    updates = STEPS[case] if steps is None else steps
    orders = [1] * updates if solver == "euler" else [1, *([2] * (updates - 2)), 1]
    teacher = record["schedule"]
    recipe = read(config)["build"]
    expected_route = camera_path(recipe["route"], recipe["fps"])
    if case == "karras12":
        if (any(schedule[k] != teacher[k] for k in PAIRED_INPUTS)
                or schedule["active_sigmas"][-2] != teacher["active_sigmas"][-2]
                or len(schedule["active_timesteps"]) != 12
                or len(schedule["active_sigmas"]) != 13
                or any(a <= b for a, b in zip(schedule["active_sigmas"][:-1], schedule["active_sigmas"][1:]))):
            raise ValueError(f"12-step Karras changed the paired inputs or its endpoint on {scene}.")
    else:
        indices = range(19) if case == "teacher" else (REFINED if teacher_indices is None else teacher_indices)
        check_grid(schedule, teacher, indices)
    if (timing["exit_code"] != 0 or timing["depth_backend"] != "da2" or timing["solver"] != solver or schedule["solver"] != solver
            or timing["steps"] != updates or schedule["effective_steps"] != updates
            or schedule["solver_orders"] != orders or report["synchronization"]["steps"] != updates
            or schedule["adapter_sha256"] != hashes["adapters"][case]
            or schedule["unet_calls"] != 2 * updates or schedule["anchor_unet_calls"] != 33
            or schedule["total_unet_calls"] != 33 + 2 * updates or schedule["condition_samples"] != 4 * updates
            or report["source_code_sha256"] != hashes["source"] or report["settings_sha256"] != checksum(config)
            or report["anchor_sha256"] != checksum(args.cache / scene / "anchor.png")
            or report["route"] != expected_route or len(report["frames"]) != len(expected_route)
            or len(expected_route) != 97):
        raise ValueError(f"Invalid paired output, inputs or U-Net calls for {scene}/{case}/{repeat}.")
    panorama = checksum(result / "panorama.png")
    if case == "teacher" and panorama != record["panorama_sha256"]:
        raise ValueError(f"Native 19-step generation failed to reproduce the cached teacher on {scene}.")
    coverage = [frame["alpha_after"] for frame in report["frames"]]
    if any(not isfinite(value) or not 0 <= value <= 1 for value in coverage):
        raise ValueError(f"Invalid frame coverage for {scene}/{case}/{repeat}.")
    return {
        "wall_seconds": timing["wall_seconds"], "outpaint_cuda_seconds": schedule["outpaint_cuda_elapsed_seconds"],
        "vram_peak_bytes": report["memory"]["device_used_peak_bytes"],
        "stages": {key: report["memory"]["stages"][key]["seconds"] for key in STAGES},
        "path_coverage": coverage, "path_min_coverage": min(coverage), "path_mean_coverage": mean(coverage),
        "panorama_sha256": panorama, "world_sha256": report["world_sha256"], "route": report["route"],
        "depth": report["depth"], "depth_scale": report["depth_scale"], "schedule": schedule,
    }


def config_path(batch, scene):
    return batch / "inputs" / f"{scene}.json"


def generate(args, examples, records, settings, adapters, hashes):
    (args.batch / "inputs").mkdir(exist_ok=True)
    pairs = []
    for number, (scene, example) in enumerate(examples.items()):
        cfg = config_path(args.batch, scene)
        write_record(cfg, settings | {
            "scenes": {scene: example | {"title": scene, "title_ko": scene}},
            "synchronization": settings["synchronization"] | {"seed": example["outpaint_seed"]},
        })
        offset = number % len(CASES)
        forward = CASES[offset:] + CASES[:offset]
        orders = (forward, forward[::-1]) if scene in REVERSE_REPEATS else (forward,)
        for repeat, order in enumerate(orders, 1):
            for case in order:
                run, output = run_paths(args.batch, repeat, case, scene)
                if not ((run / "timing.json").is_file() and (output / "report.json").is_file()
                        and read(run / "timing.json")["exit_code"] == 0):
                    if run.exists():
                        retry = args.batch / "retries" / f"{scene}-{case}-{repeat}-{time_ns()}"
                        retry.parent.mkdir(exist_ok=True)
                        run.rename(retry)
                    options = argparse.Namespace(
                        source=args.source, input=cfg, sdxl=args.sdxl, depth=args.depth,
                        cuda_bootstrap=args.cuda_bootstrap, depth_backend="da2", solver="euler",
                        adapter=adapters[case], prefix_adapter=None, capture_index=None, renoise_bank=0,
                        teacher_indices=REFINED if case in CASES[2:] else None,
                        output=args.batch / "inference" / f"repeat-{repeat}" / case,
                    )
                    if not run_scene(options, scene, STEPS[case]):
                        raise RuntimeError(f"Native scene failed: {scene}/{case}/{repeat}. See {run / 'pipeline.log'}.")
                audit(args, cfg, records[scene], repeat, case, hashes)
            pairs.append({"scene": scene, "repeat": repeat, "order": list(order), "config_sha256": checksum(cfg)})
            write_record(args.batch / "inference" / "index.json", {"hashes": hashes, "pairs": pairs})


def render_metrics(anchor_path, settings, results, labels, renderer, meter, output, *, detail_regions=None):
    anchor = rgb(anchor_path)
    guide, exact, distance, (_, left), outside, band = masks(anchor, settings["synchronization"])
    core = distance >= settings["synchronization"]["context_rim_px"] + 5
    recipe = settings["build"]
    poses = {row["id"]: row["pose"] for row in recipe["route"] if row.get("id") in POSES}
    poses["return"] = recipe["route"][-1]["pose"]
    cameras = {name: camera_at(*poses[name], size=tuple(recipe["frame_px"])) for name in POSES}
    images, rendered = {}, {}
    with meter.measure(output.name):
        for case, path in results.items():
            image = rgb(path / "panorama.png")
            if (not np.array_equal(image[core], guide[core])
                    or not np.array_equal(np.load(path / "protected-mask.npy", allow_pickle=False), exact)):
                raise ValueError(f"The protected RGB core changed in {path}.")
            images[case] = image
            world = layers(path / "world.npz")
            rendered[case] = {pose: observe(renderer, *world, camera)[0] for pose, camera in cameras.items()}
    reference = rendered["teacher"]
    teacher_image = images["teacher"]
    valid = {name: stable(view) for name, view in reference.items()}
    common = {name: np.logical_and.reduce([stable(views[name]) for views in rendered.values()]) for name in POSES}
    if any(not support.any() for support in common.values()):
        raise ValueError(f"No shared stable depth in {output}.")
    metrics = {}
    for case, image in images.items():
        views = {}
        for pose, view in rendered[case].items():
            comparable = common[pose]
            relative = abs(view.depth[comparable] / reference[pose].depth[comparable] - 1)
            views[pose] = view_metrics(view, reference[pose], valid[pose]) | {
                "fixed_support_depth_absrel": float(relative.mean()), "fixed_support_fraction": float(comparable.mean()),
            }
        metrics[case] = {
            "editable_psnr_db": psnr(image, teacher_image, ~exact), "outside_psnr_db": psnr(image, teacher_image, outside),
            "blend_gradient_mae_8bit": gradient_error(image, teacher_image, band), "views": views,
        }
    sheet([(f"{pose.title()} | {labels[case]}", rendered[case][pose].rgb)
           for pose in POSES for case in results], output / "matched-views.jpg", cell=(512, 288), columns=len(results))
    rim = settings["synchronization"]["context_rim_px"]
    mid = teacher_image.shape[0] // 2
    edges = (("Left", left + rim), ("Right", left + anchor.shape[1] - rim))
    sheet([(f"{side} blend | {labels[case]}", image[mid-180:mid+180, edge-180:edge+180])
           for side, edge in edges for case, image in images.items()],
          output / "blend-details.jpg", cell=(340, 340), columns=len(results))
    crops = (("left", slice(0, 400)), ("right", slice(-400, None)))
    sheet([(f"{pose.title()} turn | {labels[case]}", rendered[case][pose].rgb[65:465, crop])
           for pose, crop in crops for case in results], output / "turn-details.jpg", cell=(340, 340), columns=len(results))
    if detail_regions is not None:
        supported = {pose: np.logical_and.reduce([views[pose].supported for views in rendered.values()])
                     for pose in POSES}
        editable = distance < settings["synchronization"]["context_rim_px"] + 5
        focus = []
        cell = (336, 230)
        for name, pose, bounds in detail_regions:
            x0, y0, x1, y1 = bounds
            area = (slice(y0, y1), slice(x0, x1))
            all_images = images if pose == "panorama" else {case: views[pose].rgb for case, views in rendered.items()}
            support = editable if pose == "panorama" else supported[pose]
            for case, image in all_images.items():
                patch, target, valid = image[area], all_images["teacher"][area], support[area]
                if len(patch) != y1 - y0 or patch.shape[1] != x1 - x0 or not valid.any():
                    raise ValueError(f"Invalid fixed region {name} for {output.name}.")
                detail = detail_gradient_mae(patch, target, valid)
                metrics[case].setdefault("detail_regions", {})[name] = {
                    "view": pose, "bounds_xyxy": bounds, "common_support": float(valid.mean()),
                    "rgb_mae_8bit": float(np.abs(patch.astype("f4") - target.astype("f4"))[valid].mean()),
                    "gradient_mae_8bit": detail,
                }
                preview = ImageOps.pad(Image.fromarray(patch), cell, method=Image.Resampling.LANCZOS, color="#24312b")
                focus.append((f"{name} | {labels[case]}", np.asarray(preview)))
        if focus:
            sheet(focus, output / "detail-regions.jpg", cell=cell, columns=len(results))
        for case, image in images.items():
            metrics[case]["editable_gradient_mae_8bit"] = detail_gradient_mae(image, teacher_image, editable)
    return poses, metrics


def detail_gradient_mae(image, target, valid):
    residual = image.astype("f4") - target.astype("f4")
    horizontal = np.abs(np.diff(residual, axis=1))[valid[:, 1:] & valid[:, :-1]]
    vertical = np.abs(np.diff(residual, axis=0))[valid[1:, :] & valid[:-1, :]]
    if horizontal.size + vertical.size == 0:
        raise ValueError("The fixed RGB detail region has no valid pixel pairs.")
    return float((horizontal.sum(dtype="f8") + vertical.sum(dtype="f8")) /
                 (horizontal.size + vertical.size))


def measure(args, record, pairs, settings, renderer, meter, hashes):
    scene = record["id"]
    cfg = config_path(args.batch, scene)
    output = args.batch / "evidence" / scene
    output.mkdir(parents=True, exist_ok=True)
    repeats = {1, 2} if scene in REVERSE_REPEATS else {1}
    if len(pairs) != len(repeats) or {pair["repeat"] for pair in pairs} != repeats:
        raise ValueError(f"{scene} has incomplete timing runs.")
    timings = {}
    for pair in pairs:
        index = pair["repeat"]
        if set(pair["order"]) != set(CASES) or pair["config_sha256"] != checksum(cfg):
            raise ValueError(f"Saved timing order or configuration changed for {scene}.")
        timings[index] = {"order": pair["order"],
                          "conditions": {case: audit(args, cfg, record, index, case, hashes)
                                         for case in pair["order"]}}
    first = timings[1]["conditions"]
    if 2 in timings:
        for case in CASES:
            repeat = timings[2]["conditions"][case]
            if any(first[case][key] != repeat[key] for key in ("panorama_sha256", "world_sha256", "path_coverage")):
                raise ValueError(f"Scene outputs changed across repeats for {scene}/{case}.")
    if any(item["depth"] != first["teacher"]["depth"] for run in timings.values()
           for item in run["conditions"].values()):
        raise ValueError(f"DA2 checkpoint or processor changed for {scene}.")

    results = {case: run_paths(args.batch, 1, case, scene)[1] for case in CASES}
    poses, metrics = render_metrics(args.cache / scene / "anchor.png", settings, results, LABELS,
                                    renderer, meter, output)
    report = {"scene": scene, "family": record["family"], "anchor_seed": record["anchor_seed"],
              "outpaint_seed": record["outpaint_seed"], "poses": poses, "metrics": metrics, "timing_repeats": timings}
    write_record(output / "measurements.json", report)
    print(f"Saved paired images and metrics for {scene}", flush=True)
    return report


def timing_pairs(records, case, reference, metric, repeat):
    def seconds(record, name):
        return record["timing_repeats"][repeat]["conditions"][name][metric]

    return [seconds(record, case) - seconds(record, reference)
            for record in records if repeat in record["timing_repeats"]]


def summarize(records, cases=CASES, *, timing_references=None):
    summary = {}
    for case in cases:
        metrics = [record["metrics"][case] for record in records]
        timings = [record["timing_repeats"][1]["conditions"][case] for record in records]
        at_return = [row["views"]["return"] for row in metrics]
        depth = [view["depth_absrel"] for view in at_return]
        if any(value is None or not isfinite(value) for value in depth):
            raise ValueError(f"Missing return depth for {case}.")
        failures = []
        for record in records:
            first = record["timing_repeats"][1]["conditions"]
            baseline = record["metrics"]["karras12"]["views"]["return"]
            candidate = record["metrics"][case]["views"]["return"]
            delta_path = first[case]["path_min_coverage"] - first["karras12"]["path_min_coverage"]
            delta_support = candidate["shared_stable_depth_fraction"] - baseline["shared_stable_depth_fraction"]
            if min(delta_path, delta_support) < -.01:
                failures.append({"scene": record["scene"], "min_path_coverage_delta": delta_path,
                                 "shared_return_depth_delta": delta_support})
        paired = {}
        references = ("teacher", "karras12") if timing_references is None else timing_references[case]
        for reference in references:
            values = timing_pairs(records, case, reference, "wall_seconds", 1)
            paired[reference] = {"wall_delta_seconds": values, "median_wall_delta_seconds": median(values),
                                 "mean_wall_delta_seconds": mean(values), "faster_count": sum(x < 0 for x in values),
                                 "reverse_wall_delta_seconds": timing_pairs(records, case, reference, "wall_seconds", 2)}
        summary[case] = {
            "steps": timings[0]["schedule"]["effective_steps"], "editable_psnr_db": "inf" if case == "teacher" else mean(
                float(row["editable_psnr_db"]) for row in metrics),
            "blend_gradient_mae_8bit": mean(row["blend_gradient_mae_8bit"] for row in metrics),
            "mean_depth_absrel": {pose: mean(row["views"][pose]["depth_absrel"] for row in metrics) for pose in POSES},
            "mean_fixed_support_depth_absrel": {pose: mean(row["views"][pose]["fixed_support_depth_absrel"]
                                                         for row in metrics) for pose in POSES},
            "mean_return_common_stable_fraction": mean(view["shared_stable_depth_fraction"] for view in at_return),
            "worst_return_depth_absrel": max(depth), "return_at_or_below_5_percent": sum(value <= .05 for value in depth),
            "return_below_1_percent": sum(value < .01 for value in depth),
            "min_path_coverage": min(row["path_min_coverage"] for row in timings),
            "mean_path_coverage": mean(row["path_mean_coverage"] for row in timings),
            "coverage_failures_vs_12": failures, "mean_wall_seconds": mean(row["wall_seconds"] for row in timings),
            "median_wall_seconds": median(row["wall_seconds"] for row in timings),
            "mean_outpaint_cuda_seconds": mean(row["outpaint_cuda_seconds"] for row in timings),
            "mean_stage_seconds": {key: mean(row["stages"][key] for row in timings) for key in STAGES},
            "vram_peak_bytes": max(row["vram_peak_bytes"] for row in timings),
            "total_unet_calls": timings[0]["schedule"]["total_unet_calls"], "paired_timing": paired,
        }
    return summary


def score(args, records, settings, hashes):
    index = read(args.batch / "inference" / "index.json")
    if (index["hashes"] != hashes or not REVERSE_REPEATS.issubset(records)
            or len(index["pairs"]) != len(records) + len(REVERSE_REPEATS)):
        raise ValueError("Incomplete or mismatched paired inference.")
    renderer = Renderer(160)
    with MemoryBudget(BUDGET_BYTES) as meter:
        measured = [measure(args, row, [pair for pair in index["pairs"] if pair["scene"] == scene],
                            settings, renderer, meter, hashes) for scene, row in records.items()]
    report = {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "gsplat": renderer.version,
        "hashes": hashes, "development_size": len(measured), "primary_runs_per_case": len(measured),
        "additional_reverse_scenes": sorted(REVERSE_REPEATS), "measurements": meter.report(),
        "conditions": summarize(measured), "scenes": [row["scene"] for row in measured],
    }
    write_record(args.batch / "evidence" / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "cache", "manifest", "batch", "depth", "cuda-bootstrap"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    examples, records, settings, adapters, hashes = inputs(args)
    if args.score:
        score(args, records, settings, hashes)
    else:
        generate(args, examples, records, settings, adapters, hashes)


if __name__ == "__main__":
    main()

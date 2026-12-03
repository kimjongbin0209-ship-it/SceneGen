"""Score paired prefix predictions, native 3DGS renders, and runtime on KCLOUD."""

import argparse
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from compare_steps import gradient_error, psnr, read, rgb, view_metrics
from evaluate_lcm_dev import record_views
from probe_schedules import masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.geometry import camera_at
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record
from run_prefix_study import check_run, run_paths
from stage import digest
from train_distillation import load_examples
from verify_prefix import GRIDS, HANDOFF


POSES = ("left", "right", "return")
LABELS = {"teacher": "19 reference", "a": "A | 4 Euler", "b": "B | 3 Euler"}
IMAGE_STAGES = ("synchronized_panorama", "single_rgbd_lift", "matched_route")


def latent_error(path, schedule, record, tensors):
    state = np.load(path / "captured-latent.npy", allow_pickle=False)
    if digest(state) != schedule["captured_latent_sha256"]:
        raise ValueError(f"{path} changed the recorded handoff.")
    reference = tensors[f"state_{HANDOFF}"].numpy()
    edit = np.broadcast_to(tensors["edit"].numpy(), reference.shape)
    if not np.array_equal(state[~edit], reference[~edit]):
        raise ValueError(f"{path} changed the protected handoff latent.")
    sigma = record["schedule"]["active_sigmas"][HANDOFF]
    return float(np.square(state[edit] - reference[edit]).mean() ** .5 / sqrt(1 + sigma**2))


def benchmark(args, record, pairs, hashes, grids=GRIDS, prefix_hashes=None, suffix_hashes=None):
    key = record["id"]
    pairs_by_repeat = {}
    for pair in pairs:
        repeat = pair["repeat"]
        expected = hashes | {"settings": pair["settings_sha256"]}
        audited = {}
        for case in pair["order"]:
            case_expected = expected if prefix_hashes is None else expected | {"prefix": prefix_hashes[case]}
            if suffix_hashes is not None:
                case_expected = case_expected | {"endpoint": suffix_hashes[case]}
            timing, report, schedule = check_run(
                args.batch, repeat, case, record, args.cache / key, case_expected, grids,
                uses_prefix=True if prefix_hashes is not None else None,
            )
            _, path = run_paths(args.batch, repeat, case, key, grids)
            audited[case] = {
                "wall_seconds": timing["wall_seconds"],
                "outpaint_cuda_seconds": schedule["outpaint_cuda_elapsed_seconds"],
                "peak_device_memory_bytes": report["memory"]["device_used_peak_bytes"],
                "stages": {stage: report["memory"]["stages"][stage]["seconds"] for stage in IMAGE_STAGES},
                "schedule": schedule, "panorama_sha256": checksum(path / "panorama.png"),
                "world_sha256": report["world_sha256"],
                "route": report["route"], "depth": report["depth"],
                "path_min_coverage": min(frame["alpha_after"] for frame in report["frames"]),
            }
        pairs_by_repeat[repeat] = {"order": pair["order"], "conditions": audited}
    first, second = (pairs_by_repeat[i]["conditions"] for i in (1, 2))
    for case in grids:
        if (any(first[case][name] != second[case][name] for name in ("panorama_sha256", "world_sha256"))
                or first[case]["schedule"]["captured_latent_sha256"] != second[case]["schedule"]["captured_latent_sha256"]):
            raise ValueError(f"Timing repetitions changed the generated scene for {key} {case}.")
    runs = [row for entry in pairs_by_repeat.values() for row in entry["conditions"].values()]
    if any(row["route"] != runs[0]["route"] or row["depth"] != runs[0]["depth"] for row in runs):
        raise ValueError(f"Camera path or DA2 changed for {key}.")
    return pairs_by_repeat


def measure(args, record, tensors, settings, timings, renderer, depth, grids=GRIDS, labels=LABELS):
    key = record["id"]
    cached, output = args.cache / key, args.output / key
    output.mkdir(parents=True, exist_ok=True)
    anchor = rgb(cached / "anchor.png")
    teacher = rgb(cached / "panorama.png")
    if checksum(cached / "panorama.png") != record["panorama_sha256"]:
        raise ValueError(f"The 19-step reference changed for {key}.")
    cfg = settings["synchronization"]
    guide, exact, distance, placement, outside, band = masks(anchor, cfg)
    core = distance >= cfg["context_rim_px"] + 5
    anchor_depth, _ = depth.estimate(anchor)
    _, reference = record_views(renderer, depth, teacher, settings, anchor_depth, exact, placement)
    recipe = settings["build"]
    poses = {row["id"]: row["pose"] for row in recipe["route"] if row.get("id") in POSES}
    poses["return"] = recipe["route"][-1]["pose"]
    cameras = {pose: camera_at(*poses[pose], size=tuple(recipe["frame_px"])) for pose in POSES}
    images, rendered, errors = {"teacher": teacher}, {"teacher": reference}, {}
    for case in grids:
        _, path = run_paths(args.batch, 1, case, key, grids)
        images[case] = rgb(path / "panorama.png")
        if (not np.array_equal(images[case][core], guide[core])
                or not np.array_equal(np.load(path / "protected-mask.npy", allow_pickle=False), exact)):
            raise ValueError(f"{key} {case} changed the anchor or mask.")
        world = layers(path / "world.npz")
        rendered[case] = {pose: observe(renderer, *world, camera)[0] for pose, camera in cameras.items()}
        errors[case] = latent_error(path, timings[1]["conditions"][case]["schedule"], record, tensors)
    valid = {pose: stable(reference[pose]) for pose in POSES}
    shared = {pose: np.logical_and.reduce([stable(entry[pose]) for entry in rendered.values()]) for pose in POSES}
    if any(not mask.any() for mask in shared.values()):
        raise ValueError(f"No common stable depth for {key}.")
    conditions = {}
    for case, image in images.items():
        views = {}
        for pose in POSES:
            view = rendered[case][pose]
            mask = shared[pose]
            relative = abs(view.depth[mask] / reference[pose].depth[mask] - 1)
            views[pose] = view_metrics(view, reference[pose], valid[pose]) | {
                "fixed_support_depth_absrel": float(relative.mean()), "fixed_support_fraction": float(mask.mean()),
            }
        conditions[case] = {
            "editable_psnr_db": psnr(image, teacher, ~exact), "outside_psnr_db": psnr(image, teacher, outside),
            "blend_gradient_mae_8bit": gradient_error(image, teacher, band), "views": views,
        }
        if case in errors:
            conditions[case]["editable_latent_12_rmse_vp"] = errors[case]
    sheet([(f"{pose.title()} | {labels[case]}", views[pose].rgb)
           for pose in POSES for case, views in rendered.items()],
          output / "matched-views.jpg", columns=len(images), cell=(560, 315))
    _, left = placement
    middle = teacher.shape[0] // 2
    rim = cfg["context_rim_px"]
    edges = {"Left": left + rim, "Right": left + anchor.shape[1] - rim}
    sheet([(f"{side} | {labels[case]}", image[middle-180:middle+180, edge-180:edge+180])
           for side, edge in edges.items() for case, image in images.items()],
          output / "blend-details.jpg", columns=len(images), cell=(360, 360))
    result = {"scene": key, "family": record["family"], "anchor_seed": record["anchor_seed"],
              "outpaint_seed": record["outpaint_seed"], "conditions": conditions, "timing_repeats": timings}
    write_record(output / "measurements.json", result)
    print(f"Evaluated {key} on the same left, right and return cameras", flush=True)
    return result


def summarize_cases(records, cases):
    totals = {}
    for case in cases:
        scores = [record["conditions"][case] for record in records]
        times = [repeat["conditions"][case] for row in records for repeat in row["timing_repeats"].values()]
        returns = [row["views"]["return"]["depth_absrel"] for row in scores]
        if any(error is None or not isfinite(error) for error in returns):
            raise ValueError(f"Missing stable return depth for {case}.")
        editable = mean(float(row["editable_psnr_db"]) for row in scores)
        totals[case] = {
            "mean_editable_latent_12_rmse_vp": mean(row["editable_latent_12_rmse_vp"] for row in scores),
            "mean_editable_psnr_db": editable if isfinite(editable) else "inf",
            "mean_blend_gradient_mae_8bit": mean(row["blend_gradient_mae_8bit"] for row in scores),
            "mean_view_depth_absrel": {pose: mean(row["views"][pose]["depth_absrel"] for row in scores) for pose in POSES},
            "mean_fixed_support_absrel": {
                pose: mean(row["views"][pose]["fixed_support_depth_absrel"] for row in scores) for pose in POSES
            },
            "worst_return_depth_absrel": max(returns), "return_at_or_below_5_percent": sum(x <= .05 for x in returns),
            "min_path_coverage": min(time["path_min_coverage"] for time in times),
            "mean_wall_seconds": mean(time["wall_seconds"] for time in times),
            "median_wall_seconds": median(time["wall_seconds"] for time in times),
            "mean_outpaint_cuda_seconds": mean(time["outpaint_cuda_seconds"] for time in times),
            "mean_stage_seconds": {key: mean(time["stages"][key] for time in times) for key in IMAGE_STAGES},
            "peak_device_memory_bytes": max(time["peak_device_memory_bytes"] for time in times),
            "total_unet_calls": times[0]["schedule"]["total_unet_calls"],
        }
    return totals


def summarize(records):
    totals = summarize_cases(records, GRIDS)
    pairs = [repeat["conditions"] for row in records for repeat in row["timing_repeats"].values()]
    wall_deltas = [pair["b"]["wall_seconds"] - pair["a"]["wall_seconds"] for pair in pairs]
    return totals, {"b_minus_a_seconds": wall_deltas, "mean_seconds": mean(wall_deltas),
                    "median_seconds": median(wall_deltas), "b_faster_count": sum(x < 0 for x in wall_deltas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "depth", "cache", "batch", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = read(args.batch / "inference" / "index.json")
    pairs = index["pairs"]
    rows, manifest = load_examples(args.cache, "dev")
    if (len(rows) != 8 or len(pairs) != 16 or index["hashes"]["manifest"] != manifest
            or {(p["scene"], p["repeat"]) for p in pairs} != {(r["id"], i) for r, _ in rows for i in (1, 2)}):
        raise ValueError("Expected two complete pairs for each of the eight fixed development inputs.")
    settings = read(args.source / "inputs" / "unified-scene.json")
    args.output.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(160)
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        with meter.measure("3dgs_evidence"):
            depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            records = []
            for record, tensors in rows:
                repeats = [p for p in pairs if p["scene"] == record["id"]]
                times = benchmark(args, record, repeats, index["hashes"])
                records.append(measure(args, record, tensors, settings, times, renderer, depth))
    totals, paired_times = summarize(records)
    write_record(args.output / "summary.json", {
        "scene_order": [row["scene"] for row in records], "hashes": index["hashes"], "conditions": totals,
        "paired_timing": paired_times, "depth": depth.info, "vram": meter.report(),
    })


if __name__ == "__main__":
    main()

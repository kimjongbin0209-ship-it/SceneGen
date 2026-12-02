"""Evaluate the team-trained SDXL adapters on the frozen DA2 scene pipeline."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from cache_teacher import POSITIONS
from compare_steps import gradient_error, psnr, read, rgb, view_metrics, write_tour
from probe_schedules import PAIRED_INPUTS, check_grid, masks, reference
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.geometry import camera_at
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record


SCENES = ("anime-indigo-lane", "ghibli-tea-valley", "meadow")
LABELS = {
    "teacher": "19 Euler",
    "karras12": "12 Euler",
    "euler4": "4 Euler",
    "endpoint": "4 | Endpoint",
    "consistency": "4 | PF-ODE",
    "cached-direction": "4 | Cached direction",
    "student-direction": "4 | Student-state direction",
}
STEPS = {"teacher": 19, "karras12": 12}
FOUR = tuple(POSITIONS[:-1])
CASES = {
    3: ("teacher", "karras12", "euler4", "endpoint", "consistency"),
    4: ("teacher", "karras12", "euler4", "endpoint", "cached-direction", "student-direction"),
}
REPORT_KEYS = ("anchor_sha256", "source_code_sha256", "settings_sha256", "route", "depth")


def training_records(batch, cases, updates):
    adapters = {}
    for case in cases:
        if case in {"teacher", "karras12", "euler4"}:
            continue
        folder = batch / "train" / case
        report = read(folder / "training.json")
        if report["status"] != "completed" or report["settings"]["updates"] != updates:
            raise ValueError(f"{case} training is incomplete.")
        if report["adapter_sha256"] != checksum(folder / "adapter.safetensors"):
            raise ValueError(f"{case} adapter hash differs from the training record.")
        if report["start_step"] + len(report["updates"]) != updates:
            raise ValueError(f"{case} has an incomplete optimizer log.")
        adapters[case] = report
    if "cached-direction" in adapters:
        fork_sha = checksum(batch / "train" / "endpoint" / "fork.pt")
        for case in ("cached-direction", "student-direction"):
            report = adapters[case]
            if (report["start_step"] != updates - 100
                    or report["settings"]["phase_start_sha256"] != fork_sha):
                raise ValueError(f"{case} did not start from the common endpoint optimizer state.")
    return adapters


def check_conditions(scene, captures, adapters):
    teacher_report, teacher, _ = captures["teacher"]
    for case, (report, schedule, timing) in captures.items():
        steps = STEPS.get(case, 4)
        if (timing["exit_code"] != 0 or timing["depth_backend"] != "da2"
                or timing["steps"] != steps or timing["solver"] != "euler"):
            raise ValueError(f"{scene} {case} has an unexpected run configuration.")
        if any(report[key] != teacher_report[key] for key in REPORT_KEYS):
            raise ValueError(f"{scene} {case} changed the submitted scene or depth configuration.")
        if any(schedule[key] != teacher[key] for key in PAIRED_INPUTS):
            raise ValueError(f"{scene} {case} did not use the paired sampling inputs.")
        if (schedule["effective_steps"] != steps or schedule["unet_calls"] != 2 * steps
                or schedule["anchor_unet_calls"] != 33 or schedule["total_unet_calls"] != 33 + 2 * steps
                or schedule["solver"] != "euler" or schedule["solver_orders"] != [1] * steps
                or report["synchronization"]["steps"] != steps or len(report["frames"]) != 97):
            raise ValueError(f"{scene} {case} has an unexpected U-Net or frame count.")
        if steps == 4:
            check_grid(schedule, teacher, FOUR)
            if tuple(schedule["teacher_indices"]) != FOUR:
                raise ValueError(f"{scene} {case} changed the 4-step Euler schedule.")
        if schedule.get("adapter_sha256") != adapters.get(case, {}).get("adapter_sha256"):
            raise ValueError(f"{scene} {case} did not use the recorded adapter.")


def capture_views(recipe, dirs, renderer, output, labels=LABELS, *, pictures=True):
    worlds = {case: layers(path / "world.npz") for case, path in dirs.items()}
    poses = [pose for pose in recipe["route"] if pose.get("id") in {"left", "forward", "right"}]
    poses.append(recipe["route"][-1] | {"id": "return"})
    panels, scores = [], {}
    for pose in poses:
        name = pose["id"]
        camera = camera_at(*pose["pose"], size=tuple(recipe["frame_px"]))
        views = {case: observe(renderer, *world, camera)[0] for case, world in worlds.items()}
        teacher = views["teacher"]
        valid = stable(teacher)
        scores[name] = {case: view_metrics(view, teacher, valid) for case, view in views.items()}
        if pictures:
            panels.extend((f"{name.title()} | {labels[case]}", view.rgb) for case, view in views.items())
    if pictures:
        sheet(panels, output / "matched-views.jpg", columns=len(dirs), cell=(440, 247))
    return scores


def score_scene(args, scene, data, renderer, cases, adapters):
    roots = {case: args.batch / "inference" / case for case in cases}
    roots["teacher"] = args.batch / "teacher-replay"
    dirs = {case: reference(roots[case], scene, STEPS.get(case, 4)) for case in cases}
    captures = {case: (read(path / "report.json"), read(path / "schedule.json"),
                       read(path.parent / "timing.json")) for case, path in dirs.items()}
    check_conditions(scene, captures, adapters)
    conditions, panels = measure_scene(scene, data, dirs, captures, renderer, args.output / scene, args.revision)
    print(f"Saved stage {args.phase} full-pipeline evidence for {scene}", flush=True)
    return conditions, panels


def measure_scene(scene, data, dirs, captures, renderer, output, revision, labels=LABELS, *,
                  pictures=True, paired_inputs=PAIRED_INPUTS):
    cfg = data["synchronization"]
    recipe = data["build"] | data["scenes"][scene]
    output.mkdir(parents=True, exist_ok=True)
    anchor = rgb(dirs["teacher"] / "anchor.png")
    guide, exact, distance, (_, left), outside, band = masks(anchor, cfg)
    core = distance >= cfg["context_rim_px"] + 5
    panoramas = {case: rgb(path / "panorama.png") for case, path in dirs.items()}
    teacher = panoramas["teacher"]
    views = capture_views(recipe, dirs, renderer, output, labels, pictures=pictures)
    conditions = {}
    for case, image in panoramas.items():
        if not np.array_equal(image[core], guide[core]) or not np.array_equal(
                np.load(dirs[case] / "protected-mask.npy", allow_pickle=False), exact):
            raise ValueError(f"{scene} {case} changed the protected RGB core or mask.")
        report, schedule, timing = captures[case]
        coverage = [row["alpha_after"] for row in report["frames"]]
        conditions[case] = {
            "schedule": schedule, "panorama_sha256": checksum(dirs[case] / "panorama.png"),
            "world_sha256": report["world_sha256"], "depth_scale": report["depth_scale"],
            "editable_psnr_db": psnr(image, teacher, ~exact), "outside_psnr_db": psnr(image, teacher, outside),
            "blend_gradient_mae_8bit": gradient_error(image, teacher, band),
            "mean_coverage": mean(coverage), "min_coverage": min(coverage), "coverage_by_frame": coverage,
            "wall_seconds": timing["wall_seconds"], "stages": report["memory"]["stages"],
            "device_used_peak_bytes": report["memory"]["device_used_peak_bytes"],
            "views": {pose: row[case] for pose, row in views.items()},
        }
    panels = []
    if pictures:
        panels = [(f"{recipe['title']} | {labels[case]}", image) for case, image in panoramas.items()]
        sheet(panels, output / "panoramas.jpg", columns=3, cell=(600, 257))
        center, w, rim = teacher.shape[0] // 2, anchor.shape[1], cfg["context_rim_px"]
        crops = [(f"{label} | {labels[case]}", image[center-180:center+180, edge-180:edge+180])
                 for label, edge in (("Left blend", left + rim), ("Right blend", left + w - rim))
                 for case, image in panoramas.items()]
        sheet(crops, output / "blend-details.jpg", columns=len(dirs), cell=(320, 320))
        write_tour(dirs.values(), output / "matched-tour.mp4")
    original = captures["teacher"][0]
    write_record(output / "measurements.json", {
        "scene": scene, "source_revision": revision, "device": torch.cuda.get_device_name(),
        **{key: original[key] for key in REPORT_KEYS}, "paired_inputs": paired_inputs, "conditions": conditions,
    })
    return conditions, panels


def summarize(scenes, cases, adapters):
    summary = {}
    for case in cases:
        rows = [values[case] for values in scenes.values()]
        by_scene = {scene: values[case]["views"]["return"]["depth_absrel"] for scene, values in scenes.items()}
        if any(value is None or not np.isfinite(value) for value in by_scene.values()):
            raise ValueError(f"{case} did not have any stable shared return depth.")
        record = {
            "return_depth_absrel_by_scene": by_scene, "mean_return_depth_absrel": mean(by_scene.values()),
            "worst_return_depth_absrel": max(by_scene.values()), "meets_5_percent_criterion": max(by_scene.values()) <= .05,
            "all_scenes_below_1_percent": max(by_scene.values()) < .01,
            "mean_blend_gradient_mae_8bit": mean(row["blend_gradient_mae_8bit"] for row in rows),
            "worst_route_coverage": min(row["min_coverage"] for row in rows),
            "mean_return_shared_depth": mean(row["views"]["return"]["shared_stable_depth_fraction"] for row in rows),
            "mean_panorama_cuda_seconds": mean(row["schedule"]["outpaint_cuda_elapsed_seconds"] for row in rows),
            "mean_wall_seconds": mean(row["wall_seconds"] for row in rows),
            "total_unet_calls": rows[0]["schedule"]["total_unet_calls"],
        }
        for key in ("editable_psnr_db", "outside_psnr_db"):
            record["mean_" + key] = "inf" if case == "teacher" else mean(float(row[key]) for row in rows)
        if case in adapters:
            training = adapters[case]
            record.update(training_seconds=training["seconds"], optimizer_seconds=training["optimizer_seconds"],
                          new_optimizer_updates=len(training["updates"]),
                          peak_training_vram_bytes=training["vram"]["device_used_peak_bytes"],
                          adapter_sha256=training["adapter_sha256"])
        summary[case] = record
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "batch", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=CASES, type=int)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    cases = CASES[args.phase]
    adapters = training_records(args.batch, cases, args.updates)
    data = read(args.source / "inputs" / "unified-scene.json")
    renderer = Renderer(160)
    panels, scenes = [], {}
    with MemoryBudget(BUDGET_BYTES), torch.inference_mode():
        for scene in SCENES:
            scenes[scene], overview = score_scene(args, scene, data, renderer, cases, adapters)
            panels.extend(overview)
    sheet(panels, args.output / "panorama-overview.jpg", columns=len(cases), cell=(550, 242))
    write_record(args.output / "summary.json", {
        "solver": "euler", "teacher_indices": FOUR, "source_revision": args.revision,
        "scene_order": SCENES, "case_order": cases, "conditions": summarize(scenes, cases, adapters),
    })


if __name__ == "__main__":
    main()

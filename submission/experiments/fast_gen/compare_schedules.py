"""Compare selected noise positions and an exact-grid solver pair in the full DA2 pipeline."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from compare_steps import gradient_error, psnr, read, rgb, view_metrics, write_tour
from probe_schedules import DEVELOPMENT, PAIRED_INPUTS, VALIDATION, check_grid, masks, reference
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.geometry import camera_at
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record


CASES = {
    "karras2": (2, "euler", "2 Karras"),
    "euler2": (2, "euler", "2 selected Euler"),
    "karras4": (4, "euler", "4 Karras"),
    "euler4": (4, "euler", "4 selected Euler"),
    "dpm4": (4, "dpmpp-2m", "4 same grid DPM++"),
    "karras12": (12, "euler", "12 Karras"),
    "reference": (19, "euler", "19 reference"),
}
HIGHLIGHTS = ("euler2", "euler4", "dpm4", "karras12", "reference")


def check_runs(scene, dirs, reports, schedules, timings, selection):
    reference_report, teacher = reports["reference"], schedules["reference"]
    for name, (steps, solver, _) in CASES.items():
        report, schedule, timing = reports[name], schedules[name], timings[name]
        if timing["exit_code"] != 0 or timing["depth_backend"] != "da2" or timing["steps"] != steps:
            raise ValueError(f"{scene} {name} did not complete as expected.")
        for key in ("anchor_sha256", "source_code_sha256", "settings_sha256", "route", "depth"):
            if report[key] != reference_report[key]:
                raise ValueError(f"{scene} {name} changed {key}.")
        if any(schedule[key] != teacher[key] for key in PAIRED_INPUTS):
            raise ValueError(f"{scene} {name} changed its paired sampling inputs.")
        if (report["synchronization"]["steps"] != steps or schedule["unet_calls"] != 2 * steps
                or schedule["anchor_unet_calls"] != teacher["anchor_unet_calls"]
                or len(report["frames"]) != 97):
            raise ValueError(f"{scene} {name} had an unexpected call or frame count.")
        if name in {"euler2", "euler4", "dpm4"}:
            indices = selection["selected"][str(steps)]["teacher_indices"]
            check_grid(schedule, teacher, indices)
            expected_orders = [1, 2, 2, 1] if solver == "dpmpp-2m" else [1] * steps
            if (schedule["teacher_indices"] != indices or schedule["solver"] != solver
                    or timing["solver"] != solver or schedule["solver_orders"] != expected_orders):
                raise ValueError(f"{scene} {name} used an unexpected solver or integration order.")
            if scene in selection["development"] and solver == "euler":
                probe = next(row for row in selection["probes"][str(steps)]
                             if row["scene"] == scene and row["teacher_indices"] == indices)
                if checksum(dirs[name] / "panorama.png") != probe["panorama_sha256"]:
                    raise ValueError(f"The selected panorama did not replay the {scene} probe.")
    for key in ("active_sigmas", "active_timesteps"):
        if schedules["euler4"][key] != schedules["dpm4"][key]:
            raise ValueError(f"{scene} compared solvers on unequal {key}.")


def render_views(recipe, dirs, renderer, output):
    worlds = {name: layers(path / "world.npz") for name, path in dirs.items()}
    poses = [pose for pose in recipe["route"] if pose.get("id") in {"left", "forward", "right"}]
    poses.append(recipe["route"][-1] | {"id": "return"})
    panels, scores = [], {}
    for pose in poses:
        name = pose["id"]
        camera = camera_at(*pose["pose"], size=tuple(recipe["frame_px"]))
        views = {case: observe(renderer, *world, camera)[0] for case, world in worlds.items()}
        teacher = views["reference"]
        valid = stable(teacher)
        scores[name] = {case: view_metrics(view, teacher, valid) for case, view in views.items()}
        panels.extend((f"{name.title()} | {CASES[case][2]}", view.rgb) for case, view in views.items())
    sheet(panels, output / "matched-views.jpg", columns=len(CASES), cell=(380, 214))
    return scores


def scene_report(args, scene, data, renderer, selection):
    roots = {name: args.full / name if name in {"euler2", "euler4", "dpm4"} else args.references
             for name in CASES}
    dirs = {name: reference(roots[name], scene, steps) for name, (steps, _, _) in CASES.items()}
    reports = {name: read(path / "report.json") for name, path in dirs.items()}
    schedules = {name: read(path / "schedule.json") for name, path in dirs.items()}
    timings = {name: read(path.parent / "timing.json") for name, path in dirs.items()}
    check_runs(scene, dirs, reports, schedules, timings, selection)
    cfg = data["synchronization"]
    recipe = data["build"] | data["scenes"][scene]
    output = args.output / scene
    output.mkdir(parents=True, exist_ok=True)
    anchor = rgb(dirs["reference"] / "anchor.png")
    guide, exact, distance, (_, left), outside, band = masks(anchor, cfg)
    images = {name: rgb(path / "panorama.png") for name, path in dirs.items()}
    ref = images["reference"]
    core = distance >= cfg["context_rim_px"] + 5
    views = render_views(recipe, dirs, renderer, output)
    conditions = {}
    for name, image in images.items():
        if not np.array_equal(image[core], guide[core]) or not np.array_equal(
                np.load(dirs[name] / "protected-mask.npy", allow_pickle=False), exact):
            raise ValueError(f"{scene} {name} changed the protection mask or its core RGB.")
        report, timing, schedule = reports[name], timings[name], schedules[name]
        coverage = [frame["alpha_after"] for frame in report["frames"]]
        conditions[name] = {
            "schedule": schedule, "panorama_sha256": checksum(dirs[name] / "panorama.png"),
            "world_sha256": report["world_sha256"], "depth_scale": report["depth_scale"],
            "outside_psnr_db": psnr(image, ref, outside),
            "blend_gradient_mae_8bit": gradient_error(image, ref, band),
            "mean_coverage": mean(coverage), "min_coverage": min(coverage), "coverage_by_frame": coverage,
            "wall_seconds": timing["wall_seconds"], "stages": report["memory"]["stages"],
            "device_used_peak_bytes": report["memory"]["device_used_peak_bytes"],
            "views": {pose: row[name] for pose, row in views.items()},
        }
    sheet([(CASES[name][2], image) for name, image in images.items()],
          output / "panoramas.jpg", columns=3, cell=(600, 257))
    center = ref.shape[0] // 2
    w = anchor.shape[1]
    rim = cfg["context_rim_px"]
    crops = [(f"{label} | {CASES[name][2]}", image[center-180:center+180, edge-180:edge+180])
             for label, edge in (("Left blend", left + rim), ("Right blend", left + w - rim))
             for name, image in images.items()]
    sheet(crops, output / "blend-details.jpg", columns=len(CASES), cell=(320, 320))
    write_tour((dirs[name] for name in HIGHLIGHTS), output / "matched-tour.mp4")
    original = reports["reference"]
    write_record(output / "measurements.json", {
        "scene": scene, "source_revision": args.revision, "source_code_sha256": original["source_code_sha256"],
        "settings_sha256": original["settings_sha256"], "anchor_sha256": original["anchor_sha256"],
        "device": torch.cuda.get_device_name(), "depth": original["depth"], "route": original["route"],
        "paired_inputs": PAIRED_INPUTS, "same_grid_solver_comparison": True, "conditions": conditions,
    })
    print(f"Saved {scene} full-pipeline evidence", flush=True)
    return conditions, [(f"{recipe['title']} | {CASES[name][2]}", images[name]) for name in HIGHLIGHTS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "references", "full", "selection", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    selection = read(args.selection)
    data = read(args.source / "inputs" / "unified-scene.json")
    renderer = Renderer(160)
    panels, scenes = [], {}
    with MemoryBudget(BUDGET_BYTES), torch.inference_mode():
        for scene in (*DEVELOPMENT, VALIDATION):
            scenes[scene], overview = scene_report(args, scene, data, renderer, selection)
            panels.extend(overview)
    summary = {}
    for name in CASES:
        rows = [conditions[name] for conditions in scenes.values()]
        by_scene = {scene: conditions[name]["views"]["return"]["depth_absrel"] for scene, conditions in scenes.items()}
        summary[name] = {
            "return_depth_absrel_by_scene": by_scene, "mean_return_depth_absrel": mean(by_scene.values()),
            "worst_return_depth_absrel": max(by_scene.values()),
            "all_scenes_within_5_percent": max(by_scene.values()) <= .05,
            "all_scenes_below_1_percent": max(by_scene.values()) < .01,
            "mean_outside_psnr_db": mean(float(row["outside_psnr_db"]) for row in rows) if name != "reference" else "inf",
            "mean_blend_gradient_mae_8bit": mean(row["blend_gradient_mae_8bit"] for row in rows),
            "mean_panorama_cuda_seconds": mean(row["schedule"]["outpaint_cuda_elapsed_seconds"] for row in rows),
            "mean_wall_seconds": mean(row["wall_seconds"] for row in rows),
        }
    sheet(panels, args.output / "panorama-overview.jpg", columns=len(HIGHLIGHTS), cell=(605, 259))
    write_record(args.output / "summary.json", {"selection": selection["selected"], "conditions": summary})


if __name__ == "__main__":
    main()

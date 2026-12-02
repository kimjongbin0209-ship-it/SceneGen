"""Measure the DA2 fixed-Karras step sweep against its replayed 19-step reference."""

import argparse
from pathlib import Path
import subprocess

import diffusers
import numpy as np
import torch

from compare import CHECKS, psnr, read, rgb
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.geometry import camera_at
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record
from synchronized_scene import panorama_input


STEPS = (2, 4, 8, 12, 19)
REFERENCE = 19


def check_conditions(scene, recipe, reports, schedules, timings):
    for step in STEPS:
        report, schedule, timing = reports[step], schedules[step], timings[step]
        if timing["exit_code"] != 0 or timing["depth_backend"] != "da2" or timing["steps"] != step:
            raise ValueError(f"{scene} at {step} did not complete with DA2.")
        for key in ("anchor_sha256", "source_code_sha256", "settings_sha256", "route", "depth"):
            if report[key] != reports[REFERENCE][key]:
                raise ValueError(f"{scene} at {step} changed {key}.")
        changed = [key for key in CHECKS if schedule[key] != schedules[REFERENCE][key]]
        if changed:
            raise ValueError(f"{scene} at {step} changed its paired inputs: {changed}.")
        sigmas, timesteps = schedule["active_sigmas"], schedule["active_timesteps"]
        if (len(sigmas) != step + 1 or len(timesteps) != step or sigmas[-1] != 0
                or not np.all(np.diff(sigmas) < 0)):
            raise ValueError(f"{scene} at {step} has an invalid schedule: {sigmas}.")
        if (report["synchronization"]["steps"] != step or schedule["unet_calls"] != 2 * step
                or schedule["anchor_unet_calls"] != recipe["steps"]
                or schedule["total_unet_calls"] != recipe["steps"] + 2 * step
                or len(report["frames"]) != len(report["route"])):
            raise ValueError(f"{scene} at {step} has an unexpected call or frame count.")


def gradient_error(candidate, reference, band):
    diff = candidate.astype("f4") - reference.astype("f4")
    horizontal = np.abs(np.diff(diff, axis=1))[band[:, 1:] | band[:, :-1]]
    vertical = np.abs(np.diff(diff, axis=0))[band[1:, :] | band[:-1, :]]
    return float((horizontal.sum(dtype="f8") + vertical.sum(dtype="f8")) /
                 (horizontal.size + vertical.size))


def view_metrics(view, reference, valid_reference_depth):
    common = reference.supported & view.supported
    common_depth = valid_reference_depth & stable(view)
    depth_error = abs(view.depth[common_depth] / reference.depth[common_depth] - 1)
    return {
        "rgb_psnr_db": psnr(view.rgb, reference.rgb, common),
        "depth_absrel": float(depth_error.mean()) if depth_error.size else None,
        "shared_rgb_fraction": float(common.mean()),
        "shared_stable_depth_fraction": float(common_depth.mean()),
        "coverage": float(view.supported.mean()),
    }


def compare_panoramas(directories, cfg, output):
    panoramas = {step: rgb(directory / "panorama.png") for step, directory in directories.items()}
    reference = panoramas[REFERENCE]
    height, width = reference.shape[:2]
    anchor = rgb(directories[REFERENCE] / "anchor.png")
    h, w = anchor.shape[:2]
    rim = cfg["context_rim_px"]
    guide, exact, distance, (top, left) = panorama_input(anchor, width, height, rim)
    outside = np.ones((height, width), bool)
    outside[top:top + h, left:left + w] = False
    core = distance >= rim + 5
    blend_band = (distance > rim - 18) & (distance < rim + 5)
    panels, crops, scores = [], [], {}
    for step, image in panoramas.items():
        saved = np.load(directories[step] / "protected-mask.npy", allow_pickle=False)
        if not np.array_equal(saved, exact) or not np.array_equal(image[core], guide[core]):
            raise ValueError(f"The panorama at {step} changed the protected anchor.")
        panels.append((f"{step} shared steps", image))
        scores[step] = {
            "outside_anchor_psnr_db": psnr(image, reference, outside),
            "editable_canvas_psnr_db": psnr(image, reference, ~exact),
            "blend_band_rgb_gradient_mae_8bit": gradient_error(image, reference, blend_band),
            "protected_core_exact": True,
        }
    cy = height // 2
    for label, edge in (("Left blend", left + rim), ("Right blend", left + w - rim)):
        crops.extend((f"{label} | {step}", image[cy - 180:cy + 180, edge - 180:edge + 180])
                     for step, image in panoramas.items())
    sheet(panels, output / "panoramas.jpg", columns=1, cell=(880, 377))
    return scores, crops, {"outside_anchor_pixels": int(outside.sum()), "blend_band_pixels": int(blend_band.sum())}


def compare_renders(renderer, recipe, directories, output, crops):
    worlds = {step: layers(directory / "world.npz") for step, directory in directories.items()}
    poses = [row for row in recipe["route"] if row.get("id") in {"left", "forward", "right"}]
    poses.append(recipe["route"][-1] | {"id": "return"})
    panels, scores = [], {}
    for pose in poses:
        name = pose["id"]
        camera = camera_at(*pose["pose"], size=tuple(recipe["frame_px"]))
        views = {step: observe(renderer, *world, camera)[0] for step, world in worlds.items()}
        reference = views[REFERENCE]
        valid_reference_depth = stable(reference)
        conditions = {}
        for step, view in views.items():
            conditions[step] = view_metrics(view, reference, valid_reference_depth)
            panels.append((f"{name.title()} | {step}", view.rgb))
            if name in ("left", "right"):
                view_slice = slice(0, 440) if name == "left" else slice(camera.width - 440, camera.width)
                crops.append((f"{name.title()} turn | {step}", view.rgb[35:475, view_slice]))
        scores[name] = {"pose": pose["pose"], "conditions": conditions}
    sheet(panels, output / "matched-views.jpg", columns=len(STEPS), cell=(480, 270))
    sheet(crops, output / "blend-and-turn-details.jpg", columns=len(STEPS), cell=(320, 320))
    return scores


def write_tour(directories, output):
    directories = tuple(directories)
    count = len(directories)
    width = 1920 // count // 2 * 2
    inputs = [arg for directory in directories for arg in ("-i", str(directory / "tour.mp4"))]
    filters = [f"[{i}:v]scale={width}:-2[v{i}]" for i in range(count)]
    filters.append("".join(f"[v{i}]" for i in range(count)) + f"hstack=inputs={count}")
    subprocess.run([
        "ffmpeg", "-hide_banner", "-v", "error", "-y", "-filter_complex_threads", "2", *inputs,
        "-filter_complex", ";".join(filters), "-an", "-c:v", "libx264", "-threads", "4",
        "-preset", "fast", "-crf", "23", "-movflags", "+faststart", str(output),
    ], check=True)


def scene_report(args, scene, data, renderer):
    roots = {step: args.runs / scene / str(step) for step in STEPS}
    directories = {step: root / scene for step, root in roots.items()}
    reports = {step: read(path / "report.json") for step, path in directories.items()}
    schedules = {step: read(path / "schedule.json") for step, path in directories.items()}
    timings = {step: read(path / "timing.json") for step, path in roots.items()}
    recipe = data["build"] | data["scenes"][scene]
    check_conditions(scene, recipe, reports, schedules, timings)
    output = args.output / scene
    output.mkdir(parents=True, exist_ok=True)
    panoramas, crops, masks = compare_panoramas(directories, data["synchronization"], output)
    views = compare_renders(renderer, recipe, directories, output, crops)
    conditions = {}
    for step, report in reports.items():
        coverage = [frame["alpha_after"] for frame in report["frames"]]
        conditions[step] = {
            "schedule": schedules[step], "panorama": panoramas[step],
            "panorama_sha256": checksum(directories[step] / "panorama.png"),
            "world_sha256": report["world_sha256"], "depth_scale": report["depth_scale"],
            "route_coverage_mean": float(np.mean(coverage)), "route_coverage_min": min(coverage),
            "route_coverage_by_frame": coverage, "wall_seconds": timings[step]["wall_seconds"],
            "device_used_peak_bytes": report["memory"]["device_used_peak_bytes"],
            "stages": report["memory"]["stages"],
        }
    reference = reports[REFERENCE]
    write_record(output / "measurements.json", {
        "scene": scene, "reference_step": REFERENCE, "schedule": "fixed-start Euler Karras",
        "source_revision": args.revision, "source_code_sha256": reference["source_code_sha256"],
        "settings_sha256": reference["settings_sha256"], "anchor_sha256": reference["anchor_sha256"],
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "diffusers": diffusers.__version__, "gsplat": renderer.version, "depth": reference["depth"],
        "matched_inputs": list(CHECKS), "route": reference["route"],
        "masks": masks, "conditions": conditions, "views": views,
    })
    write_tour(directories.values(), output / "matched-tour.mp4")
    print(f"Saved {scene} at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scene", action="append", required=True)
    args = parser.parse_args()
    data = read(args.source / "inputs" / "unified-scene.json")
    renderer = Renderer(160)
    with MemoryBudget(BUDGET_BYTES), torch.inference_mode():
        for scene in args.scene:
            scene_report(args, scene, data, renderer)
    overview = [
        (f"{data['scenes'][scene]['title']} | {step}", rgb(args.runs / scene / str(step) / scene / "panorama.png"))
        for scene in args.scene for step in (2, 4, REFERENCE)
    ]
    sheet(overview, args.output / "panorama-overview.jpg", columns=3, cell=(610, 262))


if __name__ == "__main__":
    main()

"""Check paired wider-motion builds and write comparison metrics, stills and tours."""

import argparse
from pathlib import Path
import re
import subprocess

import numpy as np
import torch

from compare import psnr, read, rgb
from compare_steps import gradient_error, view_metrics, write_tour
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.geometry import camera_at, panorama_camera
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record
from replay_wider_motion import CANVASES, CASES, LCM_CASE
from synchronized_scene import panorama_input

LABELS = {"native": "Native 30", "karras6": "Karras 6", "masked6": "Transferred masked Euler 6",
          "distilled6": "30-to-6 distilled", LCM_CASE: "LCM-LoRA 6"}
TOUR_FRAMES = {"wide": 361, "forward": 313}
MEDIA_NAMES = {"ghibli-tea-valley": "tea", "anime-indigo-lane": "indigo", "meadow": "pasture"}


def measure_panorama(builds, settings, data, output):
    images = {k: rgb(directory / "panorama.png") for k, directory in builds.items()}
    reference = images["native"]
    anchor = rgb(builds["native"] / "anchor.png")
    h, w = reference.shape[:2]
    rim = settings["context_rim_px"]
    camera = panorama_camera((0, 0, 0), {
        "size_px": settings["size_px"], "reference_size_px": data["build"]["size_px"],
        "projection": settings["projection"],
    })
    guide, exact, distance, _ = panorama_input(anchor, w, h, rim, camera.intrinsic[0, 0])
    core = distance >= rim + 5
    band = (distance > rim - 18) & (distance < rim + 5)
    views, details, scores = [], [], {}
    for case, image in images.items():
        if not np.array_equal(image[core], guide[core]):
            raise ValueError(f"{case} changed the protected core.")
        if case != "native" and not np.array_equal(np.load(builds[case] / "protected-mask.npy"), exact):
            raise ValueError(f"{case} changed the protected mask.")
        scores[case] = {
            "editable_psnr_db": psnr(image, reference, ~exact),
            "blend_band_gradient_mae_8bit": gradient_error(image, reference, band),
            "protected_core_equal": True, "panorama_sha256": checksum(builds[case] / "panorama.png"),
        }
        views.append((LABELS[case], image))
    edges = np.flatnonzero(exact[h // 2])
    for name, x in (("Left blend", edges[0]), ("Right blend", edges[-1])):
        details.extend((f"{name} | {LABELS[k]}", image[h//2-180:h//2+180, x-180:x+180])
                       for k, image in images.items())
    sheet(views, output / "panoramas.jpg", cell=(800, 400), columns=1)
    sheet(details, output / "blend-details.jpg", cell=(360, 360), columns=len(builds))
    return scores, {"editable_pixels": int((~exact).sum()), "blend_band_pixels": int(band.sum())}


def measure_poses(renderer, root, wide, forward, output, cases=CASES):
    turns = [pose for pose in wide if abs(pose[2]) == 35]
    names = ("Front", "Left turn", "Right turn", "End of forward tour")
    poses = dict(zip(names, ((0, 0, 0), *turns, forward[-1]), strict=True))
    worlds = {k: layers(root / k / "fill" / "world.npz") for k in cases}
    panels, scores = [], {}
    for name, pose in poses.items():
        camera = camera_at(*pose, size=(960, 540))
        views = {k: observe(renderer, *world, camera)[0] for k, world in worlds.items()}
        reference = views["native"]
        valid_depth = stable(reference)
        scores[name] = {"pose": pose, "conditions": {
            k: view_metrics(view, reference, valid_depth) for k, view in views.items()
        }}
        panels.extend((f"{name} | {LABELS[k]}", view.rgb) for k, view in views.items())
    sheet(panels, output / "matched-views.jpg", cell=(480, 270), columns=len(cases))
    return scores


def published_comparison(scene, run, media):
    """Compare the regenerated native video with the final panel of the published montage."""
    scores = {}
    for name in TOUR_FRAMES:
        published = media / f"{name}-compare-{MEDIA_NAMES[scene]}.mp4"
        current = run / "native" / name / "tour.mp4"
        filters = ("[0:v]crop=640:328:iw-640:32,setpts=PTS-STARTPTS[p];"
                   "[1:v]scale=640:360,crop=640:328:0:32,setpts=PTS-STARTPTS[r];[p][r]ssim=shortest=1")
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-filter_complex_threads", "2", "-i", str(published),
             "-i", str(current), "-filter_complex", filters, "-an", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        match = re.search(r"SSIM .*?All:([0-9.]+)", result.stderr)
        if match is None:
            raise ValueError(f"No SSIM score for {published.name}.")
        scores[name] = {"published": published.name, "published_sha256": checksum(published),
                        "right_panel_ssim": float(match[1])}
    return scores


def check_scene(args, scene, renderer, data, routes):
    root = args.runs / scene
    output = args.output / scene
    output.mkdir(parents=True, exist_ok=True)
    cases = (*CASES, LCM_CASE) if args.lcm_training else CASES
    replays = {k: read(root / k / "replay.json") for k in cases}
    builds = {k: (root / k / row["build_report"]).parent for k, row in replays.items()}
    builds_report = {k: read(path / "report.json") for k, path in builds.items()}
    reference = builds_report["native"]
    anchors = ("anchor_sha256", "settings_sha256", "source_code_sha256", "canvas_settings", "depth", "route")
    for case, build in builds_report.items():
        if any(build[field] != reference[field] for field in anchors):
            raise ValueError(f"{scene}/{case} changed a paired generation input.")
        if (build["synchronization"]["steps"] != (30 if case == "native" else 6)
                or build["synchronization"]["tiles"] != [3, 1]):
            raise ValueError(f"{scene}/{case} used an unexpected panorama budget.")

    schedules = {k: read(builds[k] / "schedule.json") for k in cases if k != "native"}
    paired = ("seed", "guide_sha256", "initial_noise_sha256", "protected_mask_sha256", "outside_distance_sha256",
              "tiles_per_update", "first_crop_unet_inputs_sha256", "start_sigma")
    untrained = schedules["karras6"]
    for case, schedule in schedules.items():
        values = schedule
        if case == LCM_CASE:
            values = schedule | {"first_crop_unet_inputs_sha256": schedule["first_crop_cfg_pair_sha256"]}
        if any(values[key] != untrained[key] for key in paired):
            raise ValueError(f"{scene}/{case} changed an input of the paired six-step runs.")
    if args.lcm_training:
        training = read(args.lcm_training)
        lcm = schedules[LCM_CASE]
        config = training["config"]
        if (lcm["adapter_sha256"] != training["adapter_sha256"]
                or lcm["active_timesteps"] != config["timesteps"]
                or lcm["active_sigmas"] != config["sigmas"] + [0.]
                or lcm["renoise_bank"] != config["renoise_bank"] or len(set(lcm["renoise_sha256"])) != 5
                or lcm["condition_samples"] != 18 or not lcm["protected_latent_equal"]):
            raise ValueError(f"{scene} did not replay the trained LCM grid, weights and protected latent.")
    if any(schedules["distilled6"][key] != untrained[key] for key in ("active_sigmas", "active_timesteps")):
        raise ValueError(f"{scene} changed the matched Karras schedule for the new adapter.")
    panorama, masks = measure_panorama(builds, reference["canvas_settings"], data, output)

    fills = {k: read(root / k / "fill" / "report.json") for k in cases}
    tours = {name: {k: read(root / k / name / "forward-tour.json") for k in cases} for name in TOUR_FRAMES}
    conditions = {}
    for case, run in replays.items():
        build, fill = builds_report[case], fills[case]
        schedule = schedules.get(case)
        anchor_calls = data["build"]["steps"]
        pano_calls = build["synchronization"]["steps"] * 3
        if schedule and (schedule["unet_calls"] != pano_calls or schedule["anchor_unet_calls"] != anchor_calls):
            raise ValueError(f"{scene}/{case} did not run the expected U-Net calls.")
        expected_poses = [r["pose"] for r in fills["native"]["poses"]]
        if (fill["source_world_sha256"] != build["world_sha256"] or fill["primary_gaussians"] != build["gaussians"]
                or [row["pose"] for row in fill["poses"]] != expected_poses
                or any(fill[key] != fills["native"][key] for key in ("seed", "strength", "lift"))):
            raise ValueError(f"{scene}/{case} changed the fill protocol.")
        peak = max(result["memory"]["device_used_peak_bytes"]
                   for result in (build, fill, *(group[case] for group in tours.values())))
        if peak > BUDGET_BYTES:
            raise ValueError(f"{scene}/{case} exceeded the 20 GB budget.")
        coverage = {}
        for name, frames in TOUR_FRAMES.items():
            tour = tours[name][case]
            if (tour["world_sha256"] != fill["world_sha256"] or tour["frame_count"] != frames or tour["fps"] != 24
                    or tour["route"] != tours[name]["native"]["route"]
                    or tour["route_config_sha256"] != tours[name]["native"]["route_config_sha256"]):
                raise ValueError(f"{scene}/{case} exported a mismatched {name} tour.")
            coverage[name] = {k: tour[k] for k in ("mean_support", "min_support", "frame_count", "route_config_sha256")}
            coverage[name]["video_sha256"] = checksum(root / case / name / "tour.mp4")
        envelope = read(root / case / "envelope" / "envelope.json")["worlds"][scene]
        if envelope["world_sha256"] != fill["world_sha256"]:
            raise ValueError(f"{scene}/{case} used a different world to measure the motion envelope.")
        conditions[case] = {
            "build_sha256": build["world_sha256"], "filled_world_sha256": fill["world_sha256"],
            "panorama": panorama[case], "wide_canvas_schedule": schedule,
            "anchor_unet_calls": anchor_calls, "panorama_unet_calls": pano_calls, "fill_unet_calls": fill["unet_calls"],
            "total_unet_calls": anchor_calls + pano_calls + fill["unet_calls"],
            "filled_poses": sum(not p.get("skipped", False) for p in fill["poses"]),
            "fill_records": fill["poses"], "peak_device_bytes": peak,
            "seconds": run["seconds"] | {
                "synchronized_panorama": build["memory"]["stages"]["synchronized_panorama"]["seconds"],
                "world_generation_and_fill": run["seconds"]["generation"] + run["seconds"]["fill"],
            },
            "coverage": coverage, "motion_envelope": envelope["axes"],
        }
    for name in TOUR_FRAMES:
        write_tour((root / case / name for case in cases), output / f"{name}-comparison.mp4")
    published = published_comparison(scene, root, args.published_media) if args.published_media else None
    return {
        "scene": scene, "canvas": replays["native"]["canvas"], "canvas_settings": reference["canvas_settings"],
        "anchor_sha256": reference["anchor_sha256"], "config_sha256": reference["settings_sha256"],
        "source_code_sha256": reference["source_code_sha256"], "depth": reference["depth"],
        "paired_six_step_inputs": paired, "masks": masks, "conditions": conditions,
        "published_montage": published,
        "views": measure_poses(renderer, root, routes["wide"][scene], routes["forward"][scene], output, cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--published-media", type=Path, help="Optional original wider-motion comparison videos.")
    parser.add_argument("--lcm-training", type=Path, help="Include the paired LCM runs using this training report.")
    parser.add_argument("--scene", choices=tuple(CANVASES), action="append")
    args = parser.parse_args()
    data = read(args.source / "inputs" / "unified-scene.json")
    routes = {name: read(args.source / "inputs" / f"{name}-tour.json")["paths"] for name in TOUR_FRAMES}
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    results = {}
    with torch.inference_mode(), meter:
        for name in args.scene or CANVASES:
            with meter.measure(name):
                results[name] = check_scene(args, name, renderer, data, routes)
            print(f"Verified {name} wide and forward routes", flush=True)
    write_record(args.output / "summary.json", {
        "revision": args.revision, "reference": "native", "cases": (*CASES, LCM_CASE) if args.lcm_training else CASES,
        "memory": meter.report(), "scenes": results,
    })


if __name__ == "__main__":
    main()

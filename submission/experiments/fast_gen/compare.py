"""Compare camera rotations and new panorama pixels against the released 25-step worlds."""

import argparse
import json
from pathlib import Path
import subprocess

import diffusers
import numpy as np
from PIL import Image
import torch

from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.geometry import camera_at, surface
from reconstruction.masks import hole_mask, outline
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record
from reconstruction.seams import side_strips, strip_pairs
from synchronized_scene import panorama_input


STEPS = (19, 25, 40)
CHECKS = ("seed", "strength", "guidance", "tile_px", "guide_sha256", "protected_mask_sha256",
          "initial_noise_sha256", "first_crop_unet_inputs_sha256", "start_sigma", "start_timestep",
          "last_denoise_sigma", "terminal_sigma")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def psnr(candidate, reference, mask):
    if not mask.any():
        return None
    mse = np.square(candidate[mask].astype("f4") - reference[mask]).mean()
    return float(10 * np.log10(255 ** 2 / mse)) if mse else "inf"


def panorama_evidence(directories, recipe, settings, output):
    panoramas = [rgb(directory / "panorama.png") for directory in directories]
    shape = panoramas[1].shape[:2]
    anchor = rgb(directories[1] / "anchor.png")
    h, w = anchor.shape[:2]
    y, x = (shape[0] - h) // 2, (shape[1] - w) // 2
    missing = np.ones(shape, bool)
    missing[y:y+h, x:x+w] = False
    protection = np.load(directories[0] / "protected-mask.npy")
    if not np.array_equal(protection, np.load(directories[2] / "protected-mask.npy")):
        raise ValueError("The release outpainting masks differ.")
    rim = settings["context_rim_px"]
    _, exact, distance, _ = panorama_input(anchor, shape[1], shape[0], rim)
    if not np.array_equal(protection, exact):
        raise ValueError("The sampled mask differs from the release mask.")
    protected_core = distance >= rim + 5
    shown = np.full(panoramas[1].shape, (29, 42, 45), dtype="u1")
    shown[~missing] = anchor.reshape(-1, 3)
    sheet([("Initial anchor footprint", shown)] +
          [(f"{n} shared steps" + (" | release" if n == 25 else ""), color)
           for n, color in zip(STEPS, panoramas, strict=True)],
          output / "panorama.jpg", columns=2, cell=(710, 304))
    return {
        "anchor_px": list(recipe["size_px"]), "canvas_px": [shape[1], shape[0]],
        "outside_anchor_pixels": int(missing.sum()),
        "psnr_to_release_outside_anchor_db": {n: psnr(color, panoramas[1], missing)
                                             for n, color in zip(STEPS, panoramas, strict=True)},
        "psnr_to_release_editable_canvas_db": {n: psnr(color, panoramas[1], ~protection)
                                              for n, color in zip(STEPS, panoramas, strict=True)},
        "protected_core_matches_release": {n: np.array_equal(color[protected_core], panoramas[1][protected_core])
                                           for n, color in zip(STEPS, panoramas, strict=True)},
    }


def seam_pairs(renderer, old, camera):
    primary, background = old
    anchor = primary.take(primary.sources == 1)
    empty = anchor.take(slice(0, 0))
    before, _ = observe(renderer, primary, background, camera)
    core, _ = observe(renderer, anchor, empty, camera)
    front, _ = observe(renderer, primary, empty, camera)
    return strip_pairs(before, side_strips(outline(core)[0], outline(front)[0], 20))


def seam_scores(pairs, views):
    if pairs is None:
        return None
    a, b = pairs
    keep = np.logical_and.reduce([view.supported.ravel()[a] & view.supported.ravel()[b] for view in views])
    a, b = a[keep], b[keep]
    if len(a) < 30:
        return None
    scores = {}
    for steps, view in zip(STEPS, views, strict=True):
        color = view.rgb.reshape(-1, 3).astype("f4")
        scores[steps] = float(abs(color[a] - color[b]).mean())
    return {"samples": len(a), "rgb_jump_8bit": scores}


def render_evidence(renderer, estimator, recipe, directories, old, output):
    anchor_rgb = rgb(directories[1] / "anchor.png")
    z, _ = estimator.estimate(anchor_rgb)
    z = z.clip(.38, 106.)
    anchor_camera = camera_at(0, 0, 0, size=tuple(recipe["size_px"]))
    anchor = surface(anchor_camera, anchor_rgb, z, np.isfinite(z), 1)
    empty = anchor.take(slice(0, 0))
    worlds = [layers(directory / "world.npz") for directory in directories]
    panels, details, metrics = [], [], {}
    poses = [row for row in recipe["route"] if row.get("id") in {"left", "right", "back"}]
    for entry in poses + [recipe["route"][-1] | {"id": "return"}]:
        name = entry["id"]
        camera = camera_at(*entry["pose"], size=tuple(recipe["frame_px"]))
        initial, _ = observe(renderer, anchor, empty, camera)
        views = [observe(renderer, *world, camera)[0] for world in worlds]
        reference = views[1]
        common = np.logical_and.reduce([view.supported for view in views])
        common_depth = np.logical_and.reduce([stable(view) for view in views])
        gaps = hole_mask(initial.alpha)
        row = {"pose": entry["pose"], "anchor_gap_pixels": int(gaps.sum()),
               "shared_stable_depth_pixels": int(common_depth.sum()), "conditions": {}}
        for steps, view in zip(STEPS, views, strict=True):
            label = f"{name.title()} | {steps}" + (" release" if steps == 25 else " steps")
            panels.append((label, view.rgb))
            row["conditions"][steps] = {
                "coverage": float(view.supported.mean()),
                "rgb_psnr_to_release_db": psnr(view.rgb, reference.rgb, common),
                "new_pixel_psnr_to_release_db": psnr(view.rgb, reference.rgb, common & gaps),
                "depth_absrel_to_release": float(np.mean(abs(view.depth[common_depth] /
                                                           reference.depth[common_depth] - 1))),
            }
        if name in ("left", "right"):
            width = camera.width
            xs = slice(0, 440) if name == "left" else slice(width - 440, width)
            section = np.s_[35:475, xs]
            details.append((f"{name.title()} | anchor only", initial.rgb[section]))
            details.extend((f"{name.title()} | {n}" + (" release" if n == 25 else " steps"), view.rgb[section])
                           for n, view in zip(STEPS, views, strict=True))
        if name != "return":
            row["reference_join_probes"] = seam_scores(seam_pairs(renderer, old, camera), views)
        metrics[name] = row
    sheet(panels, output / "matched-views.jpg", columns=3, cell=(500, 281))
    sheet(details, output / "rotation-details.jpg", columns=4, cell=(340, 340))
    return metrics


def scene_report(args, scene, data, renderer, estimator):
    output = args.output / scene
    output.mkdir(parents=True, exist_ok=True)
    roots = {n: args.runs / scene / str(n) for n in (19, 40)}
    directories = [roots[19] / scene, args.reference / scene, roots[40] / scene]
    results = [read(directory / "report.json") for directory in directories]
    schedules = {n: read(roots[n] / scene / "schedule.json") for n in roots}
    for key in ("anchor_sha256", "source_code_sha256", "settings_sha256", "route"):
        if any(report[key] != results[1][key] for report in results):
            raise ValueError(f"{scene} disagrees with the release on {key}.")
    equal = {key: schedules[19][key] == schedules[40][key] for key in CHECKS}
    if not all(equal.values()):
        raise ValueError(f"The 19-step and 40-step panorama inputs do not match: {equal}")
    release = read(args.source / "evidence" / "unified" / (scene + ".json"))
    if checksum(directories[1] / "world.npz") != release["world_sha256"]:
        raise ValueError(f"The stored 25-step {scene} world is not the released world.")
    old = layers(args.source / "comparison" / "baselines" / scene / "world.npz")
    panoramas = panorama_evidence(directories, data["build"], data["synchronization"], output)
    if not all(panoramas["protected_core_matches_release"].values()):
        raise ValueError(f"The protected anchor differs from the release for {scene}.")
    replay = render_evidence(renderer, estimator, data["build"], directories, old, output)
    conditions = {}
    for steps, report, directory in zip(STEPS, results, directories, strict=True):
        frames = [row["alpha_after"] for row in report["frames"]]
        conditions[steps] = {
            "schedule": schedules.get(steps), "synchronization": report["synchronization"],
            "world_sha256": report["world_sha256"], "route_coverage_mean": float(np.mean(frames)),
            "route_coverage_min": float(np.min(frames)), "route_coverage_by_frame": frames,
            "depth_scale": report["depth_scale"], "stage_times": report["memory"]["stages"],
            "wall_seconds": read(roots[steps] / "timing.json")["wall_seconds"] if steps in roots else None,
        }
    write_record(output / "measurements.json", {
        "scene": scene, "source_revision": args.revision, "source_code_sha256": results[1]["source_code_sha256"],
        "settings_sha256": results[1]["settings_sha256"], "anchor_sha256": results[1]["anchor_sha256"],
        "stored_25_step_world_sha256": release["world_sha256"],
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "diffusers": diffusers.__version__, "gsplat": renderer.version, "depth": estimator.info,
        "matched_schedule_inputs": equal, "panorama": panoramas, "conditions": conditions, "replay": replay,
    })
    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y"]
    for directory in directories:
        cmd.extend(["-i", str(directory / "tour.mp4")])
    subprocess.run([*cmd, "-filter_complex",
                    "[0:v]scale=560:-2[a];[1:v]scale=560:-2[b];[2:v]scale=560:-2[c];[a][b][c]hstack=inputs=3",
                    "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "23",
                    "-movflags", "+faststart", str(output / "matched-tour.mp4")], check=True)
    print(f"Saved {scene} to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "source", "reference", "depth", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scene", action="append", required=True)
    args = parser.parse_args()
    data = read(args.source / "inputs" / "unified-scene.json")
    renderer = Renderer(160)
    with MemoryBudget(BUDGET_BYTES), torch.inference_mode():
        estimator = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
        for scene in args.scene:
            scene_report(args, scene, data, renderer, estimator)


if __name__ == "__main__":
    main()

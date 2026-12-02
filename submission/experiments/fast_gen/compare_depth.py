"""Compare the original lift with a camera-conditioned DA3 depth-only lift."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from reconstruction.rendering import sheet
from reconstruction.scene_io import checksum, write_record


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scene_report(scene, da2, da3, output, ffmpeg):
    roots = [root / scene / "19" for root in (da2, da3)]
    directories = [root / scene for root in roots]
    reports = [read(directory / "report.json") for directory in directories]
    timing = [read(root / "timing.json") for root in roots]
    if any(row["exit_code"] != 0 or row["steps"] != 19 for row in timing):
        raise ValueError(f"{scene} requires two completed 19-step runs.")
    if any(reports[0][key] != reports[1][key]
           for key in ("settings_sha256", "source_code_sha256", "anchor_sha256", "route")):
        raise ValueError(f"{scene} changed the original inputs or route.")
    panorama = checksum(directories[0] / "panorama.png")
    if panorama != checksum(directories[1] / "panorama.png"):
        raise ValueError(f"{scene} must project the identical panorama with both depth backends.")
    for directory in directories:
        schedule = read(directory / "schedule.json")
        if schedule["effective_steps"] != 19 or schedule["unet_calls"] != 38:
            raise ValueError(f"{scene} did not use the fixed 19-step panorama schedule.")
    depth_info = reports[1]["depth"]
    if depth_info["infer_gs"] or len(depth_info["camera_inputs"]) != 2 or not all(
        row["camera_encoder_verified"] for row in depth_info["camera_inputs"].values()
    ):
        raise ValueError(f"{scene} has no verified K for both DA3 depth calls.")

    comparisons = []
    for view in ("left", "forward", "right", "back"):
        for directory, model in zip(directories, ("DA2", "DA3 + K"), strict=True):
            with Image.open(directory / (view + ".jpg")) as image:
                comparisons.append((f"{view.title()} | {model}", np.array(image.convert("RGB"))))
    output.mkdir(parents=True, exist_ok=True)
    sheet(comparisons, output / "matched-views.jpg", columns=2, cell=(700, 394))
    scores = {}
    for model, report, elapsed in zip(("da2", "da3"), reports, timing, strict=True):
        frames = np.asarray([row["alpha_after"] for row in report["frames"]])
        scores[model] = {
            "world_sha256": report["world_sha256"],
            "depth": report["depth"],
            "mean_route_coverage": float(frames.mean()),
            "minimum_route_coverage": float(frames.min()),
            "route_count": len(frames),
            "depth_scale": report["depth_scale"],
            "gaussians": report["gaussians"],
            "wall_seconds": elapsed["wall_seconds"],
            "stages": report["memory"]["stages"],
        }
    write_record(output / "measurements.json", {
        "scene": scene, "steps": 19, "panorama_unet_calls": 38,
        "common_panorama_sha256": panorama, "conditions": scores, "route": reports[0]["route"],
    })
    inputs = [arg for directory in directories for arg in ("-i", str(directory / "tour.mp4"))]
    subprocess.run([
        str(ffmpeg), "-hide_banner", "-v", "error", "-y", *inputs, "-filter_complex",
        "[0:v]scale=720:-2[a];[1:v]scale=720:-2[b];[a][b]hstack",
        "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "23",
        "-movflags", "+faststart", str(output / "matched-tour.mp4"),
    ], check=True)
    print(f"Saved {scene}: the panorama is byte-identical before the depth swap.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("da2", "da3", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--scene", required=True, action="append")
    args = parser.parse_args()
    for name in args.scene:
        scene_report(name, args.da2, args.da3, args.output / name, args.ffmpeg)


if __name__ == "__main__":
    main()

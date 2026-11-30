"""Render a forward camera move through a saved Gaussian scene on CUDA."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import PchipInterpolator
import torch

from complete_multiview import observe
from meadow_shared_depth import sheet
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.town_geometry import camera_at
from village_refine import layers


def render(renderer, world, path, fps, size, output):
    width, height = size
    command = [
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "tour.mp4"),
    ]
    inspections = dict(zip(np.linspace(0, len(path) - 1, 6, dtype=int),
                           ("Start", "Approach", "Entering", "Further in", "Near end", "End"),
                           strict=True))
    panels, coverage = [], []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as pipe:
            for frame, (seconds, *pose) in enumerate(path):
                view, _ = observe(renderer, *world, camera_at(*pose, size=size))
                pipe.write(view.rgb.tobytes())
                coverage.append(float(view.supported.mean()))
                if frame in inspections:
                    panels.append((f"{inspections[frame]} / {seconds:.1f} s", view.rgb))
                if frame % (2 * fps) == 0:
                    print(f"Rendered frame {frame}/{len(path) - 1}", flush=True)
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the CUDA tour.")
    sheet(panels, output / "tour-views.jpg", cell=(480, 270), columns=3)
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.input.read_text(encoding="utf-8"))
    if args.scene not in config["paths"]:
        parser.error("--scene must name a configured scene")
    fps, size = config["fps"], tuple(config["frame_px"])
    times = np.asarray(config["times"], dtype=float)
    poses = np.asarray(config["paths"][args.scene], dtype=float)
    if times[0] != 0 or np.any(np.diff(times) <= 0) or poses.shape != (len(times), 3):
        parser.error("The path needs increasing keyframe times and an (x, z, yaw) at each time")
    frames = np.arange(round(times[-1] * fps) + 1) / fps
    path = np.column_stack((frames, PchipInterpolator(times, poses)(frames)))
    world = layers(args.world)
    torch.set_num_threads(4)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as work:
        staging = Path(work)
        with meter, meter.measure("forward_tour"):
            coverage = render(renderer, world, path, fps, size, staging)
        report = {
            "scene": args.scene,
            "world_sha256": checksum(args.world),
            "route_config_sha256": checksum(args.input),
            "gpu": torch.cuda.get_device_name(0),
            "fps": fps,
            "frame_px": list(size),
            "frame_count": len(path),
            "duration_seconds": len(path) / fps,
            "forward_translation_m": float(poses[-1, 0] - poses[0, 0]),
            "mean_support": float(np.mean(coverage)),
            "min_support": min(coverage),
            "route": path.tolist(),
            "memory": meter.report(),
        }
        write_record(staging / "forward-tour.json", report)
        for name in ("tour.mp4", "tour-views.jpg", "forward-tour.json"):
            (staging / name).replace(args.output / name)
    print(f"{args.scene}: {len(path)} frames, mean support {report['mean_support']:.2%}", flush=True)


if __name__ == "__main__":
    main()

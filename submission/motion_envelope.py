"""Measure how far the camera can move in a saved Gaussian world before it breaks.

Each axis is swept away from the generating camera (pose 0, 0, 0) on its own:
yaw, backward, lateral and forward. At every stop the world is rendered with the
submission's CUDA renderer and the fraction of unsupported pixels (alpha < 0.8 or
no depth, the complement of the benchmark's coverage) is recorded. The envelope
of an axis is the largest amplitude, in both directions where the axis has two,
that stays under each hole threshold, scanning outward and stopping at the first
failure.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reconstruction.cuda import Renderer
from reconstruction.geometry import camera_at
from reconstruction.rendering import observe, sheet
from reconstruction.scene_io import checksum, layers, write_record


AXES = {
    # name: (amplitudes, pose builder, signed?)
    "yaw": ([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60], lambda a: (0.0, 0.0, a), True),
    "backward": ([0, 1, 2, 3, 4, 5, 6, 8], lambda a: (-a, 0.0, 0.0), False),
    "lateral": ([0, 1, 2, 3, 4, 5, 6], lambda a: (0.0, a, 0.0), True),
    "forward": ([0, 1, 2, 3, 4, 5, 6, 8, 10, 12], lambda a: (a, 0.0, 0.0), False),
}
THRESHOLDS = (0.005, 0.01, 0.02)


def envelope(rows, threshold):
    """Largest amplitude reached from 0 with every stop (both signs) under the threshold."""
    reached = 0.0
    for amplitude in sorted({r["amplitude"] for r in rows}):
        worst = max(r["hole"] for r in rows if r["amplitude"] == amplitude)
        if worst > threshold:
            break
        reached = amplitude
    return reached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", action="append", required=True, help="name=path/to/world.npz")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540))
    parser.add_argument("--axis", action="append", choices=sorted(AXES), help="default: all axes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(160)
    size = tuple(args.size)
    report = {"size_px": size, "thresholds": THRESHOLDS, "worlds": {}}
    for item in args.world:
        name, path = item.split("=", 1)
        world = layers(Path(path))
        result = {"world_sha256": checksum(Path(path)), "gaussians": int(sum(len(w) for w in world)), "axes": {}}
        for axis in args.axis or AXES:
            amplitudes, pose_of, signed = AXES[axis]
            rows, panels = [], []
            for amplitude in amplitudes:
                for sign in ((1, -1) if signed and amplitude else (1,)):
                    pose = pose_of(sign * amplitude)
                    view, _ = observe(renderer, *world, camera_at(*pose, size=size))
                    hole = 1.0 - float(view.supported.mean())
                    rows.append({"amplitude": amplitude, "sign": sign, "pose": list(pose), "hole": hole,
                                 "low_alpha": float((view.alpha < .35).mean())})
                    if sign == 1:
                        shown = view.rgb.copy()
                        shown[~view.supported] = (255, 0, 255)
                        panels.append((f"{axis} {amplitude:g} | hole {100*hole:.2f}%", shown))
            sheet(panels, args.output / f"{name}-{axis}.jpg", cell=(480, 270), columns=3)
            result["axes"][axis] = {
                "rows": rows,
                "envelope": {f"{t:g}": envelope(rows, t) for t in THRESHOLDS},
            }
            print(name, axis, result["axes"][axis]["envelope"], flush=True)
        report["worlds"][name] = result
    write_record(args.output / "envelope.json", report)


if __name__ == "__main__":
    main()

"""Apply the existing fixed-coordinate seam probe to all three ablation fields."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from complete_multiview import observe
from reconstruction.cuda import Renderer
from reconstruction.harbor_pose_sampling import checksum, write_record
from reconstruction.town_geometry import camera_at
from repaint_scene_layers import side_strips, strip_pairs
from village_refine import layers, outline


def rgb_jump(view, a, b):
    rgb = view.rgb.reshape(-1, 3).astype("f4")
    return float(np.abs(rgb[a] - rgb[b]).mean())


def select_pairs(renderer, baseline, camera):
    primary, _ = baseline
    anchor = primary.take(primary.sources == 1)
    empty = anchor.take(slice(0, 0))
    before, _ = observe(renderer, *baseline, camera)
    anchor_view, _ = observe(renderer, anchor, empty, camera)
    primary_view, _ = observe(renderer, primary, empty, camera)
    strips = side_strips(outline(anchor_view)[0], outline(primary_view)[0], 20)
    pairs = strip_pairs(before, strips)
    if pairs is None:
        empty_indices = np.empty(0, dtype=int)
        pairs = (empty_indices, empty_indices)
    return before, pairs


def measure(renderer, worlds, poses, size, baseline, cached=None):
    rows = []
    for i, (label, second, pose) in enumerate(poses):
        camera = camera_at(*pose, size=size)
        views = {name: observe(renderer, *world, camera)[0] for name, world in worlds.items()}
        if cached is None:
            before, (a, b) = select_pairs(renderer, baseline, camera)
            both = np.ones(len(a), dtype=bool)
            for view in views.values():
                support = view.supported.ravel()
                both &= support[a] & support[b]
            a, b = a[both], b[both]
            row = {"id": label, "time": second, "pose": pose, "pixels_a": a.tolist(),
                   "pixels_b": b.tolist(), "pairs": len(a),
                   "archived_baseline": rgb_jump(before, a, b) if len(a) else None}
        else:
            row = dict(cached[i])
            if label != row["id"] or list(pose) != row["pose"]:
                raise ValueError("The frozen pixel pairs must use the same camera poses.")
            a, b = np.asarray(row["pixels_a"], dtype=int), np.asarray(row["pixels_b"], dtype=int)
            if any(not np.all(view.supported.ravel()[a] & view.supported.ravel()[b])
                   for view in views.values()):
                raise ValueError("The original probe pair is outside common support.")
        row["included"] = len(a) >= 30
        row.update({name: rgb_jump(view, a, b) if row["included"] else None
                    for name, view in views.items()})
        rows.append(row)
    included = [row for row in rows if row["included"]]
    pairs = sum(r["pairs"] for r in included)
    if not pairs:
        raise ValueError("There are no camera stops with at least 30 common probe pairs.")
    pooled = {name: sum(r["pairs"] * r[name] for r in included) / pairs
              for name in ("archived_baseline", *worlds)}
    return {"total_pairs": pairs, "pooled": pooled, "poses": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "tour-record", "worlds", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--baseline", type=Path, help="Derive pixel probes from the archived independent field.")
    sources.add_argument("--pairs-from", type=Path, help="Replay the pixel pairs in an existing probe report.")
    args = parser.parse_args()
    tour_record = json.loads(args.tour_record.read_text())
    cfg = json.loads(args.input.read_text())
    fps = tour_record["fps"]
    showcase = [("left", 3.25), ("right", 8.75), ("near", 11.5)]
    tour_poses = [(label, t, tour_record["route"][round(t * fps)][1:]) for label, t in showcase]
    old_poses = [(entry["id"], entry["time"], entry["pose"]) for entry in cfg["build"]["route"]
                 if entry.get("id") in ("left", "right", "back")]
    torch.set_num_threads(4)
    renderer = Renderer(160)
    worlds = {name: layers(args.worlds / (name + ".npz")) for name in ("independent_rgb", "tile_depth", "shared")}
    baseline = layers(args.baseline) if args.baseline else None
    cached = json.loads(args.pairs_from.read_text()) if args.pairs_from else {}
    report = {
        "baseline_sha256": checksum(args.baseline) if args.baseline else cached["baseline_sha256"],
        "tour_record_sha256": checksum(args.tour_record),
        "frozen_pairs": "The archived independent baseline supplies the probe coordinates.",
    }
    for label, poses in (("representative_tour", tour_poses), ("original_benchmark", old_poses)):
        report[label] = measure(
            renderer, worlds, poses, tuple(tour_record["frame_px"]), baseline,
            cached[label]["poses"] if cached else None,
        )
        print(label, report[label]["total_pairs"], report[label]["pooled"], flush=True)
    write_record(args.output, report)


if __name__ == "__main__":
    main()

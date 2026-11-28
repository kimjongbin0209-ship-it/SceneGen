"""Use a second SDXL completion to refine the colors of a verified repair."""

from dataclasses import replace
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from ..bundle import digest
from ..completion import BUDGET
from ..completion_geometry import GATE, deltas
from ..geometry import pixels_at
from .layout import FAR, camera_record, load_plan
from .run import layout_hash
from .world import World


def recolor_repair_points(cloud, source, camera, rgb, mask):
    ids = np.flatnonzero(cloud.sources == source)
    uv, depth = camera.project(cloud.means[ids])
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    use = inside & (depth > 0) & mask[y, x]
    updated = cloud.rgb.copy()
    updated[ids[use]] = rgb[y[use], x[use]] / 255
    return replace(cloud, rgb=updated), int(use.sum())


def refine_repair(args):
    from ..cuda import MemoryBudget, Renderer

    plan = load_plan(args.plan)
    camera = dict(plan.route)[args.view]
    map_key = layout_hash(plan)
    before_path = args.initial / "world.npz"
    repair_path = args.repair / "world.npz"
    before_hash = digest(before_path)
    runs = [json.loads((directory / "run.json").read_text()) for directory in (args.repair, args.appearance)]
    if any(run["state_sha256"] != before_hash or run["map_sha256"] != map_key or not run["repair_holes"]
           for run in runs) or runs[0]["world_sha256"] != digest(repair_path):
        raise ValueError("Both repair attempts must start from the same world and map.")
    rows = [next(row for row in run["views"] if row["id"] == args.view) for run in runs]
    if rows[0]["status"] != "accepted" or not rows[1]["diffusion"] or any(
        row["camera"] != camera_record(camera) for row in rows
    ):
        raise ValueError("Expected a fused repair and a second RGB completion at the selected camera.")
    before = World.load(before_path, map_sha256=map_key)
    world = World.load(repair_path, map_sha256=map_key)
    accepted = [row["id"] for row in runs[0]["views"] if row["status"] == "accepted"]
    source = len(before.history) + accepted.index(args.view)
    if int((world.cloud.sources == source).sum()) != rows[0]["added"]:
        raise ValueError("The saved Gaussian sources do not match the repair log.")
    repair_dir = args.repair / "views" / args.view
    appearance_dir = args.appearance / "views" / args.view
    rgb_path = appearance_dir / "generated.png"
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape != (camera.height, camera.width, 3):
        raise ValueError("Expected the generated appearance RGB at the selected camera.")
    with np.load(repair_dir / "condition.npz", allow_pickle=False) as first, np.load(
        appearance_dir / "condition.npz", allow_pickle=False
    ) as second:
        mask = first["gap_mask"] & second["edit_mask"]
    cloud, count = recolor_repair_points(world.cloud, source, camera, rgb[..., ::-1], mask)
    if not count:
        raise ValueError("The new appearance has no pixels on the repaired surfaces.")

    result = replace(world, cloud=cloud)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"view": args.view, "recolored": count, "camera": camera_record(camera),
              "input_state_sha256": before_hash, "geometry_state_sha256": digest(repair_path),
              "appearance_sha256": digest(rgb_path), "appearance_seed": rows[1]["seed"],
              "appearance_prompt": rows[1]["prompt"]}
    with MemoryBudget(BUDGET):
        renderer = Renderer(far_plane=FAR)
        guard = [deltas(key.observation, result.render(key.camera, renderer), key.observation.known)
                 for key in before.history]
        report["revisit_guard"] = guard
        if any((row["mean_rgb_drift"] or 0) > GATE["rgb_drift"]
               or (row["mean_depth_drift_m"] or 0) > GATE["depth_drift_m"]
               or row["new_occlusion_fraction"] > GATE["new_occlusion_fraction"] for row in guard):
            write_report(args.output / "refine.json", report | {"status": "prior_render_held"})
            return
        history = before.history + tuple(replace(key, observation=result.render(key.camera, renderer))
                                         for key in world.history[len(before.history):])
        result = replace(result, history=history)
    output = args.output / "world.npz"
    result.save(output, map_sha256=map_key)
    write_report(args.output / "refine.json", report | {"status": "accepted", "world_sha256": digest(output)})

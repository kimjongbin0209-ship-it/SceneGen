"""Complete residual holes of the meadow from its saved SDXL keyframes on KCLOUD."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .cuda import MemoryBudget, Renderer
from .geometry import pixels_at
from .harbor_kcloud_placement import screen
from .harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from .meadow_world import FRAME, GRID, KEYFRAMES, STRIDE, publish, route, surface
from .town import load_world
from .town_geometry import camera_at


def select_safe(layer, guards):
    keep = np.ones(len(layer), bool)
    for cam, zbuf in guards:
        ids = np.flatnonzero(keep)
        if not len(ids):
            break
        uv, z = cam.project(layer.means[ids])
        xy, inside = pixels_at(uv, cam)
        prev = zbuf[xy[:, 1], xy[:, 0]]
        # Only retain a previously observed ray if the new point stays behind its surface.
        keep[
            ids[
                inside
                & (z > 0)
                & (prev > 0)
                & (z < prev + np.maximum(0.08, 0.035 * prev))
            ]
        ] = False
    return keep


def inspect_route(parent, extra, renderer, path):
    cloud = parent.append(extra)
    reject = np.zeros(len(extra), bool)
    per_view = []
    for row in path:
        cam = camera_at(*row[1:], size=FRAME)
        old = screen(renderer, parent, cam)
        new = screen(renderer, cloud, cam)
        common = old.supported & new.supported
        front = common & (new.depth < old.depth - np.maximum(0.05, 0.025 * old.depth))
        lost = old.supported & ~new.supported
        color = (old.alpha > 0.97) & (
            np.abs(old.rgb.astype("i2") - new.rgb.astype("i2")).mean(2) > 8
        )
        per_view.append(
            {
                "gained": int((new.supported & ~old.supported).sum()),
                "lost": int(lost.sum()),
                "front": int(front.sum()),
                "color_changes_over_8_on_opaque": int(color.sum()),
            }
        )
        failed = front | lost | color
        if not failed.any() or not len(extra):
            continue
        uv, z = cam.project(extra.means)
        xy, inside = pixels_at(uv, cam)
        # Conservative radius bounds the projected 3-sigma footprint, including filter support.
        angular = np.linalg.norm((uv - cam.intrinsic[:2, 2]) / cam.focal, axis=1)
        sigma = np.sqrt(np.trace(extra.covars, axis1=1, axis2=2))
        radius = 2 + 4 * sigma * cam.focal * (1 + angular) / np.maximum(
            0.03, z - 4 * sigma
        )
        distance = cv2.distanceTransform((~failed).astype("u1"), cv2.DIST_L2, 5)
        reject |= inside & (z > 0.03) & (distance[xy[:, 1], xy[:, 0]] <= radius)
    return per_view, reject


def replay(source, out):
    out.mkdir(exist_ok=True, parents=True)
    baseline = json.loads((source / "world.json").read_text())
    if baseline["world_sha256"] != checksum(source / "world.npz"):
        raise ValueError("Incorrect parent world")
    renderer = Renderer(160)
    parent, _ = load_world(source / "world.npz")
    cloud = parent
    meter = MemoryBudget(BUDGET_BYTES)
    path = route()
    with meter:
        with meter.measure("background_layers"):
            guards = []
            for row in path[:-1:6]:
                cam = camera_at(*row[1:], size=GRID)
                obs = screen(renderer, parent, cam)
                # Cover the projected footprint, including a one-pixel margin.
                zbuf = cv2.dilate(np.nan_to_num(obs.depth), np.ones((5, 5), "u1"))
                guards.append((cam, zbuf))
            sources = []
            for name, pose in KEYFRAMES:
                cam = camera_at(*pose, size=GRID)
                rgb = cv2.resize(
                    np.asarray(Image.open(source / (name + ".png")).convert("RGB")),
                    GRID,
                    interpolation=cv2.INTER_AREA,
                )
                with np.load(source / (name + "-rgbd.npz")) as dep:
                    depth = dep["aligned"]
                obs = screen(renderer, cloud, cam)
                missing = ~obs.supported
                numbers = []
                for width in (1, 11, 27, 51):
                    # Try the measured ray first, then the background depth actually seen nearby.
                    z = cv2.dilate(np.nan_to_num(depth), np.ones((width, width), "u1"))
                    valid = missing & (z > 0.15) & (z < 160)
                    y, x = np.nonzero(valid[1::STRIDE, 1::STRIDE])
                    y = y * STRIDE + 1
                    x = x * STRIDE + 1
                    layer = surface(cam, rgb, z, valid, len(KEYFRAMES) + len(sources))
                    safe = select_safe(layer, guards)
                    cloud = cloud.append(layer.take(safe))
                    missing[y[safe], x[safe]] = False
                    numbers.append(int(safe.sum()))
                sources.append({"id": name, "by_window": numbers})
        with meter.measure("check_walk"):
            extra = cloud.take(np.arange(len(parent), len(cloud)))
            rejected_counts = []
            for _ in range(4):
                per_view, reject = inspect_route(parent, extra, renderer, path)
                if not reject.any():
                    break
                rejected_counts.append(int(reject.sum()))
                extra = extra.take(~reject)
            else:
                per_view, _ = inspect_route(parent, extra, renderer, path)
            cloud = parent.append(extra)
        confirmed = sum(r["gained"] for r in per_view) > 0 and not any(
            r["lost"] or r["front"] for r in per_view
        )
        audit = {
            "parent_sha256": baseline["world_sha256"],
            "method_sha256": checksum(Path(__file__)),
            "candidates_kept": len(cloud) - len(parent),
            "removed_by_route_checks": rejected_counts,
            "sources": sources,
            "route": per_view,
            "passes": confirmed,
        }
        write_record(out / "completion.json", audit)
        if confirmed:
            with meter.measure("final_render"):
                publish(out, baseline["sources"], cloud, renderer, meter)
        write_record(out / "completion-memory.json", meter.report())
    print(
        "passed",
        confirmed,
        "kept",
        audit["candidates_kept"],
        "gained",
        sum(v["gained"] for v in per_view),
        "lost",
        sum(v["lost"] for v in per_view),
        "front",
        sum(v["front"] for v in per_view),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--edge-aware", action="store_true", help="Snap silhouette depths of new splats")
    a = p.parse_args()
    from . import meadow_world

    meadow_world.EDGE_AWARE = a.edge_aware
    replay(a.source, a.output)

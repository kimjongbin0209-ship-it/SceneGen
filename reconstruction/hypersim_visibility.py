"""Render inputs from a single RGB frame; use posed RGB-D only to label and score visibility."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from .geometry import Camera, initialize
from .re10k import CapturedPose, estimate_one
from .town_memory import observe


SIZE = (384, 288)


def camera(k, c2w):
    return Camera(CapturedPose(c2w[:3, 3]), k, *SIZE, np.linalg.inv(c2w)[:3])


def view_camera(frame, yaw, native_width):
    w, h = SIZE
    k = frame["K"].copy()
    k[:2, :2] *= 1.55 * w / native_width
    k[:2, 2] = [(w - 1) / 2, (h - 1) / 2]
    a = np.deg2rad(yaw)
    rotation = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    c2w = frame["c2w"].copy()
    c2w[:3, :3] = c2w[:3, :3] @ rotation
    return camera(k, c2w), rotation


def view(frame, yaw, *, rgb_only=False):
    """Resample a tighter pinhole view about exactly the same optical center."""
    image = frame["rgb"]
    cam, rotation = view_camera(frame, yaw, image.shape[1])
    w, h = SIZE
    y, x = np.indices((h, w))
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(cam.intrinsic).T @ rotation.T
    uv = rays @ frame["K"].T
    coords = (uv[..., :2] / uv[..., 2:]).astype(np.float32)
    rgb = cv2.remap(image, coords, None, cv2.INTER_LINEAR)
    if rgb_only:
        return cam, rgb, None
    z = cv2.remap(frame["depth"], coords, None, cv2.INTER_NEAREST, borderValue=float("nan")) / rays[..., 2]
    return cam, rgb, z


def visibility(source, source_z, target, target_z):
    """Classify target surfaces as observed, out of frustum, occluded, or unscorable."""
    good = np.isfinite(target_z) & (target_z > 0.03)
    xyz = target.pose.center * CELL_METERS + target.rays() * np.where(good, target_z, 0)[..., None]
    xy, projected = source.project(xyz.reshape(-1, 3))
    xy = xy.reshape(*target_z.shape, 2)
    projected = projected.reshape(target_z.shape)
    inside = (
        (projected > 0.03)
        & np.isfinite(xy).all(axis=2)
        & (xy[..., 0] >= -0.5)
        & (xy[..., 0] < source.width - 0.5)
        & (xy[..., 1] >= -0.5)
        & (xy[..., 1] < source.height - 0.5)
    )
    uv = np.rint(np.where(inside[..., None], xy, 0)).astype(int)
    measured = source_z[uv[..., 1], uv[..., 0]]
    supported = good & inside & np.isfinite(measured) & (measured > 0.03)
    if np.linalg.norm(source.pose.center - target.pose.center) < 1e-8:
        # Rotation changes the frustum, never occlusion along a shared ray.
        outside = good & ~inside
        return supported | outside, outside, np.zeros_like(good)
    tol = np.maximum(0.04, 0.015 * measured)
    seen = supported & (abs(measured - projected) <= tol)
    hidden = supported & (projected > measured + tol)
    outside = good & ~inside
    return seen | hidden | outside, hidden | outside, hidden


def scene_pairs(scene, output, model, renderer):
    info = json.loads((scene / "camera.json").read_text())
    files = sorted(scene.glob("[0-9][0-9][0-9][0-9].npz"))
    folder = output / info["split"] / scene.name
    folder.mkdir(parents=True)
    rows = []
    for index in range(0, len(files), 2):
        with np.load(files[index]) as frame:
            ref, rgb, z = view(frame, 0)
        estimated = estimate_one(model, rgb, ref)
        cloud = initialize(ref, rgb, estimated, 2, 1, max_depth_m=200.0)
        candidates = [("yaw", index, 8), ("yaw", index, -8)]
        for delta in (-2, -1, 1, 2):
            if 0 <= index + delta < len(files):
                candidates.append(("translation", index + delta, 0))
        for kind, dest, yaw in candidates:
            with np.load(files[dest]) as frame:
                cam, truth, target_z = view(frame, yaw)
            valid, edit, hidden = visibility(ref, z, cam, target_z)
            baseline = float(np.linalg.norm(cam.pose.center_m - ref.pose.center_m))
            if valid.mean() < 0.75 or not 0.04 < edit[valid].mean() < 0.80:
                continue
            # Enforce actual behind-surface disocclusion within the old frustum.
            if kind == "translation" and (baseline < 0.20 or hidden.mean() < 0.01):
                continue
            before = observe(cloud, cam, renderer)
            if before.supported.mean() < 0.14:
                continue
            key = f"{files[index].stem}-{files[dest].stem}-{yaw:+d}"
            np.savez_compressed(
                folder / (key + ".npz"),
                rgb=before.rgb,
                alpha=before.alpha.astype(np.float16),
                render_z=before.depth.astype(np.float16),
                supported=before.supported,
                edit=edit,
                valid=valid,
                hidden=hidden,
                target=truth,
                target_z=target_z.astype(np.float16),
            )
            rows.append(
                {
                    "id": str((folder / key).relative_to(output)),
                    "route": kind,
                    "scene": scene.name,
                    "source_frame": files[index].stem,
                    "target_frame": files[dest].stem,
                    "yaw_deg": yaw,
                    "baseline_m": baseline,
                    "true_hidden": int(hidden.sum()),
                    "valid": int(valid.sum()),
                }
            )
    print(info["split"], scene.name, len(rows), flush=True)
    return rows


def main():
    from depth_anything_3.api import DepthAnything3
    from .completion import BUDGET
    from .cuda import Renderer, MemoryBudget

    p = ArgumentParser(description=__doc__)
    for key in ("frames", "output", "da3"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer(far_plane=200.0)
    with MemoryBudget(BUDGET) as memory, memory.measure("prepare"):
        model = DepthAnything3.from_pretrained(a.da3).eval().to("cuda")
        rows = [
            row
            for scene in sorted(a.frames.glob("ai_*"))
            for row in scene_pairs(scene, a.output, model, renderer)
        ]
    write_report(a.output / "pairs.json", {"rows": rows, "size_px": SIZE, "vram": memory.report()})


if __name__ == "__main__":
    main()

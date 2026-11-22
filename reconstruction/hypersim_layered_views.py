"""Create background layers and source-consistent edit masks for novel views."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as baseline
from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_wall_stereo import projections
from .keyframe_mask import optical_center
from .town_memory import guide_image, holes

OUT = baseline.ROOT / "hypersim-layered-fusion"
TRAIN_FRAMES = (0, 12, 24, 48, 60)


def rows(split=None):
    gate = json.loads(baseline.GATE.read_text())
    for group, scenes in gate["split"].items():
        if split and group != split:
            continue
        for scene in scenes:
            for frame in TRAIN_FRAMES if group == "train" else gate["old_frame_ids"]:
                yield group, scene, frame, OUT / group / scene / f"{frame:04}"


def fit_planes(cam, depth):
    """Fit planes to contiguous depth supports using only the observed source."""
    rays = cam.rays()
    origin = optical_center(cam)
    good = np.isfinite(depth) & (depth > 0.3) & (depth < 100)
    xyz = origin + rays * np.where(good, depth, 0)[..., None]
    rng = np.random.default_rng(1583)
    idx = np.flatnonzero(good[::4, ::4].ravel())
    points = xyz[::4, ::4].reshape(-1, 3)[idx]
    tolerance = np.maximum(0.035, 0.022 * depth[::4, ::4].ravel()[idx])
    planes = []
    for _ in range(7):
        if len(points) < 80:
            break
        trip = points[rng.integers(0, len(points), (192, 3))]
        norm = np.cross(trip[:, 1] - trip[:, 0], trip[:, 2] - trip[:, 0])
        norm /= np.maximum(1e-10, np.linalg.norm(norm, axis=1, keepdims=True))
        bias = (norm * trip[:, 0]).sum(1)
        error = abs(points @ norm.T - bias)
        inlier = (error < tolerance[:, None]) & (np.linalg.norm(norm, axis=1) > 0.99)
        best = inlier.sum(0).argmax()
        keep = inlier[:, best]
        if keep.sum() < 70:
            break
        patch = points[keep]
        center = patch.mean(0)
        _, _, vt = np.linalg.svd(patch - center, full_matrices=False)
        normal = vt[-1]
        offset = center @ normal
        dense = good & (abs(xyz @ normal - offset) < np.maximum(0.04, 0.03 * depth))
        # Remove isolated coincidences where different surfaces intersect the plane.
        kernel = np.ones((3, 3), np.uint8)
        dense = cv2.morphologyEx(dense.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
        if dense.sum() >= 200:
            planes.append((normal, offset, xyz[dense], dense))
        points, tolerance = points[~keep], tolerance[~keep]
    return planes


def project_layers(cam, planes, rgb):
    h, w = cam.height, cam.width
    size = (h, w, 7)
    depths = np.zeros(size, np.float32)
    distances = np.full(size, 300, np.float32)
    paint = np.zeros((h, w, 3), np.uint8)
    best = np.full((h, w), 1e5)
    rays = cam.rays()
    for j, (normal, offset, support, source_mask) in enumerate(planes):
        _, px, _, inside = projections(cam, support)
        seeds = np.zeros((h, w), np.uint8)
        if not inside.any():
            continue
        x, y = px[inside].T
        seeds[y, x] = 1
        dist, labels = cv2.distanceTransformWithLabels(
            1 - seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        denom = rays @ normal
        z = np.divide(
            offset - optical_center(cam) @ normal, denom, out=np.zeros((h, w)), where=abs(denom) > 0.06
        )
        valid = (z > 0.3) & (z < 100) & (dist < 96)
        depths[..., j] = np.where(valid, z, 0)
        distances[..., j] = np.where(valid, dist, 300)
        palette = np.zeros((int(labels.max()) + 1, 3), np.uint8)
        palette[labels[y, x]] = rgb[source_mask][inside]
        nearer = valid & (dist < best)
        paint[nearer] = palette[labels[nearer]]
        best[nearer] = dist[nearer]
    return depths, distances, paint


def make_view(source, source_z, cam, obs, planes, rgb):
    layers, dist, paint = project_layers(cam, planes, rgb)
    old_edit = holes(obs)
    front = obs.depth
    pts = optical_center(cam) + cam.rays() * front[..., None]
    _, px, zo, inside = projections(source, pts.reshape(-1, 3))
    ix, iy = px.T
    src = source_z[iy, ix].reshape(front.shape)
    zo, inside = zo.reshape(front.shape), inside.reshape(front.shape)
    kernel = np.ones((9, 9), np.uint8)
    zs = np.where(np.isfinite(source_z), source_z, 0).astype(np.float32)
    high = cv2.dilate(zs, kernel)[iy, ix].reshape(front.shape)
    low = cv2.erode(zs, kernel)[iy, ix].reshape(front.shape)
    boundary = inside & (low > 0.3) & (high > low * 1.12 + 0.05)
    inconsistent = inside & np.isfinite(src) & (abs(zo - src) > np.maximum(0.05, 0.04 * src))
    near_hole = cv2.dilate((~obs.supported).astype(np.uint8), kernel) > 0
    bg = ((layers > front[..., None] * 1.08 + 0.05) & (dist < 32)).any(2)
    weak = obs.alpha < 0.78
    edit = (
        old_edit
        | ~obs.supported
        | (
            obs.supported
            & ((boundary & (bg | weak)) | (inconsistent & (near_hole | bg)) | (near_hole & weak))
        )
    )
    guide = guide_image(obs, edit)
    back = edit & (dist.min(2) < 24)
    guide[back] = np.rint(0.7 * paint[back] + 0.3 * guide[back]).astype(np.uint8)
    return {
        "rgb": obs.rgb,
        "depth": obs.depth,
        "alpha": obs.alpha,
        "supported": obs.supported,
        "edit": edit,
        "old_edit": old_edit,
        "guide": guide,
        "layer_z": layers,
        "layer_distance": dist.astype(np.float16),
    }


def prepare(records=None):
    for split, scene, frame, folder in (rows() if records is None else records):
        source, rgb, _, cams = baseline.cameras(scene, frame)
        z = baseline.old_depth(split, scene, frame, rgb)
        planes = fit_planes(source, z)
        original = baseline.OUT / split / scene / f"{frame:04}"
        cloud = None
        if not (original / "view-0.npz").exists():
            cloud = initialize(source, rgb, z, 2, 1, max_depth_m=200)
        folder.mkdir(parents=True, exist_ok=True)
        counts = []
        for i, cam in enumerate(cams):
            obs = render(cloud, cam) if cloud is not None else baseline.read_condition(original, i)[0]
            v = make_view(source, z, cam, obs, planes, rgb)
            np.savez_compressed(folder / f"view-{i}.npz", **v)
            counts.append([int(v["old_edit"].sum()), int(v["edit"].sum())])
        write_report(
            folder / "input.json",
            {
                "gate_sha256": digest(baseline.GATE),
                "planes": len(planes),
                "edit_counts": counts,
                "conditions": [digest(folder / f"view-{i}.npz") for i in range(3)],
            },
        )
        print("prepare", scene, frame, counts[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "generate", "estimate"])
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "generate":
        baseline.generate(args, rows())
    else:
        baseline.estimate(args, rows())

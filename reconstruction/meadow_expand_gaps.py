"""Complete disocclusions using reconstructed background depths and frozen capture RGBs."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .cuda import Renderer
from .harbor_kcloud_placement import screen
from .harbor_pose_sampling import checksum, write_record
from .keyframe_mask import optical_center
from .lucid_world import empty
from .meadow_disocclusion import select_safe
from .meadow_expand import read_json
from .meadow_world import GRID, STRIDE, route, surface
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY


def occluded_depth(camera, aligned, nearby, missing, guards):
    """Find the nearest point on each target ray which clears all protected surfaces."""
    y, x = np.nonzero(missing & np.isfinite(aligned) & (aligned > 0.15))
    solved = aligned.copy()
    if not len(x):
        return solved
    rays = camera.rays()[y, x]
    origin = optical_center(camera)
    initial = aligned[y, x]
    distance = initial.astype("f8")
    # Only allow a displacement within the range of nearby reconstructed background.
    limit = np.maximum(nearby[y, x], initial) * 1.18 + 0.30
    for _ in range(3):
        previous = distance.copy()
        for source, zbuf in guards:
            uv, z = source.project(origin + distance[:, None] * rays)
            ix = np.rint(np.nan_to_num(uv)).astype("i4")
            inside = (
                (z > 0.1)
                & (ix[:, 0] >= -5)
                & (ix[:, 0] < source.width + 5)
                & (ix[:, 1] >= -5)
                & (ix[:, 1] < source.height + 5)
            )
            d = zbuf[
                ix[:, 1].clip(0, source.height - 1), ix[:, 0].clip(0, source.width - 1)
            ]
            scale = rays @ source.world_to_camera[2, :3]
            delta = (d + np.maximum(0.12, 0.065 * d) - z) / np.maximum(0.03, scale)
            active = inside & (d > 0) & (scale > 0.03) & (delta > 0)
            distance[active] += delta[active]
        if np.max(abs(distance - previous)) < 0.001:
            break
    solved[y, x] = np.where((distance <= limit) & (distance < 160), distance, np.nan)
    return solved


BACKGROUND_SOURCE = 200


class BackgroundRenderer(Renderer):
    """Composite a lower-confidence RGB-D layer behind measured surfaces at every pose."""

    def rasterize(self, cloud, camera):
        background = cloud.sources >= BACKGROUND_SOURCE
        if not background.any():
            return super().rasterize(cloud, camera)
        front, alpha, stats = super().rasterize(cloud.take(~background), camera)
        back, back_alpha, _ = super().rasterize(cloud.take(background), camera)
        transmittance = 1 - alpha
        contribution = transmittance * back_alpha
        total = alpha + contribution
        front[..., :3] += transmittance[..., None] * back[..., :3]
        # The reported surface depth uses the supported primary surface when available.
        both = (alpha * front[..., 3] + contribution * back[..., 3]) / np.maximum(
            total, 1e-8
        )
        front[..., 3] = np.where(alpha >= 0.8, front[..., 3], both)
        return front, total, stats


def background(root, source, out):
    out.mkdir(parents=True, exist_ok=True)
    build = read_json(source / "build.json")
    basefile = source / "refined" / "world.npz"
    check = read_json(basefile.with_suffix(".json"))
    if (
        checksum(basefile) != check["world_sha256"]
        or checksum(root / "completed" / "world.npz") != check["parent_sha256"]
    ):
        raise ValueError("Background source mismatch")
    base, _ = load_world(basefile)
    renderer = BackgroundRenderer(160)
    extra = empty()
    rows = []
    for i, record in enumerate(
        sorted(build["sources"], key=lambda r: -np.hypot(*r["pose"][:2]))
    ):
        cam = camera_at(*record["pose"], size=GRID)
        obs = screen(renderer, base.append(extra), cam)
        img = source / "references" / (record["id"] + ".png")
        data = source / "references" / (record["id"] + "-depth.npz")
        if [checksum(img), checksum(data)] != record["sha256"][:2]:
            raise ValueError("Capture fingerprint mismatch")
        rgb = cv2.resize(
            np.asarray(Image.open(img).convert("RGB")),
            GRID,
            interpolation=cv2.INTER_AREA,
        )
        with np.load(data) as f:
            z = f["aligned"]
        layer = surface(cam, rgb, z, obs.alpha < 0.95, BACKGROUND_SOURCE + i)
        extra = extra.append(layer)
        rows.append({"id": record["id"], "added": len(layer)})
    save_world(out / "supplement.npz", extra, SKY)
    write_record(
        out / "repair.json",
        {
            "mode": "background",
            "base": check["world_sha256"],
            "parent": check["parent_sha256"],
            "method": checksum(Path(__file__)),
            "layer": checksum(out / "supplement.npz"),
            "sources": rows,
            "gaussians": len(extra),
            "first_source_id": BACKGROUND_SOURCE,
        },
    )


def generate(root, source, out):
    out.mkdir(parents=True, exist_ok=True)
    build = read_json(source / "build.json")
    basefile = source / "world.npz"
    parentfile = root / "completed" / "world.npz"
    check = read_json(source / "world.json")
    if (
        checksum(basefile) != check["world_sha256"]
        or checksum(parentfile) != check["parent_sha256"]
    ):
        raise ValueError("Base world fingerprint mismatch")
    renderer = Renderer(160)
    parent, _ = load_world(parentfile)
    base, _ = load_world(basefile)
    extra = empty()
    guards = []
    for _, x, z, yaw in route()[::12]:
        cam = camera_at(x, z, yaw, size=GRID)
        depth = screen(renderer, parent, cam).depth
        guards.append((cam, cv2.dilate(np.nan_to_num(depth), np.ones((7, 7), "u1"))))
    rows = []
    # Cover wide translated poses first. Neighboring keyframes then fill what is left.
    order = sorted(build["sources"], key=lambda r: -np.hypot(*r["pose"][:2]))
    for i, record in enumerate(order):
        cam = camera_at(*record["pose"], size=GRID)
        name = record["id"]
        obs = screen(renderer, base.append(extra), cam)
        data = source / "references" / (name + "-depth.npz")
        img = source / "references" / (name + ".png")
        if [checksum(img), checksum(data)] != record["sha256"][:2]:
            raise ValueError("Capture fingerprint mismatch")
        with np.load(data) as f:
            aligned = f["aligned"]
        rgb = cv2.resize(
            np.asarray(Image.open(img).convert("RGB")),
            GRID,
            interpolation=cv2.INTER_AREA,
        )
        missing = ~obs.supported
        observed = np.fmax(np.nan_to_num(obs.depth), np.nan_to_num(aligned))
        near = cv2.dilate(observed, np.ones((61, 61), "u1"))
        corrected = occluded_depth(cam, aligned, near, missing, guards)
        sources = [corrected]
        for width in (9, 33, 91):
            sources.append(cv2.dilate(observed, np.ones((width, width), "u1")))
        before = int(missing.sum())
        by_depth = []
        for depth in sources:
            valid = missing & np.isfinite(depth) & (depth > 0.15) & (depth < 160)
            y, x = np.nonzero(valid[1::STRIDE, 1::STRIDE])
            y = y * STRIDE + 1
            x = x * STRIDE + 1
            layer = surface(cam, rgb, depth, valid, 80 + i)
            safe = select_safe(layer, guards)
            extra = extra.append(layer.take(safe))
            missing[y[safe], x[safe]] = False
            by_depth.append(int(safe.sum()))
        row = {"id": name, "uncovered_before": before, "selected_by_depth": by_depth}
        rows.append(row)
        print(name, before, by_depth, flush=True)
    save_world(out / "supplement.npz", extra, SKY)
    write_record(
        out / "repair.json",
        {
            "base": check["world_sha256"],
            "parent": check["parent_sha256"],
            "method": checksum(Path(__file__)),
            "layer": checksum(out / "supplement.npz"),
            "sources": rows,
            "gaussians": len(extra),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--background",
        action="store_true",
        help="Build a render-only RGB-D background for residual holes",
    )
    parser.add_argument("--edge-aware", action="store_true", help="Snap silhouette depths of new splats")
    args = parser.parse_args()
    from . import meadow_world

    meadow_world.EDGE_AWARE = args.edge_aware
    if args.background:
        background(args.root, args.source, args.output)
    else:
        generate(args.root, args.source, args.output)

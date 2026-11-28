"""Attribute the meadow's dust-like splats to the stage that created them.

Renders chosen walk frames of a saved meadow world twice: with its colours, and with every
Gaussian recoloured by the stage recorded in `sources` (anchor, first keyframes and
disocclusion, expansion stations, gap repair, background layer). Composition and opacity are
unchanged, so a stage's share of a frame is what that stage actually contributes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .meadow_expand_gaps import BackgroundRenderer
from .harbor_kcloud_placement import screen
from .town import load_world
from .town_geometry import camera_at

FRAME = (960, 540)
STAGES = (
    ("anchor", lambda s: s == 0, (235, 235, 235)),
    ("keyframes", lambda s: (s >= 1) & (s < 20), (250, 200, 30)),
    ("stations", lambda s: (s >= 20) & (s < 40), (40, 110, 250)),
    ("shared", lambda s: (s >= 40) & (s < 80), (200, 80, 220)),  # --shared-background layers
    ("gaps", lambda s: (s >= 80) & (s < 200), (40, 200, 80)),
    ("background", lambda s: s >= 200, (230, 40, 40)),
)
EDGE_COLOUR = (230, 0, 230)
GRID = (1152, 648)


def silhouette(world, rgbd, window=5, jump=0.10):
    """Anchor Gaussians whose Front pixel sits on a depth discontinuity of the anchor's own depth."""
    import cv2

    with np.load(rgbd) as f:
        depth = f["aligned"].astype("f4")
    kernel = np.ones((window, window), np.uint8)
    lo, hi = cv2.erode(depth, kernel), cv2.dilate(depth, kernel)
    edge = (hi - lo) > jump * lo
    cam = camera_at(0.0, 0.0, 0.0, size=GRID)
    uv, z = cam.project(world.means)
    x = np.clip(np.rint(uv[:, 0]).astype(int), 0, GRID[0] - 1)
    y = np.clip(np.rint(uv[:, 1]).astype(int), 0, GRID[1] - 1)
    return (world.sources == 0) & (z > 0) & edge[y, x]


def animal_boxes(world, rgbd, margin=1.0, max_depth=20.0):
    """3D boxes around the animals: anchor splats that the Front depth shows in front of their surroundings."""
    import cv2
    from scipy import ndimage

    from .meadow_world import foreground

    with np.load(rgbd) as f:
        depth = f["aligned"].astype("f4")
    mask = foreground(depth, np.ones(depth.shape, bool))
    mask = cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5), "u1")) > 0
    labels, count = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    # Trees and the cabin also stand out; the animals are the large near blobs.
    medians = ndimage.median(depth, labels, range(1, count + 1))
    sizes = np.where(np.asarray(medians) < max_depth, sizes, 0)
    cam = camera_at(0.0, 0.0, 0.0, size=GRID)
    uv, z = cam.project(world.means)
    x = np.clip(np.rint(uv[:, 0]).astype(int), 0, GRID[0] - 1)
    y = np.clip(np.rint(uv[:, 1]).astype(int), 0, GRID[1] - 1)
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < GRID[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < GRID[1])
    boxes = []
    for k in np.argsort(sizes)[::-1][:2]:  # the two cows are the largest foreground blobs
        own = inside & (world.sources == 0) & (labels[y, x] == k + 1)
        if sizes[k] == 0 or own.sum() < 50:
            continue
        lo, hi = np.percentile(world.means[own], [2, 98], axis=0)
        boxes.append((lo - margin, hi + margin, int(sizes[k])))
    return boxes


def floaters(world, boxes, neighbours=6, factor=4.0):
    """Splats in the animal boxes whose 6th neighbour is far beyond the expected pixel spacing."""
    from scipy.spatial import cKDTree

    focal = GRID[0] / (2 * np.tan(np.radians(40)))
    result = []
    for lo, hi, pixels in boxes:
        sel = np.all((world.means >= lo) & (world.means <= hi), axis=1)
        pts = world.means[sel]
        dist, _ = cKDTree(pts).query(pts, neighbours + 1)
        spacing = 2 * np.linalg.norm(pts, axis=1) / focal
        isolated = dist[:, -1] > factor * spacing
        by_stage = {name: int((isolated & select(world.sources[sel])).sum()) for name, select, _ in STAGES}
        result.append({"box_lo": lo.round(2).tolist(), "box_hi": hi.round(2).tolist(), "front_pixels": pixels,
                       "splats": int(sel.sum()), "isolated": int(isolated.sum()), "isolated_by_stage": by_stage})
    return result


def id_colours(sources):
    """A distinct, fixed colour per source id so a render shows which capture a pixel came from."""
    rng = np.random.default_rng(378)
    table = rng.uniform(0.1, 0.9, (int(sources.max()) + 1, 3)).astype("f4")
    return table[sources]


def source_map(ids_rgb, sources):
    """Per-pixel source id from an id-coloured render; blended pixels stay unlabelled (-1)."""
    table = id_colours(np.arange(int(sources.max()) + 1))
    present = np.unique(sources)
    flat = ids_rgb.reshape(-1, 3).astype("f4") / 255
    best = np.full(len(flat), -1)
    gap = np.full(len(flat), np.inf)
    for s in present:
        d = np.abs(flat - table[s]).max(axis=1)
        closer = d < gap
        gap[closer], best[closer] = d[closer], s
    best[gap > 3 / 255] = -1
    return best.reshape(ids_rgb.shape[:2])


def seam_step(rgb, labels, depth, sigma=3.0, shift=12, min_region=300, depth_jump=0.5):
    """Low-pass colour gradient on source boundaries over the same gradient 12 px away.

    A boundary pixel separates two labelled sources (each >= `min_region` pixels in the frame)
    and is not on a depth edge. The control samples the four positions shifted by `shift` px
    that are on no boundary and no depth edge, so scene structure (hill vs sky) cancels.
    Returns (ratio, boundary pixels); 1.0 means a source change is invisible in tone.
    """
    score, strong, _ = seam_pixels(rgb, labels, depth, sigma, shift, min_region, depth_jump)
    return score, strong


def seam_pixels(rgb, labels, depth, sigma=3.0, shift=12, min_region=300, depth_jump=0.5):
    """`seam_step` plus its scored boundary pixels: y, x, strong flag and the two sources met there."""
    import cv2

    z = np.nan_to_num(depth, nan=0.0).astype("f4")
    logz = np.log(np.where(z > 0, z, 1.0))
    dz = np.hypot(cv2.Sobel(logz, cv2.CV_32F, 1, 0), cv2.Sobel(logz, cv2.CV_32F, 0, 1))
    edge = cv2.dilate((dz > depth_jump).astype("u1"), np.ones((9, 9), "u1")).astype(bool) | (z <= 0)
    keep = labels.copy()
    ids, counts = np.unique(keep[keep >= 0], return_counts=True)
    keep[np.isin(keep, ids[counts < min_region])] = -1
    if not (keep >= 0).any():
        return None, 0, None
    # Pixels blended from two sources carry no label; give them the nearest labelled source.
    _, nearest = cv2.distanceTransformWithLabels((keep < 0).astype("u1"), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros(int(nearest.max()) + 1, np.int64)
    table[nearest[keep >= 0]] = keep[keep >= 0]
    lab = table[nearest].astype("f4")
    k = np.ones((3, 3), "u1")
    change = cv2.dilate(lab, k) != cv2.erode(lab, k)
    boundary = cv2.dilate(change.astype("u1"), k).astype(bool) & ~edge
    blurred = cv2.GaussianBlur(rgb.astype("f4"), (0, 0), sigma)
    grad = np.hypot(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1)).max(axis=-1)
    y, x = np.nonzero(boundary)
    if len(y) < 50:
        return None, 0, None
    h, w = boundary.shape
    blocked = cv2.dilate(boundary.astype("u1"), np.ones((7, 7), "u1")).astype(bool) | edge
    controls = []
    for dy, dx in ((shift, 0), (-shift, 0), (0, shift), (0, -shift)):
        yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
        controls.append(np.where(blocked[yy, xx], np.nan, grad[yy, xx]))
    control = np.nanmean(np.stack(controls), axis=0)
    ok = np.isfinite(control)
    if ok.sum() < 50:
        return None, 0, None
    g, c = grad[y, x][ok], control[ok]
    hit = (g > 2 * c) & (g > 4.0)
    strong = int(hit.sum())
    # The two sources a boundary pixel separates: lowest and highest id within the 5x5 band.
    k5 = np.ones((5, 5), "u1")
    lo, hi = cv2.erode(lab, k5), cv2.dilate(lab, k5)
    yy, xx = y[ok], x[ok]
    pixels = {"y": yy, "x": xx, "strong": hit, "lo": lo[yy, xx].astype(np.int64), "hi": hi[yy, xx].astype(np.int64)}
    return {"ratio": float(g.mean() / c.mean()), "strong_pixels": strong, "boundary_pixels": int(ok.sum())}, strong, pixels


def stage_colours(sources):
    rgb = np.zeros((len(sources), 3), "f4")
    for _, select, colour in STAGES:
        rgb[select(sources)] = np.array(colour, "f4") / 255
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True, help="explore/world.npz")
    parser.add_argument("--path", type=Path, required=True, help="explore/world.json with path_t_x_z_yaw")
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--seam-every", type=int, default=0, help="Also score seams on every Nth walk frame")
    parser.add_argument("--anchor-rgbd", type=Path, help="world/Front-rgbd.npz to mark silhouette splats")
    parser.add_argument("--boxes-from", type=Path, help="world.npz whose anchor defines the animal boxes (default: --world)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    world, _ = load_world(args.world)
    colours = stage_colours(world.sources)
    counts_extra = {}
    if args.anchor_rgbd:
        edge = silhouette(world, args.anchor_rgbd)
        colours[edge] = np.array(EDGE_COLOUR, "f4") / 255
        counts_extra["anchor_on_depth_edge"] = int(edge.sum())
    coded = type(world)(world.means, world.normals, world.covars, colours, world.opacity, world.sources)
    trip = json.loads(args.path.read_text())["path_t_x_z_yaw"]
    renderer = BackgroundRenderer(160)
    counts = {name: int(select(world.sources).sum()) for name, select, _ in STAGES} | counts_extra
    rows = []
    for i in args.frames:
        cam = camera_at(*trip[i][1:], size=FRAME)
        real = screen(renderer, world, cam).rgb
        stage = screen(renderer, coded, cam).rgb
        Image.fromarray(np.hstack((real, stage))).save(args.output / f"frame-{i:03d}.png")
        rows.append({"frame": i, "pose_x_z_yaw": trip[i][1:]})
    report = {"gaussians_per_stage": counts, "colours": {n: c for n, _, c in STAGES}, "frames": rows}
    if args.seam_every:
        tagged = type(world)(world.means, world.normals, world.covars, id_colours(world.sources),
                             world.opacity, world.sources)
        scores = []
        for i in range(0, len(trip), args.seam_every):
            cam = camera_at(*trip[i][1:], size=FRAME)
            real = screen(renderer, world, cam)
            rgba, alpha, _ = renderer.rasterize(tagged, cam)
            ids = np.clip(rgba[..., :3] / np.maximum(alpha[..., None], 1e-6), 0, 1)
            labels = source_map(np.rint(ids * 255).astype("u1"), world.sources)
            labels[alpha < 0.8] = -1
            score, strong = seam_step(real.rgb, labels, real.depth)
            scores.append({"frame": i, **(score or {}), "strong_pixels": strong})
        report["seams"] = {"mean_strong_pixels": float(np.mean([s["strong_pixels"] for s in scores])),
                           "mean_ratio": float(np.mean([s["ratio"] for s in scores if "ratio" in s])),
                           "frames": scores}
        print("seams", report["seams"]["mean_strong_pixels"], report["seams"]["mean_ratio"])
    if args.anchor_rgbd:
        reference = load_world(args.boxes_from)[0] if args.boxes_from else world
        report["animals"] = floaters(world, animal_boxes(reference, args.anchor_rgbd))
    (args.output / "stages.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

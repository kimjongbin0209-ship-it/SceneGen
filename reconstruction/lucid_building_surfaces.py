"""Trace building loss through fusion and preserve observed RGB-D building surfaces."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_world as lucid
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import fragments, render
from .geometry import initialize
from .town import load_world, save_world
from .town_viewer import encode_world, write_viewer

# Silhouettes traced on the frozen 384 x 216 SDXL RGBs before inspecting splat results.
# C14's right-hand shed has no established identity. Only the left shed is anchored.
ANCHORS = {
    "C08-01": [
        (68, 115),
        (73, 102),
        (188, 102),
        (197, 97),
        (201, 98),
        (208, 102),
        (358, 102),
        (364, 115),
        (360, 118),
        (360, 133),
        (225, 133),
        (225, 135),
        (171, 135),
        (171, 133),
        (71, 133),
        (71, 119),
    ],
    "C14-02": [
        (0, 109),
        (111, 111),
        (156, 120),
        (158, 122),
        (157, 157),
        (24, 166),
        (0, 164),
    ],
}


def read_view(root, row):
    folder = root / "frames" / row["id"]
    with (
        np.load(folder / "reference.npz") as ref,
        np.load(folder / "registration.npz") as reg,
        np.load(folder / "depth.npz") as dep,
    ):
        raw = np.where(
            ~dep["sky"] & (dep["raw"] > 0.1), dep["raw"] * reg["scale"], np.nan
        )
        return ref["rgb"], raw, reg["z"], reg["added"]


def silhouette(shape, vertices):
    return cv2.fillPoly(np.zeros(shape, "u1"), [np.array(vertices, "i4")], 1).astype(
        bool
    )


def metrics(obs, rgb, depth, mask):
    valid = mask & np.isfinite(depth) & (depth > 0)
    tol = np.maximum(0.12, 0.1 * depth)
    ok = obs.supported & (abs(obs.depth - depth) <= tol)
    front = obs.supported & (obs.depth < depth - tol)
    error = abs(obs.rgb.astype(float) - rgb) / 255
    return {
        "pixels": int(valid.sum()),
        "matching_depth": int((valid & ok).sum()),
        "too_near": int((valid & front).sum()),
        "too_far": int((valid & obs.supported & ~ok & ~front).sum()),
        "empty": int((valid & ~obs.supported).sum()),
        "rgb_mae": float(error[valid].mean()) if valid.any() else None,
    }


def projected_target(layer, cam):
    """Independent nearest-pixel Z buffer of source texels, with no Gaussian footprint."""
    uv, z = cam.project(layer.means)
    h, w = cam.height, cam.width
    with np.errstate(invalid="ignore"):
        xy = np.rint(np.clip(uv, -1, max(w, h))).astype(int)
    x, y = xy.T
    ids = np.flatnonzero((z > 0.03) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    ids = ids[np.argsort(z[ids], kind="stable")]
    linear = y[ids] * w + x[ids]
    px, first = np.unique(linear, return_index=True)
    ids = ids[first]
    depth = np.full(w * h, np.nan, "f4")
    rgb = np.zeros((w * h, 3), "u1")
    depth[px], rgb[px] = z[ids], np.rint(layer.rgb[ids] * 255)
    return rgb.reshape(h, w, 3), depth.reshape(h, w)


def free_space_conflicts(scene, cam, mask, depth):
    # Remove only splats with substantial projected opacity in measured free space.
    # Majority of footprint mass has to contradict this building observation.
    px, ids, z, alpha = fragments(scene, cam)
    measured = depth.ravel()[px]
    front = mask.ravel()[px] & (z < measured - np.maximum(0.06, 0.02 * measured))
    mass = np.bincount(ids, weights=alpha, minlength=len(scene))
    bad = np.bincount(ids[front], weights=alpha[front], minlength=len(scene))
    return (bad > 0.15) & (bad > 0.5 * mass)


def make_figure(rows, headers, dest):
    strips = []
    for title, images in rows:
        bar = np.full((24, 384 * len(headers), 3), (31, 39, 42), "u1")
        for i, col in enumerate(headers):
            cv2.putText(
                bar,
                (title + " | " if i == 0 else "") + col,
                (384 * i + 6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (244, 246, 244),
                1,
                cv2.LINE_AA,
            )
        strips.extend((bar, np.hstack(images)))
    save_rgb(dest, np.vstack(strips))


def restore_other_views(root, rows, anchors, scene, proposed, keep):
    """Restore old foreground support where removing it damages a separate reference."""
    # Reserve every station targeting the two landmarks, including the RGB checks below.
    reserved = {a[0]["target"] for a in anchors.values()}
    restored = np.zeros(len(scene), bool)
    checked = []
    for row in rows:
        if row["target"] in reserved:
            continue
        cam = patrol.camera(row["pose"])
        samples = fragments(scene, cam)
        before = render(scene, cam, samples=samples)
        after = render(proposed, cam)
        rgb, depth, _, _ = read_view(root, row)
        old_error = abs(before.rgb.astype(float) - rgb).mean(2)
        new_error = abs(after.rgb.astype(float) - rgb).mean(2)
        better = (
            abs(before.depth - depth) < abs(after.depth - depth) - 0.1 * depth
        ) & (old_error + 5 < new_error)
        risk = before.supported & (~after.supported | (np.isfinite(depth) & better))
        px, ids, z, alpha = samples
        visible = risk.ravel()[px] & (z <= 1.04 * before.depth.ravel()[px]) & ~keep[ids]
        mass = np.bincount(ids[visible], weights=alpha[visible], minlength=len(scene))
        restored |= mass > 0.25
        checked.append(row["id"])
    return restored, checked


def run(root, polygons, output, mode):
    output.mkdir(exist_ok=True, parents=True)
    rows = patrol.read(root / "references.json")["frames"]
    cloud, sky = load_world(root / "world.npz")
    initial = load_world(root / "shared-initial.npz")[0]
    keep = np.ones(len(cloud), bool)
    anchors, diagnostics, stages, comparisons, lateral = {}, {}, [], [], []
    for name, polygon in polygons.items():
        i = next(i for i, r in enumerate(rows) if r["id"] == name)
        row = rows[i]
        cam = patrol.camera(row["pose"])
        rgb, raw, z, added = read_view(root, row)
        mask = silhouette(z.shape, polygon)
        covered = mask & np.isfinite(raw) & (raw > 0.3) & (raw < 160)
        layer = initialize(
            cam, rgb, np.where(covered, raw, np.nan), 1, i, max_depth_m=160
        )
        # Observation pixels are integers on Camera.project. The CPU and WebGL sample at +0.5.
        # Retain the calibrated rays and original colors in world space.
        layer.opacity[:] = 0.94
        own = lucid.new_layer(cam, rgb, z, np.isfinite(z), i)
        distance, _ = cKDTree(added).query(own.means)
        clouds = {
            "own": own,
            "accepted": own.take(distance < 1e-5),
            "voxel_own": initial.take(initial.sources == i),
            "all_fused": initial,
            "all_baked": cloud,
        }
        obs = {key: render(c, cam) for key, c in clouds.items()}
        trace = {key: metrics(v, rgb, raw, covered) for key, v in obs.items()}
        cut = free_space_conflicts(cloud, cam, covered, raw)
        keep &= ~cut
        diagnostics[name] = {
            "target": row["target"],
            "silhouette": int(mask.sum()),
            "usable_observation": int(covered.sum()),
            "median_observed_depth_m": float(np.median(raw[covered])),
            "fullres_added": len(layer),
            "contradicting_splats": int(cut.sum()),
            "stages": trace,
        }
        stages.append(
            (
                name,
                [
                    rgb,
                    obs["own"].rgb,
                    obs["accepted"].rgb,
                    obs["all_fused"].rgb,
                    obs["all_baked"].rgb,
                ],
            )
        )
        anchors[name] = (row, cam, rgb, raw, covered, layer)
        print(name, trace, flush=True)
    fixed = cloud.take(keep)
    for *_, layer in anchors.values():
        fixed = fixed.append(layer)
    checked = []
    if mode == "guarded":
        restore, checked = restore_other_views(root, rows, anchors, cloud, fixed, keep)
    elif mode == "add":
        restore = ~keep
    else:
        restore = np.zeros(len(cloud), bool)
    if restore.any():
        keep |= restore
        fixed = fixed.append(cloud.take(restore))
    dest = output / "world.npz"
    save_world(dest, fixed, sky)
    # All evaluations and the viewer use the reloaded exported 3D scene.
    fixed = load_world(dest)[0]
    for name, (row, cam, rgb, raw, mask, layer) in anchors.items():
        a, b = render(cloud, cam), render(fixed, cam)
        diagnostics[name]["stages"]["protected"] = metrics(b, rgb, raw, mask)
        overlay = rgb.copy()
        contours, _ = cv2.findContours(
            mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 191, 59), 1)
        comparisons.append((name, [overlay, a.rgb, b.rgb]))
        rec = diagnostics[name]["other_poses"] = {}
        right = cam.pose.basis[1]
        for shift in [-0.75, 0.75]:
            test = patrol.camera(
                [*(np.array(row["pose"][:2]) + right * shift), row["pose"][2]]
            )
            proxy, depth = projected_target(layer, test)
            orig, fix = render(cloud, test), render(fixed, test)
            valid = np.isfinite(depth)
            rec[str(shift)] = {
                k: metrics(o, proxy, depth, valid)
                for k, o in (("before", orig), ("after", fix))
            }
            lateral.append((f"{name} {shift:+.2f}m", [proxy, orig.rgb, fix.rgb]))
        # The image at the other yaw exists on disk. For translation use the closest distinct
        # station targeted at the same landmark with source texels in its field of view.
        others = [r for r in rows if r["id"] != name and r["target"] == row["target"]]
        for category, candidates in [
            ("same_center_rgb", [r for r in others if r["camera"] == row["camera"]]),
            (
                "translated_rgb",
                sorted(
                    [r for r in others if r["camera"] != row["camera"]],
                    key=lambda r: np.linalg.norm(
                        np.subtract(row["pose"][:2], r["pose"][:2])
                    ),
                ),
            ),
        ]:
            for r in candidates:
                test = patrol.camera(r["pose"])
                _, depth = projected_target(layer, test)
                independently_drawn, measured, _, _ = read_view(root, r)
                valid = np.isfinite(depth) & np.isfinite(measured)
                if valid.sum() < 100:
                    continue
                orig, fix = render(cloud, test), render(fixed, test)
                rec[category] = {
                    "id": r["id"],
                    "baseline_m": float(
                        np.linalg.norm(np.subtract(row["pose"][:2], r["pose"][:2]))
                    ),
                    **{
                        k: metrics(o, independently_drawn, measured, valid)
                        for k, o in (("before", orig), ("after", fix))
                    },
                }
                break
    make_figure(
        stages,
        [
            "SDXL",
            "Own RGB-D",
            "After evidence vote",
            "Fused, all cameras",
            "After 3DGS fit",
        ],
        output / "stages.png",
    )
    make_figure(
        comparisons,
        ["Observed surface", "DA2 world", "With protected surfaces"],
        output / "buildings.png",
    )
    make_figure(
        lateral,
        ["Reprojected texels", "DA2 world", "With protected surfaces"],
        output / "translation.png",
    )
    route = []
    for name, pose in patrol.read(patrol.OUT / "plan.json")["inspection"]:
        camera = patrol.camera(pose)
        a, b = render(cloud, camera), render(fixed, camera)
        old, new = a.supported, b.supported
        route.append(
            {
                "pose": name,
                "old": int(old.sum()),
                "new": int(new.sum()),
                "lost": int((old & ~new).sum()),
                "gained": int((~old & new).sum()),
            }
        )
    payload = json.loads(
        re.search(
            r'<script type="application/json" id="town-data">(.*?)</script>',
            (root / "viewer.html").read_text(),
            re.DOTALL,
        )[1]
    )
    payload.update(
        scenes={
            "initial": encode_world(root / "world.npz"),
            "baked": encode_world(dest),
        },
        title="항구 · 건물 표면 비교",
        sceneLabels={"initial": "기존 DA2", "baked": "건물 표면 보존"},
        referenceGallery="../index.html",
    )
    write_viewer(payload, output / "viewer.html")
    write_report(
        output / "results.json",
        {
            "input_sha256": digest(root / "world.npz"),
            "result_sha256": digest(dest),
            "polygons": polygons,
            "before": len(cloud),
            "removed": int((~keep).sum()),
            "mode": mode,
            "restored": int(restore.sum()),
            "guard_reference_ids": checked,
            "after": len(fixed),
            "anchors": diagnostics,
            "route": route,
            "route_totals": {
                k: sum(r[k] for r in route) for k in ("old", "new", "lost", "gained")
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=lucid.OUT / "map-first-da2")
    p.add_argument(
        "--polygons",
        type=Path,
        help="reference IDs mapped to pixel-space silhouette vertices",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--mode", choices=("carve", "guarded", "add"), default="carve")
    args = p.parse_args()
    run(
        args.root,
        patrol.read(args.polygons) if args.polygons else ANCHORS,
        args.output
        or args.root
        / (
            "building-surfaces"
            if args.mode == "carve"
            else "building-surfaces-" + args.mode
        ),
        args.mode,
    )

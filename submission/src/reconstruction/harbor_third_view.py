"""Trace frozen harbor pixels, aim one additional camera, and fuse corroborated RGB-D."""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .harbor_depth_feedback import (
    aligned_depths,
    composite_sky,
    guard_old_views,
    load_parent,
    previous_sky,
)
from .harbor_disocclusion import protected_footprints, route_pose, sky_layer
from .harbor_wall_stereo import (
    fit_views,
    projections,
    read_views,
    reciprocal_cloud,
    stereo_sweep,
)
from .initial_world import FAR_M, viewer
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY, guide_image, holes

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "runs/experiment-04"
PAIR = ROOT / "harbor-wall-stereo"
OUT = ROOT / "harbor-wall-third"
PLAN = PROJECT / "docs/experiment-04/harbor-s00-s01-plan.json"
PARENT = ROOT / "hypersim-disocclusion/harbor-repaired"
TIMES = (0.0, 0.595, 1.19, 1.3925, 1.595, 1.7975, 2.0)


def load():
    meta, start, end, parent = load_parent(SimpleNamespace(parent=PARENT, plan=PLAN))
    _, views = read_views(SimpleNamespace(inputs=PAIR / "inputs", plan=PLAN))
    base = PAIR / "evaluation/joint/world.npz"
    if (
        digest(base)
        != json.loads((PAIR / "evaluation/comparison.json").read_text())["cases"]["joint"]["world_sha256"]
    ):
        raise ValueError("Original two-view state changed")
    two = load_world(base)[0]
    ref = camera_at(*meta["pose"])
    original = render(parent, ref)
    roi = ~original.supported
    roi[:, 55:] = False
    remain = roi & ~render(two, ref).supported
    for actual, name in ((roi, "frozen-holes"), (roi & ~remain, "joint-filled")):
        if not np.array_equal(actual, cv2.imread(str(PAIR / "evaluation" / (name + ".png")), 0) > 0):
            raise ValueError("Reference pixel coordinates differ")
    cams = [camera_at(*start), camera_at(*end)]
    anchors = [(c, render(parent, c)) for c in cams]
    return meta, start, end, parent, two, ref, original, roi, remain, views, anchors


def pair_layer(views, colors, priors, ref, roi, anchors):
    common = {"views": views, "colors": colors, "ref": ref, "roi": roi, "anchors": anchors}
    maps = [stereo_sweep(i, 1 - i, priors=priors, **common) for i in range(2)]
    cloud, info = reciprocal_cloud(depths=maps, **common)
    raw, raw_info = reciprocal_cloud(depths=priors, **common)
    if raw is not None:
        if cloud is None:
            cloud = raw
        else:
            ids = [projections(views[0][0], layer.means)[1] for layer in (cloud, raw)]
            ids = [xy[:, 1] * ref.width + xy[:, 0] for xy in ids]
            cloud = cloud.append(raw.take(~np.isin(ids[1], ids[0])))
    info["raw_pairs"] = raw_info["reciprocal_pairs"]
    return cloud, info


def lookup(cam, mask, points):
    _, xy, z, inside = projections(cam, points)
    return inside & mask[xy[:, 1], xy[:, 0]], xy, z


def sightlines(points, anchors):
    safe = np.ones(len(points), bool)
    for cam, obs in anchors:
        seen, xy, z = lookup(cam, obs.supported, points)
        old = obs.depth[xy[:, 1], xy[:, 0]]
        safe &= ~seen | (z > old + np.maximum(0.05, 0.025 * old))
    return safe


def diagnose_and_aim():
    meta, _, _, parent, two, ref, _, roi, rem, views, anchors = load()
    OUT.mkdir(parents=True, exist_ok=True)
    colors, priors = fit_views(views, PAIR / "joint")
    # Counterfactuals use the identical image pair, cost and reciprocal thresholds.
    cover = np.zeros_like(rem)
    for old in (anchors, []):
        cloud, _ = pair_layer(views, colors, priors, ref, roi, old)
        if cloud is not None:
            cover |= render(parent.append(cloud), ref).supported & rem
    y, x = np.nonzero(rem)
    rays = ref.rays()[y, x]
    eye = optical_center(ref)
    planes = 1 / np.linspace(1 / 0.31, 1 / (FAR_M - 0.1), 768)
    # Keep plausible reference rays for active camera planning, without ground truth.
    common = np.zeros(len(y), bool)
    safe_common = common.copy()
    samples, ray_ids = [], []
    for z in planes:
        pts = eye + rays * z
        seen = [lookup(cam, mask, pts)[0] for cam, _, mask, _ in views]
        both = seen[0] & seen[1]
        safe = sightlines(pts, anchors)
        common |= both
        safe_common |= both & safe
        usable = (seen[0] | seen[1]) & safe
        idx = np.flatnonzero(usable)
        samples.append(pts[idx].astype(np.float32))
        ray_ids.append(idx)
    # Give direct counterfactual recovery priority over ray-center approximations.
    labels = np.zeros_like(rem, dtype=np.uint8)
    protected = cover[y, x] | (common & ~safe_common)
    labels[y, x] = np.where(protected, 3, np.where(~common, 1, 2))
    counts = np.bincount(labels[rem], minlength=4)[1:].tolist()
    bands = [int(rem[k : k + 60].sum()) for k in range(0, ref.height, 60)]
    lo = int(np.argmax(bands)) * 60
    n, _, stats, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), connectivity=8)
    biggest = stats[1:][np.argmax(stats[1:, 4])].tolist() if n > 1 else []
    report = {
        "remaining": int(rem.sum()),
        "counts": {
            "no_shared_edit": counts[0],
            "no_depth_photo_reciprocal_support": counts[1],
            "wall_or_footprint_guard": counts[2],
        },
        "counterfactual_guard_recovery": int(cover.sum()),
        "guard_only_at_ray_center": int((protected & ~cover[y, x]).sum()),
        "bands_60px": bands,
        "selected_rows": [lo, lo + 59],
        "largest_component_xywh_area": biggest,
        "depth_range_m": [float(planes[0]), float(planes[-1])],
        "inverse_depth_planes": len(planes),
    }
    write_report(OUT / "diagnosis.json", report)
    np.savez_compressed(OUT / "trace.npz", remaining=rem, reason=labels)
    print(report, flush=True)
    sample = np.concatenate(samples)
    ids = np.concatenate(ray_ids)
    # Score on the largest fixed-height band first; retain all residuals in the final mask.
    sky = previous_sky(PARENT, meta)
    candidates = []
    best = None
    focus = (y >= lo) & (y < lo + 60)
    if not np.any(focus[ids]):
        raise ValueError("Band has no geometrically verifiable rays")
    focus_pts = sample[focus[ids]]
    aim = np.median(focus_pts, axis=0)
    for side, forward in (
        (0, 0),
        (0.12, 0),
        (-0.12, 0),
        (0.40, 0),
        (-0.40, 0),
        (0.65, 0),
        (-0.65, 0),
        (0.35, 0.30),
        (-0.35, 0.30),
        (0, -0.35),
    ):
        pos = eye + side * ref.world_to_camera[0, :3] + forward * ref.world_to_camera[2, :3]
        yaw = np.rad2deg(np.arctan2(aim[2] - pos[2], aim[0] - pos[0]))
        pose = [float(pos[0]), float(pos[2]), float(yaw)]
        cam = camera_at(*pose)
        obs = render(two, cam)
        rgba, _ = sky_layer(cam, [sky])
        eligible = holes(obs) & (rgba[..., 3] == 0)
        valid, xy, _ = lookup(cam, eligible, sample)
        visible = np.bincount(ids[valid], minlength=len(y)) > 0
        score = (int((visible & focus).sum()), int(visible.sum()))
        candidates.append(
            {
                "pose": pose,
                "side_m": side,
                "forward_m": forward,
                "band_rays": score[0],
                "total_rays": score[1],
            }
        )
        if best is None or score > best[0]:
            area = np.zeros_like(eligible, np.uint8)
            xx, yy = xy[valid].T
            area[yy, xx] = 1
            mask = eligible & (cv2.dilate(area, np.ones((7, 7), np.uint8)) > 0)
            best = score, pose, cam, obs, rgba, mask
    _, pose, cam, obs, rgba, mask = best
    rgb = composite_sky(cam, obs, rgba)
    guide = guide_image(replace(obs, rgb=rgb, supported=obs.supported | (rgba[..., 3] > 0)), mask)
    # Project the frozen pair into C's edit as an RGB guide; select the nearest estimate at collisions.
    pts, values = [], []
    for (a, _, edit, _), color, z in zip(views, colors, priors, strict=True):
        ok = edit & np.isfinite(z) & (z > 0.3) & (z < FAR_M)
        pts.append(optical_center(a) + a.rays()[ok] * z[ok, None])
        values.append(color[ok])
    valid, pix, dz = lookup(cam, mask, np.concatenate(pts))
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(dz[idx], kind="stable")]
    _, first = np.unique(pix[idx, 1] * cam.width + pix[idx, 0], return_index=True)
    idx = idx[first]
    guide[pix[idx, 1], pix[idx, 0]] = np.concatenate(values)[idx]
    inputs = OUT / "inputs"
    inputs.mkdir(exist_ok=True)
    path = inputs / "condition.npz"
    np.savez_compressed(
        path,
        guide=guide,
        edit=mask,
        rgb=rgb,
        depth=obs.depth,
        supported=obs.supported,
        alpha=obs.alpha,
        pose=pose,
    )
    write_report(
        inputs / "prepare.json",
        {
            "plan_sha256": digest(PLAN),
            "condition_sha256": digest(path),
            "pose": pose,
            "seed_index": 2,
            "edit_pixels": int(mask.sum()),
            "transferred_guide_pixels": len(idx),
            "candidates": candidates,
            "selected_rows": [lo, lo + 59],
        },
    )
    print("selected", pose, int(mask.sum()), len(idx), flush=True)


def detail():
    """Separate prior-depth incompatibility from later appearance and reciprocal checks."""
    _, _, _, parent, _, ref, _, roi, _rem, views, anchors = load()
    colors, priors = fit_views(views, PAIR / "joint")
    labels = np.load(OUT / "trace.npz")["reason"]
    y, x = np.nonzero(labels == 2)
    rays = ref.rays()[y, x]
    origin = optical_center(ref)
    possible = np.zeros(len(y), bool)
    comparable = possible.copy()
    for z in 1 / np.linspace(1 / 0.31, 1 / (FAR_M - 0.1), 768):
        pts = origin + rays * z
        safe = sightlines(pts, anchors)
        both = safe.copy()
        finite = safe.copy()
        for (cam, _, mask, _), prior in zip(views, priors, strict=True):
            seen, xy, pz = lookup(cam, mask, pts)
            estimate = prior[xy[:, 1], xy[:, 0]]
            valid = seen & np.isfinite(estimate) & (estimate > 0.3) & (estimate < FAR_M)
            finite &= valid
            both &= valid & (pz >= estimate / 1.5) & (pz <= estimate * 1.5)
        possible |= both
        comparable |= finite
    # Isolate the constraint that forbids spill into unsupported pixels outside the edit.
    layer, _ = pair_layer(views, colors, priors, ref, roi, anchors)
    wall_only = guard_old_views(
        layer,
        [(str(i), v[0], v[1]) for i, v in enumerate(views)]
        + [(str(i), c, obs) for i, (c, obs) in enumerate(anchors)]
        + [("ref", ref, render(parent, ref))],
    )
    boundaries = render(parent.append(wall_only), ref).supported & (labels == 3)
    f = OUT / "diagnosis.json"
    report = json.loads(f.read_text())
    report["matching_detail"] = {
        "missing_joint_finite_DA3": int((~comparable).sum()),
        "outside_one_or_both_depth_envelopes": int((comparable & ~possible).sum()),
        "within_envelopes_no_final_match_support": int(possible.sum()),
    }
    report["guard_detail"] = {
        "would_fill_allowing_only_spill_outside_edit": int(boundaries.sum()),
        "other_guard_or_combined": int((labels == 3).sum() - boundaries.sum()),
    }
    write_report(f, report)


def depth(model_path):
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    with np.load(OUT / "inputs/condition.npz") as f:
        cam = camera_at(*f["pose"])
        img = read_rgb(OUT / "control/used.png")
        if not np.array_equal(img[~f["edit"]], f["rgb"][~f["edit"]]):
            raise ValueError("Locked RGB changed")
    model = DepthAnything3.from_pretrained(str(model_path), local_files_only=True).eval().to("cpu")
    raw, aux = estimate_one(model, img, cam, with_aux=True)
    np.savez_compressed(
        OUT / "control/depth.npz", raw=raw, sky=aux["sky"], rgb_sha256=digest(OUT / "control/used.png")
    )


def compare():
    from .town_memory import Projection

    meta, start, end, parent, two, ref, _, roi, rem, views, _ = load()
    colors, priors = fit_views(views, PAIR / "joint")
    with np.load(OUT / "inputs/condition.npz") as f, np.load(OUT / "control/depth.npz") as d:
        obs = Projection(*(f[k] for k in ("rgb", "depth", "alpha", "supported")))
        cam = camera_at(*f["pose"])
        third_pose = f["pose"].tolist()
        views.append((cam, obs, f["edit"], f["guide"]))
        img = read_rgb(OUT / "control/used.png")
        if digest(OUT / "control/used.png") != d["rgb_sha256"].item():
            raise ValueError("Depth does not correspond to C")
        z, _ = aligned_depths(np.where(d["sky"] > 0.5, np.nan, d["raw"]), img, obs, f["edit"])
        colors.append(img)
        priors.append(z["disparity"])
    cams = {str(t): camera_at(*route_pose(start, end, t)) for t in TIMES}
    cams.update({f"camera-{i}": v[0] for i, v in enumerate(views)})
    before = {k: render(two, c) for k, c in cams.items()}
    guard = [(k, c, before[k]) for k, c in cams.items()]
    anchors = [(cams[k], before[k]) for k in ("0.0", "2.0")]
    layer = two.take(slice(0, 0))
    info = {}
    for i in (0, 1):
        ix = [i, 2]
        pair = [views[j] for j in ix]
        new, stats = pair_layer(pair, [colors[j] for j in ix], [priors[j] for j in ix], ref, rem, anchors)
        if new is not None:
            for c, obs, mask, _ in pair:
                if len(new):
                    new = new.take(protected_footprints(new, c, mask, obs))
            new = guard_old_views(new, guard)
            # Each C source pixel can add one surface.
            if len(layer):
                ids = [projections(views[2][0], v.means)[1] for v in (layer, new)]
                a, b = [xy[:, 1] * ref.width + xy[:, 0] for xy in ids]
                new = new.take(~np.isin(b, a))
            layer = layer.append(new)
        stats["accepted"] = len(new) if new is not None else 0
        info[str(i) + "-2"] = stats
    world = two.append(layer)
    dest = OUT / "world.npz"
    save_world(dest, world, SKY)
    world = load_world(dest)[0]
    if any(not np.array_equal(v, getattr(world, k)[: len(two)]) for k, v in vars(two).items()):
        raise ValueError("Two-view parameters changed")
    checks = {}
    now = render(world, ref)
    additional = rem & now.supported
    protect = lambda a, b: int(
        (a.supported & b.supported & (a.depth - b.depth > np.maximum(0.05, 0.025 * a.depth))).sum()
    )
    for k, c in cams.items():
        cur = now if k == "1.19" else render(world, c)
        a = before[k]
        org = render(parent, c)
        checks[k] = {
            "old_rays": int(a.supported.sum()),
            "new_foreground_vs_two": protect(a, cur),
            "new_foreground_vs_original": protect(org, cur),
            "lost_support": int((a.supported & ~cur.supported).sum()),
        }
        if k == "1.19":
            left = a.supported.copy()
            left[:, 55:] = False
            checks[k]["left_rgb_delta_over_8_vs_two"] = int(
                (left & (np.abs(cur.rgb.astype(int) - a.rgb).max(2) > 8)).sum()
            )
    trace = np.load(OUT / "trace.npz")["reason"]
    band = json.loads((OUT / "diagnosis.json").read_text())["selected_rows"]
    rgba, backdrop = sky_layer(ref, [previous_sky(PARENT, meta)])
    save_rgb(OUT / "three.png", composite_sky(ref, now, rgba))
    cv2.imwrite(str(OUT / "additional.png"), additional.astype(np.uint8) * 255)
    write_report(
        OUT / "comparison.json",
        {
            "roi": int(roi.sum()),
            "two_filled": int((roi & ~rem).sum()),
            "three_filled": int((roi & now.supported).sum()),
            "additional": int(additional.sum()),
            "remaining": int((roi & ~now.supported).sum()),
            "band_additional": int(additional[band[0] : band[1] + 1].sum()),
            "additional_by_reason": np.bincount(trace[additional], minlength=4)[1:].tolist(),
            "pairs": info,
            "checks": checks,
            "world_sha256": digest(dest),
        },
    )
    shutil.copyfile(PARENT / "sky-layer.npz", OUT / "sky-layer.npz")
    previous = json.loads((PAIR / "evaluation/joint/completion.json").read_text())
    write_report(
        OUT / "completion.json",
        {
            **previous,
            "parent_sha256": previous["world_sha256"],
            "world_sha256": digest(dest),
            "added": len(layer),
            "prior_poses": [*previous["prior_poses"], third_pose],
        },
    )
    scenes = {"두 시점": PAIR / "evaluation/joint/world.npz", "세 시점": dest}
    viewer(
        OUT / "viewer.html",
        start,
        end,
        camera_at(*start),
        scenes,
        initial_time=1.19,
        sky_layers=dict.fromkeys(scenes, backdrop),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "detail", "estimate", "compare"])
    p.add_argument("--da3", type=Path)
    args = p.parse_args()
    if args.stage == "prepare":
        diagnose_and_aim()
    elif args.stage == "detail":
        detail()
    elif args.stage == "estimate":
        depth(args.da3)
    else:
        compare()

"""Retarget paired inpainting to a fixed set of unsupported harbor pixels."""

import argparse
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_learned_preview as preview
from . import harbor_wall_stereo as pair
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .harbor_depth_feedback import aligned_depths, composite_sky, guard_old_views
from .harbor_disocclusion import protected_footprints, route_pose, sky_layer
from .harbor_preview_fusion import compare
from .harbor_third_view import PAIR, PLAN, ROOT, TIMES, pair_layer
from .keyframe_mask import optical_center
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY, guide_image
from .town_viewer import encode_world, write_viewer

BASE = preview.DEST
OUT = ROOT / "harbor-corner-retarget"
INPUT = OUT / "inputs"
GEN = OUT / "joint"
read = preview.read
args = SimpleNamespace(
    inputs=INPUT,
    generated=GEN,
    output=GEN,
    plan=PLAN,
    control=preview.bench.CONTROL,
    adapter=preview.bench.ADAPTER,
    sdxl=preview.PUBLIC / "sdxl-base-1.0",
    da3=preview.PUBLIC / "DA3METRIC-LARGE",
    mode="joint",
    device="mps",
)


def scene():
    log = read(BASE / "world.json")
    if digest(BASE / "world.npz") != log["world_sha256"] or digest(BASE / "sky.npz") != log["sky_sha256"]:
        raise ValueError("Baseline world changed")
    cloud = load_world(BASE / "world.npz")[0]
    a, b, c = [p[1:] for p in read(PLAN)["anchors"][:3]]
    ref = camera_at(*route_pose(a, b, 1.19))
    obs = render(cloud, ref)
    roi = (cv2.imread(str(PAIR / "evaluation/frozen-holes.png"), 0) > 0) & ~obs.supported
    if roi.sum() != 2932:
        raise ValueError("Reference ROI changed")
    with np.load(BASE / "sky.npz") as f:
        rgba = f["rgba"]
        cam = replace(camera_at(*b, size=rgba.shape[1::-1]), intrinsic=f["k"])
        np.testing.assert_allclose(cam.world_to_camera, f["world_to_camera"])
    return cloud, ref, roi, (cam, rgba[..., :3], rgba[..., 3] > 0), (a, b, c)


def edit_hits(cam, obs, mask, points):
    _, xy, z, inside = pair.projections(cam, points)
    x, y = xy.T
    return inside & mask[y, x] & (~obs.supported[y, x] | (z <= obs.depth[y, x] * 1.025 + 0.05)), xy, z


def prepare():
    world, ref, roi, sky, _ = scene()
    INPUT.mkdir(parents=True, exist_ok=True)
    before = render(world, ref)
    rays = ref.rays()[roi]
    origin = optical_center(ref)
    # The adjacent wall supplies only a camera-planning scale, never a fused depth.
    _, links = cv2.distanceTransformWithLabels(
        (~before.supported).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.zeros(links.max() + 1)
    nearest[links[before.supported]] = before.depth[before.supported]
    near = np.clip(nearest[links[roi]], 0.5, 130)
    scales = np.geomspace(0.7, 3.2, 21)
    probes = np.clip(near[:, None] * scales, 0.31, 198)
    points = (origin + rays[:, None] * probes[..., None]).reshape(-1, 3)
    aim = np.median(origin + rays * (near * 1.35)[:, None], axis=0)
    candidates = []
    for forward in (-0.25, 0, 0.25):
        for shift in (-0.75, -0.40, -0.18, 0, 0.18, 0.40, 0.75):
            pos = origin + shift * ref.world_to_camera[0, :3] + forward * ref.world_to_camera[2, :3]
            yaw = np.rad2deg(np.arctan2(aim[2] - pos[2], aim[0] - pos[0]))
            pose = [float(pos[0]), float(pos[2]), float(yaw)]
            cam = camera_at(*pose)
            obs = render(world, cam)
            rgba = sky_layer(cam, [sky])[0]
            editable = ~obs.supported & (rgba[..., 3] == 0)
            hit, _, _ = edit_hits(cam, obs, editable, points)
            candidates.append((pose, cam, hit.reshape(probes.shape)))
    best = None
    ranks = []
    for i, j in combinations(range(len(candidates)), 2):
        a, b = candidates[i], candidates[j]
        baseline = np.linalg.norm(optical_center(a[1]) - optical_center(b[1]))
        if not 0.18 <= baseline <= 0.85:
            continue
        common = a[2] & b[2]
        # Prefer shared depths with triangulable parallax; require distinct camera centers.
        delta = optical_center(a[1]) - optical_center(b[1])
        transverse = np.linalg.norm(np.cross(rays, delta), axis=1) / np.linalg.norm(rays, axis=1)
        disparity = ref.focal * transverse[:, None] / probes
        useful = common & (disparity >= 2) & (disparity <= 48)
        score = (int(useful.any(1).sum()), int(common.any(1).sum()), int(useful.sum()))
        ranks.append({"pair": [i, j], "score": score, "baseline_m": float(baseline)})
        if best is None or score > best[0]:
            best = score, i, j, common, useful
    score, i, j, common, useful = best
    ix = np.where(useful.any(1)[:, None], useful, common)
    # One representative depth per target ray to couple the editable latent grids.
    column = np.argmin(np.where(ix, abs(np.log(scales / 1.3)), np.inf), axis=1)
    proxies = (origin + rays * probes[np.arange(len(rays)), column, None])[ix.any(1)]
    summaries, cams, masks = [], [], []
    for n, idx in enumerate((i, j)):
        pose, cam, _ = candidates[idx]
        obs = render(world, cam)
        rgba = sky_layer(cam, [sky])[0]
        rgb = composite_sky(cam, obs, rgba)
        eligible = ~obs.supported & (rgba[..., 3] == 0)
        hit, xy, _ = edit_hits(cam, obs, eligible, points[common.ravel()])
        patch = np.zeros(eligible.shape, np.uint8)
        x, y = xy[hit].T
        patch[y, x] = 1
        edit = eligible & (cv2.dilate(patch, np.ones((25, 25), np.uint8)) > 0)
        guide = guide_image(replace(obs, rgb=rgb, supported=obs.supported | (rgba[..., 3] != 0)), edit)
        path = INPUT / f"view-{n}.npz"
        np.savez_compressed(
            path,
            rgb=rgb,
            depth=obs.depth,
            alpha=obs.alpha,
            supported=obs.supported,
            pose=pose,
            edit=edit,
            guide=guide,
        )
        cams.append(cam)
        masks.append(edit)
        summaries.append({"pose": pose, "edit_pixels": int(edit.sum()), "sha256": digest(path)})
    grid, valid = pair.latent_correspondences(cams, masks, proxies)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("No two-way latent correspondences")
    np.savez_compressed(INPUT / "coupling.npz", grid=grid, valid=valid)
    np.savez_compressed(OUT / "roi.npz", mask=roi)
    write_report(
        INPUT / "prepare.json",
        {
            "world_sha256": digest(BASE / "world.npz"),
            "plan_sha256": digest(PLAN),
            "roi_sha256": digest(OUT / "roi.npz"),
            "views": summaries,
            "coupling_sha256": digest(INPUT / "coupling.npz"),
            "linked_latent_cells": valid.sum(axis=(1, 2)).tolist(),
            "poses": [row[0] for row in candidates],
            "ranked_pairs": sorted(ranks, key=lambda r: r["score"], reverse=True),
            "chosen": [i, j],
            "success": "positive new 3D support in frozen ROI, zero newly foreground or lost supported pixels at all checked poses",
        },
    )
    print("Selected views", summaries, score, flush=True)


def visibility(ref, roi, views, priors):
    rays = ref.rays()[roi]
    origin = optical_center(ref)
    bits = np.zeros((3, len(rays)), bool)
    # Combine inverse-depth and log-depth samples to cover both close and distant surfaces.
    planes = np.unique(np.r_[1 / np.linspace(1 / 0.31, 1 / 199.9, 512), np.geomspace(0.31, 199.9, 512)])
    for depth in planes:
        points = origin + rays * depth
        valid = np.ones((3, len(rays)), bool)
        for (cam, obs, edit, _), prior in zip(views, priors, strict=True):
            sees, xy, z = edit_hits(cam, obs, edit, points)
            val = prior[xy[:, 1], xy[:, 0]]
            has = sees & np.isfinite(val) & (val > 0.3) & (val < 200)
            valid &= np.stack([sees, has, has & (z >= val / 1.5) & (z <= val * 1.5)])
        bits |= valid
    result = np.zeros((3, *roi.shape), bool)
    result[:, roi] = bits
    return result


def added(world, layer, ref, roi):
    if layer is None or not len(layer):
        return np.zeros_like(roi)
    return render(world.append(layer), ref).supported & roi


def partition(roi, stages):
    left = roi.copy()
    rows = {}
    labels = np.zeros(roi.shape, np.uint8)
    for idx, (name, mask) in enumerate(stages, 1):
        selected = mask & left
        labels[selected] = idx
        rows[name] = int(selected.sum())
        left &= ~selected
    if left.any() or sum(rows.values()) != int(roi.sum()):
        raise ValueError("Unclassified target rays")
    return rows, labels


def check_cameras(world, poses):
    p0, p1, p2 = poses
    cams = {f"path-{t:g}": camera_at(*route_pose(p0, p1, t)) for t in TIMES}
    for t in (0.5, 1, 1.5, 2):
        cams[f"path-{2 + t:g}"] = camera_at(*route_pose(p1, p2, t))
    history = read(preview.PARENT / "completion.json")["prior_poses"]
    cams.update({f"history-{j}": camera_at(*p) for j, p in enumerate(history[3:])})
    for j in range(4):
        cams[f"B2-view-{j}"] = preview.read_condition(BASE, j)[0]
    return [(k, c, render(world, c)) for k, c in cams.items()]


def finish():
    cloud, ref, roi, sky, poses = scene()
    meta, views = pair.read_views(args)
    if meta["world_sha256"] != digest(BASE / "world.npz") or not np.array_equal(
        np.load(OUT / "roi.npz")["mask"], roi
    ):
        raise ValueError("Inpainting input geometry changed")
    colors, priors = pair.fit_views(views, GEN)
    shared, finite, envelope = visibility(ref, roi, views, priors)
    guards = check_cameras(cloud, poses)
    guards.extend((f"retarget-{j}", v[0], render(cloud, v[0])) for j, v in enumerate(views))
    # A foreground hypothesis can win the matching cost and then fail the wall guard.
    # Also search with the historical sightlines active, using the same matching tolerances.
    witnesses = [
        (cam, obs)
        for name, cam, obs in guards
        if name in ("path-0", "path-2", "path-4", "history-0", "history-1", "B2-view-3")
    ]
    local = []
    for j, (_, obs, edit, _) in enumerate(views):
        with np.load(GEN / f"depth-{j}.npz") as f:
            maps, _ = aligned_depths(np.where(f["sky"] > 0.5, np.nan, f["raw"]), colors[j], obs, edit)
        local.append(maps["local"])
    shared_local, finite_local, envelope_local = visibility(ref, roi, views, local)
    shared |= shared_local
    finite |= finite_local
    envelope |= envelope_local
    layer = cloud.take(slice(0, 0))
    raw_support = np.zeros_like(roi)
    edit_support = np.zeros_like(roi)
    searches = {}
    used = np.zeros(views[0][2].shape, bool)
    for label, depths, anchors in (
        ("disparity", priors, []),
        ("wall_aware_disparity", priors, witnesses),
        ("wall_aware_local", local, witnesses),
    ):
        raw, info = pair_layer(views, colors, depths, ref, roi, anchors)
        trial = raw if raw is not None else cloud.take(slice(0, 0))
        raw_support |= added(cloud, trial, ref, roi)
        counts = [len(trial)]
        for cam, obs, mask, _ in views:
            if len(trial):
                trial = trial.take(protected_footprints(trial, cam, mask, obs))
        edit_support |= added(cloud, trial, ref, roi)
        counts.append(len(trial))
        trial = guard_old_views(trial, guards)
        counts.append(len(trial))
        _, xy, _, ok = pair.projections(views[0][0], trial.means)
        ids = np.flatnonzero(ok & ~used[xy[:, 1], xy[:, 0]])
        _, first = np.unique(xy[ids, 1] * used.shape[1] + xy[ids, 0], return_index=True)
        ids = ids[first]
        used[xy[ids, 1], xy[ids, 0]] = True
        layer = layer.append(trial.take(ids))
        searches[label] = {
            "gaussians_before_edit_after_edit_after_wall": counts,
            "new_unique_gaussians": len(ids),
            "total_filled": int(added(cloud, layer, ref, roi).sum()),
            "matching": info,
        }
        print(label, searches[label], flush=True)
    geometry_only = OUT / "depth-guarded.npz"
    save_world(geometry_only, cloud.append(layer), SKY)
    geometry_fill = added(cloud, layer, ref, roi)
    rgba, _ = sky_layer(ref, [sky])
    ref_old = render(cloud, ref)
    old_im = composite_sky(ref, ref_old, rgba)
    left = ref_old.supported.copy()
    left[:, 55:] = False
    alpha = np.array([render(layer.take([i]), ref).alpha for i in range(len(layer))])
    keep = np.ones(len(layer), bool)
    # A splat behind a translucent old wall can still tint it. Drop the strongest
    # contributor at changed old pixels, then re-render the actual composite.
    first_change = None
    while True:
        probe = render(cloud.append(layer.take(keep)), ref)
        delta = np.abs(composite_sky(ref, probe, rgba).astype(int) - old_im.astype(int)).max(2)
        changed = left & (delta > 8)
        if first_change is None:
            first_change = int(changed.sum())
        if not changed.any():
            break
        strength = (alpha[:, changed] * delta[changed]).sum(1)
        strength[~keep] = 0
        if not (strength > 0).any():
            raise ValueError("Wall color change cannot be attributed to an added splat")
        keep[strength.argmax()] = False
    layer = layer.take(keep)
    dest = OUT / "world.npz"
    save_world(dest, cloud.append(layer), SKY)
    restored = load_world(dest)[0]
    if len(restored) != len(cloud) + len(layer) or any(
        not np.array_equal(v, getattr(restored, k)[: len(cloud)]) for k, v in vars(cloud).items()
    ):
        raise ValueError("Existing world changed in serialization")
    observed = render(restored, ref)
    fill = roi & observed.supported
    checks = {name: compare(obs, render(restored, cam)) for name, cam, obs in guards}
    stages = [
        ("filled_3d", fill),
        ("left_wall_color_guard", geometry_fill),
        ("wall_guard", edit_support),
        ("edit_footprint_guard", raw_support),
        ("no_joint_edit_ray", ~shared),
        ("no_joint_finite_depth", ~finite),
        ("no_common_depth_envelope", ~envelope),
        ("no_reciprocal_depth_color_match", roi),
    ]
    reasons, labels = partition(roi, stages)
    np.savez_compressed(
        OUT / "retarget-trace.npz",
        roi=roi,
        shared=shared,
        finite=finite,
        envelope=envelope,
        before_guard=raw_support,
        after_edit_guard=edit_support,
        after_depth_guard=geometry_fill,
        filled=fill,
        reason=labels,
    )
    new_im = composite_sky(ref, observed, rgba)
    save_rgb(OUT / "before.png", old_im)
    save_rgb(OUT / "after.png", new_im)
    marked = new_im.copy()
    marked[roi & ~fill] = np.rint(0.62 * new_im[roi & ~fill] + 0.38 * np.array([200, 79, 48]))
    marked[fill] = [43, 221, 145]
    # Identical reference coordinates. Nearest-neighbor magnification keeps one-pixel gaps visible.
    triptych = np.hstack([im[:, :70] for im in (old_im, new_im, marked)])
    save_rgb(
        OUT / "corner-comparison.png", cv2.resize(triptych, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    )
    _, atlas = sky_layer(sky[0], [sky])
    p0, p1, p2 = poses
    extended_path = read(BASE / "world.json")["route_m"]
    bounds = [
        min(p[1] for p in extended_path) - 1,
        min(p[2] for p in extended_path) - 1,
        max(p[1] for p in extended_path) + 1,
        max(p[2] for p in extended_path) + 1,
    ]
    variants = {
        "old": encode_world(BASE / "world.npz"),
        "depth": encode_world(geometry_only),
        "new": encode_world(dest),
    }
    for variant in variants.values():
        variant["skyLayer"] = atlas
    write_viewer(
        {
            "title": "고대 항구 · 왼쪽 건물 모서리",
            "scenes": variants,
            "sceneLabels": {"old": "보완 전", "depth": "깊이 보호", "new": "깊이·색 보호"},
            "initialScene": "new",
            "initialTime": 1.19,
            "path": extended_path,
            "inspection_seconds": [0, 1.19, 2, 4, 8],
            "inspectionLabels": ["출발", "왼쪽 모서리", "첫 부두", "새 부두", "재방문"],
            "size": [ref.width, ref.height],
            "focal": ref.focal,
            "center": ref.intrinsic[:2, 2].tolist(),
            "eyeY": float(optical_center(ref)[1]),
            "ground_bounds_m": bounds,
            "sidewalks_m": [bounds],
            "buildings": [],
            "background": SKY,
            "mapFar": 200,
            "farPlane": 200,
            "mapTriangles": [],
        },
        OUT / "viewer.html",
    )
    holdout = {}
    for time in np.arange(0.125, 4, 0.25):
        cam = camera_at(*(route_pose(p0, p1, time) if time <= 2 else route_pose(p1, p2, time - 2)))
        holdout[str(time)] = compare(render(cloud, cam), render(restored, cam))
    old_delta = np.abs(new_im.astype(int) - old_im.astype(int)).max(2)[left]
    success = bool(
        fill.any()
        and all(r["new_foreground"] == r["lost_support"] == 0 for r in [*checks.values(), *holdout.values()])
    )
    report = {
        "reference_s": 1.19,
        "resolution": [640, 360],
        "parent": meta["world_sha256"],
        "world_sha256": digest(dest),
        "roi": int(roi.sum()),
        "filled": int(fill.sum()),
        "remaining": int((roi & ~fill).sum()),
        "fused_gaussians": len(layer),
        "depth_only": {
            "filled": int(geometry_fill.sum()),
            "old_left_delta_over_8": first_change,
            "gaussians": len(keep),
        },
        "depth_searches": searches,
        "reasons": reasons,
        "guards": checks,
        "additional_path_checks": holdout,
        "old_supported_left_rgb": {
            "pixels": int(left.sum()),
            "delta_over_8": int((old_delta > 8).sum()),
            "max": int(old_delta.max()),
        },
        "raw_support": int(raw_support.sum()),
        "after_edit_footprint": int(edit_support.sum()),
        "pass": success,
    }
    write_report(OUT / "result.json", report)
    print(success, counts, reasons, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "generate", "depth", "compare", "diagnose"))
    stage = p.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "generate":
        pair.generate(args)
    elif stage == "depth":
        import torch

        torch.set_num_threads(4)
        args.device = "cpu"
        pair.estimate(args)
    elif stage == "diagnose":
        from .harbor_corner_history import diagnose

        diagnose()
    else:
        finish()

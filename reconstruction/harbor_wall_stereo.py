"""Coupled two-view masked SDXL completion and reciprocal RGB-D fusion at the harbor wall."""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize, pixels_at
from .harbor_depth_feedback import (
    aligned_depths,
    composite_sky,
    guard_old_views,
    load_parent,
    previous_sky,
    wall_camera_candidates,
)
from .harbor_disocclusion import route_pose, sky_layer
from .initial_world import FAR_M, viewer
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY, Projection, guide_image, preserved_metrics


def projections(cam, points):
    uv, z = cam.project(points)
    xy, inside = pixels_at(uv, cam)
    return uv, xy, z, inside & (z > 0.30) & (z < FAR_M)


def latent_correspondences(cams, masks, points):
    """Scatter the proxy correspondences into the editable 8x8 latent cells."""
    h, w = masks[0].shape
    lh, lw = h // 8, w // 8
    use = np.ones(len(points), bool)
    uvs = []
    for cam, mask in zip(cams, masks, strict=True):
        uv, xy, _, inside = projections(cam, points)
        use &= inside & mask[xy[:, 1], xy[:, 0]]
        uvs.append((uv + 0.5) / 8 - 0.5)
    gy, gx = np.indices((lh, lw))
    centers = np.stack((gx, gy), axis=-1)
    grids, valid = [], []
    for i in (0, 1):
        source, other = uvs[i][use], uvs[1 - i][use]
        xy = np.clip(np.floor(source + 0.5).astype(int), [0, 0], [lw - 1, lh - 1])
        ids = xy[:, 1] * lw + xy[:, 0]
        n = np.bincount(ids, minlength=lh * lw)
        delta = other - source
        flow = np.stack(
            [np.bincount(ids, weights=d, minlength=lh * lw) / np.maximum(n, 1) for d in delta.T], axis=-1
        )
        dst = centers + flow.reshape(lh, lw, 2)
        target_cells = np.clip(np.floor(dst + 0.5).astype(int), [0, 0], [lw - 1, lh - 1])
        good = (
            (n.reshape(lh, lw) >= 2)
            & masks[i][::8, ::8]
            & masks[1 - i][::8, ::8][target_cells[..., 1], target_cells[..., 0]]
            & (dst >= 0).all(-1)
            & (dst <= [lw - 1, lh - 1]).all(-1)
        )
        grids.append((2 * (dst + 0.5) / [lw, lh] - 1).astype(np.float32))
        valid.append(good)
    return np.stack(grids), np.stack(valid)


def prepare(args):
    meta, _, _, world = load_parent(args)
    sky = previous_sky(args.parent, meta)
    points, choices = wall_camera_candidates(meta, world, sky)
    # Start with exactly the single-view camera used in the previous experiment.
    choices.sort(key=lambda entry: entry[0], reverse=True)
    args.output.mkdir(parents=True, exist_ok=False)
    cams, masks, summaries = [], [], []
    for i, (_, pose, edit, offset) in enumerate(choices):
        cam = camera_at(*pose)
        obs = render(world, cam)
        rgba, _ = sky_layer(cam, [sky])
        rgb = composite_sky(cam, obs, rgba)
        guide = guide_image(replace(obs, rgb=rgb, supported=obs.supported | (rgba[..., 3] > 0)), edit)
        file = args.output / f"view-{i}.npz"
        np.savez_compressed(
            file,
            rgb=rgb,
            depth=obs.depth,
            alpha=obs.alpha,
            supported=obs.supported,
            edit=edit,
            guide=guide,
            pose=pose,
        )
        if i == 0:
            with np.load(args.single / "inputs/condition.npz") as old:
                for key, arr in (("edit", edit), ("rgb", rgb), ("guide", guide), ("depth", obs.depth)):
                    if not np.array_equal(old[key], arr):
                        raise ValueError("The original single-view condition differs: " + key)
        cams.append(cam)
        masks.append(edit)
        summaries.append(
            {"offset_m": offset, "pose": pose, "edit_pixels": int(edit.sum()), "sha256": digest(file)}
        )
    grid, valid = latent_correspondences(cams, masks, points)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("No bidirectional editable latent correspondences")
    np.savez_compressed(args.output / "coupling.npz", grid=grid, valid=valid)
    write_report(
        args.output / "prepare.json",
        {
            "world_sha256": meta["world_sha256"],
            "plan_sha256": digest(args.plan),
            "views": summaries,
            "coupling_sha256": digest(args.output / "coupling.npz"),
            "edited_linked_cells": valid.sum(axis=(1, 2)).tolist(),
        },
    )


def read_views(args):
    meta = json.loads((args.inputs / "prepare.json").read_text())
    if digest(args.plan) != meta["plan_sha256"]:
        raise ValueError("Plan differs")
    views = []
    for i, summary in enumerate(meta["views"]):
        f = args.inputs / f"view-{i}.npz"
        if digest(f) != summary["sha256"]:
            raise ValueError("Input view differs")
        with np.load(f) as d:
            views.append(
                (
                    camera_at(*d["pose"], size=d["rgb"].shape[1::-1]),
                    Projection(*(d[k] for k in ("rgb", "depth", "alpha", "supported"))),
                    d["edit"],
                    d["guide"],
                )
            )
    return meta, views


def generate(args, *, seed=None, layout=None):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image

    from .lora import ADAPTER_FILE, activate_adapter
    from .structural_control import attach, condition

    meta, views = read_views(args)
    plan = json.loads(args.plan.read_text())
    if seed is None:
        seed = plan["generation_seeds"][2][0]
    device = args.device
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(args.sdxl),
        variant="fp16",
        torch_dtype=torch.float16 if device != "cpu" else torch.bfloat16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, args.adapter)
    if device == "cuda":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(device)
    pipe.enable_vae_tiling()
    cam = views[0][0]
    hook = attach(
        pipe,
        args.control,
        np.stack([condition(obs) for _, obs, _, _ in views]),
        (cam.width, cam.height),
        device=device,
    )
    regional = layout(pipe, views) if layout is not None else None
    coupling = args.inputs / "coupling.npz"
    if digest(coupling) != meta["coupling_sha256"]:
        raise ValueError("Warp field differs from the prepared pair")
    with np.load(coupling) as f:
        grids = torch.from_numpy(f["grid"]).to(device)
        valid = torch.from_numpy(f["valid"]).to(device)[:, None]
    trace = []

    def couple(_, index, time, tensors):
        if regional is not None:
            regional.active = index < 5
        latent = tensors["latents"]
        projected = torch.nn.functional.grid_sample(latent.flip(0).float(), grids, align_corners=False)
        mix = 0.35 if args.mode == "joint" else 0.0
        out = torch.where(valid, torch.lerp(latent.float(), projected, mix).to(latent.dtype), latent)
        trace.append(float((out - latent).abs().max()))
        return {"latents": out}

    try:
        with torch.inference_mode():
            images = pipe(
                prompt=[plan["prompts"]["S01"]] * 2,
                negative_prompt=[plan["prompts"]["negative"]] * 2,
                image=[Image.fromarray(v[3]) for v in views],
                mask_image=[Image.fromarray(v[2].astype(np.uint8) * 255) for v in views],
                width=cam.width,
                height=cam.height,
                strength=0.72,
                num_inference_steps=16,
                guidance_scale=5.0,
                generator=[torch.Generator(device="cpu").manual_seed(seed) for _ in views],
                callback_on_step_end=couple,
            ).images
    finally:
        hook.remove()
    if not trace or not np.isfinite(trace).all() or (args.mode == "joint" and min(trace) <= 0):
        raise ValueError("Latent exchange did not run")
    args.output.mkdir(parents=True, exist_ok=False)
    for i, (img, (_, obs, edit, _)) in enumerate(zip(images, views, strict=True)):
        rgb = np.array(img)
        if not np.any(rgb[edit]):
            raise ValueError("Blank SDXL output")
        save_rgb(args.output / f"used-{i}.png", np.where(edit[..., None], rgb, obs.rgb))
    write_report(
        args.output / "generation.json",
        {
            "mode": args.mode,
            "seed": seed,
            "steps": 16,
            "strength": 0.72,
            "cfg": 5.0,
            "latent_update_max_per_call": trace,
            **({"layout_attention_calls": regional.calls, "layout_token_positions": regional.columns} if regional is not None else {}),
            "condition_sha256": digest(args.inputs / "prepare.json"),
            "adapter_sha256": digest(args.adapter / ADAPTER_FILE),
            "control_sha256": digest(args.control),
            "rgb_sha256": [digest(args.output / f"used-{i}.png") for i in (0, 1)],
        },
    )


def estimate(args):
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    _, views = read_views(args)
    model = DepthAnything3.from_pretrained(str(args.da3), local_files_only=True).eval().to(args.device)
    generation = json.loads((args.generated / "generation.json").read_text())
    if generation["condition_sha256"] != digest(args.inputs / "prepare.json"):
        raise ValueError("Input condition differs")
    for i, (cam, obs, edit, _) in enumerate(views):
        f = args.generated / f"used-{i}.png"
        rgb = read_rgb(f)
        if digest(f) != generation["rgb_sha256"][i] or not np.array_equal(rgb[~edit], obs.rgb[~edit]):
            raise ValueError("Generation changed locked RGB")
        raw, aux = estimate_one(model, rgb, cam, with_aux=True)
        np.savez_compressed(args.generated / f"depth-{i}.npz", raw=raw, sky=aux["sky"], rgb_sha256=digest(f))


def fit_views(views, folder):
    report = json.loads((folder / "generation.json").read_text())
    colors, depths = [], []
    for i, (_, obs, edit, _) in enumerate(views):
        path = folder / f"used-{i}.png"
        color = read_rgb(path)
        with np.load(folder / f"depth-{i}.npz") as d:
            sha = digest(path)
            if d["rgb_sha256"].item() != sha or sha != report["rgb_sha256"][i]:
                raise ValueError("DA3 depth does not match generated RGB")
            z, _ = aligned_depths(np.where(d["sky"] > 0.5, np.nan, d["raw"]), color, obs, edit)
        colors.append(color)
        depths.append(z["disparity"])
    return colors, depths


def passes_sightline(points, ref, roi, anchors):
    _, px, _, inside = projections(ref, points)
    valid = inside & roi[px[:, 1], px[:, 0]]
    for cam, obs in anchors:
        _, px, z, inside = projections(cam, points)
        x, y = px.T
        old = obs.depth[y, x]
        valid &= ~(inside & obs.supported[y, x] & (z <= old + np.maximum(0.05, 0.025 * old)))
    return valid


def stereo_sweep(first, second, views, colors, priors, ref, roi, anchors):
    """Find a depth per edited pixel from local RGB patches and two monocular priors."""
    a, _, mask_a, _ = views[first]
    b, _, mask_b, _ = views[second]
    za, zb = priors[first], priors[second]
    valid = mask_a & np.isfinite(za) & (za > 0.3) & (za < FAR_M)
    y, x = np.nonzero(valid)
    depth = np.full(valid.shape, np.nan, np.float32)
    if not len(x):
        return depth
    source_z = za[y, x]
    rays = a.rays()[y, x]
    origin = optical_center(a)
    baseline = np.linalg.norm(origin - optical_center(b))
    offsets = np.arange(-48.0, 48.01, 0.5)
    scores = np.full((len(x), len(offsets)), np.inf, np.float32)
    photometric = scores.copy()
    # Work in inverse depth, sampled at about half a pixel of stereo disparity.
    h, w = valid.shape
    rgb_a, rgb_b = colors[first].astype(np.float32) / 255.0, colors[second].astype(np.float32) / 255.0
    for j, offset in enumerate(offsets):
        inv = 1.0 / source_z + offset / (baseline * a.focal)
        z = np.divide(1.0, inv, out=np.full_like(inv, np.nan), where=inv > 0)
        ids = np.flatnonzero((z >= source_z / 1.5) & (z <= source_z * 1.5) & (z < FAR_M))
        if not len(ids):
            continue
        points = origin + rays[ids] * z[ids, None]
        _, pix, bz, ins = projections(b, points)
        u, v = pix.T
        rel_b = np.abs(np.log(bz / np.maximum(zb[v, u], 0.03)))
        use = ins & mask_b[v, u] & (rel_b <= np.log(1.5)) & passes_sightline(points, ref, roi, anchors)
        ids, u, v, rel_b = ids[use], u[use], v[use], rel_b[use]
        if not len(ids):
            continue
        costs = np.zeros(len(ids))
        count = np.zeros(len(ids), int)
        for dy, dx in ((0, 0), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            xa, ya = np.clip(x[ids] + dx, 0, w - 1), np.clip(y[ids] + dy, 0, h - 1)
            xb, yb = np.clip(u + dx, 0, w - 1), np.clip(v + dy, 0, h - 1)
            shared = mask_a[ya, xa] & mask_b[yb, xb]
            costs += shared * np.mean(abs(rgb_a[ya, xa] - rgb_b[yb, xb]), axis=-1)
            count += shared
        photo = costs / np.maximum(count, 1)
        score = photo + 0.035 * (abs(np.log(z[ids] / source_z[ids])) + rel_b)
        good = count >= 5
        scores[ids[good], j] = score[good]
        photometric[ids[good], j] = photo[good]
    rows = np.arange(len(x))
    best = np.argmin(scores, axis=1)
    best_cost = scores[rows, best]
    # A competitor must be at least two disparity pixels away.
    alternatives = np.where(np.abs(offsets[None, :] - offsets[best, None]) >= 2.0, scores, np.inf).min(axis=1)
    # Lack of a competitor alone is insufficient evidence for a textured match.
    unique = np.isfinite(alternatives) & (alternatives > best_cost + 0.003)
    matched = unique & (photometric[rows, best] <= 20 / 255.0)
    inv = 1.0 / source_z[matched] + offsets[best[matched]] / (a.focal * baseline)
    depth[y[matched], x[matched]] = 1.0 / inv
    return depth


def reciprocal_cloud(views, colors, depths, ref, roi, anchors):
    """Fuse one-to-one correspondences whose independent A/B depth maps close both cycles."""
    a, _, ma, _ = views[0]
    b, _, mb, _ = views[1]
    za, zb = depths
    valid = ma & np.isfinite(za) & (za > 0.30) & (za < FAR_M)
    y, x = np.nonzero(valid)
    pts = optical_center(a) + a.rays()[y, x] * za[y, x, None]
    uvb, px, b_depth, inside = projections(b, pts)
    u, v = px.T
    # Index only finite observations before backprojecting.
    ok = inside & mb[v, u] & np.isfinite(zb[v, u]) & (zb[v, u] > 0.30) & (zb[v, u] < FAR_M)
    x, y, pts, uvb, u, v, b_depth = x[ok], y[ok], pts[ok], uvb[ok], u[ok], v[ok], b_depth[ok]
    returned = optical_center(b) + b.rays()[v, u] * zb[v, u, None]
    uva, pixel_a, a_depth, inside = projections(a, returned)
    err_a = np.linalg.norm(uva - np.column_stack([x, y]), axis=1)
    # Run B->A->B using the independent depth at the rounded landing pixel
    # in A. It need not be the pixel where the A->B->A cycle started.
    xx, yy = pixel_a.T
    landed = za[yy, xx]
    reverse_valid = ma[yy, xx] & np.isfinite(landed) & (landed > 0.30) & (landed < FAR_M)
    reverse_world = optical_center(a) + a.rays()[yy, xx] * np.where(reverse_valid, landed, 1.0)[:, None]
    rev_b, _, rev_z, rev_inside = projections(b, reverse_world)
    err_b = np.linalg.norm(rev_b - np.column_stack([u, v]), axis=1)
    rel = np.maximum.reduce(
        [abs(a_depth / za[y, x] - 1), abs(b_depth / zb[v, u] - 1), abs(rev_z / zb[v, u] - 1)]
    )
    color_error = np.abs(colors[0][y, x].astype(float) - colors[1][v, u]).mean(axis=1)
    middle = (pts + returned) / 2
    keep = (
        inside
        & reverse_valid
        & rev_inside
        & (err_a <= 1.0)
        & (err_b <= 1.0)
        & (rel <= 0.03)
        & (color_error <= 20.0)
    )
    for cam, pixels in ((a, np.column_stack([x, y])), (b, np.column_stack([u, v]))):
        uv, _, _, visible = projections(cam, middle)
        keep &= visible & (np.linalg.norm(uv - pixels, axis=1) <= 1.0)
    keep &= passes_sightline(middle, ref, roi, anchors)
    order = np.flatnonzero(keep)
    order = order[np.argsort((err_a + err_b + rel)[order], kind="stable")]
    _, dedup = np.unique(v[order] * b.width + u[order], return_index=True)
    ids = order[dedup]
    error = np.maximum(err_a, err_b)[ids]
    diag = {
        "bilateral_edited": len(x),
        "reciprocal_pairs": len(ids),
        "max_roundtrip_px": float(error.max()) if len(ids) else None,
        "median_roundtrip_px": float(np.median(error)) if len(ids) else None,
        "max_relative_depth_difference": float(rel[ids].max()) if len(ids) else None,
    }
    if not len(ids):
        return None, diag
    # Initialize covariance at the averaged axial depth, then keep the actual
    # midpoint and color of the two independent 3D observations.
    fi = np.argsort(y[ids] * a.width + x[ids])
    ids = ids[fi]
    z_img = np.full(ma.shape, np.nan, np.float32)
    z_img[y[ids], x[ids]] = (za[y[ids], x[ids]] + a_depth[ids]) / 2
    color = np.zeros_like(colors[0])
    color[y[ids], x[ids]] = np.rint(
        (colors[0][y[ids], x[ids]].astype(float) + colors[1][v[ids], u[ids]]) / 2
    ).astype(np.uint8)
    cloud = initialize(a, color, z_img, 1, 4, max_depth_m=FAR_M)
    cloud = replace(cloud, means=middle[ids].astype(np.float32))
    return cloud, diag


def compare(args):
    from .harbor_disocclusion import place_behind_occluder, protected_footprints

    meta, start, end, parent = load_parent(args)
    data, views = read_views(args)
    if data["world_sha256"] != meta["world_sha256"]:
        raise ValueError("Frozen world differs")
    ref = camera_at(*meta["pose"])
    original = render(parent, ref)
    roi = ~original.supported.copy()
    roi[:, 55:] = False
    if roi.sum() != 3601:
        raise ValueError("Original 1.19s mask changed")
    times = (0.0, 0.595, 1.19, 1.3925, 1.595, 1.7975, 2.0)
    cams = {str(t): camera_at(*route_pose(start, end, t)) for t in times}
    cams.update({f"camera-{i}": v[0] for i, v in enumerate(views)})
    old = {k: render(parent, c) for k, c in cams.items()}
    anchors = [(cams[str(t)], old[str(t)]) for t in (0.0, 2.0)]
    guard = [(key, cams[key], old[key]) for key in ("0.0", "2.0", "1.19")]
    sky = previous_sky(args.parent, meta)
    rgba, backdrop = sky_layer(ref, [sky])
    args.output.mkdir(parents=True, exist_ok=False)
    save_rgb(args.output / "parent.png", composite_sky(ref, original, rgba))
    cv2.imwrite(str(args.output / "frozen-holes.png"), roi.astype(np.uint8) * 255)
    cases = {}
    scenes = {}

    def score(name, world, path):
        now = render(world, ref)
        filled = roi & now.supported
        checks = {}
        for key, cam in cams.items():
            test = now if key == "1.19" else render(world, cam)
            before = old[key]
            change = preserved_metrics(before, test, before.supported)
            diff = (
                before.supported
                & test.supported
                & ((before.depth - test.depth) > np.maximum(0.05, 0.025 * before.depth))
            )
            protected_left = before.supported[:, :55]
            color_delta = abs(test.rgb[:, :55].astype(float) - before.rgb[:, :55].astype(float))[
                protected_left
            ]
            checks[key] = {
                "foreground": change["new_foreground_rays"],
                "lost_support": int((before.supported & ~test.supported).sum()),
                "left55_foreground": int(diff[:, :55].sum()),
                "old_rays": change["original_rays"],
                "left55_old_rays": int(protected_left.sum()),
                "left55_rgb_mae_255": float(color_delta.mean()) if len(color_delta) else None,
                "left55_rgb_delta_over_8": int((color_delta.max(axis=1) > 8).sum()),
            }
        cv2.imwrite(str(args.output / (name + "-filled.png")), filled.astype(np.uint8) * 255)
        save_rgb(args.output / (name + ".png"), composite_sky(ref, now, rgba))
        cases[name] = {
            "added": len(world) - len(parent),
            "filled": int(filled.sum()),
            "remaining": int((roi & ~now.supported).sum()),
            "checks": checks,
            "world_sha256": digest(path),
        }
        return checks

    scenes["1차 월드"] = args.parent / "world.npz"
    legacy = json.loads((args.single / "evaluation/evaluation.json").read_text())
    if legacy["parent_sha256"] != meta["world_sha256"]:
        raise ValueError("Single-view baseline differs")
    for arm in ("control_affine", "control_disparity", "plain_disparity"):
        f = args.single / "evaluation" / arm / "world.npz"
        if digest(f) != legacy["arms"][arm]["world_sha256"]:
            raise ValueError("Frozen single-view world differs")
        score("single_" + arm, load_world(f)[0], f)
        if arm == "control_disparity":
            scenes["단일 시점"] = f
    for mode in ("independent", "joint"):
        folder = args.generated / mode
        colors, priors = fit_views(views, folder)
        generation = json.loads((folder / "generation.json").read_text())
        if generation["condition_sha256"] != digest(args.inputs / "prepare.json"):
            raise ValueError("Generated pair differs")
        if mode == "independent":
            for i, (cam, obs, edit, _) in enumerate(views):
                z = priors[i]
                valid = np.isfinite(z) & (z > 0.30) & (z < FAR_M) & edit
                single = parent.take(slice(0, 0))
                if valid.any():
                    cloud = initialize(cam, colors[i], np.where(valid, z, np.nan), 1, 4, max_depth_m=FAR_M)
                    proposal = place_behind_occluder(cloud, cam, edit, [*guard, ("target", cam, obs)])[0]
                    single = guard_old_views(proposal, guard)
                name = f"single_camera_{i}"
                dst = args.output / (name + "-world.npz")
                save_world(dst, parent.append(single), SKY)
                score(name, load_world(dst)[0], dst)
                if i == 1:
                    scenes["단일 반대편"] = dst
        common = {"views": views, "colors": colors, "ref": ref, "roi": roi, "anchors": anchors}
        maps = [stereo_sweep(i, 1 - i, priors=priors, **common) for i in (0, 1)]
        selected, diag = reciprocal_cloud(depths=maps, **common)
        rawcloud, rawdiag = reciprocal_cloud(depths=priors, **common)
        diag["raw_DA3"] = rawdiag
        diag["sweep_depth_pixels"] = [int(np.isfinite(z).sum()) for z in maps]
        if rawcloud is not None:
            # The independently calibrated depth pair supplies a fallback where
            # the photometric stereo match has no support. Deduplicate by view A.
            if selected is None:
                selected = rawcloud
            else:
                cam = views[0][0]
                p = projections(cam, selected.means)[1]
                q = projections(cam, rawcloud.means)[1]
                ids = q[:, 1] * cam.width + q[:, 0]
                selected = selected.append(rawcloud.take(~np.isin(ids, p[:, 1] * cam.width + p[:, 0])))
        if selected is None:
            selected = parent.take(slice(0, 0))
        diag["before_footprints"] = len(selected)
        for cam, obs, mask, _ in views:
            if len(selected):
                selected = selected.take(protected_footprints(selected, cam, mask, obs))
        selected = guard_old_views(selected, guard)
        diag["after_footprints"] = len(selected)
        directory = args.output / mode
        directory.mkdir()
        dst = directory / "world.npz"
        save_world(dst, parent.append(selected), SKY)
        persisted = load_world(dst)[0]
        if any(not np.array_equal(v, getattr(persisted, k)[: len(parent)]) for k, v in vars(parent).items()):
            raise ValueError("Prior parameters changed")
        score(mode, persisted, dst)
        cases[mode]["consistency"] = diag
        cases[mode]["generation"] = generation
        shutil.copyfile(args.parent / "sky-layer.npz", directory / "sky-layer.npz")
        write_report(
            directory / "completion.json",
            {
                "world_sha256": digest(dst),
                "parent_sha256": meta["world_sha256"],
                "sky_layer_sha256": meta["sky_layer_sha256"],
                "sky_pose": meta.get("sky_pose", meta["pose"]),
                "pose": meta["pose"],
                "seconds": meta["seconds"],
                "plan_sha256": digest(args.plan),
                "seed_index": 2,
                "added": len(selected),
                "prior_poses": [start, end, meta["pose"], *[v["pose"] for v in data["views"]]],
            },
        )
        scenes["두 시점 공동" if mode == "joint" else "두 시점 독립"] = dst
    viewer(
        args.output / "viewer.html",
        start,
        end,
        camera_at(*start),
        scenes,
        initial_time=1.19,
        sky_layers=dict.fromkeys(scenes, backdrop),
    )
    write_report(
        args.output / "comparison.json",
        {
            "roi_pixels": int(roi.sum()),
            "roi_sha256": digest(args.output / "frozen-holes.png"),
            "parent_sha256": meta["world_sha256"],
            "inputs": data,
            "cases": cases,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for name, fields in (
        ("prepare", ("parent", "single", "output")),
        ("generate", ("inputs", "sdxl", "control", "adapter", "output")),
        ("estimate", ("inputs", "generated", "da3")),
        ("compare", ("inputs", "generated", "parent", "single", "output")),
    ):
        cmd = sub.add_parser(name)
        for k in ("plan", *fields):
            cmd.add_argument("--" + k, type=Path, required=True)
        if name in ("generate", "estimate"):
            cmd.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
        if name == "generate":
            cmd.add_argument("--mode", choices=["independent", "joint"], required=True)
    args = p.parse_args()
    {"prepare": prepare, "generate": generate, "estimate": estimate, "compare": compare}[args.stage](args)


if __name__ == "__main__":
    main()

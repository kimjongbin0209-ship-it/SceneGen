"""Continue the repaired harbor from an adjacent camera using its rendered RGB-D."""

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
from .geometry import depth_fit_masks, fit_depth, initialize, interior, pixels_at
from .harbor_disocclusion import (
    place_behind_occluder,
    protected_footprints,
    route_pose,
    sky_layer,
)
from .initial_world import FAR_M, viewer
from .lora_reconstruction import read_rgb
from .town import load_world, save_depth_mask, save_world, sky_image
from .town_geometry import camera_at
from .town_memory import (
    MAX_PRIOR_OCCLUSION,
    SKY,
    Projection,
    guide_image,
    holes,
    preserved_metrics,
)


def load_parent(args):
    meta = json.loads((args.parent / "completion.json").read_text())
    if (
        digest(args.parent / "world.npz") != meta["world_sha256"]
        or digest(args.parent / "sky-layer.npz") != meta["sky_layer_sha256"]
    ):
        raise ValueError("Parent world or sky changed")
    plan = json.loads(args.plan.read_text())
    start, end = [p[1:] for p in plan["anchors"][:2]]
    same_plan = (
        meta["plan_sha256"] == digest(args.plan)
        if "plan_sha256" in meta
        else np.allclose(route_pose(start, end, meta["seconds"]), meta["pose"])
    )
    if not same_plan:
        raise ValueError("Plan and parent path differ")
    return meta, start, end, load_world(args.parent / "world.npz")[0]


def previous_sky(parent, meta):
    with np.load(parent / "sky-layer.npz") as saved:
        rgba = saved["rgba"]
    return camera_at(*meta.get("sky_pose", meta["pose"])), rgba[..., :3], rgba[..., 3] > 0


def composite_sky(cam, obs, rgba):
    background = sky_image(cam, SKY).astype(float)
    delta = (rgba[..., :3].astype(float) - background) * (rgba[..., 3:] / 255.0)
    return np.rint(np.clip(obs.rgb + (1 - obs.alpha[..., None]) * delta, 0, 255)).astype(np.uint8)


def wall_camera_candidates(meta, world, old_sky):
    """Score two translated cameras on visibility of the original left-edge holes."""
    cam = camera_at(*meta["pose"])
    ref = render(world, cam)
    sky, _ = sky_layer(cam, [old_sky])
    wanted = ~ref.supported & (sky[..., 3] == 0)
    wanted[:, 55:] = False
    # Use nearby rendered depth only to aim and bound the RGB mask.
    # Actual fusion uses DA3 on the new image.
    distance, labels = cv2.distanceTransformWithLabels(
        (~ref.supported).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    wanted &= distance < 24
    palette = np.zeros(int(labels.max()) + 1, np.float32)
    palette[labels[ref.supported]] = ref.depth[ref.supported]
    dirs = cam.rays()[wanted]
    proxy = palette[labels[wanted]]
    if not len(proxy):
        raise ValueError("No residual left-wall rays near supported geometry")
    origin = -cam.world_to_camera[:, :3].T @ cam.world_to_camera[:, 3]
    points = origin + dirs * proxy[:, None]
    aim = np.median(points, axis=0)
    candidates = []
    for offset in (-0.25, 0.25):
        eye = origin + offset * cam.world_to_camera[0, :3]
        yaw = np.rad2deg(np.arctan2(aim[2] - eye[2], aim[0] - eye[0]))
        pose = (float(eye[0]), float(eye[2]), float(yaw))
        candidate = camera_at(*pose)
        view = render(world, candidate)
        rgba, _ = sky_layer(candidate, [old_sky])
        unobserved = holes(view) & (rgba[..., 3] == 0)
        uv, z = candidate.project(points)
        px, inside = pixels_at(uv, candidate)
        x, y = px.T
        score = int((inside & (z > 0.30) & unobserved[y, x]).sum())
        area = np.zeros_like(wanted, np.uint8)
        for ratio in (0.75, 0.875, 1.0, 1.125, 1.25):
            uv, z = candidate.project(origin + dirs * (proxy * ratio)[:, None])
            px, inside = pixels_at(uv, candidate)
            x, y = px[inside & (z > 0.30)].T
            area[y, x] = 1
        mask = unobserved & (cv2.dilate(area, np.ones((7, 7), np.uint8)) > 0)
        candidates.append((score, pose, mask, offset))
    return points, candidates


def target_left_wall(meta, world, old_sky):
    points, candidates = wall_camera_candidates(meta, world, old_sky)
    score, pose, mask, offset = max(candidates, key=lambda c: c[0])
    if not score or not mask.any():
        raise ValueError("No candidate camera sees the left-wall gap")
    return (
        pose,
        mask,
        {
            "tracked_original_rays": len(points),
            "offset_m": offset,
            "candidates": [{"offset_m": d, "pose": p, "visible_proxy_rays": n} for n, p, _, d in candidates],
        },
    )


def prepare(args):
    meta, start, end, world = load_parent(args)
    if not 0 < args.seconds < 2 or np.isclose(args.seconds, meta["seconds"]):
        raise ValueError("Choose a distinct camera between the two anchors")
    pose = route_pose(start, end, args.seconds)
    focused = None
    if args.target_left:
        pose, focused, focus_report = target_left_wall(meta, world, previous_sky(args.parent, meta))
    cam = camera_at(*pose)
    obs = render(world, cam)
    rgba, _ = sky_layer(cam, [previous_sky(args.parent, meta)])
    sky = rgba[..., 3] > 0
    rgb = composite_sky(cam, obs, rgba)
    edit = holes(obs) & ~sky
    if focused is not None:
        edit &= focused
    guide = guide_image(replace(obs, rgb=rgb, supported=obs.supported | sky), edit)
    previous_count = len(world) - meta["added"]
    earlier = render(world.take(slice(0, previous_count)), cam)
    new_depth = obs.supported & ~earlier.supported
    args.output.mkdir(parents=True, exist_ok=False)
    save_rgb(args.output / "before.png", rgb)
    save_rgb(args.output / "guide.png", guide)
    save_depth_mask(args.output / "edit.png", edit)
    np.savez_compressed(
        args.output / "condition.npz",
        guide=guide,
        edit=edit,
        rgb=rgb,
        depth=obs.depth,
        supported=obs.supported,
        alpha=obs.alpha,
        pose=pose,
    )
    write_report(
        args.output / "prepare.json",
        {
            "parent_sha256": meta["world_sha256"],
            "plan_sha256": digest(args.plan),
            "condition_sha256": digest(args.output / "condition.npz"),
            "seconds": args.seconds,
            "prior_completion_seconds": meta["seconds"],
            "seed_index": meta.get("seed_index", 1) + 1,
            "target_left": focus_report if focused is not None else None,
            "pose": pose,
            "edit_pixels": int(edit.sum()),
            "valid_depth": int(obs.supported.sum()),
            "new_depth_from_previous_inpaint": int(new_depth.sum()),
            "sky_only": int((sky & ~obs.supported).sum()),
        },
    )


def read_condition(args):
    meta = json.loads((args.inputs / "prepare.json").read_text())
    path = args.inputs / "condition.npz"
    if digest(path) != meta["condition_sha256"] or digest(args.plan) != meta["plan_sha256"]:
        raise ValueError("Generation plan or rendered condition differs")
    with np.load(path) as d:
        obs = Projection(*(d[k] for k in ("rgb", "depth", "alpha", "supported")))
        return meta, obs, d["guide"], d["edit"]


def generate(args):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image

    from .lora import ADAPTER_FILE, activate_adapter
    from .structural_control import attach, condition

    meta, obs, guide, edit = read_condition(args)
    plan = json.loads(args.plan.read_text())
    seed = plan["generation_seeds"][meta.get("seed_index", 2)][0]
    device = args.device
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(args.sdxl), variant="fp16", torch_dtype=dtype, local_files_only=True, add_watermarker=False
    )
    activate_adapter(pipe, args.adapter)
    if device == "cuda":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(device)
    pipe.enable_vae_tiling()
    output = args.output / args.arm
    output.mkdir(parents=True, exist_ok=True)
    size = guide.shape[1::-1]
    handles = []
    peaks = []
    residuals = []
    if args.arm == "control":
        handles.append(attach(pipe, args.control, condition(obs), size, device=device))

    def inspect_call(_module, _args, kwargs):
        mid = kwargs.get("mid_block_additional_residual")
        residuals.append(float(mid.abs().mean()) if mid is not None else 0.0)
        if device == "mps":
            peaks.append(torch.mps.driver_allocated_memory())

    handles.append(pipe.unet.register_forward_pre_hook(inspect_call, with_kwargs=True))
    try:
        with torch.inference_mode():
            result = pipe(
                prompt=plan["prompts"]["S01"],
                negative_prompt=plan["prompts"]["negative"],
                image=Image.fromarray(guide),
                mask_image=Image.fromarray(edit.astype(np.uint8) * 255),
                width=size[0],
                height=size[1],
                num_inference_steps=16,
                guidance_scale=5.0,
                strength=0.72,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                output_type="pil",
            ).images[0]
    finally:
        for h in handles:
            h.remove()
    if not residuals or (args.arm == "control" and not all(x > 0 and np.isfinite(x) for x in residuals)):
        raise ValueError("Denoising calls or conditional residuals missing")
    raw = np.asarray(result)
    if not raw[edit].any():
        raise ValueError("Generated mask is blank")
    used = np.where(edit[..., None], raw, obs.rgb)
    save_rgb(output / "raw.png", raw)
    save_rgb(output / "used.png", used)
    write_report(
        output / "generation.json",
        {
            "seed": seed,
            "resolution": size,
            "steps": 16,
            "strength": 0.72,
            "cfg": 5.0,
            "device": device,
            "dtype": str(dtype),
            "unet_calls": len(residuals),
            "mid_residual_mean_abs": residuals,
            "mps_driver_sampled_max_bytes": max(peaks) if peaks else None,
            "arm": args.arm,
            "condition_sha256": meta["condition_sha256"],
            "adapter_sha256": digest(args.adapter / ADAPTER_FILE),
            "control_sha256": digest(args.control) if args.arm == "control" else None,
            "used_sha256": digest(output / "used.png"),
        },
    )


def estimate(args):
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    meta, obs, _, edit = read_condition(args)
    model = DepthAnything3.from_pretrained(str(args.da3), local_files_only=True).eval().to(args.device)
    for arm in ("plain", "control"):
        folder = args.generated / arm
        info = json.loads((folder / "generation.json").read_text())
        if (
            info["condition_sha256"] != meta["condition_sha256"]
            or digest(folder / "used.png") != info["used_sha256"]
        ):
            raise ValueError("Depth estimation RGB or condition differs")
        image = read_rgb(folder / "used.png")
        if not np.array_equal(image[~edit], obs.rgb[~edit]):
            raise ValueError("Generated image changed protected pixels")
        z, aux = estimate_one(model, image, camera_at(*meta["pose"]), with_aux=True)
        np.savez_compressed(
            folder / "predicted.npz", depth=z, sky=aux["sky"], image_sha256=info["used_sha256"]
        )


def aligned_depths(raw, rgb, obs, edit):
    """Transfer sparse old-depth residuals along RGB and predicted-depth continuity."""
    reference = np.where(obs.supported, obs.depth, 0.0)
    eligible = obs.supported & ~edit & interior(reference) & interior(raw)
    y, x = np.indices(raw.shape)
    withheld = ((x // 24 + 2 * (y // 24)) % 5) == 0
    fit_reference = np.where(obs.supported & ~edit & ~withheld, obs.depth, 0.0)
    available = interior(fit_reference) & interior(raw)
    aligned, fit = fit_depth(raw, fit_reference, available)
    samples = depth_fit_masks(raw, fit_reference, available)[0]
    # Text2Room, Eq. (5). Both global fits see the same historical rays.
    disparity = 1.0 / raw[samples].astype(np.float64)
    design = np.column_stack((disparity, np.ones_like(disparity)))
    scale, shift = np.linalg.lstsq(design, 1.0 / fit_reference[samples].astype(np.float64), rcond=None)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = scale / raw + shift
        disparity_depth = np.where((inverse > 1.0 / FAR_M) & np.isfinite(inverse), 1.0 / inverse, np.nan)
    # Blend the disparity-aligned patch into trusted render depth with the
    # paper's 5x5 seam filter. Held-out blocks never supply a depth constraint.
    merged = np.where(available, reference, disparity_depth)
    defined = np.isfinite(merged)
    weights = cv2.GaussianBlur(defined.astype(np.float32), (5, 5), 0)
    smooth = cv2.GaussianBlur(np.where(defined, merged, 0.0), (5, 5), 0) / np.maximum(weights, 1e-6)
    seam = edit & (cv2.dilate(available.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    disparity_depth = np.where(seam & (weights > 0.5) & defined, smooth, disparity_depth)
    valid = np.isfinite(aligned) & (aligned > 0.30) & (aligned < FAR_M)
    logz = np.log(np.where(valid, aligned, 1.0)).astype(np.float32)
    anchors = available & valid & (obs.alpha >= 0.9)
    residual = np.log(np.where(anchors, reference, 1.0)) - logz
    anchors &= abs(residual) <= np.log(2.0)
    signal = np.where(anchors, residual, 0.0).astype(np.float32)
    image = rgb.astype(np.float32) / 255.0

    def affinity(a, b):
        color_difference = np.max(np.abs(image[a] - image[b]), axis=-1)
        return np.exp(-color_difference / 0.12 - abs(logz[a] - logz[b]) / 0.10) * valid[a] * valid[b]

    left, right = np.s_[:, :-1], np.s_[:, 1:]
    up, down = np.s_[:-1, :], np.s_[1:, :]
    wx, wy = affinity(left, right), affinity(up, down)
    degree = 0.01 + 4.0 * anchors.astype(np.float32)
    degree[left] += wx
    degree[right] += wx
    degree[up] += wy
    degree[down] += wy
    correction = signal.copy()
    for _ in range(100):
        nxt = 4.0 * signal
        nxt[left] += wx * correction[right]
        nxt[right] += wx * correction[left]
        nxt[up] += wy * correction[down]
        nxt[down] += wy * correction[up]
        correction = nxt / degree
    guided = aligned * np.exp(correction)
    check = withheld & eligible & valid
    stats = {
        "global_fit": fit,
        "anchors": int(anchors.sum()),
        "heldout_rays": int(check.sum()),
        "edit_rays_with_one_percent_correction": int((edit & valid & (abs(correction) > 0.01)).sum()),
    }
    depths = {"affine": aligned, "disparity": disparity_depth, "local": guided}
    check &= np.isfinite(disparity_depth) & (disparity_depth > 0.30) & (disparity_depth < FAR_M)
    stats.update(heldout_rays=int(check.sum()), disparity_scale=float(scale), disparity_shift=float(shift))
    for name, z in depths.items():
        stats[name + "_holdout_median_m"] = (
            float(np.median(abs(z[check] - reference[check]))) if check.any() else None
        )
    return depths, stats


def guard_old_views(layer, observations):
    """Reject a new footprint crossing in front of a historical supported ray."""
    keep = np.ones(len(layer), bool)
    for _, cam, obs in observations:
        uv, depth = cam.project(layer.means)
        _, inside = pixels_at(uv, cam)
        ids = np.flatnonzero(keep & inside & (depth > 0.30))
        if len(ids):
            keep[ids] &= protected_footprints(layer.take(ids), cam, ~obs.supported, obs)
    return layer.take(keep)


def fuse(args):
    meta, start, end, parent = load_parent(args)
    prepared, source, _, edit = read_condition(args)
    if prepared["parent_sha256"] != meta["world_sha256"]:
        raise ValueError("Generation used a different world")
    t = prepared["seconds"]
    target = camera_at(*prepared["pose"])
    known = (0.0, 2.0, meta["seconds"], t)
    times = sorted({*known, (meta["seconds"] + t) / 2.0, (2.0 + t) / 2.0, meta["seconds"] / 2.0})
    cams = {s: camera_at(*route_pose(start, end, s)) for s in times}
    parent_obs = {s: render(parent, cam) for s, cam in cams.items()}
    focused = bool(prepared.get("target_left"))
    obs = render(parent, target) if focused else parent_obs[t]
    if not np.array_equal(obs.supported, source.supported) or not np.allclose(obs.depth, source.depth):
        raise ValueError("Render or depth differs from the generation input")
    prior_poses = []
    for pose in [start, end, *meta.get("prior_poses", []), meta["pose"]]:
        if not any(np.allclose(pose, p) for p in prior_poses):
            prior_poses.append(pose)
    prior = []
    for i, pose in enumerate(prior_poses):
        s = next((s for s in times if np.allclose(pose, route_pose(start, end, s))), None)
        old_cam = camera_at(*pose)
        prior.append((str(i), old_cam, render(parent, old_cam) if s is None else parent_obs[s]))
    prior.append(("target", target, obs))
    known_input = {
        s
        for s in times
        if any(np.allclose(route_pose(start, end, s), p) for p in [*prior_poses, prepared["pose"]])
    }
    old_sky = previous_sky(args.parent, meta)
    sky_per_view = {s: sky_layer(cam, [old_sky])[0] for s, cam in cams.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    shared_generation = {}
    region = np.s_[245:360, 455:640]
    left = np.s_[:, :55]
    for arm in ("plain", "control"):
        path = args.generated / arm
        generation = json.loads((path / "generation.json").read_text())
        rgb = read_rgb(path / "used.png")
        if generation["condition_sha256"] != prepared["condition_sha256"] or not np.array_equal(
            rgb[~edit], source.rgb[~edit]
        ):
            raise ValueError("Generation failed the protected RGB comparison")
        shared = {
            k: generation[k]
            for k in (
                "condition_sha256",
                "seed",
                "steps",
                "strength",
                "cfg",
                "dtype",
                "device",
                "adapter_sha256",
            )
        }
        if shared_generation and shared != shared_generation:
            raise ValueError("Inpainting arms differ in shared settings")
        shared_generation = shared
        with np.load(path / "predicted.npz") as d:
            if d["image_sha256"].item() != digest(path / "used.png"):
                raise ValueError("Predicted depth was computed on another image")
            raw = np.where(d["sky"] > 0.5, np.nan, d["depth"])
        depths, calibration = aligned_depths(raw, rgb, obs, edit)
        for mode, z in depths.items():
            name = arm + "_" + mode
            folder = args.output / name
            folder.mkdir()
            valid = edit & np.isfinite(z) & (z > 0.30) & (z < FAR_M)
            incoming = parent.take(slice(0, 0))
            if valid.any():
                layer = initialize(target, rgb, np.where(valid, z, np.nan), 1, 4, max_depth_m=FAR_M)
                proposed = place_behind_occluder(layer, target, edit, prior)[0]
                incoming = guard_old_views(proposed, prior[:-1])
            world = parent.append(incoming)
            save_world(folder / "world.npz", world, SKY)
            shutil.copyfile(args.parent / "sky-layer.npz", folder / "sky-layer.npz")
            write_report(
                folder / "completion.json",
                {
                    "world_sha256": digest(folder / "world.npz"),
                    "sky_layer_sha256": meta["sky_layer_sha256"],
                    "parent_sha256": meta["world_sha256"],
                    "plan_sha256": prepared["plan_sha256"],
                    "pose": prepared["pose"],
                    "seconds": t,
                    "prior_poses": prior_poses,
                    "seed_index": prepared.get("seed_index", 2),
                    "sky_pose": meta.get("sky_pose", meta["pose"]),
                    "added": len(incoming),
                },
            )
            restored = load_world(folder / "world.npz")[0]
            if any(
                not np.array_equal(a, getattr(restored, k)[: len(parent)]) for k, a in vars(parent).items()
            ):
                raise ValueError("Persisted parent Gaussians changed")
            rows = []
            for seconds in times:
                before = parent_obs[seconds]
                after = render(restored, cams[seconds])
                filled = ~before.supported & after.supported
                protection = preserved_metrics(before, after, before.supported)
                remaining = ~after.supported
                rows.append(
                    {
                        "seconds": seconds,
                        "input_pose": seconds in known_input,
                        "before": int((~before.supported).sum()),
                        "after": int(remaining.sum()),
                        "newly_supported": int(filled.sum()),
                        "left_before": int((~before.supported[left]).sum()),
                        "left_after": int(remaining[left].sum()),
                        "water_before": int((~before.supported[region]).sum()),
                        "water_after": int(remaining[region].sum()),
                        "foreground": protection["new_foreground_rays"],
                        "foreground_fraction": protection["new_foreground_fraction"],
                        "old_supported_rays": protection["original_rays"],
                        "old_rgb_mae": protection["rgb"]["mae"],
                    }
                )
                if seconds in (meta["seconds"], t, (meta["seconds"] + t) / 2.0):
                    tag = f"{seconds:.4f}"
                    rgba = sky_per_view[seconds]
                    save_rgb(folder / (tag + ".png"), composite_sky(cams[seconds], after, rgba))
                    if arm == "plain" and mode == "affine":
                        save_rgb(
                            args.output / ("before-" + tag + ".png"),
                            composite_sky(cams[seconds], before, rgba),
                        )
            report = {
                "gaussians_added": len(incoming),
                "world_sha256": digest(folder / "world.npz"),
                "local_depth_check": calibration,
                "views": rows,
                "within_prior_foreground_limit": all(
                    r["foreground_fraction"] <= MAX_PRIOR_OCCLUSION for r in rows
                ),
            }
            results[name] = report
    scenes = {
        "1차 보완": args.parent / "world.npz",
        "2차 기본": args.output / "plain_affine/world.npz",
        "2차 역깊이 정렬": args.output / "control_disparity/world.npz",
        "2차 깊이 조건": args.output / "control_affine/world.npz",
    }
    _, backdrop = sky_layer(old_sky[0], [old_sky])
    viewer(
        args.output / "viewer.html",
        start,
        end,
        cams[0.0],
        scenes,
        initial_time=meta["seconds"] if focused else t,
        sky_layers=dict.fromkeys(scenes, backdrop),
    )
    write_report(
        args.output / "evaluation.json",
        {
            "parent_sha256": meta["world_sha256"],
            "inputs": prepared,
            "shared_generation": shared_generation,
            "prior_foreground_limit": MAX_PRIOR_OCCLUSION,
            "arms": results,
        },
    )


def benchmark(args):
    """Score the already generated paired Hypersim images against hidden target surfaces."""
    from depth_anything_3.api import DepthAnything3

    from .hypersim_visibility import view_camera
    from .re10k import estimate_one

    model = DepthAnything3.from_pretrained(str(args.da3), local_files_only=True).eval().to(args.device)
    manifests = [
        json.loads((args.comparison / arm / "comparison.json").read_text())
        for arm in ("comparison", "controlled")
    ]
    if manifests[0]["seed"] != manifests[1]["seed"]:
        raise ValueError("Benchmark generation seeds differ")
    results = []
    for row in manifests[0]["cases"]:
        if row["route"] != "translation" or not row.get("id", "").startswith("test/"):
            continue
        scene, pair = row["id"].split("/")[1:]
        other = next(r for r in manifests[1]["cases"] if r.get("id") == row["id"])
        if other["prompt"] != row["prompt"]:
            raise ValueError("Benchmark generation prompts differ")
        _, frame, yaw = pair.split("-", 2)
        with np.load(args.frames / scene / (frame + ".npz")) as data:
            camera, _ = view_camera(data, int(yaw), data["rgb"].shape[1])
        with np.load(args.frozen / (row["id"] + ".npz")) as d:
            obs = Projection(*(d[k] for k in ("rgb", "render_z", "alpha", "supported")))
            truth, hidden = d["target_z"], d["valid"] & d["hidden"]
        variants = {}
        hashes = []
        for arm, folder in (("plain", "comparison"), ("control", "controlled")):
            folder = args.comparison / folder / row["name"]
            hashes.append(digest(folder / "cnn-mask.png"))
            edit = cv2.imread(str(folder / "cnn-mask.png"), cv2.IMREAD_GRAYSCALE) > 0
            rgb = read_rgb(folder / "cnn.png")
            if not np.array_equal(rgb[~edit], obs.rgb[~edit]):
                raise ValueError("Frozen render or edit mask differs from generation")
            depth, aux = estimate_one(model, rgb, camera, with_aux=True)
            zs, _ = aligned_depths(np.where(aux["sky"] > 0.5, np.nan, depth), rgb, obs, edit)
            variants.update({arm + "_" + key: z for key, z in zs.items()})
        if hashes[0] != hashes[1]:
            raise ValueError("Benchmark masks differ")
        region = hidden & edit & (truth > 0.3) & np.isfinite(truth)
        common = region.copy()
        for z in variants.values():
            common &= np.isfinite(z) & (z > 0.3) & (z < FAR_M)
        if not common.any():
            raise ValueError("No shared, scorable disoccluded surface")
        scores = {}
        for name, z in variants.items():
            errors = abs(z[common] - truth[common])
            scores[name] = {
                "abs_rel": float(np.mean(errors / truth[common])),
                "median_abs_m": float(np.median(errors)),
                "valid_rays": int((region & np.isfinite(z) & (z > 0.3) & (z < FAR_M)).sum()),
            }
        results.append(
            {
                "pair": row["id"],
                "mask_sha256": hashes[0],
                "edited_hidden": int(region.sum()),
                "common_rays": int(common.sum()),
                "scores": scores,
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if not results:
        raise ValueError("No held-out translation cases found")
    write_report(args.output / "hypersim.json", {"generation_seed": manifests[0]["seed"], "rows": results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage, fields in (
        ("prepare", ("parent", "output")),
        ("generate", ("sdxl", "inputs", "adapter", "control", "output")),
        ("estimate", ("inputs", "da3", "generated")),
        ("benchmark", ("da3", "comparison", "frozen", "frames", "output")),
        ("fuse", ("inputs", "parent", "generated", "output")),
    ):
        cmd = sub.add_parser(stage)
        for f in fields if stage == "benchmark" else ("plan", *fields):
            cmd.add_argument("--" + f, required=True, type=Path)
        if stage == "prepare":
            cmd.add_argument("--seconds", type=float, default=1.595)
            cmd.add_argument(
                "--target-left",
                action="store_true",
                help="Aim a translated view at the remaining left-wall holes",
            )
        if stage in ("generate", "estimate", "benchmark"):
            cmd.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
        if stage == "generate":
            cmd.add_argument("--arm", choices=["plain", "control"], required=True)
    args = p.parse_args()
    {"prepare": prepare, "generate": generate, "estimate": estimate, "benchmark": benchmark, "fuse": fuse}[
        args.stage
    ](args)


if __name__ == "__main__":
    main()

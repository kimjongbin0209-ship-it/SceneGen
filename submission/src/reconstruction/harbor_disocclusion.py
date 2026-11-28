"""Repair the harbor at a route time, separating finite RGB-D surfaces and distant sky."""

import argparse
import json
from base64 import b64encode
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from .bundle import digest
from .completion import CFG, save_rgb
from .gaussian_cpu import render
from .geometry import fit_depth, initialize, interior, pixels_at
from .initial_world import FAR_M, viewer
from .keyframe_mask import Keyframe, keyframe_edit, optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_depth_mask, save_world
from .town_geometry import camera_at
from .town_memory import (
    FOREGROUND_TOLERANCE_M,
    MAX_PRIOR_OCCLUSION,
    SKY,
    Projection,
    candidate_visibility,
    footprint_inside_edit,
    guide_image,
    holes,
    preserved_metrics,
)


def route_pose(start, end, seconds):
    t = (seconds if seconds <= 2 else 4 - seconds) / 2
    turn = t * t * (3 - 2 * t)
    return (
        start[0] + t * (end[0] - start[0]),
        start[1] + t * (end[1] - start[1]),
        start[2] + turn * ((end[2] - start[2] + 180) % 360 - 180),
    )


def read_worlds(args):
    plan = json.loads(args.plan.read_text())
    initial = json.loads((args.s00 / "world.json").read_text())
    parent = json.loads((args.s01 / "extension.json").read_text())
    if not (0 < args.seconds < 2):
        raise ValueError(
            "Choose an outbound intermediate time strictly between 0 and 2 s"
        )
    for folder, meta in ((args.s00, initial), (args.s01, parent)):
        if any(
            digest(folder / f) != meta[k]
            for f, k in (
                ("keyframe.npz", "keyframe_sha256"),
                ("world.npz", "world_sha256"),
            )
        ):
            raise ValueError("World or keyframe checksum differs")
    if (
        initial["plan_sha256"] != digest(args.plan)
        or initial["world_sha256"] != parent["source_world_sha256"]
    ):
        raise ValueError("Worlds and plan do not have the same S00 origin")
    start, end = [p[1:] for p in plan["anchors"][:2]]
    world = load_world(args.s01 / "world.npz")[0]
    base = load_world(args.s00 / "world.npz")[0]
    return start, end, base, world, parent


def prepare(args):
    start, end, base, world, parent = read_worlds(args)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    history = []
    for label, cloud, pose in (
        ("S00", base, start),
        ("S01", world, end),
        ("middle", world, route_pose(start, end, args.seconds)),
    ):
        cam = camera_at(*pose)
        obs = render(cloud, cam)
        np.savez_compressed(
            dest / (label + ".npz"),
            rgb=obs.rgb,
            depth=obs.depth,
            alpha=obs.alpha,
            supported=obs.supported,
            pose=pose,
        )
        if label == "S00":
            with np.load(args.s00 / "keyframe.npz") as k:
                history.append(
                    Keyframe(
                        label,
                        cam,
                        np.where(k["valid"], k["depth_m"], np.nan),
                        read_rgb(args.s00 / "keyframe.png"),
                    )
                )
        elif label == "S01":
            with np.load(args.s01 / "keyframe.npz") as k:
                reliable = (
                    k["valid"]
                    & obs.supported
                    & (
                        np.abs(k["aligned_depth_m"] - obs.depth)
                        <= np.maximum(0.04, 0.055 * obs.depth)
                    )
                )
                path = args.s01 / f"used-{parent['selected_seed']}.png"
                check = next(
                    c["locked_rgb_sha256"]
                    for c in parent["candidates"]
                    if c["seed"] == parent["selected_seed"]
                )
                if digest(path) != check:
                    raise ValueError("Selected S01 RGB checksum differs")
                history.append(
                    Keyframe(
                        label,
                        cam,
                        np.where(reliable, k["aligned_depth_m"], np.nan),
                        read_rgb(path),
                        reliable,
                    )
                )
    edit, rgb, recovered, info = keyframe_edit(cam, obs, holes(obs), history)
    locked = replace(obs, rgb=rgb, supported=obs.supported | recovered)
    save_rgb(dest / "before.png", obs.rgb)
    save_rgb(dest / "reprojected.png", rgb)
    save_rgb(dest / "guide.png", guide_image(locked, edit))
    save_depth_mask(dest / "edit.png", edit)
    np.savez_compressed(
        dest / "sdxl-condition.npz",
        edit=edit,
        rgb=rgb,
        recovered=recovered,
        info=json.dumps(info),
    )


def estimate_and_lock(inputs, raw, da3, device, output):
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    with np.load(inputs / "middle.npz") as data:
        camera = camera_at(*data["pose"])
    with np.load(inputs / "sdxl-condition.npz") as c:
        image = cv2.resize(
            read_rgb(raw), (camera.width, camera.height), interpolation=cv2.INTER_AREA
        )
        image[~c["edit"]] = c["rgb"][~c["edit"]]
    model = DepthAnything3.from_pretrained(da3).eval().to(device)
    depth, aux = estimate_one(model, image, camera, with_aux=True)
    save_rgb(output / "used.png", image)
    np.savez_compressed(output / "predicted.npz", depth=depth, **aux)


def inpaint(args):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image

    from .lora import ADAPTER_FILE, activate_adapter

    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    plan = json.loads(args.plan.read_text())
    seed = plan["generation_seeds"][1][0]
    device = args.device
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        args.sdxl,
        variant="fp16",
        torch_dtype=dtype,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, args.adapter)
    if device == "cuda":
        pipe.enable_sequential_cpu_offload()
    pipe.enable_vae_tiling()
    image = Image.open(args.inputs / "guide.png").convert("RGB")
    mask = Image.open(args.inputs / "edit.png").convert("L")
    with torch.inference_mode():
        rgb = pipe(
            image=image,
            mask_image=mask,
            prompt=plan["prompts"]["S01"],
            negative_prompt=plan["prompts"]["negative"],
            width=image.width,
            height=image.height,
            strength=0.72,
            num_inference_steps=16,
            guidance_scale=CFG,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
    raw = output / f"sdxl-{seed}.png"
    rgb.save(raw)
    write_report(
        output / "generation.json",
        {
            "device": device,
            "dtype": str(dtype),
            "seed": seed,
            "steps": 16,
            "strength": 0.72,
            "cfg": CFG,
            "input_sha256": digest(args.inputs / "sdxl-condition.npz"),
            "adapter_sha256": digest(args.adapter / ADAPTER_FILE),
        },
    )
    del pipe
    estimate_and_lock(args.inputs, raw, args.da3, device, output)


def project_sky(camera, observations):
    """Sample sky RGB by world ray direction, independent of camera translation."""
    rays = camera.rays().reshape(-1, 3)
    rgba = np.zeros((camera.height, camera.width, 4), np.uint8)
    for cam, image, sky in observations:
        projected = rays @ cam.world_to_camera[:, :3].T @ cam.intrinsic.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = projected[:, :2] / projected[:, 2:]
        xy, inside = pixels_at(uv, cam)
        x, y = xy.T
        use = (inside & (projected[:, 2] > 0) & sky[y, x]).reshape(rgba.shape[:2])
        rgba[use, :3] = image[y, x].reshape(*rgba.shape[:2], 3)[use]
        rgba[use, 3] = 255
    return rgba


def sky_layer(camera, observations):
    """Encode sky-labeled directional observations for the browser renderer."""
    rgba = project_sky(camera, observations)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not ok:
        raise OSError("Could not encode directional sky")
    projection = (camera.intrinsic @ camera.world_to_camera[:, :3]).T.ravel().tolist()
    return rgba, {
        "projection": projection,
        "png": "data:image/png;base64," + b64encode(encoded).decode("ascii"),
    }


def protected_footprints(layer, target, edit, observation):
    """Allow an edge splat to extend behind known foreground at the target."""
    footprint = footprint_inside_edit(layer, target, edit)
    edge = np.flatnonzero(~footprint)
    if not len(edge):
        return footprint
    uv, z = target.project(layer.means[edge])
    # Bound the projected ellipse by a disk including the pixel filter and
    # off-axis stretch. Test pixels against the same half-pixel raster centers.
    k = target.intrinsic
    slope = (uv - k[:2, 2]) / np.diag(k)[:2]
    max_variance = np.linalg.eigvalsh(layer.covars[edge])[:, -1]
    magnification_sq = (max(k[0, 0], k[1, 1]) / z)**2 * (1 + (slope**2).sum(axis=1))
    radius = 3.34 * np.sqrt(max_variance * magnification_sq + .3)
    center = np.floor(uv).astype(int)
    safe = np.ones(len(edge), bool)
    bound = int(np.ceil(radius.max())) + 1
    if bound > 14:
        # A near-camera outlier can span the frame. Clip each disk to the image
        # rather than scanning its diameter for every other splat.
        for i, ((u, v), r, depth) in enumerate(zip(uv, radius, z, strict=True)):
            x0, x1 = max(0, int(np.floor(u-r))), min(target.width, int(np.ceil(u+r))+1)
            y0, y1 = max(0, int(np.floor(v-r))), min(target.height, int(np.ceil(v+r))+1)
            if x1 <= x0 or y1 <= y0:
                continue
            area = np.s_[y0:y1, x0:x1]
            ys, xs = np.ogrid[y0:y1, x0:x1]
            disk = (xs+.5-u)**2 + (ys+.5-v)**2 <= r*r
            reference = observation.depth[area]
            behind = observation.supported[area] & (depth > reference + np.maximum(FOREGROUND_TOLERANCE_M, .025*reference))
            safe[i] = not np.any(disk & ~edit[area] & ~behind)
        footprint[edge] = safe
        return footprint
    for dy in range(-bound, bound + 1):
        for dx in range(-bound, bound + 1):
            x, y = (center + [dx, dy]).T
            inside = ((x >= 0) & (y >= 0) & (x < target.width) & (y < target.height)
                      & ((x + .5 - uv[:, 0])**2 + (y + .5 - uv[:, 1])**2 <= radius**2))
            ids = np.flatnonzero(inside & safe)
            x, y = x[ids], y[ids]
            depth = observation.depth[y, x]
            behind = observation.supported[y, x] & (
                z[ids] > depth + np.maximum(FOREGROUND_TOLERANCE_M, .025 * depth)
            )
            safe[ids] &= edit[y, x] | behind
    footprint[edge] = safe
    return footprint


def place_behind_occluder(layer, target, edit, prior):
    """Try bounded farther depths for blocked samples, keeping only actual behind-surface proposals."""
    inside, blocked = candidate_visibility(layer, target, edit, prior)
    footprint = protected_footprints(layer, target, edit, prior[-1][2])
    accepted = layer.take(inside & ~blocked & footprint)
    indices = np.flatnonzero(inside & blocked & footprint)
    origin = optical_center(target)
    added_by_scale = {}
    for scale in (1.025, 1.05, 1.10):
        if not len(indices):
            break
        proposal = layer.take(indices)
        proposal = replace(
            proposal,
            means=(origin + (proposal.means - origin) * scale).astype(
                layer.means.dtype
            ),
            covars=proposal.covars * scale**2,
        )
        inside, conflicts = candidate_visibility(proposal, target, edit, prior)
        behind = np.zeros(len(proposal), bool)
        # The last entry is the reference render at the new camera. Require an
        # independent historical occluder, including for very wide translations.
        for _, source, old in prior[:-1]:
            uv, z = source.project(proposal.means)
            xy, in_view = pixels_at(uv, source)
            x, y = xy.T
            depth = old.depth[y, x]
            behind |= (
                in_view
                & old.supported[y, x]
                & (z > depth + np.maximum(0.05, 0.025 * depth))
            )
        _, axial = target.project(proposal.means)
        keep = (
            inside
            & ~conflicts
            & behind
            & (axial < FAR_M)
            & protected_footprints(proposal, target, edit, prior[-1][2])
        )
        added_by_scale[str(scale)] = int(keep.sum())
        if keep.any():
            accepted = accepted.append(proposal.take(keep))
        indices = indices[~keep]
    return accepted, int(blocked.sum()), added_by_scale


def fuse(args):
    start, end, _, world, parent = read_worlds(args)
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    prior = []
    for name, pose in (
        ("S00", start),
        ("S01", end),
        ("middle", route_pose(start, end, args.seconds)),
    ):
        with np.load(args.inputs / (name + ".npz")) as d:
            if not np.allclose(d["pose"], pose):
                raise ValueError("Cached render pose differs from route")
            cam = camera_at(*pose)
            obs = Projection(*(d[k] for k in ("rgb", "depth", "alpha", "supported")))
            prior.append((name, cam, obs))
    target, before = prior[-1][1:]
    with np.load(args.inputs / "sdxl-condition.npz") as c:
        edit = c["edit"]
        image = read_rgb(args.generated / "used.png")
        if not np.array_equal(c["rgb"][~edit], image[~edit]):
            raise ValueError("New RGB outside mask differs from the locked source")
    with np.load(args.generated / "predicted.npz") as d:
        raw = d["depth"]
        sky = d["sky"] > 0.5
    raw = np.where(~sky, raw, np.nan)
    reference = np.where(before.supported, before.depth, 0.0)
    kept = before.supported & ~edit & interior(reference) & interior(raw)
    depth, cal = fit_depth(raw, reference, kept)
    valid = edit & np.isfinite(depth) & (depth > 0.30) & (depth < FAR_M)
    # A two-pixel stride produces large footprints which often cross the protected
    # wall outline. Sample the masked patch at its native resolution instead.
    if valid.any():
        layer = initialize(
            target, image, np.where(valid, depth, np.nan), 1, 2, max_depth_m=FAR_M
        )
        incoming, blocked, pushed = place_behind_occluder(layer, target, edit, prior)
    else:
        layer = incoming = world.take(slice(0, 0))
        blocked, pushed = 0, {}
    expanded = world.append(incoming)
    times = sorted({0.0, args.seconds / 2, args.seconds, (args.seconds + 2) / 2, 2.0})
    checks = []
    with np.load(args.s00 / "keyframe.npz") as d:
        sourcesky = d["sky"] > 0.5
    rgba, backdrop = sky_layer(
        target,
        [
            (target, image, sky),
            (camera_at(*start), read_rgb(args.s00 / "keyframe.png"), sourcesky),
        ],
    )
    np.savez_compressed(
        out / "sky-layer.npz",
        rgba=rgba,
        intrinsic=target.intrinsic,
        world_to_camera_rotation=target.world_to_camera[:, :3],
    )
    for seconds in times:
        camera = camera_at(*route_pose(start, end, seconds))
        old, new = render(world, camera), render(expanded, camera)
        new_pixels = ~old.supported & new.supported
        protection = preserved_metrics(old, new, old.supported)
        checks.append(
            {
                "seconds": seconds,
                "holes_before": int((~old.supported).sum()),
                "holes_after": int((~new.supported).sum()),
                "newly_supported": int(new_pixels.sum()),
                "protection": protection,
            }
        )
        if (
            seconds in (0.0, args.seconds, 2.0)
            and protection["new_foreground_fraction"] > MAX_PRIOR_OCCLUSION
        ):
            raise ValueError(f"Historical foreground changed at {seconds} s")
        if seconds == args.seconds:
            save_rgb(out / "before.png", old.rgb)
            save_rgb(out / "after-geometry.png", new.rgb)
            save_depth_mask(out / "filled.png", new_pixels)
            # Match the viewer's background compositing for this reference pose.
            from .town import sky_image

            background = sky_image(camera, SKY).astype(float)
            with_sky = new.rgb.astype(float) + (1 - new.alpha[..., None]) * (
                rgba[..., :3].astype(float) - background
            ) * (rgba[..., 3:] / 255.0)
            save_rgb(
                out / "after.png", np.rint(np.clip(with_sky, 0, 255)).astype(np.uint8)
            )
            checks[-1]["support_difference_vs_preparation"] = int(
                (old.supported != before.supported).sum()
            )
            checks[-1]["remaining_holes_with_sky_observation"] = int(
                (~new.supported & (rgba[..., 3] > 0)).sum()
            )
            checks[-1]["remaining_holes_without_sky_observation"] = int(
                (~new.supported & (rgba[..., 3] == 0)).sum()
            )
            for region, (x, y, X, Y) in {
                "left": (0, 0, 55, 360),
                "lower_right": (455, 245, 640, 360),
                "upper_right": (400, 0, 640, 95),
            }.items():
                roi = np.s_[y:Y, x:X]
                checks[-1][region] = {
                    "before": int((~old.supported[roi]).sum()),
                    "after": int((~new.supported[roi]).sum()),
                    "after_without_sky": int(
                        (~new.supported[roi] & (rgba[roi][..., 3] == 0)).sum()
                    ),
                }
    save_world(out / "world.npz", expanded, SKY)
    restored = load_world(out / "world.npz")[0]
    if any(
        not np.array_equal(v, getattr(restored, k)[: len(world)])
        for k, v in vars(world).items()
    ):
        raise ValueError("A previously stored Gaussian changed")
    viewer(
        out / "viewer.html",
        start,
        end,
        camera_at(*start),
        {"S01": args.s01 / "world.npz", "보완 후": out / "world.npz"},
        initial_time=args.seconds,
        sky_layers={"보완 후": backdrop},
    )
    write_report(
        out / "completion.json",
        {
            "seconds": args.seconds,
            "pose": route_pose(start, end, args.seconds),
            "calibration": cal,
            "input_sha256": digest(args.inputs / "sdxl-condition.npz"),
            "parent_sha256": parent["world_sha256"],
            "locked_sha256": digest(args.generated / "used.png"),
            "depth_sha256": digest(args.generated / "predicted.npz"),
            "world_sha256": digest(out / "world.npz"),
            "sky_layer_sha256": digest(out / "sky-layer.npz"),
            "edit_pixels": int(edit.sum()),
            "sky_in_edit": int((sky & edit).sum()),
            "candidates": len(layer),
            "blocked_at_initial_depth": blocked,
            "accepted_behind_occluder": pushed,
            "added": len(incoming),
            "world_gaussians": len(expanded),
            "checks": checks,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage, fields in (
        ("prepare", ("s00", "s01")),
        ("inpaint", ("inputs", "sdxl", "da3", "adapter")),
        ("fuse", ("s00", "s01", "inputs", "generated")),
    ):
        parser = sub.add_parser(stage)
        for field in ("plan", "output", *fields):
            parser.add_argument("--" + field, type=Path, required=True)
        if stage == "inpaint":
            parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        else:
            parser.add_argument("--seconds", type=float, default=1.19)
    args = p.parse_args()
    {"prepare": prepare, "inpaint": inpaint, "fuse": fuse}[args.stage](args)

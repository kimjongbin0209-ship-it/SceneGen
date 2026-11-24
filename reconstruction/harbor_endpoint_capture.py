"""Choose a translated stereo pair from D001/D087 and jointly inpaint native-resolution references."""

import argparse
import json
from dataclasses import replace

import cv2
import numpy as np

from . import harbor_camera_coverage as coverage
from . import harbor_map_patrol as patrol
from .bundle import digest
from .gaussian_cpu import render
from .geometry import pixels_at
from .harbor_dense_capture import OUT as BANK
from .harbor_dense_capture import write_json
from .harbor_surface_audit import ROOT
from .harbor_wall_stereo import latent_correspondences
from .keyframe_mask import optical_center
from .town import load_world

OUT = ROOT / "endpoint-stereo"
BASE = ROOT / "full-xyz-stop" / "world.npz"
SOURCES = ("D001-01", "D087-01")
SIZES = {"standard": (512, 288), "high": (1280, 720)}
PROMPT = "Street level photograph of the ancient harbor, limestone warehouse with timber doors. Worn limestone quay, sheltered turquoise bay, timber boats, warm afternoon light, natural materials. Architectural survey photograph, crisp external vertical limestone corner from roof eave to quay, clearly separated wall and turquoise water, sharply defined courses of weathered stone, deep focus."


def load_sources():
    items = []
    for name in SOURCES:
        with np.load(BANK / "frames" / (name + ".npz")) as f:
            items.append(
                (
                    patrol.camera(f["pose"]),
                    f["rgb"],
                    f["raw"].astype("f4") * float(f["scale"]),
                )
            )
    return items


def source_line(items):
    # Broad landmark annotations made on the original training RGBs: quay structure left upright,
    # and the second view's outer wall. Source appearances do not determine one exact 3D seam.
    bands = [(120, 152, 33, 159), (172, 192, 31, 177)]
    rays = []
    landmarks = []
    for (cam, rgb, _), (lo, hi, top, bottom) in zip(items, bands, strict=True):
        grad = abs(cv2.Sobel(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 0))
        x = int(lo + np.argmax(grad[95:143, lo : hi + 1].mean(0)))
        rays.append(cam.rays()[108, x][[0, 2]])
        landmarks.append([x, top, bottom])
    origins = [optical_center(v[0]) for v in items]
    dz = np.linalg.solve(
        np.column_stack((rays[0], -rays[1])), (origins[1] - origins[0])[[0, 2]]
    )
    if (dz < 1).any():
        raise ValueError("Training edges are not in front of the cameras")
    xz = origins[0][[0, 2]] + dz[0] * rays[0]
    heights = []
    for (cam, _, _), eye, t, (x, top, bottom) in zip(
        items, origins, dz, landmarks, strict=True
    ):
        heights.append([eye[1] + t * cam.rays()[y, x, 1] for y in (bottom, top)])
    # Cover the complete envelope (including the uncertain ends), not just the common middle.
    low = min(h[0] for h in heights) - 0.15
    high = max(h[1] for h in heights) + 0.15
    return xz, float(low), float(high), landmarks


def auxiliary(row, size):
    cam = patrol.camera(row["pose"]).resized(*size)
    yaw, pitch = np.radians([row["pose"][2], row["pitch_deg"]])
    front = np.array([np.cos(yaw), 0, np.sin(yaw)])
    right = np.array([-np.sin(yaw), 0, np.cos(yaw)])
    vertical = np.array([0, 1.0, 0])
    r = np.stack(
        (
            right,
            front * np.sin(pitch) - vertical * np.cos(pitch),
            front * np.cos(pitch) + vertical * np.sin(pitch),
        )
    )
    eye = np.array([row["pose"][0], row["height_m"], row["pose"][1]])
    k = cam.intrinsic.copy()
    k[0, 0] = k[1, 1] = size[0] / (2 * np.tan(np.radians(row["hfov_deg"] / 2)))
    return replace(cam, intrinsic=k, world_to_camera=np.c_[r, -r @ eye])


def ribbon(xz, heights, tangent, width, n):
    hh, ss = np.meshgrid(heights, np.linspace(-width, width, n), indexing="ij")
    return np.stack((xz[0] + ss * tangent[0], hh, xz[1] + ss * tangent[1]), -1).reshape(
        -1, 3
    )


def visible(camera, scene, points):
    uv, z = camera.project(points)
    xy, on = pixels_at(uv, camera)
    x, y = xy.T
    inside = (
        on
        & (z > 0.5)
        & (uv.min(1) >= 3)
        & (uv[:, 0] < camera.width - 3)
        & (uv[:, 1] < camera.height - 3)
    )
    return inside & (
        ~scene.supported[y, x]
        | (scene.alpha[y, x] < 0.65)
        | (scene.depth[y, x] >= z - np.maximum(0.20, 0.12 * z))
    )


def prepare():
    items = load_sources()
    xz, low, high, landmarks = source_line(items)
    loc = np.array([optical_center(v[0])[[0, 2]] for v in items])
    mid = loc.mean(0)
    direction = xz - mid
    direction /= np.linalg.norm(direction)
    right = direction[::-1] * [-1, 1]
    heights = np.linspace(low, high, 81)
    probes = ribbon(xz, heights, right, 0.32, 5)
    sky_world = load_world(BASE)[0]
    m = json.loads(coverage.PLAN.read_text())["map"]
    # The reserved center is used as an exclusion only. No C40 image, depth, or trace is loaded.
    from .harbor_dense_capture import EVIDENCE

    reserved = np.asarray(
        json.loads((EVIDENCE / "pair.json").read_text())["heldout"]["pose"][:2]
    )
    held_distance = 0.85
    options = []
    for advance in (-2.0, -0.95, 0.0, 0.95, 1.8):
        for side in (-1.6, -0.8, 0.0, 0.8, 1.6):
            center = mid + advance * direction + side * right
            yaw = patrol.look(center, xz)
            d = xz - center
            d /= np.linalg.norm(d)
            r = d[::-1] * [-1, 1]
            for b in (1.25, 1.85, 2.45, 3.05):
                pos = center + np.array([[-0.5], [0.5]]) * b * r
                if (
                    not coverage.walkable(pos, m, 0.20).all()
                    or np.min(np.linalg.norm(pos - reserved, axis=1)) < held_distance
                ):
                    continue
                dist = np.linalg.norm(pos[:, None] - loc, axis=2)
                # Each of the two nominated stations gets a nearby new camera.
                off = min(dist[0, 0] + dist[1, 1], dist[0, 1] + dist[1, 0])
                if np.min(dist) < 0.30 or off > 5.8:
                    continue
                for h in (1.15, 1.75, 2.40):
                    pitch = float(
                        np.degrees(
                            np.arctan2(
                                (low + high) / 2 - h, np.linalg.norm(xz - center)
                            )
                        )
                    )
                    for fov in (56.0, 68.0, 80.0, 88.0):
                        rows = [
                            {
                                "id": f"AX{i + 1}",
                                "pose": [*p.tolist(), yaw],
                                "pitch_deg": pitch,
                                "height_m": h,
                                "hfov_deg": fov,
                            }
                            for i, p in enumerate(pos)
                        ]
                        cams = [auxiliary(row, (96, 54)) for row in rows]
                        if any(
                            not (
                                (c.project(probes)[0] > 3).all()
                                and (
                                    c.project(probes)[0] < [c.width - 4, c.height - 4]
                                ).all()
                            )
                            for c in cams
                        ):
                            continue
                        metrics = []
                        for c in cams:
                            obs = render(sky_world, c)
                            metrics.append(visible(c, obs, probes).reshape(81, 5))
                        shared = metrics[0] & metrics[1]
                        rates = [
                            float(v.mean())
                            for v in (shared[:21], shared[21:-21], shared[-21:])
                        ]
                        # Prefer the worse endpoint, then total joint support and a moderate baseline.
                        key = (
                            min(rates[0], rates[2]),
                            sum(rates),
                            -fov,
                            -abs(b - 2.0),
                            -off,
                        )
                        options.append((key, rows, rates))
    if not options:
        raise ValueError("No valid auxiliary camera pair")
    _, rows, rates = max(options, key=lambda v: v[0])
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "sources": list(SOURCES),
        "source_landmarks_x_top_bottom": landmarks,
        "source_centers_xz": loc.tolist(),
        "proxy_xz": xz.tolist(),
        "height_range_m": [low, high],
        "tangent_xz": right.tolist(),
        "pair": rows,
        "planned_joint_clear_fraction_lower_middle_upper": rates,
        "candidate_pairs": len(options),
        "reserved_center_exclusion_m": held_distance,
        "baseline_m": float(
            np.linalg.norm(np.asarray(rows[0]["pose"][:2]) - rows[1]["pose"][:2])
        ),
        "base_sha256": digest(BASE),
        "pass_longest_strictly_above": 46,
        "base": "full-xyz-stop",
        "sizes": SIZES,
    }
    write_json(OUT / "plan.json", result)
    print(result, flush=True)


def warp_ref(src, rgb, z, dest):
    cam = src.resized(rgb.shape[1], rgb.shape[0])
    zz = cv2.resize(z, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
    eye = optical_center(cam)
    points = eye + cam.rays() * zz[..., None]
    uv, d = dest.project(points.reshape(-1, 3))
    xy, on = pixels_at(uv, dest)
    ids = np.flatnonzero(on & (d > 0.6) & (d < 40))
    px = xy[ids, 1] * dest.width + xy[ids, 0]
    order = np.lexsort((d[ids], px))
    px, ids = px[order], ids[order]
    pix, first = np.unique(px, return_index=True)
    shape = (dest.height, dest.width)
    colors = np.zeros((*shape, 3), "u1")
    dep = np.full(shape, np.inf, "f4")
    colors.reshape(-1, 3)[pix] = rgb.reshape(-1, 3)[ids[first]]
    dep.ravel()[pix] = d[ids[first]]
    return colors, dep


def resampling_grids(cams, xz, tangent, low, high):
    # A broad camera-facing strip provides masked spatial attention guidance only.
    points = ribbon(xz, np.linspace(low - 0.30, high + 0.30, 480), tangent, 1.65, 270)
    masks = []
    for cam in cams:
        uv, z = cam.project(points)
        hull = cv2.convexHull(np.rint(uv[z > 0.4]).astype("i4"))
        img = np.zeros((cam.height, cam.width), "u1")
        cv2.fillConvexPoly(img, hull, 1)
        masks.append(img.astype(bool))
    grids, valid = latent_correspondences(cams, masks, points)
    if not valid.any((1, 2)).all():
        raise ValueError("Joint latent exchange has no common edited rays")
    return masks, grids, valid


def architectural_reference(rgb):
    # Choose a drawing-like rendering explicitly, using only existing luminance transitions.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    original = lab[:, :, 0]
    local = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(12, 8)).apply(original)
    lum = 0.60 * original.astype("f4") + 0.40 * local.astype("f4")
    g1 = cv2.GaussianBlur(lum, (0, 0), 1.2)
    g4 = cv2.GaussianBlur(lum, (0, 0), 4.0)
    g9 = cv2.GaussianBlur(lum, (0, 0), 9.0)
    # Darken the darker side and brighten the lighter side of verified image edges.
    detail = 1.2 * (lum - g1) + 1.4 * (g1 - g4) + 0.8 * (g4 - g9)
    contrast = lum + np.clip(detail, -38, 34)
    lab[:, :, 0] = np.clip(contrast, 0, 255).astype("u1")
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def latent_callback(grid, mask, joint, trace):
    import torch

    def callback(_, index, t, tensors):
        latent = tensors["latents"]
        dest = torch.nn.functional.grid_sample(
            latent.flip(0).float(), grid, align_corners=False
        )
        new = (
            torch.where(
                mask,
                torch.lerp(latent.float(), dest, 0.35).to(latent.dtype),
                latent,
            )
            if joint
            else latent
        )
        trace.append(float((new - latent).abs().max()))
        return {"latents": new}

    return callback


def generate(stage):
    outline = stage in {"outline", "directional"}
    import torch
    from diffusers import (
        DPMSolverMultistepScheduler,
        StableDiffusionXLImg2ImgPipeline,
        StableDiffusionXLInpaintPipeline,
    )
    from PIL import Image

    from .lora import ADAPTER_FILE, activate_adapter

    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal device unavailable")
    plan = json.loads((OUT / "plan.json").read_text())
    if plan["base_sha256"] != digest(BASE):
        raise ValueError("Changed source world")
    items = load_sources()
    neg = json.loads(coverage.PLAN.read_text())["prompts"]["negative"]
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        str(patrol.PUBLIC / "sdxl-base-1.0"),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, patrol.bench.ADAPTER)
    pipe.to("mps")
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
    paint = StableDiffusionXLInpaintPipeline.from_pipe(pipe, torch_dtype=torch.float16)
    paint.set_progress_bar_config(disable=True)
    pipe.enable_vae_tiling()
    pipe.enable_vae_slicing()
    torch.set_num_threads(3)
    with torch.inference_mode():
        encoded = pipe.encode_prompt(prompt=PROMPT, negative_prompt=neg, device="mps")
    embeddings = dict(
        zip(
            (
                "prompt_embeds",
                "negative_prompt_embeds",
                "pooled_prompt_embeds",
                "negative_pooled_prompt_embeds",
            ),
            encoded,
            strict=True,
        )
    )
    for model in (pipe, paint):
        model.text_encoder = None
        model.text_encoder_2 = None
    import gc

    gc.collect()
    torch.mps.empty_cache()
    print("paired fp16 pipelines ready", flush=True)
    world = load_world(BASE)[0]
    xz = np.array(plan["proxy_xz"])
    tangent = np.array(plan["tangent_xz"])
    low, high = plan["height_range_m"]
    rows = plan["pair"]
    for label, size in [(stage, SIZES["high"])] if outline else SIZES.items():
        folder = OUT / label
        folder.mkdir(exist_ok=True)
        cams = [auxiliary(row, size) for row in rows]
        refs = []
        for i, (_, original, _) in enumerate(items):
            inp = Image.fromarray(original).resize(size, Image.Resampling.LANCZOS)
            if outline:
                native = Image.open(
                    OUT / "high" / (SOURCES[i] + "-reference.png")
                ).convert("RGB")
                if native.size != size:
                    raise ValueError("Unexpected source resolution")
                ref = Image.fromarray(architectural_reference(np.asarray(native)))
            else:
                with torch.inference_mode():
                    ref = pipe(
                        image=inp,
                        **embeddings,
                        strength=0.43,
                        num_inference_steps=28,
                        guidance_scale=5.0,
                        original_size=size[::-1],
                        target_size=size[::-1],
                        generator=torch.Generator(device="cpu").manual_seed(851400 + i),
                    ).images[0]
            ref.save(folder / (SOURCES[i] + "-reference.png"))
            refs.append(np.asarray(ref))
            print("reference", label, SOURCES[i], ref.size, flush=True)
        masks, grids, valid = resampling_grids(cams, xz, tangent, low, high)
        context = []
        guide = []
        for i, cam in enumerate(cams):
            obs = render(world, cam)
            im = obs.rgb.copy()
            minz = np.full(im.shape[:2], np.inf, "f4")
            for j, (src, _, z) in enumerate(items):
                rgb, zz = warp_ref(src, refs[j], z, cam)
                take = (
                    np.isfinite(zz)
                    & (zz < minz)
                    & (~obs.supported | (zz < obs.depth * 1.2 + 0.25))
                )
                im[take] = rgb[take]
                minz[take] = zz[take]
            # Strip edit starts from low-frequency context; fine stereo features must be painted.
            small = cv2.resize(im, (32, 18), interpolation=cv2.INTER_AREA)
            init = np.where(
                masks[i][..., None],
                cv2.resize(small, size, interpolation=cv2.INTER_CUBIC),
                im,
            )
            context.append(im)
            guide.append(Image.fromarray(init))
            Image.fromarray(init).save(folder / f"guide-{i}.png")
            Image.fromarray(masks[i].astype("u1") * 255).save(folder / f"mask-{i}.png")
        g = torch.from_numpy(grids).to("mps")
        m = torch.from_numpy(valid).to("mps")[:, None]
        if label == "directional":
            # AX1 supplies detail throughout denoising. Only AX2 receives the projected signal.
            valid[0] = False
            m = torch.from_numpy(valid.copy()).to("mps")[:, None]
        for mode in ("joint",) if label != "high" else ("independent", "joint"):
            trace = []

            with torch.inference_mode():
                pics = paint(
                    **{
                        k: v.repeat((2,) + (1,) * (v.ndim - 1))
                        for k, v in embeddings.items()
                    },
                    image=guide,
                    mask_image=[
                        Image.fromarray(mask.astype("u1") * 255) for mask in masks
                    ],
                    width=size[0],
                    height=size[1],
                    strength=0.8,
                    num_inference_steps=28,
                    guidance_scale=5.0,
                    original_size=size[::-1],
                    target_size=size[::-1],
                    generator=[
                        torch.Generator(device="cpu").manual_seed(851410 + i)
                        for i in range(2)
                    ],
                    callback_on_step_end=latent_callback(g, m, mode == "joint", trace),
                ).images
            if not np.isfinite(trace).all() or (mode == "joint" and min(trace) <= 0):
                raise RuntimeError("Invalid joint denoising")
            for i, pic in enumerate(pics):
                rgb = np.where(masks[i][..., None], np.array(pic), context[i])
                if rgb[masks[i]].std(axis=0).max() < 1:
                    raise RuntimeError("Degenerate edited view")
                Image.fromarray(rgb).save(folder / f"{mode}-{i}.png")
            write_json(
                folder / (mode + ".json"),
                {
                    "resolution": size,
                    "adapter": digest(patrol.bench.ADAPTER / ADAPTER_FILE),
                    "source_sha256": [
                        digest(BANK / "frames" / (s + ".npz")) for s in SOURCES
                    ],
                    "reference_seed": [851400, 851401],
                    "pair_seed": [851410, 851411],
                    "steps": len(trace),
                    "strength": 0.8,
                    "coupled_cells": valid.sum((1, 2)).tolist()
                    if mode == "joint"
                    else [0, 0],
                    "latent_change": trace,
                    "mask_px": [int(mm.sum()) for mm in masks],
                    "prompt": PROMPT,
                    "mode": mode,
                    "exchange": "AX1 to AX2" if label == "directional" else mode,
                    "reference_processing": "multiscale luminance contrast"
                    if outline
                    else "native SDXL",
                },
            )
            print("finished", label, mode, size, len(trace), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "generate", "outline", "directional"))
    stage = p.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        generate(stage)

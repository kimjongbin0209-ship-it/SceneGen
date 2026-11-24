"""Inpaint the largest interior disocclusion and validate its 3D contribution."""

import argparse
import gc
import json

import cv2
import numpy as np
from PIL import Image

from . import harbor_map_patrol as patrol
from .bundle import digest
from .geometry import initialize
from .harbor_dense_capture import write_json
from .harbor_endpoint_capture import SOURCES
from .harbor_map_patrol import camera
from .harbor_native_references import OUT as REFS
from .harbor_native_world import OUT, projected_view
from .lora_reconstruction import read_rgb
from .lucid_da2 import MetricDepth
from .town import load_world, save_world
from .warehouse_budget import protect


def paint(out=OUT, info=None):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLInpaintPipeline

    from .lora import activate_adapter

    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal is required for the local SDXL inpaint")
    rgb = read_rgb(out / "middle-guide.png")
    mask = cv2.imread(str(out / "middle-mask.png"), 0)
    w, h = rgb.shape[1::-1]
    low = cv2.resize(rgb, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    hint = cv2.resize(
        cv2.inpaint(low, m, 3, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_CUBIC
    )
    guide = np.where(mask[..., None] > 0, hint, rgb)
    if info is None:
        info = json.loads((REFS / (SOURCES[0] + ".json")).read_text())
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(patrol.PUBLIC / "sdxl-base-1.0"),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, patrol.bench.ADAPTER)
    pipe.to("mps")
    pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
    with torch.inference_mode():
        enc = pipe.encode_prompt(
            prompt=info["prompt"], negative_prompt=info["negative"], device="mps"
        )
        pipe.text_encoder = pipe.text_encoder_2 = None
        gc.collect()
        torch.mps.empty_cache()
        emb = dict(
            zip(
                (
                    "prompt_embeds",
                    "negative_prompt_embeds",
                    "pooled_prompt_embeds",
                    "negative_pooled_prompt_embeds",
                ),
                enc,
                strict=True,
            )
        )
        image = pipe(
            **emb,
            image=Image.fromarray(guide),
            mask_image=Image.fromarray(mask),
            width=w,
            height=h,
            original_size=(h, w),
            target_size=(h, w),
            strength=0.78,
            num_inference_steps=28,
            guidance_scale=5.5,
            generator=torch.Generator(device="cpu").manual_seed(851440),
        ).images[0]
    result = np.where(mask[..., None] > 0, np.array(image), rgb)
    Image.fromarray(result).save(out / "middle-inpaint.png")
    write_json(
        out / "inpaint-settings.json",
        {
            "guide_sha256": digest(out / "middle-guide.png"),
            "mask_sha256": digest(out / "middle-mask.png"),
            "seed": 851440,
            "strength": 0.78,
            "steps": 28,
            "new_rgb_sha256": digest(out / "middle-inpaint.png"),
            "adapter_sha256": info["adapter_sha256"],
        },
    )
    print("SDXL inpaint saved", flush=True)


def integrate(out=OUT, world_path=None, cameras=None, source=4):
    world, sky = load_world(world_path or out / "two-views.npz")
    data = json.loads((out / "route.json").read_text())
    rgb = read_rgb(out / "middle-inpaint.png")
    cam = camera(data["completion_pose"]).resized(*rgb.shape[1::-1])
    with np.load(out / "middle-input.npz") as f:
        eligible, z, alpha = f["eligible"], f["depth"], f["alpha"]
    processed = cv2.imread(str(out / "middle-mask.png"), 0) > 0
    model = MetricDepth("Outdoor", "cpu")
    raw, _ = model.estimate(rgb)
    previous = read_rgb(out / "middle-guide.png")
    if not np.array_equal(rgb[~processed], previous[~processed]):
        raise ValueError("Changed fixed context")
    locked = (~processed) & (alpha > 0.85) & (z > 0.3) & (z < 50) & (raw > 0.15)
    nearby = (
        cv2.dilate(processed.astype("u1"), np.ones((81, 81), "u1")).astype(bool)
        & locked
    )
    anchors = nearby if nearby.sum() >= 250 else locked
    ratios = z[anchors] / raw[anchors]

    def insufficient(reason):
        if world_path is None:
            raise ValueError(reason)
        save_world(out / "world.npz", world, sky)
        write_json(
            out / "completion.json",
            {
                "eligible_pixels": int(eligible.sum()),
                "accepted": False,
                "reason": reason,
                "inserted": 0,
                "pixels_filled": 0,
                "final_count": len(world),
            },
        )

    if len(ratios) < 100:
        return insufficient("Too few depth registration anchors")
    middle = np.median(ratios)
    stable = abs(np.log(ratios / middle)) < 0.20
    if stable.sum() < 100:
        return insufficient("Insufficient depth alignment inliers")
    scale = float(np.median(ratios[stable]))
    aligned = scale * raw
    np.savez_compressed(
        out / "middle-depth.npz",
        z=aligned,
        scale=scale,
        source=digest(out / "middle-inpaint.png"),
    )
    # Reject steep relative discontinuities and newly hallucinated blue sky as solid geometry.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sky_like = (
        (hsv[..., 0] >= 92)
        & (hsv[..., 0] <= 121)
        & (hsv[..., 1] > 36)
        & (cam.rays()[..., 1] > 0.03)
    )
    usable = eligible & ~sky_like
    depth = np.where(usable, aligned, np.nan).astype("f4")
    lattice = depth[1::2, 1::2]
    if not ((lattice > 0.03) & (lattice < 65)).any():
        return insufficient("No eligible depth samples")
    cloud = initialize(cam, rgb, depth, 2, source, max_depth_m=65)
    cloud.opacity[:] = 0.91
    locks = []
    if cameras is None:
        cameras = [
            (
                name,
                camera(
                    json.loads((REFS / (name + ".json")).read_text())["pose"]
                ).resized(768, 432),
            )
            for name in SOURCES
        ]
    from .gaussian_cpu import fragments

    for name, c in cameras:
        if not len(fragments(cloud, c)[0]):
            continue
        prior = projected_view(world, c, sky)
        locks.append((name, c, np.where(prior.supported, prior.depth, np.nan)))
    keep = protect(cloud, locks, False)
    cand = cloud.take(keep)
    trial = world.append(cand)
    actual = projected_view(trial, cam, sky)
    newly_supported = int((eligible & actual.supported).sum())
    guards = {}
    for name, c, ref in locks:
        obs = projected_view(trial, c, sky)
        known = np.isfinite(ref)
        guards[name] = {
            "new_foreground": int(
                (
                    known
                    & obs.supported
                    & (obs.depth < ref - np.maximum(0.12, 0.10 * ref))
                ).sum()
            ),
            "lost": int((known & ~obs.supported).sum()),
        }
    accept = newly_supported > 0 and all(not any(g.values()) for g in guards.values())
    final = trial if accept else world
    save_world(out / "world.npz", final, sky)
    write_json(
        out / "completion.json",
        {
            "eligible_pixels": int(eligible.sum()),
            "depth_scale": scale,
            "aligned_pixels": int(stable.sum()),
            "candidates": len(cloud),
            "passed_source_protection": len(cand),
            "accepted": accept,
            "inserted": len(cand) if accept else 0,
            "candidate_pixels_filled": newly_supported,
            "pixels_filled": newly_supported if accept else 0,
            "protected_source_views": guards,
            "final_count": len(final),
        },
    )
    print("completion", len(cand), newly_supported, accept, guards, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["paint", "fuse"])
    (paint if parser.parse_args().stage == "paint" else integrate)()

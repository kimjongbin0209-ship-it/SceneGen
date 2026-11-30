"""Run controlled outpainting and depth-scale ablations on one CUDA device."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
from diffusers import EulerDiscreteScheduler
import numpy as np
from PIL import Image
import torch

from meadow_panorama import panorama_camera
from meadow_shared_depth import smoothstep
from reconstruction.cuda import MemoryBudget
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.meadow_world import STRIDE, surface
from synchronized_scene import outpaint, panorama_input, window_weights
from village import load_pipeline, sample
from village_route import save_layers


@torch.inference_mode()
def independent_outpaint(pipe, scene, settings, guide, exact):
    """Match the production settings, with separate Euler states until the final blend."""
    height, width = guide.shape[:2]
    pixels_per_latent = pipe.vae_scale_factor
    tile_px = settings["tile_px"]
    tile = tile_px // pixels_per_latent
    advance = (width - tile_px) // pixels_per_latent
    overlap = tile - advance
    crops = (slice(0, tile), slice(advance, advance + tile))
    device = torch.device("cuda")
    weights = window_weights(tile, overlap, device)

    pipe.vae.enable_tiling()
    pipe.vae.to(torch.float32)
    rgb = torch.from_numpy(guide).to(device=device, dtype=torch.float32)
    image = rgb.permute(2, 0, 1)[None] / 127.5 - 1.
    clean = pipe.vae.encode(image).latent_dist.mode() * pipe.vae.config.scaling_factor
    edit = torch.from_numpy((~exact).astype("f4")).to(device)[None, None]
    edit = torch.nn.functional.max_pool2d(edit, pixels_per_latent, pixels_per_latent) > 0
    noise = torch.randn(clean.shape, generator=torch.Generator("cpu").manual_seed(settings["seed"]),
                        dtype=torch.float32).to(device)
    positive, negative, pooled, pooled_negative = pipe.encode_prompt(
        prompt=scene["outpaint_prompt"], prompt_2=scene["outpaint_prompt_2"],
        negative_prompt=scene["negative_prompt"], negative_prompt_2=scene["negative_prompt_2"],
        device=device, do_classifier_free_guidance=True,
    )
    embeddings = torch.cat([negative, positive])
    text = torch.cat([pooled_negative, pooled])
    conditions = [
        torch.tensor([[height, width, 0, x, height, tile_px]], device=device,
                     dtype=embeddings.dtype).repeat(2, 1)
        for x in (0, width - tile_px)
    ]
    steps = settings["steps"]
    begin = steps - max(1, round(steps * settings["strength"]))
    schedulers = [EulerDiscreteScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
                  for _ in crops]
    for scheduler in schedulers:
        scheduler.set_timesteps(steps, device=device)
        scheduler.set_begin_index(begin)
    sigmas = schedulers[0].sigmas
    starting = clean + noise * sigmas[begin].to(device)
    latents = [starting[..., crop].clone() for crop in crops]
    differences = []
    for i, time in enumerate(schedulers[0].timesteps[begin:]):
        sigma = sigmas[begin + i].to(device)
        reference = clean + noise * sigmas[begin + i + 1].to(device)
        estimates = []
        for k, (crop, scheduler) in enumerate(zip(crops, schedulers, strict=True)):
            latent = latents[k]
            scaled = scheduler.scale_model_input(latent, time)
            raw = pipe.unet(
                torch.cat([scaled, scaled]).to(pipe.unet.dtype), time,
                encoder_hidden_states=embeddings,
                added_cond_kwargs={"text_embeds": text, "time_ids": conditions[k]},
                return_dict=False,
            )[0].float()
            no, yes = raw.chunk(2)
            epsilon = no + settings["guidance"] * (yes - no)
            estimates.append(latent - sigma * epsilon)
            next_latent = scheduler.step(epsilon, time, latent, return_dict=False)[0]
            latents[k] = torch.where(edit[..., crop], next_latent, reference[..., crop])
        differences.append(float((estimates[0][..., -overlap:] - estimates[1][..., :overlap]).abs().mean()))
        if i % 6 == 0:
            print(f"Independent denoising step {i + 1}/{steps - begin}", flush=True)

    merged = torch.zeros_like(clean)
    for crop, weight, latent in zip(crops, weights, latents, strict=True):
        merged[..., crop] += latent * weight
    decoded = pipe.vae.decode(merged.float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
    image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
    return np.array(image), {
        "steps": len(differences),
        "first_overlap_x0_difference": differences[0],
        "last_overlap_x0_difference": differences[-1],
        "per_step_overlap_x0_difference": differences,
        "tile_overlap_px": overlap * pixels_per_latent,
    }


def blend_canvas(guide, generated, distances, editable_rim):
    retain = smoothstep((distances - editable_rim + 18.) / 23.)
    return np.rint(retain[..., None] * guide + (1. - retain[..., None]) * generated).astype("u1")


def depth_ablation(anchor_z, wide_z, exact, origin, tile):
    """Vary only the scale fit, using blocked holdout pixels from the same two depth predictions."""
    top, left = origin
    height, width = anchor_z.shape
    patch = (slice(top, top + height), slice(left, left + width))
    wide_anchor = wide_z[patch]
    valid = (exact[patch] & np.isfinite(anchor_z) & (anchor_z > .25)
             & np.isfinite(wide_anchor) & (wide_anchor > .25))
    y, x = np.indices(anchor_z.shape)
    held_out = ((x // 32 + 3 * (y // 32)) % 4) == 0
    fit, validation = valid & ~held_out, valid & held_out
    width_wide = wide_z.shape[1]
    advance = width_wide - tile
    left_fit = fit & (x + left < tile)
    right_fit = fit & (x + left >= advance)
    if min(fit.sum(), validation.sum(), left_fit.sum(), right_fit.sum()) == 0:
        raise ValueError("Depth calibration needs valid fit and held-out samples.")

    def gain(mask):
        return float(np.clip(np.median(anchor_z[mask] / wide_anchor[mask]), .55, 1.85))

    shared_gain = gain(fit)
    tile_gains = (gain(left_fit), gain(right_fit))
    weights = window_weights(tile, tile - advance, torch.device("cpu"))
    profile = np.zeros(width_wide, dtype=wide_z.dtype)
    profile[:tile] = weights[0].numpy().ravel() * tile_gains[0]
    profile[advance:] += weights[1].numpy().ravel() * tile_gains[1]
    shared = (wide_z * shared_gain).clip(.38, 108.)
    tiled = (wide_z * profile[None, :]).clip(.38, 108.)

    def errors(depth):
        absolute = np.abs(depth[patch][validation] - anchor_z[validation])
        relative = absolute / anchor_z[validation]
        return {
            "median_abs_m": float(np.median(absolute)),
            "mean_abs_m": float(absolute.mean()),
            "median_abs_relative": float(np.median(relative)),
            "mean_abs_relative": float(relative.mean()),
            "p90_abs_relative": float(np.percentile(relative, 90)),
        }

    return shared, tiled, {
        "split": "32 px blocks: (x // 32 + 3 * (y // 32)) % 4 == 0 held out",
        "fit_samples": int(fit.sum()),
        "validation_samples": int(validation.sum()),
        "tile_fit_samples": [int(left_fit.sum()), int(right_fit.sum())],
        "shared_gain": shared_gain,
        "tile_gains": list(tile_gains),
        "shared_holdout": errors(shared),
        "tile_holdout": errors(tiled),
    }


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_worlds(output, camera, rgb_shared, rgb_independent, shared_depth, tiled_depth):
    valid = np.isfinite(shared_depth) & np.isfinite(tiled_depth)
    sample_mask = valid[1::STRIDE, 1::STRIDE]
    reference = surface(camera, rgb_shared, shared_depth, valid, 31)
    tiled = surface(camera, rgb_shared, tiled_depth, valid, 31)
    independent_rgb = rgb_independent[1::STRIDE, 1::STRIDE][sample_mask].astype("f4") / 255.
    if len(independent_rgb) != len(reference) or not np.array_equal(reference.rgb, tiled.rgb):
        raise ValueError("The depth experiment must keep all source RGB samples fixed.")
    independent = replace(reference, rgb=independent_rgb)
    empty = reference.take(slice(0, 0))
    for name, field in (("shared", reference), ("independent_rgb", independent), ("tile_depth", tiled)):
        save_layers(output / f"{name}.npz", field, empty)
    return {
        "gaussians": len(reference),
        "rgb_shared_sha256": array_digest(reference.rgb),
        "rgb_tile_depth_sha256": array_digest(tiled.rgb),
        "coordinates_shared_sha256": array_digest(reference.means),
        "coordinates_independent_rgb_sha256": array_digest(independent.means),
        "covariance_shared_sha256": array_digest(reference.covars),
        "covariance_independent_rgb_sha256": array_digest(independent.covars),
        "depth_geometry_changed_points": int(np.count_nonzero(np.any(tiled.means != reference.means, axis=1))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "sdxl", "depth", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--anchor", type=Path, help="Use the exact saved RGB anchor for the selected scene.")
    parser.add_argument("--reference-panorama", type=Path, help="Check the shared run against the saved RGB.")
    args = parser.parse_args()
    cfg = json.loads(args.input.read_text())
    scene = cfg["build"] | cfg["scenes"][args.scene] | {"id": args.scene}
    sync = cfg["synchronization"]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    width, height = sync["size_px"]
    camera = panorama_camera((0, 0, 0), {"reference_size_px": scene["size_px"], "size_px": sync["size_px"]})
    meter = MemoryBudget(BUDGET_BYTES)
    print(args.scene, torch.cuda.get_device_name(0), flush=True)
    with meter:
        with meter.measure("both_denoising_variants"):
            pipe = load_pipeline(args.sdxl, "cuda")
            if args.anchor is None:
                anchor = sample(pipe, scene, scene["seed"])
            else:
                with Image.open(args.anchor) as image:
                    anchor = np.array(image.convert("RGB"))
            if tuple(anchor.shape[1::-1]) != tuple(scene["size_px"]):
                raise ValueError("Anchor dimensions must match the configured scene.")
            guide, exact, distances, origin = panorama_input(anchor, width, height, sync["context_rim_px"])
            shared_decoded, shared_stats = outpaint(pipe, scene, sync, guide, exact)
            independent_decoded, independent_stats = independent_outpaint(pipe, scene, sync, guide, exact)
            if not np.isclose(shared_stats["first_overlap_x0_difference"],
                              independent_stats["first_overlap_x0_difference"], atol=5e-5):
                raise ValueError("The denoising conditions must begin with the same crop predictions.")
            rim = sync["context_rim_px"]
            shared = blend_canvas(guide, shared_decoded, distances, rim)
            independent = blend_canvas(guide, independent_decoded, distances, rim)
            protected = distances >= rim + 5
            if not np.array_equal(shared[protected], guide[protected]) or not np.array_equal(
                independent[protected], guide[protected]
            ):
                raise ValueError("The protected RGB anchor must be unchanged in both conditions.")
            del pipe
            torch.cuda.empty_cache()
        with meter.measure("depth_and_gaussian_controls"):
            depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            anchor_z, _ = depth.estimate(anchor)
            wide_z, _ = depth.estimate(shared)
            depth_info = depth.info
            del depth
            torch.cuda.empty_cache()
            wide_shared, wide_tiled, fit = depth_ablation(anchor_z, wide_z, exact, origin, sync["tile_px"])
            controls = build_worlds(output, camera, shared, independent, wide_shared, wide_tiled)
    for name, rgb in (("anchor", anchor), ("shared-rgb", shared), ("independent-rgb", independent)):
        Image.fromarray(rgb).save(output / f"{name}.png")
    archived_rgb_match = {}
    if args.reference_panorama:
        with Image.open(args.reference_panorama) as image:
            saved = np.array(image.convert("RGB"))
        differences = np.abs(saved.astype(np.int16) - shared.astype(np.int16))
        archived_rgb_match = {"archived_panorama_sha256": checksum(args.reference_panorama),
                              "identical": bool(np.array_equal(saved, shared)),
                              "mean_abs_rgb_8bit": float(differences.mean())}
    write_record(output / "preparation.json", {
        "scene": args.scene,
        "settings_sha256": checksum(args.input),
        "anchor_file_sha256": checksum(args.anchor) if args.anchor else None,
        "anchor_rgb_sha256": array_digest(anchor),
        "shared_rgb_sha256": array_digest(shared),
        "independent_rgb_sha256": array_digest(independent),
        "archived_rgb_match": archived_rgb_match,
        "protected_pixel_count": int(protected.sum()),
        "protected_rgb_identical": True,
        "denoising": {"shared": shared_stats, "independent": independent_stats},
        "depth": fit | {"raw_anchor_sha256": array_digest(anchor_z), "raw_wide_sha256": array_digest(wide_z),
                        "model": depth_info},
        "controls": controls,
        "memory": meter.report(),
    })
    print(f"Completed controlled worlds in {output}", flush=True)


if __name__ == "__main__":
    main()

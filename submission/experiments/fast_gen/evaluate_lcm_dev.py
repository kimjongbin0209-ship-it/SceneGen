"""Evaluate the LCM study on the eight development examples before the final routes."""

import argparse
import gc
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

import distill_lora as lora
from compare_steps import gradient_error, psnr, read, rgb, view_metrics
from lcm_sampling import PanoramaPrediction, decode_panorama, distilled_grid, matched_grid, sample_panorama
from probe_schedules import masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.geometry import camera_at, panorama_camera, surface
from reconstruction.masks import smoothstep
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, write_record
from synchronized_scene import load_pipeline
from train_distillation import load_examples


BANKS = (0, 1, 2)
CASES = ("euler", "lcm-matched", "lcm-mse", "lcm-huber")
LABELS = ("Euler | Prior LoRA", "LCM | Prior LoRA", "LCM | Team MSE", "LCM | Team Pseudo-Huber")


def generate(args, rows, settings, meter):
    cfg = settings["synchronization"]
    with meter.measure("cached_development_sampling"):
        pipe = load_pipeline(args.sdxl, "cuda")
        pipe.vae.enable_tiling()
        pipe.vae.to(torch.float32)
        adapters = lora.install(pipe.unet)
        weights = {case: load_file(str(path)) for case, path in zip(
            CASES, (args.previous, args.previous, args.mse, args.huber), strict=True,
        )}
        for record, tensors in rows:
            key = record["id"]
            cached = args.cache / key
            anchor = rgb(cached / "anchor.png")
            guide, exact, distance, _, _, _ = masks(anchor, cfg)
            rim = cfg["context_rim_px"]
            retain = smoothstep((distance - rim + 18.) / 23.)[..., None]
            core = distance >= rim + 5
            guide_latent, noise, edit, embedding, pooled = (
                tensors[name].to("cuda") for name in ("guide", "noise", "edit", "embedding", "pooled")
            )
            schedule = record["schedule"]
            predict = PanoramaPrediction(pipe.unet, record["resolution_px"], record["tile_px"],
                                         record["vae_scale"], embedding, pooled)
            panels = [("19 | Teacher", rgb(cached / "panorama.png"))]
            for case, label in zip(CASES, LABELS, strict=True):
                lora.restore(adapters, weights[case])
                distilled = case in {"lcm-mse", "lcm-huber"}
                if distilled:
                    times, sigmas = distilled_grid(pipe.scheduler.alphas_cumprod, schedule["start_timestep"],
                                                    schedule["start_sigma"])
                else:
                    times, sigmas = matched_grid(schedule)
                banks = (None,) if case == "euler" else BANKS
                for bank in banks:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    latent, _, hashes = sample_panorama(
                        predict, guide_latent, edit, noise, times, sigmas,
                        None if distilled else schedule["guidance"], record["outpaint_seed"], bank,
                    )
                    raw = np.array(pipe.image_processor.postprocess(
                        decode_panorama(pipe.vae, latent), output_type="pil",
                    )[0])
                    canvas = np.rint(retain * guide + (1 - retain) * raw).astype("u1")
                    if not np.array_equal(canvas[core], guide[core]):
                        raise ValueError(f"{key} {case} changed protected RGB.")
                    folder = args.output / key / (case if bank is None else f"{case}-{bank}")
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(canvas).save(folder / "panorama.png")
                    write_record(folder / "sample.json", {
                        "case": case, "bank": bank, "renoise_sha256": hashes, "timesteps": times,
                        "sigmas": sigmas, "sampling_decode_seconds": perf_counter() - start,
                    })
                    if bank in (None, 0):
                        panels.append((label, canvas))
            sheet(panels, args.output / key / "panoramas.jpg", columns=3, cell=(620, 272))
            print(f"Development sampled {key}", flush=True)
        del predict, adapters, pipe
        gc.collect()
        torch.cuda.empty_cache()


def record_views(renderer, depth, image, settings, anchor_z, exact, placement):
    top, left = placement
    h, w = anchor_z.shape
    wide_z, _ = depth.estimate(image)
    crop = wide_z[top:top+h, left:left+w]
    valid = exact[top:top+h, left:left+w] & (anchor_z > .25) & np.isfinite(crop) & (crop > .25)
    gain = float(np.clip(np.median(anchor_z[valid] / crop[valid]), .55, 1.85))
    aligned = (wide_z * gain).clip(.38, 108.)
    build, cfg = settings["build"], settings["synchronization"]
    camera = panorama_camera((0, 0, 0), {"reference_size_px": build["size_px"], "size_px": cfg["size_px"]})
    cloud = surface(camera, image, aligned, np.isfinite(aligned), 31)
    poses = [pose for pose in build["route"] if pose.get("id") in {"left", "forward", "right"}]
    poses.append(build["route"][-1] | {"id": "return"})
    return gain, {
        pose["id"]: observe(renderer, cloud, cloud.take(slice(0, 0)),
                            camera_at(*pose["pose"], size=tuple(build["frame_px"])))[0]
        for pose in poses
    }


def evaluate(args, rows, settings, meter):
    renderer = Renderer(160)
    evidence = []
    with meter.measure("development_depth_and_cameras"):
        depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
        for record, _ in rows:
            key = record["id"]
            cached = args.cache / key
            teacher = rgb(cached / "panorama.png")
            anchor = rgb(cached / "anchor.png")
            _, exact, _, placement, outside, band = masks(anchor, settings["synchronization"])
            anchor_z, _ = depth.estimate(anchor)
            _, targets = record_views(renderer, depth, teacher, settings, anchor_z, exact, placement)
            stable_masks = {pose: stable(view) for pose, view in targets.items()}
            for path in sorted((args.output / key).glob("*/sample.json")):
                values = read(path)
                image = rgb(path.parent / "panorama.png")
                gain, views = record_views(renderer, depth, image, settings, anchor_z, exact, placement)
                evidence.append({
                    **values, "scene": key, "family": record["family"], "depth_scale": gain,
                    "editable_psnr_db": psnr(image, teacher, ~exact),
                    "outside_psnr_db": psnr(image, teacher, outside),
                    "blend_gradient_mae_8bit": gradient_error(image, teacher, band),
                    "views": {pose: view_metrics(view, targets[pose], stable_masks[pose])
                              for pose, view in views.items()},
                })
            print(f"Development evaluated {key}", flush=True)
    summary = {}
    for case in CASES:
        measurements = [r for r in evidence if r["case"] == case]
        errors = [r["views"]["return"]["depth_absrel"] for r in measurements]
        if any(error is None or not np.isfinite(error) for error in errors):
            raise ValueError(f"{case} lacked stable shared depth in a development camera.")
        summary[case] = {
            "cases": len(measurements), "mean_editable_psnr_db": mean(r["editable_psnr_db"] for r in measurements),
            "mean_return_depth_absrel": mean(errors), "worst_return_depth_absrel": max(errors),
            "mean_blend_gradient_mae_8bit": mean(r["blend_gradient_mae_8bit"] for r in measurements),
            "worst_forward_coverage": min(r["views"]["forward"]["coverage"] for r in measurements),
        }
    write_record(args.output / "summary.json", {"conditions": summary, "measurements": evidence, "vram": meter.report()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdxl", "depth", "cache", "output", "previous", "mse", "huber"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = read(args.source / "inputs" / "unified-scene.json")
    rows, manifest = load_examples(args.cache, "dev")
    if len(rows) != 8:
        raise ValueError("The development comparison uses the existing eight development cases.")
    args.output.mkdir(parents=True, exist_ok=True)
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        generate(args, rows, settings, meter)
        evaluate(args, rows, settings, meter)
    write_record(args.output / "sources.json", {
        "training_manifest_sha256": manifest,
        "adapter_sha256": {name: checksum(getattr(args, name)) for name in ("previous", "mse", "huber")},
    })


if __name__ == "__main__":
    main()

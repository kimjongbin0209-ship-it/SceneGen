"""Experiment 3: complete the fixed bedroom world one SDXL image at a time."""

from argparse import ArgumentParser
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
import gc

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import View, digest, load_bundle
from .completion_geometry import (
    GATE, MIN_OVERLAP, STRIDE, append_completion, check_protected, classify, depth_tolerance,
    doorway_candidates, guide_image, opportunity, project,
)
from .completion_metrics import inspect, pool, seam_holdout, seam_metrics
from .inpaint import ARMS
from .geometry import Cloud, fit_depth, initialize, pixels_at
from .metrics import ALPHA, error_statistics


BUDGET = 20_000_000_000
GENERATION_SIZE = (1024, 768)
SCOUT_SIZE = (320, 240)
MAX_ATTEMPTS = 6
MAX_ACCEPTED = 3
MIN_HOLE_RAYS = 25
SEED = 378003
STEPS = 32
STRENGTH = 0.70
CFG = 5.0
PROMPT = ("Eye-level view across an open bedroom doorway in a simple stylized 3D interior. "
          "Continue the existing flat blue-gray painted walls and muted blue floor. "
          "Preserve straight room corners, the open passage, and the same soft light.")
NEGATIVE = "people, text, windows, new furniture, closed doorway, ornate decoration, warped walls"


def pose_record(camera):
    return {"x_cells": camera.pose.x, "z_cells": camera.pose.z, "yaw_deg": camera.pose.yaw,
            "world_to_camera_m": camera.world_to_camera.tolist(), "intrinsic": camera.intrinsic.tolist()}


def save_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(path)


def generate(sdxl, guide, edit, seed, memory, label, *, prompt=PROMPT, negative=NEGATIVE,
             size=GENERATION_SIZE, strength=STRENGTH, frozen_offload_mib=0, adapter=None,
             control_checkpoint=None, control_image=None, inpaint=None):
    from diffusers import StableDiffusionXLInpaintPipeline, StableDiffusionXLPipeline
    import torch

    from .inpaint import InpaintConfig, sample

    if (guide is None) != (edit is None) or (guide is None and adapter is not None):
        raise ValueError("Masked completion requires a guide and a mask; the anchor uses frozen SDXL.")
    if (control_checkpoint is None)!=(control_image is None) or (guide is None and control_image is not None):
        raise ValueError("Structural control requires a masked view and its render condition.")
    pipeline = StableDiffusionXLPipeline if guide is None else StableDiffusionXLInpaintPipeline
    with memory.measure(f"{label}_sdxl_load"):
        pipe = pipeline.from_pretrained(
            sdxl, variant="fp16", torch_dtype=torch.float16, local_files_only=True, add_watermarker=False,
        )
        if pipe.unet.config.in_channels != 4:
            raise ValueError("Experiment 3 requires the four-channel SDXL Base U-Net.")
        adapter_hash = None
        if adapter is not None:
            from .lora import ADAPTER_FILE, activate_adapter

            activate_adapter(pipe, adapter)
            adapter_hash = digest(Path(adapter) / ADAPTER_FILE)
        if frozen_offload_mib:
            from .frozen_linear import offload_frozen_linears

            offload_frozen_linears(pipe.unet.requires_grad_(False), frozen_offload_mib)
        pipe.enable_model_cpu_offload()
        hook = None
        if control_checkpoint is not None:
            from .structural_control import attach
            hook = attach(pipe, control_checkpoint, control_image, size)
        pipe.set_progress_bar_config(disable=True)
    calls = 0

    def count_step(_pipe, _index, _time, values):
        nonlocal calls
        calls += 1
        return values

    try:
        mode = "text2img" if guide is None else "inpaint"
        with memory.measure(f"{label}_sdxl_{mode}"):
            if guide is None:
                result = pipe(prompt=prompt, negative_prompt=negative, width=size[0], height=size[1],
                              guidance_scale=CFG, num_inference_steps=STEPS,
                              generator=torch.Generator(device="cpu").manual_seed(seed),
                              callback_on_step_end=count_step)
                rgb = np.asarray(result.images[0]).copy()
                sampled = {}
            else:
                config = inpaint if inpaint is not None else InpaintConfig(steps=STEPS, strength=strength, cfg=CFG)
                rgb, sampled = sample(pipe, guide, edit, prompt=prompt, negative=negative, seed=seed,
                                      config=config, size=size, callback=count_step)
            info = {"pipeline": pipeline.__name__, "unet_calls": calls, "scheduler": type(pipe.scheduler).__name__,
                    "steps": STEPS, "cfg": CFG, "adapter_sha256": adapter_hash,
                    "diffusers": version("diffusers"), "unet_input_channels": pipe.unet.config.in_channels}
            if inpaint is not None:
                info.update(steps=inpaint.steps, cfg=inpaint.cfg, inpaint=sampled["inpaint"],
                            first_timestep=sampled["first_timestep"])
            if control_checkpoint is not None:
                info["control_sha256"] = digest(control_checkpoint)
            return rgb, info
    finally:
        if hook is not None:
            hook.remove()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()


def choose_pose(candidates, exhausted, layout, world, renderer):
    ranks = []
    for name, camera in candidates.items():
        if name not in exhausted:
            probe = camera.resized(*SCOUT_SIZE)
            surface = classify(layout, probe, project(world, probe, renderer))
            ranks.append({"pose": name, **opportunity(surface)})
    ranks.sort(key=lambda row: (-row["patch_equivalents"], -row["hole_rays"], row["pose"]))
    for row in ranks:
        if row["overlap"] < MIN_OVERLAP or not row["hole_rays"]:
            continue
        name = row["pose"]
        camera = candidates[name]
        projection = project(world, camera, renderer)
        surface = classify(layout, camera, projection)
        row["full_resolution"] = opportunity(surface)
        if row["full_resolution"]["overlap"] >= MIN_OVERLAP and row["full_resolution"]["hole_rays"] >= MIN_HOLE_RAYS:
            return (name, camera, projection, surface), ranks
    return None, ranks


def try_fusion(world, layer, surface, coordinates, camera, baseline, priors, renderer, calibration):
    proposed, fusion = append_completion(
        world, layer, coordinates, camera, surface, baseline, [*priors, (camera, baseline)],
        calibration["map_validation_median_abs_m"],
    )
    status = {"fusion": fusion, "accepted": False}
    if not fusion["added"]:
        return world, None, status | {"reason": "no_supported_new_gaussians"}
    prediction = project(proposed, camera, renderer)
    tolerance = depth_tolerance(surface.depth)
    filled = (surface.hole & (prediction.alpha >= ALPHA) & (prediction.points > 0)
              & (np.abs(prediction.points - surface.depth) <= tolerance)
              & (np.abs(prediction.depth - surface.depth) <= tolerance))
    status["filled_proposal_rays"] = int(filled.sum())
    if not filled.any():
        return world, None, status | {"reason": "no_new_map_coverage"}
    passed, rows = check_protected(proposed, [*priors, (camera, baseline)], renderer)
    if not passed:
        return world, None, status | {"reason": "previous_surfaces_changed", "protection": rows}
    return proposed, prediction, status | {"accepted": True, "protection": rows}


def complete(output, layout, references, tests, initial, sdxl, model, renderer, memory, report, inpaint=None):
    from .cuda import estimate_all, fit_affine

    with memory.measure("freeze_reference_projections"):
        initial_priors = [(view.camera, project(initial, view.camera, renderer)) for view in references]
    worlds = {"initial": initial, "scale": initial, "affine": initial}
    priors = {arm: list(initial_priors) for arm in ("scale", "affine")}
    candidates = doorway_candidates(layout, references, tests)
    report["candidates"] = {name: pose_record(camera) for name, camera in candidates.items()}
    attempts_by_pose, exhausted, seam_errors = {}, set(), {"scale": [], "affine": []}
    accepted = 0
    report["stop_reason"] = "generation_call_budget"
    for index in range(1, MAX_ATTEMPTS + 1):
        label = f"S{index}"
        with memory.measure(f"{label}_scout"):
            pick, ranking = choose_pose(candidates, exhausted, layout, worlds["scale"], renderer)
        report["scouts"].append(ranking)
        if pick is None:
            report["stop_reason"] = "no_pose_with_hole_and_20_percent_overlap"
            break
        name, camera, prior, surface = pick
        attempts_by_pose[name] = attempts_by_pose.get(name, 0) + 1
        seed = SEED + index - 1
        print(f"{label}: {name} {opportunity(surface)} seed={seed}", flush=True)
        shot_dir = output / label
        shot_dir.mkdir()
        shot = {"id": label, "pose": name, **pose_record(camera), "seed": seed, "surface": surface.counts(),
                "opportunity": opportunity(surface), "arms": {}}
        report["shots"].append(shot)
        guide, edit = guide_image(worlds["scale"], prior, surface, latent_pixel=5)
        save_rgb(shot_dir / "guide.png", guide)
        cv2.imwrite(str(shot_dir / "hole.png"), surface.hole.astype(np.uint8) * 255)
        cv2.imwrite(str(shot_dir / "edit.png"), edit.astype(np.uint8) * 255)
        rgb_full, generation = generate(sdxl, guide, edit, seed, memory, label, inpaint=inpaint)
        shot["sdxl"] = generation
        save_rgb(shot_dir / "sdxl.png", rgb_full)
        rgb = cv2.resize(rgb_full, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
        rgb_path = shot_dir / "rgb.png"
        save_rgb(rgb_path, rgb)
        shot["rgb_sha256"] = digest(rgb_path)
        shape = surface.depth.shape
        observed_rgb = np.rint(worlds["scale"].rgb[np.maximum(prior.index, 0)] * 255).astype(np.uint8)
        np.savez_compressed(shot_dir / "guidance.npz", map_depth_m=surface.depth, labels=surface.labels,
                            map_planes=surface.plane, map_patches=surface.patch, hole=surface.hole, edit=edit,
                            reprojected_depth_m=prior.points, reprojected_valid=prior.trusted,
                            reprojected_rgb=np.where(prior.trusted.reshape(*shape, 1), observed_rgb, 0))
        shot["depth_model"] = estimate_all([View(label, camera, rgb_path, shot_dir / "unused.npy")],
                                           model, shot_dir, memory)
        raw_depth = np.load(shot_dir / f"{label}.npy", allow_pickle=False)
        fitted_pixels = surface.known & ~seam_holdout(camera)
        depth, calibration = fit_depth(raw_depth, surface.depth, fitted_pixels, prior.points)
        np.save(shot_dir / "calibrated.npy", depth, allow_pickle=False)
        shot["calibration"] = calibration
        layer = initialize(camera, rgb, depth, STRIDE, 1 << (len(references) + index - 1))
        uv, _ = camera.project(layer.means)
        pixels, inside = pixels_at(uv, camera)
        starts_in_hole = inside & surface.hole[pixels[:, 1], pixels[:, 0]]
        with memory.measure(f"{label}_affine"):
            alternate = project(worlds["affine"], camera, renderer)
            shared_fit = fitted_pixels & classify(layout, camera, alternate).known
            transformed, fit = fit_affine(worlds["affine"], layer, camera, renderer, fit_mask=shared_fit)
            shot["affine"] = fit
            shot["seam"], paired_errors = seam_metrics(alternate, surface, layer, transformed, camera, renderer)
        if fit["accepted"]:
            for arm, values in paired_errors.items():
                seam_errors[arm].append(values)
        for arm, proposal, baseline in (("scale", layer, prior), ("affine", transformed, alternate)):
            with memory.measure(f"{label}_fusion_{arm}"):
                world, prediction, status = try_fusion(worlds[arm], proposal, surface, starts_in_hole, camera,
                                                        baseline, priors[arm], renderer, calibration)
            shot["arms"][arm] = status
            if status["accepted"]:
                worlds[arm] = world
                priors[arm].append((camera, prediction))
            print(f"{label} {arm} {status['fusion']} accepted={status['accepted']}", flush=True)
        if shot["arms"]["scale"]["accepted"]:
            accepted += 1
            exhausted.add(name)
        elif attempts_by_pose[name] >= 2 or shot["arms"]["scale"]["fusion"]["held_conflicts"] > 0:
            exhausted.add(name)
        if accepted >= MAX_ACCEPTED:
            report["stop_reason"] = "accepted_view_budget"
            break
    report["accepted_views"] = {arm: sum(shot["arms"][arm]["accepted"] for shot in report["shots"])
                                for arm in ("scale", "affine")}
    report["seam_accepted_affines"] = {
        arm: error_statistics(np.concatenate(errors) if errors else np.array([]))
        for arm, errors in seam_errors.items()
    }
    for arm in ("scale", "affine"):
        np.savez_compressed(output / f"world-{arm}.npz", **vars(worlds[arm]))
    return worlds


def run(bundle, initial_path, output, sdxl, model, inpaint_arm=None):
    from .cuda import MemoryBudget, Renderer
    import torch

    inpaint = ARMS[inpaint_arm] if inpaint_arm else None

    layout, references, tests, manifest = load_bundle(bundle)
    if digest(initial_path.parent / "input-manifest.json") != digest(manifest):
        raise ValueError("Initial world and frozen input bundle have different manifests.")
    with np.load(initial_path, allow_pickle=False) as saved:
        initial = Cloud(**{name: saved[name] for name in saved.files})
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    output.mkdir(parents=True, exist_ok=False)
    (output / "inspection").mkdir()
    copyfile(manifest, output / "input-manifest.json")
    report = {
        "status": "running", "input_manifest_sha256": digest(manifest), "initial_world_sha256": digest(initial_path),
        "initial_gaussians": len(initial), "layout": layout.id, "reference_ids": [view.id for view in references],
        "inspection_ids": [view.id for view in tests], "sdxl_checkpoint": str(sdxl),
        "protocol": {"initial": "Experiment 2 depth calibration only", "scout_and_guidance": "scale arm",
                     "inpaint_size_px": GENERATION_SIZE, "scout_size_px": SCOUT_SIZE, "min_overlap": MIN_OVERLAP,
                     "min_hole_rays": MIN_HOLE_RAYS, "max_sdxl_calls": MAX_ATTEMPTS, "scale_arm_accepted_cap": MAX_ACCEPTED,
                     "seed_start": SEED, "requested_inference_steps": STEPS, "strength": STRENGTH, "cfg": CFG,
                     "prompt": PROMPT, "negative_prompt": NEGATIVE, "previous_surface_gate": GATE,
                     "seam_holdout": "12px blocks group 1, within 32px of H, excluded from both fits"},
        **({"inpaint_arm": inpaint_arm, "inpaint": asdict(inpaint)} if inpaint else {}),
        "shots": [], "scouts": [], "inspection": [],
    }
    memory = None
    try:
        with MemoryBudget(BUDGET) as memory:
            renderer = Renderer()
            report["gsplat"] = renderer.version
            worlds = complete(output, layout, references, tests, initial, sdxl, model, renderer, memory, report,
                              inpaint)
            reference_truth = [(view.camera, view.read_inspection_depth()) for view in references]
            all_errors = {arm: [] for arm in worlds}
            for view in tests:
                with memory.measure(f"inspect_{view.id}"):
                    row, errors, arrays = inspect(view, layout, worlds, reference_truth, renderer)
                report["inspection"].append(row)
                for arm in worlds:
                    all_errors[arm].append(errors[arm])
                np.savez_compressed(output / "inspection" / f"{view.id}.npz", **arrays)
                print(f"{view.id}: " + ", ".join(f"{key} {value['map_coverage']:.3%}"
                                               for key, value in row["arms"].items()), flush=True)
            report["pooled"] = pool(report["inspection"], all_errors)
        report["status"] = "completed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if memory is not None:
            report["vram"] = memory.report()
        write_report(output / "metrics.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--initial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sdxl", required=True, type=Path)
    parser.add_argument("--da3", required=True)
    parser.add_argument("--inpaint", choices=sorted(ARMS),
                        help="Optional inpainting arm (default: the original call)")
    args = parser.parse_args()
    run(args.bundle, args.initial, args.output, args.sdxl, args.da3, args.inpaint)


if __name__ == "__main__":
    main()

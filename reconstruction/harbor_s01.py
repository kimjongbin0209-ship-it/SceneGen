"""Extend a fixed S00 harbor through S01 and test a round trip."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, save_rgb
from .geometry import depth_fit_masks, fit_depth, initialize
from .harbor_eval import camera_origin, image_parallax, projected_parallax, route_support, visible_walkway
from .harbor_s00 import HarborGuide
from .keyframe_mask import Keyframe
from .lora import release_cuda
from .lora_reconstruction import STRIDE, read_rgb
from .re10k import estimate_one
from .town import save_depth_mask, save_world
from .town_geometry import SIZE, camera_at
from .town_memory import (
    MAX_PRIOR_OCCLUSION, MIN_SHARED, SKY, complete_view, depth_layer, holes, observe, protected_regions,
    render_route, save_check,
)


def initial_depth(raw, camera, floor_boxes):
    # Set the metric gauge from the visible quay under a camera of known height.
    x0, y0, x1, y1 = floor_boxes
    clip = np.s_[y0:y1, x0:x1]
    eye = camera_origin(camera)[1]
    drop = -(camera.rays()[..., 1][clip] * raw[clip])
    good = np.isfinite(drop) & (drop > .25) & (drop < 6.)
    if good.sum() < 300:
        raise ValueError("The annotated image of the quay lacks stable S00 depth")
    median = float(np.median(drop[good]))
    scale = float(np.clip(eye/median, .60, 1.70))
    return depth_layer(raw*scale), {"gauge_scale": scale, "quay_samples": int(good.sum()),
                                    "unscaled_eye_to_quay_m": median, "camera_height_m": float(eye)}


def scale_overlap(camera, raw, reference, kept):
    existing_height = camera_origin(camera)[1] + camera.rays()[..., 1] * reference
    ground = kept & (abs(existing_height) <= .27)
    samples, _ = depth_fit_masks(raw, reference, ground)
    use_ground = samples.sum() >= 160
    _, statistics = fit_depth(raw, reference, ground if use_ground else kept, scale_only=True)
    scale = float(np.clip(statistics["scale"], .50, 2.10))
    scale_was = statistics["scale"]
    corrected = (raw*scale).astype(np.float32)
    _, check = depth_fit_masks(raw, reference, ground if use_ground else kept)
    return corrected, statistics | {
        "unbounded_scale": scale_was, "scale": scale, "prefer_existing_quay": bool(use_ground),
        "map_validation_median_abs_m": float(np.median(abs(corrected[check]-reference[check]))) if check.any() else None}


def evaluate(output, plan, mark, path, initial, final, renderer):
    inspections = {}
    poses = {}
    numbers = []
    xz = np.asarray(path)[:, :2]
    for name, *pose in plan["inspection"]:
        poses[name] = camera = camera_at(*pose)
        before, after = inspections[name] = tuple(observe(scene, camera, renderer) for scene in (initial, final))
        new = holes(before)
        folder = output / name
        save_check(folder, before, after, new)
        walkway, region, ground_before, ground_after = visible_walkway(camera, before, after, xz)
        for label, mask in (("quay-probe", region), ("quay-before", ground_before), ("quay-after", ground_after)):
            save_depth_mask(folder / f"{label}.png", mask)
        numbers.append({"name": name, "pose": pose, "before_coverage": float(before.supported.mean()),
                        "after_coverage": float(after.supported.mean()), "new_area": int(new.sum()),
                        "filled_new": int((new & after.supported).sum()), "quay": walkway})
    left, right = poses["E4L"], poses["E4R"]
    pair = {"baseline_m": float(np.linalg.norm(camera_origin(left)-camera_origin(right)))}
    for i, (label, world) in enumerate((("before", initial), ("after", final))):
        a, b = inspections["E4L"][i], inspections["E4R"][i]
        pair[label] = {"images": image_parallax(left, a, right, b), "projected": projected_parallax(world, left, a, right, b)}
    first_camera = camera_at(*path[0])
    first = observe(initial, first_camera, renderer)
    at_return = observe(final, first_camera, renderer)
    save_check(output / "return", first, at_return, ~first.supported)
    return {"heldout": numbers, "parallax": pair,
            "walkway": {name: {"full": route_support(scene, xz), "corner": route_support(scene, xz[3:])}
                        for name, scene in (("before", initial), ("after", final))},
            "arches": protected_regions(initial, final, first_camera, first, at_return, mark["regions"])}


def run(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    plan = json.loads(args.plan.read_text())
    mark = json.loads(args.regions.read_text())
    anchor = json.loads((args.anchor/"anchor.json").read_text())
    image_path = args.anchor/"sdxl.png"
    if (tuple(mark["size_px"]) != SIZE or mark["anchor_sha256"] != digest(image_path)
            or anchor["rgb_sha256"] != mark["anchor_sha256"] or anchor["plan_sha256"] != digest(args.plan)):
        raise ValueError("Use the approved S00 image and its measured regions.")
    names, path = zip(*[(name, tuple(pose)) for name, *pose in plan["anchors"]], strict=True)
    guide = HarborGuide(plan)
    settings = plan | {"extension_prompt": plan["prompts"]["S01"], "negative_prompt": plan["prompts"]["negative"]}
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    first = camera_at(*path[0])
    rgb = cv2.resize(read_rgb(image_path), SIZE, interpolation=cv2.INTER_AREA)
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("S00_DA3_and_gaussians"):
            model = DepthAnything3.from_pretrained(args.da3).eval().to("cuda")
            raw = estimate_one(model, rgb, first)
            del model
            release_cuda()
            depth, gauge = initial_depth(raw, first, mark["quay_box"])
            initial = initialize(first, rgb, depth, STRIDE, 1)
            ref = replace(observe(initial, first, renderer), keyframe=Keyframe("A", first, depth, rgb))
        prior, snapshots, rows = [("A", first, ref)], [initial], []
        world = initial
        save_world(args.output/"world-initial.npz", world, SKY)
        save_rgb(args.output/"initial.png", ref.rgb)
        np.savez_compressed(args.output/"initial-depth.npz", estimated=raw, calibrated=depth)
        for name, pose, seeds in zip(names[1:], path[1:], plan["generation_seeds"], strict=True):
            folder = args.output/name
            folder.mkdir()
            camera = camera_at(*pose)
            previous = world
            world, frame, row = complete_view(
                previous, camera, prior, args.sdxl, args.da3, seeds, settings, folder, renderer, memory,
                placement_rgb=guide.rgb(camera), calibrate_depth=scale_overlap, geometry_mask=args.geometry_mask,
            )
            if any(value.tobytes() != getattr(world, attr)[:len(previous)].tobytes()
                   for attr, value in vars(previous).items()):
                raise ValueError("S01 modified existing S00 or earlier S01 Gaussians")
            snapshots.append(world)
            if row["accepted"]:
                prior.append((name, camera, frame))
            save_rgb(folder/"after.png", frame.rgb)
            row = row | {"pose": pose, "world_gaussians": len(world)}
            rows.append(row)
            write_report(folder/"result.json", row)
            print(name, row["accepted"], row["old_screen_coverage"], row.get("filled_edit_rays"), row.get("reason"), flush=True)
        save_world(args.output/"world.npz", world, SKY)
        with memory.measure("heldout_and_return"):
            evaluation = evaluate(args.output, plan, mark, path, initial, world, renderer)
        with memory.measure("roundtrip"):
            video = render_route(path, snapshots, renderer, args.output/"roundtrip", plan["fps"])
    write_report(args.output/"result.json", {"anchor": anchor, "plan_sha256": digest(args.plan),
                 "regions_sha256": digest(args.regions), "world_sha256": digest(args.output/"world.npz"),
                 "initial_world_sha256": digest(args.output/"world-initial.npz"), "initial_gaussians": len(initial),
                 "final_gaussians": len(world), "steps": rows, "gauge": gauge, "vram": memory.report(),
                 "roundtrip": video, "minimum_source_overlap": MIN_SHARED,
                 "max_prior_foreground": MAX_PRIOR_OCCLUSION, **evaluation})


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("plan", "anchor", "regions", "sdxl", "da3", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--geometry-mask", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

"""Build a persistent Gaussian world from the project's authored S00 prompt."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS, HORIZONTAL_FOV
from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, pose_record, save_rgb
from .geometry import initialize
from .keyframe_mask import Keyframe
from .lora import release_cuda
from .lora_reconstruction import read_rgb
from .re10k import estimate_one
from .town import load_world, save_depth_mask, save_world, sky_image
from .town_geometry import SIZE, camera_at
from .town_memory import SKY, complete_view, observe
from .town_viewer import encode_world, write_viewer


FAR_M = 200.0


def anchor(args, plan):
    from .cuda import MemoryBudget

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    seed = plan["anchor_candidates"][0][0]
    prompt, negative = plan["prompts"]["S00"], plan["prompts"]["negative"]
    with MemoryBudget(BUDGET) as memory:
        image, settings = generate(args.sdxl, None, None, seed, memory, "S00", prompt=prompt, negative=negative,
                                   size=tuple(plan["generation_size_px"]), frozen_offload_mib=plan["frozen_offload_mib"])
    save_rgb(output / "sdxl.png", image)
    write_report(output / "anchor.json", {"prompt_id": "S00", "prompt": prompt, "negative": negative,
                 "seed": seed, "size_px": list(image.shape[1::-1]), "sdxl": settings, "vram": memory.report(),
                 "plan_sha256": digest(args.plan), "rgb_sha256": digest(output / "sdxl.png")})


def fit_appearance(world, camera, rgb, valid, renderer, steps):
    """Fit each Gaussian's color and opacity to S00 while retaining its measured depth."""
    import torch
    from .cuda import to_gpu

    view = renderer.camera(camera)
    centers, covars = to_gpu(world.means), to_gpu(world.covars)
    colors = torch.nn.Parameter(to_gpu(world.rgb))
    opacity_logits = torch.nn.Parameter(torch.logit(to_gpu(world.opacity)))
    optimizer = torch.optim.Adam([colors, opacity_logits], lr=.025)
    target = to_gpu(rgb) / 255.
    background = to_gpu(sky_image(camera, SKY)) / 255.
    mask = torch.as_tensor(valid, device="cuda")
    samples = []
    for step in range(steps + 1):
        with torch.set_grad_enabled(step < steps):
            output, alpha, _ = renderer.raster(centers, covars, opacity_logits.sigmoid(), colors, view)
            image = output[0, ..., :3] + (1-alpha[0]) * background
            loss = (image[mask] - target[mask]).abs().mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite Gaussian fitting loss.")
        if step in (0, steps) or step % 20 == 0:
            samples.append({"step": step, "s00_valid_rgb_mae": float(loss.detach())})
        if step < steps:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                colors.clamp_(0., 1.)
    return replace(world, rgb=colors.detach().cpu().numpy(), opacity=opacity_logits.detach().sigmoid().cpu().numpy()), samples


def viewer(output, start, end, camera, scenes, *, initial_time=0., sky_layers=None):
    bounds = [min(start[0], end[0])-1., min(start[1], end[1])-1., max(start[0], end[0])+1., max(start[1], end[1])+1.]
    packed = {name: encode_world(path) for name, path in scenes.items()}
    for name, layer in (sky_layers or {}).items():
        packed[name]["skyLayer"] = layer
    write_viewer({
        "title": "고대 항구 · 초기 3D 월드", "scenes": packed,
        "sceneLabels": {k: k for k in scenes}, "initialScene": list(scenes)[-1], "initialTime": initial_time,
        "path": [[0, *start], [2, *end], [4, *start]], "inspection_seconds": [0, 2, 4],
        "inspectionLabels": ["출발", "이동", "재방문"], "size": list(SIZE), "focal": camera.focal,
        "center": camera.intrinsic[:2, 2].tolist(), "eyeY": float(camera.pose.center[1] * CELL_METERS),
        "ground_bounds_m": bounds, "sidewalks_m": [bounds], "buildings": [], "background": SKY,
        "mapFar": FAR_M, "farPlane": FAR_M, "mapTriangles": [],
    }, output)


def build(args, plan):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    output = args.output
    source = json.loads((args.anchor / "anchor.json").read_text())
    image = args.anchor / "sdxl.png"
    if digest(image) != source["rgb_sha256"] or digest(args.plan) != source["plan_sha256"]:
        raise ValueError("The S00 anchor and plan must match.")
    if args.steps < 1:
        raise ValueError("Provide at least one Gaussian optimization step.")
    output.mkdir(parents=True, exist_ok=False)
    start, end = [entry[1:] for entry in plan["anchors"][:2]]
    camera = camera_at(*start)
    rgb = cv2.resize(read_rgb(image), SIZE, interpolation=cv2.INTER_AREA)
    save_rgb(output / "keyframe.png", rgb)
    renderer = Renderer(far_plane=FAR_M)
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("S00_depth"):
            model = DepthAnything3.from_pretrained(args.da3).eval().to("cuda")
            depth, aux = estimate_one(model, rgb, camera, with_aux=True)
            del model
            release_cuda()
        valid = np.isfinite(depth) & (depth > .30) & (depth < FAR_M)
        if "sky" in aux:
            valid &= ~(aux["sky"] > .5)
        np.savez_compressed(output / "keyframe.npz", depth_m=depth, valid=valid, **aux,
                            K=camera.intrinsic, world_to_camera_m=camera.world_to_camera)
        save_depth_mask(output / "valid.png", valid)
        initialized = initialize(camera, rgb, np.where(valid, depth, np.nan), 2, 1, max_depth_m=FAR_M)
        with memory.measure("S00_fit"):
            world, history = fit_appearance(initialized, camera, rgb, valid, renderer, args.steps)
        save_world(output / "world.npz", world, SKY)
        with memory.measure("S00_reload_and_render"):
            restored, _ = load_world(output / "world.npz")
            source_view = observe(restored, camera, renderer)
            moved = observe(restored, camera_at(*end), renderer)
            save_rgb(output / "render.png", source_view.rgb)
            save_rgb(output / "novel.png", moved.rgb)
    viewer(output / "viewer.html", start, end, camera, {"S00": output / "world.npz"})
    write_report(output / "world.json", {"prompt_id": "S00", "seed": source["seed"], "anchor_sha256": digest(image),
                 "plan_sha256": digest(args.plan), "camera": pose_record(camera), "assumed_horizontal_fov": HORIZONTAL_FOV,
                 "camera_size": list(SIZE), "depth_model": "depth-anything/DA3METRIC-LARGE", "infer_gs": False,
                 "aux_outputs": list(aux), "depth_range_m": [.30, FAR_M], "keyframe_valid_fraction": float(valid.mean()),
                 "gaussians": len(world), "trained_parameters": ["rgb", "opacity"], "optimizer": "Adam",
                 "lr": .025, "fit": history, "s00_coverage": float(source_view.supported.mean()),
                 "next_camera_coverage": float(moved.supported.mean()), "vram": memory.report(),
                 "world_sha256": digest(output / "world.npz"), "keyframe_sha256": digest(output / "keyframe.npz")})


def extend(args, plan):
    from .cuda import MemoryBudget, Renderer

    output = args.output
    source = json.loads((args.world / "world.json").read_text())
    initial_path = args.world / "world.npz"
    if source["world_sha256"] != digest(initial_path) or source["plan_sha256"] != digest(args.plan):
        raise ValueError("The S00 world and plan must match.")
    output.mkdir(parents=True, exist_ok=False)
    start, end = [entry[1:] for entry in plan["anchors"][:2]]
    camera, target = camera_at(*start), camera_at(*end)
    world, _ = load_world(initial_path)
    renderer = Renderer(far_plane=FAR_M)
    settings = plan | {"extension_prompt": plan["prompts"]["S01"], "negative_prompt": plan["prompts"]["negative"]}
    with MemoryBudget(BUDGET) as memory:
        before = observe(world, camera, renderer)
        if args.mask_checkpoint is None and not args.geometry_mask and "keyframe_sha256" in source:
            keyfile = args.world / "keyframe.npz"
            if digest(keyfile) != source["keyframe_sha256"]:
                raise ValueError("S00 depth differs from the saved keyframe")
            with np.load(keyfile) as data:
                if not (np.allclose(data["K"], camera.intrinsic)
                        and np.allclose(data["world_to_camera_m"], camera.world_to_camera)):
                    raise ValueError("S00 keyframe camera differs from the selected anchor")
                depth = np.where(data["valid"], data["depth_m"], np.nan)
            before = replace(before, keyframe=Keyframe("S00", camera, depth, read_rgb(args.world / "keyframe.png")))
        result, frame, row = complete_view(world, target, [("S00", camera, before)], args.sdxl, args.da3,
                                           plan["generation_seeds"][0], settings, output, renderer, memory,
                                           adapter=args.adapter, surface_keyframe=True, max_depth_m=FAR_M,
                                           mask_checkpoint=args.mask_checkpoint, control_checkpoint=args.control,
                                           geometry_mask=args.geometry_mask)
        if any(not np.array_equal(a, getattr(result, key)[:len(world)]) for key, a in vars(world).items()):
            raise ValueError("An existing Gaussian was modified by masked completion.")
        save_world(output / "world.npz", result, SKY)
        reloaded, _ = load_world(output / "world.npz")
        after = observe(reloaded, target, renderer)
        if not np.array_equal(after.rgb, frame.rgb):
            raise ValueError("Reloading the Gaussian world changed the rendered frame.")
        save_rgb(output / "render.png", after.rgb)
        save_rgb(output / "return.png", observe(reloaded, camera, renderer).rgb)
    scenes = {"S00": initial_path}
    if row["accepted"]:
        scenes["S01"] = output / "world.npz"
    viewer(output / "viewer.html", start, end, camera, scenes)
    write_report(output / "extension.json", row | {"source_world_sha256": source["world_sha256"], "target_pose": end,
                 "prompt_id": "S01", "prompt": settings["extension_prompt"], "prior_parameters_unchanged": True,
                 "gaussians": len(result), "world_sha256": digest(output / "world.npz"), "vram": memory.report()})


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    for name, paths in (("anchor", ["sdxl"]), ("build", ["da3", "anchor"]), ("extend", ["world", "sdxl", "da3", "adapter"])):
        mode = modes.add_parser(name)
        for key in ["plan", "output", *paths]:
            mode.add_argument("--" + key, required=True, type=Path)
        if name == "build":
            mode.add_argument("--steps", type=int, default=80)
        if name == "extend":
            masks = mode.add_mutually_exclusive_group()
            masks.add_argument("--mask-checkpoint", type=Path)
            masks.add_argument("--geometry-mask", action="store_true")
            mode.add_argument("--control", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    {"anchor": anchor, "build": build, "extend": extend}[args.stage](args, json.loads(args.plan.read_text()))


if __name__ == "__main__":
    main()

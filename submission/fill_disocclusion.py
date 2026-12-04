"""Fill the holes a moved camera sees with SDXL Base inpainting and lift them as background.

A single RGB-D panorama cannot show what nearby objects hide: once the camera moves
sideways, the disoccluded pixels are empty. For each pose in turn this script renders
the saved world, marks its holes, fills them with SDXL Base inpainting (the same weights
as the anchor, through the inpainting pipeline), estimates their depth with DA2 scaled
to the rendered depth around the hole, and lifts only the hole pixels into the
background layer. The background layer is composited behind the primary layer, so the
fills never cover what the original panorama shows. Later poses see the earlier fills.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.geometry import camera_at, surface
from reconstruction.masks import expand, reflect_boundary, smoothstep
from reconstruction.rendering import observe, sheet
from reconstruction.scene_io import checksum, layers, save_layers, write_record
from reconstruction.sdxl import load_pipeline


SIZE = (1024, 576)  # the anchor's size, so the focal length matches the generating camera
DEFAULT_POSES = [(0, 2, 0), (0, -2, 0), (-3, 1.2, 25), (-3, -1.2, -25), (-4, 0, 0), (2, 1, 15), (2, -1, -15)]
FILL_SOURCE = 41


def parse_pose(text):
    x, z, yaw = (float(v) for v in text.split(","))
    return x, z, yaw


def guide_for(rgb, hole):
    guide, outside = reflect_boundary(rgb, ~hole, hole)
    softened = cv2.GaussianBlur(guide, (0, 0), 9.).astype("f4")
    mix = .65*smoothstep(outside/40.)
    return np.rint(guide+mix[..., None]*(softened-guide)).astype("u1")


def inpaint(painter, scene, guide, hole, seed, strength):
    width, height = SIZE
    with torch.inference_mode():
        image = painter(
            prompt=scene["outpaint_prompt"], prompt_2=scene["outpaint_prompt_2"],
            negative_prompt=scene["negative_prompt"], negative_prompt_2=scene["negative_prompt_2"],
            image=Image.fromarray(guide), mask_image=Image.fromarray(hole.astype("u1")*255),
            strength=strength, width=width, height=height, original_size=(height, width),
            target_size=(height, width), num_inference_steps=scene["steps"], guidance_scale=scene["guidance"],
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]
    rgb = np.array(image)
    rgb[~hole] = guide[~hole]
    return rgb


def fill_depth(rendered, supported, estimate, hole):
    """DA2 depth for the hole, scaled by the median ratio on supported pixels around it."""
    usable = supported & ~expand(hole, 2) & (rendered > .25) & (estimate > .25)
    ring = usable & expand(hole, 40)
    pool = ring if ring.sum() >= 400 else usable
    gain = float(np.clip(np.median(rendered[pool]/estimate[pool]), .2, 5.))
    return np.where(hole, estimate*gain, rendered).astype("f4"), gain, int(pool.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "world", "sdxl", "depth", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--pose", action="append", type=parse_pose, help="x,z,yaw in metres/degrees; repeatable")
    parser.add_argument("--strength", type=float, default=0.99)
    parser.add_argument("--min-hole", type=float, default=0.003, help="skip a pose with fewer hole pixels")
    parser.add_argument("--seed", type=int, default=731200)
    parser.add_argument("--lift", type=json.loads, default={},
                        help='surface() options for the fills, e.g. {"stride": 1, "sigma_px": 1.0}')
    args = parser.parse_args()
    settings = json.loads(args.input.read_text(encoding="utf-8"))
    scene = settings["build"] | settings["scenes"][args.scene] | {"id": args.scene}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    primary, background = layers(args.world)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    with meter, meter.measure("disocclusion_fill"):
        pipe = load_pipeline(args.sdxl, "cuda")
        painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
        depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")

        calls = 0

        def count_unet(_module, _args):
            nonlocal calls
            calls += 1

        hook = painter.unet.register_forward_pre_hook(count_unet)
        records, panels = [], []
        for k, pose in enumerate(args.pose or DEFAULT_POSES):
            camera = camera_at(*pose, size=SIZE)
            view, _ = observe(renderer, primary, background, camera)
            hole = expand(~view.supported, 4)
            record = {"pose": list(pose), "hole_before": float((~view.supported).mean()), "edited": float(hole.mean())}
            if (~view.supported).mean() < args.min_hole:
                record["skipped"] = True
                records.append(record)
                print(pose, "skipped", record, flush=True)
                continue
            guide = guide_for(view.rgb, hole)
            prev_calls = calls
            rgb = inpaint(painter, scene, guide, hole, args.seed+k, args.strength)
            record["unet_calls"] = calls - prev_calls
            estimate, _ = depth.estimate(rgb)
            z, gain, ring = fill_depth(view.depth, view.supported, estimate, hole)
            fill = surface(camera, rgb, z, hole, FILL_SOURCE, **args.lift)
            background = background.append(fill)
            after, _ = observe(renderer, primary, background, camera)
            record |= {"hole_after": float((~after.supported).mean()), "depth_gain": gain, "ring_pixels": ring,
                       "gaussians_added": len(fill)}
            records.append(record)
            print(pose, record, flush=True)
            shown = view.rgb.copy()
            shown[~view.supported] = (255, 0, 255)
            label = f"{pose[0]:g},{pose[1]:g},{pose[2]:g}"
            panels += [(f"{label} | holes {100*record['hole_before']:.1f}%", shown),
                       (f"{label} | SDXL fill", rgb),
                       (f"{label} | after {100*record['hole_after']:.2f}%", after.rgb)]
        hook.remove()

    checkpoint = args.output/"world.npz"
    save_layers(checkpoint, primary, background)
    if panels:
        sheet(panels, args.output/"fills.jpg", cell=(480, 270), columns=3)
    write_record(args.output/"report.json", {
        "scene": args.scene, "source_world_sha256": checksum(args.world), "world_sha256": checksum(checkpoint),
        "source_code_sha256": checksum(Path(__file__)), "strength": args.strength, "seed": args.seed, "lift": args.lift,
        "depth": depth.info, "primary_gaussians": len(primary), "background_gaussians": len(background),
        "poses": records, "unet_calls": calls, "memory": meter.report(),
    })


if __name__ == "__main__":
    main()

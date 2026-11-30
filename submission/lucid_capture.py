"""Record exactly what the inpainting model receives and produces in each camera."""

import argparse
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import expand, observe
from meadow_shared_depth import mask_overlay, sheet, smoothstep, stable
from reconstruction.cuda import Renderer
from reconstruction.harbor_pose_sampling import checksum, write_record
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, nearest, outline
from village_route import hole_mask, reflect_boundary


class RecordedDecode:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.rgb = None

    def __getattr__(self, attr):
        return getattr(self.pipeline, attr)

    def __call__(self, *args, **kwargs):
        result = self.pipeline(*args, **kwargs)
        self.rgb = np.array(result.images[0])
        return result


def footprint_join(renderer, primary, anchor, background, camera, prior, spec):
    anchor_view, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    footprint, edge = outline(anchor_view)
    trusted = stable(prior)
    inner, index_in = nearest(trusted & footprint)
    outer, index_out = nearest(trusted & ~footprint)
    z_in, z_out = prior.depth.ravel()[index_in], prior.depth.ravel()[index_out]
    same = abs(z_in-z_out) <= np.maximum(.32, .20 * np.minimum(z_in, z_out))
    anchor_edges = edge & (inner < 11) & (outer < 13) & same
    if len(background):
        front, _ = observe(renderer, primary, anchor.take(slice(0, 0)), camera)
        _, outer_edge = outline(front)
        back, _ = observe(renderer, background, anchor.take(slice(0, 0)), camera)
        anchor_edges |= outer_edge & expand(back.supported, 5)
    distance, lookup = nearest(anchor_edges) if anchor_edges.any() else (
        np.full(prior.depth.shape, np.inf), np.zeros(prior.depth.shape, dtype="i4")
    )
    radius = np.clip(camera.focal * spec["seam_width_m"] /
                     np.maximum(prior.depth.ravel()[lookup], .5), 7, spec["max_seam_px"])
    trim = (distance <= radius) & prior.supported
    if spec.get("pasture"):
        yy, xx = np.indices(trim.shape)
        # The repair targets distant grass and the ridge, outside the animal silhouettes.
        trim &= (prior.depth >= 9.) & (yy >= .16 * camera.height) & (yy <= .86 * camera.height)
        trim &= ((xx < .28*camera.width) | (xx > .67*camera.width) | (yy < .39*camera.height))
        trim &= same
    return trim, anchor_edges, footprint


def take_rgb(renderer, world, anchor, camera, spec, seed, painter):
    prior, _ = observe(renderer, *world, camera)
    primary, background = world
    trim, edge, footprint = footprint_join(renderer, primary, anchor, background, camera, prior, spec)
    gaps = hole_mask(prior.alpha)
    if spec.get("pasture"):
        # Coherent far terrain gaps can be repaired without resampling a cow.
        gaps &= ~expand((prior.depth > .2) & (prior.depth < 8.5), 15)
    mask = (expand(gaps, 6) | trim)
    if mask.sum() < 100:
        raise ValueError("At this camera the trusted scene has no eligible join.")
    context = prior.supported & ~mask
    guide, distance = reflect_boundary(prior.rgb, context, mask)
    # Smooth only the reflected initialization beyond the context boundary.
    soft = cv2.GaussianBlur(guide, (0, 0), 8.).astype("f4")
    feather = np.where(mask, .68 * smoothstep((distance - 17) / 68), 0)
    guide = np.rint(guide + feather[..., None] * (soft - guide)).astype("u1")
    guide[~mask] = prior.rgb[~mask]
    repaired = sample(painter, spec, seed, repair=(guide, mask), strength=spec["strength"])
    return prior, mask, gaps, edge, footprint, guide, painter.rgb, repaired


def save_capture(output, prior, mask, gaps, edge, core, guide, decoded, result):
    output.mkdir(parents=True, exist_ok=True)
    previews = [
        ("1  Reprojected existing RGB", prior.rgb),
        ("2  Edit mask", mask_overlay(prior.rgb, mask)),
        ("3  SDXL guide", guide),
        ("4  SDXL decoded RGB", decoded),
        ("5  RGB before depth fusion", result),
    ]
    for name, pixels in (("01-reprojected", prior.rgb), ("02-mask", mask.astype("u1") * 255),
                         ("03-guide", guide), ("04-sdxl-decoded", decoded), ("05-composited", result)):
        Image.fromarray(pixels).save(output / f"{name}.png")
    np.savez_compressed(output / "capture.npz", rgb=result, mask=mask, gaps=gaps, edge=edge, core=core)
    sheet(previews, output / "preview.jpg", columns=len(previews))
    return previews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "base", "sdxl", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    world = layers(args.base)
    anchor = world[0].take(world[0].sources == spec["anchor_source"])
    if not len(anchor):
        raise ValueError("The saved world is missing its original anchor points.")
    renderer = Renderer(160)
    gpu = torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    print(f"{spec['id']}: replay and SDXL on {gpu}", flush=True)
    pipe = load_pipeline(args.sdxl, "cuda")
    painter = RecordedDecode(StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False))
    panels, rows = [], []
    for view in spec["views"]:
        camera = camera_at(*view["pose"], size=tuple(spec["size_px"]))
        captured = take_rgb(renderer, world, anchor, camera, spec, view["seed"], painter)
        prior, mask, gaps = captured[:3]
        previews = save_capture(args.output / view["id"], *captured)
        panels.extend((f"{view['id'].title()}  |  {label[3:]}", pixels) for label, pixels in previews)
        record = view | {
            "edit_px": int(mask.sum()), "uncovered_px": int(gaps.sum()),
            "outside_mask_rgb_exact": bool(np.array_equal(prior.rgb[~mask], captured[-1][~mask])),
        }
        print(record, flush=True)
        rows.append(record)
    # An anchor-only control makes the genuinely unseen region visible.
    control = spec["views"][0]
    cam = camera_at(*control["pose"], size=tuple(spec["size_px"]))
    original, _ = observe(renderer, anchor, anchor.take(slice(0,0)), cam)
    holes = hole_mask(original.alpha)
    mask = expand(holes, 7)
    guide, _ = reflect_boundary(original.rgb, original.supported & ~mask, mask)
    result = sample(painter, spec, control["seed"], repair=(guide, mask), strength=.77)
    zero = np.zeros_like(mask)
    preview = save_capture(args.output / "anchor-only", original, mask, holes, zero, zero, guide, painter.rgb, result)
    for label, pixels in preview:
        panels.append((f"Anchor only | {label[3:]}", pixels))
    sheet(panels, args.output / "stage1.jpg", columns=5)
    write_record(args.output / "stage1.json", {
        "scene": spec["id"], "gpu": gpu, "base_sha256": checksum(args.base),
        "input_sha256": checksum(args.input), "method_sha256": checksum(Path(__file__)), "views": rows,
        "anchor_only_diagnostic": {"pose": control["pose"], "seed": control["seed"], "edit_px": int(mask.sum()),
                                   "uncovered_px": int(holes.sum()), "strength": .77}
    })


if __name__ == "__main__":
    main()

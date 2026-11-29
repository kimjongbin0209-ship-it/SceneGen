"""Replace saved Gaussian joins at two widths and two sampling densities on KCLOUD."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import compare, metrics, nearest, observe, paths, video
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import initialize, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, outline, ray_depth
from village_route import reflect_boundary, save_layers


@dataclass(frozen=True)
class Join:
    old: object
    core: np.ndarray
    edge: np.ndarray
    camera: object


def padded_camera(cfg):
    camera = camera_at(*cfg["center_camera"], size=tuple(cfg["reference_px"]))
    width, height = cfg["size_px"]
    intrinsic = camera.intrinsic.copy()
    intrinsic[:2, 2] = [(width - 1) / 2, (height - 1) / 2]
    return replace(camera, intrinsic=intrinsic, width=width, height=height)


def reference_anchor(world, settings):
    primary, _ = world
    if "anchor_source" in settings:
        return primary.take(primary.sources == settings["anchor_source"])
    return primary.take(primary.sources <= settings["anchor_source_max"])


def context(renderer, world, anchor, camera):
    prior, _ = observe(renderer, *world, camera)
    first, _ = observe(renderer, anchor, anchor.take(slice(0,0)), camera)
    core, edge = outline(first)
    return Join(prior, core, edge, camera)


def guide_for_width(join, width, settings):
    camera, old = join.camera, join.old
    d_inside, inside = nearest(join.core & old.supported)
    d_outside, _ = nearest(~join.core & old.supported)
    depth = old.depth.ravel()[inside]
    radius = (camera.focal * width / np.maximum(.15, depth)).clip(4, 105)
    lateral = np.abs(np.arange(camera.width)-camera.intrinsic[0,2])
    sides = lateral >= settings.get("side_start_fraction",0.) * camera.width
    edge = join.edge & (d_inside <= 12) & (d_outside <= 19) & sides
    if not edge.any():
        raise ValueError("No shared supported boundary in the padded view.")
    distance, _ = nearest(edge)
    edit = (distance <= radius) & (nearest(old.supported)[0] <= 6)
    anchor_context = join.core & old.supported & ~edit
    outer_context = ~join.core & old.supported & ~edit
    if not anchor_context.any() or not outer_context.any():
        raise ValueError("There is no fixed RGB-D context on one side of the edit.")
    near_rgb, near_dist = reflect_boundary(old.rgb, anchor_context, ~anchor_context)
    far_rgb, far_dist = reflect_boundary(old.rgb, outer_context, ~outer_context)
    blend = np.clip(near_dist / np.maximum(near_dist + far_dist, 1.), 0., 1.)
    blend = blend**2 * (3 - 2*blend)
    guide = old.rgb.copy()
    guide[edit] = np.rint(near_rgb[edit] * (1-blend[edit,None]) + far_rgb[edit]*blend[edit,None]).astype("u1")
    za = old.depth.ravel()[nearest(anchor_context)[1]]
    zb = old.depth.ravel()[nearest(outer_context)[1]]
    bridge = 1./((1-blend)/np.maximum(za,.15) + blend/np.maximum(zb,.15))
    # A genuine occlusion must retain its front/back arrangement rather than
    # turning an object outline into a sloped sheet.
    continuity = np.abs(za-zb) <= np.maximum(.78, .22*np.minimum(za,zb))
    allowed = edit & continuity & (near_dist <= 2.2*radius+16) & (far_dist <= 2.2*radius+21)
    return guide, edit, allowed, bridge.astype("f4"), radius


def cut_mask(cloud, join, usable):
    uv, z = join.camera.project(cloud.means)
    xy, inside = pixels_at(uv, join.camera)
    x, y = xy.T
    old = join.old.depth[y,x]
    # Cut visible surface points within the supported patch only. Occluded
    # geometry on other layers remains available to the other cameras.
    close = np.abs(z-old) <= np.maximum(.28, .041*old)
    return inside & usable[y,x] & close & (z > .15)


def generate_patch(renderer, world, join, width, settings, painter, estimation, output, name):
    guide, edit, allowed, bridge, radius = guide_for_width(join, width, settings)
    if allowed.sum() < 24:
        raise ValueError("No same-surface pixels remain at that seam width.")
    rgb = sample(painter, settings, settings["seed"], repair=(guide, edit), strength=settings["strength"])
    raw, _ = estimation.estimate(rgb)
    context_alpha = np.where(edit, 0., join.old.alpha)
    context_depth = replace(join.old, alpha=context_alpha)
    estimated, audit = ray_depth(raw, context_depth, nearest(edit)[0], max_global_error=.37)
    if audit["heldout_median_absrel"]["ray"] > .12:
        raise ValueError("The repaired strip failed the holdout depth check.")
    feather = (nearest(~edit)[0] / 9.).clip(0, 1)
    depth = bridge + .64 * np.clip(estimated - bridge, -.11*bridge, .11*bridge) * feather
    valid = allowed & (depth > .15) & np.isfinite(depth)
    # Blend back to the local unchanged RGB at the outer edge of the mask.
    mixed = np.rint((1-feather[...,None])*join.old.rgb + feather[...,None]*rgb).astype("u1")
    remove_primary = cut_mask(world[0], join, valid)
    remove_background = cut_mask(world[1], join, valid)
    package = {
        "rgb":np.where(valid[...,None], mixed, 0),
        "depth":np.where(valid, depth, np.nan).astype("f4"),
        "remove_primary":remove_primary, "remove_background":remove_background,
    }
    np.savez_compressed(output/f"{name}.npz", **package)
    for key, array in (("inpaint",rgb), ("edit",edit.astype("u1")*255),
                       ("accepted",valid.astype("u1")*255)):
        Image.fromarray(array).save(output/f"{name}-{key}.jpg", quality=92)
    return package, {
        "width_m":width, "mask_px":int(edit.sum()), "accepted_mask_px":int(valid.sum()),
        "median_half_width_px":float(np.median(radius[edit])), "depth":audit,
        "removed_primary":int(remove_primary.sum()), "removed_background":int(remove_background.sum()),
    }


def apply_patch(world, camera, package, stride):
    layer = initialize(camera, package["rgb"], package["depth"], stride,
                       1900 + stride, max_depth_m=160)
    layer.opacity[:] = .95
    return (world[0].take(~package["remove_primary"]).append(layer),
            world[1].take(~package["remove_background"])), len(layer)


def seam_pairs(join):
    old = join.old
    inside_dist, inside = nearest(join.core & old.supported)
    outside_dist, outside = nearest(~join.core & old.supported)
    accepted = join.edge & (inside_dist <= 8.) & (outside_dist <= 11.)
    band = nearest(join.edge)[0] <= 9.
    # The same paired pixels and band are used for all density/width variants.
    return inside[accepted], outside[accepted], band


def score_pair(prior, view, pairs):
    a, b, band = pairs
    rgb = view.rgb.reshape(-1,3).astype("f4")
    depth = view.depth.ravel()
    valid = view.supported.ravel()
    shared = valid[a] & valid[b]
    a, b = a[shared], b[shared]
    return metrics(prior, view) | {
        "rim_pairs":len(a),
        "rim_rgb_jump":float(np.mean(np.abs(rgb[a]-rgb[b]))) if len(a) else None,
        "rim_depth_jump_rel":float(np.median(np.abs(depth[a]-depth[b])/np.maximum(depth[a],.2))) if len(a) else None,
        "rim_weak_alpha":float((view.alpha[band]<.80).mean()) if band.any() else None,
    }


def inspect_variants(renderer, original, variants, anchor, views, output):
    names = list(variants)
    font = ImageFont.load_default(size=18)
    width, height = 320, 180
    sheet = Image.new("RGB",(128+len(views)*(width+4),39+len(names)*(height+3)), "#26312c")
    text = ImageDraw.Draw(sheet)
    report = {name:[] for name in names}
    for i, row in enumerate(views):
        camera = camera_at(*row["pose"], size=(640,360))
        join = context(renderer, original, anchor, camera)
        pairs = seam_pairs(join)
        x = 128 + i*(width+4)
        text.text((x+6,8),row["label"],"white",font=font)
        for j,(name, world) in enumerate(variants.items()):
            if not i:
                text.text((5,47+j*(height+3)),name,"white",font=font)
            view, _ = observe(renderer, *world, camera)
            sheet.paste(Image.fromarray(view.rgb).resize((width,height),Image.Resampling.LANCZOS),
                        (x,39+j*(height+3)))
            report[name].append(row | score_pair(join.old, view, pairs))
    sheet.save(output/"ablation.jpg",quality=94)
    return report


def run(args, config, base, renderer, meter):
    settings = config["seam"]
    join = context(renderer, base, reference_anchor(base, settings), padded_camera(settings))
    variants = {"Seam input":base}
    passes = {}
    with meter.measure("width_variants"):
        pipe = load_pipeline(args.sdxl, "cuda")
        painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
        estimation = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
        for name, width in zip(("narrow", "wide"), settings["widths_m"], strict=True):
            print(f"Replacing {name} strip at {width:.2f} m", flush=True)
            try:
                patch, record = generate_patch(renderer, base, join, width, settings, painter,
                                               estimation, args.output, name)
            except ValueError as error:
                passes[name] = {"width_m":width, "status":"held", "reason":str(error)}
                continue
            record["densities"] = {}
            for stride in (2,1):
                world, count = apply_patch(base, join.camera, patch, stride)
                label = f"{name.capitalize()} s{stride}"
                variants[label] = world
                record["densities"][str(stride)] = {"added":count, "total":sum(map(len,world))}
                print(label, "new points:", count, flush=True)
            passes[name] = record
        del pipe, painter, estimation
        torch.cuda.empty_cache()
    with meter.measure("heldout_matched_camera_views"):
        anchor = reference_anchor(base, settings)
        results = inspect_variants(renderer, base, variants, anchor, config["replay"], args.output)
    write_record(args.output/"ablation.json", {
        "inputs":{"base":checksum(args.base), "config":checksum(args.input),
                  "method":checksum(Path(__file__))}, "memory":meter.report(), "variants":passes,
        "baseline_world_count":sum(map(len,base)), "views":results,
    })


def export(args, config, base, renderer, meter):
    report = json.loads((args.output/"ablation.json").read_text())
    if checksum(args.base) != report["inputs"]["base"] or checksum(args.input) != report["inputs"]["config"]:
        raise ValueError("The cached masked depth belongs to a different input.")
    name, stride = args.select.split("-")
    with np.load(args.output/f"{name}.npz", allow_pickle=False) as arrays:
        result, added = apply_patch(base, padded_camera(config["seam"]), arrays, int(stride))
    original = layers(args.comparison_base) if args.comparison_base else base
    path, fps = paths(args.route)
    export_dir = args.output/"selected"
    export_dir.mkdir()
    outfile = export_dir/"world.npz"
    save_layers(outfile, *result)
    with meter.measure("selected_matched_cuda_renders"):
        checks = compare(renderer, original, result, (), (), {"inspect":config["replay"]}, export_dir)
        records = video(renderer, original, result, path, fps, tuple(config["frame_px"]), export_dir/"tour.mp4")
    write_record(export_dir/"selection.json", {
        "selection":args.select, "added":added, "world_sha256":checksum(outfile),
        "comparison_base_sha256":checksum(args.comparison_base or args.base),
        "route_sha256":checksum(args.route), "memory":meter.report(),
        "gaussians_before":sum(map(len,original)), "gaussians_after":sum(map(len,result)),
        "heldout":checks, "frames":records,
        "means":{k:float(np.mean([row[k] for row in records]))
                 for k in ("alpha_before","alpha_after","low_before","low_after")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input","base","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("sdxl","depth","route","comparison-base"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--select", choices=("narrow-2","narrow-1","wide-2","wide-1"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(f"CUDA inference GPU: {torch.cuda.get_device_name(0)}", flush=True)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    config = json.loads(args.input.read_text())
    base = layers(args.base)
    with meter:
        if args.select:
            export(args, config, base, renderer, meter)
        else:
            args.output.mkdir(parents=True)
            run(args, config, base, renderer, meter)


if __name__ == "__main__":
    main()

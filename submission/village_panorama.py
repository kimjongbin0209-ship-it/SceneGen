"""Regenerate village surroundings in a shared image and fuse the result in 3D."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from diffusers import StableDiffusionXLInpaintPipeline
from reconstruction import gaussian_cpu
from reconstruction.geometry import initialize, pixels_at
from reconstruction.harbor_pose_sampling import checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.town import load_world
from reconstruction.town_geometry import camera_at
from village import CHECK_SIZE, load_pipeline, sample
from village_refine import figure, layers, nearest, outline, project, ray_depth, repair_motion, wide_camera
from village_route import camera_path, export_route, measure, reflect_boundary, save_layers, unmatted_rgb


def smoothstep(values):
    t = np.clip(values, 0., 1.)
    return t * t * (3. - 2. * t)


def anchor_context(cloud, image, camera, overlap):
    view = gaussian_cpu.render(cloud, camera, far=120.)
    surface, edge = outline(view)
    distance, _ = nearest(~surface)
    anchor_camera = camera_at(0, 0, 0, size=(image.shape[1], image.shape[0]))
    mapping = camera.intrinsic @ np.linalg.inv(anchor_camera.intrinsic)
    rgb = cv2.warpAffine(image, mapping[:2], (camera.width, camera.height),
                         flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    keep = (distance >= overlap) & surface
    return view, edge, distance, rgb, keep


def view_guide(previous, context, camera, exterior_px, soften_fringe):
    _, edge, distance, anchor_rgb, keep = context
    _, _, before = project(previous, camera)
    rim_distance, _ = nearest(edge)
    observed = before.alpha >= .75
    exterior = (distance == 0) & (rim_distance >= exterior_px) & observed
    if not exterior.any():
        raise ValueError("No exterior observations to guide the overlap.")
    before_rgb = unmatted_rgb(before, camera)
    inner_rgb, inner_gap = reflect_boundary(anchor_rgb, keep, ~keep)
    outer_rgb, outer_gap = reflect_boundary(before_rgb, exterior, ~exterior)
    mix = smoothstep(inner_gap / np.maximum(inner_gap + outer_gap, 1.))[..., None]
    guide = inner_rgb * (1 - mix) + outer_rgb * mix
    if soften_fringe:
        # Suppress repeated vertical features in extrapolation above and below
        # the observed scene while retaining detailed left/right context.
        y = np.arange(camera.height)[:, None]
        reference_rows = np.flatnonzero((distance > 0).any(axis=1))
        vertical_gap = np.maximum(reference_rows[0] - y, y - reference_rows[-1])
        far = smoothstep((vertical_gap - 5.) / 27.)
        missing = smoothstep((.8 - before.alpha) / .45)
        weight = (far * missing)[..., None]
        palette = cv2.GaussianBlur(guide, (0, 0), sigmaX=22., sigmaY=7.)
        guide += weight * (palette - guide)
    guide = np.rint(guide).clip(0, 255).astype("u1")
    # The input already has continuous color through the overlap. Give SDXL the
    # two reliable regions as fixed context and repaint the join and nearby holes.
    edit = ~(keep | exterior)
    return guide, edit, keep | exterior


def merge_color(observed, proposal, distance, overlap):
    # Continue broad color gradients while keeping high-frequency strokes from
    # the better-supported side of the overlap.
    width = overlap - 4
    weight = smoothstep((distance - 4) / width)
    fine = smoothstep((distance - .30 * overlap) / (.50 * overlap))
    ref, new = (im.astype(np.float32) for im in (observed, proposal))
    low_ref, low_new = (cv2.GaussianBlur(im, (0, 0), 4.) for im in (ref, new))
    rgb = (low_new + weight[..., None] * (low_ref - low_new)
           + new - low_new + fine[..., None] * ((ref - low_ref) - (new - low_new)))
    return np.rint(rgb).clip(0, 255).astype("u1")


def fuse(anchor, camera, context, proposal, depth_model, settings, output):
    view, edge, distance, observed, keep = context
    overlap = settings["overlap_px"]
    redraw = settings.get("edit_scope") == "full"
    rgb = proposal if redraw else merge_color(observed, proposal, distance, overlap)
    raw, _ = depth_model.estimate(rgb)
    rim_distance, _ = nearest(edge)
    depth, alignment = ray_depth(raw, view, rim_distance, max_global_error=.25)
    if (alignment["heldout_median_absrel"]["ray"] > .06
            or alignment["heldout_ray_p90_absrel"] > .22):
        raise ValueError(f"Boundary ray alignment did not pass held-out checks: {alignment}")
    weight = smoothstep((distance - 3.) / (overlap - 3.))
    weight *= smoothstep((view.alpha - .60) / .23)
    if redraw:
        # Moderate whole-image denoising can change silhouettes. Allow the new
        # depth estimate to move those surfaces while retaining the old scale.
        error = np.abs(depth - view.depth) / np.maximum(view.depth, .3)
        weight *= .8 * (1 - smoothstep(error / .15))
    # Retain observed depth in the core and transition to registered depth in
    # the generated surroundings. Using disparity makes the interpolation
    # vary smoothly under small camera translations.
    inv = np.divide(weight, view.depth, out=np.zeros_like(view.depth), where=weight > 0)
    depth = 1. / (inv + (1 - weight) / depth)
    depth = np.clip(depth, .3, 110.).astype("f4")

    def in_core(cloud):
        coordinates, z = camera.project(cloud.means)
        xy, inside = pixels_at(coordinates, camera)
        x, y = xy.T
        return inside & (z > .03) & keep[y, x]

    rebuilt = initialize(camera, rgb, depth, 2, 220, max_depth_m=115.)
    if redraw:
        stable = anchor.take(slice(0, 0))
        extension, cloud = rebuilt, rebuilt
    else:
        stable = anchor.take(in_core(anchor))
        extension = rebuilt.take(~in_core(rebuilt))
        cloud = stable.append(extension)
    Image.fromarray(rgb).save(output / "panorama.png")
    np.savez_compressed(output / "depth.npz", raw=raw, aligned=depth, reference=view.depth,
                        keep=keep, observed_radius=distance)
    return cloud, {
        "anchor_gaussians": len(anchor),
        "exact_anchor_gaussians_retained": len(stable),
        "reconstructed_gaussians": len(extension),
        "panorama_pixels": int(keep.size),
        "fixed_pixels": 0 if redraw else int(keep.sum()),
        "alignment": alignment,
    }


def seam_samples(anchor, camera, before):
    """Pair pixels on either side of the old anchor perimeter at a fixed pose."""
    core, outline_mask = outline(gaussian_cpu.render(anchor, camera, far=120.))
    inside_distance, inside = nearest(core & (before.alpha >= .7))
    outside_distance, outside = nearest(~core & (before.alpha >= .7))
    valid = outline_mask & (inside_distance <= 4) & (outside_distance <= 8)
    return inside[valid], outside[valid], (nearest(outline_mask)[0] <= 10)


def measure_join(rgb, alpha, inner, outer, band):
    channels = rgb.reshape(-1, 3).astype("f4")
    differences = np.abs(channels[inner] - channels[outer]).mean(axis=1)
    return {
        "match_count": len(inner),
        "rgb_jump": float(differences.mean()) if len(differences) else None,
        "rgb_jump_p90": float(np.quantile(differences, .9)) if len(differences) else None,
        "seam_weak_alpha": float((alpha[band] < .8).mean()),
    }


def compare(anchor, previous, scene, inspections, output):
    records = []
    for spec in inspections:
        camera = camera_at(*spec["pose"], size=CHECK_SIZE)
        _, _, old = project(previous, camera)
        new = gaussian_cpu.render(scene, camera, far=120.)
        pairs = seam_samples(anchor, camera, old)
        row = spec.copy()
        for label, view in (("before", old), ("after", new)):
            Image.fromarray(view.rgb).save(output / f"{spec['id']}-{label}.png")
            row[label] = measure(view) | measure_join(view.rgb, view.alpha, *pairs)
        records.append(row)
    figure({"inspection": inspections}, output)
    return records


def load_inputs(args):
    config = json.loads(args.input.read_text())
    route = json.loads(args.route.read_text()) | {"title": config["title"]}
    camera = wide_camera(config)
    previous = layers(args.base)
    anchor_world, _ = load_world(args.anchor_world)
    anchor = anchor_world.take(anchor_world.sources == 1)
    with Image.open(args.anchor_image) as image:
        rgb = np.asarray(image.convert("RGB"))
    context = anchor_context(anchor, rgb, camera, config["overlap_px"])
    return config, route, camera, previous, anchor, context


def repaint(previous, camera, context, settings, painter, output):
    guide, edit, known = view_guide(previous, context, camera, settings["exterior_px"], settings.get("soften_fringe", False))
    if settings.get("edit_scope") == "surroundings":
        keep = context[-1]
        edit, known = ~keep, keep
    elif settings.get("edit_scope") == "full":
        known = np.zeros_like(known)
        edit = ~known
    print(f"Repainting the panorama with seed {settings['seed']}", flush=True)
    proposal = sample(painter, settings, settings["seed"], repair=(guide, edit), strength=settings["strength"])
    if known.any():
        boundary, _ = nearest(known)
        weight = smoothstep(boundary / 14.)[..., None]
        proposal = np.rint(proposal * weight + guide * (1 - weight)).astype("u1")
    Image.fromarray(proposal).save(output / "proposal.png")
    Image.fromarray(edit.astype("u1") * 255).save(output / "mask.png")
    return proposal


def extend_vertical_edges(proposal, context, settings, painter):
    _, _, distance, anchor_rgb, _ = context
    reference_rows = np.flatnonzero((distance > 0).any(axis=1))
    width, height = settings["size_px"]
    corrected = proposal.copy()
    top_reference = (distance > 2) & (np.arange(height)[:, None] < reference_rows[0] + 22)
    muted_sky = (anchor_rgb.min(axis=2) >= 145) & (np.ptp(anchor_rgb.astype("i2"), axis=2) < 72)
    sky_rgb = np.median(anchor_rgb[top_reference & muted_sky], axis=0)
    for edge in settings.get("vertical_repairs", []):
        top = edge["side"] == "sky"
        split = reference_rows[0] + edge["inset_px"] if top else reference_rows[-1] + edge["inset_px"]
        strip = slice(0, edge["crop_height_px"]) if top else slice(height - edge["crop_height_px"], height)
        rows = np.arange(height)[strip, None]
        edit = np.broadcast_to(rows <= split if top else rows >= split, (len(rows), width))
        crop = corrected[strip].copy()
        reflected, distance_px = reflect_boundary(crop, ~edit, edit)
        fill = cv2.GaussianBlur(reflected, (0, 0), sigmaX=18., sigmaY=6.).astype("f4")
        if top:
            # Initialize from actual sky colors in the anchor so reflected
            # foreground foliage cannot tint the upper extension.
            fill = .10 * fill + .90 * (sky_rgb - [7, 1, -8])
        else:
            meadow = (distance > 2) & (np.arange(height)[:, None] >= reference_rows[-1] - 30)
            grassy = (anchor_rgb[..., 1] > 120) & (anchor_rgb[..., 1].astype("i2") - anchor_rgb[..., 2] > 20)
            ground_rgb = np.median(anchor_rgb[meadow & grassy], axis=0)
            fill = .5 * fill + .5 * ground_rgb
        guide = np.where(edit[..., None], np.rint(fill).clip(0, 255), crop).astype("u1")
        print(f"Extending the {edge['side']} with seed {edge['seed']}", flush=True)
        rgb = sample(painter, settings | edge | {"size_px": [width, len(rows)]}, edge["seed"],
                     repair=(guide, edit), strength=edge["strength"])
        weight = smoothstep(distance_px[edit] / edge["feather_px"])[:, None]
        crop[edit] = np.rint(rgb[edit] * weight + crop[edit] * (1 - weight)).astype("u1")
        corrected[strip] = crop
    return corrected


def generate(args, config, camera, previous, anchor, context, candidate, depth_model, painter):
    settings = config | candidate
    proposal = repaint(previous, camera, context, settings, painter, args.output)
    proposal = extend_vertical_edges(proposal, context, settings, painter)
    Image.fromarray(proposal).save(args.output / "extended-rgb.png")
    return fuse(anchor, camera, context, proposal, depth_model, settings, args.output)


def export(args, config, route, previous, anchor, cloud, details):
    output = args.output
    checkpoint = output / "world.npz"
    empty = cloud.take(slice(0, 0))
    save_layers(checkpoint, cloud, empty)
    records = compare(anchor, previous, cloud, config["inspection"], output)
    frames, _ = export_route(previous[0], cloud, empty, camera_path(route["route"], route["fps"]), route,
                             args.base, checkpoint, output, before_background=previous[1],
                             compare_labels=("이전 버전", "연속 재생성"))
    report = {
        "input_sha256": checksum(args.input), "route_sha256": checksum(args.route),
        "base_sha256": checksum(args.base), "anchor_world_sha256": checksum(args.anchor_world),
        "anchor_image_sha256": checksum(args.anchor_image), "world_sha256": checksum(checkpoint),
        "depth_sha256": checksum(args.depth / "model.safetensors"), "scene_gaussians": len(cloud),
        "device": args.device, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "torch": str(torch.__version__), "diffusers": version("diffusers"),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "selected_seed": config["selected_seed"], "details": details, "inspection": records, "frames": frames,
        "route_means": {phase: {key: float(np.mean([row[phase][key] for row in frames]))
                                for key in ("low_alpha", "support")}
                        for phase in ("before", "after")},
    }
    write_record(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "route", "base", "anchor-world", "anchor-image", "sdxl", "depth", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cuda",))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("A single CUDA GPU is required.")
    torch.cuda.reset_peak_memory_stats()
    print(f"Inference GPU: {torch.cuda.get_device_name(0)}", flush=True)
    config, route, camera, previous, anchor, context = load_inputs(args)
    candidate = next(row for row in config["candidates"] if row["seed"] == config["selected_seed"])
    depth_model = MetricDepth("Outdoor", args.device, args.depth, size="Small")
    pipe = load_pipeline(args.sdxl, args.device)
    painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
    cloud, details = generate(args, config, camera, previous, anchor, context, candidate, depth_model, painter)
    if "motion_repair" in config:
        empty = cloud.take(slice(0, 0))
        try:
            (_, additions), records = repair_motion((cloud, empty), config, route, depth_model, painter, args.output)
        except ValueError as error:
            records = [{"status": "held", "reason": str(error)}]
        else:
            if len(additions):
                cloud = cloud.append(additions)
        details["motion_repair"] = records
    del depth_model, painter, pipe
    export(args, config, route, previous, anchor, cloud, details)


if __name__ == "__main__":
    main()

"""Align village disocclusions along camera rays and repair their shared 3D seam."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import torch

from diffusers import StableDiffusionXLInpaintPipeline
from pose_selection.maps import CELL_METERS
from reconstruction import gaussian_cpu
from reconstruction.geometry import initialize, interior, pixels_at
from reconstruction.harbor_pose_sampling import checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.lucid_station_world import fit_depth
from reconstruction.town import load_world
from reconstruction.town_geometry import camera_at
from village import CHECK_SIZE, load_pipeline, sample
from village_route import (
    camera_path, composite_layers, export_route, hole_mask, measure, reflect_boundary, save_layers, unmatted_rgb,
)


def layers(path):
    cloud, _ = load_world(path)
    with np.load(path, allow_pickle=False) as data:
        split = int(data["background_start"])
    return cloud.take(slice(0, split)), cloud.take(slice(split, None))


def wide_camera(config):
    camera = camera_at(0, 0, 0, size=tuple(config["reference_size_px"]))
    width, height = config["size_px"]
    intrinsic = camera.intrinsic.copy()
    intrinsic[:2, 2] = [(width - 1) / 2, (height - 1) / 2]
    return replace(camera, intrinsic=intrinsic, width=width, height=height)


def project(clouds, camera):
    front, back = (gaussian_cpu.render(cloud, camera, far=120.) for cloud in clouds)
    return front, back, composite_layers(front, back, camera)


def nearest(mask):
    distance, labels = cv2.distanceTransformWithLabels(
        (~mask).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    positions = np.zeros(labels.max() + 1, dtype=np.int32)
    positions[labels[mask]] = np.flatnonzero(mask)
    return distance, positions[labels]


def surface_depth(front, back):
    return np.where(front.alpha >= .5, front.depth, back.depth)


def outline(front):
    supported = cv2.morphologyEx((front.alpha >= .5).astype("u1"), cv2.MORPH_CLOSE,
                                np.ones((5, 5), "u1"))
    contours, _ = cv2.findContours(supported, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(supported)
    cv2.drawContours(core, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    edge = cv2.morphologyEx(core, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1"))
    return core.astype(bool), edge.astype(bool)


def seam_band(front, back, camera, epsilon):
    core, edge = outline(front)
    _, edge_depth = nearest(core & (front.alpha >= .82))
    radius = camera.focal * epsilon / np.maximum(front.depth.ravel()[edge_depth], .15)
    # Keep only joins with existing synthesis close enough to provide exterior context.
    joins = edge & (nearest(back.alpha >= .45)[0] <= radius + 3)
    distance, _ = nearest(joins)
    return distance <= radius, joins, distance


def pixels_features(mask, depth):
    y, x = np.nonzero(mask)
    return np.column_stack((x, y, 72. * np.log(depth[mask])))


def neighbors(known, target, z_known, z_target, values, radius):
    """Smooth same-surface evidence in image space with relative depth as a range term."""
    tree = cKDTree(pixels_features(known, z_known))
    feats = pixels_features(target, z_target)
    values = values[known]
    result = np.empty((len(feats), *values.shape[1:]), dtype=np.float32)
    confidence = np.empty(len(feats), dtype=np.float32)
    for start in range(0, len(feats), 8192):
        sl = slice(start, start + 8192)
        q = feats[sl]
        d, i = tree.query(q, k=list(range(1, min(12, len(values)) + 1)), workers=4)
        disparity = (q[:, None, 2] - tree.data[i, 2]) / 10.
        w = np.exp(-.5 * disparity ** 2) / (d ** 2 + 9.)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        result[sl] = np.einsum("ij,ij...->i...", w, values[i])
        confidence[sl] = np.maximum(0., 1. - (d[:, 0] / radius) ** 2) ** 2
    return result, confidence


def ray_depth(raw, front, seam_distance, *, max_global_error=.18):
    """Calibrate depth, then interpolate same-ray boundary residuals as in LucidDreamer."""
    reliable = (front.alpha >= .82) & interior(front.depth) & interior(raw)
    near = reliable & (seam_distance <= 112)
    calibrated, fit = fit_depth(raw, front.depth, near)
    if fit.get("selected_audit", 1.) > max_global_error:
        calibrated, fit = fit_depth(raw, front.depth, reliable)
    if fit.get("selected_audit", 1.) > max_global_error:
        raise ValueError(f"Insufficient depth matches: {fit}")

    y, x = np.indices(raw.shape)
    tiles = ((x // 12) + 2 * (y // 12)) % 5
    near &= np.isfinite(calibrated)
    train = near & (tiles >= 2) & (x % 2 == 0) & (y % 2 == 0)
    audit = near & (tiles == 0) & (seam_distance <= 64)
    if min(train.sum(), audit.sum()) < 96:
        raise ValueError("Too few separated boundary depth matches.")
    query = np.isfinite(calibrated) & (seam_distance <= 176)
    delta = np.clip(front.depth - calibrated, -.38 * calibrated, .38 * calibrated)
    correction, trust = neighbors(train, query, calibrated, calibrated, delta, radius=116.)
    aligned = calibrated.copy()
    aligned[query] += correction * trust
    error = {
        name: float(np.median(np.abs(depth[audit] / front.depth[audit] - 1)))
        for name, depth in (("raw", raw), ("global", calibrated), ("ray", aligned))
    }
    ray_p90 = float(np.quantile(np.abs(aligned[audit] / front.depth[audit] - 1), .9))
    return aligned, {"fit": fit, "boundary_matches": int(train.sum()),
                     "heldout_pixels": int(audit.sum()), "heldout_median_absrel": error,
                     "heldout_ray_p90_absrel": ray_p90}


def guide_image(view, camera, band, depth):
    color = unmatted_rgb(view, camera)
    valid_depth = np.isfinite(depth) & (depth > .15)
    context = (view.alpha >= .83) & ~band
    # Supply context to the estimator beyond the observed panorama and soften its
    # influence on the band. Color neighbors also have to agree in depth.
    guide, _ = reflect_boundary(color, context, ~context)
    target = band & valid_depth
    known = context & valid_depth
    mixed, trust = neighbors(known, target, depth, depth, color, radius=34.)
    guide[target] = np.rint(mixed * trust[:, None] + guide[target] * (1 - trust[:, None])).astype("u1")
    return guide


def cut_and_warp(cloud, camera, band, depth, distance, front=None):
    uv, z = camera.project(cloud.means)
    uv, inside = pixels_at(uv, camera)
    x, y = uv.T
    cut = inside & (z > .03) & band[y, x]
    if front is None:
        return cloud.take(~cut), int(cut.sum()), 0

    target = depth[y, x]
    # Retain the observed foreground's visibility under ordinary 3D depth sorting.
    target = np.maximum(target, np.where(front.alpha[y, x] >= .82, front.depth[y, x] + .02, 0))
    supported = inside & ~cut & (z > .03) & np.isfinite(target) & (distance[y, x] <= 176)
    proximity = np.clip(1 - distance[y, x] / 176, 0., 1.)
    new_z = z.copy()
    new_z[supported] += np.clip(target[supported] - z[supported],
                               -.58 * z[supported], .85 * z[supported]) * proximity[supported]
    ratio = np.divide(new_z, z, out=np.ones_like(z), where=supported)
    origin = camera.pose.center * CELL_METERS
    warped = replace(cloud, means=(origin + (cloud.means - origin) * ratio[:, None]).astype("f4"),
                     covars=(cloud.covars * ratio[:, None, None] ** 2).astype("f4"))
    return warped.take(~cut), int(cut.sum()), int((np.abs(new_z - z) > .025).sum())


def paint_depth(view, reference, camera, edit, distance, settings, depth_model, painter):
    color = unmatted_rgb(view, camera)
    context = view.alpha >= .8
    base_guide, _ = reflect_boundary(color, context, ~context)
    prior_raw, _ = depth_model.estimate(base_guide)
    prior, _ = ray_depth(prior_raw, reference, distance)
    guide = guide_image(view, camera, edit, prior)
    rgb = sample(painter, settings, settings["seed"], repair=(guide, edit), strength=settings["strength"])
    raw, _ = depth_model.estimate(rgb)
    depth, alignment = ray_depth(raw, reference, distance)

    # Preserve the reliable texture at the outer edge of the edited strip.
    edge_distance, _ = nearest(~edit)
    blend = np.clip(edge_distance / 5., 0., 1.)
    blend = blend * blend * (3 - 2 * blend)
    feather = edit & (view.alpha >= .82)
    weight = blend[feather, None]
    rgb[feather] = np.rint(rgb[feather] * weight + color[feather] * (1 - weight)).astype("u1")
    return rgb, guide, raw, depth, alignment


def lift(camera, rgb, depth, mask, source):
    incoming = initialize(camera, rgb, depth, 2, source, max_depth_m=115.)
    coords, inside = pixels_at(camera.project(incoming.means)[0], camera)
    x, y = coords.T
    return incoming.take(inside & mask[y, x])


def refine(before, camera, config, depth_model, painter, output):
    front, back, view = project(before, camera)
    band, seam, distance = seam_band(front, back, camera, config["epsilon_m"])
    if not band.any():
        raise ValueError("The saved disocclusions have no supported seam.")
    print(f"Repainting {int(band.sum()):,} pixels at the shared scene boundary", flush=True)
    rgb, guide, raw, depth, alignment = paint_depth(
        view, front, camera, band, distance, config, depth_model, painter,
    )

    # Retain original surface depths where the strip overlaps strong primary geometry.
    weight = np.clip((front.alpha - .42) / .4, 0, 1)
    depth = depth * (1 - weight) + front.depth * weight
    primary, removed_front, _ = cut_and_warp(before[0], camera, band, depth, distance)
    background, removed_back, moved = cut_and_warp(before[1], camera, band, depth, distance, front)
    patches = lift(camera, rgb, depth, band, 204)
    for label, array in (("panorama", view.rgb), ("mask", band.astype("u1") * 255),
                         ("guide", guide), ("inpaint", rgb)):
        Image.fromarray(array).save(output / f"{label}.png")
    np.savez_compressed(output / "depth.npz", raw=raw, aligned=depth, band=band, seam=seam,
                        primary=front.depth)
    row = {
        "epsilon_m": config["epsilon_m"], "band_pixels": int(band.sum()),
        "removed_primary": removed_front, "removed_background": removed_back,
        "moved_background": moved, "replacement_gaussians": len(patches), "alignment": alignment,
        "anchor_points_retained": int((primary.sources == 1).sum()),
    }
    return (primary.append(patches), background), row


def protect_centers(patches, primary, poses):
    keep = np.ones(len(patches), dtype=bool)
    for pose in poses:
        camera = camera_at(*pose, size=CHECK_SIZE)
        front = gaussian_cpu.render(primary, camera, far=120.)
        uv, z = camera.project(patches.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        target = front.depth[y, x]
        keep &= ~(inside & (z > .03) & (front.alpha[y, x] >= .85)
                  & (z < target - np.maximum(.05, .025 * target)))
    return patches.take(keep)


def repair_motion(world, config, route, depth_model, painter, output):
    primary, background = world
    records = []
    protected = route["baseline_protected"]
    settings = config | config["motion_repair"]
    size = tuple(settings["size_px"])
    for index, spec in enumerate(settings["views"]):
        pose = spec["pose"]
        camera = camera_at(*pose, size=size)
        front, back, view = project((primary, background), camera)
        gaps = hole_mask(view.alpha)
        if not gaps.any():
            records.append(spec | {"status": "already covered"})
            continue
        print(f"Depth-aware residual inpaint at {spec['id']}", flush=True)
        reference = replace(view, depth=surface_depth(front, back))
        distance, _ = nearest(gaps)
        edit = distance <= 4.
        rgb, _, _, depth, alignment = paint_depth(
            view, reference, camera, edit, distance, settings | spec, depth_model, painter,
        )
        patches = lift(camera, rgb, depth, edit & (view.alpha < .72), 205 + index)
        points = protect_centers(patches, primary, protected)
        patched_background = background.append(points)
        _, _, result = project((primary, patched_background), camera)
        old, new = measure(view), measure(result)
        accepted = bool(len(points) and new["low_alpha"] < old["low_alpha"])
        record = spec | {"status": "accepted" if accepted else "held",
                         "gap_pixels": int(gaps.sum()), "before": old, "after": new,
                         "rejected_centers": len(patches) - len(points),
                         "added": len(points) if accepted else 0, "alignment": alignment}
        records.append(record)
        if accepted:
            background = patched_background
        for label, image in (("before", view.rgb), ("mask", edit.astype("u1") * 255),
                             ("inpaint", rgb), ("after", result.rgb)):
            Image.fromarray(image).save(output / f"{spec['id']}-residual-{label}.png")
    return (primary, background), records


def seam_pairs(front, back):
    core, edge = outline(front)
    d_inner, inside = nearest(core & (front.alpha >= .85))
    d_outer, outside = nearest(~core & (front.alpha < .2) & (back.alpha >= .7))
    valid = edge & (d_inner <= 5) & (d_outer <= 10)
    return inside[valid], outside[valid]


def score(views, pairs):
    front, back, view = views
    inner, outer = pairs
    depth = surface_depth(front, back).ravel()
    colors = view.rgb.reshape(-1, 3).astype("f4")
    valid = (depth[inner] > .03) & (depth[outer] > .03)
    a, b = inner[valid], outer[valid]
    return {
        "depth_jump_absrel": float(np.median(np.abs(depth[a] - depth[b]) / depth[a])) if len(a) else None,
        "rgb_jump": float(np.mean(np.abs(colors[inner] - colors[outer]))) if len(inner) else None,
        "matched_pairs_with_depth": int(valid.sum()), "low_alpha": float((view.alpha < .35).mean()),
    }


def validate(before, after, config, output):
    records = []
    for spec in config["inspection"]:
        camera = camera_at(*spec["pose"], size=CHECK_SIZE)
        views = [project(scene, camera) for scene in (before, after)]
        pairs = seam_pairs(*views[0][:2])
        row = spec | {"frozen_pairs": len(pairs[0]), "before": score(views[0], pairs), "after": score(views[1], pairs)}
        for label, view in zip(("before", "after"), views, strict=True):
            Image.fromarray(view[2].rgb).save(output / f"{spec['id']}-{label}.png")
        records.append(row)
    return records


def figure(config, output):
    views = config["inspection"]
    width, height, gap, margin = 384, 216, 5, 92
    figure = Image.new("RGB", (margin + (width + gap) * len(views) - gap, 44 + 2 * height + gap), "#202e28")
    draw = ImageDraw.Draw(figure)
    font = ImageFont.load_default(size=22)
    for col, spec in enumerate(views):
        x = margin + col * (width + gap)
        draw.text((x + 8, 11), spec["label"], fill="white", font=font)
        for row, label in enumerate(("before", "after")):
            y = 44 + row * (height + gap)
            if not col:
                draw.text((9, y + 10), label.capitalize(), fill="white", font=font)
            with Image.open(output / f"{spec['id']}-{label}.png") as src:
                figure.paste(src.resize((width, height), Image.Resampling.LANCZOS), (x, y))
    figure.save(output / "seams.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "route", "sdxl", "depth", "base", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cuda", "mps"))
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    route = json.loads(args.route.read_text()) | {"title": config["title"]}
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    before = layers(args.base)
    camera = wide_camera(config)
    depth_model = MetricDepth("Outdoor", "cpu", args.depth, size="Small")
    pipe = load_pipeline(args.sdxl, args.device)
    painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
    after, repair = refine(before, camera, config, depth_model, painter, args.output)
    after, motion_repairs = repair_motion(after, config, route, depth_model, painter, args.output)
    del depth_model, painter, pipe
    checkpoint = args.output / "world.npz"
    save_layers(checkpoint, *after)
    records = validate(before, after, config, args.output)
    figure(config, args.output)
    report = {
        "input_sha256": checksum(args.input), "base_sha256": checksum(args.base),
        "route_sha256": checksum(args.route),
        "world_sha256": checksum(checkpoint), "depth_sha256": checksum(args.depth / "model.safetensors"),
        "device": args.device, "torch": str(torch.__version__), "diffusers": version("diffusers"),
        "before_gaussians": sum(map(len, before)), "after_gaussians": sum(map(len, after)),
        "repair": repair, "motion_repairs": motion_repairs, "inspection": records,
    }
    print(json.dumps(report, indent=2), flush=True)
    write_record(args.output / "report.json", report)
    frames, _ = export_route(before[0], *after, camera_path(route["route"], route["fps"]), route,
                             args.base, checkpoint, args.output, before_background=before[1],
                             compare_labels=("정합 전", "정합 후"))
    report["frames"] = frames
    report["route_means"] = {
        phase: {key: float(np.mean([row[phase][key] for row in frames])) for key in ("low_alpha", "support")}
        for phase in ("before", "after")
    }
    write_record(args.output / "report.json", report)


if __name__ == "__main__":
    main()

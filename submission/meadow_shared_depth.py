"""Register two generated pasture backgrounds and fuse one shared RGB-D patch."""

import argparse
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from scipy.optimize import lsq_linear
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import anchor_subjects, expand, observe, paths, screen_subject, video
from meadow_panorama import panorama_camera, smoothstep
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import Camera, interior, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection
from village import load_pipeline, sample
from village_refine import layers, nearest, neighbors, outline, ray_depth
from village_route import reflect_boundary, save_layers


UPSTREAM = (
    "https://github.com/luciddreamer-cvlab/LucidDreamer/blob/"
    "4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484"
)


@dataclass(frozen=True)
class View:
    camera: Camera
    reference: Projection
    reliable: np.ndarray
    edit: np.ndarray
    rgb: np.ndarray
    raw: np.ndarray


def stable(view):
    return (view.alpha >= .91) & interior(view.depth)


def terrain_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 14) & (hsv[..., 0] <= 88) & (hsv[..., 1] >= 25)


def subject_mask(renderer, subjects, camera):
    alpha, _ = screen_subject(renderer, subjects, camera)
    return expand(alpha >= .10, 13)


def join_region(renderer, anchor, subjects, camera, view, config):
    source, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    core, edge = outline(source)
    protected = subject_mask(renderer, subjects, camera)
    available = view.supported & ~protected
    if not (available & core).any() or not (available & ~core).any():
        return np.zeros_like(core), view.depth, edge & False, core, protected
    inner_distance, inner = nearest(available & core)
    outer_distance, outer = nearest(available & ~core)
    left = view.depth.ravel()[inner]
    right = view.depth.ravel()[outer]
    xx = np.abs(np.arange(camera.width) - camera.intrinsic[0, 2])
    yy = np.arange(camera.height)[:, None] / camera.height
    low, high = config["depth_range_m"]
    eligible = (expand(terrain_mask(view.rgb), 6) & ~protected
                & (left >= low) & (left <= high) & (right >= low) & (right <= high))
    # Follow the sides of the source footprint through the hillside. The top
    # edge often belongs to the sky and is excluded from this terrain edit.
    shape = core.astype("f4")
    horizontal = abs(cv2.Sobel(shape, cv2.CV_32F, 1, 0))
    vertical = abs(cv2.Sobel(shape, cv2.CV_32F, 0, 1))
    side_edge = (horizontal > .1) & (horizontal >= .55 * vertical)
    # Discard actual occlusion boundaries, for example a tree in front of a hill.
    same_surface = np.abs(left - right) <= np.maximum(.7, .18 * np.minimum(left, right))
    edge &= (side_edge & eligible & same_surface & (inner_distance <= 8) & (outer_distance <= 12)
             & (yy >= .16) & (yy <= .90)
             & (xx[None, :] >= .17 * camera.width))
    if not edge.any():
        return np.zeros_like(core), view.depth, edge, core, protected
    distance, lookup = nearest(edge)
    mixing = inner_distance / np.maximum(inner_distance + outer_distance, 1)
    plane = 1 / ((1 - mixing) / np.maximum(left, .15) + mixing / np.maximum(right, .15))
    expected = np.where(stable(view), view.depth, plane)
    is_hill = (lookup // camera.width) < .43 * camera.height
    width = np.where(is_hill, config["hillside_width_m"], config["seam_width_m"])
    radius = np.clip(camera.focal * width / plane.ravel()[lookup], np.where(is_hill, 13, 5), 33)
    edit = ((distance <= radius) & eligible & same_surface & (expected >= low) & (expected <= high))
    return edit, expected.astype("f4"), edge, core, protected


def lift_mask(camera, depth, mask):
    return optical_center(camera) + camera.rays()[mask] * depth[mask, None]


def capture(renderer, world, anchor, subjects, camera, seam_points, config, painter, estimator, seed):
    reference, _ = observe(renderer, *world, camera)
    one, _, _, _, protected = join_region(renderer, anchor, subjects, camera, reference, config)
    uv, z = camera.project(seam_points)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    visible = inside & (z > .15) & (abs(z - reference.depth[y, x]) <= np.maximum(.44, .09*z))
    projected = np.zeros(reference.depth.shape, bool)
    projected[y[visible], x[visible]] = True
    edit = (expand(projected, 5) | one) & ~protected & expand(terrain_mask(reference.rgb), 5)
    if edit.sum() < 160:
        raise ValueError("Projected hillside seam has too few eligible pixels.")
    reliable = stable(reference) & ~protected & ~edit
    guide, _ = reflect_boundary(reference.rgb, reliable, edit)
    rgb = sample(painter, config, seed, repair=(guide, edit), strength=config["strength"])
    raw, _ = estimator.estimate(rgb)
    return View(camera, reference, reliable, edit, rgb, raw)


def rays_at(camera, xy):
    homog = np.column_stack((xy, np.ones(len(xy))))
    return homog @ np.linalg.inv(camera.intrinsic).T @ camera.world_to_camera[:, :3]


def at(image, xy):
    return ndimage.map_coordinates(image, (xy[:, 1], xy[:, 0]), order=1, mode="nearest")


def common_points(target, reference, region, foreground, views, config):
    yy, xx = np.indices(region.shape)
    low, high = config["depth_range_m"]
    known = (stable(reference) & ~foreground & expand(region, 100) & terrain_mask(reference.rgb)
             & (reference.depth >= low) & (reference.depth <= high) & (xx % 4 == 0) & (yy % 4 == 0))
    positions = lift_mask(target, reference.depth, known)
    uv, z, raw, rays = [], [], [], []
    keep = np.ones(len(positions), bool)
    for view in views:
        coords, depth = view.camera.project(positions)
        xy, inside = pixels_at(coords, view.camera)
        x, y = xy.T
        keep &= (inside & (depth > .2) & view.reliable[y, x] & interior(view.raw)[y, x]
                 & (abs(depth - view.reference.depth[y, x]) <= np.maximum(.21, .04 * depth)))
        uv.append(coords)
        z.append(depth)
    positions = positions[keep]
    for i, view in enumerate(views):
        uv[i] = uv[i][keep]
        z[i] = z[i][keep]
        raw.append(at(view.raw, uv[i]))
        rays.append(rays_at(view.camera, uv[i]))
    # Spatially held-out tiles never enter either fit or the residual interpolation.
    tiles = (xx[known][keep] // 20 + 2 * (yy[known][keep] // 20)) % 5
    fit = tiles >= 2
    test = tiles == 0
    if min(fit.sum(), test.sum()) < 80:
        raise ValueError(f"Insufficient co-visible hillside overlap: {fit.sum()} train / {test.sum()} held out")
    return positions, uv, np.stack(z, axis=1), np.stack(raw, axis=1), np.stack(rays, axis=1), fit, test


def fit_affines(raw, z, rays, centers, *, joint):
    """Fit two camera-z affine maps to the same 3D points with Huber weights."""
    system = np.zeros((len(z), 2, 4), "f8")
    system[:, 0, :2] = np.column_stack((raw[:, 0], np.ones(len(raw))))
    system[:, 1, 2:] = np.column_stack((raw[:, 1], np.ones(len(raw))))
    design = (system / z[..., None]).reshape(-1, 4)
    targets = np.ones(len(design))
    if joint:
        left = rays[:, 0, :, None] * system[:, 0, None, :]
        right = rays[:, 1, :, None] * system[:, 1, None, :]
        normalize = 1.5 / np.mean(z, axis=1)
        design = np.vstack((design, ((left - right) * normalize[:, None, None]).reshape(-1, 4)))
        targets = np.r_[targets, (normalize[:, None] * (centers[1] - centers[0])).ravel()]
    weights = np.ones_like(targets)
    for _ in range(7):
        fit = lsq_linear(design * weights[:, None], targets * weights,
                         bounds=([.18, -25., .18, -25.], [5., 55., 5., 55.])).x
        error = np.abs(design @ fit - targets)
        weights = np.sqrt(np.minimum(1., .045 / np.maximum(error, 1e-8)))
    return fit.reshape(2, 2)


def lucid_ray_residual(camera, uv, estimates, observed, query, depth_guide):
    """Camera-ray projection and linear/nearest interpolation from LucidDreamer.

    Adapted from Chung et al., LucidDreamer, luciddreamer.py lines 451–484
    at the revision linked in UPSTREAM (CC BY-NC-SA 4.0). Uses paired
    background anchors, camera-z depths, and a bounded local correction.
    """
    origin = optical_center(camera)
    draft = rays_at(camera, uv) * estimates[:, None]
    reference = observed - origin
    # Project each reference point onto the ray of its generated pixel.
    coefficient = np.sum(reference * draft, axis=1) / np.sum(draft * draft, axis=1)
    local = ((coefficient - 1)[:, None] * draft) @ camera.world_to_camera[2, :3]
    local = np.clip(local, -.36 * estimates, .36 * estimates)
    w, h = camera.width - 1, camera.height - 1
    locations = np.vstack((uv, [[0, 0], [0, h], [w, 0], [w, h]]))
    displacements = np.r_[local, np.zeros(4)]
    yy, xx = np.nonzero(query)
    target = np.column_stack((xx, yy))
    linear = griddata(locations, displacements, target, method="linear")
    missing = ~np.isfinite(linear)
    if missing.any():
        linear[missing] = griddata(locations, displacements, target[missing], method="nearest")
    # At a true depth discontinuity, supplement the original interpolation
    # with nearby landmarks from the same surface. Using depth only for the
    # distance lets the corrections remain relative to the generated rays.
    ref_z = observed @ camera.world_to_camera[2, :3] + camera.world_to_camera[2, 3]
    depth_scale = 82.
    landmarks = np.column_stack((uv, depth_scale * np.log(ref_z)))
    surface_target = np.column_stack((target, depth_scale * np.log(np.maximum(depth_guide[query], .15))))
    distance, keys = cKDTree(landmarks).query(surface_target, k=5, workers=4)
    weights = 1 / (distance**2 + 4)
    average = np.sum(local[keys] * weights, axis=1) / np.sum(weights, axis=1)
    trust = .72 * smoothstep(1 - distance[:, 0] / 42)
    correction = np.zeros(query.shape, "f4")
    correction[query] = linear * (1 - trust) + average * trust
    return correction


def measure_alignment(predicted, z, rays, centers):
    recon = centers[None, :, :] + rays * predicted[..., None]
    gap = np.linalg.norm(recon[:, 0] - recon[:, 1], axis=1)
    relative = np.abs(predicted / z - 1)
    return {
        "median_world_gap_m": float(np.median(gap)), "p90_world_gap_m": float(np.quantile(gap, .9)),
        "median_absrel": np.median(relative, axis=0).tolist(),
    }


def register(target, reference, region, foreground, views, config):
    points, uv, z, raw, rays, fit, test = common_points(target, reference, region, foreground, views, config)
    centers = np.stack([optical_center(view.camera) for view in views])
    independent = fit_affines(raw[fit], z[fit], rays[fit], centers, joint=False)
    joint = fit_affines(raw[fit], z[fit], rays[fit], centers, joint=True)
    pred = raw * joint[:, 0] + joint[:, 1]
    aligned = []
    for i, view in enumerate(views):
        estimated = (view.raw * joint[i, 0] + joint[i, 1]).astype("f4")
        finite = pred[:, i] > .2
        train = fit & finite
        query = expand(view.edit, 110) | view.reliable
        guide = np.where(view.reliable, view.reference.depth, estimated)
        correction = lucid_ray_residual(view.camera, uv[i][train], pred[train, i], points[train], query, guide)
        aligned.append(np.maximum(estimated + correction, .15))
    registered = np.column_stack([at(depth, coords[test]) for depth, coords in zip(aligned, uv, strict=True)])
    measures = {}
    for stage, estimate in (
        ("raw", raw[test]), ("independent_affine", raw[test] * independent[:, 0] + independent[:, 1]),
        ("joint_affine", pred[test]), ("luciddreamer_rays", registered),
    ):
        measures[stage] = measure_alignment(estimate, z[test], rays[test], centers)
    return aligned, {
        "common_points": len(points), "fit_points": int(fit.sum()), "heldout_points": int(test.sum()),
        "affines_independent": independent.tolist(), "affines_joint": joint.tolist(), "heldout": measures,
        "source": UPSTREAM,
    }


def warp(view, depth, target, expected):
    valid = view.edit & interior(depth) & (depth > .2)
    positions = lift_mask(view.camera, depth, valid)
    uv, z = target.project(positions)
    xy, inside = pixels_at(uv, target)
    x, y = xy.T
    plausible = abs(z - expected[y, x]) <= np.maximum(.34, .075 * expected[y, x])
    ix = np.flatnonzero(inside & (z > .2) & plausible)
    flat = y[ix] * target.width + x[ix]
    order = np.lexsort((z[ix], flat))
    pixels, first = np.unique(flat[order], return_index=True)
    pick = ix[order[first]]
    rgb = np.zeros((*expected.shape, 3), "u1")
    result = np.zeros_like(expected)
    rgb.reshape(-1, 3)[pixels] = view.rgb[valid][pick]
    result.ravel()[pixels] = z[pick]
    if len(pick):
        distance, index = nearest(result > .2)
        nearby = result.ravel()[index]
        gaps = (result == 0) & (distance <= 1.4) & (abs(nearby - expected) <= np.maximum(.28, .06*expected))
        result[gaps] = nearby[gaps]
        rgb[gaps] = rgb.reshape(-1, 3)[index[gaps]]
    return rgb.astype("f4"), result


def shared_patch(target, reference, expected, region, views, aligned, config, painter, estimator):
    """Warp the two registered views and inpaint only the unsupported hill join."""
    (left, a), (right, b) = [warp(v, z, target, expected) for v, z in zip(views, aligned, strict=True)]
    overlap = region & (a > .2) & (b > .2)
    discrepancy = np.abs(a - b)
    consistent = overlap & (discrepancy <= np.maximum(.24, .05*expected))
    color_difference = np.abs(left - right).mean(axis=-1)
    accepted = consistent & (color_difference <= 48)
    if accepted.sum() < 100:
        raise ValueError(f"Too little compatible regenerated terrain: {accepted.sum()} target pixels")
    fused_z = np.where(accepted, (a + b) * .5, reference.depth)
    fused_rgb = np.where(accepted[..., None], np.rint((left + right) * .5), reference.rgb).astype("u1")
    upper = np.arange(target.height)[:, None] < .50 * target.height
    edit = region & upper & ~accepted
    repaired = np.zeros_like(edit)
    repair_audit = None
    if edit.sum() >= 100:
        print(f"Filling {edit.sum():,} remaining hillside pixels in the shared view", flush=True)
        calibrated = (stable(reference) | accepted) & ~edit
        guide, distance = reflect_boundary(fused_rgb, calibrated, edit)
        proposal = sample(painter, config, config["residual_seed"], repair=(guide, edit),
                          strength=config["residual_strength"])
        raw, _ = estimator.estimate(proposal)
        measurements = replace(reference, depth=fused_z, supported=calibrated,
                               alpha=np.where(calibrated, 1., 0.).astype("f4"))
        try:
            proposed, repair_audit = ray_depth(raw, measurements, nearest(edit)[0], max_global_error=.40)
        except ValueError as error:
            repair_audit = {"rejection": str(error)}
        else:
            if repair_audit["heldout_median_absrel"]["ray"] < .105:
                repaired = edit & (abs(proposed - expected) <= np.maximum(.34, .16 * expected))
                fused_rgb[repaired] = proposal[repaired]
    return fused_rgb, fused_z, accepted, accepted | repaired, {
        "seam_pixels": int(region.sum()), "two_generated_views": int(overlap.sum()),
        "common_depth_px": int(consistent.sum()), "paired_fusion_pixels": int(accepted.sum()),
        "residual_hillside_mask_px": int(edit.sum()),
        "accepted_residual_hillside_pixels": int(repaired.sum()), "residual_depth_audit": repair_audit,
        "median_two_view_depth_gap_m": float(np.median(discrepancy[accepted])),
    }


def apply_patch(world, target, reference, expected, region, fused_rgb, fused_z, paired, accepted):
    """Move and recolor visible existing surface splats with one shared patch."""
    opacity = smoothstep(nearest(~region)[0] / 6)
    # A gentle blend toward the more reliable local boundary on the seam
    # avoids baking viewpoint-dependent illumination into a new hard edge.
    color_delta = ((fused_rgb.astype("f4") - reference.rgb) / 255).clip(-.23, .23)
    calibrated = accepted & reference.supported
    smooth_rgb, _ = neighbors(calibrated, calibrated, reference.depth, reference.depth, color_delta, radius=8.)
    color_delta[calibrated] = .32 * color_delta[calibrated] + .68 * smooth_rgb
    cap = np.minimum(.27, .032 * expected)
    depth_delta = np.clip(fused_z - reference.depth, -cap, cap)
    supported = paired & reference.supported
    smooth_z, _ = neighbors(supported, supported, reference.depth, reference.depth, depth_delta, radius=8.)
    # A single residual inpaint contributes only surface color. Geometric
    # corrections require matching depth in both generated cameras.
    depth_delta[:] = 0
    depth_delta[supported] = smooth_z
    primary, backdrop = world
    uv, z = target.project(primary.means)
    xy, inside = pixels_at(uv, target)
    x, y = xy.T
    before = reference.depth[y, x]
    use = (inside & (z > .15) & reference.supported[y, x] & accepted[y, x]
           & (np.abs(z - before) <= np.maximum(.22, .036*before))
           & (primary.sources < 200))
    weight = .89 * opacity[y[use], x[use]]
    motion = .78 * opacity[y, x] * depth_delta[y, x]
    move = use & (np.abs(motion) > .001)
    ratio = 1 + motion[move] / z[move]
    origin = optical_center(target)
    means, covars, rgb = primary.means.copy(), primary.covars.copy(), primary.rgb.copy()
    means[move] = origin + ratio[:, None] * (means[move] - origin)
    covars[move] *= ratio[:, None, None] ** 2
    rgb[use] = np.clip(rgb[use] + weight[:, None] * color_delta[y[use], x[use]], 0, 1)
    return (replace(primary, means=means, covars=covars, rgb=rgb), backdrop), {
        "recolored_splats": int(use.sum()), "moved_splats": int(move.sum()),
        "median_abs_movement_m": float(np.median(np.abs(motion[move]))) if move.any() else 0.,
    }


def sheet(panels, path, *, cell=(340, 192), columns=3):
    width, height = cell
    gutter, header = 5, 33
    rows = (len(panels) + columns - 1) // columns
    image = Image.new("RGB", (columns * (width + gutter), rows * (height + header + gutter)), "#24312b")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for i, (label, pixels) in enumerate(panels):
        x = (i % columns) * (width + gutter)
        y = (i // columns) * (height + header + gutter)
        draw.text((x + 7, y + 6), label, "white", font=font)
        image.paste(Image.fromarray(pixels).resize(cell, Image.Resampling.LANCZOS), (x, y + header))
    image.save(path, quality=95, subsampling=0)


def mask_overlay(rgb, mask):
    return np.where(mask[..., None], np.rint(.50 * rgb + .50 * np.array([253, 142, 51])), rgb).astype("u1")


def depth_colors(depth, low, high):
    value = np.log(np.maximum(depth, low) / low) / np.log(high / low)
    colors = cv2.applyColorMap(np.rint(value.clip(0, 1)*255).astype("u1"), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)


def comparison(renderer, before, after, anchor, subjects, route, config, output):
    panels, rows = [], []
    for frame in config["comparison_frames"]:
        camera = camera_at(*route[frame][1:], size=tuple(config["frame_px"]))
        old, new = [observe(renderer, *world, camera)[0] for world in (before, after)]
        _, _, edge, core, protected = join_region(renderer, anchor, subjects, camera, old, config)
        supported = old.supported & new.supported & ~protected
        a_dist, a = nearest(supported & core)
        b_dist, b = nearest(supported & ~core)
        shared = edge & (a_dist <= 6) & (b_dist <= 10)
        a, b = a[shared], b[shared]
        row = {"frame": frame, "pose": route[frame][1:], "fixed_pairs": len(a)}
        for name, observation in (("Before", old), ("After", new)):
            rgb = observation.rgb.reshape(-1, 3).astype("f4")
            z = observation.depth.ravel()
            row[name.lower()] = ({
                "rim_rgb_jump": float(np.abs(rgb[a] - rgb[b]).mean()),
                "rim_relative_depth_jump": float(np.median(np.abs(z[a] - z[b]) / np.minimum(z[a], z[b]))),
            } if len(a) else None)
            panels.append((f"{name}  |  frame {frame:03d}", observation.rgb))
        rows.append(row)
    # Each column shows an inspection camera, with before and after stacked.
    sheet(panels[::2] + panels[1::2], output / "comparison.jpg", columns=len(rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "base", "route", "subject-config", "anchor-image", "sdxl", "depth", "output", "world"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    if checksum(args.base) != config["base_sha256"]:
        raise ValueError("Use the archived b49433e pasture as the baseline.")
    args.output.mkdir(parents=True, exist_ok=True)
    route, fps = paths(args.route)
    settings = json.loads(args.subject_config.read_text())
    world = layers(args.base)
    device = torch.cuda.get_device_name(0)
    print(f"Running shared-depth reconstruction on {device}", flush=True)
    torch.set_num_threads(4)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    with meter:
        with meter.measure("paired_background_rgbd"):
            primary, backdrop = world
            anchor = primary.take(primary.sources == settings["anchor_source"])
            _, parts, _, _ = anchor_subjects(primary, renderer, settings, args.anchor_image, args.output)
            subjects = parts[0].append(parts[1])
            target = panorama_camera(route[0][1:], config)
            reference, _ = observe(renderer, *world, target)
            region, expected, _, _, foreground = join_region(renderer, anchor, subjects, target, reference, config)
            print(f"Pasture seam mask: {region.sum():,} target pixels", flush=True)
            if region.sum() < 250:
                raise ValueError("The rollback world has no eligible hillside join.")
            seam = lift_mask(target, expected, region)
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
            estimator = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            depth_info = estimator.info
            views = []
            for spec in config["captures"]:
                print(f"Acquiring {spec['id']} with overlapping background context", flush=True)
                camera = panorama_camera(spec["pose"], config)
                views.append(capture(renderer, world, anchor, subjects, camera, seam, config,
                                     painter, estimator, spec["seed"]))
            aligned, audit = register(target, reference, region, foreground, views, config)
            print(json.dumps(audit, indent=2), flush=True)
            rgb, depth, paired, accepted, bridge = shared_patch(
                target, reference, expected, region, views, aligned, config, painter, estimator
            )
            del estimator, painter, pipe
            torch.cuda.empty_cache()
            after, update = apply_patch(world, target, reference, expected, region, rgb, depth, paired, accepted)
            update |= bridge
            print(json.dumps(update, indent=2), flush=True)
            panels = [(spec["id"] + " SDXL", view.rgb) for spec, view in zip(config["captures"], views, strict=True)]
            panels.append(("Shared fusion mask", mask_overlay(reference.rgb, accepted)))
            panels += [(spec["id"] + " registered depth", depth_colors(z, *config["depth_range_m"]))
                       for spec, z in zip(config["captures"], aligned, strict=True)]
            panels.append(("Shared 3D patch", observe(renderer, *after, target)[0].rgb))
            sheet(panels, args.output / "workflow.jpg")
            save_layers(args.world, *after)
        with meter.measure("matched_cuda_route"):
            checks = comparison(renderer, world, after, anchor, subjects, route, config, args.output)
            frames = video(renderer, world, after, route, fps, tuple(config["frame_px"]), args.output / "tour.mp4")
    write_record(args.output / "report.json", {
        "baseline_commit": "b49433e", "device": device, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gsplat": renderer.version, "diffusers": version("diffusers"), "depth_model": depth_info,
        "base_sha256": checksum(args.base), "world_sha256": checksum(args.world), "route_sha256": checksum(args.route),
        "input_sha256": checksum(args.input), "method_sha256": checksum(Path(__file__)),
        "subject_config_sha256": checksum(args.subject_config), "anchor_image_sha256": checksum(args.anchor_image),
        "captured": [spec | {"masked_px": int(v.edit.sum())} for spec, v in zip(config["captures"], views, strict=True)],
        "gaussians": sum(map(len, world)), "frame_px": config["frame_px"], "fps": fps,
        "registration": audit, "fusion": update, "seam_checks": checks, "frames": frames, "memory": meter.report(),
        "means": {key: float(np.mean([row[key] for row in frames])) for key in ("alpha_before", "alpha_after",
                                                                                "low_before", "low_after")},
    })


if __name__ == "__main__":
    main()

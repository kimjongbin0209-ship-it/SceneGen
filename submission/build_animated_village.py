"""Generate overlapping SDXL views and fuse a color-consistent 3D Gaussian village on CUDA."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import expand, guard_patch, observe, shrink, video
from meadow_color_match import harmonize, recolor, to_lab, to_rgb, visible_pixels
from meadow_shared_depth import (
    UPSTREAM, View, at, depth_colors, fit_affines, lift_mask, lucid_ray_residual,
    mask_overlay, measure_alignment, panorama_camera, rays_at, sheet, smoothstep, stable,
)
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import interior, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.meadow_world import surface
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection, SKY
from reconstruction.town_viewer import encode_world, write_viewer
from village import load_pipeline, sample
from village_refine import nearest, outline, ray_depth
from village_route import camera_path, hole_mask, reflect_boundary, save_layers


def painting_settings(config, stage):
    negative = config["seam_negative"] if stage == "seam" else config["negative_prompt"]
    return {
        "size_px": config["panorama_px"],
        "steps": config[stage + "_steps"], "guidance": config[stage + "_guidance"],
        "repair_prompt": config[stage + "_prompt"], "repair_prompt_2": config[stage + "_prompt_2"],
        "negative_prompt": negative,
        "negative_prompt_2": config["seam_negative"] if stage == "seam" else config["negative_prompt_2"],
    }


def capture(renderer, anchor, camera, config, spec, painter, estimator):
    reference, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    keep = shrink(reference.alpha >= .86, config["overlap_px"])
    if keep.mean() < .30:
        raise ValueError("The expansion camera has too little overlapping anchor context.")
    guide, distance = reflect_boundary(reference.rgb, keep, ~keep)
    soft = cv2.GaussianBlur(guide, (0, 0), 10.).astype("f4")
    weight = .68 * smoothstep((distance-28.) / 73.)
    guide = np.rint(guide + weight[..., None] * (soft - guide)).astype("u1")
    rgb = sample(painter, painting_settings(config, "outpaint"), spec["seed"],
                 repair=(guide, ~keep), strength=config["outpaint_strength"])
    raw, _ = estimator.estimate(rgb)
    return View(camera, reference, keep & stable(reference), ~keep, rgb, raw)


def register_pair(target, reference, views):
    """Fit both depth maps to a common cloud and compensate the camera-ray residual."""
    yy, xx = np.indices(reference.depth.shape)
    candidates = (stable(reference) & (reference.depth > .35) & (xx % 5 == 0) & (yy % 5 == 0))
    points = lift_mask(target, reference.depth, candidates)
    valid = np.ones(len(points), bool)
    pixel_coords, expected = [], []
    for view in views:
        uv, xy, visible = visible_pixels(view.camera, view.reference, points, relative=.038)
        x, y = xy.T
        valid &= visible & view.reliable[y, x] & interior(view.raw)[y, x]
        pixel_coords.append(uv)
        expected.append(view.camera.project(points)[1])
    points = points[valid]
    coordinates = [uv[valid] for uv in pixel_coords]
    z = np.column_stack(expected)[valid]
    raw = np.column_stack([at(v.raw, uv) for v, uv in zip(views, coordinates, strict=True)])
    rays = np.stack([rays_at(v.camera, uv) for v, uv in zip(views, coordinates, strict=True)], axis=1)
    centers = np.stack([optical_center(v.camera) for v in views])
    tiles = (xx[candidates][valid] // 21 + 2 * (yy[candidates][valid] // 21)) % 5
    train, test = tiles >= 2, tiles == 0
    if min(train.sum(), test.sum()) < 100:
        raise ValueError("The side captures have too few common depth landmarks.")
    scale = fit_affines(raw[train], z[train], rays[train], centers, joint=True)
    predicted = raw * scale[:, 0] + scale[:, 1]
    depths = []
    for i, view in enumerate(views):
        global_z = (view.raw * scale[i, 0] + scale[i, 1]).astype("f4")
        fit = train & (predicted[:, i] > .15)
        depth_guide = np.where(view.reliable, view.reference.depth, global_z)
        delta = lucid_ray_residual(view.camera, coordinates[i][fit], predicted[fit, i], points[fit],
                                   global_z > .15, depth_guide)
        depths.append((global_z + delta).clip(.38, 108.))
    after = np.column_stack([at(z, uv[test]) for z, uv in zip(depths, coordinates, strict=True)])
    report = {
        "fit": int(train.sum()), "heldout": int(test.sum()), "scale_shift": scale.tolist(), "source": UPSTREAM,
        "raw": measure_alignment(raw[test], z[test], rays[test], centers),
        "joint": measure_alignment(predicted[test], z[test], rays[test], centers),
        "ray_corrected": measure_alignment(after, z[test], rays[test], centers),
    }
    print(f"Left/right 3D gap: {report['raw']['median_world_gap_m']:.3f} -> "
          f"{report['ray_corrected']['median_world_gap_m']:.3f} m", flush=True)
    return depths, report


def project_draft(renderer, view, corrected, target, source):
    depth = np.where(view.reliable, view.reference.depth, corrected).astype("f4")
    valid = np.isfinite(depth) & (depth > .2)
    cloud = surface(view.camera, view.rgb, depth, valid, source)
    rendered, _ = observe(renderer, cloud, cloud.take(slice(0, 0)), target)
    edited = surface(view.camera, view.rgb, depth, valid & view.edit, source)
    patch, _ = observe(renderer, edited, edited.take(slice(0, 0)), target)
    new = (patch.alpha >= .72) & (abs(patch.depth - rendered.depth) <= np.maximum(.25, .06 * rendered.depth))
    return rendered, new


def merge_registered(reference, projected, config):
    """Choose one surface per ray and match color in the co-visible overlap."""
    core, edge = outline(reference)
    (a, made_a), (b, made_b) = projected
    shared = (a.supported & b.supported
              & (abs(a.depth - b.depth) <= np.maximum(.37, .083*np.minimum(a.depth, b.depth))))
    # The nearest depth is used for matching statistics only when both
    # reprojected views place the pixel on the same surface.
    metric_z = np.where(shared, .5 * (a.depth + b.depth), reference.depth)
    shell = expand(edge, 43)
    color, agrees, audit = harmonize(
        [(to_lab(v.rgb), shared & v.supported, m) for v, m in projected], metric_z, shell
    )
    left = np.where(agrees[..., None], to_rgb(color[2]), a.rgb)
    right = np.where(agrees[..., None], to_rgb(color[3]), b.rgb)
    xx = np.arange(a.rgb.shape[1])[None, :]
    preference = smoothstep((xx - .34*a.rgb.shape[1]) / (.32*a.rgb.shape[1]))
    use_right = b.supported & (~a.supported | (preference >= .5))
    rgb = np.where(use_right[..., None], right, left).astype("f4")
    depth = np.where(use_right, b.depth, a.depth).astype("f4")
    rgb[shared] = (.5 * left[shared] + .5 * right[shared])
    depth[shared] = 2 / (1/a.depth[shared] + 1/b.depth[shared])
    observed = reference.supported
    donor = a.supported | b.supported
    inner, _ = nearest(~core)
    keep = core & observed & (inner >= .65 * config["overlap_px"])
    weight = np.where(observed & donor, smoothstep(inner / (.65 * config["overlap_px"])), observed)
    obstructed = abs(depth-reference.depth) > np.maximum(.28, .11*reference.depth)
    weight[observed & obstructed] = 1
    rgb = np.rint(weight[..., None] * reference.rgb + (1-weight[..., None]) * rgb).astype("u1")
    depth = 1 / (weight/np.maximum(reference.depth, .2) + (1-weight)/np.maximum(depth, .2))
    return rgb, depth.astype("f4"), observed | donor, keep, edge, audit


def extend_holes(rgb, depth, supported, keep, spec, painter, estimator):
    holes = ~supported
    if not holes.any():
        return rgb, depth, supported, {"outpaint_pixels": 0}
    edit = expand(holes, 7) & ~keep
    context = supported & ~edit
    guide, _ = reflect_boundary(rgb, context, edit)
    proposal = sample(painter, painting_settings(spec, "outpaint"), spec["extension_seed"],
                      repair=(guide, edit), strength=spec["outpaint_strength"])
    raw, _ = estimator.estimate(proposal)
    view = Projection(rgb, depth, np.where(context, 1., 0.).astype("f4"), context)
    fitted, audit = ray_depth(raw, view, nearest(holes)[0], max_global_error=.55)
    depth[holes] = fitted[holes].clip(.38, 108.)
    rgb[holes] = proposal[holes]
    return rgb, depth, supported | holes, {"outpaint_pixels": int(holes.sum()), "alignment": audit}


def make_world(anchor, camera, rgb, depth, supported, keep):
    uv, z = camera.project(anchor.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    original = anchor.take(inside & (z > .15) & keep[y, x])
    additions = surface(camera, rgb, depth, supported & ~keep, 31)
    return original.append(additions), len(original)


def complete_turns(renderer, cloud, empty, spec, painter, estimator):
    """Extend the photographed surfaces only where the replay exposes a gap."""
    keyframes = [row for row in spec["route"] if "id" in row]
    cameras = {row["id"]: camera_at(*row["pose"], size=tuple(spec["size_px"])) for row in keyframes}
    trusted = [(cam, observe(renderer, cloud, empty, cam)[0]) for cam in cameras.values()]
    patches = empty
    rows = []
    settings = painting_settings(spec, "outpaint") | {"size_px": spec["size_px"]}
    for label, seed in spec["turn_seeds"].items():
        cam = cameras[label]
        prior, _ = observe(renderer, cloud, patches, cam)
        holes = hole_mask(prior.alpha)
        row = {"pose": label, "seed": seed, "gap_pixels": int(holes.sum()), "added_gaussians": 0}
        if holes.sum() < 180:
            rows.append(row)
            continue

        print(f"Inpainting {holes.sum():,} disocclusion pixels at {label}", flush=True)
        edit = expand(holes, 12)
        keep = prior.supported & ~edit
        guide, distance = reflect_boundary(prior.rgb, keep, edit)
        far = smoothstep((distance - 29) / 78)
        palette = cv2.GaussianBlur(guide, (0, 0), 9.).astype("f4")
        guide = np.rint(guide + .62 * far[..., None] * (palette - guide)).astype("u1")
        color = sample(painter, settings, seed, repair=(guide, edit), strength=spec["outpaint_strength"])
        raw, _ = estimator.estimate(color)
        reference = replace(prior, alpha=np.where(keep, prior.alpha, 0.), supported=keep)
        try:
            aligned, audit = ray_depth(raw, reference, nearest(holes)[0], max_global_error=.43)
        except ValueError as error:
            rows.append(row | {"rejection": str(error)})
            continue
        row["alignment"] = audit
        if audit["heldout_median_absrel"]["ray"] > .12:
            rows.append(row | {"rejection": "Held-out depth residual above 12 percent"})
            continue
        patch = surface(cam, color, aligned, holes & (aligned > .22), 230)
        patch = guard_patch(patch, trusted, patches, True)
        candidate = patches.append(patch)
        observed, _ = observe(renderer, cloud, candidate, cam)
        gain = float(observed.supported.mean() - prior.supported.mean())
        if gain > 0:
            patches = candidate
            row |= {"added_gaussians": len(patch), "support_gain": gain}
        rows.append(row)
    return patches, rows


def rim_color(before, after, edge, keep):
    outside = before.supported & ~keep
    inside = before.supported & keep
    d0, i0 = nearest(inside)
    d1, i1 = nearest(outside)
    border = edge & (d0 <= 6) & (d1 <= 6)
    a, b = i0[border], i1[border]
    if not len(a):
        return {"sampled_pairs": 0}
    return {"sampled_pairs": len(a)} | {
        phase: float(np.abs(image.reshape(-1, 3)[a].astype("f4") - image.reshape(-1, 3)[b]).mean())
        for phase, image in (("before", before.rgb), ("after", after.rgb))
    }


def export_viewer(spec, route, checkpoint, output):
    size = tuple(spec["frame_px"])
    cam = camera_at(*route[0][1:], size=size)
    points = np.asarray(route)[:, 1:3]
    labels = {"front": "정면", "left": "왼쪽", "forward": "앞으로", "right": "오른쪽", "back": "뒤로"}
    inspections = [row for row in spec["route"] if "id" in row]
    bounds = np.r_[points.min(axis=0) - [.45, .33], points.max(axis=0) + [.45, .33]].tolist()
    with np.load(checkpoint, allow_pickle=False) as data:
        item = encode_world(checkpoint) | {"backgroundStart": int(data["background_start"])}
    write_viewer({
        "title": spec["title_ko"], "initialScene": "village", "initialStation": "정면",
        "scenes": {"village": item}, "sceneLabels": {"village": spec["title_ko"]},
        "stations": [(labels[row["id"]], row["pose"]) for row in inspections],
        "stationLinks": True, "path": route,
        "inspection_seconds": [row["time"] for row in inspections],
        "inspectionLabels": [labels[row["id"]] for row in inspections],
        "size": size, "focal": cam.focal, "center": cam.intrinsic[:2, 2].tolist(), "walkSpeed": .48,
        "ground_bounds_m": bounds, "sidewalks_m": [bounds], "buildings": [], "mapTriangles": [],
        "eyeY": float(optical_center(cam)[1]), "mapFar": 160, "farPlane": 160, "background": list(SKY),
    }, output / "viewer.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "sdxl", "depth", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.cuda.get_device_name(0)
    print(f"{spec['title']}: running on {device}", flush=True)
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    panel_config = {"reference_size_px": spec["size_px"], "size_px": spec["panorama_px"]}
    target = panorama_camera((0, 0, 0), panel_config)
    anchor_cam = camera_at(0, 0, 0, size=tuple(spec["size_px"]))
    with meter:
        with meter.measure("sdxl_and_joint_rgbd"):
            pipe = load_pipeline(args.sdxl, "cuda")
            anchor_rgb = sample(pipe, spec, spec["seed"])
            Image.fromarray(anchor_rgb).save(args.output / "anchor.png")
            painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
            estimator = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            anchor_z, _ = estimator.estimate(anchor_rgb)
            anchor_z = np.clip(anchor_z, .38, 106.)
            anchor = surface(anchor_cam, anchor_rgb, anchor_z, np.isfinite(anchor_z), 1)
            empty = anchor.take(slice(0, 0))
            reference, _ = observe(renderer, anchor, empty, target)
            drafts = []
            for view in spec["captures"]:
                print(f"SDXL overlapping outpaint from {view['id']}", flush=True)
                cam = panorama_camera(view["pose"], panel_config)
                drafts.append(capture(renderer, anchor, cam, spec, view, painter, estimator))
            depths, registration = register_pair(target, reference, drafts)
            projected = [project_draft(renderer, view, z, target, i + 11)
                         for i, (view, z) in enumerate(zip(drafts, depths, strict=True))]
            rgb, z, support, keep, edge, color = merge_registered(reference, projected, spec)
            print(f"Shared overlap: {color['overlap_pixels']:,} pixels; remaining view gaps: {(~support).sum():,}",
                  flush=True)
            rgb, z, support, extension = extend_holes(rgb, z, support, keep, spec, painter, estimator)
            cloud, retained = make_world(anchor, target, rgb, z, support, keep)
            backing, turn_records = complete_turns(renderer, cloud, empty, spec, painter, estimator)
            geometry, _ = observe(renderer, cloud, backing, target)
            # The installed geometry is fixed before the final RGB-only pass.
            # Also cover the meeting line of the two side views outside the original footprint.
            ix = np.arange(target.width)[None, :]
            donor_join = ((abs(ix - target.intrinsic[0, 2]) <= spec["seam_width_px"])
                          & ~expand(outline(reference)[0], 9))
            seam = (expand(edge, spec["seam_width_px"]) | donor_join) & geometry.supported
            guide = np.where(seam[..., None], rgb, geometry.rgb)
            seam_candidates = []
            for strength in spec["seam_strengths"]:
                painted = sample(painter, painting_settings(spec, "seam"), spec["seam_seed"],
                                 repair=(guide, seam), strength=strength)
                candidate = recolor((cloud, backing), target, geometry, seam, painted, [.82, .82])
                preview, _ = observe(renderer, *candidate, target)
                score = rim_color(geometry, preview, edge, outline(reference)[0])
                seam_candidates.append((score | {"strength": strength}, candidate, preview))
            join, world, refined = min(seam_candidates, key=lambda trial: trial[0].get("after", np.inf))
            if not np.array_equal(geometry.depth, refined.depth) or not np.array_equal(geometry.alpha, refined.alpha):
                raise RuntimeError("The final repaint modified render geometry.")
            changed = int(np.any(cloud.rgb != world[0].rgb, axis=1).sum())
            if not changed:
                raise RuntimeError("No scene splats were eligible for seam repaint.")
            checkpoint = args.output / "world.npz"
            save_layers(checkpoint, *world)
            depth_info = estimator.info
            del pipe, painter, estimator
            torch.cuda.empty_cache()
            sheet([
                ("Prompt to SDXL anchor", anchor_rgb),
                ("DA2 anchor depth", depth_colors(anchor_z, *spec["depth_range_m"])),
                ("Aligned left outpaint", projected[0][0].rgb),
                ("Aligned right outpaint", projected[1][0].rgb),
                ("Color-matched seam mask", mask_overlay(geometry.rgb, seam)),
                ("Fixed-geometry 3DGS", refined.rgb),
            ], args.output / "workflow.jpg", cell=(396, 223))
            center, _ = observe(renderer, *world, camera_at(0, 0, 0, size=tuple(spec["frame_px"])))
            Image.fromarray(center.rgb).save(args.output / "hero.jpg", quality=95, subsampling=0)
        with meter.measure("cuda_camera_route"):
            route = camera_path(spec["route"], spec["fps"])
            frames = video(renderer, (anchor, empty), world, route, spec["fps"], tuple(spec["frame_px"]),
                           args.output / "tour.mp4")
            panels = []
            for row in spec["route"]:
                if "id" in row:
                    cam = camera_at(*row["pose"], size=tuple(spec["frame_px"]))
                    view, _ = observe(renderer, *world, cam)
                    panels.append((row["id"].title(), view.rgb))
            sheet(panels, args.output / "views.jpg", columns=len(panels))
    write_record(args.output / "report.json", {
        "scene": spec["id"], "title": spec["title"], "device": device, "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "diffusers": version("diffusers"), "gsplat": renderer.version,
        "input_sha256": checksum(args.input), "method_sha256": checksum(Path(__file__)),
        "anchor_sha256": checksum(args.output / "anchor.png"), "world_sha256": checksum(checkpoint),
        "depth_model": depth_info, "seed": spec["seed"], "paired_depth": registration, "paired_color": color,
        "extension": extension, "turn_completion": turn_records,
        "repaint": {"mask_px": int(seam.sum()), "recolored_gaussians": changed, "rim": join,
                    "candidates": [trial[0] for trial in seam_candidates]},
        "gaussians": sum(map(len, world)), "background_gaussians": len(backing), "anchor_gaussians": len(anchor), "retained_anchor_gaussians": retained,
        "frame_px": spec["frame_px"], "fps": spec["fps"], "path_t_x_z_yaw": route, "frames": frames,
        "means": {key: float(np.mean([f[key] for f in frames])) for key in ("alpha_before", "alpha_after",
                                                                           "low_before", "low_after")},
        "memory": meter.report(),
    })
    export_viewer(spec, route, checkpoint, args.output)
    print(f"{spec['id']}: {sum(map(len, world)):,} splats; {len(frames)} tour frames", flush=True)


if __name__ == "__main__":
    main()

"""Match overlapping SDXL colors and repaint a hillside seam on frozen Gaussians."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import anchor_subjects, expand, observe, paths, video
from meadow_shared_depth import (
    at, join_region, lift_mask, mask_overlay, panorama_camera, sheet, smoothstep, stable, terrain_mask,
)
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, nearest, neighbors
from village_route import reflect_boundary


def visible_pixels(camera, reference, points, *, relative=.032, absolute=.22):
    uv, z = camera.project(points)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    agreement = abs(z - reference.depth[y, x]) <= np.maximum(absolute, relative*z)
    valid = inside & (z > .15) & stable(reference)[y, x] & agreement
    return uv, xy, valid


def donor_rgb(renderer, world, anchor, subjects, camera, points, settings, painter, seed):
    """Replay the previous SDXL acquisition with its original masks and seed."""
    reference, _ = observe(renderer, *world, camera)
    local, _, _, _, protected = join_region(renderer, anchor, subjects, camera, reference, settings)
    uv, z = camera.project(points)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    same = inside & (z > .15) & (abs(z - reference.depth[y, x]) <= np.maximum(.44, .09*z))
    projected = np.zeros_like(local)
    projected[y[same], x[same]] = True
    edit = (expand(projected, 5) | local) & ~protected & expand(terrain_mask(reference.rgb), 5)
    if edit.sum() < 160:
        raise ValueError("The source views have too little terrain to replay.")
    guide, _ = reflect_boundary(reference.rgb, stable(reference) & ~protected & ~edit, edit)
    return sample(painter, settings, seed, repair=(guide, edit), strength=settings["strength"]), edit


def to_lab(rgb):
    return cv2.cvtColor(rgb.astype("f4") / 255., cv2.COLOR_RGB2LAB)


def to_rgb(lab):
    rgb = cv2.cvtColor(lab.astype("f4"), cv2.COLOR_LAB2RGB)
    return np.rint(255 * rgb.clip(0, 1)).astype("u1")


def reproject_color(view, donor, rgb, generated, points, query):
    uv, xy, valid = visible_pixels(donor, view, points)
    x, y = xy.T
    samples = np.stack([at(channel, uv[valid]) for channel in to_lab(rgb).transpose(2, 0, 1)], axis=-1)
    warped = np.zeros((*query.shape, 3), "f4")
    visible = np.zeros_like(query)
    changed = np.zeros_like(query)
    visible[query] = valid
    changed[query] = valid & generated[y, x]
    warped[visible] = samples
    return warped, visible, changed


def fit_exposure(samples, goal):
    """Robust luminance gain and offset with a bounded chroma shift."""
    luminance = samples[:, 0]
    center = float(np.median(luminance))
    basis = np.column_stack((luminance - center, np.ones(len(luminance))))
    weights = np.ones(len(luminance))
    for _ in range(6):
        gain, mean = np.linalg.lstsq(basis * weights[:, None], goal[:, 0] * weights, rcond=None)[0]
        gain = np.clip(gain, .78, 1.25)
        offset = np.clip(mean - gain*center, -13., 13.)
        error = np.abs(luminance * gain + offset - goal[:, 0])
        weights = np.sqrt(np.minimum(1, 5.5 / np.maximum(error, .01)))
    chroma = np.median(goal[:, 1:] - samples[:, 1:], axis=0).clip(-8, 8)
    return float(gain), float(offset), chroma.tolist()


def color_error(a, b):
    delta = np.abs(a - b)
    de = np.linalg.norm(delta, axis=-1)
    return {"mean_abs_lstar": float(delta[..., 0].mean()), "mean_delta_e76": float(de.mean()),
            "p90_delta_e76": float(np.quantile(de, .90))}


def harmonize(warps, depth, region):
    """Estimate both color maps from co-visible pixels of the fixed 3D surface."""
    (left, seen_l, made_l), (right, seen_r, made_r) = warps
    shared = seen_l & seen_r & expand(region, 11) & (made_l | made_r)
    yy, xx = np.indices(shared.shape)
    lattice = (xx % 2 == 0) & (yy % 2 == 0)
    tiles = (xx // 18 + 2*(yy // 18)) % 5
    fit = shared & lattice & (tiles >= 2)
    held = shared & lattice & (tiles == 0)
    if min(fit.sum(), held.sum()) < 38:
        raise ValueError(f"Too few shared samples for exposure fitting: {fit.sum()} train, {held.sum()} audit")
    middle = .5 * (left[fit] + right[fit])
    coefficients = [fit_exposure(image[fit], middle) for image in (left, right)]
    warped = []
    for image, (gain, offset, chroma) in zip((left, right), coefficients, strict=True):
        color = image.copy()
        color[..., 0] = np.clip(gain*color[..., 0] + offset, 0, 100)
        color[..., 1:] += chroma
        warped.append(color)
    a, b = warped
    global_error = color_error(a[held], b[held])
    # Compensate spatially varying tint in the overlap with nearby samples
    # from the same depth layer. The held-out tiles never enter this field.
    drift = ((b - a) * .5).clip([-8., -4., -4.], [8., 4., 4.])
    residual, trust = neighbors(fit, shared, depth, depth, drift, radius=34.)
    a[shared] += trust[:, None] * residual
    b[shared] -= trust[:, None] * residual
    after_error = color_error(a[held], b[held])
    compatible = shared & (np.linalg.norm(a - b, axis=-1) < 22)
    return (left, right, a, b), compatible, {
        "overlap_pixels": int(shared.sum()), "both_generated_pixels": int((shared & made_l & made_r).sum()),
        "fit_samples": int(fit.sum()), "heldout_samples": int(held.sum()), "coefficients": coefficients,
        "heldout_before": color_error(left[held], right[held]), "heldout_global": global_error,
        "heldout_harmonized": after_error, "compatible_pixels": int(compatible.sum()),
    }


def make_guide(reference, colors, compatible, patch):
    matched = to_rgb(.5 * (colors[2] + colors[3]))
    mix = np.where(compatible & patch, .82, np.where(compatible, .20, 0.)).astype("f4")
    correction = (matched.astype("f4") - reference.rgb).clip(-39, 39)
    return np.rint(reference.rgb + mix[..., None] * correction).clip(0, 255).astype("u1")


def recolor(world, camera, reference, mask, painted, weight):
    """Apply the shared RGB correction only to visible surface splats."""
    delta = ((painted.astype("f4") - reference.rgb) / 255.).clip(-.20, .20)
    smoothed, _ = neighbors(mask, mask, reference.depth, reference.depth, delta, radius=7.)
    delta[mask] = .72 * delta[mask] + .28 * smoothed
    feather = smoothstep(nearest(~mask)[0] / 7)
    primary, background = world
    uv, z = camera.project(primary.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    visible_z = reference.depth[y, x]
    edit = (inside & (z > .15) & mask[y, x] & (primary.sources < 200)
            & (abs(z - visible_z) <= np.maximum(.22, .034 * visible_z)))
    gain = np.where(x[edit] < camera.intrinsic[0, 2], weight[0], weight[1])
    strength = (gain * feather[y[edit], x[edit]])[:, None]
    color = primary.rgb.copy()
    color[edit] = np.clip(color[edit] + strength * delta[y[edit], x[edit]], 0, 1)
    return replace(primary, rgb=color), background


def inspection_cases(renderer, before, anchor, subjects, route, spec, region, points):
    cases = []
    for frame in spec["comparison_frames"]:
        camera = camera_at(*route[frame][1:], size=tuple(spec["frame_px"]))
        reference, _ = observe(renderer, *before, camera)
        _, _, edge, core, protected = join_region(renderer, anchor, subjects, camera, reference, region)
        _, xy, valid = visible_pixels(camera, reference, points, relative=.046, absolute=.31)
        x, y = xy[valid].T
        patch = np.zeros_like(edge)
        patch[y, x] = True
        supported = reference.supported & ~protected
        near, inn = nearest(supported & core)
        far, out = nearest(supported & ~core)
        shared = edge & expand(patch, 7) & (near <= 5) & (far <= 7)
        cases.append((frame, camera, reference, inn[shared], out[shared]))
    return cases


def compare(renderer, scene, cases):
    captures = []
    for frame, camera, before, a, b in cases:
        after, _ = observe(renderer, *scene, camera)
        if not np.array_equal(before.depth, after.depth) or not np.array_equal(before.alpha, after.alpha):
            raise ValueError(f"The color pass altered depth or support at frame {frame}.")
        row = {"frame": frame, "pairs": len(a)}
        for name, view in (("before", before), ("after", after)):
            color = view.rgb.reshape(-1, 3).astype("f4")
            row[name] = float(np.abs(color[a] - color[b]).mean()) if len(a) else None
        captures.append((row, after.rgb))
    eligible = [row for row, _ in captures if row["pairs"]]
    if not eligible:
        raise ValueError("The selected camera route has no visible hill seam.")
    return captures, {name: float(np.mean([row[name] for row in eligible])) for name in ("before", "after")}


def save_rgb_only(source, output, scene):
    """Copy all geometry and metadata arrays verbatim and replace only RGB."""
    with np.load(source, allow_pickle=False) as frozen:
        arrays = dict(frozen)
    color = np.concatenate([layer.rgb for layer in scene])
    changed = int(np.any(color != arrays["rgb"], axis=1).sum())
    if not changed:
        raise ValueError("No visible hillside splat was recolored.")
    arrays["rgb"] = color
    np.savez_compressed(output, **arrays)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "base", "source", "source-config", "subject-config", "route",
                "anchor-image", "sdxl", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    source_config = json.loads(args.source_config.read_text())
    if checksum(args.base) != spec["base_sha256"] or checksum(args.source) != source_config["base_sha256"]:
        raise ValueError("Use the measured shared-depth world and its archived SDXL source.")
    args.output.mkdir(parents=True, exist_ok=True)
    route, fps = paths(args.route)
    subjects_config = json.loads(args.subject_config.read_text())
    before = layers(args.base)
    source = layers(args.source)
    geometry = source_config | {"hillside_width_m": spec["hillside_width_m"]}
    renderer = Renderer(160)
    device = torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    meter = MemoryBudget(BUDGET_BYTES)
    print(f"Frozen-depth RGB experiment on {device}", flush=True)
    with meter:
        with meter.measure("overlap_photometry_and_rgb_inpainting"):
            primary = source[0]
            anchor = primary.take(primary.sources == subjects_config["anchor_source"])
            _, parts, _, _ = anchor_subjects(primary, renderer, subjects_config, args.anchor_image, args.output)
            subjects = parts[0].append(parts[1])
            target = panorama_camera(route[0][1:], source_config)
            ref, _ = observe(renderer, *before, target)
            region, _, _, _, protected = join_region(renderer, anchor, subjects, target, ref, geometry)
            y_fraction = np.arange(target.height)[:, None] / target.height
            mask = (region & ref.supported & ~protected & (ref.depth >= spec["minimum_depth_m"])
                    & (y_fraction <= spec["maximum_y_fraction"]))
            if mask.sum() < 200:
                raise ValueError("No supported hillside/tree seam in the fixed world.")
            print(f"Restricted hill/tree mask: {mask.sum():,} pixels", flush=True)
            base_ref, _ = observe(renderer, *source, target)
            shell, old_depth, _, _, _ = join_region(renderer, anchor, subjects, target, base_ref, source_config)
            draft_points = lift_mask(target, old_depth, shell)
            query = stable(ref) & ~protected & expand(mask, 13)
            points = lift_mask(target, ref.depth, query)
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
            warps = []
            drafts = []
            for view in source_config["captures"]:
                print(f"Replaying {view['id']} SDXL view", flush=True)
                donor = panorama_camera(view["pose"], source_config)
                rgb, edit = donor_rgb(renderer, source, anchor, subjects, donor, draft_points,
                                      source_config, painter, view["seed"])
                fixed, _ = observe(renderer, *before, donor)
                warps.append(reproject_color(fixed, donor, rgb, edit, points, query))
                drafts.append(view | {"edited_pixels": int(edit.sum())})
            colors, support, audit = harmonize(warps, ref.depth, mask)
            print(json.dumps(audit, indent=2), flush=True)
            guide = make_guide(ref, colors, support, mask)
            rim = inspection_cases(renderer, before, anchor, subjects, route, spec, geometry,
                                   lift_mask(target, ref.depth, mask))
            options = []
            painted = {}
            for proposal in spec["proposals"]:
                key = (proposal["seed"], proposal["strength"])
                if key not in painted:
                    print(f"Inpainting {proposal['id']} on the shared hillside", flush=True)
                    painted[key] = sample(painter, spec, key[0], repair=(guide, mask), strength=key[1])
                scene = recolor(before, target, ref, mask, painted[key], proposal["blend"])
                renders, loss = compare(renderer, scene, rim)
                worst = max(row["after"] - row["before"] for row, _ in renders if row["pairs"])
                print(f"{proposal['id']}: mean seam RGB {loss['after']:.3f}, worst change {worst:.3f}", flush=True)
                options.append((proposal | loss | {"worst_frame_increase": worst}, scene, renders))
            del painter, pipe
            torch.cuda.empty_cache()
            selection, after, renders = min(options, key=lambda row: row[0]["after"])
            print(f"Selected {selection['id']}: seam RGB {selection['before']:.3f} -> {selection['after']:.3f}", flush=True)
            checkpoint = args.output / "world.npz"
            changed = save_rgb_only(args.base, checkpoint, after)
            panels = []
            for phase, indices in (("Raw", (0, 1)), ("Matched", (2, 3))):
                for i, index in enumerate(indices):
                    visible = warps[i][1]
                    projected = np.where(visible[..., None], to_rgb(colors[index]), ref.rgb)
                    panels.append((f"{phase} {'left' if i == 0 else 'right'}", projected))
                panels.append(("Hill/tree inpaint mask", mask_overlay(ref.rgb, mask)) if phase == "Raw"
                              else ("Repainted fixed-depth render", observe(renderer, *after, target)[0].rgb))
            sheet(panels, args.output / "workflow.jpg")
            rows = [row for row, _ in renders]
            still = [(f"Before  |  frame {frame:03d}", view.rgb) for frame, _, view, _, _ in rim]
            still += [(f"After  |  frame {row['frame']:03d}", image) for row, image in renders]
            sheet(still, args.output / "comparison.jpg", columns=len(rim))
        with meter.measure("same_camera_route"):
            frames = video(renderer, before, after, route, fps, tuple(spec["frame_px"]), args.output / "tour.mp4")
    if any(f["alpha_before"] != f["alpha_after"] or f["low_before"] != f["low_after"]
           or f["nearer_on_supported"] != 0 for f in frames):
        raise ValueError("The rendered route changed depth support.")
    write_record(args.output / "report.json", {
        "baseline_commit": "797ed23", "base_sha256": checksum(args.base), "world_sha256": checksum(checkpoint),
        "source_sha256": checksum(args.source), "source_config_sha256": checksum(args.source_config),
        "subject_config_sha256": checksum(args.subject_config), "anchor_image_sha256": checksum(args.anchor_image),
        "method_sha256": checksum(Path(__file__)), "input_sha256": checksum(args.input),
        "route_sha256": checksum(args.route), "device": device, "cuda": torch.version.cuda,
        "torch": str(torch.__version__), "diffusers": version("diffusers"), "gsplat": renderer.version,
        "gaussians": sum(map(len, before)), "recolored_splats": changed, "edited_pixels": int(mask.sum()),
        "source_views": drafts, "overlap": audit, "selected": selection, "proposals": [x[0] for x in options],
        "inspection": rows, "fps": fps, "frame_px": spec["frame_px"], "frames": frames, "memory": meter.report(),
        "mean_support": float(np.mean([row["alpha_after"] for row in frames])),
    })


if __name__ == "__main__":
    main()

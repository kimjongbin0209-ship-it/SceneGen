"""Repaint a pasture disocclusion with an occlusion matte and a continuous skyline."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import median_filter
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import (
    anchor_subjects, expand, largest, observe, rect_mask, screen_subject, seed_mask, shrink,
)
from lucid_capture import RecordedDecode
from meadow_separate_masks import (
    cow_gaps, pale_sky, read_image, retained_flank, save_img, sky_guide,
)
from meadow_shared_depth import sheet, smoothstep
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, nearest
from village_route import hole_mask, reflect_boundary


REFERENCES = {
    "layered_occlusion": "https://github.com/vt-vl-lab/3d-photo-inpainting",
    "structure_guided_completion": "https://github.com/knazeri/edge-connect",
}


def grass_seed(renderer, primary, back, view, camera, spec, image, mask, protect, baseline):
    """Reproject the grass while excluding cow rays from the source camera."""
    source_size = tuple(spec["anchor_size_px"])
    anchor_camera = camera_at(*spec["anchor"], size=source_size)
    anchor_rgb = cv2.resize(read_image(image), source_size, interpolation=cv2.INTER_AREA)
    original = np.zeros((source_size[1], source_size[0]), bool)
    for obj in spec["subjects"]:
        original |= seed_mask(anchor_rgb, rect_mask(original.shape, obj["bounds_px"]),
                              rect_mask(original.shape, obj["seed_px"]))
    uv, z = anchor_camera.project(primary.means)
    xy, visible = pixels_at(uv, anchor_camera)
    x, y = xy.T
    source_cow = visible & (z > .03) & (primary.sources == spec["anchor_source"]) & expand(original, 9)[y, x]

    uv, z = camera.project(primary.means)
    xy, visible = pixels_at(uv, camera)
    x, y = xy.T
    _, nearest_cow = nearest(protect)
    cow_z = view.depth.ravel()[nearest_cow]
    close = visible & mask[y, x] & (z < cow_z[y, x] + .58)
    projected, _ = observe(renderer, primary.take(~(close | source_cow)), back, camera)
    hue, saturation, _ = cv2.cvtColor(projected.rgb, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    grass = (hue >= 16) & (hue <= 82) & (saturation >= 37)
    reliable = projected.supported & grass & (~mask | (projected.depth >= cow_z + .55))
    clean = shrink(reliable, 2)
    if (clean & mask).sum() < 1300:
        raise ValueError("Insufficient reprojected grass behind the cows.")
    fallback = mask & ~clean
    extended, _ = reflect_boundary(projected.rgb, clean, fallback)
    # The shifted background can disagree in exposure and illumination. Fill
    # low frequencies from the target boundary and take detail from the reprojection.
    h, w = mask.shape
    small_size = (w//4, h//4)
    coarse = cv2.resize(baseline, small_size, interpolation=cv2.INTER_AREA)
    unknown = (cv2.resize(mask.astype("f4"), small_size, interpolation=cv2.INTER_AREA) > 0).astype("u1")
    coarse = cv2.inpaint(coarse, unknown, 6, cv2.INPAINT_NS)
    low = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC).astype("f4")
    low = cv2.GaussianBlur(low, (0, 0), 8.)
    detail = extended.astype("f4") - cv2.GaussianBlur(extended.astype("f4"), (0, 0), 3.0)
    guide = baseline.copy()
    guide[mask] = np.rint(low[mask] + detail[mask].clip(-22., 22.)).clip(0, 255).astype("u1")
    return guide, projected.rgb, int((clean & mask).sum())


def connected_flank(flank, core, view, source):
    """Close the outer body outline using scanlines with support on both sides."""
    silhouette = flank.copy()
    columns = np.arange(flank.shape[1])
    for row in np.flatnonzero(flank.sum(axis=1) >= 6):
        left = np.flatnonzero(flank[row])
        right = np.flatnonzero(core[row])
        if len(right) >= 12:
            inside = (columns >= left[1]) & (columns <= right[min(3, len(right)-1)])
            silhouette[row] |= inside
    silhouette = (shrink(expand(silhouette, 5), 5) | flank) & ~core
    source_rgb = view.rgb.copy()
    source_rgb[flank] = source[flank]
    valid = shrink(core, 4) | shrink(flank, 3)
    inferred, _ = reflect_boundary(source_rgb, valid, silhouette & ~flank)
    return silhouette, inferred


def cow_conditioning(renderer, primary, back, anchor, view, camera, spec, image, before, flank_source, output):
    """Split occluded pasture from the connected, reprojected cow cores."""
    _, parts, _, notes = anchor_subjects(anchor, renderer, spec, image, output)
    silhouettes, trusted = [], []
    for part in parts:
        alpha, z = screen_subject(renderer, part, camera)
        compatible = (z > 0) & (abs(z - view.depth) <= np.maximum(.22, .055 * view.depth))
        silhouettes.append(largest((alpha >= .38) & compatible))
        solid = largest((alpha >= .81) & (view.alpha >= .92) & compatible)
        opened = expand(shrink(solid, 4), 4)
        trusted.append(solid & opened)
    protect = np.logical_or.reduce(trusted)
    gaps = cow_gaps(hole_mask(view.alpha), silhouettes)
    edit = expand(gaps, 19) & ~protect
    if edit.sum() < 400 or min(part.sum() for part in trusted) < 1000:
        raise ValueError("The pasture disocclusion or one trusted cow is missing.")

    flank = retained_flank(flank_source, view, silhouettes[0], protect) & edit
    flank = expand(shrink(flank, 3), 3) & flank
    connected = largest(expand(protect & trusted[0], 1) | flank)
    flank = connected & flank
    # Leave the newly exposed pasture behind the brown cow outside the
    # foreground pass. Grey projection trails are not evidence of a new cow.
    flank, flank_guide = connected_flank(flank, trusted[0], view, flank_source)
    flank &= edit
    foreground = expand(flank | (protect & expand(gaps, 10)), 13) & edit
    background_mask = expand(edit | protect, 7)
    guide, projected, donor_px = grass_seed(
        renderer, primary, back, view, camera, spec, image, background_mask, protect, before)
    report = {"trusted_px": [int(part.sum()) for part in trusted],
              "reprojected_grass_px": donor_px, "anchor_flank_guide_px": int(flank.sum()),
              "low_alpha_repair_px": int((edit & (view.alpha < .80)).sum()),
              "other_repair_px": int((edit & (view.alpha >= .80)).sum()), "subjects": notes}
    return guide, projected, background_mask, edit, foreground, flank, flank_guide, protect, gaps, report


def decode(painter, cfg, guide, mask, size):
    colored = sample(painter, cfg | {"size_px": size}, cfg["seed"],
                     repair=(guide, mask), strength=cfg["strength"])
    return painter.rgb.copy(), colored


def merge_edit(reference, painted, mask, feather_px, hard_interior=None):
    distance, _ = nearest(~mask)
    amount = smoothstep(distance[mask, None] / feather_px)
    if hard_interior is not None:
        amount[hard_interior[mask]] = 1.
    result = reference.copy()
    result[mask] = np.rint(amount * painted[mask] + (1. - amount) * reference[mask]).astype("u1")
    return result


def skyline(rgb, columns, limits, view=None):
    """Find a sustained sky-to-terrain transition in each column."""
    sky = median_filter(pale_sky(rgb), size=(7, 3))
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")
    low, high = limits
    result = []
    for x in columns:
        candidates = np.flatnonzero(sky[:-1, x] & ~sky[1:, x]) + 1
        candidates = candidates[(candidates >= low) & (candidates <= high)]
        scores = []
        for y in candidates:
            if sky[y-8:y, x].sum() < 5 or sky[y:y+10, x].sum() > 3:
                continue
            if view is not None:
                depths = view.depth[y+2:y+10, x]
                if not view.supported[y-3:y+9, x].all() or np.median(depths) < 72.:
                    continue
            contrast = luma[y-8:y, x].mean() - luma[y:y+10, x].mean()
            scores.append((contrast, -y))
        if scores and max(scores)[0] > 18.:
            result.append((x, -max(scores)[1]))
    return np.asarray(result).reshape(-1, 2)


def ridge_tangent(samples, at):
    if len(samples) < 8:
        raise ValueError("Insufficient measured skyline samples.")
    columns, rows = samples.T
    initial = np.polyfit(columns - at, rows, 1)
    residual = np.abs(np.polyval(initial, columns-at) - rows)
    inliers = residual <= max(3., 2.3 * np.median(residual))
    slope, height = np.polyfit(columns[inliers] - at, rows[inliers], 1)
    return float(height), float(slope)


def ridge_conditioning(before, view, settings):
    """Fit the ridge first and initialize its sky and terrain from separate textures."""
    h, w = view.alpha.shape
    yy, xx = np.indices((h, w), dtype="f4")
    left_band, right_band = settings["observed_columns"], settings["candidate_columns"]
    left = skyline(view.rgb, range(*left_band), settings["ridge_rows"], view)
    right = skyline(before, range(*right_band), settings["ridge_rows"])
    a, b = left_band[1] - 5, right_band[0] + 12
    lh, lm = ridge_tangent(left, a)
    rh, rm = ridge_tangent(right, b)
    spline = CubicHermiteSpline([a, b], [lh, rh], [lm, rm])
    cols = np.arange(w)
    ridge = spline(cols.clip(a, b)) + np.minimum(cols-a, 0) * lm + np.maximum(cols-b, 0) * rm
    offset = yy - ridge[None, :]
    taper = smoothstep((100. - offset) / 75.)
    middle = (a+b)/2.
    skew = (xx - middle + np.maximum(-offset-24., 0)*.21)/(b-a+77.)
    scope = (np.square(skew) * 4. + np.square((offset - 7.)/119.) <= 1.)
    near_geometry = (view.supported & (view.depth < 69.) & ~pale_sky(view.rgb))
    mask = scope & ~expand(near_geometry, 3)
    above = mask & (offset < 0)
    terrain = mask & ~above
    if min(above.sum(), terrain.sum()) < 2000:
        raise ValueError("The skyline edit must include both sides of the depth edge.")

    right_x = np.where(xx < b, b + np.minimum(b-xx, w-b-2) * .64, xx).astype("f4")
    right_line = np.interp(right_x.ravel(), right[:, 0], right[:, 1]).reshape(h, w)
    right_y = (yy + (right_line-ridge[None, :]) * taper).astype("f4")
    right_rgb = cv2.remap(before, right_x, right_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    left_x = np.clip(a - np.abs(xx-a) / 11., left_band[0] + 3, a).astype("f4")
    left_line = (lh + (left_x-a) * lm).astype("f4")
    left_y = (yy + (left_line-ridge[None, :]) * taper).astype("f4")
    left_rgb = cv2.remap(view.rgb, left_x, left_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mix = smoothstep((xx-a+5) / (b-a+5))
    # Keep near foothills from the prior result. Only far ridge donors contribute
    # from the left, where trees and the hut can occlude the far surface.
    mix = 1. - (1. - mix) * smoothstep((49. - offset) / 24.)
    terrain_rgb = left_rgb * (1. - mix[..., None]) + right_rgb * mix[..., None]

    sky_donors = (view.supported & pale_sky(view.rgb) & (xx >= 698)
                  & (offset < -12) & (yy > 32))
    # Keep both input palettes. Fit the pale sky above the anchored ridge, then
    # fade to the other valid sky where the far-right ridge is already stable.
    base_sky = sky_guide(before, view, above, sky_donors)
    right_sky = smoothstep((xx-a-9) / (b-a+5))
    sky_rgb = base_sky * (1.-right_sky[..., None]) + right_rgb * right_sky[..., None]
    guide = before.copy()
    guide[terrain] = np.rint(terrain_rgb[terrain]).clip(0, 255).astype("u1")
    guide[above] = np.rint(sky_rgb[above]).clip(0, 255).astype("u1")
    return guide, mask, ridge, {"left": left.tolist(), "right": right.tolist(),
                               "knots": [[a, lh, lm], [b, rh, rm]],
                               "edited_sky_px": int(above.sum()), "edited_terrain_px": int(terrain.sum())}


def measured_step(rgb, config):
    groups = []
    for interval in config["step_columns"]:
        samples = skyline(rgb, range(*interval), config["ridge_rows"])
        groups.append(float(np.median(samples[:, 1])) if len(samples) >= 3 else None)
    delta = abs(groups[0]-groups[1]) if None not in groups else None
    return {"ridge_y_px": groups, "ridge_step_px": delta}


def fringing(rgb, roi):
    # Count only the blue-gray tint of the projection's matte near the actual
    # disocclusion. This does not score anatomy or infer hidden ground truth.
    r, g, b = rgb.astype("i2").transpose(2, 0, 1)
    matte = (r >= 123) & (b-r >= 9) & (g-r >= 3) & (b-g >= 3) & (b-g <= 34)
    return int((matte & roi).sum())


def mask_preview(rgb, protect, cow, mountain, ridge):
    overlay = rgb.astype("f4")
    for mask, color in ((protect, [226, 107, 185]), (cow, [226, 173, 57]), (mountain, [94, 175, 244])):
        overlay[mask] = .54 * overlay[mask] + .46 * np.asarray(color)
    overlay = np.rint(overlay).astype("u1")
    visible = np.flatnonzero(mountain.any(axis=0))
    polyline = np.column_stack((visible, np.rint(ridge[visible]))).astype("i4")
    cv2.polylines(overlay, [polyline], False, (255, 248, 175), 2, cv2.LINE_AA)
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "base", "anchor-image", "subject-config", "prior-capture", "mask-ablation", "sdxl", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    if checksum(args.base) != config["base_sha256"]:
        raise ValueError("The input is not the archived pasture world.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    older = read_image(args.prior_capture/"05-composited.png")
    baseline_file = args.mask_ablation/"no-overlap-then-rim/protected-composite.png"
    baseline = read_image(baseline_file)
    before_raw = read_image(args.mask_ablation/"no-overlap-then-rim/pasture-sdxl-raw.png")
    size = tuple(config["size_px"])
    camera = camera_at(*config["pose"], size=size)
    primary, back = layers(args.base)
    anchor = primary.take(primary.sources == config["anchor_source"])
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    candidates, assets = {}, {}
    with meter:
        with meter.measure("projection_and_inpaint"):
            view, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
            if not np.array_equal(view.rgb, read_image(args.prior_capture/"01-reprojected.png")):
                raise ValueError("The camera does not match the archived projection.")
            subject = json.loads(args.subject_config.read_text())
            (cow_guide, projected, bg_mask, cow_mask, fore_mask, flank,
             flank_guide, protect, gaps, cow_report) = cow_conditioning(
                renderer, primary, back, anchor, view, camera, subject, args.anchor_image, baseline, older, out
            )
            ridge_guide, ridge_mask, ridge, ridge_report = ridge_conditioning(baseline, view, config["mountain"])
            if (ridge_mask & cow_mask).any() or ((ridge_mask | cow_mask) & protect).any():
                raise ValueError("The masked layers overlap protected or unrelated geometry.")
            baseline_core = baseline.copy()
            baseline_core[protect] = view.rgb[protect]
            evaluation_band = expand(gaps, 10) & ~protect
            baseline_report = measured_step(baseline, config["mountain"])
            baseline_report["matte_tint_px"] = fringing(baseline, evaluation_band)
            for name, rgb in (("reprojected", view.rgb), ("before-composite", baseline),
                              ("before-pasture-sdxl-raw", before_raw), ("grass-guide", cow_guide),
                              ("grass-reprojected", projected), ("ridge-guide", ridge_guide),
                              ("protected-cows", protect), ("foreground-mask", fore_mask),
                              ("cow-edit-mask", cow_mask), ("ridge-edit-mask", ridge_mask)):
                save_img(out, name+".png", rgb.astype("u1")*255 if rgb.dtype == bool else rgb)
            save_img(out, "masks-and-ridge.png", mask_preview(baseline, protect, cow_mask, ridge_mask, ridge))
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = RecordedDecode(StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False))
            for trial in config["trials"]:
                name = trial["id"]
                grass_raw, grass = decode(painter, config["grass"] | trial["grass"], cow_guide, bg_mask, size)
                cow = merge_edit(baseline_core, grass, cow_mask, 15., expand(gaps, 8))
                animal_guide = cow.copy()
                animal_guide[flank] = flank_guide[flank]
                cow_raw, cow_paint = decode(painter, config["cow"] | trial["cow"], animal_guide, fore_mask, size)
                cow = merge_edit(cow, cow_paint, fore_mask, 9., expand(protect, 9) | flank)
                guide = cow.copy()
                guide[ridge_mask] = ridge_guide[ridge_mask]
                ridge_raw, ridge_paint = decode(painter, config["ridge"] | trial["ridge"], guide, ridge_mask, size)
                result = merge_edit(cow, ridge_paint, ridge_mask, 27.)
                if not np.array_equal(result[protect], view.rgb[protect]):
                    raise ValueError("This proposal altered a protected cow pixel.")
                if not np.array_equal(result[~(cow_mask | ridge_mask)], baseline_core[~(cow_mask | ridge_mask)]):
                    raise ValueError("This proposal altered context outside the two edits.")
                per_trial = measured_step(result, config["mountain"])
                per_trial.update({"matte_tint_px": fringing(result, evaluation_band),
                                  "changed_trusted_cow_px": 0, "grass": trial["grass"],
                                  "cow": trial["cow"], "ridge": trial["ridge"]})
                candidates[name] = per_trial
                assets[name] = result
                save_img(out, name+"-grass-sdxl-raw.png", grass_raw)
                save_img(out, name+"-cow-guide.png", animal_guide)
                save_img(out, name+"-cow-sdxl-raw.png", cow_raw)
                save_img(out, name+"-ridge-sdxl-raw.png", ridge_raw)
                save_img(out, name+"-composite.png", result)
                print(name, per_trial, flush=True)
    comparison = [("Previous | strict + 12 px", baseline)]
    comparison += [(name, result) for name, result in assets.items()]
    sheet(comparison, out/"candidate-comparison.jpg", cell=(720, 408), columns=2)
    selected = config["selected_trial"]
    final = assets[selected]
    sheet([("Before | overlap rim", baseline), ("After | occlusion and skyline repair", final)],
          out/"before-after.jpg", cell=size, columns=2)
    cow_crop = np.s_[253:501, 42:657]
    ridge_crop = np.s_[54:228, 690:958]
    sheet([("Before | cow contours", baseline[cow_crop]), ("After | cow contours", final[cow_crop])],
          out/"cow-detail.jpg", cell=(615, 248), columns=2)
    sheet([("Before | right ridge", baseline[ridge_crop]), ("After | right ridge", final[ridge_crop])],
          out/"ridge-detail.jpg", cell=(536, 348), columns=2)
    stages = [("Before | raw pasture decoder", before_raw)]
    for label, key in (("After | grass", "grass"), ("After | cow contours", "cow"), ("After | mountain", "ridge")):
        stages.append((label + " decoder", read_image(out/f"{selected}-{key}-sdxl-raw.png")))
    sheet(stages, out/"sdxl-decoder-stages.jpg", cell=(720, 408), columns=2)
    write_record(out/"report.json", {
        "references": REFERENCES, "base_sha256": checksum(args.base),
        "input_sha256": checksum(args.input), "code_sha256": checksum(Path(__file__)),
        "prior_composite_sha256": checksum(baseline_file),
        "prior_anchor_composite_sha256": checksum(args.prior_capture/"05-composited.png"),
        "camera": config["pose"], "resolution": size,
        "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "diffusers": version("diffusers"),
        "cow": cow_report, "ridge": ridge_report, "baseline": baseline_report, "trials": candidates,
        "inference_samples": 3 * len(candidates), "selected_trial": selected, "measurements": meter.report(), "world_updates": 0,
    })


if __name__ == "__main__":
    main()

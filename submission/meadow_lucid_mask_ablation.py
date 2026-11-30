"""Compare overlap policies from one LucidDreamer-style projected pasture."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import maximum_filter, minimum_filter
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import expand, observe
from lucid_capture import RecordedDecode
from meadow_separate_masks import (
    foreground, masks_for, pasture_guide, read_image, repaint, retained_flank, save_img, sky_guide,
)
from meadow_shared_depth import sheet
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.town_geometry import camera_at
from village import load_pipeline
from village_refine import layers, nearest
from village_route import reflect_boundary


SOURCE = (
    "https://github.com/luciddreamer-cvlab/LucidDreamer/blob/"
    "4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L383-L419"
)


def lucid_projection(camera, cloud, observed):
    """Port LucidDreamer's projected RGB and 9/11-pixel support, CC BY-NC-SA 4.0.

    Use a z-buffer and nearest visible surface for the Gaussian input. Retain the
    undilated source footprint separately for the strict no-overlap experiment.
    """
    uv, z = camera.project(cloud.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    front = observed.depth[y, x]
    compatible = (inside & (z > .03) & (np.abs(z-front) <= np.maximum(.20,.055*front)))
    indices = np.flatnonzero(compatible)
    ids = y[indices]*camera.width+x[indices]
    order = np.lexsort((np.abs(z[indices]-front[indices]), ids))
    _, pick = np.unique(ids[order], return_index=True)
    indices = indices[order[pick]]
    if len(indices) < 100:
        raise ValueError("Insufficient visible points for the LucidDreamer projection.")
    shape = observed.alpha.shape
    hits = np.zeros(shape, bool)
    hits[y[indices], x[indices]] = True
    # Projected point colors are interpolated only where the dilated support exists.
    coverage = maximum_filter(hits, size=(9, 9))
    yy, xx = np.nonzero(coverage)
    pixels = np.column_stack((xx, yy))
    samples = griddata(uv[indices], cloud.rgb[indices], pixels, method="linear", fill_value=np.nan)
    interpolated = np.zeros((*shape, 3), "u1")
    finite = np.isfinite(samples).all(axis=1)
    interpolated[yy[finite], xx[finite]] = np.rint(255*samples[finite]).clip(0,255).astype("u1")
    valid = np.zeros(shape, bool)
    valid[yy[finite], xx[finite]] = True
    context = minimum_filter(valid, size=(11, 11))
    return interpolated, context, hits, len(indices)


def masks_rgb(ref, sky, ground, protected):
    color = ref.copy().astype("f4")
    for mask, tint in ((sky, [123,210,255]), (ground, [250,168,62]), (protected, [165,123,234])):
        color[mask] = .46*color[mask] + .54*np.asarray(tint)
    return np.rint(color).astype("u1")


def paired_inpaint(working, masks, config, painter, reference, projected, sky_donors, protected, reserved, second=False):
    sky, ground = masks
    size = config["size_px"]
    stage_sky, stage_ground = config["sky"].copy(), config["behind_cows"].copy()
    if second:
        for stage in (stage_sky, stage_ground):
            stage["seed"] += config["rim_seed_offset"]
            stage["strength"] = config["rim_strength"]
    stages = []
    for idx, mask, settings in ((0, sky, stage_sky), (1, ground, stage_ground)):
        if second:
            guide = wipe_boundary(working, mask, reference, reserved[idx], protected)
        elif idx == 0:
            guide = sky_guide(working, projected, mask, sky_donors)
        else:
            guide = pasture_guide(working, projected, mask, protected)
        raw, working = repaint(working, guide, mask, settings, painter, reference, protected, size)
        stages.append((guide, raw, working))
    return working, stages


def seam_band(observed, filled, broad, protected, radius):
    contact = (observed & expand(filled, 1)) | (filled & expand(observed, 1))
    return expand(contact, radius) & (observed | filled) & broad & ~protected


def wipe_boundary(working, mask, reference, filled, protected):
    """Initialize the erased strip from the retained colors on both sides."""
    old = reference.supported & ~mask & expand(mask, 56) & ~protected
    novel = filled & ~mask & expand(mask, 56)
    fallback = ~mask & expand(mask, 64) & ~protected
    if min(old.sum(), novel.sum()) < 32:
        guide, _ = reflect_boundary(working, fallback, mask)
        return guide
    inside, da = reflect_boundary(working, old, mask)
    outside, db = reflect_boundary(working, novel, mask)
    weight = (da[mask]/np.maximum(da[mask]+db[mask],1))[:, None]
    guide = working.copy()
    guide[mask] = np.rint(inside[mask]*(1-weight) + outside[mask]*weight).astype("u1")
    return guide


def seam_samples(reference, observed, added, protected):
    first_distance, first = nearest(reference.supported & ~protected)
    second_distance, second = nearest(added)
    pairs = (observed & expand(added,1) & ~protected & (first_distance <= 9) & (second_distance <= 3))
    return first[pairs], second[pairs]


def edge_error(rgb, pairs):
    a,b = pairs
    color = rgb.reshape(-1,3).astype("f4")
    return float(np.abs(color[a]-color[b]).mean()) if len(a) else None


def package_case(output, name, masks, reference, decals, result, stages):
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    for index, label in enumerate(("sky","pasture")):
        guide, raw, _ = stages[index]
        save_img(dest, label+"-mask.png", masks[index].astype("u1")*255)
        save_img(dest, label+"-guide.png", guide)
        save_img(dest, label+"-sdxl-raw.png", raw)
    save_img(dest, "mask-overlay.jpg", masks_rgb(reference.rgb, *masks, decals))
    save_img(dest, "protected-composite.png", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "base", "anchor-image", "subject-config", "prior-capture", "sdxl", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    if checksum(args.base) != spec["base_sha256"]:
        raise ValueError("The input is a different pasture than the archived anchor run.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    old_raw = read_image(args.prior_capture / "04-sdxl-decoded.png")
    base_rgb = read_image(args.prior_capture / "05-composited.png")
    primary, _ = layers(args.base)
    anchor = primary.take(primary.sources == spec["anchor_source"])
    camera = camera_at(*spec["pose"], size=tuple(spec["size_px"]))
    torch.set_num_threads(4)
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    reference, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    if not np.array_equal(reference.rgb, read_image(args.prior_capture/"01-reprojected.png")):
        raise ValueError("The archived camera and new projection are different.")
    with meter:
        with meter.measure("luciddreamer_projection_and_mask_trials"):
            donor_rgb, trusted, direct_hits, count = lucid_projection(camera, anchor, reference)
            observed = (reference.alpha > 0) | direct_hits
            copy = base_rgb.copy()
            subjects = json.loads(args.subject_config.read_text())
            cows, parts, _ = foreground(renderer, anchor, reference, camera, subjects, args.anchor_image, out)
            flank = retained_flank(base_rgb, reference, parts[0], cows) & ~observed
            copy[flank] = base_rgb[flank]
            reserved = cows | flank
            # Use the source interpolation for context and keep the archived
            # reprojected pixels for exact preservation and the source-mask audit.
            guide_pixels = np.where((trusted & reference.supported & ~reserved)[...,None], donor_rgb, reference.rgb)
            projected = replace(reference, rgb=guide_pixels)
            sky, grass, sky_donors, _ = masks_for(reference, base_rgb, parts, reserved, spec["wide_overlap_px"])
            wide = (sky, grass)
            # Outside the two studied regions keep the selected anchor outpaint
            # as context. Restore the exact reprojection inside those regions
            # before testing whether the edit mask touches a measured ray.
            study = sky | grass
            copy[study & observed] = reference.rgb[study & observed]
            copy[cows] = reference.rgb[cows]
            strict = tuple(mask & ~observed for mask in wide)
            if any((mask & observed).any() for mask in strict) or min(mask.sum() for mask in strict) < 200:
                raise ValueError("The no-overlap mask must be wholly unobserved and nonempty.")
            radius = spec["rim_radius_px"]
            rim = tuple(seam_band(observed, filled, broad, reserved, radius)
                        for filled, broad in zip(strict, wide, strict=True))
            for band, filled in zip(rim, strict, strict=True):
                if not (band & observed).any() or not (band & filled).any():
                    raise ValueError("The second edit must straddle the original/generated border.")

            pipe = load_pipeline(args.sdxl, "cuda")
            painter = RecordedDecode(StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False))
            wide_result, wide_stages = paired_inpaint(copy, wide, spec, painter, reference, projected, sky_donors, cows, strict)
            strict_result, strict_stages = paired_inpaint(copy, strict, spec, painter, reference, projected, sky_donors, cows, strict)
            rim_result, rim_stages = paired_inpaint(strict_result, rim, spec, painter, reference, projected, sky_donors,
                                                   cows, strict, second=True)
            cases = [("overlap-34", wide, wide_result, wide_stages),
                     ("no-overlap", strict, strict_result, strict_stages),
                     ("no-overlap-then-rim", rim, rim_result, rim_stages)]
            if not np.array_equal(strict_result[observed], copy[observed]):
                raise ValueError("The first strict pass changed an existing projected pixel.")
            if not np.array_equal(strict_result[observed & study], reference.rgb[observed & study]):
                raise ValueError("The strict pass changed the original RGB in the study regions.")
            if not np.array_equal(rim_result[~(rim[0] | rim[1])], strict_result[~(rim[0] | rim[1])]):
                raise ValueError("The second pass changed pixels outside its narrow rim.")
            summary = []
            pairs = seam_samples(reference, observed, strict[0] | strict[1], reserved)
            for name, scheme, result, stages in cases:
                if not np.array_equal(result[cows], reference.rgb[cows]):
                    raise ValueError("A variant changed pixels on a protected cow.")
                package_case(out, name, scheme, reference, reserved, result, stages)
                row = {
                    "case": name, "sky_px": int(scheme[0].sum()), "pasture_px": int(scheme[1].sum()),
                    "sky_overlap_original_px": int((scheme[0]&observed).sum()),
                    "pasture_overlap_original_px": int((scheme[1]&observed).sum()),
                    "changed_original_px": int(np.any(result[observed] != copy[observed], axis=1).sum()),
                    "fixed_boundary_rgb_jump": edge_error(result, pairs),
                }
                print(row, flush=True)
                summary.append(row)

            save_img(out,"before-sdxl-raw.png",old_raw)
            save_img(out,"common-base.png",copy)
            save_img(out,"reprojection.png",reference.rgb)
            save_img(out,"lucid-context.png",donor_rgb)
            save_img(out,"lucid-trusted-mask.png",trusted.astype("u1")*255)
            save_img(out,"protected-cows.png",cows.astype("u1")*255)
            save_img(out,"retained-flank.png",flank.astype("u1")*255)
            save_img(out,"original-footprint.png",observed.astype("u1")*255)
            labels = ["34 px overlap", "No overlap", f"No overlap + {radius} px rim"]
            sheet([("Archived full-mask raw", old_raw)]
                  + [(label, info[3][-1][1]) for label, info in zip(labels, cases, strict=True)],
                  out/"sdxl-raw-comparison.jpg",cell=(464,263),columns=4)
            sheet([(label, masks_rgb(reference.rgb, *info[1], reserved))
                   for label,info in zip(labels,cases,strict=True)]
                  + [(label+" | protected RGB",info[2]) for label,info in zip(labels,cases,strict=True)],
                  out/"masks-and-composites.jpg",cell=(496,281),columns=3)
    write_record(out/"report.json", {
        "baseline_commit": "b18a4fa", "base_sha256": checksum(args.base), "input_sha256": checksum(args.input),
        "method_sha256": checksum(Path(__file__)), "helpers_sha256": checksum(Path(__file__).with_name("meadow_separate_masks.py")),
        "baseline_raw_sha256": checksum(args.prior_capture/"04-sdxl-decoded.png"),
        "common_base_sha256": checksum(out/"common-base.png"),
        "luciddreamer_source": SOURCE, "pose": spec["pose"], "resolution": spec["size_px"],
        "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "diffusers": version("diffusers"),
        "point_matches": count, "projected_original_px": int(observed.sum()),
        "luciddreamer_trusted_px": int(trusted.sum()), "protected_cow_px": int(cows.sum()),
        "retained_flank_px": int(flank.sum()), "fixed_boundary_pairs": len(pairs[0]), "cases": summary,
        "measurements": meter.report(), "world_updates": 0,
    })


if __name__ == "__main__":
    main()

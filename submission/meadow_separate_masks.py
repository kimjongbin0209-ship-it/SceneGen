"""Repaint only the sky and exposed pasture around protected cow pixels."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import anchor_subjects, expand, observe, screen_subject, seed_mask, shrink
from lucid_capture import RecordedDecode
from meadow_shared_depth import mask_overlay, sheet, smoothstep
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, nearest
from village_route import hole_mask, reflect_boundary


def read_image(path):
    return np.array(Image.open(path).convert("RGB"))


def foreground(renderer, anchor, reference, camera, spec, anchor_image, output):
    _, parts, _, notes = anchor_subjects(anchor, renderer, spec, anchor_image, output)
    masks = []
    for part in parts:
        alpha, depth = screen_subject(renderer, part, camera)
        visible = ((alpha >= .065) & (reference.alpha >= .16)
                   & (depth <= reference.depth+np.maximum(.23,.11*reference.depth)))
        if visible.sum() < 250:
            raise ValueError("A projected cow has too few trusted pixels.")
        masks.append(visible)
    core = np.logical_or.reduce(masks)
    strong = core & (reference.alpha >= .74)
    protected = (expand(strong, 4) & (reference.alpha >= .80)) | strong
    return protected, masks, notes


def pale_sky(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, g, b = rgb.astype("f4").transpose(2, 0, 1)
    return (hsv[..., 2] >= 147) & (hsv[..., 1] <= 104) & (b >= r-35) & (b >= g-28)


def sky_envelope(rgb):
    y = (np.arange(rgb.shape[0]) < .48*rgb.shape[0])[:, None]
    candidate = (pale_sky(rgb) & y).astype("u1")
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 23))
    bridged = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, disk)
    _, labels = cv2.connectedComponents(bridged)
    top = np.unique(labels[:22][bridged[:22] > 0])
    sky = binary_fill_holes(np.isin(labels, top)) & y
    return sky


def cow_gaps(holes, cows):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype("u1"))
    near = np.logical_or.reduce([expand(mask, 35) for mask in cows])
    h, w = holes.shape
    result = np.zeros_like(holes)
    for index, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if x < 2 or x+width > w-2 or y < .40*h or y+height >= h-2:
            continue
        component = labels == index
        if (component & near).sum() >= .17*area:
            result |= component
    return result


def retained_flank(rgb, reference, left, protected):
    """Keep the connected hind flank from the selected anchor outpaint."""
    y, x = np.nonzero(left)
    yy, xx = np.indices(left.shape)
    window = expand(left, 62)
    flank_side = (xx < np.quantile(x, .53)) & (yy < np.quantile(y, .66))
    known_cow = shrink(left & protected, 5)
    permitted = (window & flank_side) | left
    silhouette = seed_mask(rgb, permitted, known_cow)
    return silhouette & window & flank_side & (reference.alpha < .74) & ~protected


def masks_for(reference, base_rgb, cows, protected, width):
    holes = hole_mask(reference.alpha)
    old_sky = pale_sky(reference.rgb) & reference.supported
    sky_scope = sky_envelope(base_rgb) | (old_sky & (np.arange(holes.shape[0])[:, None] < .43*holes.shape[0]))
    uncovered_sky = holes & sky_scope
    before_sky = reference.supported & sky_scope & old_sky
    # Keep reprojected skyline silhouettes, including branches seen in the anchor.
    # A partially covered pale pixel is still sky. Treating it as a solid
    # silhouette would leave a thin unpainted rail at the anchor boundary.
    rendered_sky = pale_sky(reference.rgb)
    observed_solid = (reference.alpha >= .76) & ~rendered_sky
    allowed = (sky_scope | expand(uncovered_sky, 14)) & ~expand(observed_solid, 2)
    sky = expand(uncovered_sky, width) & allowed
    # Extend into adjacent, genuinely observed colors to avoid an unmapped hairline.
    behind = expand(cow_gaps(holes, cows), width) & ~protected & ~sky
    if min(sky.sum(), behind.sum()) < 400:
        raise ValueError("The reprojected sky or cow disocclusion is missing.")
    return sky, behind, before_sky, holes


def sky_guide(working, reference, mask, known):
    yy, xx = np.indices(mask.shape, dtype="f4")
    basis = np.stack((np.ones_like(xx), xx / mask.shape[1], yy / mask.shape[0]), axis=-1)
    donors = known & expand(mask, 56) & ~mask
    if donors.sum() < 200:
        donors = known & ~mask
    if donors.sum() < 100:
        raise ValueError("No measured sky colors to seed the generation.")
    design, colors = basis[donors], reference.rgb[donors]
    model = np.linalg.lstsq(design, colors, rcond=None)[0]
    residual = abs(design @ model-colors).mean(axis=1)
    eligible = residual <= np.quantile(residual, .78)
    model = np.linalg.lstsq(design[eligible], colors[eligible], rcond=None)[0]
    palette = basis[mask] @ model
    low, high = np.quantile(colors, (.03, .97), axis=0)
    guide = working.copy()
    guide[mask] = np.rint(palette.clip(low-6.,high+6.)).clip(0,255).astype("u1")
    return guide


def pasture_guide(working, reference, mask, protected):
    hue = cv2.cvtColor(reference.rgb, cv2.COLOR_RGB2HSV)
    grass = ((hue[..., 0] >= 15) & (hue[..., 0] <= 88) & (hue[..., 1] >= 42))
    donors = (grass & reference.supported & ~expand(protected, 13)
              & expand(mask, 85) & ~mask)
    if donors.sum() < 100:
        raise ValueError("Not enough clean pasture to seed the disocclusions.")
    guide, distance = reflect_boundary(reference.rgb, donors, mask)
    softened = cv2.GaussianBlur(guide, (0,0), 7.)
    mix = .22 * smoothstep((distance-3.)/55.)
    guide = np.rint(guide*(1-mix[..., None]) + softened*mix[..., None]).astype("u1")
    guide[~mask] = working[~mask]
    return guide


def repaint(working, guide, mask, config, painter, reference, protected, size):
    painted = sample(painter, config | {"size_px": size}, config["seed"],
                     repair=(guide, mask), strength=config["strength"])
    raw = painter.rgb.copy()
    # Feather just the observed overlap. New rays receive the decoded fill.
    edge, _ = nearest(~mask)
    blend = np.where(reference.supported, smoothstep(edge/6), 1.)
    result = working.copy()
    a = blend[mask, None]
    result[mask] = np.rint(painted[mask]*a + working[mask]*(1.-a)).astype("u1")
    result[protected] = reference.rgb[protected]
    return raw, result


def save_img(output, name, rgb):
    Image.fromarray(rgb).save(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "base", "anchor-image", "subject-config", "prior-capture", "sdxl", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    if checksum(args.base) != config["base_sha256"]:
        raise ValueError("The anchor comparison was generated from a different world.")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = read_image(args.prior_capture / "04-sdxl-decoded.png")
    base_rgb = read_image(args.prior_capture / "05-composited.png")
    primary, _ = layers(args.base)
    anchor = primary.take(primary.sources == config["anchor_source"])
    camera = camera_at(*config["pose"], size=tuple(config["size_px"]))
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    torch.set_num_threads(4)
    gpu = torch.cuda.get_device_name(0)
    print(f"Fixed-camera mask experiment on {gpu}", flush=True)
    reference, _ = observe(renderer, anchor, anchor.take(slice(0,0)), camera)
    if not np.array_equal(reference.rgb, read_image(args.prior_capture / "01-reprojected.png")):
        raise ValueError("The new projection differs from the archived comparison camera.")
    subject_cfg = json.loads(args.subject_config.read_text())
    protection, cows, notes = foreground(renderer, anchor, reference, camera, subject_cfg, args.anchor_image, args.output)
    base_rgb[protection] = reference.rgb[protection]
    flank = retained_flank(base_rgb, reference, cows[0], protection) if config.get("preserve_left_flank") else np.zeros_like(protection)
    save_img(args.output, "retained-flank.png", (flank*255).astype("u1"))
    save_img(args.output, "before-sdxl-raw.png", baseline)
    save_img(args.output, "reprojected.png", reference.rgb)
    save_img(args.output, "protected-cows.png", (protection * 255).astype("u1"))
    trials = []
    with meter:
        with meter.measure("split_mask_sdxl"):
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = RecordedDecode(StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False))
            for width in config["overlap_px"]:
                out = args.output / f"overlap-{width}"
                out.mkdir(exist_ok=True)
                sky, ground, known_sky, missing = masks_for(reference, base_rgb, cows, protection | flank, width)
                guide = sky_guide(base_rgb, reference, sky, known_sky)
                sky_raw, working = repaint(base_rgb, guide, sky, config["sky"], painter,
                                           reference, protection, config["size_px"])
                ground_guide = pasture_guide(working, reference, ground, protection | flank)
                raw, result = repaint(working, ground_guide, ground, config["behind_cows"], painter,
                                      reference, protection, config["size_px"])
                if np.any(ground & (protection | flank)) or np.any(sky & (protection | flank)) or np.any(sky & ground):
                    raise ValueError("The edit masks overlap a protected cow or each other.")
                if not np.array_equal(reference.rgb[protection], result[protection]):
                    raise ValueError("The compositing changed a protected cow pixel.")
                for name, pixels in (
                    ("sky-mask.png", (sky*255).astype("u1")), ("behind-cows-mask.png", (ground*255).astype("u1")),
                    ("sky-guide.png", guide), ("behind-cows-guide.png", ground_guide),
                    ("sky-sdxl-raw.png", sky_raw), ("after-sdxl-raw.png", raw), ("protected-composite.png", result),
                ):
                    save_img(out, name, pixels)
                score = {
                    "overlap_px": width, "sky_mask_px": int(sky.sum()), "cow_background_mask_px": int(ground.sum()),
                    "sky_over_observed_px": int((sky & reference.supported).sum()),
                    "cow_background_over_observed_px": int((ground & reference.supported).sum()),
                    "sky_missing_px": int((sky & missing).sum()), "cow_background_missing_px": int((ground & missing).sum()),
                    "outside_mask_delta": int(np.any(result[~(sky | ground)] != base_rgb[~(sky | ground)], axis=1).sum()),
                }
                print(score, flush=True)
                trials.append(score)
                sheet([
                    ("Before | full-mask SDXL raw", baseline), ("After | split-mask SDXL raw", raw),
                    ("After | protected composite", result),
                    ("Sky mask overlap", mask_overlay(reference.rgb, sky)),
                    ("Pasture mask overlap", mask_overlay(reference.rgb, ground)),
                    ("Protected visible cows and retained flank", mask_overlay(base_rgb, protection | flank)),
                ], out / "comparison.jpg", cell=(544,308))
    write_record(args.output / "report.json", {
        "input_sha256": checksum(args.input), "method_sha256": checksum(Path(__file__)), "base_sha256": checksum(args.base),
        "baseline_raw_sha256": checksum(args.prior_capture / "04-sdxl-decoded.png"),
        "prior_reprojection_sha256": checksum(args.prior_capture / "01-reprojected.png"),
        "pose": config["pose"], "size_px": config["size_px"], "device": gpu,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "diffusers": version("diffusers"),
        "protected_cow_px": int(protection.sum()), "retained_flank_px": int(flank.sum()), "reference_subjects": notes, "memory": meter.report(),
        "trials": trials, "world_updates": 0,
    })


if __name__ == "__main__":
    main()

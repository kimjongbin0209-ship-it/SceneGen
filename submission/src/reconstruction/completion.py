"""Protect observed subjects and record masked comparison captures."""

from dataclasses import replace

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .geometry import camera_at, optical_center, pixels_at
from .masks import expand, largest, nearest, outline, rect_mask, seed_mask, shrink
from .rendering import mask_overlay, observe, screen_subject, sheet, stable


def anchor_subjects(primary, renderer, config, image_path, output):
    objects = config.get("subjects", [])
    if not objects:
        return primary, [], [], []
    image = np.asarray(Image.open(image_path).convert("RGB"))
    size = tuple(config["anchor_size_px"])
    camera = camera_at(*config["anchor"], size=size)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    source = primary.take(primary.sources == config["anchor_source"])
    ref, _ = observe(renderer, source, source.take(slice(0, 0)), camera)
    uv, old_z = camera.project(primary.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    ratios = np.ones(len(primary), "f4")
    memberships = []
    rows = []
    visual = image.copy()
    for obj in objects:
        mask = seed_mask(image, rect_mask(ref.alpha.shape, obj["bounds_px"]),
                         rect_mask(ref.alpha.shape, obj["seed_px"]))
        mature = shrink(mask, 4) & ref.supported
        distance, pixels = nearest(mature)
        local = ref.depth.ravel()[pixels]
        match = inside & mask[y, x] & np.isfinite(local[y, x]) & (old_z > .15)
        source_anchor = primary.sources == config["anchor_source"]
        edge = match & source_anchor & ~mature[y, x] & (distance[y, x] <= 34.)
        # Compress the trailing depth at the measured silhouette, retaining
        # the source pixel and the projected footprint at the original camera.
        excess = old_z - local[y, x] - np.maximum(.31, .055 * local[y, x])
        altered = edge & (excess > .03)
        offset = np.minimum(.87 * excess[altered], .42 * old_z[altered])
        ratios[altered] = 1. - offset / old_z[altered]
        corrected = old_z * ratios
        belongs = (match & (primary.sources < 20)
                   & (np.abs(corrected - local[y, x]) <= np.maximum(.9, .12 * local[y, x])))
        memberships.append(belongs)
        rows.append({"name": obj["id"], "pixels": int(mask.sum()), "radial_adjustments": int(altered.sum()),
                     "median_displacement_m": float(np.median(offset)) if len(offset) else 0.,
                     "foreground_splats": int(belongs.sum())})
        visual[mask] = (visual[mask] * .68 + np.array([255, 140, 40]) * .32).astype("u1")
    moved = ratios != 1.
    means = primary.means.copy()
    cov = primary.covars.copy()
    center = optical_center(camera)
    means[moved] = center + (means[moved] - center) * ratios[moved, None]
    cov[moved] *= ratios[moved, None, None] ** 2
    corrected = replace(primary, means=means, covars=cov)
    Image.fromarray(visual).save(output / "anchor-silhouettes.jpg", quality=93)
    return (corrected, [primary.take(mask) for mask in memberships],
            [corrected.take(mask) for mask in memberships], rows)


def guard_patch(layer, references, accepted, terrain):
    keep = np.ones(len(layer), bool)
    for camera, original in references:
        uv, z = camera.project(layer.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        depth = original.depth[y, x]
        protected = inside & (z > .03) & original.supported[y, x]
        clearance = np.maximum(.10, (.018 if terrain else .028) * depth)
        keep &= ~(protected & (z < depth - clearance))
    if len(accepted) and keep.any():
        indexes = np.flatnonzero(keep)
        duplicate, _ = cKDTree(accepted.means).query(layer.means[indexes], distance_upper_bound=.062, workers=4)
        keep[indexes] &= ~np.isfinite(duplicate)
    return layer.take(keep)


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


def protected_subjects(renderer, subjects, camera, view):
    protected = np.zeros(view.alpha.shape, bool)
    for part in subjects:
        alpha, z = screen_subject(renderer, part, camera)
        solid = largest((alpha >= .75) & (z > .15)
                        & (abs(z-view.depth) <= np.maximum(.24, .06*view.depth)))
        protected |= expand(solid, 11)
    return protected

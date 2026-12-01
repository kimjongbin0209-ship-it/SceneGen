"""Estimate and blend color agreement across registered RGB-D observations."""

from dataclasses import replace

import cv2
import numpy as np

from .alignment import neighbors
from .geometry import pixels_at
from .masks import expand, nearest, smoothstep
from .rendering import stable


def visible_pixels(camera, reference, points, *, relative=.032, absolute=.22):
    uv, z = camera.project(points)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    agreement = abs(z - reference.depth[y, x]) <= np.maximum(absolute, relative*z)
    valid = inside & (z > .15) & stable(reference)[y, x] & agreement
    return uv, xy, valid


def to_lab(rgb):
    return cv2.cvtColor(rgb.astype("f4") / 255., cv2.COLOR_RGB2LAB)


def to_rgb(lab):
    rgb = cv2.cvtColor(lab.astype("f4"), cv2.COLOR_LAB2RGB)
    return np.rint(255 * rgb.clip(0, 1)).astype("u1")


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

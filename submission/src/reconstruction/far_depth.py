"""Depth corrections applied to the aligned panorama depth before it is lifted.

Monocular metric depth compresses distant scenery into a few tens of metres, so a
forward-moving camera magnifies the whole view like a zoom. `push_far` subtracts a
constant from disparity (the shift that affine-invariant depth leaves free) to move far
content back. Applied pixel by pixel, that remap also stretches every object along the
view ray: thickness grows by d ln z'/d ln z while width only grows by z'/z. With
`shape`, the remap is computed on an edge-preserving base depth and the local relief
around it is kept, so objects move back whole instead of being stretched.
`snap_edges` moves the blended depth on silhouettes to one side or the other, so edge
pixels do not hang between an object and its background as streaks.
"""
import cv2
import numpy as np


def disparity_shift(depth, setting):
    """The per-depth remap z -> z' of `push_far`, without the cap and before rescaling."""
    near, far = np.percentile(depth, 5), np.percentile(depth, 99.5)
    if isinstance(setting, dict):
        ratio = setting["median_ratio"]
        shift = (ratio/np.percentile(depth, 50) - 1./near)/(ratio - 1.)
        floor = 1e-4
    else:
        shift = setting/far
        floor = .25*(1-setting)/far
    return near, lambda z: 1./np.maximum(1./z-shift, floor)


def capped_slope(shifted, near, lo, hi, max_slope):
    """Same remap with its log-log slope clipped, anchored at `near`; returns ln z -> ln z'."""
    grid = np.linspace(lo, hi, 4096)
    target = np.log(shifted(np.exp(grid)))
    slope = np.clip(np.gradient(target, grid), 1., max_slope)
    curve = np.concatenate(([0.], np.cumsum(.5*(slope[1:]+slope[:-1])*np.diff(grid))))
    curve += np.log(near) - np.interp(np.log(near), grid, curve)
    return lambda l: np.interp(l, grid, curve)


def log_bilateral(log_depth, sigma_px, sigma_range, step=None, down=4):
    """Edge-preserving smoothing of ln depth, by blurring range slices (Durand and Dorsey).

    Each slice is blurred at 1/`down` resolution; the slices are smooth, so upsampling
    them loses nothing, and the slicing itself uses the full-resolution depth.
    """
    step = step or sigma_range/2
    levels = np.arange(log_depth.min(), log_depth.max()+step, step)
    out = np.zeros_like(log_depth)
    position = (log_depth-levels[0])/step
    index = np.clip(position.astype(int), 0, len(levels)-2)
    frac = (position-index).astype("f4")
    h, w = log_depth.shape
    small = (max(1, w//down), max(1, h//down))
    sigma = sigma_px/down
    ksize = int(6*sigma) | 1
    blur = lambda x: cv2.GaussianBlur(cv2.resize(x, small, interpolation=cv2.INTER_AREA), (ksize, ksize), sigma, borderType=cv2.BORDER_REFLECT)
    for k, level in enumerate(levels):
        near = (index == k) | (index == k-1)
        if not near.any():
            continue
        weight = np.exp(-.5*((log_depth-level)/sigma_range)**2).astype("f4")
        num, den = blur(weight*log_depth), blur(weight)
        value = cv2.resize(np.where(den > 1e-6, num/np.maximum(den, 1e-6), level).astype("f4"), (w, h), interpolation=cv2.INTER_LINEAR)
        share = np.where(index == k, 1-frac, frac)
        out[near] += (share*value)[near]
    return out


def snap_edges(depth, radius=2, jump=.25):
    """Move pixels whose neighbourhood spans a depth jump to the nearer side of the jump."""
    log_depth = np.log(depth).astype("f4")
    kernel = np.ones((2*radius+1, 2*radius+1), np.uint8)
    lo, hi = cv2.erode(log_depth, kernel), cv2.dilate(log_depth, kernel)
    edge = hi-lo > jump
    side = np.where(log_depth-lo < hi-log_depth, lo, hi)
    return np.exp(np.where(edge, side, log_depth)).astype("f4"), edge


def push_far(depth, setting, cap=140.):
    """Move far content back; `setting` is alpha, {"median_ratio": R}, or either plus "shape".

    alpha moves the 99.5th percentile back by 1/(1 - alpha); {"median_ratio": R} puts the
    median R times farther than the 5th percentile, for vistas whose midground the depth
    model places too close. Both keep the near 5th percentile where it was and cap below
    the renderer's far plane. A dict may add
      "alpha": the alpha form inside a dict,
      "shape": {"sigma_px", "range"} to remap an edge-preserving base and keep local relief,
      "max_slope": clip the log-log slope of the remap so ramps stretch at most this much.
    """
    if isinstance(setting, dict) and "alpha" in setting:
        core = setting["alpha"]
    elif isinstance(setting, dict) and "median_ratio" in setting:
        core = {"median_ratio": setting["median_ratio"]}
    else:
        core = setting
    near, shifted = disparity_shift(depth, core)
    extra = isinstance(setting, dict) and ("shape" in setting or "max_slope" in setting)
    if not extra:
        return np.minimum(shifted(depth)*near/shifted(np.float64(near)), cap).astype("f4")
    log_depth = np.log(depth).astype("f4")
    remap = capped_slope(shifted, near, float(log_depth.min()), float(log_depth.max()), setting.get("max_slope", 1e6))
    shape = setting.get("shape")
    if shape:
        base = log_bilateral(log_depth, shape.get("sigma_px", 32), shape.get("range", .15))
        out = remap(base) + (log_depth-base)
    else:
        out = remap(log_depth)
    return np.minimum(np.exp(out), cap).astype("f4")

"""Learn local source-depth uncertainty, then test only physically plausible wall intersections."""

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_fusion as bench
from .hypersim_side_alignment import triplet
from .hypersim_visibility import view
from .hypersim_wall_guard import OUT
from .keyframe_mask import optical_center


def bins(depth, rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    texture = np.sqrt(np.maximum(0, cv2.blur(gray**2, (9, 9)) - cv2.blur(gray, (9, 9)) ** 2))
    valid = np.isfinite(depth) & (depth > 0.3)
    raw = np.where(valid, depth, 0).astype(np.float32)
    ker = np.ones((7, 7), np.uint8)
    edge = cv2.dilate(raw, ker) / np.maximum(
        0.05, cv2.erode(np.where(valid, raw, 200).astype(np.float32), ker)
    )
    return (
        np.digitize(raw, [2, 4, 8]) * 12
        + np.digitize(edge, [1.05, 1.15, 1.4]) * 3
        + np.digitize(texture, [0.015, 0.06])
    )


def fit():
    values = []
    regions = []
    for _, sp, s, i, p, r in rig.routes("training"):
        t = triplet(sp, s, i, p, r)
        with np.load(bench.FRAMES / s / f"{i:04}.npz") as f:
            _, _, gt = view(f, 0)
        z = t["sz"]
        ok = np.isfinite(gt) & np.isfinite(z) & (gt > 0.3) & (z > 0.3)
        regions.append(bins(z, t["src_rgb"])[ok])
        values.append(np.log(gt[ok] / z[ok]))
    regions = np.concatenate(regions)
    vals = np.concatenate(values)
    quantiles = np.array([0.5, 0.7, 0.85])
    global_q = np.quantile(vals, quantiles)
    table = []
    for j in range(48):
        samples = vals[regions == j]
        n = len(samples)
        local = np.quantile(samples, quantiles) if n else global_q
        table.append(np.maximum(0, (n * local + 1024 * global_q) / (n + 1024)))
    np.savez(
        OUT / "wall-envelope.npz", table=table, quantiles=quantiles, counts=np.bincount(regions, minlength=48)
    )


def clearances(t, z, table):
    idx = bins(t["sz"], t["src_rgb"])
    ub = np.maximum(t["sz"], 0.03)[..., None] * np.exp(table[idx])
    out = np.full((*z.shape, table.shape[1]), -10, np.float32)
    m = np.isfinite(z)
    rays = t["a"].rays()[m] * z[m, None]
    origin = optical_center(t["a"])
    margin = np.full((len(rays), table.shape[1]), 3.0)
    for shift in (1.0, 1.025, 1.05, 1.09):
        _, xy, zs, inside = rig.point_lookup(t["s"], origin + shift * rays)
        u, v = xy.T
        ref = ub[v, u]
        gap = np.log(np.maximum(zs[:, None], 0.03) / np.maximum(ref, 0.03))
        margin = np.minimum(margin, np.where(inside[:, None] & np.isfinite(ref), gap, 3))
    out[m] = margin
    return out


if __name__ == "__main__":
    fit()

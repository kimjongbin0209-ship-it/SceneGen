"""CPU reference for harbor coverage checks when the CUDA rasterizer is occupied."""

import numpy as np

from .metrics import ALPHA
from .town_memory import Projection, composite


def fragments(cloud, camera, *, far=200.0):
    """Return pixel, original splat ID, depth and alpha before compositing."""
    w, h = camera.width, camera.height
    uv, z = camera.project(cloud.means)
    active = np.flatnonzero((z > 0.03) & (z < far))
    pts = uv[active]
    depth = z[active]
    k = camera.intrinsic
    j = np.zeros((len(active), 2, 3))
    j[:, 0, 0], j[:, 1, 1] = k[0, 0] / depth, k[1, 1] / depth
    slope = np.clip(pts - k[:2, 2], [-0.65 * w, -0.65 * h], [0.65 * w, 0.65 * h])
    j[:, :, 2] = -slope / depth[:, None]
    j = j @ camera.world_to_camera[:, :3]
    cov = j @ cloud.covars[active] @ j.swapaxes(1, 2) + 0.3 * np.eye(2)
    inverse = np.linalg.inv(cov)
    rad = np.ceil(3.34 * np.sqrt(np.diagonal(cov, axis1=1, axis2=2)))
    xy0 = np.clip(np.floor(pts - rad).astype(int), [0, 0], [w, h])
    xy1 = np.clip(np.ceil(pts + rad).astype(int), [0, 0], [w, h])
    splats, pixels, alphas = [], [], []
    for start in range(0, len(active), 256):
        sl = slice(start, start + 256)
        sizes = xy1[sl] - xy0[sl]
        counts = sizes.prod(axis=1)
        ids = np.repeat(np.arange(len(counts)), counts)
        if not len(ids):
            continue
        local = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
        x = local % sizes[ids, 0] + xy0[sl][ids, 0]
        y = local // sizes[ids, 0] + xy0[sl][ids, 1]
        ids += start
        dx, dy = x + 0.5 - pts[ids, 0], y + 0.5 - pts[ids, 1]
        conic = inverse[ids]
        power = 0.5 * (conic[:, 0, 0] * dx * dx + conic[:, 1, 1] * dy * dy) + conic[:, 0, 1] * dx * dy
        alpha = np.minimum(0.999, cloud.opacity[active[ids]] * np.exp(-power))
        keep = alpha >= 1 / 255.0
        pixels.append((y[keep] * w + x[keep]).astype(np.int32))
        splats.append(ids[keep].astype(np.int32))
        alphas.append(alpha[keep].astype(np.float32))
    if not pixels or not any(len(p) for p in pixels):
        return (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0), np.empty(0, np.float32))
    px, ids, alpha = map(np.concatenate, (pixels, splats, alphas))
    return px, active[ids], depth[ids], alpha


def render(cloud, camera, *, far=200.0, samples=None):
    w, h = camera.width, camera.height
    px, ids, depth, a = fragments(cloud, camera, far=far) if samples is None else samples
    rgb = np.zeros((h * w, 3), np.float32)
    total = np.zeros(h * w, np.float32)
    front = np.zeros(h * w, np.float32)
    if len(px):
        order = np.lexsort((ids, depth, px))
        px, ids, depth, a = px[order], ids[order], depth[order], a[order].astype(float)
        split = np.r_[0, np.flatnonzero(np.diff(px)) + 1]
        n = np.diff(np.r_[split, len(px)])
        prefix = np.r_[0.0, np.cumsum(np.log1p(-a))]
        trans = np.exp(prefix[:-1] - np.repeat(prefix[split], n))
        weights = a * trans
        # gsplat terminates before applying the sample that crosses 1e-4.
        weights[trans * (1 - a) <= 1e-4] = 0.0
        observed = px[split]
        opacity = np.add.reduceat(weights, split)
        total[observed] = opacity
        rgb[observed] = np.add.reduceat(weights[:, None] * cloud.rgb[ids], split, axis=0)
        front[observed] = np.add.reduceat(weights * depth, split) / np.maximum(opacity, 1e-12)
        crossing = (trans > 0.5) & (trans * (1 - a) <= 0.5) & (weights > 0.0)
        front[px[crossing]] = depth[crossing]
    rgb, total, front = rgb.reshape(h, w, 3), total.reshape(h, w), front.reshape(h, w)
    return Projection(composite(rgb, total, camera), front, total, (total >= ALPHA) & (front > 0.03))

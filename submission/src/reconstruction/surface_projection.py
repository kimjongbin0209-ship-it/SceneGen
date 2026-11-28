"""Depth-continuous triangle reprojection for historical RGB-D surfaces."""

import numpy as np
from pose_selection.maps import CELL_METERS


def raster_surface(depth, labels, ref, target, *, max_stretch=None):
    """Z-buffer a piecewise triangular source surface sampled at target pixel centers."""
    world = ref.pose.center * CELL_METERS + ref.rays() * np.where(np.isfinite(depth), depth, 0.)[..., None]
    uv, z = target.project(world.reshape(-1, 3))
    index = np.arange(depth.size).reshape(depth.shape)
    a, b, c, d = (index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:])
    tri = np.concatenate([np.stack(t, axis=-1).reshape(-1, 3) for t in ((a, b, d), (a, d, c))])
    src_z = depth.ravel()[tri]
    good = np.isfinite(src_z).all(1) & (src_z.min(1) > 0.03) & (z[tri].min(1) > 0.03)
    good &= np.ptp(src_z, axis=1) <= np.maximum(0.04, 0.055 * src_z.min(1))
    if labels is not None:
        src_label = labels.ravel()[tri]
        good &= (src_label == src_label[:, :1]).all(1)
    triangles = tri[good]
    if max_stretch is not None and len(triangles):
        # Compare signed target area with a fronto-parallel source pixel at the
        # same depth. A folded or greatly stretched triangle bridges a depth edge.
        projected = uv[triangles]
        ab, ac = projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0]
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        src = depth.ravel()[triangles].mean(axis=1)
        dst = z[triangles].mean(axis=1)
        target_center = target.pose.center * CELL_METERS
        advance = (ref.world_to_camera[:, :3] @ target_center + ref.world_to_camera[:, 3])[2]
        focal_ratio = np.linalg.det(target.intrinsic) / np.linalg.det(ref.intrinsic)
        nominal = focal_ratio * (src / dst)**3 * np.abs(1. - advance / src)
        triangles = triangles[(area > 0) & (area <= max_stretch * nominal)]
    width, height = target.width, target.height
    zbuffer = np.full(width * height, np.inf)
    output = np.full(width * height, -1, dtype=np.int32) if labels is not None else None
    tolerance = 1e-7
    for first in range(0, len(triangles), 256):
        vertices = triangles[first : first + 256]
        pts = uv[vertices]
        lo = np.maximum(0, np.ceil(pts.min(1) - tolerance)).astype(np.int64)
        hi = np.minimum([width - 1, height - 1], np.floor(pts.max(1) + tolerance)).astype(np.int64)
        extent = np.maximum(hi - lo + 1, 0)
        counts = extent.prod(axis=1)
        ids = np.repeat(np.arange(len(pts)), counts)
        if not ids.size:
            continue
        local = np.arange(ids.size) - np.repeat(counts.cumsum() - counts, counts)
        x = lo[ids, 0] + local % extent[ids, 0]
        y = lo[ids, 1] + local // extent[ids, 0]
        ax, ay = pts[:, 0].T
        bx, by = (pts[:, 1] - pts[:, 0]).T
        cx, cy = (pts[:, 2] - pts[:, 0]).T
        det = bx * cy - by * cx
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((x - ax[ids]) * cy[ids] - (y - ay[ids]) * cx[ids]) / det[ids]
            v = ((y - ay[ids]) * bx[ids] - (x - ax[ids]) * by[ids]) / det[ids]
        interior = (abs(det[ids]) > 1e-10) & (u >= -tolerance) & (v >= -tolerance) & (u + v <= 1 + tolerance)
        ids, u, v = ids[interior], u[interior], v[interior]
        pixel = (y * width + x)[interior]
        depths = z[vertices[ids]]
        hit = 1 / ((1 - u - v) / depths[:, 0] + u / depths[:, 1] + v / depths[:, 2])
        closer = hit < zbuffer[pixel]
        ids, pixel, hit = ids[closer], pixel[closer], hit[closer]
        np.minimum.at(zbuffer, pixel, hit)
        if labels is not None:
            best = hit == zbuffer[pixel]
            output[pixel[best]] = labels.ravel()[vertices[ids[best], 0]]
    return (output.reshape(height, width) if output is not None else None), zbuffer.reshape(height, width)

"""Sample independent signed depth evidence along each eligible camera ray."""

import argparse
import time

import numpy as np

from . import hypersim_fusion as bench
from . import hypersim_layered_fusion as layered
from .harbor_wall_stereo import projections
from .hypersim_commit_routes import OUT, extra_rows, heldout_rows
from .hypersim_layered_views import rows
from .keyframe_mask import optical_center


def context(cameras, source_depth, side_depths, y, x, z):
    source, target, *sides = cameras
    points = optical_center(target) + target.rays()[y, x] * z[:, None]
    _, pix, zs, inside = projections(source, points)
    # The source depth discontinuity can support a farther layer across a nearby occluder.
    offset = np.array(
        [
            (dx, dy)
            for r in (3, 10, 24)
            for dx, dy in ((-r, 0), (r, 0), (0, -r), (0, r), (-r, -r), (r, -r), (-r, r), (r, r))
        ]
    )
    h, w = source_depth.shape
    u, v = (pix[:, None, :] + offset[None, :, :]).transpose(2, 0, 1)
    ok = inside[:, None] & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    observed = source_depth[v.clip(0, h - 1), u.clip(0, w - 1)]
    ok &= np.isfinite(observed) & (observed > 0.3)
    delta = np.log(np.maximum(observed, 0.001) / np.maximum(zs[:, None], 0.001))
    delta = np.where(ok, delta, 0)
    signals = []
    for j in range(3):
        region = slice(8 * j, 8 * j + 8)
        ds, mask = delta[:, region], ok[:, region]
        signals += [np.where(mask, abs(ds), 3).min(1), np.where(mask, ds, -3).max(1)]
    for cam, depth in zip(sides, side_depths, strict=True):
        _, p, cz, inside = projections(cam, points)
        measured = depth[p[:, 1], p[:, 0]]
        valid = inside & np.isfinite(measured) & (measured > 0.3)
        signals.append(np.where(valid, np.log(np.maximum(cz, 0.001) / np.maximum(measured, 0.001)), 3))
    return np.clip(np.stack(signals, 1), -3, 3).astype(np.float16)


def path(group, s, i):
    return OUT / "context" / group / s / f"{i:04}.npz"


def extract(group, s, i, folder, *, destination=None):
    dest = path(group, s, i) if destination is None else destination
    if dest.exists():
        return
    old, rgb, _, cams = bench.cameras(s, i)
    source = bench.old_depth(group, s, i, rgb)
    sides = []
    for j in (1, 2):
        with np.load(folder / f"depth-{j}.npz") as d:
            sides.append(d["z"])
    with np.load(folder / "ranking.npz") as d:
        valid = layered.eligible(d["features"].astype(np.float32), d["allowed"], "surface")
        rr, cc = np.nonzero(valid)
        y, x, z = d["y"][rr], d["x"][rr], d["depth"][rr, cc]
    parts = [
        context([old, *cams], source, sides, y[j : j + 16384], x[j : j + 16384], z[j : j + 16384])
        for j in range(0, len(y), 16384)
    ]
    values = np.concatenate(parts) if parts else np.empty((0, 8), np.float16)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, values=values, indices=np.flatnonzero(valid).astype(np.int32), shape=valid.shape)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    pending = list(heldout_rows()) if args.holdout else list(rows()) + list(extra_rows())
    while pending:
        for item in pending.copy():
            if (item[3] / "ranking.npz").exists():
                extract(*item)
                pending.remove(item)
        if not args.wait:
            break
        if pending:
            time.sleep(5)

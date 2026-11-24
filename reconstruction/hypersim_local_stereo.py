"""Estimate co-visibility evidence and local depth scales without target observations."""

import argparse

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_fusion as bench
from .hypersim_side_alignment import raster, triplet
from .hypersim_wall_guard import OUT
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb

# Metric hypotheses relative to the original per-view DA3 prediction.
FACTORS = np.geomspace(0.45, 3.0, 31).astype(np.float32)


def photo(rgb):
    color = rgb.astype(np.float32) / 255
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    low = cv2.blur(gray, (9, 9))
    texture = np.sqrt(np.maximum(0, cv2.blur(gray**2, (9, 9)) - low**2))
    return color, (gray - low).clip(-0.20, 0.20), texture


def warp_at(cam, other, rays):
    rot = other.world_to_camera[:, :3]
    q = (rays @ rot.T @ other.intrinsic.T).astype(np.float32)
    t = ((rot @ optical_center(cam) + other.world_to_camera[:, 3]) @ other.intrinsic.T).astype(np.float32)

    def project(depth):
        h = q * depth[..., None] + t
        uv = h[..., :2] / np.maximum(h[..., 2:], 0.001)
        valid = (
            (h[..., 2] > 0.3)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < other.width - 1)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < other.height - 1)
        )
        return uv, valid, h[..., 2]

    return project


def sample(field, uv):
    return cv2.remap(
        field,
        np.nan_to_num(uv, nan=-2.0).clip(-1e4, 1e4),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def sweep(cam, rgb, raw, references):
    """A and D independently match reference B/C and the original source. Neither fits to the other."""
    color, detail, texture = photo(rgb)
    z = np.where(np.isfinite(raw), raw, 0)
    rays = cam.rays()
    costs = []
    for other, image, source_depth in references:
        rc, rd, _ = photo(image)
        project = warp_at(cam, other, rays)
        volume = []
        for f in FACTORS:
            uv, ok, rz = project(z * f)
            ok &= z > 0.3
            if source_depth is not None:
                surface = sample(source_depth, uv)
                ok &= np.isfinite(surface) & (abs(rz - surface) < np.maximum(0.10, 0.12 * surface))
            col = np.abs(color - sample(rc, uv)).mean(2)
            cost = 0.50 * col.clip(0, 0.30) + np.abs(detail - sample(rd, uv)).clip(0, 0.18)
            count = cv2.blur(ok.astype(np.float32), (9, 9))
            avg = cv2.blur(np.where(ok, cost, 0), (9, 9)) / np.maximum(count, 1e-5)
            volume.append(np.where((count > 0.8) & ok, avg, 0.50))
        costs.append(np.stack(volume))
    # Two agreeing references or an independently observed source surface.
    b, c, s = costs
    cost = np.minimum(0.5 * (b + c), s + 0.008)
    idx = np.argmin(cost, axis=0)
    best = np.take_along_axis(cost, idx[None], axis=0)[0]
    alternatives = abs(np.arange(len(FACTORS))[:, None, None] - idx) > 2
    gap = np.where(alternatives, cost, 0.5).min(0) - best
    strong = (best < 0.085) & (gap > 0.0025) & (texture > 0.011) & (idx > 0) & (idx < len(FACTORS) - 1)
    return np.log(FACTORS[idx]), strong, best, gap, texture


def local_field(raw, condition, match):
    """Robust, normalized local regression of log scale using observations and distinctive stereo patches."""
    obs, edit, _ = condition
    delta, strong, _, gap, texture = match
    valid = np.isfinite(raw) & (raw > 0.3)
    locked = obs.supported & ~edit & valid & np.isfinite(obs.depth) & (obs.depth > 0.3)
    wt = np.where(strong & valid, np.minimum(gap / 0.015, 1) * np.minimum(texture / 0.035, 1), 0)
    wt = np.where(locked, 2, wt).astype(np.float32)
    target = np.where(locked, np.log(np.maximum(obs.depth, 0.01) / np.maximum(raw, 0.01)), delta)
    target = np.nan_to_num(target).clip(-1, 1.2).astype(np.float32)

    def smooth(x):
        return cv2.GaussianBlur(x, (0, 0), 13) + 0.25 * cv2.GaussianBlur(x, (0, 0), 32)

    weights = smooth(wt)
    estimate = smooth(wt * target) / np.maximum(weights, 1e-6)
    robust = wt * np.minimum(1, 0.14 / np.maximum(abs(target - estimate), 0.001))
    support = smooth(robust)
    offset = smooth(robust * target) / (support + 0.012)
    scale = np.exp(offset).astype(np.float32)
    return (raw * scale).astype(np.float32), scale, support


def descriptors(t):
    """Pre-alignment classifier input from raw depths, silhouettes and image appearance."""
    cam, side = t["a"], t["d"]
    ac, _, at = photo(t["ca"])
    dc, _, dt = photo(t["cd"])
    A, D = t["A"][0], t["D"][0]
    raw = t["za"]
    valid = np.isfinite(raw) & (raw > 0.3)
    rays = cam.rays()
    forward = warp_at(cam, side, rays)
    out = [
        np.log(np.maximum(np.nan_to_num(raw), 0.05)),
        at,
        A.supported.astype(float),
        cv2.distanceTransform((~A.supported).astype(np.uint8), cv2.DIST_L2, 5) / 60,
    ]
    # An A z-buffer predicts which target surfaces could hide one another in D.
    envelope = raster(side, optical_center(cam) + rays[valid] * raw[valid, None])
    envelope = cv2.erode(envelope, np.ones((3, 3), np.uint8))
    ac = cv2.blur(ac, (7, 7))
    dc = cv2.blur(dc, (7, 7))

    def gap(projected, surface, ok):
        known = ok & np.isfinite(surface)
        ratio = np.maximum(projected, 0.03) / np.where(known, np.maximum(surface, 0.03), 1.0)
        return np.where(known, np.log(ratio), 3)

    for factor in (0.7, 1.0, 1.4, 2.0):
        uv, inside, z = forward(np.nan_to_num(raw) * factor)
        x = np.rint(uv[..., 0]).astype(int).clip(0, side.width - 1)
        y = np.rint(uv[..., 1]).astype(int).clip(0, side.height - 1)
        dense = t["zd"][y, x]
        near = envelope[y, x]
        known = D.depth[y, x]

        out.extend(
            [
                inside,
                gap(z, dense, inside),
                gap(z, near, inside),
                gap(z, known, inside & D.supported[y, x]),
                abs(ac - dc[y, x]).mean(2),
                dt[y, x],
            ]
        )
    return np.nan_to_num(np.stack(out, 2), posinf=3, neginf=-3).clip(-5, 5).astype(np.float32)


def prepare(group):
    routes = rig.routes("training" if group == "train" else "ranked")
    for g, sp, s, i, p, r in routes:
        if g != group:
            continue
        dest = OUT / g / s / f"{i:04}"
        dest.mkdir(parents=True, exist_ok=True)
        t = triplet(sp, s, i, p, r)
        _, _, _, cams = bench.cameras(s, i)
        refs = [(cams[j], read_rgb(p / f"used-{j}.png"), None) for j in (1, 2)] + [
            (t["s"], t["src_rgb"], t["sz"])
        ]
        features = descriptors(t)
        mats = {}
        for label, cam, z, rgb, cond in (
            ("A", t["a"], t["za"], t["ca"], t["A"]),
            ("D", t["d"], t["zd"], t["cd"], t["D"]),
        ):
            match = sweep(cam, rgb, z, refs)
            adjusted, scale, support = local_field(z, cond, match)
            mats[label] = adjusted
            mats["scale" + label] = scale
            mats["support" + label] = support
            mats["strong" + label] = match[1]
        # Compute the per-ray outcome for all A edits. Inference applies the predicted
        # co-visibility mask before any resulting point is eligible for fusion.
        edit = t["A"][1] & ~t["A"][0].supported
        for prefix, za, zd in (("raw", t["za"], t["zd"]), ("local", mats["A"], mats["D"])):
            z, _, steps = old.fuse(t["a"], za, t["ca"], t["d"], zd, t["cd"], t["D"][1], edit, t["s"], t["sz"])
            mats[prefix] = z
            mats[prefix + "_cycle"] = steps["reciprocal"]
            mats[prefix + "_agree"] = steps["depth_agreement"]
        np.savez_compressed(dest / "local.npz", **mats, features=features.astype(np.float16))
        print("local stereo", g, s, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("train", "validation", "test", "reserve"))
    prepare(p.parse_args().group)

"""Depth-independent, reciprocal epipolar patch tracks for the warehouse training views."""

import json
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from . import harbor_camera_coverage as coverage
from .harbor_dense_capture import EVIDENCE, write_json
from .harbor_dense_fusion import Bank
from .harbor_map_patrol import camera
from .harbor_surface_audit import ROOT
from .keyframe_mask import optical_center

# All distances are in metres and all correspondence thresholds in rectified pixels.
WIDTH, HEIGHT, FOCAL = 384, 216, 210.0
RADIUS = 5
NCC = 0.84
MARGIN = 0.06


def bounds():
    layout = json.loads(coverage.PLAN.read_text())["map"]
    box = next(b for b in layout["buildings"] if b["id"] == "quay-warehouse")
    x0, z0, x1, z1 = box["footprint_m"]
    with np.load(EVIDENCE / "anchor.npz") as f:
        cam = camera(f["pose"])
        ok = f["region"] & np.isfinite(f["depth"]) & (f["depth"] > 0.2)
        xyz = optical_center(cam) + cam.rays()[ok] * f["depth"][ok, None]
    lo, hi = np.percentile(xyz, [2, 98], axis=0)
    # The map is an outline. Include the archived front-camera warehouse region and a margin.
    return np.minimum(lo, [x0, 0, z0]) - [1.2, 0.25, 1.2], np.maximum(
        hi, [x1, box["height_m"], z1]
    ) + [1.2, 0.4, 1.2]


def ray_interval(eye, rays, lo, hi):
    tiny = abs(rays) < 1e-9
    v = np.where(tiny, 1, rays)
    a = (lo - eye) / v
    b = (hi - eye) / v
    near = np.maximum(np.where(tiny, -np.inf, np.minimum(a, b)).max(-1), 0.8)
    far = np.minimum(np.where(tiny, np.inf, np.maximum(a, b)).min(-1), 32.0)
    inside = (far > near) & ~(tiny & ((eye < lo) | (eye > hi))).any(-1)
    return near, far, inside


def rectification(a, b, focus):
    left, right = optical_center(a), optical_center(b)
    direction = right - left
    baseline = np.linalg.norm(direction)
    if baseline < 0.7 or abs(direction[1]) > 1e-4:
        raise ValueError("Expected translated cameras at one height")
    horizontal = direction / baseline
    down = np.array([0.0, -1.0, 0.0])
    forward = np.cross(horizontal, down)
    if (focus - (left + right) / 2) @ forward <= 0:
        return None
    rot = np.stack([horizontal, down, forward])
    mid = rot @ (focus - (left + right) / 2)
    if mid[2] <= 0.66 * np.linalg.norm(mid):
        return None
    k = np.array(
        [
            [FOCAL, 0, (WIDTH - 1) / 2 - FOCAL * mid[0] / mid[2]],
            [0, FOCAL, (HEIGHT - 1) / 2 - FOCAL * mid[1] / mid[2]],
            [0, 0, 1.0],
        ]
    )
    return k, rot, baseline


def warp(cam, rgb, k, rot, rays):
    h = k @ rot @ cam.world_to_camera[:, :3].T @ np.linalg.inv(cam.intrinsic)
    im = cv2.warpPerspective(rgb, h, (WIDTH, HEIGHT))
    mask = cv2.warpPerspective(
        np.ones(rgb.shape[:2], "u1"), h, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST
    )
    mask[rays @ cam.world_to_camera[2, :3] <= 0.05] = 0
    mask = cv2.erode(
        mask,
        np.ones((2 * RADIUS + 3, 2 * RADIUS + 3), "u1"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return im, cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), mask.astype(bool), np.linalg.inv(h)


def search(src, dst, valid, x, y, lo, hi, shift=0):
    y2 = y + shift
    rad = RADIUS
    lo = max(rad, int(lo))
    hi = min(WIDTH - rad - 1, int(hi))
    if lo + 5 > hi or y2 < rad or y2 >= HEIGHT - rad:
        return None, "outside"
    patch = src[y - rad : y + rad + 1, x - rad : x + rad + 1]
    if patch.shape != (2 * rad + 1, 2 * rad + 1) or patch.std() < 6:
        return None, "low_texture"
    stripe = dst[y2 - rad : y2 + rad + 1, lo - rad : hi + rad + 1]
    cc = cv2.matchTemplate(stripe, patch, cv2.TM_CCOEFF_NORMED)[0]
    cc[~valid[y2, lo : hi + 1]] = -2
    if cc.max() < -1:
        return None, "outside"
    j = int(cc.argmax())
    best = float(cc[j])
    if best < NCC:
        return None, "no_similar_patch"
    others = cc.copy()
    others[max(0, j - 3) : j + 4] = -2
    if best - float(others.max()) < MARGIN:
        return None, "ambiguous"
    off = 0.0
    if 0 < j < len(cc) - 1 and min(cc[j - 1], cc[j + 1]) > 0:
        den = 2 * best - cc[j - 1] - cc[j + 1]
        if den > 1e-6:
            off = float(np.clip(0.5 * (cc[j + 1] - cc[j - 1]) / den, -0.5, 0.5))
    return (lo + j + off, best), "ok"


def view_pairs(bank, lo, hi):
    focus = (lo + hi) / 2
    # Include views facing either the mapped warehouse or either end of its front-camera extent.
    targets = np.array([focus[[0, 2]], [lo[0] + 1, hi[2] - 1], [hi[0] - 1, lo[2] + 1]])
    selections = {}
    for s, p in enumerate(bank.centers):
        if np.linalg.norm(p - focus[[0, 2]]) > 22:
            continue
        aim = np.degrees(np.arctan2(targets[:, 1] - p[1], targets[:, 0] - p[0]))
        yaws = bank.poses[8 * s : 8 * s + 8, 2]
        selections[s] = (
            np.unique(np.argmin(abs((yaws[:, None] - aim + 180) % 360 - 180), axis=0))
            + 8 * s
        )
    for a, b in combinations(selections, 2):
        if not 0.7 < np.linalg.norm(bank.centers[a] - bank.centers[b]) <= 11:
            continue
        for i in selections[a]:
            for j in selections[b]:
                yield int(i), int(j)


def pair_tracks(bank, i, j, lo, hi):
    focus = (lo + hi) / 2
    for left, right in [(i, j), (j, i)]:
        cfg = rectification(bank.cameras[left], bank.cameras[right], focus)
        if cfg is not None:
            break
    else:
        return [], Counter()
    k, rot, baseline = cfg
    cams = [bank.cameras[s] for s in (left, right)]
    eyes = [optical_center(c) for c in cams]
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    rays = np.stack((xx, yy, np.ones_like(yy)), -1) @ np.linalg.inv(k).T @ rot
    nr, fr, inside = ray_interval(eyes[0], rays, lo, hi)
    if inside.sum() < 150:
        return [], Counter()
    images = [
        warp(c, bank.color[s], k, rot, rays)
        for c, s in zip(cams, (left, right), strict=True)
    ]
    (rgb, gray, vm, _), (rgb2, other, vm2, _) = images
    area = inside & vm
    if area.sum() < 150 or vm2.sum() < 150:
        return [], Counter()
    key = cv2.goodFeaturesToTrack(
        gray, 380, 0.009, 5, mask=area.astype("u1"), blockSize=5
    )
    if key is None:
        return [], Counter()
    # Include textured edges between keypoints. A straight stripe still must have a unique disparity.
    grad = abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy, gx = np.where(area & (yy % 9 == 4) & (xx % 9 == 4) & (grad > 36))
    pixels = np.unique(
        np.vstack((np.rint(key.reshape(-1, 2)).astype(int), np.c_[gx, gy])), axis=0
    )
    nr2, fr2, inside2 = ray_interval(eyes[1], rays, lo, hi)
    stats = Counter()
    tracks = []

    def match(x, y, shift):
        start = np.floor(x - FOCAL * baseline / nr[y, x]) - 3
        end = np.ceil(x - FOCAL * baseline / fr[y, x]) + 3
        found, reason = search(gray, other, vm2, x, y, start, end, shift)
        if found is None:
            return None, reason
        u, score = found
        u0 = round(u)
        y2 = y + shift
        if not inside2[y2, u0]:
            return None, "outside"
        back, reason = search(
            other,
            gray,
            vm,
            u0,
            y2,
            np.floor(u0 + FOCAL * baseline / fr2[y2, u0]) - 3,
            np.ceil(u0 + FOCAL * baseline / nr2[y2, u0]) + 3,
            -shift,
        )
        if back is None or abs((back[0] - x) - (u0 - u)) > 0.85:
            return None, "not_reciprocal"
        d = x - u
        if d <= 0.5:
            return None, "geometry"
        xyz = eyes[0] + rays[y, x] * (FOCAL * baseline / d)
        if (xyz < lo).any() or (xyz > hi).any():
            return None, "geometry"
        l, r = (xyz - e for e in eyes)
        cos = (l @ r) / (np.linalg.norm(l) * np.linalg.norm(r))
        if not 0.30 < cos < np.cos(np.deg2rad(2.5)):
            return None, "geometry"
        a = rgb[y - 2 : y + 3, x - 2 : x + 3].mean(axis=(0, 1))
        b = rgb2[y2 - 2 : y2 + 3, u0 - 2 : u0 + 3].mean(axis=(0, 1))
        if abs(a - b).mean() > 30:
            return None, "color_disagreement"
        return (*xyz, min(score, back[1]), x, y, u, y2), "matched"

    for shift, prefix in ((0, ""), (23, "control_")):
        seeds = []
        sampled = set()
        for x, y in pixels:
            if not area[y, x]:
                continue
            sampled.add((x, y))
            point, reason = match(x, y, shift)
            stats[prefix + reason] += 1
            if point is not None:
                seeds.append((x, y))
                tracks.append((left, right, *point, shift))
        # Find neighboring, independently reciprocal patches. Do not narrow disparity to a seed's depth.
        nearby = set()
        for cx, cy in seeds:
            for y in range(max(0, cy - 24) // 4 * 4, min(HEIGHT, cy + 25), 4):
                for x in range(max(0, cx - 24) // 4 * 4, min(WIDTH, cx + 25), 4):
                    if area[y, x] and (x, y) not in sampled:
                        nearby.add((x, y))
        for x, y in sorted(nearby):
            point, reason = match(x, y, shift)
            stats[prefix + "expanded_" + reason] += 1
            if point is not None:
                tracks.append((left, right, *point, shift))
    return tracks, stats


def collect():
    ROOT.mkdir(exist_ok=True)
    bank = Bank(1024, "pearson_zoom")
    lo, hi = bounds()
    rows = []
    log = []
    total = Counter()
    for t, (i, j) in enumerate(view_pairs(bank, lo, hi)):
        tracks, stats = pair_tracks(bank, i, j, lo, hi)
        if stats:
            rows.extend(tracks)
            total.update(stats)
            log.append({"views": [i, j], **dict(stats)})
        if (t + 1) % 150 == 0:
            print(t + 1, len(rows), flush=True)
    tracks = np.array(rows, dtype="f8").reshape(-1, 11)
    if not len(tracks):
        raise RuntimeError("No corroborated surface tracks")
    np.savez_compressed(
        ROOT / "tracks.npz",
        views=tracks[:, :2].astype("i4"),
        xyz=tracks[:, 2:5],
        confidence=tracks[:, 5],
        rect_uv=tracks[:, 6:10].reshape(-1, 2, 2),
        control=tracks[:, 10] != 0,
    )
    write_json(
        ROOT / "matching.json",
        {
            "volume": [lo.tolist(), hi.tolist()],
            "patch": 11,
            "ncc": NCC,
            "distinct_peak_margin": MARGIN,
            "shift_control_px": 23,
            "summary": dict(total),
            "pairs": log,
        },
    )
    print("complete", len(log), dict(total), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    collect()

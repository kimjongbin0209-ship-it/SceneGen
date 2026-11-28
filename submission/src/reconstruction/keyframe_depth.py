"""Calibrate historical monocular Z from RGB correspondences between accepted cameras."""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np

from pose_validation.geometry import View, triangulate

from .geometry import interior, pixels_at


def tracked_view(key):
    mask = interior(key.depth)
    if key.rgb_valid is not None:
        mask &= key.rgb_valid
    gray = cv2.cvtColor(key.rgb, cv2.COLOR_RGB2GRAY)
    points, descriptors = cv2.SIFT_create(nfeatures=2400).detectAndCompute(
        gray, mask.astype(np.uint8)
    )
    pixels = np.array([p.pt for p in points], float).reshape(-1, 2)
    _, unique = np.unique(pixels, axis=0, return_index=True)
    return View(
        key.camera,
        key.camera.intrinsic,
        gray.shape[::-1],
        pixels[unique],
        None if descriptors is None else descriptors[unique],
    )


def depth_tracks(a, b, va, vb):
    if min(len(va.pixels), len(vb.pixels)) < 2:
        return []
    matcher = cv2.BFMatcher()

    def ratio(first, second):
        return {
            m.queryIdx: m.trainIdx
            for m, n in matcher.knnMatch(first, second, k=2)
            if m.distance < 0.78 * n.distance
        }

    forward = ratio(va.descriptors, vb.descriptors)
    reverse = ratio(vb.descriptors, va.descriptors)
    pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if not pairs:
        return []
    i, j = np.asarray(pairs).T
    pa, pb = va.pixels[i], vb.pixels[j]
    xyz, eligible, _ = triangulate(va, vb, pa, pb)
    if not len(xyz):
        return []
    good = np.ones(len(xyz), bool)
    estimates = []
    for key, pixels in ((a, pa[eligible]), (b, pb[eligible])):
        projected, z = key.camera.project(xyz)
        uv, inside = pixels_at(pixels, key.camera)
        x, y = uv.T
        raw = key.depth[y, x]
        good &= inside & interior(key.depth)[y, x] & (z > 0.03)
        good &= np.linalg.norm(pixels - projected, axis=1) < 1.0
        scale = np.divide(z, raw, out=np.zeros_like(z), where=raw > 0.03)
        good &= (scale > 0.5) & (scale < 2.0)
        estimates.append(np.column_stack((pixels, np.log(np.maximum(scale, 1e-8)))))
    return [e[good] for e in estimates]


def calibrated_history(keys):
    if len(keys) < 2:
        return keys, [0] * len(keys)
    views = [tracked_view(key) for key in keys]
    tracks = [[] for _ in keys]
    for i, j in combinations(range(len(keys)), 2):
        pair = depth_tracks(keys[i], keys[j], views[i], views[j])
        if pair:
            tracks[i].append(pair[0])
            tracks[j].append(pair[1])
    result, used = [], []
    for key, chunks in zip(keys, tracks, strict=True):
        samples = (
            np.unique(np.concatenate(chunks), axis=0) if chunks else np.empty((0, 3))
        )
        # One source location can match two other views. Give it one vote.
        if len(samples):
            _, indices = np.unique(np.rint(samples[:, :2]), axis=0, return_index=True)
            samples = samples[indices]
        log_scale = samples[:, 2]
        if len(samples):
            center = np.median(log_scale)
            mad = np.median(np.abs(log_scale - center))
            samples = samples[np.abs(log_scale - center) <= max(0.03, 3.5 * mad)]
        grid_shape = np.array([4, 3])
        size = np.array([key.camera.width, key.camera.height])
        cells = (samples[:, :2] * grid_shape / size).astype(int).clip(0, grid_shape - 1)
        if len(samples) < 12 or len(np.unique(cells, axis=0)) < 3:
            result.append(key)
            used.append(0)
            continue
        # Shrink local scale toward the median of tracks over the whole frame.
        center = np.median(samples[:, 2])
        grid = np.full(grid_shape[::-1], center, dtype=np.float32)
        for y, x in np.ndindex(grid.shape):
            near = np.all(cells == (x, y), axis=1)
            n = int(near.sum())
            if n:
                grid[y, x] += (np.median(samples[near, 2]) - center) * n / (n + 8)
        scale = np.exp(cv2.resize(grid, tuple(size), interpolation=cv2.INTER_LINEAR))
        result.append(replace(key, depth=key.depth * scale))
        used.append(len(samples))
    return result, used

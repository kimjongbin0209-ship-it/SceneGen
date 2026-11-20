"""Input-only scale alignment and held-out track metrics for RealEstate10K."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from pose_validation.geometry import (
    MEDIAN_LIMIT_PX, MIN_OCCUPIED_CELLS, MIN_SHARED_TRACKS, P90_LIMIT_PX,
    occupied_cells, project, triangulate,
)
from .geometry import interior, nearest_observations
from .metrics import ALPHA


REFS = (0, 2, 3, 5, 6, 8, 9, 11, 12)
TESTS = (1, 4, 7, 10)
ROLES = ("M1", "E1", "C1", "M2", "E2", "C2", "M3", "E3", "C3", "M4", "E4", "C4", "M5")


@dataclass(frozen=True)
class InputPair:
    first: int
    second: int
    first_key: np.ndarray
    second_key: np.ndarray
    points: np.ndarray
    angle: np.ndarray
    first_z: np.ndarray
    second_z: np.ndarray


def input_pairs(verifier):
    pairs = {}
    for first, second in combinations(REFS, 2):
        if second - first > 6:
            continue
        a, b = verifier.view(first), verifier.view(second)
        mapping = verifier.pair(first, second)
        i = np.flatnonzero(mapping >= 0)
        j = mapping[i]
        points, eligible, angle = triangulate(a, b, a.pixels[i], b.pixels[j])
        i, j = i[eligible], j[eligible]
        uv_a, za = project(a, points)
        uv_b, zb = project(b, points)
        use = (za > 0) & (zb > 0)
        use &= np.linalg.norm(uv_a - a.pixels[i], axis=1) <= MEDIAN_LIMIT_PX
        use &= np.linalg.norm(uv_b - b.pixels[j], axis=1) <= MEDIAN_LIMIT_PX
        pairs[first, second] = InputPair(first, second, i[use], j[use], points[use], angle[use],
                                         za[use], zb[use])
    return pairs


def strongest_indices(keys, quality):
    ordered = np.argsort(-quality, kind="stable")
    _, used = np.unique(keys[ordered], return_index=True)
    return ordered[used]


def pixel_indices(pixels, shape):
    rounded = np.rint(pixels).astype(int)
    x = np.clip(rounded[:, 0], 0, shape[1] - 1)
    y = np.clip(rounded[:, 1], 0, shape[0] - 1)
    return y, x


def align_depths(verifier, pairs, depths):
    """Fit one gauge and an input-specific scale from triangulated input depth only."""
    centers, rows = {}, {}
    for i, depth in depths.items():
        observations = []
        for (a, b), pair in pairs.items():
            if i == a:
                observations.append((pair.first_key, pair.first_z, pair.angle))
            elif i == b:
                observations.append((pair.second_key, pair.second_z, pair.angle))
        keys, target_z, angles = (np.concatenate(parts) for parts in zip(*observations, strict=True))
        best = strongest_indices(keys, angles)
        y, x = pixel_indices(verifier.view(i).pixels[keys[best]], depth.shape)
        observed, target = depth[y, x], target_z[best]
        use = interior(depth)[y, x] & (observed >= 0.03) & (observed < 30)
        log_ratio = np.log(observed[use] / target[use])
        if len(log_ratio) >= 20:
            median = float(np.median(log_ratio))
            close = np.abs(log_ratio - median) <= np.log(1.5)
            if close.sum() >= 20:
                centers[i] = float(np.median(log_ratio[close]))
        rows[i] = {"eligible_tracks": int(use.sum()), "input_scale_fitted": i in centers}
    if len(centers) < 2:
        raise ValueError("Fewer than two input cameras have enough consistent triangulated depths.")
    log_scale = np.median(list(centers.values()))
    scene_scale = float(np.exp(log_scale))
    if not np.isfinite(scene_scale) or scene_scale <= 0:
        raise ValueError("Could not estimate a finite positive scene scale from the input cameras.")
    for i, depth in depths.items():
        scale = float(np.exp(log_scale - centers[i])) if i in centers else 1.0
        depths[i] = (depth * scale).astype(np.float32)
        rows[i]["da3_scale"] = scale
    return scene_scale, rows


@dataclass(frozen=True)
class TestTracks:
    source: np.ndarray
    source_pixels: np.ndarray
    test_pixels: np.ndarray
    unscaled_test_z: np.ndarray
    triangulated_residual_px: np.ndarray


def test_tracks(verifier, pairs, test):
    """Lock unique 3-view tracks anchored in two input views, independently of either world."""
    target = verifier.view(test)
    nearby = set(sorted(REFS, key=lambda i: (abs(i - test), i))[:4])
    candidates = []
    for (a, b), pair in pairs.items():
        if a not in nearby or b not in nearby:
            continue
        ma, mb = verifier.pair(a, test), verifier.pair(b, test)
        key = ma[pair.first_key]
        closure = (key >= 0) & (key == mb[pair.second_key])
        projected, z = project(target, pair.points[closure])
        keys = key[closure]
        residual = np.linalg.norm(projected - target.pixels[keys], axis=1)
        eligible = (z > 0) & (residual <= P90_LIMIT_PX)
        use = np.flatnonzero(closure)[eligible]
        source, source_key = ((a, pair.first_key) if abs(a - test) <= abs(b - test)
                              else (b, pair.second_key))
        source_pixels = verifier.view(source).pixels[source_key[use]]
        candidates.append((keys[eligible], pair.angle[use], np.full(len(use), source, dtype=int),
                           source_pixels, z[eligible], residual[eligible]))
    if not candidates:
        return TestTracks(np.empty(0, int), np.empty((0, 2)), np.empty((0, 2)),
                          np.empty(0), np.empty(0))
    keys, angle, sources, source_uv, z, residuals = (
        np.concatenate(parts) for parts in zip(*candidates, strict=True)
    )
    use = strongest_indices(keys, angle)
    return TestTracks(sources[use], source_uv[use], target.pixels[keys[use]], z[use], residuals[use])


def stats(errors):
    if not len(errors):
        return {"tracks": 0, "median_px": None, "p90_px": None}
    median, p90 = np.percentile(errors, [50, 90]).tolist()
    return {"tracks": len(errors), "median_px": median, "p90_px": p90}


def reprojection(tracks, target, cameras, rendered_inputs):
    errors = np.full(len(tracks.source), np.nan)
    for source in np.unique(tracks.source):
        use = np.flatnonzero(tracks.source == source)
        pixels = tracks.source_pixels[use]
        depth, alpha = rendered_inputs[source]
        y, x = pixel_indices(pixels, depth.shape)
        z = depth[y, x]
        valid = (alpha[y, x] >= ALPHA) & np.isfinite(z) & (z > 0)
        camera = cameras[source]
        uv1 = np.column_stack((pixels[valid], np.ones(valid.sum())))
        rays = uv1 @ np.linalg.inv(camera.intrinsic).T @ camera.world_to_camera[:, :3]
        xyz = camera.pose.center_m + rays * z[valid, None]
        predicted, test_z = target.project(xyz)
        discrepancy = np.linalg.norm(predicted - tracks.test_pixels[use[valid]], axis=1)
        finite = (test_z > 0) & np.isfinite(discrepancy)
        errors[use[valid][finite]] = discrepancy[finite]
    return errors


def score_test(renderer, worlds, test, cameras, tracks, scene_scale, rendered_inputs):
    camera = cameras[test]
    track_z = tracks.unscaled_test_z * scene_scale
    tolerance = np.maximum(0.10, 0.035 * track_z)
    y, x = pixel_indices(tracks.test_pixels, (camera.height, camera.width))
    arms, errors, covered, too_near = {}, {}, {}, {}
    for name, world in worlds.items():
        rgbz, alpha, counts = renderer.rasterize(world, camera)
        depth = rgbz[..., 3]
        valid = (alpha >= ALPHA) & np.isfinite(depth) & (depth > 0)
        point_z = nearest_observations(world, camera, 4.5)[1][y, x]
        supported = (point_z > 0) & (np.abs(point_z - track_z) <= tolerance)
        bias = depth[y, x] - track_z
        covered[name] = valid[y, x] & (np.abs(bias) <= tolerance) & supported
        too_near[name] = valid[y, x] & (bias < -tolerance)
        errors[name] = reprojection(tracks, camera, cameras, rendered_inputs[name])
        arms[name] = {
            "dense_render_coverage": float(valid.mean()),
            "covered_tracks": int(covered[name].sum()),
            "reprojection_valid_tracks": int(np.isfinite(errors[name]).sum()),
            "reprojection_within_4px": int((errors[name] <= P90_LIMIT_PX).sum()),
            **counts,
        }
    paired = np.isfinite(errors["before"]) & np.isfinite(errors["after"])
    n = len(track_z)
    cells = occupied_cells(tracks.test_pixels, (camera.width, camera.height))
    lost = covered["before"] & ~covered["after"]
    for name in arms:
        arms[name]["paired_reprojection"] = stats(errors[name][paired])
        arms[name]["tracked_coverage"] = arms[name]["covered_tracks"] / n if n else None
    return {
        "tracks": n, "grid_cells": cells,
        "well_supported": n >= MIN_SHARED_TRACKS and cells >= MIN_OCCUPIED_CELLS,
        "triangulation_check": stats(tracks.triangulated_residual_px),
        "lost": int(lost.sum()), "gained": int((covered["after"] & ~covered["before"]).sum()),
        "lost_with_near_depth": int((lost & too_near["after"]).sum()), "arms": arms,
    }

"""Inspect geometry along a harbor route and image parallax at held-out cameras."""

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from .geometry import pixels_at
from .town_memory_diagnose import quantiles


GROUND_HEIGHT_TOLERANCE_M = .32


def camera_origin(camera):
    return camera.pose.center * CELL_METERS


def corridor_distance(xz, route):
    distances = np.full(xz.shape[:-1], np.inf)
    for a, b in zip(route[:-1], route[1:], strict=True):
        ab = b - a
        t = np.clip(np.sum((xz-a)*ab, axis=-1) / (ab @ ab), 0., 1.)
        distances = np.minimum(distances, np.linalg.norm(xz-a-t[..., None]*ab, axis=-1))
    return distances


def visible_walkway(camera, before, after, route):
    origin = camera_origin(camera)
    rays = camera.rays()
    ray_y = rays[..., 1]
    z = np.divide(-origin[1], ray_y, out=np.zeros(ray_y.shape), where=ray_y < -1e-5)
    xz = (origin + rays*z[..., None])[..., (0, 2)]
    target = (z >= .60) & (z < 6.0) & (corridor_distance(xz, route) <= .62)
    masks = []
    counts = {"probe_rays": int(target.sum())}
    for phase, observation in (("before", before), ("after", after)):
        p = origin + rays*observation.depth[..., None]
        ground = observation.supported & (abs(p[..., 1]) <= GROUND_HEIGHT_TOLERANCE_M)
        found = target & ground & (corridor_distance(p[..., (0, 2)], route) <= .72)
        counts[phase] = int(found.sum())
        masks.append(found)
    return counts, target, *masks


def route_support(world, route):
    xyz, normals = world.means, world.normals
    ground = (abs(xyz[:, 1]) <= GROUND_HEIGHT_TOLERANCE_M) & (abs(normals[:, 1]) >= .55)
    obstacle = (xyz[:, 1] > .34) & (xyz[:, 1] < 1.72)
    low = xyz[ground]
    tall = xyz[obstacle][:, (0, 2)]
    rows = []
    traveled = 0.
    for i, (a, b) in enumerate(zip(route[:-1], route[1:], strict=True)):
        length = float(np.linalg.norm(b-a))
        side = np.array([-(b-a)[1], (b-a)[0]]) / length
        samples = max(1, int(np.ceil(length / .24)))
        for j in range(int(i > 0), samples+1):
            here = a + (b-a)*j/samples
            lanes = [int((np.square(low[:, (0, 2)] - here - side*d).sum(axis=1) <= .28**2).sum())
                     for d in (-.20, 0., .20)]
            blockers = int((np.square(tall-here).sum(axis=1) <= .25**2).sum())
            rows.append({"xz_m": here.tolist(), "distance_m": traveled + j*length/samples, "ground_lanes": lanes,
                         "obstacle_centers": blockers, "connected_cell": all(lanes) and blockers < 3})
        traveled += length
    first_gap = next((i for i, row in enumerate(rows) if not row["connected_cell"]), len(rows))
    return {"samples": rows, "sample_count": len(rows), "supported_cells": sum(row["connected_cell"] for row in rows),
            "route_length_m": traveled, "connected_prefix_cells": first_gap,
            "connected_prefix_m": rows[first_gap-1]["distance_m"] if first_gap else 0.,
            "continuous": first_gap == len(rows)}


def depth_groups(disparity, depths):
    if len(depths) < 8:
        return None
    middle = np.median(depths)
    return {"split_depth_m": float(middle), "near": quantiles(disparity[depths <= middle]),
            "far": quantiles(disparity[depths > middle])}


def projected_parallax(world, left, first, right, second):
    active = np.ones(len(world), bool)
    positions = []
    for camera, frame in ((left, first), (right, second)):
        uv, depth = camera.project(world.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        active &= (inside & frame.supported[y, x] & (depth > .3)
                   & (abs(depth-frame.depth[y, x]) <= np.maximum(.10, .04*depth)))
        positions.append((uv, depth))
    ln, rn = [uv[active] for uv, _ in positions]
    shift = abs(ln[:, 0]-rn[:, 0])
    return {"shared_gaussian_centers": int(active.sum()), "horizontal_parallax_px": quantiles(shift),
            "by_depth_px": depth_groups(shift, positions[0][1][active])}


def image_parallax(left, first, right, second):
    sift = cv2.SIFT_create(nfeatures=1800)
    points, descriptors = zip(*[
        sift.detectAndCompute(cv2.cvtColor(p.rgb, cv2.COLOR_RGB2GRAY), p.supported.astype(np.uint8)*255)
        for p in (first, second)
    ], strict=True)
    if any(d is None or len(d) < 2 for d in descriptors):
        return {"mutual_matches": 0, "validated_matches": 0, "tracks": []}

    matcher = cv2.BFMatcher()

    def ratio(a, b):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2) if m.distance < .78*n.distance}

    forward, reverse = ratio(*descriptors), ratio(*descriptors[::-1])
    matches = [(u, v) for u, v in forward.items() if reverse.get(v) == u]
    if not matches:
        return {"mutual_matches": 0, "validated_matches": 0, "tracks": []}
    p, q = [np.array([points[k][m[k]].pt for m in matches]) for k in (0, 1)]
    xy, inside = pixels_at(p, left)
    x, y = xy.T
    right_px, on_screen = pixels_at(q, right)
    a, b = right_px.T
    raw = first.depth[y, x]
    rays = np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(left.intrinsic).T @ left.world_to_camera[:, :3]
    points_3d = camera_origin(left) + rays*raw[:, None]
    uv, depth = right.project(points_3d)
    error = np.linalg.norm(q-uv, axis=1)
    eligible = (inside & on_screen & first.supported[y, x] & second.supported[b, a] & (raw > .3) & (depth > .3)
                & (abs(depth-second.depth[b, a]) <= np.maximum(.12, .05*depth)))
    valid = eligible & (error <= 2.)
    disparity = abs(q[valid, 0]-p[valid, 0])
    return {"mutual_matches": len(matches), "depth_consistent_matches": int(eligible.sum()),
            "validated_matches": int(valid.sum()), "horizontal_parallax_px": quantiles(disparity),
            "by_depth_px": depth_groups(disparity, raw[valid]), "reprojection_px": quantiles(error[valid]),
            "tracks": np.column_stack((p[valid], q[valid], raw[valid])).tolist()}

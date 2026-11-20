"""Map-guided hole detection and guarded fusion of one completion view."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS, WALL_HEIGHT, Pose, yaw_difference
from .geometry import Camera, interior, map_surfaces, nearest_observations, pixels_at
from .metrics import ALPHA


MIN_OVERLAP = 0.20
POINT_RADIUS_PX = 4.5
STRIDE = 3
MAP_LABELS = ("background", "observed", "unobserved", "occluded", "raster_gap", "recheck")
GATE = {"depth_drift_m": 0.025, "rgb_drift": 0.025, "new_occlusion_fraction": 0.005}


def depth_tolerance(depth):
    return np.maximum(0.10, 0.035 * depth)


def doorway_candidates(layout, references, inspection):
    """Sample the fixed route across the opening and just inside the bedroom."""
    by_id = {view.id: view.camera for view in references}
    reserved = {view.camera.pose for view in (*references, *inspection)}
    segments = (("M3", "M4", (0.2, 0.4, 0.6, 0.8, 1.0)), ("M4", "M5", (1 / 3, 2 / 3)))
    result = {}
    for a, b, fractions in segments:
        start, end = by_id[a], by_id[b]
        for number, fraction in enumerate(fractions, start=1):
            center = (1 - fraction) * start.pose.position + fraction * end.pose.position
            yaw = start.pose.yaw + fraction * yaw_difference(end.pose.yaw, start.pose.yaw)
            for offset in (-30, -15, 0, 15, 30):
                pose = Pose(*center, yaw + offset)
                if pose not in reserved and layout.eligible(pose.position):
                    name = f"{a}-{b}-{number}-{offset:+03d}"
                    result[name] = Camera(pose, start.intrinsic, start.width, start.height, pose.world_to_camera)
    return result


@dataclass
class Projection:
    rgb: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray
    index: np.ndarray
    points: np.ndarray
    trusted: np.ndarray


def project(world, camera, renderer):
    rgba_depth, alpha, _ = renderer.rasterize(world, camera)
    radius = POINT_RADIUS_PX * camera.width / 640
    index, points = nearest_observations(world, camera, radius)
    depth = rgba_depth[..., 3]
    rgb = (rgba_depth[..., :3] / np.maximum(alpha[..., None], 1e-6)).clip(0, 1)
    trusted = ((alpha >= ALPHA) & (points > 0) & interior(depth) & interior(points)
               & (np.abs(points - depth) <= depth_tolerance(depth)))
    return Projection(rgb, depth, alpha, index, points, trusted)


@dataclass
class Surface:
    depth: np.ndarray
    expected: np.ndarray
    plane: np.ndarray
    patch: np.ndarray
    labels: np.ndarray

    @property
    def known(self):
        return self.labels == 1

    @property
    def hole(self):
        return self.labels == 2

    def counts(self):
        return {label: int((self.labels == i).sum()) for i, label in enumerate(MAP_LABELS)}


def classify(layout, camera, projection):
    depth, expected = map_surfaces(layout, camera)
    tolerance = depth_tolerance(depth)
    point_match = (projection.points > 0) & (np.abs(projection.points - depth) <= tolerance)
    render_match = np.abs(projection.depth - depth) <= tolerance
    labels = np.where(expected, 5, 0).astype(np.uint8)
    labels[point_match & (projection.alpha < ALPHA) & expected] = 4
    labels[projection.trusted & (projection.points < depth - tolerance) & expected] = 3
    labels[projection.trusted & point_match & render_match & expected] = 1
    labels[(projection.points == 0) & (projection.alpha < ALPHA) & expected] = 2

    # Plane IDs restrain mask growth. Patch IDs identify the same map cell across cameras.
    rays = camera.rays()
    _, walls = layout.intersect_walls(camera.pose.position, rays[camera.height // 2][:, (0, 2)])
    axis, coordinate, _ = layout.walls[walls].T
    world_cells = camera.pose.center + rays * (depth[..., None] / CELL_METERS)
    y = world_cells[..., 1]
    floor = expected & (y <= 1e-4)
    plane = np.where(expected, np.where(floor, 1, (2 + 2 * coordinate + axis)[None, :]), 0)
    floor_cell = np.floor(world_cells[..., (0, 2)]).astype(np.int32)
    row_width = 1 + max(z for _, z in layout.floor)
    wall_patch = 10_000 + walls[None, :] * int(WALL_HEIGHT) + np.floor(y).clip(0, WALL_HEIGHT - 1)
    patch = np.where(expected, np.where(floor, floor_cell[..., 0] * row_width + floor_cell[..., 1], wall_patch), -1)
    return Surface(depth, expected, plane, patch.astype(np.int32), labels)


def opportunity(surface):
    """Rank a view by the fraction of each map patch newly visible in its image."""
    patches, footprint = np.unique(surface.patch[surface.expected], return_counts=True)
    hole_patches, rays = np.unique(surface.patch[surface.hole], return_counts=True)
    fractions = rays / footprint[np.searchsorted(patches, hole_patches)]
    return {"overlap": float(surface.known.sum() / max(1, surface.expected.sum())),
            "hole_rays": int(rays.sum()), "hole_patches": int(len(rays)),
            "patch_equivalents": float(fractions.sum())}


def guide_image(world, projection, surface, latent_pixel):
    """Reproject trusted colors and grow the edit boundary only along the same plane."""
    image = np.full((*surface.depth.shape, 3), (163, 177, 190), dtype=np.uint8)
    copy = projection.trusted
    image[copy] = np.rint(world.rgb[projection.index[copy]] * 255).astype(np.uint8)
    edit = surface.hole.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * latent_pixel + 1,) * 2)
    for plane in np.unique(surface.plane[surface.expected]):
        on_plane = surface.plane == plane
        same_surface = surface.known & on_plane
        fallback = (117, 145, 166) if plane == 1 else (170, 187, 202)
        color = np.median(image[same_surface], axis=0) if same_surface.any() else fallback
        image[on_plane & ~copy] = color
        near_hole = cv2.dilate((surface.hole & on_plane).astype(np.uint8), kernel) != 0
        edit |= on_plane & near_hole & (surface.labels != 3)
    return image, edit


def append_completion(old, candidate, starts_in_hole, camera, surface, projection, priors, calibration_error):
    """Approve map-supported centers from H and keep known front surfaces intact."""
    uv, z = camera.project(candidate.means)
    pixels, inside = pixels_at(uv, camera)
    x, y = pixels.T
    target = surface.depth[y, x]
    spacing = STRIDE * target / camera.focal
    tolerance = depth_tolerance(target) + spacing + min(float(calibration_error or 0), 0.08)
    valid = (starts_in_hole & inside & (z > 0.03) & surface.expected[y, x]
             & (np.abs(z - target) <= tolerance) & (np.linalg.norm(candidate.normals, axis=1) > 0.5))
    indices = np.flatnonzero(valid)
    subset = candidate.take(indices)
    nearest = projection.index[y[indices], x[indices]]
    old_centers = old.means[np.maximum(nearest, 0)]
    normal_match = np.abs((subset.normals * old.normals[np.maximum(nearest, 0)]).sum(axis=1)) >= 0.65
    same = ((nearest >= 0) & normal_match & (np.linalg.norm(subset.means - old_centers, axis=1) <= 0.065))
    conflicts = np.zeros(len(subset), dtype=bool)
    for prior_camera, prior in priors:
        earlier_uv, earlier_z = prior_camera.project(subset.means)
        earlier_pixels, seen = pixels_at(earlier_uv, prior_camera)
        xx, yy = earlier_pixels.T
        front = prior.points[yy, xx]
        conflicts |= (seen & (earlier_z > 0.03) & prior.trusted[yy, xx]
                      & (earlier_z < front - depth_tolerance(front)))
    sources = old.sources.copy()
    merged = same & ~conflicts
    np.bitwise_or.at(sources, nearest[merged], subset.sources[merged])
    added = ~same & ~conflicts
    world = replace(old, sources=sources).append(subset.take(added))
    return world, {"from_hole": int(starts_in_hole.sum()), "map_supported": len(subset),
                   "merged": int(merged.sum()), "held_conflicts": int(conflicts.sum()), "added": int(added.sum())}


def deltas(baseline, current, protected):
    depth = np.abs(current.depth - baseline.depth)
    rgb = np.abs(current.rgb - baseline.rgb).mean(axis=-1)
    front = protected & (current.alpha >= ALPHA) & (current.depth < baseline.depth - depth_tolerance(baseline.depth))
    count = int(protected.sum())
    return {"protected_rays": count, "mean_rgb_drift": float(rgb[protected].mean()) if count else None,
            "mean_depth_drift_m": float(depth[protected].mean()) if count else None,
            "new_occlusion_rays": int(front.sum()), "new_occlusion_fraction": float(front.sum() / max(1, count))}


def check_protected(world, priors, renderer):
    rows = []
    for camera, baseline in priors:
        current = project(world, camera, renderer)
        rows.append(deltas(baseline, current, baseline.trusted))
    passed = all((row["mean_depth_drift_m"] or 0) <= GATE["depth_drift_m"]
                 and (row["mean_rgb_drift"] or 0) <= GATE["rgb_drift"]
                 and row["new_occlusion_fraction"] <= GATE["new_occlusion_fraction"] for row in rows)
    return passed, rows

"""CPU geometry for calibrating, initializing, and merging observations."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS, EPS, WALL_HEIGHT, Pose


@dataclass(frozen=True)
class Camera:
    pose: Pose
    intrinsic: np.ndarray
    width: int
    height: int
    world_to_camera: np.ndarray

    @property
    def focal(self):
        return float((self.intrinsic[0, 0] + self.intrinsic[1, 1]) / 2)

    def resized(self, width, height):
        sx, sy = width / self.width, height / self.height
        resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        return Camera(self.pose, resize @ self.intrinsic, width, height, self.world_to_camera)

    def project(self, means):
        rotation, offset = self.world_to_camera[:, :3], self.world_to_camera[:, 3]
        xyz = means @ rotation.T + offset
        homogeneous = xyz @ self.intrinsic.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = homogeneous[:, :2] / homogeneous[:, 2:3]
        return uv, xyz[:, 2]

    def rays(self):
        y, x = np.mgrid[:self.height, :self.width]
        pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
        return pixels @ np.linalg.inv(self.intrinsic).T @ self.world_to_camera[:, :3]


@dataclass
class Cloud:
    means: np.ndarray
    normals: np.ndarray
    covars: np.ndarray
    rgb: np.ndarray
    opacity: np.ndarray
    sources: np.ndarray

    def __len__(self):
        return len(self.means)

    def take(self, mask):
        return Cloud(*(data[mask] for data in vars(self).values()))

    def append(self, other):
        return Cloud(*(np.concatenate((a, b)) for a, b in zip(vars(self).values(), vars(other).values(), strict=True)))

    def transform(self, matrix, offset, pivot):
        normals = self.normals @ np.linalg.inv(matrix)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > EPS)
        return Cloud(pivot + (self.means - pivot) @ matrix.T + offset, normals,
                     matrix @ self.covars @ matrix.T, self.rgb, self.opacity, self.sources.copy())


def map_surfaces(layout, camera):
    """Cast rough-map rays without scene props or any reference ground-truth depth."""
    origin = camera.pose.center
    rays = camera.rays()
    horizontal = rays[camera.height // 2, :, (0, 2)].T
    wall, _ = layout.intersect_walls(camera.pose.position, horizontal)
    y = rays[:, :, 1]
    plane = np.divide(np.where(y < 0, -origin[1], WALL_HEIGHT - origin[1]), y,
                      out=np.full_like(y, np.inf), where=np.abs(y) > EPS)
    hits_wall = wall[None, :] <= plane
    axial_m = np.minimum(wall[None, :], plane) * CELL_METERS
    wall_or_floor = (hits_wall | (y < 0)) & np.isfinite(axial_m) & (axial_m > 0)
    return axial_m.astype(np.float32), wall_or_floor


def interior(depth):
    """Drop pixels next to invalid depths and occlusion boundaries."""
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    low, high = cv2.erode(depth, kernel), cv2.dilate(depth, kernel)
    return (low > 0) & ((high - low) < np.maximum(0.04, depth * 0.055))


def pixels_at(uv, camera):
    inside = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= -0.5) & (uv[:, 0] < camera.width - 0.5)
              & (uv[:, 1] >= -0.5) & (uv[:, 1] < camera.height - 0.5))
    pixels = np.floor(np.where(inside[:, None], uv, 0) + 0.5).astype(np.int32)
    return pixels, inside


def nearest_observations(cloud, camera, radius_px):
    """Find the nearest projected sample per pixel, with a small screen-space radius."""
    uv, depth = camera.project(cloud.means)
    pixels, inside = pixels_at(uv, camera)
    indices = np.flatnonzero(inside & (depth > 0.03))
    screen = np.full((camera.height, camera.width), -1, np.int32)
    if not len(indices):
        return screen, np.zeros(screen.shape, np.float32)
    indices = indices[np.argsort(depth[indices], kind="stable")]
    x, y = pixels[indices].T
    _, first = np.unique(y * camera.width + x, return_index=True)
    screen[y[first], x[first]] = indices[first]
    observed = screen >= 0
    dist, labels = cv2.distanceTransformWithLabels(
        (~observed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    lookup = np.full(int(labels.max()) + 1, -1, np.int32)
    lookup[labels[observed]] = screen[observed]
    nearest = np.where(dist <= radius_px, lookup[labels], -1)
    return nearest, np.where(nearest >= 0, depth[np.maximum(nearest, 0)], 0).astype(np.float32)


def depth_fit_masks(canonical, reference, eligible):
    mask = eligible & interior(reference) & interior(canonical)
    y, x = np.indices(mask.shape)
    sampled = ((x % 6) == 2) & ((y % 6) == 2)
    validation = ((x // 12 + 2 * (y // 12)) % 5) == 0
    return mask & sampled & ~validation, mask & sampled & validation


def solve_depth_fit(in_depth, target, weights, scale, *, scale_only):
    design = in_depth[:, None] if scale_only else np.column_stack((in_depth, np.ones_like(in_depth)))
    coef = np.array([scale] if scale_only else [scale, 0.0])
    for _ in range(9):
        residual = design @ coef - target
        huber = np.minimum(1, 0.12 / np.maximum(np.abs(residual), 1e-8))
        w = np.sqrt(weights * huber)
        updated = np.linalg.lstsq(design * w[:, None], target * w, rcond=None)[0]
        if not np.isfinite(updated).all() or updated[0] <= 0:
            break
        coef = updated
    return float(coef[0]), float(coef[1]) if len(coef) > 1 else 0.0


def fit_depth(canonical, map_depth, map_mask, old_depth=None, *, scale_only=False):
    """Fit robust depth calibration using only input observations."""
    fit, validation = depth_fit_masks(canonical, map_depth, map_mask)
    if fit.sum() < 40:
        raise ValueError("Too few stable rough-map rays to calibrate this depth.")

    in_depth = canonical[fit].astype(np.float64)
    target = map_depth[fit].astype(np.float64)
    s = float(np.median(target / in_depth))
    weight = np.ones(len(target))
    prior_count = 0
    if old_depth is not None:
        # A previous observation supplements the map only where it predicts the same surface.
        shared = (fit & (old_depth > 0) & (np.abs(old_depth - map_depth) <= 0.15)
                  & (np.abs(canonical * s - old_depth) <= 0.25))
        prior_count = int(shared.sum())
        in_depth = np.concatenate((in_depth, canonical[shared]))
        target = np.concatenate((target, old_depth[shared]))
        weight = np.concatenate((weight, np.full(prior_count, 0.5)))
    narrow = float(np.ptp(np.percentile(target, [10, 90]))) < max(0.15, float(np.median(target)) * 0.12)
    scale, shift = solve_depth_fit(in_depth, target, weight, s, scale_only=scale_only or narrow)
    calibrated = (canonical * scale + shift).astype(np.float32)
    valid = np.isfinite(calibrated) & (calibrated > 0.03)
    calibrated[~valid] = np.nan
    check = validation & valid
    return calibrated, {
        "scale": scale, "shift_m": shift, "map_fit_samples": int(fit.sum()), "shared_fit_samples": prior_count,
        "map_validation_samples": int(check.sum()),
        "map_validation_median_abs_m": float(np.median(np.abs(calibrated[check] - map_depth[check]))) if check.any() else None,
    }


def initialize(camera, rgb, depth, stride, source_bit, *, max_depth_m=20.0):
    valid = np.isfinite(depth) & (depth > 0.03) & (depth < max_depth_m)
    world = camera.pose.center * CELL_METERS + camera.rays() * np.where(valid, depth, 0)[:, :, None]
    normal = np.cross(np.roll(world, -1, axis=1) - np.roll(world, 1, axis=1),
                      np.roll(world, -1, axis=0) - np.roll(world, 1, axis=0))
    norm = np.linalg.norm(normal, axis=2)
    reliable = valid & interior(depth) & (norm > EPS)
    reliable[[0, -1], :] = False
    reliable[:, [0, -1]] = False
    normals = np.divide(normal, norm[:, :, None], out=np.zeros_like(normal), where=reliable[:, :, None])
    orientation = ((world - camera.pose.center * CELL_METERS) * normals).sum(axis=2) > 0
    normals[orientation] *= -1
    y, x = np.indices(valid.shape)
    mask = valid & ((y % stride) == (stride // 2)) & ((x % stride) == (stride // 2))
    ns = normals[mask]
    covariance = np.eye(3) - 0.94 * ns[:, :, None] * ns[:, None, :]
    footprint = 0.68 * stride * depth[mask] / camera.focal
    covariance *= footprint[:, None, None] ** 2
    if not mask.any():
        raise ValueError("This input did not yield any valid Gaussian centers.")
    return Cloud(world[mask].astype(np.float32), ns.astype(np.float32), covariance.astype(np.float32),
                 rgb[mask].astype(np.float32) / 255, np.full(mask.sum(), 0.78, np.float32),
                 np.full(mask.sum(), source_bit, np.uint16))


def correspondences(old, incoming, camera, screen, radius_m=0.28):
    xy, z = camera.project(incoming.means)
    pixels, inside = pixels_at(xy, camera)
    x, y = pixels.T
    other = screen[y, x]
    src = np.flatnonzero(inside & (z > 0.03) & (other >= 0))
    dst = other[src]
    gap = np.linalg.norm(old.means[dst] - incoming.means[src], axis=1)
    aligned = (np.abs((old.normals[dst] * incoming.normals[src]).sum(axis=1)) >= 0.65)
    keep = (gap <= radius_m) & aligned
    return src[keep], dst[keep], pixels[src[keep]]


def merge(old, incoming, camera, prior_observations, radius_px):
    if old is None:
        return incoming, {"merged": 0, "added": len(incoming), "held_conflicts": 0}
    index, nearest_depth = nearest_observations(old, camera, radius_px)
    uv, z = camera.project(incoming.means)
    pixels, inside = pixels_at(uv, camera)
    x, y = pixels.T
    other = index[y, x]
    covered = inside & (other >= 0)
    dist = np.linalg.norm(incoming.means - old.means[np.maximum(other, 0)], axis=1)
    matches = covered & (dist <= 0.065)
    conflicts = covered & (np.abs(z - nearest_depth[y, x]) > 0.14)
    for previous_camera, previous_depth in prior_observations:
        previous_uv, previous_z = previous_camera.project(incoming.means)
        previous_pixels, observed = pixels_at(previous_uv, previous_camera)
        xx, yy = previous_pixels.T
        front = previous_depth[yy, xx]
        conflicts |= observed & (previous_z > 0.03) & (front > 0) & (previous_z < front - 0.14)
    sources = old.sources.copy()
    np.bitwise_or.at(sources, other[matches], incoming.sources[matches])
    added = ~matches & ~conflicts
    return replace(old, sources=sources).append(incoming.take(added)), {
        "merged": int(matches.sum()), "added": int(added.sum()), "held_conflicts": int((~matches & conflicts).sum()),
    }

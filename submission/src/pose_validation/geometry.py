"""Verify a directed view link with a third camera for triangulation."""

from dataclasses import dataclass

import cv2
import numpy as np

from .datasets import Frame


LONG_EDGE = 640
MEDIAN_LIMIT_PX = 1.5
P90_LIMIT_PX = 4.0
MIN_TRIANGULATION_ANGLE = 1.5
MIN_POSITIVE_DEPTH_FRACTION = 0.95
MIN_SHARED_TRACKS = 60
GRID_COLUMNS, GRID_ROWS = 8, 6
MIN_OCCUPIED_CELLS = 17


@dataclass(frozen=True)
class View:
    frame: Frame
    intrinsic: np.ndarray
    size: tuple[int, int]
    pixels: np.ndarray
    descriptors: np.ndarray | None
    scales: np.ndarray | None = None
    orientations: np.ndarray | None = None

    @property
    def extrinsic(self):
        return self.frame.world_to_camera


def project(view, points):
    camera_points = points @ view.extrinsic[:, :3].T + view.extrinsic[:, 3]
    homogeneous = camera_points @ view.intrinsic.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    return pixels, camera_points[:, 2]


def normalized_rays(view, pixels):
    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    return np.linalg.solve(view.intrinsic, homogeneous.T).T


def triangulate(source, support, source_pixels, support_pixels):
    """Use the two input bearings to determine eligibility independently of the test view."""
    source_rays = normalized_rays(source, source_pixels)
    support_rays = normalized_rays(support, support_pixels)
    source_world = source_rays @ source.extrinsic[:, :3]
    support_world = support_rays @ support.extrinsic[:, :3]
    dot = np.sum(source_world * support_world, axis=1)
    lengths = np.linalg.norm(source_world, axis=1) * np.linalg.norm(support_world, axis=1)
    angles = np.degrees(np.arccos(np.clip(np.abs(dot / lengths), 0, 1)))
    eligible = angles >= MIN_TRIANGULATION_ANGLE
    if not eligible.any():
        return np.empty((0, 3)), eligible, angles[eligible]

    homogeneous = cv2.triangulatePoints(
        source.extrinsic, support.extrinsic,
        source_rays[eligible, :2].T, support_rays[eligible, :2].T,
    ).T
    points = np.full((len(homogeneous), 3), np.nan)
    np.divide(homogeneous[:, :3], homogeneous[:, 3:4], out=points,
              where=np.abs(homogeneous[:, 3:4]) > 1e-12)
    return points, eligible, angles[eligible]


def occupied_cells(pixels, size):
    inside = np.all((pixels >= 0) & (pixels < size), axis=1)
    ij = (pixels[inside] * (np.array([GRID_COLUMNS, GRID_ROWS]) / size)).astype(int)
    return len(np.unique(ij[:, 1] * GRID_COLUMNS + ij[:, 0]))


def evaluate_triplet(source, target, support, source_pixels, target_pixels, support_pixels):
    points, eligible, angles = triangulate(source, support, source_pixels, support_pixels)
    pixels_a, depth_a = project(source, points)
    pixels_b, depth_b = project(target, points)
    pixels_c, depth_c = project(support, points)
    source_observed = source_pixels[eligible]
    target_observed = target_pixels[eligible]
    support_observed = support_pixels[eligible]

    source_error = np.linalg.norm(pixels_a - source_observed, axis=1)
    target_error = np.linalg.norm(pixels_b - target_observed, axis=1)
    support_error = np.linalg.norm(pixels_c - support_observed, axis=1)
    positive = (depth_a > 0) & (depth_b > 0) & (depth_c > 0) & np.isfinite(points).all(axis=1)
    positive_fraction = float(positive.mean()) if len(positive) else 0.0

    # Only the source views select the points used to measure the target's error.
    anchored = (depth_a > 0) & (depth_c > 0) & (source_error <= P90_LIMIT_PX) & (support_error <= P90_LIMIT_PX)
    tested = anchored & (depth_b > 0) & np.isfinite(target_error)
    median, p90 = (np.percentile(target_error[tested], [50, 90]).tolist() if tested.any()
                   else (None, None))

    shared = tested & (target_error <= P90_LIMIT_PX)
    shared_tracks = int(shared.sum())
    cells_a = occupied_cells(source_observed[shared], source.size)
    cells_b = occupied_cells(target_observed[shared], target.size)
    reasons = []
    if positive_fraction < MIN_POSITIVE_DEPTH_FRACTION:
        reasons.append("positive_depth")
    if median is None or median > MEDIAN_LIMIT_PX or p90 > P90_LIMIT_PX:
        reasons.append("reprojection")
    if shared_tracks < MIN_SHARED_TRACKS:
        reasons.append("shared_tracks")
    if min(cells_a, cells_b) < MIN_OCCUPIED_CELLS:
        reasons.append("overlap")

    # Select the auxiliary view from anchor geometry and the distribution of
    # descriptor matches, independently of the target reprojection residuals.
    anchor_tracks = int(anchored.sum())
    possible_cells = min(occupied_cells(source_observed[anchored], source.size),
                         occupied_cells(target_observed[anchored], target.size))
    support_rank = (
        anchor_tracks >= MIN_SHARED_TRACKS and possible_cells >= MIN_OCCUPIED_CELLS,
        min(possible_cells, MIN_OCCUPIED_CELLS),
        anchor_tracks,
    )
    return {
        "passed": not reasons,
        "failures": reasons,
        "matched_tracks": len(source_pixels),
        "eligible_tracks": int(eligible.sum()),
        "tested_tracks": int(tested.sum()),
        "positive_depth_fraction": positive_fraction,
        "median_px": median,
        "p90_px": p90,
        "shared_tracks": shared_tracks,
        "source_cells": cells_a,
        "target_cells": cells_b,
        "median_triangulation_angle_deg": float(np.median(angles[shared])) if shared_tracks else None,
    }, support_rank


class LinkVerifier:
    def __init__(self, scene, support_step, prefer_lateral=False):
        self.scene = scene
        self.support_step = support_step
        self.prefer_lateral = prefer_lateral
        self.detector = cv2.SIFT_create(nfeatures=2500)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.views = {}
        self.matches = {}

    def view(self, index):
        if index not in self.views:
            gray, intrinsic, mask = self.scene.load_frame(index, LONG_EDGE)
            keypoints, descriptors = self.detector.detectAndCompute(gray, mask)
            pixels = np.array([keypoint.pt for keypoint in keypoints], dtype=float).reshape(-1, 2)
            # One SIFT keypoint can receive multiple orientations.
            _, retained = np.unique(pixels, axis=0, return_index=True)
            retained.sort()
            if descriptors is not None:
                descriptors = descriptors[retained]
            scales = np.asarray([keypoint.size for keypoint in keypoints], dtype=np.float32)
            orientations = np.deg2rad(np.asarray([keypoint.angle for keypoint in keypoints], dtype=np.float32))
            self.views[index] = View(self.scene.frames[index], intrinsic, gray.shape[::-1],
                                     pixels[retained], descriptors, scales[retained], orientations[retained])
        return self.views[index]

    def directional_match(self, first, second):
        mapping = np.full(len(first.pixels), -1, dtype=int)
        if len(first.pixels) and len(second.pixels) >= 2:
            for pair in self.matcher.knnMatch(first.descriptors, second.descriptors, k=2):
                if len(pair) == 2:
                    match, alternate = pair
                    if match.distance < 0.8 * alternate.distance:
                        mapping[match.queryIdx] = match.trainIdx
        return mapping

    def pair(self, first, second):
        key = (first, second)
        if key not in self.matches:
            view_a, view_b = self.view(first), self.view(second)
            forward = self.directional_match(view_a, view_b)
            reverse = self.directional_match(view_b, view_a)
            indices = np.flatnonzero(forward >= 0)
            indices = indices[reverse[forward[indices]] == indices]
            mutual = np.full_like(forward, -1)
            mutual[indices] = forward[indices]
            back = np.full_like(reverse, -1)
            back[forward[indices]] = indices
            self.matches[key] = mutual
            self.matches[(second, first)] = back
        return self.matches[key]

    def triplet(self, source, target, support):
        ab, ac, bc = self.pair(source, target), self.pair(source, support), self.pair(target, support)
        indices = np.flatnonzero((ab >= 0) & (ac >= 0))
        indices = indices[bc[ab[indices]] == ac[indices]]
        views = (self.view(source), self.view(target), self.view(support))
        observations = (views[0].pixels[indices], views[1].pixels[ab[indices]], views[2].pixels[ac[indices]])
        return evaluate_triplet(*views, *observations)

    def support_motion(self, source, support):
        source_frame = self.scene.frames[source]
        support_frame = self.scene.frames[support]
        source_rotation = source_frame.world_to_camera[:, :3]
        support_rotation = support_frame.world_to_camera[:, :3]
        displacement = source_rotation @ (support_frame.center - source_frame.center)
        forward_cosine = np.clip(source_rotation[2] @ support_rotation[2], -1, 1)
        heading_change = float(np.degrees(np.arccos(forward_cosine)))
        return displacement, heading_change

    def verify(self, source, target):
        stride = self.support_step
        last = len(self.scene.frames) - 1
        candidates = {max(0, source - delta) for delta in (stride // 2, stride, stride * 2)}
        candidates.update(min(last, target + delta) for delta in (stride // 2, stride, stride * 2))
        candidates.add((source + target) // 2)
        candidates.difference_update((source, target))
        if not candidates:
            raise ValueError("A validation link needs a distinct third camera.")

        def ranked_candidate(support):
            metrics, ranking = self.triplet(source, target, support)
            distance = abs(support - (source + target) / 2)
            if self.prefer_lateral:
                enough_anchors, cell_count, anchor_tracks = ranking
                displacement, heading_change = self.support_motion(source, support)
                # Keep the anchor support gate ahead of motion. Target reprojection
                # remains an independent check after choosing the auxiliary view.
                steady_view = enough_anchors and heading_change <= 15.0
                sideways = abs(displacement[0]) if enough_anchors else 0.0
                ranking = (enough_anchors, steady_view, sideways, cell_count, anchor_tracks)
            return (*ranking, -distance, -support), support, metrics

        _, support, metrics = max((ranked_candidate(i) for i in candidates), key=lambda item: item[0])
        result = {
            "source": source,
            "target": target,
            "support": support,
            "support_candidates": sorted(candidates),
            **metrics,
        }
        if self.prefer_lateral:
            displacement, heading_change = self.support_motion(source, support)
            result["support_displacement_in_source_camera"] = displacement.tolist()
            result["support_heading_change_deg"] = heading_change
        return result

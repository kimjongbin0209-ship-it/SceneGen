"""Grid geometry shared by the two planners and the authored renderer."""

from collections import deque
from dataclasses import dataclass
from functools import cached_property
import json
import math
from pathlib import Path

import numpy as np


CELL_METERS = 0.5
EYE_HEIGHT = 3.0  # cells
WALL_HEIGHT = 5.0
MIN_CLEARANCE = 0.75
HORIZONTAL_FOV = 80.0
YAW_STEP = 15.0
RAY_COUNT = 81
RAY_RANGE = 9.0
FOV_TAN = math.tan(math.radians(HORIZONTAL_FOV / 2))
EPS = 1e-8


def yaw_difference(degrees, reference):
    return (degrees - reference + 180) % 360 - 180


@dataclass(frozen=True)
class Pose:
    x: float
    z: float
    yaw: float

    @property
    def position(self):
        return np.array([self.x, self.z])

    @property
    def center(self):
        return np.array([self.x, EYE_HEIGHT, self.z])

    @property
    def basis(self):
        angle = math.radians(self.yaw)
        forward = np.array([math.cos(angle), math.sin(angle)])
        return forward, np.array([-forward[1], forward[0]])

    @property
    def world_to_camera(self):
        forward, right = self.basis
        rotation = np.array([[right[0], 0, right[1]], [0, -1, 0], [forward[0], 0, forward[1]]])
        return np.column_stack((rotation, -rotation @ (self.center * CELL_METERS)))


@dataclass(frozen=True)
class Sight:
    wall_ids: np.ndarray
    wall_points: np.ndarray
    cells: frozenset


def adjacent(cell):
    x, z = cell
    return ((x - 1, z), (x + 1, z), (x, z - 1), (x, z + 1))


def rectangle(bounds):
    x0, z0, x1, z1 = bounds
    if x0 < 0 or z0 < 0 or x1 <= x0 or z1 <= z0:
        raise ValueError(f"Invalid grid rectangle {bounds}.")
    return {(x, z) for x in range(x0, x1) for z in range(z0, z1)}


@dataclass(frozen=True)
class Layout:
    id: str
    split: str
    kind: str
    floor: frozenset
    openings: frozenset
    anchors: tuple

    @cached_property
    def walls(self):
        """Rows contain the normal axis, plane coordinate and unit span start."""
        segments = []
        for x, z in sorted(self.floor):
            for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if (x + dx, z + dz) not in self.floor:
                    segments.append((0, x + int(dx > 0), z) if dx else (1, z + int(dz > 0), x))
        return np.asarray(segments, dtype=int)

    @cached_property
    def reachable(self):
        start = self.cell(self.anchors[0].position)
        reached = {start}
        queue = deque([start])
        while queue:
            for cell in adjacent(queue.popleft()):
                if cell in self.floor and cell not in reached:
                    reached.add(cell)
                    queue.append(cell)
        return frozenset(reached)

    @property
    def main_budget(self):
        return len(self.anchors)

    @property
    def total_budget(self):
        # This pilot allocates one distinct support view per link in both arms.
        return 2 * self.main_budget - 1

    @staticmethod
    def cell(position):
        return tuple(math.floor(value) for value in position)

    def clearance(self, position):
        axis, plane, span = self.walls.T
        normal = position[axis] - plane
        tangent = position[1 - axis]
        outside = tangent - np.clip(tangent, span, span + 1)
        return float(np.sqrt(np.min(normal**2 + outside**2)))

    def eligible(self, position):
        return self.cell(position) in self.reachable and self.clearance(position) >= MIN_CLEARANCE

    def intersect_walls(self, origin, directions):
        """Return the first wall intersection, including a ray grazing a wall endpoint."""
        axis, plane, span = self.walls.T
        normal_velocity = directions[:, axis]
        nonparallel = np.abs(normal_velocity) > EPS
        distances = np.divide(plane - origin[axis], normal_velocity,
                              out=np.zeros_like(normal_velocity), where=nonparallel)
        tangent = origin[1 - axis] + distances * directions[:, 1 - axis]
        hit = nonparallel & (distances > EPS) & (tangent >= span - EPS) & (tangent <= span + 1 + EPS)
        distances[~hit] = np.inf
        wall_ids = np.argmin(distances, axis=1)
        nearest = distances[np.arange(len(directions)), wall_ids]
        wall_ids[~np.isfinite(nearest)] = -1
        return nearest, wall_ids

    def sight(self, pose):
        forward, right = pose.basis
        offsets = (2 * (np.arange(RAY_COUNT) + 0.5) / RAY_COUNT - 1) * FOV_TAN
        directions = forward + offsets[:, None] * right
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        origin = pose.position
        distances, wall_ids = self.intersect_walls(origin, directions)
        wall_ids[distances > RAY_RANGE] = -1
        distances = np.minimum(distances, RAY_RANGE)
        # Read the cell at the midpoint of every nonempty grid-crossing interval.
        grid = np.arange(max(max(cell) for cell in self.floor) + 2)
        velocity = directions[:, :, None]
        boundary_times = np.divide(grid - origin[None, :, None], velocity,
                                   out=np.zeros((RAY_COUNT, 2, len(grid))),
                                   where=np.abs(velocity) > EPS)
        times = np.column_stack((np.zeros(RAY_COUNT), distances, boundary_times.reshape(RAY_COUNT, -1)))
        times = np.sort(np.clip(times, 0, distances[:, None]), axis=1)
        spans = np.diff(times, axis=1)
        midpoints = origin + (times[:, :-1] + spans / 2)[:, :, None] * directions[:, None, :]
        seen_cells = {tuple(cell) for cell in np.floor(midpoints[spans > EPS]).astype(int)} & self.floor
        return Sight(wall_ids, origin + distances[:, None] * directions, frozenset(seen_cells))

    def horizontal_visibility(self, pose, points):
        offset = points - pose.position
        forward, right = pose.basis
        front, across = offset @ forward, offset @ right
        distances, _ = self.intersect_walls(pose.position, offset)
        return ((front > EPS) & (np.abs(across) <= front * FOV_TAN + EPS)
                & (np.linalg.norm(offset, axis=1) <= RAY_RANGE + EPS) & (distances >= 1 - EPS))


def load_layouts(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    layouts = []
    for record in records:
        openings = set().union(*(rectangle(bounds) for bounds in record.get("openings", [])))
        floor = openings.union(*(rectangle(bounds) for bounds in record["rooms"]))
        anchors = tuple(Pose(x + 0.5, z + 0.5, yaw_difference(yaw, 0)) for x, z, yaw in record["route"])
        layout = Layout(record["id"], record["split"], record["kind"],
                        frozenset(floor), frozenset(openings), anchors)
        if len(anchors) < 2 or any(not layout.eligible(anchor.position) for anchor in anchors):
            raise ValueError(f"Missing or unreachable route anchors in {layout.id}.")
        if layout.split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split in {layout.id}.")
        layouts.append(layout)
    if len({layout.id for layout in layouts}) != len(layouts):
        raise ValueError("Layout IDs must be unique.")
    if {layout.split for layout in layouts} != {"train", "validation", "test"}:
        raise ValueError("The manifest must provide separate train, validation and test layouts.")
    if len({layout.floor for layout in layouts}) != len(layouts):
        raise ValueError("Separate layouts must have distinct geometry.")
    return layouts

"""Render coherent RGB and trace exact surface visibility in authored grid scenes."""

from dataclasses import dataclass
from itertools import combinations
import math

import cv2
import numpy as np

from pose_validation.datasets import Frame
from pose_validation.geometry import LONG_EDGE, MIN_TRIANGULATION_ANGLE

from .maps import EYE_HEIGHT, EPS, FOV_TAN, Pose, WALL_HEIGHT, yaw_difference


WIDTH, HEIGHT = LONG_EDGE, 480
FOCAL = WIDTH / (2 * FOV_TAN)
INTRINSIC = np.array([[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1]])
RAY_ACROSS = (np.arange(WIDTH) - INTRINSIC[0, 2]) / FOCAL
RAY_UP = (INTRINSIC[1, 2] - np.arange(HEIGHT))[:, None] / FOCAL
TILE_SIZE = 512


def slab(origin, velocity, lower, upper):
    moving = np.abs(velocity) > EPS
    first = np.divide(lower - origin, velocity, out=np.zeros_like(velocity), where=moving)
    last = np.divide(upper - origin, velocity, out=np.zeros_like(velocity), where=moving)
    inside = lower <= origin <= upper
    return (np.where(moving, np.minimum(first, last), -np.inf if inside else np.inf),
            np.where(moving, np.maximum(first, last), np.inf if inside else -np.inf))


@dataclass(frozen=True)
class Box:
    lower: tuple
    upper: tuple

    def intersect(self, origin, directions):
        intervals = [slab(coordinate, velocity, lower, upper)
                     for coordinate, velocity, lower, upper in zip(origin, directions, self.lower, self.upper)]
        (near_x, far_x), (near_y, far_y), (near_z, far_z) = intervals
        entry = np.maximum(np.maximum(near_x, near_y), near_z)
        exit_depth = np.minimum(np.minimum(far_x, far_y), far_z)
        axis = np.where(entry == near_y, 1, np.where(entry == near_x, 0, 2))
        return np.where((entry > EPS) & (entry <= exit_depth), entry, np.inf), axis


def room_props(layout, rng):
    path = np.asarray(sorted(layout.floor & {
        layout.cell(point) for a, b in zip(layout.anchors, layout.anchors[1:])
        for point in np.linspace(a.position, b.position, 15)
    }))
    spaces = []
    for x, z in sorted(layout.floor - layout.openings):
        if np.min(np.linalg.norm(path - (x, z), axis=1)) >= 2:
            spaces.append((x, z))
    indices = rng.permutation(len(spaces))[:max(3, len(layout.floor) // 18)]
    props = []
    for index in indices:
        x, z = spaces[index]
        inset_x, inset_z = rng.uniform(0.035, 0.24, 2)
        height = rng.uniform(0.65, 2.60)
        props.append(Box((x + inset_x, 0, z + inset_z), (x + 1 - inset_x, height, z + 1 - inset_z)))
    return props


def authored_texture(rng):
    """World-space texture with several feature sizes and no external assets."""
    image = np.full((TILE_SIZE, TILE_SIZE), 128, dtype=np.float32)
    for size, strength in ((8, 22), (23, 23), (55, 18), (140, 9)):
        noise = rng.standard_normal((size, size), dtype=np.float32)
        image += strength * cv2.resize(noise, image.shape, interpolation=cv2.INTER_CUBIC)
    image = np.clip(image, 20, 235).astype(np.uint8)
    for _ in range(140):
        center = tuple(int(value) for value in rng.integers(0, TILE_SIZE, 2))
        radius = int(rng.integers(2, 12))
        shade = int(rng.integers(30, 218))
        cv2.circle(image, center, radius, shade, -1, cv2.LINE_AA)
    return image


class AuthoredScene:
    def __init__(self, layout, poses, seed):
        self.layout = layout
        self.poses = poses
        rng = np.random.default_rng(seed)
        self.props = room_props(layout, rng)
        self.texture = authored_texture(rng)
        self.palette = np.array([[177, 194, 208], [106, 138, 166], [207, 215, 221], [84, 116, 148]])
        self.palette = self.palette + rng.integers(-24, 25, size=self.palette.shape)
        self.contrast = rng.uniform(0.58, 1.22, 4)
        self.frames = tuple(Frame(str(index), f"{index:05d}.png", INTRINSIC,
                                  pose.world_to_camera, (WIDTH, HEIGHT)) for index, pose in enumerate(poses))

    def render(self, index):
        pose = self.poses[index]
        origin = pose.center
        forward, right = pose.basis
        horizontal = forward + RAY_ACROSS[:, None] * right
        wall_depth, ids = self.layout.intersect_walls(pose.position, horizontal)
        wall_axis, wall_plane, _ = self.layout.walls[ids].T
        plane_depth = np.divide(np.where(RAY_UP < 0, -EYE_HEIGHT, WALL_HEIGHT - EYE_HEIGHT),
                                RAY_UP, out=np.full_like(RAY_UP, np.inf), where=np.abs(RAY_UP) > EPS)
        hits_wall = wall_depth <= plane_depth
        depth = np.minimum(wall_depth, plane_depth)
        material = np.where(hits_wall, 0, np.where(RAY_UP < 0, 1, 2))
        axis = np.where(hits_wall, 2 * wall_axis, 1)
        texture_offset = np.where(hits_wall, wall_plane * 0.37, 0.0)
        directions = (horizontal[:, 0], RAY_UP, horizontal[:, 1])
        for prop_index, prop in enumerate(self.props, start=1):
            box_depth, box_axis = prop.intersect(origin, directions)
            closer = box_depth < depth
            depth[closer] = box_depth[closer]
            material[closer] = 3
            axis[closer] = box_axis[closer]
            texture_offset[closer] = prop_index * 1.13
        if not np.isfinite(depth).all():
            raise ValueError(f"Open geometry in the authored render of {self.layout.id}.")

        x, y, z = (coordinate + depth * direction for coordinate, direction in zip(origin, directions))
        u = np.where(axis == 0, z, x) + texture_offset
        v = np.where(axis == 1, z, y) + 0.73 * material
        texture = cv2.remap(self.texture, (u * 62).astype(np.float32), (v * 62).astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32) - 128
        light = 0.92 + 0.05 * np.cos(x * 0.63) + 0.04 * np.sin(z * 0.71)
        light -= 0.09 * (axis == 0)
        trim = (material == 0) & ((y < 0.16) | (y > WALL_HEIGHT - 0.14))
        floor_joint = (material == 1) & ((z * 1.40) % 1 < 0.045)
        tone = texture * self.contrast[material] - 23 * trim - 16 * floor_joint
        rgb = np.clip(self.palette[material] * light[..., None] + tone[..., None], 0, 255).astype(np.uint8)
        return rgb, depth

    def load_frame(self, index, long_edge):
        if long_edge != WIDTH:
            raise ValueError("The authored renderer produces validator-sized frames.")
        image, _ = self.render(index)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), INTRINSIC, None

    def visibility(self, pose, points):
        """Ray-test the fixed, area-sampled wall and floor points against scene depth."""
        offset = points - pose.center
        xz = offset[:, (0, 2)]
        forward, right = pose.basis
        depth, across = xz @ forward, xz @ right
        in_frame = ((depth > EPS) & (np.abs(across) <= FOV_TAN * depth)
                    & (np.abs(offset[:, 1]) <= (HEIGHT / (2 * FOCAL)) * depth))
        rays = offset[in_frame]
        if not len(rays):
            return in_frame
        wall_depth, _ = self.layout.intersect_walls(pose.position, rays[:, (0, 2)])
        visible = wall_depth >= 1 - EPS
        for prop in self.props:
            box_depth, _ = prop.intersect(pose.center, rays.T)
            visible &= box_depth >= 1 - EPS
        in_frame[in_frame] = visible
        return in_frame


def structural_samples(layout):
    points = [(x + u, 0, z + v) for x, z in sorted(layout.floor) for u in (0.25, 0.75) for v in (0.25, 0.75)]
    for axis, plane, span in layout.walls:
        for u in (0.25, 0.75):
            for y in np.arange(0.25, WALL_HEIGHT, 0.5):
                points.append((plane, y, span + u) if axis == 0 else (span + u, y, plane))
    return np.asarray(points)


class SurfaceCoverage:
    def __init__(self, scene):
        self.scene = scene
        layout = scene.layout
        points = structural_samples(layout)
        inspected = np.zeros(len(points), dtype=bool)
        for a, b in zip(layout.anchors, layout.anchors[1:]):
            for fraction in (0.35, 0.65):
                center = a.position + fraction * (b.position - a.position)
                if layout.eligible(center):
                    pose = Pose(*center, a.yaw + fraction * yaw_difference(b.yaw, a.yaw))
                    inspected |= scene.visibility(pose, points)
        self.points = points[inspected]
        if not len(self.points):
            raise ValueError(f"No surfaces on the fixed inspection route of {layout.id}.")
        self.rays = {}
        self.pairs = {}
        self.coverage = {}

    def sight(self, index):
        if index not in self.rays:
            pose = self.scene.poses[index]
            rays = self.points - pose.center
            normalized = rays / np.linalg.norm(rays, axis=1, keepdims=True)
            self.rays[index] = self.scene.visibility(pose, self.points), normalized
        return self.rays[index]

    def fraction(self, indices):
        key = frozenset(indices)
        if key not in self.coverage:
            seen = np.zeros(len(self.points), dtype=bool)
            for a, b in combinations(sorted(key), 2):
                if (a, b) not in self.pairs:
                    first, rays_a = self.sight(a)
                    second, rays_b = self.sight(b)
                    cosine = np.abs((rays_a * rays_b).sum(axis=1))
                    self.pairs[a, b] = (first & second
                                       & (cosine <= math.cos(math.radians(MIN_TRIANGULATION_ANGLE))))
                seen |= self.pairs[a, b]
            self.coverage[key] = float(seen.mean())
        return self.coverage[key]

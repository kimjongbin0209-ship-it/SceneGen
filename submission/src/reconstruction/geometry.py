"""Camera projection and RGB-D Gaussian geometry."""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np


CELL_METERS = 0.5


EYE_HEIGHT = 3.0  # cells


HORIZONTAL_FOV = 80.0


EPS = 1e-8


@dataclass(frozen=True)
class Pose:
    x: float
    z: float
    yaw: float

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
class Camera:
    pose: Pose
    intrinsic: np.ndarray
    width: int
    height: int
    world_to_camera: np.ndarray

    @property
    def focal(self):
        return float((self.intrinsic[0, 0] + self.intrinsic[1, 1]) / 2)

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


@dataclass(frozen=True)
class CylinderCamera(Camera):
    """A vertical cylinder of radius f around the camera: columns are equal yaw steps.

    Column u looks at azimuth (u - cx) / f and row v at height (v - cy) / f on the unit
    cylinder, so every column has the same vertical extent. A depth value is the
    horizontal distance from the camera axis, which equals the pinhole z-depth on the
    centre column.
    """

    def azimuths(self):
        return (np.arange(self.width) - self.intrinsic[0, 2]) / self.intrinsic[0, 0]

    def rays(self):
        theta = self.azimuths()[None, :]
        height = (np.arange(self.height)[:, None] - self.intrinsic[1, 2]) / self.intrinsic[1, 1]
        theta, height = np.broadcast_arrays(theta, height)
        local = np.stack((np.sin(theta), height, np.cos(theta)), axis=-1)
        return local @ self.world_to_camera[:, :3]

    def right_axes(self):
        """Unit horizontal tangent of every column, in world coordinates."""
        theta = self.azimuths()
        local = np.stack((np.cos(theta), np.zeros_like(theta), -np.sin(theta)), axis=-1)
        return local @ self.world_to_camera[:, :3]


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


SIZE = (640, 360)


def camera_at(x, z, yaw, size=SIZE):
    pose = Pose(x/CELL_METERS,z/CELL_METERS,yaw)
    width, height = size
    f = width/(2*np.tan(np.radians(HORIZONTAL_FOV/2)))
    intrinsic = np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1]])
    return Camera(pose,intrinsic,width,height,pose.world_to_camera)


def panorama_camera(pose, config):
    reference = camera_at(*pose, size=tuple(config["reference_size_px"]))
    width, height = config["size_px"]
    intrinsic = reference.intrinsic.copy()
    intrinsic[:2, 2] = [(width - 1) / 2, (height - 1) / 2]
    if config.get("projection", "perspective") == "cylinder":
        return CylinderCamera(reference.pose, intrinsic, width, height, reference.world_to_camera)
    return replace(reference, intrinsic=intrinsic, width=width, height=height)


def optical_center(camera):
    rotation = camera.world_to_camera[:, :3]
    return -rotation.T @ camera.world_to_camera[:, 3]


def empty():
    return Cloud(
        *(
            np.empty((0, *s), dtype=t)
            for s, t in [
                ((3,), "f4"),
                ((3,), "f4"),
                ((3, 3), "f4"),
                ((3,), "f4"),
                ((), "f4"),
                ((), "u2"),
            ]
        )
    )


STRIDE = 2


def surface(cam, rgb, depth, valid, source, stride=STRIDE, near_m=None, sigma_px=None):
    """Set splat footprints from local depth derivatives in the two image directions.

    Pixels are sampled every `stride` pixels. With `near_m`, pixels closer than that
    are sampled at every pixel instead, so near content keeps its full image
    resolution and stays closed when a forward-moving camera magnifies it.
    `sigma_px` sets the splat footprint in source pixels (default 0.66 * stride).
    """
    select = valid & np.isfinite(depth) & (depth > 0.15) & (depth < 160)
    if near_m is None:
        return _surface(cam, rgb, depth, select, source, stride, sigma_px)
    near = select & (depth < near_m)
    return _surface(cam, rgb, depth, select & ~near, source, stride, None).append(
        _surface(cam, rgb, depth, near, source, 1, sigma_px))


def _surface(cam, rgb, depth, select, source, stride, sigma_px=None):
    offset = stride // 2
    y, x = np.nonzero(select[offset::stride, offset::stride])
    if not len(x):
        return empty()
    y = y * stride + offset
    x = x * stride + offset
    layer = initialize(
        cam, rgb, np.where(select, depth, np.nan), stride, source, max_depth_m=160
    )
    rays = cam.rays()[y, x]
    z = depth[y, x]
    sigma = 0.66 * stride if sigma_px is None else sigma_px
    right, down = cam.world_to_camera[:2, :3]
    if hasattr(cam, "right_axes"):
        right = cam.right_axes()[x]
    cov = np.zeros_like(layer.covars)
    # At a silhouette, avoid connecting foreground and background with a stretched splat.
    for dx, dy, axis, f in (
        (1, 0, right, cam.intrinsic[0, 0]),
        (0, 1, down, cam.intrinsic[1, 1]),
    ):
        lo = depth[
            np.clip(y - dy, 0, cam.height - 1), np.clip(x - dx, 0, cam.width - 1)
        ]
        hi = depth[
            np.clip(y + dy, 0, cam.height - 1), np.clip(x + dx, 0, cam.width - 1)
        ]
        dz = np.where(
            np.isfinite(hi + lo) & (abs(hi - lo) < 0.05 * z), (hi - lo) * 0.5, 0
        )
        dz = dz.clip(-5 * z / f, 5 * z / f)
        tangent = sigma * ((z / f)[:, None] * axis + dz[:, None] * rays)
        cov += (tangent[:, :, None] * tangent[:, None, :]).astype("f4")
    thickness = (0.13 * stride * z / cam.focal) ** 2
    cov += thickness[:, None, None] * np.eye(3, dtype="f4")
    layer.covars = cov
    layer.opacity[:] = 0.94
    return layer


def camera_path(keyframes, fps):
    path = []
    for start, end in zip(keyframes, keyframes[1:]):
        steps = round((end["time"] - start["time"]) * fps)
        for i in range(steps):
            u = i / steps
            v = u * u * (3 - 2 * u)
            pose = [a + v * (b - a) for a, b in zip(start["pose"], end["pose"], strict=True)]
            path.append([start["time"] + i / fps, *pose])
    path.append([keyframes[-1]["time"], *keyframes[-1]["pose"]])
    return path

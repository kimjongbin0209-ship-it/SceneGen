"""Read captured frames and cameras in OpenCV world-to-camera coordinates."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from tarfile import TarFile, open as open_tar
from tempfile import TemporaryDirectory
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    name: str
    image_path: str
    intrinsic: np.ndarray
    world_to_camera: np.ndarray
    image_size: tuple[int, int]
    distortion: tuple[float, ...] = ()
    fisheye: bool = False

    @property
    def center(self):
        return -self.world_to_camera[:, :3].T @ self.world_to_camera[:, 3]


@dataclass(frozen=True)
class Scene:
    frames: list[Frame]
    read_image: Callable[[str], bytes]

    def load_frame(self, index, long_edge):
        frame = self.frames[index]
        encoded = np.frombuffer(self.read_image(frame.image_path), dtype=np.uint8)
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if gray is None:
            raise ValueError(f"Could not decode {frame.image_path}")
        height, width = gray.shape
        calibrated_width, calibrated_height = frame.image_size
        expected_height = width * calibrated_height / calibrated_width
        if abs(height - expected_height) > 2:
            raise ValueError(f"Image aspect ratio differs from calibration: {frame.image_path}")

        scale = long_edge / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if size != (width, height):
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            gray = cv2.resize(gray, size, interpolation=interpolation)
        intrinsic = resize_intrinsic(frame.intrinsic, frame.image_size, size)

        mask = None
        if frame.fisheye or any(frame.distortion):
            distortion = np.array(frame.distortion, dtype=float)
            if frame.fisheye:
                rectification = cv2.fisheye.initUndistortRectifyMap
            else:
                rectification = cv2.initUndistortRectifyMap
            map_x, map_y = rectification(
                intrinsic, distortion, np.eye(3), intrinsic, size, cv2.CV_32FC1
            )
            gray = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR)
            interior = (map_x >= 2) & (map_y >= 2) & (map_x < size[0] - 2) & (map_y < size[1] - 2)
            mask = interior.astype(np.uint8) * 255
        return gray, intrinsic, mask


def resize_intrinsic(intrinsic, source_size, target_size):
    """Scale OpenCV intrinsics using the same pixel centers as cv2.resize."""
    sx, sy = np.array(target_size, dtype=float) / source_size
    pixel_transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return pixel_transform @ intrinsic


def checked_frame(name, image_path, intrinsic, extrinsic, size, distortion=(), fisheye=False):
    rotation = extrinsic[:, :3]
    if not (
        min(size) > 0
        and intrinsic[0, 0] > 0
        and intrinsic[1, 1] > 0
        and np.isfinite(intrinsic).all()
        and np.isfinite(extrinsic).all()
        and np.isfinite(distortion).all()
        and np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3, rtol=0)
        and np.isclose(np.linalg.det(rotation), 1, atol=1e-3, rtol=0)
    ):
        raise ValueError(f"Invalid camera calibration in frame {name}")
    return Frame(name, image_path, intrinsic, extrinsic, size, distortion, fisheye)


def relative_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a relative scene file name: {name}")
    return path.as_posix()


def read_scene_file(root, name):
    path = (root / relative_name(name)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Scene file is outside its dataset folder: {name}")
    return path.read_bytes()


def re10k_frames(metadata):
    records = metadata["frames"] if isinstance(metadata, dict) else metadata
    frames = []
    for record in records:
        name = str(record["frame_name"])
        c2w = np.asarray(record["transform_matrix"], dtype=float)
        if c2w.shape != (4, 4) or not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f"Invalid RE10K camera-to-world matrix in frame {name}")
        rotation = c2w[:3, :3].T
        extrinsic = np.column_stack((rotation, -rotation @ c2w[:3, 3]))
        intrinsic = np.array(
            [[record["fl_x"], 0, record["cx"]], [0, record["fl_y"], record["cy"]], [0, 0, 1]],
            dtype=float,
        )
        frames.append(checked_frame(
            name, relative_name(record["file_path"]), intrinsic, extrinsic,
            (int(record["w"]), int(record["h"])),
        ))
    return frames


def read_archive_file(archive: TarFile, name):
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError(f"Expected a regular scene file in archive: {name}")
    with archive.extractfile(member) as stream:
        return stream.read()


@contextmanager
def open_re10k(path, scene_id):
    if path.is_dir():
        if path.name != scene_id:
            raise ValueError(f"Expected the extracted RE10K directory {scene_id}")
        root = path.resolve()
        metadata = json.loads(read_scene_file(root, "scene_meta.json"))
        yield Scene(re10k_frames(metadata), lambda name: read_scene_file(root, name))
        return

    with open_tar(path, mode="r:*") as archive:
        metadata = json.loads(read_archive_file(archive, f"{scene_id}/scene_meta.json"))
        yield Scene(re10k_frames(metadata), lambda name: read_archive_file(archive, f"{scene_id}/{name}"))


def colmap_intrinsic(model, parameters):
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        focal, cx, cy, *radial = parameters
        fx = fy = focal
        distortion = (*radial, *(0.0 for _ in range(4 - len(radial)))) if radial else ()
    elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"}:
        fx, fy, cx, cy, *distortion = parameters
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}. Use COLMAP image_undistorter for it.")

    # COLMAP locates the first pixel center at (0.5, 0.5). OpenCV uses (0, 0).
    intrinsic = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]], dtype=float)
    return intrinsic, tuple(distortion), model == "OPENCV_FISHEYE"


def quaternion_rotation(components):
    quaternion = np.asarray(components, dtype=float)
    length = np.linalg.norm(quaternion)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Invalid COLMAP quaternion")
    w, x, y, z = quaternion / length
    vector = np.array([x, y, z])
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (w * w - vector @ vector) * np.eye(3) + 2 * np.outer(vector, vector) + 2 * w * cross


def read_colmap_frames(model_path, images_path):
    cameras = {}
    with (model_path / "cameras.txt").open() as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            camera_id, model, width, height, *params = fields
            intrinsic, distortion, fisheye = colmap_intrinsic(model, list(map(float, params)))
            cameras[camera_id] = (intrinsic, (int(width), int(height)), distortion, fisheye)

    frames = []
    with (model_path / "images.txt").open() as stream:
        for line in stream:
            fields = line.strip().split(maxsplit=9)
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) != 10 or next(stream, None) is None:
                raise ValueError("Expected an image header and a POINTS2D row in images.txt")
            _, qw, qx, qy, qz, tx, ty, tz, camera_id, name = fields
            image_path = relative_name(name)
            if (images_path / image_path).is_file():
                intrinsic, size, distortion, fisheye = cameras[camera_id]
                rotation = quaternion_rotation(list(map(float, (qw, qx, qy, qz))))
                extrinsic = np.column_stack((rotation, list(map(float, (tx, ty, tz)))))
                frames.append(checked_frame(name, image_path, intrinsic, extrinsic, size, distortion, fisheye))
    return sorted(frames, key=lambda frame: [
        int(part) if part.isdigit() else part for part in re.split(r"(\d+)", frame.name)
    ])


def find_colmap_scene(path):
    for directory in (path / "gaussian_splat", path / "nerfstudio", path):
        images = next((directory / name for name in ("images_4", "images") if (directory / name).is_dir()), None)
        models = (directory / "sparse/0", directory / "colmap/sparse/0", directory / "sparse")
        model = next((candidate for candidate in models if any(
            (candidate / f"images.{suffix}").is_file() for suffix in ("bin", "txt")
        )), None)
        if images is not None and model is not None:
            return model, images.resolve()
    raise ValueError(f"Expected a DL3DV image directory and a COLMAP sparse model in {path}")


def open_dl3dv(path):
    model, images = find_colmap_scene(path)
    if (model / "cameras.txt").is_file() and (model / "images.txt").is_file():
        frames = read_colmap_frames(model, images)
    else:
        with TemporaryDirectory(prefix="worldgen-colmap-") as converted:
            try:
                subprocess.run([
                    "colmap", "model_converter", "--input_path", str(model),
                    "--output_path", converted, "--output_type", "TXT",
                ], check=True, capture_output=True, text=True)
            except FileNotFoundError as error:
                raise ValueError("Install COLMAP or provide a sparse model in text format.") from error
            except subprocess.CalledProcessError as error:
                raise ValueError(f"COLMAP model conversion failed: {error.stderr.strip()}") from error
            frames = read_colmap_frames(Path(converted), images)
    return Scene(frames, lambda name: read_scene_file(images, name))

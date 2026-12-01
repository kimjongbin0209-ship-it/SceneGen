"""Save and load Gaussian scene layers, routes, and run records."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .geometry import Cloud, camera_path


SKY = (176, 190, 203)


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_record(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_world(path):
    with np.load(path,allow_pickle=False) as arrays:
        return Cloud(*(arrays[key] for key in ("means","normals","covars","rgb","opacity","sources"))), tuple(arrays["sky"])


def save_layers(checkpoint, primary, background):
    cloud = primary.append(background)
    np.savez_compressed(checkpoint, **vars(cloud), sky=np.asarray(SKY, dtype="u1"),
                        background_start=len(primary), layer_order="background_first")


def layers(path):
    cloud, _ = load_world(path)
    with np.load(path, allow_pickle=False) as data:
        split = int(data["background_start"])
    return cloud.take(slice(0, split)), cloud.take(slice(split, None))


def paths(route_file):
    saved = json.loads(route_file.read_text())
    if "path_t_x_z_yaw" in saved:
        return saved["path_t_x_z_yaw"], 12
    return camera_path(saved["route"], saved["fps"]), saved["fps"]

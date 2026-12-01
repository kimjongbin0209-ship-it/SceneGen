"""Export an interactive Gaussian scene in a self-contained WebGL viewer."""

import gzip
import json
from base64 import b64encode
from pathlib import Path

import numpy as np

from .geometry import camera_at, optical_center
from .scene_io import SKY, load_world


def encode_world(path):
    cloud, sky = load_world(path)
    # Four RGBA32F texels per Gaussian. Keep the stored centers, covariances,
    # colors and opacities at their original precision.
    packed = np.zeros((len(cloud), 16), dtype="<f4")
    packed[:, :3], packed[:, 3] = cloud.means, cloud.opacity
    cov_rows, cov_cols = np.triu_indices(3)
    packed[:, 4:10] = cloud.covars[:, cov_rows, cov_cols]
    packed[:, 10:13] = cloud.rgb
    radius = 3.34 * np.sqrt(np.trace(cloud.covars, axis1=1, axis2=2).max())
    return {
        "count": len(cloud), "sky": [int(value) for value in sky], "cullRadius": float(radius),
        "data": b64encode(gzip.compress(packed.tobytes(), compresslevel=6, mtime=0)).decode("ascii"),
    }


def write_viewer(payload, output):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("@@TOWN_DATA@@", data), encoding="utf-8")


def export_viewer(spec, route, checkpoint, output):
    size = tuple(spec["frame_px"])
    cam = camera_at(*route[0][1:], size=size)
    points = np.asarray(route)[:, 1:3]
    labels = {"front": "정면", "left": "왼쪽", "forward": "앞으로", "right": "오른쪽", "back": "뒤로"}
    inspections = [row for row in spec["route"] if "id" in row]
    bounds = np.r_[points.min(axis=0) - [.45, .33], points.max(axis=0) + [.45, .33]].tolist()
    with np.load(checkpoint, allow_pickle=False) as data:
        item = encode_world(checkpoint) | {"backgroundStart": int(data["background_start"])}
    write_viewer({
        "title": spec["title_ko"], "initialScene": "village", "initialStation": "정면",
        "scenes": {"village": item}, "sceneLabels": {"village": spec["title_ko"]},
        "stations": [(labels[row["id"]], row["pose"]) for row in inspections],
        "stationLinks": True, "path": route,
        "inspection_seconds": [row["time"] for row in inspections],
        "inspectionLabels": [labels[row["id"]] for row in inspections],
        "size": size, "focal": cam.focal, "center": cam.intrinsic[:2, 2].tolist(), "walkSpeed": .48,
        "ground_bounds_m": bounds, "sidewalks_m": [bounds], "buildings": [], "mapTriangles": [],
        "eyeY": float(optical_center(cam)[1]), "mapFar": 160, "farPlane": 160, "background": list(SKY),
    }, output / "viewer.html")

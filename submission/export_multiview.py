"""Export a self-contained before-and-after viewer from two saved Gaussian worlds."""

import argparse
import json
from pathlib import Path

import numpy as np

from complete_multiview import paths
from reconstruction.keyframe_mask import optical_center
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import SKY
from reconstruction.town_viewer import encode_world, write_viewer


def export(config, route, base, world, output):
    path, _ = paths(route)
    size = tuple(config["frame_px"])
    camera = camera_at(*path[0][1:], size=size)
    scenes = {}
    for key, path_npz in (("original", base), ("completed", world)):
        scenes[key] = encode_world(path_npz)
        with np.load(path_npz, allow_pickle=False) as archive:
            if "background_start" in archive:
                scenes[key]["backgroundStart"] = int(archive["background_start"])
    meadow = bool(config.get("subjects"))
    title = "알프스 목초지" if meadow else "수채화 마을"
    labels = (["정면", "왼쪽 사선", "오른쪽 사선", "뒤로 이동"] if meadow
              else ["왼쪽 사선", "오른쪽 사선", "앞으로 이동", "뒤로 이동"])
    route_inspections = config["inspect"] if "inspect" in config else config["inspection"][:len(labels)]
    route_stations = [(label, row["pose"]) for label, row in zip(labels, route_inspections, strict=True)]
    extra_labels = {"Holstein rear": "홀스타인 뒤", "Jersey rear": "저지 뒤"}
    extra_stations = [
        (extra_labels.get(row["label"], row["label"]), row["pose"])
        for row in config.get("inspection", ())[len(labels):]
    ]
    stations = route_stations + extra_stations
    poses = np.asarray(path)[:, 1:]
    # Treat a 25-degree yaw change as one meter when finding the nearest tour stop.
    seconds = [
        path[np.linalg.norm((poses - pose) * [1, 1, .04], axis=1).argmin()][0]
        for _, pose in route_stations
    ]
    coordinates = np.concatenate((poses[:, :2], np.array([pose[:2] for _, pose in stations])))
    bounds = np.r_[coordinates.min(axis=0) - .5, coordinates.max(axis=0) + .5].tolist()
    write_viewer({
        "title": title, "initialScene": "completed",
        "scenes": scenes, "sceneLabels": {"original": "보강 전", "completed": "보강 후"},
        "stations": stations, "stationLinks": True, "path": path,
        "inspection_seconds": seconds, "inspectionLabels": labels,
        "size": size, "focal": camera.focal, "center": camera.intrinsic[:2, 2].tolist(),
        "eyeY": float(optical_center(camera)[1]), "ground_bounds_m": bounds,
        "sidewalks_m": [bounds], "walkSpeed": .9 if meadow else .5,
        "buildings": [], "mapTriangles": [], "mapFar": 160, "farPlane": 160, "background": list(SKY),
    }, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "route", "base", "world", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(json.loads(args.input.read_text()), args.route, args.base, args.world, args.output)

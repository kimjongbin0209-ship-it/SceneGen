"""Measure DA3 relief and retained Gaussian offsets on a shared facade."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_selection.maps import CELL_METERS
from .geometry import interior, pixels_at
from .town import RELIEF_M, load_world
from .town_geometry import Town, camera_at


def distribution(values):
    p05, median, p95 = np.percentile(values, [5, 50, 95])
    return {"samples": len(values), "median_m": float(median),
            "p05_m": float(p05), "p95_m": float(p95),
            "p05_to_p95_m": float(p95 - p05)}


def sample_facade(face):
    first_low, first_high, last_low, last_high = face.bounds
    u, v = np.meshgrid(np.arange(first_low + .08, first_high - .08, .03),
                       np.arange(last_low + .08, last_high - .08, .03))
    points = np.empty((u.size, 3), np.float32)
    points[:, face.axis] = face.coordinate
    points[:, face.plane_axes] = np.column_stack([u.ravel(), v.ravel()])
    return points


def wall_depth(shot_path, shot, town, camera, face_id, samples):
    raw = np.load(shot_path / "da3.npy", allow_pickle=False)
    fit = shot["depth_fit"]
    if "scale" not in fit:
        raise ValueError(f"Depth calibration failed for {shot_path}.")
    fitted = raw * fit["scale"] + fit["shift_m"]
    depth, plane = town.cast(camera)
    face = town.faces[face_id - 1]
    sign = -face.sign * camera.rays()[..., face.axis]
    relief = sign * (fitted - depth)
    valid = (plane == face_id) & interior(depth) & np.isfinite(relief) & (fitted > .03)
    pixels, on_screen = pixels_at(camera.project(samples)[0], camera)
    x, y = pixels.T
    common = on_screen & valid[y, x]
    sampled = np.where(common, relief[y, x], np.nan)
    return sampled, np.where(valid, relief, np.nan).astype(np.float32)


def gaussian_offsets(world, face):
    a, b = face.plane_axes
    low_a, high_a, low_b, high_b = face.bounds
    x = world.means
    signed = -face.sign * (x[:, face.axis] - face.coordinate)
    match = ((world.normals[:, face.axis] == face.sign) & (np.abs(signed) < RELIEF_M + .001)
             & (x[:, a] >= low_a) & (x[:, a] <= high_a) & (x[:, b] >= low_b) & (x[:, b] <= high_b))
    values = signed[match]
    if not len(values):
        raise ValueError("The saved world contains no centers on the selected facade.")
    return distribution(values) | {"max_abs_m": float(np.max(np.abs(values))),
                                   "unmoved_fraction": float((abs(values) < 1e-5).mean())}


def inspect(probe, face_id, report_path):
    data = json.loads((probe / "compare.json").read_text())
    if len(data["views"]) != 2:
        raise ValueError("The facade diagnostic needs two camera views.")
    rows = []
    for style in data["styles"]:
        folder = probe / style["id"]
        town = Town(json.loads((folder / "plan.json").read_text()))
        if not 1 <= face_id <= len(town.faces):
            raise ValueError("The facade index is outside the map.")
        face = town.faces[face_id - 1]
        if face.axis == 1:
            raise ValueError("A vertical facade is required.")
        samples = sample_facade(face)
        readings = []
        for shot in style["shots"]:
            name = shot["id"]
            ref = next(row for row in town.plan["references"] if row[0] == name)
            camera = camera_at(*ref[1:])
            reading, image = wall_depth(folder / "shots" / name, shot, town, camera, face_id, samples)
            readings.append(reading)
            np.save(folder / f"{name}-facade-relief.npy", image, allow_pickle=False)
        paired = np.isfinite(readings).all(axis=0)
        if paired.sum() < 100:
            raise ValueError("The test needs at least 100 facade locations visible from both cameras.")
        a, b = (reading[paired] for reading in readings)
        views = {shot["id"]: distribution(reading) for shot, reading in zip(style["shots"], (a, b), strict=True)}
        difference = a - b
        world, _ = load_world(folder / "world.npz")
        rows.append({"id": style["id"], "shared_facade_samples": int(paired.sum()),
                     "da3_wall_normal_residual": views,
                     "median_between_views_abs_m": float(np.median(abs(difference))),
                     "median_between_views_centered_abs_m": float(np.median(abs(difference - np.median(difference)))),
                     "gaussian_wall_normal_offset": gaussian_offsets(world, face)})
    write_report(report_path, {"face": face_id, "positive": "behind the authored facade", "styles": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--face", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    inspect(args.probe, args.face, args.report)


if __name__ == "__main__":
    main()

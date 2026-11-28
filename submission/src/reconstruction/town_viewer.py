"""Export the two frozen town worlds as a self-contained browser viewer."""

from argparse import ArgumentParser
from base64 import b64encode
import gzip
import json
from pathlib import Path

import numpy as np

from .bundle import digest
from .town import MISSING_COLOR, load_world
from .town_geometry import FAR, Town, camera_at


SCENES = {
    "B": ("town-selected-plan.json", "town-world.npz", "town-metrics.json"),
    "D": ("town-realistic-plan.json", "town-world-realistic.npz", "town-realistic-metrics.json"),
}
MAP_KEYS = ("ground_bounds_m", "sidewalks_m", "buildings", "path", "inspection_seconds")


def encode_world(path):
    return encode_cloud(*load_world(path))


def encode_cloud(cloud, sky):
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


def background_triangles(town):
    vertices = []
    for face in town.faces:
        a, b = face.plane_axes
        low_a, high_a, low_b, high_b = face.bounds
        corners = np.empty((4, 3))
        corners[:, face.axis] = face.coordinate
        corners[:, a] = [low_a, high_a, high_a, low_a]
        corners[:, b] = [low_b, low_b, high_b, high_b]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        indices = [0, 1, 2, 0, 2, 3] if normal[face.axis] * face.sign > 0 else [0, 2, 1, 0, 3, 2]
        vertices.extend(corners[indices].ravel().tolist())
    return vertices


def write_viewer(payload, output):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("@@TOWN_DATA@@", data), encoding="utf-8")


def export(evidence, output):
    scenes = {}
    plans = {}
    for name, (plan_file, world_file, metrics_file) in SCENES.items():
        plan_path, world_path = evidence / plan_file, evidence / world_file
        baseline = json.loads((evidence / metrics_file).read_text())
        if (digest(plan_path), digest(world_path)) != (baseline["plan_sha256"], baseline["world_file_sha256"]):
            raise ValueError(f"Expected the frozen town plan and world for scene {name}.")
        plans[name] = json.loads(plan_path.read_text())
        scenes[name] = encode_world(world_path)
    shared = {key: plans["D"][key] for key in MAP_KEYS}
    if any(shared[key] != plans["B"][key] for key in shared):
        raise ValueError("The town viewer requires both worlds to share a map and cameras.")
    town = Town(plans["D"])
    camera = camera_at(*town.at_time(0.0))
    origin_y = float(-camera.world_to_camera[1, 3] / camera.world_to_camera[1, 1])
    payload = {
        **shared, "scenes": scenes, "size": [camera.width, camera.height],
        "focal": camera.focal, "center": camera.intrinsic[:2, 2].tolist(), "eyeY": origin_y,
        "mapFar": FAR, "background": MISSING_COLOR, "mapTriangles": background_triangles(town),
    }
    write_viewer(payload, output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parents[1] / "docs" / "experiment-04" / "evidence"
    export(evidence, args.output)


if __name__ == "__main__":
    main()

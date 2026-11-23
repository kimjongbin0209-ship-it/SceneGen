"""Prepare scene-disjoint Replica image pairs for the internal SDXL LoRA pilot."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import gc
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, save_rgb
from .completion_geometry import depth_tolerance
from .geometry import Camera, fit_depth, interior, nearest_observations
from .re10k import CapturedPose, estimate_one
from .replica_completion import DEPTH_SCALE, NATIVE, NATIVE_K, ReplicaView, camera_record, load_split


SIZE = (512, 384)
MIN_KEEP = 0.20
MIN_EDIT = 0.08
# Reprojection: nearest splat within RADIUS_PX, then erode the reliable mask by ERODE_PX.
RADIUS_PX = 1.5
ERODE_PX = 6
PLANE_MARGIN_M = .45  # how far a fitted wall/floor plane extends beyond its observed patch


@dataclass(frozen=True)
class Frame:
    native: ReplicaView

    @property
    def crop(self):
        width, height = self.native.native
        cropped_width = min(width, round(height * SIZE[0] / SIZE[1]))
        cropped_height = min(height, round(width * SIZE[1] / SIZE[0]))
        return (width - cropped_width) // 2, (height - cropped_height) // 2, cropped_width, cropped_height

    @property
    def camera(self):
        x, y, width, height = self.crop
        camera = self.native.camera
        shift = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
        return replace(camera, intrinsic=shift @ camera.intrinsic, width=width, height=height).resized(*SIZE)

    def read_rgb(self):
        x, y, width, height = self.crop
        return cv2.resize(self.native.read_rgb()[y:y+height, x:x+width], SIZE, interpolation=cv2.INTER_AREA)

    def read_depth(self):
        x, y, width, height = self.crop
        return cv2.resize(self.native.read_depth()[y:y+height, x:x+width], SIZE, interpolation=cv2.INTER_NEAREST_EXACT)


def nice_frames(root, scene, indices):
    directory = root / scene
    trajectory = np.loadtxt(directory / "traj.txt").reshape(-1, 4, 4)
    frames = {}
    for index in sorted(indices):
        c2w = trajectory[index].copy()
        c2w[:3, 1:3] *= -1
        camera = Camera(CapturedPose(c2w[:3, 3]), NATIVE_K, *NATIVE, np.linalg.inv(c2w)[:3])
        rgb = directory / "results" / f"frame{index:06d}.jpg"
        depth = directory / "results" / f"depth{index:06d}.png"
        frames[index] = Frame(ReplicaView(str(index), index, camera, rgb, depth, NATIVE, DEPTH_SCALE))
    return frames


def position(camera):
    return -camera.world_to_camera[:, :3].T @ camera.world_to_camera[:, 3]


def fit_planes(points, colors, margin=PLANE_MARGIN_M):
    """Find up to three finite, dominant planar patches in the input depth."""
    rng = np.random.default_rng(378040)
    planes = []
    for _ in range(3):
        if len(points) < 150:
            break
        triplets = points[rng.integers(len(points), size=(80, 3))]
        normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
        length = np.linalg.norm(normals, axis=1)
        valid = length > 1e-4
        normals = normals[valid] / length[valid, None]
        if not len(normals):
            break
        distances = points @ normals.T - (triplets[valid, 0] * normals).sum(axis=1)
        group = np.abs(distances) < .045
        inliers = group[:, np.argmax(group.sum(axis=0))]
        if inliers.sum() < max(100, len(points) * .12):
            break
        patch = points[inliers]
        center = patch.mean(axis=0)
        _, _, basis = np.linalg.svd(patch - center, full_matrices=False)
        low, high = np.quantile((patch - center) @ basis[:2].T, (.02, .98), axis=0)
        planes.append((center, basis, low - margin, high + margin, np.median(colors[inliers], axis=0)))
        points, colors = points[~inliers], colors[~inliers]
    return planes


def reference_geometry(frame, model, plane_margin=PLANE_MARGIN_M, sensor=True):
    """Reference points for the guide.  ``sensor=False`` uses DA3's metric depth as is, with no
    sensor-depth calibration or filtering, as a generated world (which has no depth sensor) would."""
    camera = frame.camera
    rgb, observed = frame.read_rgb(), frame.read_depth()
    raw = estimate_one(model, rgb, camera)
    if sensor:
        calibrated, trace = fit_depth(raw, observed, observed > 0)
        valid = interior(observed) & interior(calibrated)
        valid &= abs(calibrated - observed) <= depth_tolerance(observed)
    else:
        calibrated, trace = np.where(np.isfinite(raw), raw, 0).astype(np.float32), {"sensor_depth": False}
        valid = interior(calibrated)
        observed = calibrated
    rays, origin = camera.rays(), position(camera)
    points = origin + rays[valid] * calibrated[valid, None]
    sample = interior(observed)[3::8, 3::8]
    plane_points = origin + rays[3::8, 3::8][sample] * observed[3::8, 3::8][sample, None]
    plane_colors = rgb[3::8, 3::8][sample]
    return SimpleNamespace(means=points.astype(np.float32), colors=rgb[valid],
                           planes=fit_planes(plane_points, plane_colors, plane_margin),
                           background=np.median(rgb.reshape(-1, 3), axis=0), calibration=trace)


def disc(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def reproject(source, target, radius_px=RADIUS_PX, erode_px=ERODE_PX, open_px=0):
    """Reliable reprojected pixels.  ``erode_px`` shrinks them uniformly (the original rule);
    ``open_px`` instead removes only slivers and specks thinner than the disc, keeping large
    reliable regions whole so the recovered pixels stay locked with a smoother boundary."""
    index, depth = nearest_observations(source, target, radius_px)
    reliable = interior(depth) & (index >= 0)
    keep = cv2.erode(reliable.astype(np.uint8), disc(erode_px)) > 0 if erode_px else reliable
    if open_px:
        keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, disc(open_px)) > 0
    return index, np.where(keep, depth, 0), keep


def guide_image(source, camera, index, keep):
    shape = keep.shape
    rgb = np.broadcast_to(np.rint(source.background).astype(np.uint8), (*shape, 3)).copy()
    distance = np.full(shape, np.inf)
    ray, origin = camera.rays(), position(camera)
    for center, basis, low, high, color in source.planes:
        velocity = ray @ basis[2]
        depth = np.divide((center - origin) @ basis[2], velocity, out=np.zeros(shape),
                          where=np.abs(velocity) > 1e-5)
        uv = (origin - center) @ basis[:2].T + (ray @ basis[:2].T) * depth[..., None]
        valid = (depth > .05) & (depth < distance) & (uv >= low).all(axis=2) & (uv <= high).all(axis=2)
        distance[valid] = depth[valid]
        rgb[valid] = np.rint(color).astype(np.uint8)
    rgb[keep] = source.colors[index[keep]]
    return rgb


def save_pair(output, row, source, ref, target, projection):
    index, depth, keep = projection
    keep_fraction = float(keep.mean())
    row = row | {
        "reference": ref.native.index, "target": target.native.index,
        "distance_m": float(np.linalg.norm(position(ref.camera) - position(target.camera))),
        "keep_fraction": keep_fraction,
        "reference_camera": camera_record(ref.camera), "target_camera": camera_record(target.camera),
        "depth_calibration": source.calibration,
        "source_sha256": digest(ref.native.rgb_path),
        "source_input_depth_sha256": digest(ref.native.depth_path),
    }
    if not MIN_KEEP <= keep_fraction <= 1 - MIN_EDIT:
        return row | {"excluded": "outside_preservation_range"}
    pair_id = f"{row['split']}/{row['scene']}/{row['reference']:06d}-{row['target']:06d}"
    directory = output / pair_id
    directory.mkdir(parents=True, exist_ok=False)
    save_rgb(directory / "guide.png", guide_image(source, target.camera, index, keep))
    save_rgb(directory / "reference.png", ref.read_rgb())
    if not cv2.imwrite(str(directory / "edit.png"), (~keep).astype(np.uint8) * 255):
        raise OSError(directory / "edit.png")
    # Target pixels are consumed only after the guide and mask have been finalized.
    save_rgb(directory / "target.png", target.read_rgb())
    if row["split"] == "test":
        np.savez_compressed(directory / "geometry.npz", reference_depth=depth, target_depth=target.read_depth())
    filenames = ("guide.png", "edit.png", "reference.png", "target.png")
    return row | {"id": pair_id, "hashes": {name: digest(directory / name) for name in filenames}}


def prepare(data, scene_plan, test_data, test_plans, da3, output, *, splits=("train", "dev"),
            radius_px=RADIUS_PX, erode_px=ERODE_PX, open_px=0, plane_margin=PLANE_MARGIN_M, sensor=True):
    import torch
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget

    cv2.setNumThreads(1)
    scenes = json.loads(scene_plan.read_text())
    test_ids = [json.loads(path.read_text())["scene"] for path in test_plans]
    identities = [item["scene"] for item in scenes] + test_ids
    if len(identities) != len(set(identities)) or {item["split"] for item in scenes} != {"train", "dev"}:
        raise ValueError("Training, development and test must contain distinct scene identities.")
    scenes = [item for item in scenes if item["split"] in splits]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("load_da3"):
            model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
        for scene in scenes:
            pairs = scene["pairs"]
            frames = nice_frames(data, scene["scene"], {i for pair in pairs for i in pair})
            sources = {}
            context = {key: scene[key] for key in ("scene", "split", "release", "prompt")}
            with memory.measure(scene["scene"]):
                for a, b in pairs:
                    if a not in sources:
                        sources[a] = reference_geometry(frames[a], model, plane_margin, sensor)
                    projection = reproject(sources[a], frames[b].camera, radius_px, erode_px, open_px)
                    rows.append(save_pair(output, context, sources[a], frames[a], frames[b], projection))
            count = sum(row["scene"] == scene["scene"] and "id" in row for row in rows)
            print(scene["scene"], scene["split"], count, "pairs accepted of", len(pairs), flush=True)
        for path in test_plans:
            plan, references, inspection, _, trajectory = load_split(test_data, path)
            refs = [Frame(view) for view in references]
            context = {"scene": plan["scene"], "split": "test", "release": plan["release"],
                       "prompt": plan["prompt"], "trajectory_sha256": trajectory}
            with memory.measure(plan["scene"]):
                sources = [reference_geometry(frame, model, plane_margin, sensor) for frame in refs]
                for view in inspection:
                    target = Frame(view)
                    ranked = []
                    for source, ref in zip(sources, refs, strict=True):
                        if ref.native.index < view.index:
                            projection = reproject(source, target.camera, radius_px, erode_px, open_px)
                            fraction = float(projection[-1].mean())
                            eligible = MIN_KEEP <= fraction <= 1 - MIN_EDIT
                            distance = np.linalg.norm(position(ref.camera) - position(target.camera))
                            ranked.append(((not eligible, distance, -fraction), source, ref, projection))
                    _, source, ref, projection = min(ranked, key=lambda entry: entry[0])
                    rows.append(save_pair(output, context | {"inspection": view.id},
                                          source, ref, target, projection))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_report(output / "pairs.json", {"size_px": SIZE, "da3": da3.name, "scenes": identities,
                                         "preservation_fraction_range": [MIN_KEEP, 1 - MIN_EDIT],
                                         "reprojection": {"radius_px": radius_px, "erode_px": erode_px,
                                                          "open_px": open_px, "plane_margin_m": plane_margin,
                                                          "sensor_calibrated_reference": sensor},
                                         "pairs": rows, "vram": memory.report()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("scene_plan", type=Path)
    parser.add_argument("--test-data", type=Path)
    parser.add_argument("--test-plans", type=Path, nargs="*", default=(),
                        help="Omit only to prepare train/dev pairs (e.g. inpainting dev sweeps).")
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="*", choices=("train", "dev"), default=["train", "dev"],
                        help="Train/dev scenes to prepare; pass none to prepare only --test-plans.")
    parser.add_argument("--radius-px", type=float, default=RADIUS_PX)
    parser.add_argument("--erode-px", type=int, default=ERODE_PX)
    parser.add_argument("--open-px", type=int, default=0)
    parser.add_argument("--plane-margin", type=float, default=PLANE_MARGIN_M)
    parser.add_argument("--no-sensor-depth", action="store_true",
                        help="Reproject raw DA3 metric depth (no sensor calibration), as in a generated world.")
    args = parser.parse_args()
    if args.test_plans and args.test_data is None:
        parser.error("--test-plans needs --test-data")
    prepare(args.data, args.scene_plan, args.test_data, args.test_plans, args.da3, args.output,
            splits=args.splits, radius_px=args.radius_px, erode_px=args.erode_px, open_px=args.open_px,
            plane_margin=args.plane_margin, sensor=not args.no_sensor_depth)


if __name__ == "__main__":
    main()

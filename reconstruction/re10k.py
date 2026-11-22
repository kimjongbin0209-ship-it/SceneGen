"""Evaluate two sequential Gaussian worlds on fixed RE10K cameras."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from pose_validation.datasets import Frame, open_re10k, resize_intrinsic
from pose_validation.geometry import LONG_EDGE, LinkVerifier
from .__main__ import BUDGET, STRIDE
from .geometry import Camera, initialize, merge, nearest_observations
from .re10k_geometry import REFS, ROLES, TESTS, align_depths, input_pairs, score_test, test_tracks


@dataclass(frozen=True)
class CapturedPose:
    center_m: np.ndarray

    @property
    def center(self):
        # Gaussian initialization expects the camera center in grid cells.
        return self.center_m / CELL_METERS


class Captures:
    def __init__(self, frames, rgbs):
        self.frames = frames
        self.rgbs = rgbs

    def load_frame(self, index, long_edge):
        rgb = self.rgbs[index]
        if max(rgb.shape[:2]) != long_edge:
            raise ValueError("Reference images and feature tracking must have the same resolution.")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.frames[index].intrinsic, None


def frame_indices(count):
    if count < len(ROLES):
        raise ValueError("Fewer than 13 frames with cameras.")
    return np.rint(np.linspace(0, count - 1, len(ROLES))).astype(int).tolist()


def resize_capture(pixels, frame_name):
    rgb = cv2.imdecode(pixels, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        raise ValueError(f"Could not decode frame {frame_name}.")
    height, width = rgb.shape[:2]
    scale = LONG_EDGE / max(width, height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    if size != (width, height):
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), size


def tar_captures(path, scene_id, names=None):
    with open_re10k(path, scene_id) as scene:
        source = scene.frames
        if names is None:
            indices = frame_indices(len(source))
        else:
            by_name = {frame.name: i for i, frame in enumerate(source)}
            indices = [by_name[name] for name in names]
            if len(indices) != len(ROLES) or sorted(set(indices)) != indices:
                raise ValueError("A fixed plan must have 13 distinct chronological frames.")
        frames, rgbs = [], []
        for i in indices:
            frame = source[i]
            pixels = np.frombuffer(scene.read_image(frame.image_path), dtype=np.uint8)
            rgb, size = resize_capture(pixels, frame.name)
            if not np.isclose(size[0] / size[1], frame.image_size[0] / frame.image_size[1], rtol=0.007):
                raise ValueError(f"Camera aspect ratio differs from RGB in {frame.name}.")
            k = resize_intrinsic(frame.intrinsic, frame.image_size, size)
            frames.append(Frame(frame.name, frame.image_path, k, frame.world_to_camera, size))
            rgbs.append(rgb)
    return Captures(frames, rgbs)


def shard_captures(record):
    from pose_validation.datasets import checked_frame

    timestamps = record["timestamps"].numpy()
    parameters = record["cameras"].numpy().astype(float)
    frames, rgbs = [], []
    if len(timestamps) != len(parameters) or len(timestamps) != len(record["images"]):
        raise ValueError("Camera, timestamp and frame counts differ.")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps are not strictly chronological.")
    for i in frame_indices(len(timestamps)):
        timestamp = str(timestamps[i])
        rgb, size = resize_capture(record["images"][i].numpy(), timestamp)
        w, h = size
        fx, fy, cx, cy = parameters[i, :4]
        k = np.array([[fx * w, 0, cx * w], [0, fy * h, cy * h], [0, 0, 1]])
        w2c = parameters[i, 6:].reshape(3, 4)
        frames.append(checked_frame(timestamp, timestamp, k, w2c, size))
        rgbs.append(rgb)
    return Captures(frames, rgbs)


def reconstruction_camera(frame, origin, scale):
    w2c = frame.world_to_camera.copy()
    w2c[:, 3] = (w2c[:, 3] + w2c[:, :3] @ origin) * scale
    pose = CapturedPose(-w2c[:, :3].T @ w2c[:, 3])
    return Camera(pose, frame.intrinsic, *frame.image_size, w2c)


def estimate_one(model, rgb, camera, *, with_aux=False):
    import torch

    with torch.inference_mode():
        prediction = model.inference(image=[rgb], process_res=504,
                                     process_res_method="upper_bound_resize", infer_gs=False)
        canonical = np.asarray(prediction.depth[0], dtype=np.float32)
    if canonical.ndim != 2 or min(canonical.shape) <= 0:
        raise ValueError(f"Invalid DA3 depth dimensions {canonical.shape}.")
    proc_h, proc_w = canonical.shape
    metric = canonical * (camera.resized(proc_w, proc_h).focal / 300.0)
    valid = np.isfinite(metric) & (metric > 0)
    size = camera.width, camera.height
    resized = cv2.resize(np.where(valid, metric, 0), size, interpolation=cv2.INTER_LINEAR)
    weights = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    resized[weights < 0.999] = np.nan
    if with_aux:
        aux = {}
        for name in ("conf", "sky"):
            value = getattr(prediction, name, None)
            if value is not None:
                sample = np.asarray(value[0], dtype=np.float32)
                if sample.shape != canonical.shape:
                    raise ValueError(f"Unexpected DA3 {name} dimensions {sample.shape}.")
                aux[name] = cv2.resize(sample, size, interpolation=cv2.INTER_NEAREST)
        return resized, aux
    return resized


class Experiment:
    def __init__(self, checkpoint, memory):
        from depth_anything_3.api import DepthAnything3
        from .cuda import Renderer

        self.memory = memory
        self.renderer = Renderer()
        with memory.measure("da3_model"):
            self.model = DepthAnything3.from_pretrained(checkpoint).eval().to("cuda")

    def evaluate(self, captures):
        from .cuda import fit_affine

        begin = perf_counter()
        frames = captures.frames
        verifier = LinkVerifier(captures, support_step=1)
        pairs = input_pairs(verifier)
        origin = frames[0].center
        with self.memory.measure("depth"):
            depths = {i: estimate_one(self.model, captures.rgbs[i],
                                      reconstruction_camera(frames[i], origin, 1.0)) for i in REFS}
        scale, calibration = align_depths(verifier, pairs, depths)
        cameras = [reconstruction_camera(frame, origin, scale) for frame in frames]
        worlds = {"before": None, "after": None}
        past = {name: [] for name in worlds}
        history = []
        with self.memory.measure("fusion"):
            for index, i in enumerate(REFS):
                camera = cameras[i]
                layer = initialize(camera, captures.rgbs[i], depths.pop(i), STRIDE, 1 << index)
                if worlds["after"] is None:
                    aligned, affine = layer, {"accepted": False, "reason": "base_view"}
                else:
                    aligned, affine = fit_affine(worlds["after"], layer, camera, self.renderer)
                counts = {}
                for name, incoming in (("before", layer), ("after", aligned)):
                    worlds[name], counts[name] = merge(worlds[name], incoming, camera, past[name], 3.0)
                    past[name].append((camera, nearest_observations(worlds[name], camera, 2.5)[1]))
                history.append({"view": ROLES[i], **calibration[i], "affine": affine, "fusion": counts})

        with self.memory.measure("inspection"):
            tracks = {i: test_tracks(verifier, pairs, i) for i in TESTS}
            source_views = sorted({int(source) for track in tracks.values() for source in track.source})
            rendered_inputs = {}
            for name, world in worlds.items():
                rendered_inputs[name] = {}
                for source in source_views:
                    rgbz, alpha, _ = self.renderer.rasterize(world, cameras[source])
                    rendered_inputs[name][source] = (rgbz[..., 3].copy(), alpha)
            scores = [{"view": ROLES[i], "frame": frames[i].name,
                       **score_test(self.renderer, worlds, i, cameras, tracks[i], scale, rendered_inputs)}
                      for i in TESTS]

        views = [{"view": role, "frame": frame.name, "size": list(frame.image_size),
                  "intrinsic": frame.intrinsic.tolist(), "world_to_camera_source": frame.world_to_camera.tolist(),
                  "rgb_sha256": sha256(rgb).hexdigest()}
                 for role, frame, rgb in zip(ROLES, frames, captures.rgbs, strict=True)]
        return {"status": "completed", "seconds": perf_counter() - begin, "scene_scale": scale,
                "scale_origin_source": origin.tolist(), "views": views, "fusion": history, "inspection": scores,
                "rendering": "gsplat RGB+ED", "vram_stages": dict(self.memory.stages)}


def main():
    from .cuda import MODEL_ID, MemoryBudget

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    plans = json.loads(args.plans.read_text()) if args.plans else {}
    args.output.mkdir(parents=True, exist_ok=False)
    with MemoryBudget(BUDGET) as memory:
        experiment = Experiment(args.model, memory)
        for path in args.archives:
            plan = plans.get(path.stem, {})
            captures = tar_captures(path, path.stem, plan.get("frames"))
            try:
                result = experiment.evaluate(captures)
            except ValueError as exc:
                result = {"status": "unscorable", "reason": str(exc)}
            result.update(scene=path.stem, input_archive=path.name, inspection_labels=plan.get("labels", {}))
            write_report(args.output / f"{path.stem}.json", result)
            print(path.stem, result["status"], flush=True)
    write_report(args.output / "runtime.json", {"model": args.model, "vram": memory.report()})


if __name__ == "__main__":
    main()

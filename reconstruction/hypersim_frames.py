"""Fetch a reproducible scene-disjoint Hypersim pilot from Apple's public archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import cv2
import h5py
import numpy as np


REVISION = "3463c5c4a75f3cbfc65ed31cfd6e87204b3a2254"
META = f"https://raw.githubusercontent.com/apple/ml-hypersim/{REVISION}"
SCENES = {
    "train": ["ai_001_001", "ai_001_002", "ai_001_003", "ai_001_004"],
    "val": ["ai_003_010", "ai_004_003"],
    "test": ["ai_001_010", "ai_003_007"],
}
INDICES = list(range(0, 96, 6))
SIZE = (512, 384)


def fetch(url, *options):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "90", *options, url])


class Archive(io.RawIOBase):
    def __init__(self, scene):
        self.url = (
            f"https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip"
        )
        probe = fetch(self.url + "?range=0-0", "-r", "0-0", "-D", "-", "-o", "/dev/null")
        self.length = int(re.search(rb"content-range: bytes 0-0/(\d+)", probe, re.I)[1])
        self.offset, self.begin, self.buffer = 0, 0, b""

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, self.length)[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def seekable(self):
        return True

    def read(self, n=-1):
        start = self.offset
        stop = self.length if n < 0 else min(self.length, start + n)
        if stop <= start:
            return b""
        if not self.begin <= start < stop <= self.begin + len(self.buffer):
            end = min(self.length, max(stop, start + 65536))
            span = f"{start}-{end - 1}"
            self.buffer = fetch(self.url + "?range=" + span, "-r", span)
            if len(self.buffer) != end - start:
                raise ValueError("Hypersim archive server did not honor the requested range")
            self.begin = start
        self.offset = stop
        return self.buffer[start - self.begin : stop - self.begin]


def matrix(blob):
    with h5py.File(io.BytesIO(blob)) as f:
        return f["dataset"][:].astype(np.float64)


def csv_rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode())))


def scene_frames(root, scene, split, permitted, camera):
    out = root / scene
    out.mkdir(exist_ok=True)
    ar = Archive(scene)
    with ZipFile(ar) as z:

        def read(path):
            return z.read(scene + "/" + path)

        scale = float(
            next(
                r["parameter_value"]
                for r in csv_rows(read("_detail/metadata_scene.csv"))
                if r["parameter_name"] == "meters_per_asset_unit"
            )
        )
        path = "_detail/cam_00/camera_keyframe_"
        centers = matrix(read(path + "positions.hdf5")) * scale
        axes = matrix(read(path + "orientations.hdf5")) @ np.diag([1.0, -1.0, -1.0])
        frames = matrix(read(path + "frame_indices.hdf5")).ravel().astype(int)
        width, height = SIZE
        nw, nh = (int(float(camera["settings_output_img_" + k])) for k in ("width", "height"))
        # OpenGL NDC to pixel centers; camera X right, Y down, Z forward.
        proj = np.array([[float(camera[f"M_proj_{i}{j}"]) for j in range(4)] for i in range(4)])
        if not np.allclose(proj[[0, 1], [1, 0]], 0):
            raise ValueError("Unsupported skewed Hypersim camera")
        k = np.array(
            [
                [width * proj[0, 0] / 2, 0, (width - 1 - width * proj[0, 2]) / 2],
                [0, height * proj[1, 1] / 2, (height - 1 + height * proj[1, 2]) / 2],
                [0, 0, 1],
            ]
        )
        y, x = np.indices((height, width))
        sy = np.clip(np.rint((y + 0.5) * nh / height - 0.5).astype(int), 0, nh - 1)
        sx = np.clip(np.rint((x + 0.5) * nw / width - 0.5).astype(int), 0, nw - 1)
        # Use the actual sampled native ray for conversion from ray length to Z.
        rays_native = np.stack(
            (
                ((sx + 0.5) * width / nw - 0.5 - k[0, 2]) / k[0, 0],
                ((sy + 0.5) * height / nh - 0.5 - k[1, 2]) / k[1, 1],
                np.ones_like(x),
            ),
            axis=-1,
        )
        for frame in INDICES:
            if frame not in permitted:
                continue
            file = out / f"{frame:04d}.npz"
            if file.exists():
                continue
            idx = list(frames).index(frame)
            prefix = f"images/scene_cam_00_{{}}/frame.{frame:04d}."
            jpg = read(prefix.format("final_preview") + "tonemap.jpg")
            rgb = cv2.cvtColor(
                cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
            if rgb.shape[:2] != (nh, nw):
                raise ValueError("RGB dimensions do not match the official projection")
            dist = matrix(read(prefix.format("geometry_hdf5") + "depth_meters.hdf5"))[sy, sx]
            depth = (dist / np.linalg.norm(rays_native, axis=2)).astype(np.float32)
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = axes[idx], centers[idx]
            if not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-5):
                raise ValueError("Invalid camera axes")
            if frame == INDICES[0]:
                truth = matrix(read(prefix.format("geometry_hdf5") + "position.hdf5"))[sy, sx] * scale
                predicted = ((rays_native * depth[..., None]) @ axes[idx].T) + centers[idx]
                error = np.linalg.norm(predicted - truth, axis=2)
                good = np.isfinite(error) & (depth > 0)
                median = float(np.median(error[good] / depth[good]))
                if median > 0.01:
                    raise ValueError(f"Position audit failed for {scene}: {median}")
                (out / "camera.json").write_text(
                    json.dumps(
                        {
                            "median_position_error_over_depth": median,
                            "scale_m": scale,
                            "scene": scene,
                            "split": split,
                            "source": ar.url,
                            "camera": "cam_00",
                        }
                    )
                )
            with (out / "frame.tmp").open("wb") as stream:
                np.savez_compressed(
                    stream, rgb=cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA), depth=depth, K=k, c2w=c2w
                )
            (out / "frame.tmp").replace(file)
    print(split, scene, len(list(out.glob("*.npz"))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name, path in (
        ("split", "evermotion_dataset/analysis/metadata_images_split_scene_v1.csv"),
        ("cameras", "contrib/mikeroberts3000/metadata_camera_parameters.csv"),
    ):
        dest = args.root / (name + ".csv")
        if not dest.exists():
            dest.write_bytes(fetch(f"{META}/{path}"))
    split_rows = csv_rows((args.root / "split.csv").read_bytes())
    cameras = {r["scene_name"]: r for r in csv_rows((args.root / "cameras.csv").read_bytes())}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = []
        for partition, scenes in SCENES.items():
            for name in scenes:
                valid = {
                    int(r["frame_id"])
                    for r in split_rows
                    if r["scene_name"] == name
                    and r["camera_name"] == "cam_00"
                    and r["included_in_public_release"] == "True"
                    and r["split_partition_name"] == partition
                }
                if not valid or INDICES[0] not in valid:
                    raise ValueError(f"Missing required camera or split in {name}")
                jobs.append(pool.submit(scene_frames, args.root, name, partition, valid, cameras[name]))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()

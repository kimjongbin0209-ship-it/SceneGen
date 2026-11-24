"""Stream validated KCLOUD pose references into the harbor's calibrated RGB-D bank."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import harbor_map_patrol as patrol
from .bundle import digest
from .harbor_camera_coverage import PLAN
from .harbor_dense_capture import OUT, write_json
from .harbor_native_world import native_sky
from .lora_reconstruction import read_rgb
from .lucid_da2 import MetricDepth

BANK = OUT / "pose-references-1536"
REFS = BANK / "kcloud"


def read_schedule(refs):
    manifest = refs.parent / "poses.json"
    schedule = json.loads(manifest.read_text())
    backend = json.loads((refs / "backend.json").read_text())
    rows = schedule["poses"]
    if (
        backend["device"] != "cuda"
        or backend["manifest_sha256"] != digest(manifest)
        or schedule["plan_sha256"] != digest(PLAN)
        or len(rows) != 1024
        or len({r["id"] for r in rows}) != len(rows)
        or len({tuple(r["pose"]) for r in rows}) != len(rows)
    ):
        raise ValueError("Map, pose schedule or CUDA backend mismatch")
    return rows, backend


def validate_reference(refs, row, backend):
    name = row["id"]
    record = json.loads((refs / (name + ".json")).read_text())
    expected = {**row, **backend, "size": [1536, 864]}
    if any(record.get(k) != v for k, v in expected.items()) or record[
        "sha256"
    ] != digest(refs / (name + ".png")):
        raise ValueError("Pose, sampling provenance or RGB mismatch at " + name)
    return record


def prepare(refs, row, backend, model, out):
    record = validate_reference(refs, row, backend)
    name = row["id"]
    dst = out / "rgbd" / (name + ".npz")
    cam = patrol.camera(row["pose"])
    if dst.is_file():
        with np.load(dst) as dep:
            if (
                str(dep["source"]) != record["sha256"]
                or str(dep["weights"]) != model.hash
                or not np.array_equal(dep["pose"], row["pose"])
                or not np.allclose(dep["K"], cam.intrinsic)
                or not np.allclose(dep["W2C"], cam.world_to_camera)
            ):
                raise ValueError("Stale depth at " + name)
    else:
        rgb = read_rgb(refs / (name + ".png"))
        if rgb.shape != (864, 1536, 3):
            raise ValueError("Invalid native RGB dimensions at " + name)
        raw, network_hw = model.estimate(rgb)
        size = (cam.width, cam.height)
        sky = cv2.resize(
            native_sky(rgb).astype("u1"), size, interpolation=cv2.INTER_NEAREST_EXACT
        )
        z = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST_EXACT)
        image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        tmp = dst.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp,
            raw=z,
            rgb=image,
            sky=sky.astype(bool),
            source=record["sha256"],
            weights=model.hash,
            pose=row["pose"],
            K=cam.intrinsic,
            W2C=cam.world_to_camera,
            network_hw=network_hw,
        )
        tmp.replace(dst)
    return record["sha256"]


def run(refs, device, follow):
    rows, backend = read_schedule(refs)
    out = refs / "world"
    (out / "rgbd").mkdir(parents=True, exist_ok=True)
    with (out / "rgbd.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = MetricDepth("Outdoor", device)
        write_json(out / "depth-model.json", model.info)
        unique = set()
        for i, row in enumerate(rows):
            name = row["id"]
            while not all((refs / (name + ext)).exists() for ext in (".png", ".json")):
                if not follow:
                    return
                time.sleep(30)
            sha = prepare(refs, row, backend, model, out)
            if sha in unique:
                raise ValueError("Duplicate native RGB at " + name)
            unique.add(sha)
            write_json(
                out / "depth-progress.json",
                {"ready": i + 1, "expected": len(rows), "latest": name},
            )
            print("RGB-D", i + 1, name, flush=True)
        write_json(
            out / "depth-complete.json",
            {"count": len(unique), **backend, "weights_sha256": model.hash},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refs", type=Path, default=REFS)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    p.add_argument(
        "--follow",
        action="store_true",
        help="Process images as their PNG and pose metadata arrive.",
    )
    args = p.parse_args()
    run(args.refs, args.device, args.follow)

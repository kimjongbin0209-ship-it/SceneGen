"""Verify the saved KCLOUD world by rendering again and checking native RGB, poses, and masks."""

import argparse
import hashlib
import itertools
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .cuda import Renderer
from .harbor_kcloud_placement import IDS, camera, screen
from .harbor_pose_sampling import checksum, write_record
from .town import load_world


def seam_contrast(rgb, mask):
    # Compare the same adjacent pixel differences at the join and 3 px to either side.
    cross = []
    nearby = []
    for color, keep in ((rgb, mask), (rgb.swapaxes(0, 1), mask.T)):
        edge = np.abs(np.diff(color.astype("i2"), axis=1)).mean(axis=2)
        y, x = np.nonzero(keep[:, :-1] != keep[:, 1:])
        ok = (x >= 3) & (x + 3 < edge.shape[1])
        y, x = y[ok], x[ok]
        for shift in (-3, 3):
            valid = keep[y, x + shift] == keep[y, x + shift + 1]
            cross.extend(edge[y[valid], x[valid]])
            nearby.extend(edge[y[valid], x[valid] + shift])
    return {
        "paired_samples": len(cross),
        "join_mae_uint8": float(np.mean(cross)) if cross else None,
        "nearby_mae_uint8": float(np.mean(nearby)) if nearby else None,
    }


def verify(out, anchor, repeat):
    record = json.loads((out / "world.json").read_text())
    cloud, _ = load_world(out / "world.npz")
    if checksum(out / "world.npz") != record["world_sha256"]:
        raise ValueError("World checksum mismatch")
    rr = Renderer(200)
    view = record["novel"]
    novel = screen(rr, cloud, camera(view["pose"]).resized(*view["size"]))
    prev = np.asarray(Image.open(out / "novel.png").convert("RGB"))
    delta = np.abs(novel.rgb.astype(int) - prev)
    inputs = []
    for i, name in enumerate(IDS):
        r = json.loads((out / (name + ".json")).read_text())
        img = out / (name + ".png")
        mask = ~np.asarray(Image.open(out / (name + "-edit.png")), bool)
        cam = camera(r["pose"])
        with np.load(out / (name + "-rgbd.npz")) as d:
            if not (
                np.array_equal(d["W2C"], cam.world_to_camera)
                and np.array_equal(d["K"], cam.intrinsic)
                and str(d["source"])
                == checksum(img)
                == r["sha256"]
                == record["rgb_sha256"][i]
            ):
                raise ValueError("RGB-D source mismatch " + name)
        if (
            mask.sum() != r["known"]
            or r["preserved_edited"]
            or r["input"]["parents"] != record["rgb_sha256"][:i]
            or hashlib.sha256(mask.tobytes()).hexdigest()
            != r["input"]["guide_mask_sha256"]
        ):
            raise ValueError("Invalid mask or generation chain " + name)
        inputs.append(
            {
                "id": name,
                "size": Image.open(img).size,
                "sha256": checksum(img),
                "seed": r["seed"],
                "known": int(mask.sum()),
                "seam": seam_contrast(np.asarray(Image.open(img).convert("RGB")), mask),
            }
        )
    route = []
    frames = []
    requested = [
        json.loads((out / (name + ".json")).read_text())["pose"] for name in IDS
    ]
    # Turn in place, traverse between stations, then turn toward the last reference.
    for a, b in itertools.pairwise(requested):
        for t in np.arange(12) / 12:
            pose = [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                (a[2] + t * ((b[2] - a[2] + 180) % 360 - 180)) % 360,
            ]
            route.append(pose)
    route.append(requested[-1])
    for pose in route:
        frames.append(
            Image.fromarray(screen(rr, cloud, camera(pose).resized(768, 432)).rgb)
        )
    clip = out / "walk.webp"
    frames[0].save(
        clip,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        lossless=True,
        method=3,
    )
    with Image.open(clip) as saved:
        if saved.n_frames != len(route):
            raise ValueError("Encoded route frame count mismatch")
    write_record(
        out / "walk.json",
        {
            "device": "cuda",
            "renderer": "gsplat",
            "world_sha256": record["world_sha256"],
            "fps": 10,
            "size": [768, 432],
            "poses": route,
            "file_sha256": checksum(clip),
        },
    )
    rgb_repeat = None
    if repeat:
        k = IDS[0] + ".png"
        a, b = [np.asarray(Image.open(p / k).convert("RGB")) for p in (anchor, repeat)]
        err = np.abs(a.astype("i4") - b)
        rgb_repeat = {
            "equal_file": (checksum(anchor / k) == checksum(repeat / k)),
            "changed_pixels": int((err.max(2) > 0).sum()),
            "mae_uint8": float(err.mean()),
            "max_error_uint8": int(err.max()),
            "replay_sha256": checksum(repeat / k),
        }
    code = {
        m.__name__: checksum(Path(m.__file__))
        for m in list(sys.modules.values())
        if getattr(m, "__name__", "").startswith(
            ("reconstruction.", "pose_selection.", "pose_validation.")
        )
        and str(getattr(m, "__file__", "")).endswith(".py")
    }
    env = {
        k: version(k)
        for k in (
            "gsplat",
            "torch",
            "transformers",
            "diffusers",
            "accelerate",
            "safetensors",
            "numpy",
            "scipy",
            "pillow",
        )
    }
    write_record(
        out / "verification.json",
        {
            "gpu": torch.cuda.get_device_name(),
            "python": sys.version,
            "packages": env,
            "imported_source_sha256": code,
            "inputs": inputs,
            "novel_render": {
                "changed_pixels": int((delta.max(2) > 0).sum()),
                "mae_uint8": float(delta.mean()),
                "max_error_uint8": int(delta.max()),
                "support_delta": int(novel.supported.sum()) - view["supported"],
            },
            "anchor_replay": rgb_repeat,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("world", "anchor", "repeat"):
        parser.add_argument("--" + k, type=Path, required=k != "repeat")
    args = parser.parse_args()
    verify(args.world, args.anchor, args.repeat)

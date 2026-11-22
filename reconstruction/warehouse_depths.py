"""Freeze metric DA2 observations, with local scale fitted outside the warehouse edit."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .bundle import digest
from .lucid_da2 import MetricDepth


def estimate(folder, device):
    pair = json.loads((folder / "pair.json").read_text())
    schedule = json.loads((folder / "coverage.json").read_text())
    model = MetricDepth("Outdoor", device)
    for r in pair["pair"] + [pair["heldout"]] + schedule["added"]:
        name = r["id"]
        file = folder / (name + ".npz")
        with np.load(file) as f:
            rgb, edit = f["rgb"], f["edit"]
        raw, shape = model.estimate(rgb)
        src = folder / (r["camera"] + "-input.npz")
        scale = 1.0
        count = 0
        if src.exists():
            with np.load(src) as f:
                ref = f["context_z"]
            ring = cv2.distanceTransform((~edit).astype("u1"), cv2.DIST_L2, 5)
            valid = (
                (ring >= 3)
                & (ring <= 25)
                & (ref > 0.4)
                & (ref < 50)
                & (raw > 0.4)
                & (raw < 80)
            )
            count = int(valid.sum())
            if count < 40:
                raise ValueError("Insufficient local depth anchors: " + name)
            scale = float(np.median(ref[valid] / raw[valid]))
        np.savez_compressed(
            folder / (name + "-depth.npz"),
            raw=raw,
            scale=scale,
            z=raw * scale,
            anchors=count,
            model=model.hash,
            source=digest(file),
        )
        print(name, shape, scale, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    estimate(a.folder, a.device)

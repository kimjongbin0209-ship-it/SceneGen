"""Export write-up figures from the detailed and simple Oxford replays."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np


def depth_preview(depth):
    valid = np.isfinite(depth) & (depth > 0)
    near, far = np.percentile(depth[valid], (5, 95))
    tone = np.zeros(depth.shape, dtype=np.uint8)
    tone[valid] = np.rint(np.clip((depth[valid] - near) / max(far - near, 1e-6), 0, 1) * 255)
    rgb = cv2.applyColorMap(tone, cv2.COLORMAP_VIRIDIS)
    rgb[~valid] = 0
    return rgb


def write_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not write {path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("detailed", type=Path)
    parser.add_argument("simple", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    reference = args.detailed / "initial/views/View00.center"
    repair = args.detailed / "repaired/views/View04.center"
    copies = {
        reference / "generated.png": "reference.png",
        repair / "generated.png": "repair-candidate.png",
        args.simple / "before-rendered/View07.center.png": "simple-before.png",
        args.simple / "rendered/View07.center.png": "simple-after.png",
    }
    for view in ("View00.center.png", "View04.center.png", "View14.center.png"):
        copies[args.detailed / "rendered" / view] = view

    args.output.mkdir(parents=True, exist_ok=True)
    for source, name in copies.items():
        copyfile(source, args.output / name)
    with np.load(reference / "da3.npz", allow_pickle=False) as depth:
        write_png(args.output / "reference-depth.png", depth_preview(depth["depth"]))
    with np.load(repair / "condition.npz", allow_pickle=False) as condition:
        edit = ~condition["preserve"]

    guide = cv2.imread(str(repair / "generated.png"), cv2.IMREAD_COLOR)
    if guide is None or guide.shape[:2] != edit.shape:
        raise ValueError("The repair candidate RGB must match the saved edit mask.")
    # SDXL's saved RGB keeps the guide pixels verbatim outside the editable region.
    guide[edit] = 0
    write_png(args.output / "repair-guide.png", guide)
    write_png(args.output / "repair-mask.png", edit.astype(np.uint8) * 255)


if __name__ == "__main__":
    main()

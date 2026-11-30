"""Render meadow worlds at the submission's inspection cameras and score them the same way.

The team submission (`submission/complete_multiview.py` on `submission/final`) compares worlds at four
inspection poses and counts, per cow, the pixels of an isolated cow render with alpha > 0.55 that lie
outside the largest component ("detached"). This module reuses that code path (its `observe` and
`anchor_subjects`, imported from the submission folder) so numbers for our worlds are comparable with
the ones in the submission README, and draws one grid: a row per world, a column per pose.

    python -m reconstruction.meadow_inspect --submission ~/worldgen-submission \
        --world base=runs/meadow-base/expanded/explore/world.npz --world sb=... --output OUT
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .town import load_world
from .town_geometry import camera_at


def submission_module(folder):
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("complete_multiview", folder / "complete_multiview.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layers(path):
    cloud, _ = load_world(path)
    with np.load(path, allow_pickle=False) as data:
        split = int(data["background_start"])
    return cloud.take(slice(0, split)), cloud.take(slice(split, None))


def silhouette(alpha, largest):
    strong = alpha > .55
    return {"solid": int(strong.sum()), "detached": int((strong & ~largest(strong)).sum()),
            "partial": int(((alpha > .12) & (alpha <= .55)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="defaults to SUBMISSION/inputs/meadow-multiview.json")
    parser.add_argument("--anchor-image", type=Path, help="defaults to SUBMISSION/figures/anchor.png")
    parser.add_argument("--world", action="append", required=True, help="label=path/to/world.npz")
    parser.add_argument("--size", type=int, nargs=2, default=(640, 360))
    parser.add_argument("--tile", type=int, nargs=2, default=(480, 270))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sub = args.submission.expanduser()
    config = json.loads((args.config or sub / "inputs/meadow-multiview.json").read_text())
    anchor_image = args.anchor_image or sub / "figures/anchor.png"
    cm = submission_module(sub)
    renderer = cm.Renderer(160)
    args.output.mkdir(parents=True, exist_ok=True)

    worlds = [w.split("=", 1) for w in args.world]
    views = config["inspect"]
    size = tuple(args.size)
    tw, th = args.tile
    font = ImageFont.load_default(size=20)
    grid = Image.new("RGB", (150 + len(views) * (tw + 4), 34 + len(worlds) * (th + 4)), "#1d2621")
    draw = ImageDraw.Draw(grid)
    for i, row in enumerate(views):
        draw.text((150 + i * (tw + 4) + 6, 6), row["label"], "white", font=font)

    record = {"config": config["scene"], "size": size, "worlds": []}
    for r, (label, path) in enumerate(worlds):
        primary, background = layers(Path(path))
        _, subjects, _, _ = cm.anchor_subjects(primary, renderer, config, anchor_image, args.output)
        draw.text((6, 34 + r * (th + 4) + th // 2 - 10), label, "white", font=font)
        rows = []
        for i, row in enumerate(views):
            camera = camera_at(*row["pose"], size=size)
            projection, _ = cm.observe(renderer, primary, background, camera)
            Image.fromarray(projection.rgb).save(args.output / f"{label}-{i}.png")
            grid.paste(Image.fromarray(projection.rgb).resize((tw, th), Image.Resampling.LANCZOS),
                       (150 + i * (tw + 4), 34 + r * (th + 4)))
            cows = [silhouette(cm.screen_subject(renderer, s, camera)[0], cm.largest) for s in subjects]
            rows.append({"label": row["label"], "pose": row["pose"],
                         "support": float(projection.supported.mean()),
                         "low_alpha": float((projection.alpha < .35).mean()),
                         "cows": cows, "detached_total": sum(c["detached"] for c in cows)})
            print(label, row["label"], f"support {rows[-1]['support']:.4f}",
                  "detached", [c["detached"] for c in cows], flush=True)
        record["worlds"].append({"label": label, "path": str(path), "gaussians": len(primary) + len(background),
                                 "subject_splats": [len(s) for s in subjects], "views": rows})
    grid.save(args.output / "inspection-grid.jpg", quality=92)
    (args.output / "inspection.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

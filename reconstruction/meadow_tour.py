"""Side-by-side MP4 of several meadow worlds along the submission's walking route.

Each frame stacks one render per world (rendered with the submission's `observe`, so compositing
matches its tour video), labelled, in a grid of `--columns` columns.

    python -m reconstruction.meadow_tour --submission ~/worldgen-submission \
        --world baseline=... --world "shared bg v9=..." --output OUT/tour.mp4
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .meadow_inspect import layers, submission_module
from .town_geometry import camera_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--route", type=Path, help="defaults to SUBMISSION/evidence/explore/world.json")
    parser.add_argument("--world", action="append", required=True, help="label=path/to/world.npz")
    parser.add_argument("--size", type=int, nargs=2, default=(640, 360))
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--every", type=int, default=1, help="use every n-th route pose")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sub = args.submission.expanduser()
    cm = submission_module(sub)
    path, fps = cm.paths(args.route or sub / "evidence/explore/world.json")
    path = path[::args.every]
    renderer = cm.Renderer(160)
    worlds = [(label, layers(Path(p))) for label, p in (w.split("=", 1) for w in args.world)]
    w, h = args.size
    cols = min(args.columns, len(worlds))
    rows = -(-len(worlds) // cols)
    W, H = cols * w, rows * h
    font = ImageFont.load_default(size=22)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{W}x{H}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for i, row in enumerate(path):
                camera = camera_at(*row[1:], size=(w, h))
                canvas = Image.new("RGB", (W, H))
                for k, (label, (primary, background)) in enumerate(worlds):
                    view, _ = cm.observe(renderer, primary, background, camera)
                    tile = Image.fromarray(view.rgb)
                    ImageDraw.Draw(tile).text((10, 8), label, "white", font=font, stroke_width=2, stroke_fill="black")
                    canvas.paste(tile, ((k % cols) * w, (k // cols) * h))
                proc.stdin.write(np.asarray(canvas).tobytes())
                if i % 24 == 0:
                    print(f"frame {i}/{len(path) - 1}", flush=True)
                    canvas.save(args.output.with_suffix(f".{i:03d}.jpg"), quality=85)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    (args.output.with_suffix(".json")).write_text(json.dumps(
        {"worlds": args.world, "frames": len(path), "fps": fps, "size": [W, H]}, indent=1))


if __name__ == "__main__":
    main()

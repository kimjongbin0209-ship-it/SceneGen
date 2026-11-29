"""Export the report panels and MP4 from a reproduced or archived meadow run."""

import argparse
from pathlib import Path
from shutil import copyfile
from subprocess import Popen

import cv2
import numpy as np
from PIL import Image


def depth_preview(source, output):
    with np.load(source, allow_pickle=False) as data:
        depth = data["raw"]
    valid = np.isfinite(depth) & (depth > 0)
    near, far = np.percentile(depth[valid], (5, 95))
    tone = np.zeros(depth.shape, dtype=np.uint8)
    tone[valid] = np.rint(255 * (1 - ((depth[valid] - near) / max(far - near, 1e-6)).clip(0, 1)))
    color = cv2.applyColorMap(tone, cv2.COLORMAP_VIRIDIS)
    color[~valid] = 0
    if not cv2.imwrite(str(output), color):
        raise OSError(output)
    print(f"Depth panel range: {near:.2f} to {far:.2f} m")


def export(root, figures, video):
    figures.mkdir(parents=True, exist_ok=True)
    explore = root / "expanded/explore"
    copyfile(root / "world/Front.png", figures / "anchor.png")
    depth_preview(root / "world/Front-rgbd.npz", figures / "depth.png")
    for name in ("back-before.png", "back-after.png", "tour.jpg"):
        copyfile(explore / name, figures / name)
    with Image.open(explore / "walk.webp") as clip:
        clip.seek(72)
        clip.convert("RGB").save(figures / "center-render.png")
        if video is None:
            return
        video.parent.mkdir(parents=True, exist_ok=True)
        w, h = clip.size
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{w}x{h}", "-framerate", "12",
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
        ]
        with Popen(command, stdin=-1) as encoder:
            for frame in range(clip.n_frames):
                clip.seek(frame)
                encoder.stdin.write(clip.convert("RGB").tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise OSError(f"Could not encode {video}")


def export_village(root, figures):
    depth_preview(root / "depth.npz", figures / "village-depth.png")
    for name in ("anchor.png", "center-after.png"):
        copyfile(root / name, figures / f"village-{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--village", type=Path, help="Also export the panels from a village pilot run")
    args = parser.parse_args()
    export(args.root, args.figures, args.video)
    if args.village:
        export_village(args.village, args.figures)

"""Composite Gaussian layers and export diagnostic images and videos."""

import subprocess
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import camera_at, interior
from .scene_io import SKY


@dataclass(frozen=True)
class Projection:
    rgb: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray
    supported: np.ndarray


def sky_image(camera, color):
    height, width = camera.height, camera.width
    gradient = np.linspace(-12, 16, height, dtype=np.float32)[:, None, None]
    rgb = np.asarray(color, dtype=np.float32)[None, None, :] + gradient
    return np.broadcast_to(rgb.clip(0,255),(height,width,3)).astype(np.uint8).copy()


def observe(renderer, primary, background, camera):
    front, alpha, _ = renderer.rasterize(primary, camera)
    front_depth = front[..., 3].copy()
    alpha_front = alpha.copy()
    if len(background):
        back, back_alpha, _ = renderer.rasterize(background, camera)
        contribution = (1 - alpha) * back_alpha
        front[..., :3] += (1 - alpha[..., None]) * back[..., :3]
        alpha = alpha + contribution
        front[..., 3] = np.where(alpha_front >= .6, front_depth, back[..., 3])
    color = front[..., :3] + (1 - alpha[..., None]) * sky_image(camera, SKY) / 255.
    depth = front[..., 3]
    support = (alpha >= .8) & (depth > .1)
    return Projection(np.rint(color * 255).clip(0, 255).astype("u1"), depth, alpha, support), alpha_front


def screen_subject(renderer, cloud, camera):
    if not len(cloud):
        empty = np.zeros((camera.height, camera.width), "f4")
        return empty, empty.copy()
    image, alpha, _ = renderer.rasterize(cloud, camera)
    return alpha, image[..., 3]


def metrics(old, new):
    valid = old.supported & new.supported
    closer = new.depth < old.depth - np.maximum(.12, .045 * old.depth)
    return {
        "alpha_before": float(old.supported.mean()), "alpha_after": float(new.supported.mean()),
        "low_before": float((old.alpha < .35).mean()), "low_after": float((new.alpha < .35).mean()),
        "nearer_on_supported": float((valid & closer).sum() / max(1, old.supported.sum())),
    }


def video(renderer, before, after, path, fps, size, output):
    w, h = size
    command = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    frames = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for i, row in enumerate(path):
                camera = camera_at(*row[1:], size=size)
                old, _ = observe(renderer, *before, camera)
                new, _ = observe(renderer, *after, camera)
                proc.stdin.write(new.rgb.tobytes())
                frames.append({"frame": i, **metrics(old, new)})
                if i % 24 == 0:
                    print(f"Rendered {i}/{len(path)-1}", flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Unable to encode the completed CUDA tour.")
    return frames


def stable(view):
    return (view.alpha >= .91) & interior(view.depth)


def sheet(panels, path, *, cell=(340, 192), columns=3):
    width, height = cell
    gutter, header = 5, 33
    rows = (len(panels) + columns - 1) // columns
    image = Image.new("RGB", (columns * (width + gutter), rows * (height + header + gutter)), "#24312b")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for i, (label, pixels) in enumerate(panels):
        x = (i % columns) * (width + gutter)
        y = (i // columns) * (height + header + gutter)
        draw.text((x + 7, y + 6), label, "white", font=font)
        image.paste(Image.fromarray(pixels).resize(cell, Image.Resampling.LANCZOS), (x, y + header))
    image.save(path, quality=95, subsampling=0)


def mask_overlay(rgb, mask):
    return np.where(mask[..., None], np.rint(.50 * rgb + .50 * np.array([253, 142, 51])), rgb).astype("u1")


def depth_colors(depth, low, high):
    value = np.log(np.maximum(depth, low) / low) / np.log(high / low)
    colors = cv2.applyColorMap(np.rint(value.clip(0, 1)*255).astype("u1"), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)

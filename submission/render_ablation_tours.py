"""Render the controlled Gaussian fields on a previously recorded tour."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from complete_multiview import observe
from meadow_shared_depth import sheet
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.town_geometry import camera_at
from village_refine import layers


@contextmanager
def mp4(path, width, height, fps):
    command = [
        "ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "4",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin as pipe:
            yield pipe
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg could not encode {path.name}.")


def title_bar(width, left, right):
    bar = Image.new("RGB", (2 * width, 48), "#19242c")
    draw = ImageDraw.Draw(bar)
    font = ImageFont.load_default(size=22)
    for column, label in enumerate((left, right)):
        draw.text((column * width + 15, 12), label, fill="#ffffff", font=font)
    return np.asarray(bar)


def stack_frame(bar, before, after):
    return np.concatenate((bar, np.concatenate((before.rgb, after.rgb), axis=1)), axis=0)


def rgba_difference(before, shared):
    overlap = before.supported & shared.supported
    rgb_delta = np.abs(before.rgb[overlap].astype(np.int16) - shared.rgb[overlap].astype(np.int16))
    depth_delta = np.abs(before.depth[overlap] - shared.depth[overlap])
    if not len(rgb_delta):
        raise ValueError("The camera has no common support for the pair.")
    return {
        "common_support": float(overlap.mean()),
        "rgb_mae_8bit": float(rgb_delta.mean()),
        "mean_abs_depth_m": float(depth_delta.mean()),
    }


def anchor_rim_error(root, rim):
    """Measure editable side-rim change relative to the original anchor RGB."""
    with Image.open(root / "anchor.png") as image:
        anchor = np.array(image.convert("RGB")).astype(np.int16)
    height, width = anchor.shape[:2]
    rows, columns = np.indices((height, width))
    valid = (rows >= rim) & (rows < height - rim) & ((columns < rim) | (columns >= width - rim))
    measurements = {"pixels": int(valid.sum())}
    for label in ("shared", "independent"):
        with Image.open(root / f"{label}-rgb.png") as image:
            rgb = np.array(image.convert("RGB"))
        y, x = (rgb.shape[0] - height) // 2, (rgb.shape[1] - width) // 2
        cropped = rgb[y:y + height, x:x + width].astype(np.int16)
        measurements[f"{label}_mae_8bit"] = float(np.abs(cropped[valid] - anchor[valid]).mean())
    return measurements


def render(renderer, worlds, route, fps, size, output):
    width, height = size
    denoising_bar = title_bar(width, "Independent crops  |  geometry fixed",
                              "Synchronized crops  |  geometry fixed")
    depth_bar = title_bar(width, "Per-window depth scales  |  RGB fixed",
                          "Shared depth scale  |  RGB fixed")
    inspection = {3.25: "Left", 8.75: "Right", 11.5: "Near"}
    inspected_frames = {round(second * fps): name for second, name in inspection.items()}
    rows, panels = [], []
    with ExitStack() as stack:
        denoising = stack.enter_context(mp4(output / "denoising.mp4", 2 * width, height + 48, fps))
        alignment = stack.enter_context(mp4(output / "depth-alignment.mp4", 2 * width, height + 48, fps))
        for i, (second, *pose) in enumerate(route):
            camera = camera_at(*pose, size=size)
            shared, independent, tiled = (observe(renderer, *world, camera)[0] for world in worlds)
            denoising.write(stack_frame(denoising_bar, independent, shared).tobytes())
            alignment.write(stack_frame(depth_bar, tiled, shared).tobytes())
            rows.append({
                "time": float(second),
                "coverage": {"shared": float(shared.supported.mean()),
                             "independent_rgb": float(independent.supported.mean()),
                             "tile_depth": float(tiled.supported.mean())},
                "fixed_geometry": rgba_difference(independent, shared),
                "fixed_rgb": rgba_difference(tiled, shared),
                "geometry_pair_max_abs_alpha_difference": float(np.max(np.abs(independent.alpha - shared.alpha))),
                "geometry_pair_max_abs_depth_m": float(np.max(np.abs(independent.depth - shared.depth))),
                "geometry_pair_support_equal": bool(np.array_equal(independent.supported, shared.supported)),
            })
            if i in inspected_frames:
                stem = f"{inspected_frames[i]} {second:g}s"
                for title, view in (("Indep. crops", independent), ("Shared crops", shared),
                                    ("Per-window depth", tiled), ("Shared depth", shared)):
                    panels.append((f"{stem} | {title}", view.rgb))
            if i % (fps * 2) == 0:
                print(f"Matched pose {i}/{len(route) - 1}", flush=True)
    sheet(panels, output / "matched-views.jpg", cell=(480, 270), columns=4)
    return rows


def summarize(rows):
    return {
        "mean_coverage": {
            name: float(np.mean([row["coverage"][name] for row in rows]))
            for name in rows[0]["coverage"]
        },
        "mean_pair_metrics": {
            pair: {key: float(np.mean([row[pair][key] for row in rows])) for key in rows[0][pair]}
            for pair in ("fixed_geometry", "fixed_rgb")
        },
        "fixed_geometry_support_identical": all(row["geometry_pair_support_equal"] for row in rows),
        "fixed_geometry_max_alpha_difference": max(row["geometry_pair_max_abs_alpha_difference"] for row in rows),
        "fixed_geometry_max_depth_difference_m": max(row["geometry_pair_max_abs_depth_m"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "tour-record", "worlds", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    preparation = json.loads((args.worlds / "preparation.json").read_text())
    tour = json.loads(args.tour_record.read_text())
    if preparation["scene"] != tour["scene"] or preparation["settings_sha256"] != checksum(args.input):
        raise ValueError("The recorded scene and configuration must match the prepared fields.")
    route, fps, size = tour["route"], tour["fps"], tuple(tour["frame_px"])
    config = json.loads(args.input.read_text())
    torch.set_num_threads(4)
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    names = ("shared", "independent_rgb", "tile_depth")
    worlds = [layers(args.worlds / (name + ".npz")) for name in names]
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as staging:
        temp = Path(staging)
        with meter, meter.measure("matched_tour"):
            rows = render(renderer, worlds, route, fps, size, temp)
        summary = summarize(rows)
        if (not summary["fixed_geometry_support_identical"]
            or summary["fixed_geometry_max_alpha_difference"] > 1e-6
            or summary["fixed_geometry_max_depth_difference_m"] > 1e-3):
            raise ValueError("The denoising control must reproduce visibility and depth.")
        report = {
            "preparation": preparation,
            "tour_record_sha256": checksum(args.tour_record),
            "world_sha256": {name: checksum(args.worlds / (name + ".npz")) for name in names},
            "fps": fps,
            "frame_count": len(rows),
            "frame_px_per_view": list(size),
            "duration_seconds": len(rows) / fps,
            "anchor_rim_rgb": anchor_rim_error(args.worlds, config["synchronization"]["context_rim_px"]),
            "summary": summary,
            "frames": rows,
            "render_memory": meter.report(),
        }
        write_record(temp / "measurements.json", report)
        for asset in temp.iterdir():
            asset.replace(args.output / asset.name)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

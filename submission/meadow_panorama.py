"""Repaint the pasture's shared panorama and rerender the original tour on CUDA."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import pixels_at
from reconstruction.harbor_kcloud_placement import screen
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.meadow_expand import stations
from reconstruction.meadow_expand_gaps import BACKGROUND_SOURCE, BackgroundRenderer
from reconstruction.meadow_expand_viewer import LABELS, STEPS, tour
from reconstruction.meadow_world import FRAME, KEYFRAMES
from reconstruction.town import load_world
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import SKY
from reconstruction.town_viewer import encode_world, write_viewer
from village import load_pipeline, sample
from village_panorama import smoothstep
from village_refine import nearest, outline, ray_depth
from village_route import reflect_boundary, save_layers


def panorama_camera(pose, config):
    reference = camera_at(*pose, size=tuple(config["reference_size_px"]))
    width, height = config["size_px"]
    intrinsic = reference.intrinsic.copy()
    intrinsic[:2, 2] = [(width - 1) / 2, (height - 1) / 2]
    return replace(reference, intrinsic=intrinsic, width=width, height=height)


def rim_context(renderer, layered, world, anchor, camera, config):
    known = screen(renderer, anchor, camera)
    current = screen(layered, world, camera)
    footprint, outline_mask = outline(known)
    distance, _ = nearest(outline_mask)
    _, refs = nearest(known.supported)
    z = known.depth.ravel()[refs]
    radius = np.clip(camera.focal * config["epsilon_m"] / z, 16, 47)
    x = np.arange(camera.width) - camera.intrinsic[0, 2]
    sides = np.abs(x) >= config["side_start_fraction"] * camera.width
    edit = (distance <= radius) & sides[None, :] & (nearest(current.supported)[0] <= 6)
    interior = footprint & ~edit & known.supported
    exterior = ~footprint & ~edit & current.supported
    if not interior.any() or not exterior.any() or not edit.any():
        raise ValueError("The saved pasture has no supported panorama overlap.")

    near, a = reflect_boundary(current.rgb, interior, ~interior)
    far, b = reflect_boundary(current.rgb, exterior, ~exterior)
    mix = smoothstep(a / np.maximum(a + b, 1))[..., None]
    bridge = np.rint(near * (1 - mix) + far * mix).astype("u1")
    guide = np.where(edit[..., None], bridge, current.rgb)
    feather = smoothstep(nearest(~edit)[0] / config["feather_px"])
    return current, known, distance, edit, feather, guide


def repaint(world, anchor, camera, config, depth_model, painter, renderer, layered, output):
    current, known, distance, edit, feather, guide = rim_context(
        renderer, layered, world, anchor, camera, config
    )
    print(f"Repainting {int(edit.sum()):,} pixels of the shared pasture panorama", flush=True)
    proposal = sample(painter, config, config["seed"], repair=(guide, edit), strength=config["strength"])
    rgb = np.rint(current.rgb * (1 - feather[..., None]) + proposal * feather[..., None]).astype("u1")
    raw, _ = depth_model.estimate(rgb)
    primary_depth = screen(renderer, world.take(world.sources < BACKGROUND_SOURCE), camera)
    aligned, audit = ray_depth(raw, primary_depth, distance, max_global_error=.34)
    if audit["heldout_median_absrel"]["ray"] > .08:
        raise ValueError(f"Panorama ray registration failed held-out validation: {audit}")

    # A strongly mismatched depth can belong to foliage or a different
    # occluded surface. Attenuate the RGB update when the aligned depth
    # disagrees with the saved visibility, keeping its geometry intact.
    reference = np.where(primary_depth.supported, primary_depth.depth, current.depth)
    ratio = np.abs(aligned - reference) / np.maximum(reference, .15)
    agreement = np.where(np.isfinite(ratio), 1 - .6 * smoothstep(ratio / .25), 0)
    audit["depth_matched_pixels"] = int((edit & (ratio <= .18)).sum())
    for name, image in (("guide", guide), ("inpaint", rgb), ("rim-mask", edit.astype("u1") * 255)):
        Image.fromarray(image).save(output / f"{name}.png")
    delta = (rgb.astype("f4") - current.rgb) / 255.
    return current, edit, feather, delta, agreement, audit


def reproject_texture(cloud, camera, current, feather, delta, agreement):
    """Apply a panorama color residual to visible samples on the same surface."""
    uv, z = camera.project(cloud.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    visible = current.depth[y, x]
    difference = np.abs(z - visible)
    surface_match = 1 - smoothstep(difference / np.maximum(.35, .09 * visible))
    confidence = surface_match * agreement[y, x] * feather[y, x]
    accepted = inside & (z > .1) & (confidence > .015)
    rgb = cloud.rgb.copy()
    color = delta[y[accepted], x[accepted]].clip(-.23, .23)
    rgb[accepted] = (rgb[accepted] + confidence[accepted, None] * color).clip(0, 1)
    return replace(cloud, rgb=rgb), int((np.abs(rgb - cloud.rgb).max(axis=1) > .001).sum())


def assemble(world, camera, data):
    current, edit, feather, delta, agreement, audit = data
    primary = world.sources < BACKGROUND_SOURCE
    repaired, recolored = reproject_texture(world, camera, current, feather, delta, agreement)
    return repaired.take(primary), repaired.take(~primary), {
        "masked_pixels": int(edit.sum()), "alignment": audit, "recolored_gaussians": recolored,
    }


def rim_pairs(renderer, anchor, camera, before):
    core, edge = outline(screen(renderer, anchor, camera))
    near, inside = nearest(core & before.supported)
    far, outside = nearest(~core & before.supported)
    valid = edge & (near <= 4) & (far <= 7)
    return inside[valid], outside[valid]


def metrics(view, pairs=None):
    row = {
        "supported": float(view.supported.mean()),
        "low_alpha": float((view.alpha < .35).mean()),
    }
    if pairs is not None and len(pairs[0]):
        x, y = pairs
        rgb = view.rgb.reshape(-1, 3).astype("f4")
        jump = np.abs(rgb[x] - rgb[y]).mean(axis=1)
        row.update(rim_pairs=len(x), rim_rgb_jump=float(jump.mean()), rim_rgb_p90=float(np.quantile(jump, .9)))
    return row


def export(before, after, anchor, renderer, layered, path, output, checkpoint, source, config):
    # Stream full-resolution frames to the video encoder to keep server scratch small.
    width, height = FRAME
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", "12", "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "meadow-tour.mp4"),
    ]
    records = []
    ids = config["comparison_frames"]
    label_height, w, h, gutter = 37, 384, 216, 5
    sheet = Image.new("RGB", (91 + len(ids) * (w + gutter) - gutter, label_height + h * 2 + gutter), "#1c2a23")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    draw.text((7, label_height + 12), "Before", font=font, fill="white")
    draw.text((7, label_height + h + gutter + 12), "After", font=font, fill="white")
    with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
        try:
            for i, row in enumerate(path):
                camera = camera_at(*row[1:], size=FRAME)
                a, b = (screen(layered, scene, camera) for scene in (before, after))
                pairs = None
                if i in ids:
                    j = ids.index(i)
                    x = 91 + j * (w + gutter)
                    pairs = rim_pairs(renderer, anchor, camera, a)
                    draw.text((x + 9, 10), config["comparison_labels"][j], font=font, fill="white")
                    for k, view in enumerate((a, b)):
                        image = Image.fromarray(view.rgb)
                        sheet.paste(image.resize((w, h), Image.Resampling.LANCZOS),
                                    (x, label_height + k * (h + gutter)))
                        image.save(output / f"frame-{i:03d}-{'before' if k == 0 else 'after'}.jpg", quality=94)
                records.append({"frame": i, "before": metrics(a, pairs), "after": metrics(b, pairs)})
                video.stdin.write(b.rgb.tobytes())
                if i % STEPS == 0:
                    print(f"Rendered {i}/{len(path) - 1}", flush=True)
        finally:
            video.stdin.close()
        if video.wait():
            raise RuntimeError("Cannot encode the CUDA pasture tour.")
    sheet.save(output / "meadow-panorama.png")

    cam = camera_at(*path[0][1:], size=FRAME)
    scenes = {}
    for key, file in (("original", source), ("meadow", checkpoint)):
        with np.load(file, allow_pickle=False) as arrays:
            scenes[key] = encode_world(file) | {"backgroundStart": int(arrays["background_start"])}
    write_viewer({
        "title": "목초지 | 파노라마 정합", "initialScene": "meadow", "initialStation": "Back",
        "scenes": scenes, "sceneLabels": {"original": "이전 버전", "meadow": "파노라마 정합"},
        "stations": KEYFRAMES + stations(), "stationLinks": True, "path": path,
        "inspection_seconds": [i * STEPS / 12 for i in range(len(LABELS))], "inspectionLabels": LABELS,
        "size": FRAME, "focal": cam.focal, "center": cam.intrinsic[:2, 2].tolist(),
        "eyeY": float(optical_center(cam)[1]), "ground_bounds_m": [-4.7, -4.8, 1.8, 4.8],
        "sidewalks_m": [[-3.2, -3.6, 0., 3.6], [0., -.6, .38, .6]], "walkSpeed": .9,
        "buildings": [], "mapTriangles": [], "mapFar": 160, "farPlane": 160, "background": list(SKY),
    }, output / "viewer.html")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "base", "route", "sdxl", "depth", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = json.loads(args.input.read_text())
    path = json.loads(args.route.read_text())["path_t_x_z_yaw"]
    if path != tour():
        raise ValueError("The reference cameras differ from the archived meadow tour.")
    before, _ = load_world(args.base)
    anchor = before.take(before.sources < 20)
    panorama = panorama_camera(path[config["panorama_frame"]][1:], config)
    renderer, layered = Renderer(160), BackgroundRenderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    torch.set_num_threads(4)
    print(f"CUDA inference GPU: {torch.cuda.get_device_name(0)}", flush=True)
    checkpoint = args.output / "world.npz"
    with meter:
        with meter.measure("panorama_and_ray_registration"):
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
            depth_model = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            data = repaint(before, anchor, panorama, config, depth_model, painter, renderer, layered, args.output)
            del depth_model, painter, pipe
            torch.cuda.empty_cache()
            primary, background, detail = assemble(before, panorama, data)
        after = primary.append(background)
        save_layers(checkpoint, primary, background)
        with meter.measure("matched_cuda_tour"):
            records = export(before, after, anchor, renderer, layered, path, args.output, checkpoint, args.base, config)
    write_record(args.output / "report.json", {
        "input_sha256": checksum(args.input), "route_sha256": checksum(args.route),
        "base_sha256": checksum(args.base), "world_sha256": checksum(checkpoint),
        "depth_sha256": checksum(args.depth / "model.safetensors"),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": "cuda", "diffusers": version("diffusers"), "gsplat": renderer.version,
        "before_gaussians": len(before), "after_gaussians": len(after), "detail": detail,
        "frames": records, "memory": meter.report(),
        "means": {phase: {key: float(np.mean([row[phase][key] for row in records]))
                          for key in ("supported", "low_alpha")} for phase in ("before", "after")},
    })


if __name__ == "__main__":
    main()

"""Extend a saved village through masked inpainting along movement and yaw cameras."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from subprocess import run

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from diffusers import StableDiffusionXLInpaintPipeline
from pose_selection.maps import CELL_METERS
from reconstruction import gaussian_cpu
from reconstruction.geometry import initialize
from reconstruction.harbor_pose_sampling import checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.lucid_station_world import fit_depth
from reconstruction.town import load_world, save_world, sky_image
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection, SKY
from reconstruction.town_viewer import encode_world, write_viewer
from village import ALPHA, CHECK_SIZE, guard, load_pipeline, render, sample


HOLE_ALPHA = 0.35
MAX_CHANGED = 0.005
MAX_DEPTH_ERROR = 0.12
STRIDE = 3
LABELS = {"left": "Turn left", "right": "Turn right", "forward": "Move forward", "back": "Move back"}


def hole_mask(alpha):
    mask = (alpha < HOLE_ALPHA).astype(np.uint8)
    # Keep coherent disocclusions while excluding isolated low-opacity splat samples.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    large = stats[:, cv2.CC_STAT_AREA] >= max(32, alpha.size // 2500)
    large[0] = False
    return large[labels] & (alpha < 0.65)


def unmatted_rgb(observation, camera):
    alpha = observation.alpha[..., None]
    sky = sky_image(camera, SKY)
    color = (observation.rgb.astype(np.float32) - (1 - alpha) * sky) / np.maximum(alpha, .01)
    return np.where(alpha >= .35, np.rint(color).clip(0, 255), observation.rgb).astype("u1")


def align_near_gap(raw, observation, gaps, edit):
    overlap = (observation.alpha >= ALPHA) & ~edit
    distance = cv2.distanceTransform((~gaps).astype("u1"), cv2.DIST_L2, 5)
    candidates = [("local", overlap & (distance <= 72)), ("global", overlap)]
    attempts = {}
    for name, mask in candidates:
        aligned, fit = fit_depth(raw, observation.depth, mask)
        attempts[name] = fit
        if fit.get("audit", 0) >= 48 and fit.get("selected_audit", 1.0) <= MAX_DEPTH_ERROR:
            return aligned, name, attempts
    return None, None, attempts


def protection(before, after):
    known = before.alpha >= ALPHA
    intrusion = before.depth - after.depth > np.maximum(.05, .025 * before.depth)
    drift = np.abs(before.rgb.astype("i2") - after.rgb).mean(axis=-1)
    changed = (known & intrusion) | ((before.alpha > .97) & (drift > 8))
    return {"protected": int(known.sum()), "changed": int(changed.sum()),
            "lost": int((known & (after.alpha < ALPHA)).sum()),
            "fraction": float(changed.sum() / max(1, known.sum()))}


def measure(observation):
    return {"support": float((observation.alpha >= ALPHA).mean()),
            "low_alpha": float((observation.alpha < HOLE_ALPHA).mean())}


def fill_view(world, spec, painter, depth_model, cfg, protected, frozen, output, source_id):
    pose = spec["pose"]
    size = tuple(cfg["size_px"])
    camera = camera_at(*pose, size=size)
    observation = render(world, pose, size)
    gaps = hole_mask(observation.alpha)
    row = spec | {"mask_pixels": int(gaps.sum()), "added": 0}
    if not gaps.any():
        return world, row | {"status": "already covered"}

    edit = cv2.dilate(gaps.astype("u1"), np.ones((9, 9), np.uint8)).astype(bool)
    guide = unmatted_rgb(observation, camera)
    image = sample(painter, cfg, spec["seed"], repair=(guide, edit), strength=cfg["strength"])
    raw, _ = depth_model.estimate(image)
    aligned, method, audits = align_near_gap(raw, observation, gaps, edit)
    for label, array in (("guide", guide), ("mask", gaps.astype("u1") * 255), ("inpaint", image)):
        Image.fromarray(array).save(output / f"{spec['id']}-{label}.png")
    np.savez_compressed(output / f"{spec['id']}-depth.npz", raw=raw, alpha=observation.alpha,
                        reference=observation.depth, gaps=gaps, edit=edit)
    row.update(fit=method, audits=audits)
    if aligned is None:
        return world, row | {"status": "depth held"}

    yy, xx = np.indices(gaps.shape)
    samples = np.isfinite(aligned) & (aligned > .03) & (aligned < 100)
    samples &= (yy % STRIDE == STRIDE // 2) & (xx % STRIDE == STRIDE // 2)
    if not gaps[samples].any():
        return world, row | {"status": "no usable depths"}
    points = initialize(camera, image, aligned, STRIDE, source_id, max_depth_m=100.)
    trial, removed, trimmed, checks = guard(world, points.take(gaps[samples]), protected, trim=True)
    old, new = (measure(render(scene, pose, CHECK_SIZE)) for scene in (world, trial))
    frozen_checks = [protection(ref, render(trial, p, CHECK_SIZE)) for p, ref in frozen]
    row.update(before=old, after=new, center_rejections=removed, footprint_trims=trimmed,
               protected_checks=checks, baseline_checks=frozen_checks)
    if new["low_alpha"] >= old["low_alpha"] or new["support"] <= old["support"]:
        return world, row | {"status": "no coverage gain"}
    if any(c["lost_pixels"] or c["drift_fraction"] > MAX_CHANGED for c in checks):
        return world, row | {"status": "visibility held"}
    if any(c["lost"] or c["fraction"] > MAX_CHANGED for c in frozen_checks):
        return world, row | {"status": "baseline held"}
    return trial, row | {"status": "accepted", "added": len(trial) - len(world)}


def composite_layers(front, back, camera):
    sky = sky_image(camera, SKY)
    contributed_alpha = (1 - front.alpha) * back.alpha
    alpha = front.alpha + contributed_alpha
    rgb = front.rgb.astype("f4") + (1 - front.alpha[..., None]) * (back.rgb.astype("f4") - sky)
    depth = np.where(front.alpha >= ALPHA, front.depth, back.depth)
    return Projection(np.rint(rgb).clip(0, 255).astype("u1"), depth, alpha, alpha >= ALPHA)


def render_layers(primary, background, pose, size):
    front = render(primary, pose, size)
    if not len(background):
        return front
    return composite_layers(front, render(background, pose, size), camera_at(*pose, size=size))


def reflect_boundary(image, reliable, edit):
    distance, labels = cv2.distanceTransformWithLabels(
        (~reliable).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    yy, xx = np.indices(edit.shape, dtype="f4")
    coords = np.zeros((labels.max() + 1, 2), "f4")
    coords[labels[reliable]] = np.column_stack((xx[reliable], yy[reliable]))
    nearest = coords[labels]
    offset = nearest - np.stack((xx, yy), axis=-1)
    uv = nearest + offset * np.minimum(1., 72. / np.maximum(distance, 1.))[..., None]
    reflected = cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    use_reflection = cv2.remap(reliable.astype("f4"), uv, None, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REPLICATE) > 0
    nx, ny = nearest.astype(int).transpose(2, 0, 1)
    extended = np.where(use_reflection[..., None], reflected, image[ny, nx])
    return np.where(edit[..., None], extended, image), distance


def fill_background(primary, background, cfg, painter, depth_model, frozen, output):
    settings = cfg | cfg["background"]
    size = tuple(cfg["size_px"])
    records = []
    source_offset = int(background.sources.max()) + 1 if len(background) else 200
    for index, row in enumerate(settings["views"]):
        pose = row["pose"]
        camera = camera_at(*pose, size=size)
        observation = render_layers(primary, background, pose, size)
        gaps = hole_mask(observation.alpha)
        record = row | {"mask_pixels": int(gaps.sum()), "added": 0}
        if not gaps.any():
            records.append(record | {"status": "already covered"})
            continue

        edit = cv2.dilate(gaps.astype("u1"), np.ones((13, 13), np.uint8)).astype(bool)
        reliable = (observation.alpha >= .55) & ~edit
        if not reliable.any():
            records.append(record | {"status": "missing context"})
            continue
        print(f"Inpainting residual background at {row['id']}", flush=True)
        guide = unmatted_rgb(observation, camera)
        initialized, distance = reflect_boundary(guide, reliable, edit)
        image = sample(painter, settings | row, row["seed"], repair=(initialized, edit), strength=settings["strength"])
        edge = np.minimum(distance / 12., 1.)[..., None]
        mixed = np.rint(edge * image + (1 - edge) * initialized).astype("u1")
        image[edit] = mixed[edit]
        raw, _ = depth_model.estimate(image)

        # Use monocular depth variation behind the reliable scene. This layer is
        # rendered underneath it and is never treated as a measured primary surface.
        usable = reliable & (observation.depth > .03) & np.isfinite(raw) & (raw > .03)
        if not usable.any():
            records.append(record | {"status": "missing depth scale"})
            continue
        scale = float(np.median(observation.depth[usable] / raw[usable]))
        floor = float(np.quantile(observation.depth[usable], .8))
        estimate = (raw * scale).clip(floor, 100.)
        layer = initialize(camera, image, np.where(gaps, estimate, np.nan), STRIDE, source_offset + index, max_depth_m=120.)
        trial = background.append(layer)
        old, new = (measure(render_layers(primary, scene, pose, CHECK_SIZE)) for scene in (background, trial))
        checks = [protection(ref, render_layers(primary, trial, p, CHECK_SIZE)) for p, ref in frozen]
        record.update(before=old, after=new, depth_scale=scale, depth_floor=floor, protected=checks)
        if new["low_alpha"] < old["low_alpha"] and not any(c["lost"] or c["fraction"] > MAX_CHANGED for c in checks):
            background = trial
            record.update(status="accepted", added=len(layer))
        else:
            record.update(status="background held")
        for label, array in (("guide", initialized), ("mask", gaps.astype("u1") * 255), ("inpaint", image)):
            Image.fromarray(array).save(output / f"background-{row['id']}-{label}.png")
        records.append(record)
        write_record(output / "background-stages.json", records)
        print(f"Background {row['id']}: {record['status']}, {record['added']} Gaussians", flush=True)
    return background, records


def matte_mask(observation, anchor_view, camera):
    sky = sky_image(camera, SKY)
    near_matte = np.max(np.abs(observation.rgb.astype("i2") - sky), axis=-1) <= 23
    return near_matte & (anchor_view.alpha < HOLE_ALPHA)


def refresh_flat_right(original, primary, background, cfg, painter, depth_model, frozen, output):
    spec = cfg["refresh_right"]
    pose = spec["pose"]
    size = tuple(cfg["size_px"])
    camera = camera_at(*pose, size=size)
    anchor = original.take(original.sources == 1)
    anchor_view = render(anchor, pose, size)
    visible = render_layers(primary, background, pose, size)
    matte = matte_mask(visible, anchor_view, camera)
    if matte.mean() < .02:
        return primary, background, frozen, {"status": "no coherent matte"}

    # Rebuild the right strip only from synthesized splats. The original anchor
    # is immutable, even where it projects into the affected image.
    strip = hole_mask(anchor_view.alpha)
    strip[:, :camera.width // 2] = False
    pixels, ids, _, alpha = gaussian_cpu.fragments(primary, camera, far=120.)
    flagged = np.unique(ids[strip.ravel()[pixels] & (alpha >= .05)])
    stale = np.zeros(len(primary), dtype=bool)
    stale[flagged] = primary.sources[flagged] != 1
    if not stale.any():
        return primary, background, frozen, {"status": "no provisional matte splats"}

    candidate = primary.take(~stale)
    trusted_base = original.take(~stale[:len(original)])
    checked = [(p, render(trusted_base, p, CHECK_SIZE)) for p, _ in frozen]
    right_cfg = cfg | {"background": cfg["background"] | {"views": [spec]}}
    folder = output / "right-refresh"
    folder.mkdir()
    trial, rows = fill_background(candidate, background, right_cfg, painter, depth_model, checked, folder)
    after = render_layers(candidate, trial, pose, size)
    matte_after = float(matte_mask(after, anchor_view, camera).mean())
    result = {"status": "held", "removed_provisional": int(stale.sum()), "matte_before": float(matte.mean()),
              "matte_after": matte_after, "inpaint": rows}
    if rows[0]["status"] != "accepted" or matte_after >= .5 * matte.mean():
        return primary, background, frozen, result
    result["status"] = "accepted"
    return candidate, trial, checked, result


def save_layers(checkpoint, primary, background):
    cloud = primary.append(background)
    np.savez_compressed(checkpoint, **vars(cloud), sky=np.asarray(SKY, dtype="u1"),
                        background_start=len(primary), layer_order="background_first")


def camera_path(keyframes, fps):
    path = []
    for start, end in zip(keyframes, keyframes[1:]):
        steps = round((end["time"] - start["time"]) * fps)
        for i in range(steps):
            u = i / steps
            v = u * u * (3 - 2 * u)
            pose = [a + v * (b - a) for a, b in zip(start["pose"], end["pose"], strict=True)]
            path.append([start["time"] + i / fps, *pose])
    path.append([keyframes[-1]["time"], *keyframes[-1]["pose"]])
    return path


def export_route(before, primary, background, path, config, basefile, checkpoint, output, *,
                 before_background=None, compare_labels=("보강 전", "보강 후")):
    frames = []
    root = output / "video-frames"
    root.mkdir()
    stills = {round(row["time"] * config["fps"]): row["id"] for row in config["route"] if "id" in row}
    for index, (seconds, *pose) in enumerate(path):
        a = (render(before, pose, CHECK_SIZE) if before_background is None
             else render_layers(before, before_background, pose, CHECK_SIZE))
        b = render_layers(primary, background, pose, CHECK_SIZE)
        row = {"time": seconds, "pose": pose, "before": measure(a), "after": measure(b)}
        frames.append(row)
        Image.fromarray(b.rgb).save(root / f"{index:03d}.png")
        if index in stills:
            name = stills[index]
            for label, view in (("before", a), ("after", b)):
                Image.fromarray(view.rgb).save(output / f"{name}-{label}.png")
        if index % (2 * config["fps"]) == 0:
            print(f"Rendered {index}/{len(path) - 1}", flush=True)
    run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-framerate", str(config["fps"]), "-i",
         str(root / "%03d.png"), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(output / "village-tour.mp4")], check=True)

    stations = [("Anchor", [0, 0, 0])]
    stations += [(LABELS[row["id"]], row["pose"]) for row in config["route"] if "id" in row]
    inspections = [row for row in config["route"] if "id" in row]
    camera = camera_at(0, 0, 0, size=CHECK_SIZE)
    original = encode_world(basefile)
    if before_background is not None:
        original["backgroundStart"] = len(before)
    improved = encode_world(checkpoint) | {"backgroundStart": len(primary)}
    write_viewer({
        "title": config["title"], "initialScene": "filled", "initialStation": "Anchor",
        "scenes": {"original": original, "filled": improved},
        "sceneLabels": dict(zip(("original", "filled"), compare_labels, strict=True)),
        "stations": stations, "path": path, "stationLinks": True,
        "inspection_seconds": [0] + [row["time"] for row in inspections],
        "inspectionLabels": ["Anchor"] + [LABELS[row["id"]] for row in inspections],
        "size": CHECK_SIZE, "focal": camera.focal, "center": camera.intrinsic[:2, 2].tolist(),
        "eyeY": float(camera.pose.center[1] * CELL_METERS), "ground_bounds_m": [-1.25, -.5, 2., .5],
        "sidewalks_m": [[-1.25, -.5, 2., .5]], "buildings": [], "mapTriangles": [],
        "mapFar": 120, "farPlane": 120, "background": list(SKY), "walkSpeed": .5,
    }, output / "viewer.html")
    return frames, {name: frames[index] for index, name in stills.items()}


def export_comparison(output, keyframes):
    """Arrange the four paired renders without altering their content."""
    width, height = 256, 144
    canvas = Image.new("RGB", (62 + 4 * width, 52 + 2 * height + 28), "#17221f")
    draw = ImageDraw.Draw(canvas)
    for column, (name, label) in enumerate(LABELS.items()):
        left = 62 + column * width
        draw.text((left + 10, 14), label, fill="white")
        for row, phase in enumerate(("before", "after")):
            top = 39 + row * height
            if column == 0:
                draw.text((8, top + 10), phase.capitalize(), fill="white")
            with Image.open(output / f"{name}-{phase}.png") as source:
                canvas.paste(source.resize((width, height), Image.Resampling.LANCZOS), (left, top))
        before = 100 * keyframes[name]["before"]["low_alpha"]
        after = 100 * keyframes[name]["after"]["low_alpha"]
        after_text = "<0.01%" if 0 < after < .005 else f"{after:.2f}%"
        draw.text((left + 10, 39 + 2 * height + 9), f"Low opacity: {before:.2f}% to {after_text}",
                  fill="#d5eee4")
    canvas.save(output / "comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "route", "sdxl", "depth", "base", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cuda", "mps"))
    args = parser.parse_args()
    config = json.loads(args.input.read_text()) | json.loads(args.route.read_text())
    args.output.mkdir(parents=True)
    torch.set_num_threads(6)

    original, _ = load_world(args.base)
    world = original
    stages = []
    protected = list(config["baseline_protected"])
    frozen = [(pose, render(original, pose, CHECK_SIZE)) for pose in protected]
    print("Loading SDXL Base and DA2", flush=True)
    pipe = load_pipeline(args.sdxl, args.device)
    painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
    depth_model = MetricDepth("Outdoor", "cpu", args.depth, size="Small")

    checkpoint = args.output / "world.npz"
    for index, spec in enumerate(config["acquisition"]):
        print(f"Inpainting {spec['id']} from {spec['pose']}", flush=True)
        world, row = fill_view(world, spec, painter, depth_model, config, protected, frozen, args.output,
                               source_id=2 ** (index + 2))
        stages.append(row)
        if row["status"] == "accepted":
            protected.append(spec["pose"])
            save_world(checkpoint, world, SKY)
        write_record(args.output / "stages.json", stages)
        print(f"{row['id']}: {row['status']}, {row['added']} Gaussians", flush=True)
    background, layers = fill_background(world, world.take(slice(0, 0)), config, painter, depth_model,
                                         frozen, args.output)
    world, background, trusted, refresh = refresh_flat_right(
        original, world, background, config, painter, depth_model, frozen, args.output,
    )
    del painter, pipe, depth_model

    save_layers(checkpoint, world, background)
    path = camera_path(config["route"], config["fps"])
    frames, keys = export_route(original, world, background, path, config, args.base, checkpoint, args.output)
    export_comparison(args.output, keys)
    write_record(args.output / "report.json",
                 route_report(args, config, original, world, background, stages, layers, frozen, checkpoint, frames, keys,
                              trusted=trusted, refresh=refresh))


def route_report(args, config, original, world, background, stages, layers, frozen, checkpoint, frames, keys,
                 *, trusted=None, refresh=None):
    result = {
        "source_sha256": checksum(args.base), "world_sha256": checksum(checkpoint),
        "prompt_sha256": checksum(args.input), "route_sha256": checksum(args.route),
        "device": args.device, "torch": str(torch.__version__), "diffusers": version("diffusers"),
        "outdoor_depth_sha256": checksum(args.depth / "model.safetensors"),
        "before_gaussians": len(original), "after_gaussians": len(world) + len(background),
        "primary_gaussians": len(world), "background_gaussians": len(background), "stages": stages,
        "background_stages": layers, "right_refresh": refresh,
        "protected": [protection(ref, render_layers(world, background, pose, CHECK_SIZE))
                      for pose, ref in (frozen if trusted is None else trusted)],
        "original_view_changes": [protection(ref, render_layers(world, background, pose, CHECK_SIZE))
                                  for pose, ref in frozen],
        "size_px": CHECK_SIZE, "fps": config["fps"], "inpaint_size_px": config["size_px"],
        "hole_alpha": HOLE_ALPHA, "support_alpha": ALPHA, "keyframes": keys, "frames": frames,
        "means": {stage: {key: float(np.mean([row[stage][key] for row in frames]))
                           for key in ("low_alpha", "support")} for stage in ("before", "after")},
    }
    print(result["means"], flush=True)
    return result


if __name__ == "__main__":
    main()

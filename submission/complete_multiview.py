"""Complete a saved 3D Gaussian scene from multiple calibrated views on CUDA."""

import argparse
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.meadow_world import surface
from reconstruction.town import sky_image
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection, SKY
from village import load_pipeline, sample
from village_refine import layers, nearest, ray_depth
from village_route import camera_path, reflect_boundary, save_layers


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


def largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    if count <= 1:
        return mask
    return labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def expand(mask, radius):
    return cv2.dilate(mask.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (2 * radius + 1, 2 * radius + 1))).astype(bool)


def shrink(mask, radius):
    return ~expand(~mask, radius)


def seed_mask(image, permitted, certain):
    if int(certain.sum()) < 18 or not (permitted & ~certain).any():
        return certain
    mask = np.where(permitted, cv2.GC_PR_FGD, cv2.GC_BGD).astype("u1")
    mask[certain] = cv2.GC_FGD
    bg, fg = (np.zeros((1, 65), "f8") for _ in range(2))
    cv2.grabCut(image, mask, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    return largest((mask % 2 == 1) & permitted)


def rect_mask(shape, coordinates):
    x, y, w, h = coordinates
    mask = np.zeros(shape, bool)
    mask[y:y+h, x:x+w] = True
    return mask


def anchor_subjects(primary, renderer, config, image_path, output):
    objects = config.get("subjects", [])
    if not objects:
        return primary, [], [], []
    image = np.asarray(Image.open(image_path).convert("RGB"))
    size = tuple(config["anchor_size_px"])
    camera = camera_at(*config["anchor"], size=size)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    source = primary.take(primary.sources == config["anchor_source"])
    ref, _ = observe(renderer, source, source.take(slice(0, 0)), camera)
    uv, old_z = camera.project(primary.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    ratios = np.ones(len(primary), "f4")
    memberships = []
    rows = []
    visual = image.copy()
    for obj in objects:
        mask = seed_mask(image, rect_mask(ref.alpha.shape, obj["bounds_px"]),
                         rect_mask(ref.alpha.shape, obj["seed_px"]))
        mature = shrink(mask, 4) & ref.supported
        distance, pixels = nearest(mature)
        local = ref.depth.ravel()[pixels]
        match = inside & mask[y, x] & np.isfinite(local[y, x]) & (old_z > .15)
        source_anchor = primary.sources == config["anchor_source"]
        edge = match & source_anchor & ~mature[y, x] & (distance[y, x] <= 34.)
        # Compress the trailing depth at the measured silhouette, retaining
        # the source pixel and the projected footprint at the original camera.
        excess = old_z - local[y, x] - np.maximum(.31, .055 * local[y, x])
        altered = edge & (excess > .03)
        offset = np.minimum(.87 * excess[altered], .42 * old_z[altered])
        ratios[altered] = 1. - offset / old_z[altered]
        corrected = old_z * ratios
        belongs = (match & (primary.sources < 20)
                   & (np.abs(corrected - local[y, x]) <= np.maximum(.9, .12 * local[y, x])))
        memberships.append(belongs)
        rows.append({"name": obj["id"], "pixels": int(mask.sum()), "radial_adjustments": int(altered.sum()),
                     "median_displacement_m": float(np.median(offset)) if len(offset) else 0.,
                     "foreground_splats": int(belongs.sum())})
        visual[mask] = (visual[mask] * .68 + np.array([255, 140, 40]) * .32).astype("u1")
    moved = ratios != 1.
    means = primary.means.copy()
    cov = primary.covars.copy()
    center = optical_center(camera)
    means[moved] = center + (means[moved] - center) * ratios[moved, None]
    cov[moved] *= ratios[moved, None, None] ** 2
    corrected = replace(primary, means=means, covars=cov)
    Image.fromarray(visual).save(output / "anchor-silhouettes.jpg", quality=93)
    return (corrected, [primary.take(mask) for mask in memberships],
            [corrected.take(mask) for mask in memberships], rows)


def trim_subject_backfill(primary, subjects, renderer, config):
    """Remove auxiliary gap filler that is behind the anchor and spills through the side silhouette."""
    if not subjects:
        return primary, {"removed": 0}
    sources = primary.sources
    suspects = np.flatnonzero(((sources > 0) & (sources < 20)) | ((sources >= 80) & (sources < 200)))
    probe = primary.take(suspects)
    camera = camera_at(*config["anchor"], size=(640, 360))
    anchor = primary.take(primary.sources == config["anchor_source"])
    ref, _ = observe(renderer, anchor, primary.take(slice(0,0)), camera)
    uv, z = camera.project(probe.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    d = ref.depth[y, x]
    color_error = np.abs(probe.rgb - ref.rgb[y, x] / 255.).mean(axis=1)
    measured_front = (inside & (ref.alpha[y, x] >= .86)
                      & (np.abs(z - d) <= np.maximum(.18, .033 * d)) & (color_error <= .13))
    drop = np.zeros(len(probe), bool)
    for row in config["acquisition"]:
        if abs(row["pose"][1]) < 2.5:
            continue
        camera = camera_at(*row["pose"], size=(640, 360))
        uv, z = camera.project(probe.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        for subject in subjects:
            alpha, depth = screen_subject(renderer, subject, camera)
            solid = largest(alpha >= .74)
            if not solid.any():
                continue
            distance, lookup = nearest(solid)
            nearby = depth.ravel()[lookup[y, x]]
            ring = (distance[y, x] <= 43.) & (alpha[y, x] < .82)
            around = (z >= nearby - .39) & (z <= nearby + np.maximum(1.25, .35 * nearby))
            drop |= ~measured_front & inside & ring & around
    keep = np.ones(len(primary), bool)
    keep[suspects[drop]] = False
    return primary.take(keep), {"removed": int(drop.sum()), "source_bands": [[1, 19], [80, 199]]}


def subject_regions(renderer, subjects, camera, radius):
    regions = []
    x, y = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
    for part in subjects:
        alpha, depth = screen_subject(renderer, part, camera)
        solid = largest(alpha >= .67)
        if solid.sum() < 28:
            regions.append(None)
            continue
        core = shrink(solid, 2) & (alpha >= .82)
        hi, lo = np.nonzero(solid)
        lateral = camera.pose.center[2]
        # Edit the visible extension of the torso. Keeping the head and lower
        # contours fixed gives SDXL an identifiable animal in each view.
        side = x <= np.quantile(lo, .47) if lateral < 0 else x >= np.quantile(lo, .53)
        torso = (y >= hi.min() - 3) & (y <= hi.min() + .66 * np.ptp(hi))
        envelope = expand(solid, radius)
        edit = envelope & side & torso & (alpha < .88) & ~core
        regions.append((core, envelope, depth, edit))
    return regions


def scene_edit(observation, regions):
    # Keep coherent disocclusions. Tiny low-alpha fragments are often splat
    # sampling noise inside already observed surface detail.
    gaps = cv2.morphologyEx((observation.alpha < .72).astype("u1"), cv2.MORPH_CLOSE,
                            np.ones((5, 5), "u1")).astype(bool)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(gaps.astype("u1"))
    valid = stats[:, cv2.CC_STAT_AREA] >= 54
    valid[0] = False
    gaps = valid[ids]
    objects = np.zeros_like(gaps)
    for region in regions:
        if region is not None:
            objects |= region[3]
    return gaps | objects, gaps, objects


def correct_depth(raw, old, edit):
    known = old.supported & ~edit
    calibration_view = replace(old, alpha=np.where(known, old.alpha, 0.))
    distance, _ = nearest(edit)
    aligned, audit = ray_depth(raw, calibration_view, distance, max_global_error=.42)
    if audit["heldout_median_absrel"]["ray"] > .10:
        raise ValueError(f"High held-out ray residual: {audit['heldout_median_absrel']['ray']:.3f}")
    return aligned, audit


def object_layer(rgb, aligned, region, edit):
    core, envelope, observed, local_edit = region
    valid = core & (observed > .2) & np.isfinite(aligned)
    if valid.sum() < 16:
        return None
    subject = seed_mask(rgb, envelope & (core | edit), core)
    distance, index = nearest(valid)
    reference = observed.ravel()[index]
    corrected = aligned + float(np.median((observed - aligned)[valid]))
    near = np.abs(corrected - reference) <= np.clip(.14 * reference, .42, 1.1)
    usable = shrink(subject, 2) & local_edit & edit & near & (distance < 55)
    return corrected, usable


@dataclass(frozen=True)
class Patch:
    camera: object
    depth: np.ndarray
    mask: np.ndarray
    color: np.ndarray
    cloud: object
    part: int
    prior: Projection


def capture(renderer, primary, background, subjects, config, row, painter, depth_model, output):
    camera = camera_at(*row["pose"], size=tuple(config["size_px"]))
    old, _ = observe(renderer, primary, background, camera)
    regions = subject_regions(renderer, subjects, camera, config.get("subject_pad_px", 21))
    mask, gaps, objects = scene_edit(old, regions)
    record = row | {"mask_px": int(mask.sum()), "geometry_gap_px": int(gaps.sum()),
                    "object_edit_px": int(objects.sum())}
    if mask.sum() < 96:
        return [], record | {"status": "covered", "proposed": 0}

    edit = expand(mask, 3)
    guide, _ = reflect_boundary(old.rgb, old.supported & ~edit, edit)
    for region in regions:
        if region is None:
            continue
        core, _, _, missing = region
        if core.any():
            texture, distance = reflect_boundary(old.rgb, core, missing)
            near = missing & (distance <= 14)
            guide[near] = texture[near]
    rgb = sample(painter, config, row["seed"], repair=(guide, edit), strength=row.get("strength", config["strength"]))
    raw, _ = depth_model.estimate(rgb)
    aligned, audit = correct_depth(raw, old, edit)
    record["alignment"] = audit
    patches = []
    terrain = gaps & ~objects & np.isfinite(aligned) & (aligned > .15)
    new = surface(camera, rgb, aligned, terrain, 1500 + row["seed"] % 73)
    if len(new):
        patches.append(Patch(camera, aligned, terrain, rgb, new, -1, old))
    for i, region in enumerate(regions):
        if region is None:
            continue
        result = object_layer(rgb, aligned, region, edit)
        if result is not None:
            corrected, usable = result
            new = surface(camera, rgb, corrected, usable, 1600 + i)
            if len(new):
                patches.append(Patch(camera, corrected, usable, rgb, new, i, old))
    for name, image in (("before", old.rgb), ("mask", edit.astype("u1")*255), ("inpaint", rgb)):
        Image.fromarray(image).save(output / f"{row['id']}-{name}.jpg", quality=91)
    return patches, record | {"proposed": sum(len(p.cloud) for p in patches),
                              "status": "sampled" if patches else "held by depth"}


def match_patches(patch, partners):
    """Require a second view and interpolate its depth discrepancy along the source ray."""
    cloud = patch.cloud
    origin = optical_center(patch.camera)
    rays = cloud.means - origin
    z = rays @ patch.camera.world_to_camera[2, :3]
    rays /= z[:, None]
    votes = np.zeros(len(cloud), "i4")
    depth_sum = np.zeros(len(cloud), "f4")
    colors = np.zeros_like(cloud.rgb)
    for other in partners:
        if other is patch or other.part != patch.part:
            continue
        if np.linalg.norm(optical_center(other.camera) - origin) > 1.0:
            continue
        uv, other_z = other.camera.project(cloud.means)
        xy, inside = pixels_at(uv, other.camera)
        x, y = xy.T
        distance, lookup = nearest(other.mask)
        index = lookup[y, x]
        expected = other.depth.ravel()[index]
        appearance = other.color.reshape(-1, 3)[index] / 255.
        slope = rays @ other.camera.world_to_camera[2, :3]
        dz = expected - other_z
        tolerance = np.maximum(.11, (.043 if patch.part >= 0 else .030) * expected)
        agrees = (inside & (other_z > .15) & (slope > .4) & (distance[y,x] <= 2.5)
                  & (np.abs(dz) <= tolerance)
                  & (np.abs(appearance - cloud.rgb).mean(axis=1) < .16))
        votes[agrees] += 1
        depth_sum[agrees] += dz[agrees] / slope[agrees]
        colors[agrees] += appearance[agrees]
    keep = votes >= 1
    if not keep.any():
        return cloud.take(keep)
    corrected_z = z[keep] + .65 * depth_sum[keep] / votes[keep]
    ratio = (corrected_z / z[keep]).astype("f4")
    color = .5 * cloud.rgb[keep] + .5 * colors[keep] / votes[keep,None]
    return replace(cloud.take(keep), means=(origin + rays[keep] * corrected_z[:, None]).astype("f4"),
                   covars=(cloud.covars[keep] * ratio[:,None,None]**2).astype("f4"),
                   rgb=color.astype("f4"))


def guard_patch(layer, references, accepted, terrain):
    keep = np.ones(len(layer), bool)
    for camera, original in references:
        uv, z = camera.project(layer.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        depth = original.depth[y, x]
        protected = inside & (z > .03) & original.supported[y, x]
        clearance = np.maximum(.10, (.018 if terrain else .028) * depth)
        keep &= ~(protected & (z < depth - clearance))
    if len(accepted) and keep.any():
        indexes = np.flatnonzero(keep)
        duplicate, _ = cKDTree(accepted.means).query(layer.means[indexes], distance_upper_bound=.062, workers=4)
        keep[indexes] &= ~np.isfinite(duplicate)
    return layer.take(keep)


def connected_terrain(layer, patch):
    """Keep dense patches with a color and depth connection to observed terrain."""
    if not len(layer):
        return layer
    uv, z = patch.camera.project(layer.means)
    xy, inside = pixels_at(uv, patch.camera)
    x, y = xy.T
    known = patch.prior.supported
    distance, lookup = nearest(known)
    nearby = lookup[y, x]
    ref_z = patch.prior.depth.ravel()[nearby]
    ref_rgb = patch.prior.rgb.reshape(-1, 3)[nearby] / 255.
    keep = inside & (distance[y, x] <= 47.)
    pixels = np.zeros(known.shape, "u1")
    pixels[y[keep], x[keep]] = 1
    pixels = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels)
    connected = labels[y, x]
    seam = (keep & (distance[y, x] <= 13.)
            & (np.abs(z - ref_z) <= np.maximum(.42, .09 * ref_z))
            & (np.abs(layer.rgb - ref_rgb).mean(axis=1) <= .20))
    anchors = np.bincount(connected[seam], minlength=count)
    usable = (stats[:, cv2.CC_STAT_AREA] >= 44) & (anchors >= 4)
    usable[0] = False
    return layer.take(keep & usable[connected])


def fuse_captures(primary, subjects, captures, references, terrain_references, attempts):
    observed = [patch for view in captures for patch in view]
    merged = primary.take(slice(0, 0))
    for view, record in zip(captures, attempts, strict=True):
        counts = np.zeros(len(subjects), dtype="i4")
        terrain = 0
        matched = 0
        for patch in view:
            corroborated = match_patches(patch, observed)
            if not len(corroborated):
                continue
            matched += len(corroborated)
            checks = terrain_references if patch.part == -1 else references
            added = guard_patch(corroborated, checks, merged, patch.part == -1)
            if patch.part == -1:
                added = connected_terrain(added, patch)
            merged = merged.append(added)
            if patch.part >= 0:
                subjects[patch.part] = subjects[patch.part].append(added)
                counts[patch.part] += len(added)
            else:
                terrain += len(added)
        record["object_splats"] = counts.tolist()
        record["landscape"] = terrain
        record["matched_before_surface_checks"] = matched
        record["added"] = terrain + int(counts.sum())
        if record["proposed"]:
            record["status"] = "fused with agreement" if record["added"] else "held by cross-view checks"
    return primary.append(merged), subjects


def paths(route_file):
    saved = json.loads(route_file.read_text())
    if "path_t_x_z_yaw" in saved:
        return saved["path_t_x_z_yaw"], 12
    return camera_path(saved["route"], saved["fps"]), saved["fps"]


def metrics(old, new):
    valid = old.supported & new.supported
    closer = new.depth < old.depth - np.maximum(.12, .045 * old.depth)
    return {
        "alpha_before": float(old.supported.mean()), "alpha_after": float(new.supported.mean()),
        "low_before": float((old.alpha < .35).mean()), "low_after": float((new.alpha < .35).mean()),
        "nearer_on_supported": float((valid & closer).sum() / max(1, old.supported.sum())),
    }


def compare(renderer, before, after, foreground, repaired_foreground, config, output):
    size = (640, 360)
    width, height = 320, 180
    views = config["inspect"]
    image = Image.new("RGB", (87 + len(views)*(width+4), 38+2*height+4), "#24312b")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    records = []
    for i, row in enumerate(views):
        camera = camera_at(*row["pose"], size=size)
        first, _ = observe(renderer, *before, camera)
        second, _ = observe(renderer, *after, camera)
        x = 87 + i * (width+4)
        draw.text((x+8, 8),row["label"],"white",font=font)
        for j, projection in enumerate((first,second)):
            image.paste(Image.fromarray(projection.rgb).resize((width,height),Image.Resampling.LANCZOS),
                        (x,38+j*(height+4)))
            if not i:
                draw.text((6,47+j*(height+4)), ("Before","After")[j], "white", font=font)
            Image.fromarray(projection.rgb).save(output / f"inspection-{i}-{j}.jpg", quality=94)
        record = row | metrics(first, second)
        if foreground:
            measures = []
            for a, b in zip(foreground, repaired_foreground, strict=True):
                a_alpha, _ = screen_subject(renderer, a, camera)
                b_alpha, _ = screen_subject(renderer, b, camera)
                def silhouette(alpha):
                    strong = alpha > .55
                    return {"solid": int(strong.sum()), "detached": int((strong & ~largest(strong)).sum()),
                            "partial": int(((alpha>.12) & (alpha<=.55)).sum())}
                measures.append({"before": silhouette(a_alpha), "after": silhouette(b_alpha)})
            record["foreground"] = measures
        records.append(record)
    image.save(output / "comparison.png")
    return records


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "base", "route", "sdxl", "depth", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--anchor-image", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = json.loads(args.input.read_text())
    output = args.output
    original, background = layers(args.base)
    renderer = Renderer(160)
    path, fps = paths(args.route)
    meter = MemoryBudget(BUDGET_BYTES)
    torch.set_num_threads(4)
    print(f"CUDA inference GPU: {torch.cuda.get_device_name(0)}", flush=True)
    prior = []
    for pose in config["protect"]:
        camera = camera_at(*pose, size=(512,288))
        observation, _ = observe(renderer, original, background, camera)
        prior.append((camera, observation))

    terrain_refs = list(prior)
    for row in path[::24]:
        camera = camera_at(*row[1:], size=(480, 270))
        observation, _ = observe(renderer, original, background, camera)
        terrain_refs.append((camera, replace(observation, supported=(observation.alpha >= .94) & (observation.depth > .1))))

    attempts = []
    with meter:
        with meter.measure("sequential_rgbd_and_fusion"):
            primary, old_subjects, subjects, adjustments = anchor_subjects(original, renderer, config, args.anchor_image, output)
            primary, backfill = trim_subject_backfill(primary, subjects, renderer, config)
            print("Old silhouette backfill removed:", backfill["removed"], flush=True)
            captures = []
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
            depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            for row in config["acquisition"]:
                print(f"Acquiring {row['id']} from {row['pose']}", flush=True)
                try:
                    patches, record = capture(renderer, primary, background, subjects, config, row, painter, depth, output)
                except ValueError as error:
                    patches, record = [], row | {"status": "held by depth or image checks",
                                                 "proposed": 0, "reason": str(error)}
                captures.append(patches)
                attempts.append(record)
            primary, subjects = fuse_captures(primary, subjects, captures, prior, terrain_refs, attempts)
            for record in attempts:
                print(record["id"], record["status"], record["added"], flush=True)
            del painter, pipe, depth
            torch.cuda.empty_cache()
        checkpoint = output / "world.npz"
        save_layers(checkpoint, primary, background)
        before = (original, background)
        after = (primary, background)
        with meter.measure("heldout_and_tour_cuda"):
            inspections = compare(renderer, before, after, old_subjects, subjects, config, output)
            frames = video(renderer, before, after, path, fps, tuple(config["frame_px"]), output / "tour.mp4")

    write_record(output / "report.json", {
        "scene": config["scene"], "device": "cuda", "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gsplat": renderer.version, "diffusers": version("diffusers"), "memory": meter.report(),
        "method_sha256": checksum(Path(__file__)),
        "input_sha256": checksum(args.input), "route_sha256": checksum(args.route), "base_sha256": checksum(args.base),
        "world_sha256": checksum(checkpoint), "depth_sha256": checksum(args.depth / "model.safetensors"),
        "anchor_image_sha256": checksum(args.anchor_image) if args.anchor_image else None,
        "gaussians_before": len(original)+len(background), "gaussians_after": len(primary)+len(background),
        "frame_px": config["frame_px"], "fps": fps, "anchor_adjustments": adjustments,
        "trimmed_backfill": backfill,
        "acquisition": attempts, "heldout": inspections, "frames": frames,
        "means": {key: float(np.mean([row[key] for row in frames])) for key in ("alpha_before","alpha_after","low_before","low_after")},
    })


if __name__ == "__main__":
    main()

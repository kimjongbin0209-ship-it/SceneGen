"""Extend the frozen meadow with sequential SDXL, DA2 and a measured camera baseline."""

import argparse
import gc
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from . import meadow_sdxl as sdxl
from .cuda import MemoryBudget, Renderer
from .harbor_kcloud_placement import screen, transport
from .harbor_pose_sampling import BUDGET_BYTES, EMB_KEYS, checksum, write_record
from .lucid_da2 import MetricDepth
from . import meadow_panorama, meadow_world
from .lucid_station_world import fit_depth
from .meadow_disocclusion import select_safe
from .meadow_world import GRID, KEYFRAMES, route, surface
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY, guide_image

LANDSCAPE = (
    "Detailed landscape photograph of an empty Alpine pasture in golden late afternoon side light. "
    "Deep green gently rolling hills fill the distance. High horizon, a narrow strip of pale sky, "
    "mature trees on the ridge, natural uneven pasture grass in the foreground. Ground level wide-angle photograph."
)
NEGATIVE = "cattle, cow, animal, house, cabin, building, people, fence posts, collage, writing, painting"
STRENGTH = 0.55
SEED = 241113
POISSON = False  # --poisson: Poisson-blend each station's SDXL fill onto its observed pixels
PANORAMA = False  # --panorama: every station's plate comes from one shared cylindrical panorama
DEPTH_POISSON = False  # --depth-poisson: integrate DA2 log-depth gradients from the background boundary


def seat_depth(aligned, rendered, hole):
    """Make the new depth continue the existing surface where the hole meets the background.

    After the global scale/offset fit, a station's DA2 depth can still be off by a few percent
    along the hole boundary, which shows as a step (a seam) from other viewpoints. Inside the hole
    this keeps DA2's log-depth gradients but solves for values that meet the rendered depth on
    the boundary. Foreground pixels next to the hole (the animals) are not used as boundary, so
    the disoccluded ground is never pulled towards the animal.
    """
    from .inpaint import poisson

    known = np.isfinite(rendered) & (rendered > 0.1) & ~hole
    front = meadow_world.foreground(rendered, hole)
    solve = (hole | front | ~known) & np.isfinite(aligned) & (aligned > 0.1)
    if not (hole & solve).any() or not (known & ~front).any():
        return aligned
    keep = np.log(np.where(known, rendered, np.where(aligned > 0.1, aligned, 1.0)))[..., None]
    raw = np.log(np.where(aligned > 0.1, aligned, 1.0))[..., None]
    seated = np.exp(poisson(raw, keep, solve, quantize=False)[..., 0])
    return np.where(hole & solve, seated, aligned).astype(aligned.dtype)
PLATE_PROMPTS = {
    "Left": "Eye-level landscape photo, empty lush yellow-green grazing meadow on a slope, diagonal evening shadows. An ascending wooded hill fills the entire upper edge. Dense leafy trees, forest at the top, short sunlit pasture below. Golden hour sun outside the picture.",
    "Right": "Eye-level countryside photo, sunlit green grass pasture in front, wooded hills and scattered mature conifers and oaks behind it, pale cream sky at the upper edge, warm late afternoon side light from outside the picture.",
    "Rear": "Landscape photograph of short emerald and golden-green meadow grass in the foreground. Gentle slopes, mature trees along the high ridge, a peaceful pasture in warm side light, sun outside the picture.",
}


def look(x, z):
    return round(math.degrees(math.atan2(-z, 12.5 - x)), 3)


def stations():
    views = [
        (f"Pan{side}{angle}", (0.0, 0.0, sign * angle))
        for side, sign in (("Left", -1), ("Right", 1))
        for angle in (20, 40)
    ]
    for row, x in (("Middle", -1.6), ("Back", -3.2)):
        views.append((row, (x, 0.0, 0.0)))
    for side, sign in (("Left", -1), ("Right", 1)):
        for col, z in (("Inner", sign * 1.8), ("Outer", sign * 3.6)):
            for row, x in (("Back", -3.2), ("Middle", -1.6), ("Front", 0.0)):
                views.append((side + col + row, (x, z, look(x, z))))
    return views


def encode(pipe, prompt, negative=None):
    with torch.inference_mode():
        return dict(
            zip(
                EMB_KEYS,
                pipe.encode_prompt(
                    prompt=prompt,
                    negative_prompt=negative or NEGATIVE + ", visible sun, sun disc, lens flare",
                    device="cuda",
                ),
                strict=True,
            )
        )


def landscape_plates(pipe, out):
    # A native, textured SDXL reference supplies detail beyond the old image boundary.
    # Each side gets its own landscape. None of these plates defines world geometry.
    plates = {}
    width, height = sdxl.SIZE
    for i, side in enumerate(("Left", "Right", "Rear")):
        path = out / (side + "-landscape.png")
        if not path.exists():
            with torch.inference_mode():
                image = pipe(
                    **encode(pipe, PLATE_PROMPTS[side]),
                    image=Image.new("RGB", sdxl.SIZE, "#808080"),
                    mask_image=Image.new("L", sdxl.SIZE, 255),
                    strength=1.0,
                    width=width,
                    height=height,
                    original_size=(height, width),
                    target_size=(height, width),
                    num_inference_steps=sdxl.CFG["steps"],
                    guidance_scale=sdxl.CFG["guidance"],
                    generator=torch.Generator(device="cpu").manual_seed(
                        SEED + 2000 + i
                    ),
                ).images[0]
            image.save(path)
        plates[side] = np.asarray(Image.open(path).convert("RGB"))
    return plates


def fill(pipe, embeddings, guide, seed, plate, depth=None):
    edit = ~guide.supported
    if not edit.any():
        return guide.rgb.copy()
    # With --edge-aware, pixels clearly in front of their surroundings (the animals) are not
    # extended or mirrored into the hole: only the background side of a silhouette is.
    source = guide if depth is None else meadow_world.background_sources(guide, depth)[0]
    extended = guide_image(source, edit)
    distance, labels = cv2.distanceTransformWithLabels(
        (~source.supported).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    # Reflect a short, actually observed strip to carry grass texture and the hillside
    # silhouette through the join. Beyond that strip SDXL supplies a new landscape.
    yy, xx = np.indices(edit.shape, dtype="f4")
    coords = np.zeros((int(labels.max()) + 1, 2), "f4")
    coords[labels[source.supported]] = np.stack((xx[source.supported], yy[source.supported]), axis=-1)
    near = coords[labels]
    offset = near - np.stack((xx, yy), axis=-1)
    uv = near + offset * np.minimum(1.0, 96.0 / np.maximum(distance, 1.0))[..., None]
    if depth is not None:
        distance = cv2.distanceTransform(edit.astype("u1"), cv2.DIST_L2, 5)
    reflected = cv2.remap(
        guide.rgb, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    reliable = (
        cv2.remap(
            source.supported.astype("f4"),
            uv,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        > 0.999
    )
    reflected = np.where(reliable[..., None], reflected, extended)
    distance = distance[..., None]
    # With a shared panorama the plate is already aligned with what the station observes, so it
    # takes over a few pixels inside the hole instead of after a long mirrored strip.
    blend = np.clip((distance - 4.0) / 24.0, 0.0, 1.0) if PANORAMA else np.clip((distance - 22.0) / 215.0, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)
    init = np.rint((1 - blend) * reflected + blend * plate).astype("u1")
    width, height = sdxl.SIZE
    with torch.inference_mode():
        img = pipe(
            **embeddings,
            image=Image.fromarray(init),
            mask_image=Image.fromarray(edit.astype("u1") * 255),
            strength=STRENGTH,
            width=width,
            height=height,
            original_size=(height, width),
            target_size=(height, width),
            num_inference_steps=sdxl.CFG["steps"],
            guidance_scale=sdxl.CFG["guidance"],
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
    if POISSON:
        # Match the hole's tone to every observed boundary pixel instead of a 30 px ramp.
        from .inpaint import poisson

        img = np.rint(poisson(np.asarray(img), guide.rgb, edit)).clip(0, 255).astype("u1")
    else:
        weight = np.minimum(distance / 30.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        img = np.rint(weight * np.asarray(img) + (1 - weight) * reflected).astype("u1")
    img[~edit] = guide.rgb[~edit]
    if not np.array_equal(img[~edit], guide.rgb[~edit]):
        raise ValueError("Observed colors changed")
    return img


def shared_panorama(pipe, root, out):
    """Generate (or reload) the panorama that every station's plate is sampled from."""
    path = out / "references" / "panorama.png"
    anchor = camera_at(0.0, 0.0, 0.0, size=sdxl.SIZE)
    if path.exists():
        return np.asarray(Image.open(path).convert("RGB")), anchor
    front = np.asarray(Image.open(root / "world" / "Front.png").convert("RGB"))
    warped, known = meadow_panorama.anchor_to_cylinder(front, anchor)
    pano, calls = meadow_panorama.outpaint(pipe, encode(pipe, LANDSCAPE), warped, known, SEED + 500)
    Image.fromarray(pano).save(path)
    write_record(out / "references" / "panorama.json",
                 {"anchor_sha256": checksum(root / "world" / "Front.png"), "calls": calls,
                  "half_yaw_deg": 80.0, "shape": list(pano.shape), "panorama_sha256": checksum(path)})
    return pano, anchor


def read_json(path):
    return json.loads(path.read_text())


def nearest(pose, refs):
    def cost(rec):
        prev = rec[0]
        return (
            math.hypot(prev[0] - pose[0], prev[1] - pose[1])
            + abs(prev[2] - pose[2]) / 12.0
        )

    return [record for _, record in sorted(refs, key=cost)[:6]]


def build(args):
    out, root = args.output, args.root
    out.mkdir(parents=True, exist_ok=True)
    refs_dir = out / "references"
    refs_dir.mkdir(exist_ok=True)
    source = root / "world"
    parent_file = root / "completed" / "world.npz"
    parent_hash = checksum(parent_file)
    old = read_json(source / "generation.json")
    sampling = root / "candidates" / "sampling.json"
    if (
        parent_hash != read_json(parent_file.with_suffix(".json"))["world_sha256"]
        or checksum(sampling) != old["sampling_manifest"]
        or checksum(args.depth / "model.safetensors") != old["depth_weights"]
        or any(
            checksum(args.model / name) != sha
            for name, sha in read_json(sampling)["model_files"].items()
        )
    ):
        raise ValueError(
            "Weights or parent world differ from the accepted small meadow"
        )
    views = stations()
    stamp = {
        "parent_sha256": parent_hash,
        "source_manifest_sha256": checksum(sampling),
        "method_sha256": checksum(Path(__file__)),
        "stations": views,
        "seed": SEED,
        "prompt": LANDSCAPE,
        "negative": NEGATIVE,
        "strength": STRENGTH,
        **({"edge_aware": True} if meadow_world.EDGE_AWARE else {}),
        **({"blend": "poisson"} if POISSON else {}),
        **({"depth": "poisson-seated"} if DEPTH_POISSON else {}),
        **({"plates": "shared-panorama"} if PANORAMA else {}),
        "plate_prompts": PLATE_PROMPTS,
        "depth_sha256": old["depth_weights"],
        "original_sources": {
            n: [checksum(source / (n + end)) for end in (".png", "-rgbd.npz")]
            for n, _ in KEYFRAMES
        },
    }
    manifest = out / "expansion.json"
    if manifest.exists() and read_json(manifest) != json.loads(json.dumps(stamp)):
        raise ValueError("Output belongs to another configuration")
    write_record(manifest, stamp)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    parent, _ = load_world(parent_file)
    cloud = parent
    refs = []
    info = []
    for name, pose in KEYFRAMES:
        rgb = np.array(Image.open(source / (name + ".png")).convert("RGB"))
        with np.load(source / (name + "-rgbd.npz")) as f:
            refs.append((pose, (camera_at(*pose, size=GRID), rgb, f["aligned"])))
    with meter:
        with meter.measure("models"):
            da = MetricDepth("Outdoor", "cuda", args.depth)
            pipe, _ = sdxl.pipeline(args.model, inpaint=True)
            # The shared host has limited RAM. Keep the one SDXL pipeline on this vGPU.
            pipe.remove_all_hooks()
            pipe.to("cuda")
            gc.collect()
            embeddings = encode(pipe, LANDSCAPE)
        plates = landscape_plates(pipe, refs_dir)
        if PANORAMA:
            pano, anchor = shared_panorama(pipe, root, out)
        guards = []
        for _, x, z, yaw in route()[::12]:
            cam = camera_at(x, z, yaw, size=GRID)
            obs = screen(renderer, parent, cam)
            guards.append(
                (cam, cv2.dilate(np.nan_to_num(obs.depth), np.ones((5, 5), "u1")))
            )
        for i, (name, pose) in enumerate(views):
            with meter.measure(name):
                cam = camera_at(*pose, size=GRID)
                img = refs_dir / (name + ".png")
                data = refs_dir / (name + "-depth.npz")
                layer_file = refs_dir / (name + "-layer.npz")
                report = refs_dir / (name + ".json")
                if report.exists():
                    row = read_json(report)
                    if [checksum(f) for f in (img, data, layer_file)] != row["sha256"]:
                        raise ValueError(f"Damaged checkpoint {name}")
                    layer, _ = load_world(layer_file)
                    rgb = np.array(Image.open(img).convert("RGB"))
                    with np.load(data) as f:
                        aligned = f["aligned"]
                else:
                    obs = screen(renderer, cloud, cam)
                    guide, counts = transport(renderer, cloud, cam, nearest(pose, refs))
                    # Where native texture is unavailable retain high-opacity colors from the 3D render.
                    stable = cv2.resize(obs.alpha, sdxl.SIZE) >= 0.97
                    fallback = stable & ~guide.supported
                    guide.rgb[fallback] = cv2.resize(obs.rgb, sdxl.SIZE)[fallback]
                    guide.supported[fallback] = True
                    seed = SEED + 1000 + i
                    side = (
                        "Left" if pose[2] < -1 else "Right" if pose[2] > 1 else "Rear"
                    )
                    station_plate = plates[side]
                    if PANORAMA:
                        station_plate, covered = meadow_panorama.plate(pano, anchor, cam.resized(*sdxl.SIZE))
                        station_plate[~covered] = plates[side][~covered]
                    rgb = fill(pipe, embeddings, guide, seed, station_plate,
                               obs.depth if meadow_world.EDGE_AWARE else None)
                    Image.fromarray(rgb).save(img)
                    raw, hw = da.estimate(rgb)
                    raw = cv2.resize(raw, GRID, interpolation=cv2.INTER_AREA)
                    overlap = obs.supported & (
                        cv2.resize(
                            guide.supported.astype("f4"),
                            GRID,
                            interpolation=cv2.INTER_AREA,
                        )
                        > 0.99
                    )
                    aligned, fit = fit_depth(raw, obs.depth, overlap)
                    if DEPTH_POISSON:
                        aligned = seat_depth(aligned, obs.depth, ~obs.supported)
                    small = cv2.resize(rgb, GRID, interpolation=cv2.INTER_AREA)
                    points = surface(cam, small, aligned, ~obs.supported, 20 + i)
                    layer = points.take(select_safe(points, guards))
                    save_world(layer_file, layer, SKY)
                    np.savez_compressed(
                        data,
                        aligned=aligned,
                        raw=raw,
                        K=cam.intrinsic,
                        W2C=cam.world_to_camera,
                    )
                    row = dict(
                        id=name,
                        pose=pose,
                        seed=seed,
                        edit_pixels=int((~guide.supported).sum()),
                        fallback_pixels=int(fallback.sum()),
                        network_hw=hw,
                        fit=fit,
                        candidates=len(points),
                        added=len(layer),
                        sha256=[checksum(f) for f in (img, data, layer_file)],
                        **counts,
                    )
                    write_record(report, row)
                cloud = cloud.append(layer)
                info.append(row)
                refs.append((pose, (cam, rgb, aligned)))
                print(name, "edit", row["edit_pixels"], "fused", len(layer), flush=True)
        del pipe, da, embeddings
        gc.collect()
        torch.cuda.empty_cache()
    write_record(
        out / "build.json",
        {
            "sources": info,
            "memory": meter.report(),
            "parent_count": len(parent),
            "count": len(cloud),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "output", "model", "depth"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--edge-aware", action="store_true", help="Snap silhouette depths, no foreground colour in fills")
    parser.add_argument("--poisson", action="store_true", help="Poisson-blend station fills (default: 30 px ramp)")
    parser.add_argument("--panorama", action="store_true", help="Sample every station's plate from one shared panorama")
    parser.add_argument("--depth-poisson", action="store_true", help="Seat new depth on the existing surface at the hole boundary")
    args = parser.parse_args()
    meadow_world.EDGE_AWARE = args.edge_aware
    POISSON = args.poisson
    DEPTH_POISSON = args.depth_poisson
    PANORAMA = args.panorama
    build(args)

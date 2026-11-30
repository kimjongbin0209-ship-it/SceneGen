"""Build the grazing meadow from registered SDXL RGB-D views and render a short CUDA camera walk."""

import argparse
import fcntl
import gc
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from . import meadow_sdxl as sdxl
from .cuda import MemoryBudget, Renderer
from .geometry import initialize
from .harbor_kcloud_placement import optimize, screen, transport
from .harbor_pose_sampling import BUDGET_BYTES, checksum, sample_pose, write_record
from .keyframe_mask import optical_center
from .lucid_da2 import MetricDepth
from .lucid_station_world import fit_depth
from .lucid_world import empty, protect
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY, guide_image
from .town_viewer import encode_world, write_viewer

GRID = (1152, 648)
FRAME = (960, 540)
# World X is forward and Z is lateral. All optical centers are at the original eye height.
KEYFRAMES = [
    ("Front", (0.0, 0.0, 0.0)),
    ("Left", (0.04, -0.60, 3.0)),
    ("Right", (0.04, 0.60, -3.0)),
    ("Near", (0.38, 0.04, -0.3)),
]
STRENGTH = 0.78
STRIDE = 2
# Opt-in (--edge-aware): snap silhouette depths and keep foreground colour out of hole fills.
EDGE_AWARE = False
EDGE_WINDOW = 5
EDGE_JUMP = 0.10
FOREGROUND_RATIO = 0.8
FOREGROUND_WINDOW = 41
# Opt-in (--shared-background): one animal-free RGB-D panorama is lifted right after the anchor and
# every later stage only fills what it leaves missing (reconstruction/meadow_background.py).
SHARED_BACKGROUND = False
SHARED_SEED = 0


def snap_edges(depth, window=EDGE_WINDOW, jump=EDGE_JUMP):
    """Move depths on a discontinuity to the nearer local extreme so no splat floats between layers."""
    finite = np.isfinite(depth) & (depth > 0)
    kernel = np.ones((window, window), np.uint8)
    lo = cv2.erode(np.where(finite, depth, np.inf).astype("f4"), kernel)
    hi = cv2.dilate(np.where(finite, depth, 0).astype("f4"), kernel)
    edge = finite & np.isfinite(lo) & (hi - lo > jump * lo)
    snapped = np.where(np.abs(depth - lo) <= np.abs(hi - depth), lo, hi)
    return np.where(edge, snapped, depth), edge


def foreground(depth, near, ratio=FOREGROUND_RATIO, window=FOREGROUND_WINDOW):
    """Supported pixels clearly in front of their surroundings next to a hole (an animal's outline)."""
    d = np.nan_to_num(depth, nan=0.0, posinf=0.0).astype("f4")
    kernel = np.ones((window, window), np.uint8)
    return (d > 0) & (d < ratio * cv2.dilate(d, kernel)) & (cv2.dilate(near.astype("u1"), kernel) > 0)


def background_sources(guide, depth):
    """The guide with foreground pixels removed as colour sources for extension into the hole."""
    from types import SimpleNamespace

    edit = ~guide.supported
    size = edit.shape[::-1]
    small = cv2.resize(edit.astype("u1"), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    fg = cv2.resize(foreground(depth, small).astype("u1"), size, interpolation=cv2.INTER_NEAREST) > 0
    return SimpleNamespace(rgb=guide.rgb, supported=guide.supported & ~fg), fg


def surface(cam, rgb, depth, valid, source):
    """Set splat footprints from local depth derivatives in the two image directions."""
    if EDGE_AWARE:
        depth, _ = snap_edges(depth)
    select = valid & np.isfinite(depth) & (depth > 0.15) & (depth < 160)
    y, x = np.nonzero(select[1::STRIDE, 1::STRIDE])
    if not len(x):
        return empty()
    y = y * STRIDE + 1
    x = x * STRIDE + 1
    layer = initialize(
        cam, rgb, np.where(select, depth, np.nan), STRIDE, source, max_depth_m=160
    )
    rays = cam.rays()[y, x]
    z = depth[y, x]
    sigma = 0.66 * STRIDE
    right, down = cam.world_to_camera[:2, :3]
    cov = np.zeros_like(layer.covars)
    # At a silhouette, avoid connecting foreground and background with a stretched splat.
    for dx, dy, axis, f in (
        (1, 0, right, cam.intrinsic[0, 0]),
        (0, 1, down, cam.intrinsic[1, 1]),
    ):
        lo = depth[
            np.clip(y - dy, 0, cam.height - 1), np.clip(x - dx, 0, cam.width - 1)
        ]
        hi = depth[
            np.clip(y + dy, 0, cam.height - 1), np.clip(x + dx, 0, cam.width - 1)
        ]
        dz = np.where(
            np.isfinite(hi + lo) & (abs(hi - lo) < 0.05 * z), (hi - lo) * 0.5, 0
        )
        dz = dz.clip(-5 * z / f, 5 * z / f)
        tangent = sigma * ((z / f)[:, None] * axis + dz[:, None] * rays)
        cov += (tangent[:, :, None] * tangent[:, None, :]).astype("f4")
    thickness = (0.13 * STRIDE * z / cam.focal) ** 2
    cov += thickness[:, None, None] * np.eye(3, dtype="f4")
    layer.covars = cov
    layer.opacity[:] = 0.94
    return layer


def complete(pipe, emb, guide, seed, depth=None):
    mask = ~guide.supported
    if not mask.any():
        return guide.rgb.copy(), 0
    source = guide if depth is None else background_sources(guide, depth)[0]
    extended = guide_image(source, mask)
    pil, calls = sample_pose(
        pipe,
        emb,
        sdxl.PROMPT,
        seed,
        sdxl.bands(),
        sdxl.WORDS,
        sdxl.CFG,
        inpaint={
            "image": Image.fromarray(extended),
            "mask_image": Image.fromarray(mask.astype("u1") * 255),
            "strength": STRENGTH,
        },
    )
    # A short ramp inside the edit region keeps the measured RGB side intact.
    weight = np.clip(
        cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 5) / 6, 0, 1
    )[..., None]
    rgb = np.rint(weight * np.asarray(pil) + (1 - weight) * extended).astype("u1")
    rgb[~mask] = guide.rgb[~mask]
    return rgb, calls


def route():
    # One continuous loop, smooth turns and four exact stops. Include intermediate poses for evaluation.
    ordered = [KEYFRAMES[i][1] for i in (0, 1, 3, 2, 0)]
    path = []
    for i, (a, b) in enumerate(itertools.pairwise(ordered)):
        for j in range(18):
            t = j / 18
            s = t * t * (3 - 2 * t)
            pose = np.array(a) * (1 - s) + np.array(b) * s
            path.append([(18 * i + j) / 12, *pose.tolist()])
    return path + [[6.0, *ordered[-1]]]


def publish(out, stats, cloud, renderer, meter):
    save_world(out / "world.npz", cloud, SKY)
    saved, _ = load_world(out / "world.npz")
    path = route()
    cam = camera_at(*KEYFRAMES[0][1], size=FRAME)
    held = []
    frames = []
    sheet = []
    for i, (_, x, z, yaw) in enumerate(path):
        frame = screen(renderer, saved, camera_at(x, z, yaw, size=FRAME))
        frames.append(Image.fromarray(frame.rgb))
        held.append(int(frame.supported.sum()))
        if i in (0, 9, 18, 27, 36, 45, 54, 63):
            sheet.append(frames[-1].resize((384, 216), Image.Resampling.LANCZOS))
        if i in (0, 9, 18, 36, 54):
            frames[-1].save(out / f"render-{i:02}.png")
    frames[0].save(
        out / "walk.webp",
        save_all=True,
        append_images=frames[1:],
        duration=83,
        loop=0,
        lossless=False,
        quality=90,
        method=3,
    )
    with Image.open(out / "walk.webp") as clip:
        if clip.n_frames != len(path):
            raise ValueError("Walk frame count mismatch")
    contact = Image.new("RGB", (384 * 2, 216 * 4))
    for i, pic in enumerate(sheet):
        contact.paste(pic, ((i % 2) * 384, (i // 2) * 216))
    contact.save(out / "route-check.jpg", quality=92)
    payload = {
        "title": "풀을 뜯는 소 두 마리",
        "initialScene": "meadow",
        "scenes": {"meadow": encode_world(out / "world.npz")},
        "sceneLabels": {"meadow": "목초지"},
        "stations": [[n, list(p)] for n, p in KEYFRAMES],
        "stationLinks": True,
        "initialStation": "Front",
        "path": path,
        "inspection_seconds": [0, 1.5, 3, 4.5],
        "inspectionLabels": ["정면", "왼쪽", "가까이", "오른쪽"],
        "size": list(FRAME),
        "focal": cam.focal,
        "center": cam.intrinsic[:2, 2].tolist(),
        "eyeY": float(optical_center(cam)[1]),
        "ground_bounds_m": [-1, -1.5, 1.5, 1.5],
        "sidewalks_m": [[-0.12, -0.64, 0.42, 0.64]],
        "walkSpeed": 0.36,
        "buildings": [],
        "mapTriangles": [],
        "mapFar": 160,
        "farPlane": 160,
        "background": list(SKY),
    }
    write_viewer(payload, out / "viewer.html")
    mid = camera_at(*path[9][1:], size=FRAME)
    replay = screen(renderer, saved, mid).rgb
    diff = np.abs(replay.astype(int) - np.asarray(Image.open(out / "render-09.png")))
    result = {
        "gaussians": len(saved),
        "sources": stats,
        "world_sha256": checksum(out / "world.npz"),
        "renderer": "gsplat CUDA RGB+ED",
        "path_t_x_z_yaw": path,
        "frame_size": list(FRAME),
        "frame_count": len(path),
        "alpha_threshold": 0.8,
        "supported_pixels": held,
        "pixels_per_frame": FRAME[0] * FRAME[1],
        "rerender_changed_pixels": int((diff.max(axis=2) > 0).sum()),
        "walk_sha256": checksum(out / "walk.webp"),
        "gsplat": version("gsplat"),
    }
    write_record(out / "world.json", result)


def build(args):
    out = args.output
    anchor = args.anchors / f"{args.seed}.png"
    record = json.loads(anchor.with_suffix(".json").read_text())
    setup = json.loads((args.anchors / "sampling.json").read_text())
    if (
        record["sha256"] != checksum(anchor)
        or setup["prompt"] != sdxl.PROMPT
        or setup["settings"] != sdxl.CFG
    ):
        raise ValueError("SDXL anchor does not match meadow generation settings")
    if any(
        checksum(args.model / file) != sig for file, sig in setup["model_files"].items()
    ):
        raise ValueError("Different SDXL weights")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("One CUDA device required")
    meter = MemoryBudget(BUDGET_BYTES)
    stamp = {
        "anchor_sha256": record["sha256"],
        "seed": args.seed,
        **({"edge_aware": {"window": EDGE_WINDOW, "jump": EDGE_JUMP, "foreground_ratio": FOREGROUND_RATIO,
                           "foreground_window": FOREGROUND_WINDOW}} if EDGE_AWARE else {}),
        "poses": KEYFRAMES,
        "grid": GRID,
        "native": sdxl.SIZE,
        "method_sha256": checksum(Path(__file__)),
        "sdxl_code": checksum(Path(sdxl.__file__)),
        "sampling_manifest": checksum(args.anchors / "sampling.json"),
        "depth_weights": checksum(args.depth / "model.safetensors"),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "diffusers": version("diffusers"),
        "strength": STRENGTH,
        "stride": STRIDE,
        **({"shared_background": "meadow_background", "shared_background_version": SHARED_BACKGROUND,
              "shared_seed_offset": SHARED_SEED}
           if SHARED_BACKGROUND else {}),
    }
    manifest = out / "generation.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(
        json.dumps(stamp)
    ):
        raise ValueError("Incompatible output world")
    write_record(manifest, stamp)
    torch.manual_seed(args.seed)
    renderer = Renderer(160)
    cloud = empty()
    cams = []
    src = []
    zs = []
    rgbs = []
    stats = []
    with meter:
        try:
            with meter.measure("load"):
                depth_model = MetricDepth("Outdoor", "cuda", args.depth)
                pipe, emb = sdxl.pipeline(args.model, inpaint=True)
            for i, (name, pose) in enumerate(KEYFRAMES):
                cam = camera_at(*pose, size=GRID)
                filename = out / (name + ".png")
                with meter.measure("reference_" + name):
                    if i:
                        guide, counts = transport(renderer, cloud, cam, src)
                        if SHARED_BACKGROUND:
                            # The background layer is surface no keyframe saw natively; take its
                            # render where it is opaque so SDXL paints only what is still missing.
                            seen = screen(renderer, cloud, cam)
                            stable = cv2.resize(seen.alpha, sdxl.SIZE) >= 0.97
                            fallback = stable & ~guide.supported
                            guide.rgb[fallback] = cv2.resize(seen.rgb, sdxl.SIZE)[fallback]
                            guide.supported[fallback] = True
                        depth = screen(renderer, cloud, cam).depth if EDGE_AWARE else None
                        rgb, calls = complete(pipe, emb, guide, args.seed + 100 * i, depth)
                        original = int(guide.supported.sum())
                        if np.any(rgb[guide.supported] != guide.rgb[guide.supported]):
                            raise ValueError("Changed observed pixels")
                        Image.fromarray((~guide.supported).astype("u1") * 255).save(
                            out / (name + "-edit.png")
                        )
                    else:
                        rgb = np.asarray(Image.open(anchor).convert("RGB"))
                        counts = {"pan": 0, "translated_only": 0}
                        original = 0
                        calls = record["attention_calls"]
                    Image.fromarray(rgb).save(filename)
                with meter.measure("depth_" + name):
                    raw, hw = depth_model.estimate(rgb)
                    raw = cv2.resize(raw, GRID, interpolation=cv2.INTER_AREA)
                    if i:
                        obs = screen(renderer, cloud, cam)
                        overlap = obs.supported & (
                            cv2.resize(
                                guide.supported.astype("f4"),
                                GRID,
                                interpolation=cv2.INTER_AREA,
                            )
                            > 0.99
                        )
                        z, fit = fit_depth(raw, obs.depth, overlap)
                        missing = ~obs.supported
                    else:
                        z = raw.copy()
                        fit = {"method": "native metric"}
                        missing = np.ones(raw.shape, bool)
                with meter.measure("fuse_" + name):
                    small = cv2.resize(rgb, GRID, interpolation=cv2.INTER_AREA)
                    layer = surface(cam, small, z, missing, i)
                    accepted = protect(layer, list(zip(cams, zs, strict=True)))
                    cloud = cloud.append(accepted)
                    stats.append(
                        dict(
                            id=name,
                            seed=args.seed + 100 * i,
                            pose=pose,
                            sha256=checksum(filename),
                            known_native_px=original,
                            attention_calls=calls,
                            network_hw=hw,
                            fit=fit,
                            candidates=len(layer),
                            added=len(accepted),
                            **counts,
                        )
                    )
                    np.savez_compressed(
                        out / (name + "-rgbd.npz"),
                        raw=raw,
                        aligned=z,
                        K=cam.intrinsic,
                        W2C=cam.world_to_camera,
                        source=stats[-1]["sha256"],
                    )
                    cams.append(cam)
                    zs.append(z)
                    src.append((cam, rgb, z))
                    rgbs.append(small)
                    print(name, original, len(accepted), flush=True)
                if i == 0 and SHARED_BACKGROUND:
                    from . import meadow_background

                    with meter.measure("shared_background"):
                        cloud, _, rgbs[0] = meadow_background.build(pipe, depth_model, renderer, cloud, rgb, z,
                                                                    out / "background", args.seed + args.shared_seed, surface)
            del pipe, emb, depth_model
            gc.collect()
            torch.cuda.empty_cache()
            with meter.measure("fixed_xyz_optimization"):
                size = (768, 432)
                loss = optimize(
                    cloud,
                    renderer,
                    [c.resized(*size) for c in cams],
                    [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in rgbs],
                    iterations=32,
                )
                if not np.isfinite(loss):
                    raise ValueError("Invalid Gaussian optimization")
            with meter.measure("walk"):
                publish(out, stats, cloud, renderer, meter)
        finally:
            write_record(out / "memory.json", meter.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "depth", "anchors", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--edge-aware", action="store_true", help="Snap silhouette depths, no foreground colour in fills")
    parser.add_argument("--shared-background", nargs="?", type=int, const=1, default=0,
                        help="Lift one animal-free RGB-D panorama after the anchor; later stages fill only the rest"
                             " (2..7: the later versions in meadow_background)")
    parser.add_argument("--shared-seed", type=int, default=0,
                        help="Offset added to --seed for the shared background's SDXL calls only (seed spread)")
    args = parser.parse_args()
    EDGE_AWARE = args.edge_aware
    SHARED_BACKGROUND = args.shared_background
    SHARED_SEED = args.shared_seed
    if SHARED_BACKGROUND:
        from . import meadow_background

        meadow_background.configure(SHARED_BACKGROUND)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)

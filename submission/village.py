"""Generate a stylized village and test visibility-selected repairs of its Gaussian scene."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from subprocess import run

import cv2
import numpy as np
from PIL import Image
import torch

from pose_selection.maps import CELL_METERS
from reconstruction import gaussian_cpu
from reconstruction.geometry import initialize, pixels_at
from reconstruction.harbor_pose_sampling import checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.lucid_station_world import fit_depth
from reconstruction.town import save_world
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import SKY
from reconstruction.town_viewer import encode_world, write_viewer


ALPHA = 0.8
CHECK_SIZE = (512, 288)
CANDIDATES = {
    "left-near": (0.14, -0.20, -7.0),
    "left-wide": (0.22, -0.40, -12.0),
    "right-near": (0.14, 0.20, 7.0),
    "right-wide": (0.22, 0.40, 12.0),
}


def load_pipeline(model, device):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model, variant="fp16", torch_dtype=torch.float16, local_files_only=True, add_watermarker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True,
    )
    pipe.to(device)
    return pipe


def sample(pipe, cfg, seed, *, repair=None, strength=0.74):
    width, height = cfg["size_px"]
    repair_args = {}
    if repair is not None:
        guide, edit = repair
        repair_args = {"image": Image.fromarray(guide), "mask_image": Image.fromarray(edit.astype("u1") * 255),
                       "strength": strength}
    first, second = ("prompt", "prompt_2") if repair is None else ("repair_prompt", "repair_prompt_2")
    prompts = {"prompt": cfg[first], "prompt_2": cfg[second], "negative_prompt": cfg["negative_prompt"],
               "negative_prompt_2": cfg["negative_prompt_2"]}
    for key, tokenizer in (("prompt", pipe.tokenizer), ("prompt_2", pipe.tokenizer_2),
                           ("negative_prompt", pipe.tokenizer), ("negative_prompt_2", pipe.tokenizer_2)):
        tokens = len(tokenizer(prompts[key]).input_ids)
        if tokens > tokenizer.model_max_length:
            raise ValueError(f"{key} has {tokens} tokens, limit {tokenizer.model_max_length}")
    with torch.inference_mode():
        image = pipe(**prompts, **repair_args, width=width, height=height, original_size=(height, width),
                     target_size=(height, width), num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                     generator=torch.Generator("cpu").manual_seed(seed)).images[0]
    rgb = np.array(image)
    if rgb.std(axis=(0, 1)).max() < 5:
        raise ValueError("Invalid flat RGB proposal")
    if repair is not None:
        rgb[~edit] = guide[~edit]
    return rgb


def render(cloud, pose, size):
    return gaussian_cpu.render(cloud, camera_at(*pose, size=size), far=120.0)


def select_views(cloud, side, size):
    candidates = {name: pose for name, pose in CANDIDATES.items() if name.startswith(side)}
    gaps = {name: float((render(cloud, pose, size).alpha < ALPHA).mean()) for name, pose in candidates.items()}
    viable = sorted((name for name in candidates if gaps[name] <= 0.35), key=gaps.get, reverse=True)
    return viable or [min(gaps, key=gaps.get)], gaps


def guard(cloud, incoming, protected, *, trim=False):
    cameras = [camera_at(*pose, size=CHECK_SIZE) for pose in protected]
    references = [gaussian_cpu.render(cloud, camera, far=120.0) for camera in cameras]
    keep = np.ones(len(incoming), dtype=bool)
    for camera, prior in zip(cameras, references, strict=True):
        uv, z = camera.project(incoming.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        known = prior.alpha[y, x] >= ALPHA
        keep &= ~(inside & (z > 0) & known & (z < prior.depth[y, x] - np.maximum(.05, .025 * prior.depth[y, x])))

    points = incoming.take(keep)
    checks = []
    trim_passes = []
    for step in range(3 if trim else 1):
        trial = cloud.append(points)
        checks.clear()
        bad_gaussians = np.zeros(len(points), dtype=bool)
        for camera, prior in zip(cameras, references, strict=True):
            result = gaussian_cpu.render(trial, camera, far=120.0)
            supported = prior.alpha >= ALPHA
            depth_delta = prior.depth - result.depth
            drift = np.abs(prior.rgb.astype("i2") - result.rgb).mean(axis=-1)
            changed = (supported & (depth_delta > np.maximum(.05, .025 * prior.depth))) | ((prior.alpha > .97) & (drift > 8))
            lost = supported & (result.alpha < ALPHA)
            fraction = float(changed.sum() / max(supported.sum(), 1))
            checks.append({"protected_pixels": int(supported.sum()), "changed_pixels": int(changed.sum()),
                           "lost_pixels": int(lost.sum()), "drift_fraction": fraction})
            if trim and step < 2 and (fraction > .005 or lost.any()):
                pixels, ids, _, _ = gaussian_cpu.fragments(points, camera, far=120.0)
                bad_gaussians[ids[(changed | lost).ravel()[pixels]]] = True
        if not bad_gaussians.any():
            break
        trim_passes.append(int(bad_gaussians.sum()))
        points = points.take(~bad_gaussians)
    return trial, int((~keep).sum()), trim_passes, checks


def repair_view(cloud, painter, depth_model, cfg, name, seed, protected, out, *, trim=False):
    size = tuple(cfg["size_px"])
    pose = CANDIDATES[name]
    camera = camera_at(*pose, size=size)
    guide = render(cloud, pose, size)
    gaps = guide.alpha < ALPHA
    edit = cv2.dilate(gaps.astype("u1"), np.ones((9, 9), np.uint8)).astype(bool)
    rgb = sample(painter, cfg, seed, repair=(guide.rgb, edit))
    raw, _ = depth_model.estimate(rgb)
    aligned, calibration = fit_depth(raw, guide.depth, (guide.alpha >= ALPHA) & ~edit)
    Image.fromarray(guide.rgb).save(out / f"{name}-guide.png")
    Image.fromarray(gaps.astype("u1") * 255).save(out / f"{name}-mask.png")
    Image.fromarray(rgb).save(out / f"{name}-proposal.png")
    row = {"name": name, "pose": pose, "seed": seed, "calibration": calibration,
           "gap_fraction": float(gaps.mean()), "added": 0}
    if calibration.get("selected_audit", 1) > .12 or not np.any(gaps & np.isfinite(aligned)):
        return cloud, row | {"status": "depth held"}

    # Estimate normals from the complete RGB-D image, then select centers in gaps.
    source = 2 ** len(protected)
    points = initialize(camera, rgb, aligned, 4, source, max_depth_m=100.0)
    yy, xx = np.indices(gaps.shape)
    sampled = np.isfinite(aligned) & (aligned > .03) & (aligned < 100) & (yy % 4 == 2) & (xx % 4 == 2)
    trial, removed, trimmed, checks = guard(cloud, points.take(gaps[sampled]), protected, trim=trim)
    baseline, candidate = (render(world, pose, CHECK_SIZE) for world in (cloud, trial))
    gain = float((candidate.alpha >= ALPHA).mean() - (baseline.alpha >= ALPHA).mean())
    row.update(center_rejections=removed, footprint_trim_passes=trimmed, protected_checks=checks, repair_gain=gain)
    if gain <= 0 or any(check["lost_pixels"] or check["drift_fraction"] > .005 for check in checks):
        return cloud, row | {"status": "visibility held"}
    return trial, row | {"status": "accepted", "added": len(trial) - len(cloud)}


def record_tour(anchor, world, out):
    poses, frames = [], []
    root = out / "frames"
    root.mkdir(exist_ok=True)
    for index, t in enumerate(np.arange(72) / 12):
        angle = t * (2 * np.pi / 6)
        pose = (0.14 * (1 - np.cos(angle)), 0.34 * np.sin(angle), 10 * np.sin(angle))
        before, after = (render(scene, pose, CHECK_SIZE) for scene in (anchor, world))
        row = [float(t), *map(float, pose)]
        poses.append(row)
        frames.append({"index": index, "before_alpha80": float((before.alpha >= ALPHA).mean()),
                       "after_alpha80": float((after.alpha >= ALPHA).mean())})
        Image.fromarray(after.rgb).save(root / f"{index:03d}.png")
        if index % 18 == 0:
            print(f"Rendered tour frame {index}/72", flush=True)
        if index in (0, 18, 54):
            name = {0: "center", 18: "right", 54: "left"}[index]
            Image.fromarray(before.rgb).save(out / f"{name}-before.png")
            Image.fromarray(after.rgb).save(out / f"{name}-after.png")
    run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-framerate", "12", "-i", str(root / "%03d.png"),
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(out / "village-tour.mp4")], check=True)
    return poses, frames



def export_viewer(checkpoint, cfg, poses, output):
    center = (0., 0., 0.)
    focal = camera_at(*center, size=CHECK_SIZE).focal
    write_viewer({
        "title": cfg["title"], "initialScene": "village", "initialStation": "Anchor",
        "scenes": {"village": encode_world(checkpoint)}, "sceneLabels": {"village": "Village"},
        "stations": [("Anchor", center), *CANDIDATES.items()], "path": poses, "stationLinks": True,
        "inspection_seconds": [0, 1.5, 4.5], "inspectionLabels": ["Anchor", "Right", "Left"],
        "size": CHECK_SIZE, "focal": focal, "center": [(CHECK_SIZE[0] - 1) / 2, (CHECK_SIZE[1] - 1) / 2],
        "eyeY": float(camera_at(*center).pose.center[1] * CELL_METERS), "ground_bounds_m": [-1, -1.2, 1.5, 1.2], "sidewalks_m": [[-1, -1.2, 1.5, 1.2]],
        "buildings": [], "mapTriangles": [], "mapFar": 120, "farPlane": 120, "background": list(SKY),
        "walkSpeed": .45,
    }, output / "viewer.html")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sdxl", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranking", choices=("coarse", "coarse-trim", "native"), default="native")
    parser.add_argument("--resume", action="store_true", help="Reuse the validated anchor from this run")
    args = parser.parse_args()

    cfg = json.loads(args.input.read_text())
    args.output.mkdir(parents=True, exist_ok=args.resume)
    anchor_path = args.output / "anchor.png"
    anchor_record = args.output / "anchor.json"
    provenance = {"input_sha256": checksum(args.input), "seed": cfg["seed"], "device": args.device}
    size = tuple(cfg["size_px"])
    center = (0., 0., 0.)
    torch.set_num_threads(6)
    print("Loading official SDXL Base", flush=True)
    pipe = load_pipeline(args.sdxl, args.device)
    if args.resume:
        expected = provenance | {"sha256": checksum(anchor_path)}
        if json.loads(anchor_record.read_text()) != expected:
            raise ValueError("Saved anchor differs from the run inputs.")
        with Image.open(anchor_path) as source:
            rgb = np.asarray(source.convert("RGB"))
        print(f"Resuming saved anchor with seed {cfg['seed']}", flush=True)
    else:
        print(f"Generating anchor with seed {cfg['seed']}", flush=True)
        rgb = sample(pipe, cfg, cfg["seed"])
        Image.fromarray(rgb).save(anchor_path)
        write_record(anchor_record, provenance | {"sha256": checksum(anchor_path)})
    print("Estimating anchor depth", flush=True)
    depth_model = MetricDepth("Outdoor", "cpu", args.depth, size="Small")
    depth, network = depth_model.estimate(rgb)
    np.savez_compressed(args.output / "depth.npz", raw=depth)
    anchor = initialize(camera_at(*center, size=size), rgb, depth, 4, 1, max_depth_m=100)
    save_world(args.output / "anchor-world.npz", anchor, SKY)

    from diffusers import StableDiffusionXLInpaintPipeline

    painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
    if painter.unet.config.in_channels != 4:
        raise ValueError("Expected native four-channel SDXL Base")
    world, protected, records = anchor, [center], []
    for index, side in enumerate(("left", "right")):
        coarse = args.ranking.startswith("coarse")
        views, ranking = select_views(world, side, CHECK_SIZE if coarse else size)
        for attempt, name in enumerate(views[:1] if coarse else views):
            seed = cfg["seed"] + 1000 + (index if coarse else 2 * index + attempt)
            print(f"Repairing {name} with seed {seed}", flush=True)
            world, record = repair_view(world, painter, depth_model, cfg, name, seed, protected, args.output, trim=args.ranking != "coarse")
            records.append(record | {"candidate_gap_fractions": ranking})
            print(records[-1], flush=True)
            if record["status"] == "accepted":
                protected.append(CANDIDATES[name])
                break

    depth_info = depth_model.info
    del painter, pipe, depth_model
    checkpoint = args.output / "world.npz"
    save_world(checkpoint, world, SKY)
    poses, frames = record_tour(anchor, world, args.output)
    export_viewer(checkpoint, cfg, poses, args.output)

    report = {
        "device": args.device, "torch": str(torch.__version__), "diffusers": version("diffusers"),
        "transformers": version("transformers"), "renderer": "project CPU Gaussian renderer",
        "size_px": size, "render_size_px": CHECK_SIZE, "alpha_threshold": ALPHA,
        "input_sha256": provenance["input_sha256"], "world_sha256": checksum(checkpoint),
        "depth_model": depth_info, "ranking": args.ranking,
        "anchor_sha256": checksum(args.output / "anchor.png"), "seed": cfg["seed"], "depth_network_hw": network,
        "before_gaussians": len(anchor), "after_gaussians": len(world), "repairs": records, "fps": 12,
        "before_mean": float(np.mean([row["before_alpha80"] for row in frames])),
        "after_mean": float(np.mean([row["after_alpha80"] for row in frames])),
        "frames": frames,
    }
    write_record(args.output / "report.json", report)
    print(f"Village tour support: {report['before_mean']:.2%} to {report['after_mean']:.2%}", flush=True)


if __name__ == "__main__":
    main()

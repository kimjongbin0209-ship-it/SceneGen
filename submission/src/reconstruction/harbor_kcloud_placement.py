"""Generate placement-conditioned, overlapping native keyframes and a CUDA Gaussian world."""

import argparse
import fcntl
import gc
import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .cuda import MemoryBudget, Renderer, to_gpu
from .geometry import interior
from .harbor_map_patrol import camera
from .harbor_native_world import native_sky
from .harbor_pose_sampling import (
    BUDGET_BYTES,
    EMB_KEYS,
    checksum,
    sample_pose,
    write_record,
)
from .keyframe_mask import optical_center
from .lora import activate_adapter
from .lucid_da2 import MetricDepth
from .lucid_map_first import rotate
from .lucid_station_world import fit_depth
from .lucid_world import empty, new_layer, protect
from .town import save_world
from .town_memory import SKY, Projection, guide_image
from .town_viewer import encode_world, write_viewer

IDS = ("D001-01", "D001-02", "D083-05", "D083-06")


def read(path):
    return json.loads(path.read_text())


def screen(renderer, cloud, cam):
    rgba, alpha, _ = renderer.rasterize(cloud, cam)
    z = rgba[..., 3]
    known = (alpha >= 0.8) & (z > 0.1) & np.isfinite(z)
    rgb = (rgba[..., :3] + (1 - alpha[..., None]) * np.array(SKY) / 255) * 255
    return Projection(
        np.rint(rgb).clip(0, 255).astype("u1"), np.where(known, z, np.nan), alpha, known
    )


def transport(renderer, cloud, cam, prior):
    """Texture a translated render from actual keyframes passing a source z-test."""
    obs = screen(renderer, cloud, cam)
    native = cam.resized(1536, 864)
    z = np.nan_to_num(obs.depth)
    xyz = optical_center(cam) + z[..., None] * cam.rays()
    best = np.full(z.shape, np.inf)
    result = np.zeros((864, 1536, 3), "u1")
    known = np.zeros(result.shape[:2], bool)
    for old, rgb, depth in prior:
        if np.allclose(optical_center(old), optical_center(cam)):
            continue
        uv, expected = old.project(xyz.reshape(-1, 3))
        uv = (
            np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)
            .reshape(*z.shape, 2)
            .astype("f4")
        )
        expected = expected.reshape(z.shape)
        measured = cv2.remap(
            depth,
            uv,
            None,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=np.nan,
        )
        err = abs(measured - expected) / np.maximum(expected, 0.1)
        valid = (
            obs.supported
            & interior(obs.depth)
            & (expected > 0.1)
            & (err < 0.08)
            & (err < best)
        )
        best[valid] = err[valid]
        # All four bilinear contributors must be on a supported surface.
        valid_native = cv2.resize(valid.astype("f4"), (1536, 864)) > 0.999
        ratio = np.array([1536 / old.width, 864 / old.height], dtype="f4")
        coords = (cv2.resize(uv, (1536, 864)) + 0.5) * ratio - 0.5
        pix = cv2.remap(rgb, coords, None, cv2.INTER_LINEAR)
        result[valid_native] = pix[valid_native]
        known |= valid_native
    same = [
        (c.resized(1536, 864), im)
        for c, im, _ in prior
        if np.allclose(optical_center(c), optical_center(cam))
    ]
    pan = rotate(same, native)
    result[pan.supported] = pan.rgb[pan.supported]
    known |= pan.supported
    stats = {
        "pan": int(pan.supported.sum()),
        "translated_only": int((known & ~pan.supported).sum()),
    }
    return Projection(
        result, np.zeros_like(known, "f4"), known.astype("f4"), known
    ), stats


def paint(args, cfg, cond, row, prior):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLInpaintPipeline

    fname = args.inputs / "regions" / (row["id"] + ".npz")
    if checksum(fname) != cond["sha256"]:
        raise ValueError("Regional input mismatch")
    with np.load(fname) as f:
        bands = {k: f[k] for k in f.files}
    if any(not np.all(v == v[:1]) for v in bands.values()):
        raise ValueError("Only full-height horizontal sectors are permitted")
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(args.model),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, args.adapter)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
    pipe.enable_vae_tiling()
    pipe.vae.tile_sample_min_size = 384
    pipe.vae.tile_latent_min_size = 384 // pipe.vae_scale_factor
    pipe.enable_sequential_cpu_offload(device="cuda")
    pipe.set_progress_bar_config(disable=True)
    with torch.inference_mode():
        forms = pipe.encode_prompt(
            prompt=row["prompt"], negative_prompt=cfg["negative"], device="cuda"
        )
        mask = ~prior.supported
        image, calls = sample_pose(
            pipe,
            dict(zip(EMB_KEYS, forms, strict=True)),
            row["prompt"],
            row["seed"],
            bands,
            cond["words"],
            cfg,
            inpaint={
                "image": Image.fromarray(guide_image(prior, mask)),
                "mask_image": Image.fromarray(mask.astype("u1") * 255),
                "strength": 1.0,
            },
        )
    return np.where(mask[..., None], np.asarray(image), prior.rgb), calls


def extend(cloud, renderer, cams, zs, cam, rgb, raw, method):
    obs = screen(renderer, cloud, cam)
    sky = native_sky(rgb)
    raw = np.where(~sky & (raw > 0.15) & (raw < 160), raw, np.nan)
    if method == "fit":
        z, fit = fit_depth(raw, obs.depth, obs.supported)
    else:
        z, fit = raw, {"method": "raw"}
    layer = new_layer(cam, rgb, z, ~obs.supported, len(cams))
    guarded = protect(layer, list(zip(cams, zs, strict=True)))
    return (
        cloud.append(guarded),
        z,
        {"fit": fit, "candidates": len(layer), "added": len(guarded)},
    )


def optimize(
    cloud, renderer, cams, rgbs, *, iterations=32, depth_targets=None, learn_xyz=False
):
    """Fit bounded appearance on CUDA; depth and center updates are optional ablations."""
    base = to_gpu(cloud.rgb)
    params = torch.zeros_like(base, requires_grad=True)
    xyz, cov, opacity = map(to_gpu, (cloud.means, cloud.covars, cloud.opacity))
    offset = torch.zeros_like(xyz, requires_grad=learn_xyz) if learn_xyz else None
    opt = torch.optim.Adam([params, offset] if learn_xyz else [params], lr=0.012)
    for step in range(iterations):
        i = step % len(cams)
        colors = (base + 0.15 * params.tanh()).clamp(0, 1)
        image, a, _ = renderer.raster(
            xyz if offset is None else xyz + 0.12 * offset.tanh(),
            cov,
            opacity,
            colors,
            renderer.camera(cams[i]),
        )
        a = a.detach()
        valid = a[0, :, :, 0] > 0.8
        truth = to_gpu(rgbs[i]) / 255
        loss = (image[0, :, :, :3][valid] / a[0][valid] - truth[valid]).abs().mean()
        if depth_targets is not None:
            from .harbor_metric_depth import pearson_loss

            target = to_gpu(depth_targets[i])
            supported = valid & torch.isfinite(target) & (target > 0.15)
            target = torch.nan_to_num(target)
            pred = image[0, :, :, 3]
            if supported.any():
                metric = torch.nn.functional.smooth_l1_loss(
                    pred[supported], target[supported], beta=0.25
                )
                loss = (
                    loss
                    + 0.2 * metric
                    + 0.1 * pearson_loss(pred[None], target[None], supported[None])
                )
        opt.zero_grad()
        loss.backward()
        opt.step()
    if offset is not None:
        cloud.means = (xyz + 0.12 * offset.detach().tanh()).cpu().numpy()
    cloud.rgb = (base + 0.15 * params.detach().tanh()).clamp(0, 1).cpu().numpy()
    return float(loss.detach().cpu())


def publish(out, rows, cloud, renderer):
    save_world(out / "world.npz", cloud, SKY)
    poses = [r["pose"] for r in rows]
    path = [[i * 2.0, *p] for i, p in enumerate(poses)]
    cam = camera(poses[0]).resized(768, 432)
    bounds = np.array(poses)[:, :2]
    border = [
        float(bounds[:, 0].min() - 5),
        float(bounds[:, 1].min() - 5),
        float(bounds[:, 0].max() + 5),
        float(bounds[:, 1].max() + 5),
    ]
    label = "KCLOUD 항구 · 2개 위치, 4개 방향 뷰"
    write_viewer(
        {
            "title": label,
            "initialScene": "harbor",
            "scenes": {"harbor": encode_world(out / "world.npz")},
            "sceneLabels": {"harbor": label},
            "stations": [[r["id"], r["pose"]] for r in rows],
            "stationLinks": True,
            "initialStation": rows[0]["id"],
            "path": path,
            "inspection_seconds": [p[0] for p in path],
            "size": [cam.width, cam.height],
            "focal": cam.focal,
            "center": cam.intrinsic[:2, 2].tolist(),
            "eyeY": float(optical_center(cam)[1]),
            "ground_bounds_m": border,
            "sidewalks_m": [],
            "buildings": [],
            "mapTriangles": [],
            "mapFar": 200,
            "farPlane": 200,
            "background": list(SKY),
        },
        out / "viewer.html",
    )
    # New position lies halfway between the two stations; use shortest yaw interpolation.
    a, b = np.array(poses[0]), np.array(poses[2])
    mid = (a + b) / 2
    mid[2] = (a[2] + 0.5 * ((b[2] - a[2] + 180) % 360 - 180)) % 360
    ob = screen(renderer, cloud, camera(mid).resized(768, 432))
    Image.fromarray(ob.rgb).save(out / "novel.png")
    return {
        "pose": mid.tolist(),
        "size": [768, 432],
        "supported": int(ob.supported.sum()),
        "pixels": ob.supported.size,
    }


def run(args):
    cfg = read(args.inputs / "poses.json")
    cond = read(args.inputs / "conditions.json")
    sig = checksum(args.inputs / "poses.json")
    if (
        cfg.get("placement_condition") != "label-and-horizontal-sector-v1"
        or sig != cond["manifest_sha256"]
    ):
        raise ValueError("Invalid sector-only input")
    rows = [next(r for r in cfg["poses"] if r["id"] == k) for k in IDS]
    anchor = read(args.anchor / (IDS[0] + ".json"))
    if (
        any(anchor.get(k) != v for k, v in rows[0].items())
        or anchor["device"] != "cuda"
        or anchor["manifest_sha256"] != sig
        or checksum(args.anchor / (IDS[0] + ".png")) != anchor["sha256"]
    ):
        raise ValueError("Fresh CUDA anchor required")
    if checksum(args.adapter / "pytorch_lora_weights.safetensors") != cfg[
        "adapter_sha256"
    ] or any(checksum(args.model / k) != v for k, v in cond["base_files"].items()):
        raise ValueError("SDXL weights differ from manifest")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    renderer = Renderer(200)
    cloud = empty()
    prior = []
    cams = []
    zs = []
    small = []
    stats = []
    sources = []
    memory = MemoryBudget(BUDGET_BYTES)
    provenance = {
        "host": platform.node(),
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "gsplat": version("gsplat"),
        "diffusers": version("diffusers"),
        "transformers": version("transformers"),
        "manifest": sig,
        "conditions": checksum(args.inputs / "conditions.json"),
        "sdxl": cond["base_files"],
        "lora": cfg["adapter_sha256"],
        "method": checksum(Path(__file__)),
        "depth_weights": checksum(args.depth / "model.safetensors"),
        "size": [1536, 864],
        "render_engine": "gsplat CUDA RGB+ED",
    }
    write_record(out / "environment.json", provenance)
    with memory:
        try:
            for i, row in enumerate(rows):
                name = row["id"]
                dest = out / (name + ".png")
                meta = out / (name + ".json")
                cam = camera(row["pose"])
                with memory.measure("project_" + name):
                    guide, visibility = transport(renderer, cloud, cam, prior)
                signature = {
                    "manifest": sig,
                    "parents": list(sources),
                    "guide_rgb_sha256": sha256(guide.rgb.tobytes()).hexdigest(),
                    "guide_mask_sha256": sha256(guide.supported.tobytes()).hexdigest(),
                    "method": provenance["method"],
                    "depth": provenance["depth_weights"],
                    "condition": provenance["conditions"],
                }
                if meta.exists():
                    rec = read(meta)
                    if rec["input"] != signature or rec["sha256"] != checksum(dest):
                        raise ValueError("Cached view does not match " + name)
                    rgb = np.asarray(Image.open(dest).convert("RGB"))
                else:
                    with memory.measure("sample_" + name):
                        if i:
                            rgb, calls = paint(
                                args, cfg, cond["poses"][name], row, guide
                            )
                        else:
                            rgb = np.asarray(
                                Image.open(args.anchor / (name + ".png")).convert("RGB")
                            )
                            calls = anchor["active_attention_calls"]
                    Image.fromarray(rgb).save(dest)
                    Image.fromarray((~guide.supported).astype("u1") * 255).save(
                        out / (name + "-edit.png")
                    )
                    rec = dict(
                        **row,
                        input=signature,
                        sha256=checksum(dest),
                        calls=calls,
                        **visibility,
                        known=int(guide.supported.sum()),
                        preserved_edited=int(
                            np.any(rgb != guide.rgb, axis=2)[guide.supported].sum()
                        ),
                    )
                    write_record(meta, rec)
                gc.collect()
                torch.cuda.empty_cache()
                with memory.measure("depth_" + name):
                    model = MetricDepth("Outdoor", "cuda", args.depth)
                    raw, hw = model.estimate(rgb)
                    del model
                gc.collect()
                torch.cuda.empty_cache()
                size = (cam.width, cam.height)
                im = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                raw = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST_EXACT)
                with memory.measure("fusion_" + name):
                    cloud, z, info = extend(
                        cloud, renderer, cams, zs, cam, im, raw, "fit"
                    )
                np.savez_compressed(
                    out / (name + "-rgbd.npz"),
                    rgb=im,
                    raw=raw,
                    aligned=z,
                    K=cam.intrinsic,
                    W2C=cam.world_to_camera,
                    source=rec["sha256"],
                    network_hw=hw,
                )
                prior.append((cam, rgb, z))
                cams.append(cam)
                small.append(im)
                zs.append(z)
                sources.append(rec["sha256"])
                stats.append(dict(id=name, **info))
                print(name, stats[-1], flush=True)
            with memory.measure("optimize_fixed_xyz"):
                loss = optimize(cloud, renderer, cams, small)
            with memory.measure("render"):
                novel = publish(out, rows, cloud, renderer)
            write_record(
                out / "world.json",
                {
                    "rows": stats,
                    "gaussians": len(cloud),
                    "rgb_sha256": sources,
                    "xyz_fixed": True,
                    "optimization_steps": 32,
                    "loss": loss,
                    "novel": novel,
                    "world_sha256": checksum(out / "world.npz"),
                    "render_sha256": checksum(out / "novel.png"),
                },
            )
        finally:
            write_record(out / "memory.json", memory.report())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "anchor", "output", "model", "adapter", "depth"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)

"""Extend the saved S00/S01 harbor with frozen SDXL and multi-view fusion weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_fusion as bench
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .harbor_depth_feedback import composite_sky, previous_sky
from .harbor_disocclusion import sky_layer
from .harbor_third_view import OUT as PARENT
from .harbor_third_view import PLAN
from .hypersim_layered_views import fit_planes, make_view
from .hypersim_visibility import camera
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world
from .town_geometry import camera_at

DEST = bench.ROOT / "harbor-learned-preview"
SIZE = (512, 288)
PUBLIC = Path("/private/tmp/harbor-public-models")


def read(path):
    return json.loads(path.read_text())


def route():
    plan = read(PLAN)
    meta = read(PARENT / "completion.json")
    if digest(PLAN) != meta["plan_sha256"] or digest(PARENT / "world.npz") != meta["world_sha256"]:
        raise ValueError("Harbor checkpoint and plan differ")
    return plan, meta, load_world(PARENT / "world.npz")[0]


def source_and_views(world, plan, meta):
    src_pose, target = (p[1:] for p in plan["anchors"][1:3])
    source, a = (camera_at(*pose, size=SIZE) for pose in (src_pose, target))
    source_view = render(world, source)
    depth = np.where(source_view.supported, source_view.depth, np.nan).astype(np.float32)
    sky = previous_sky(PARENT, meta)
    source_rgb = composite_sky(source, source_view, sky_layer(source, [sky])[0])
    cams = [a]
    for offset in (-0.25, 0.25):
        pt = optical_center(a) + offset * a.world_to_camera[0, :3]
        cams.append(camera_at(pt[0], pt[2], target[2], size=SIZE))
    return source, depth, source_rgb, cams, sky


def save_condition(out, name, cam, obs, edit, guide, **extra):
    matrix = np.eye(4)
    matrix[:3] = cam.world_to_camera
    np.savez_compressed(
        out / f"view-{name}.npz",
        rgb=obs.rgb,
        depth=obs.depth,
        alpha=obs.alpha,
        supported=obs.supported,
        edit=edit,
        guide=guide,
        c2w=np.linalg.inv(matrix),
        k=cam.intrinsic,
        **extra,
    )


def read_condition(out, name):
    from dataclasses import replace

    from .town_memory import Projection

    with np.load(out / f"view-{name}.npz") as f:
        obs = Projection(*(f[k] for k in ("rgb", "depth", "alpha", "supported")))
        h, w = obs.depth.shape
        cam = replace(camera(f["k"], f["c2w"]), width=w, height=h)
        return cam, (obs, f["edit"], f["guide"])


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    plan, meta, world = route()
    source, sz, rgb, cams, sky = source_and_views(world, plan, meta)
    planes = fit_planes(source, sz)
    for j, cam in enumerate(cams):
        obs = render(world, cam)
        data = make_view(source, sz, cam, obs, planes, rgb)
        rgba, _ = sky_layer(cam, [sky])
        known_sky = (rgba[..., 3] > 0) & ~obs.supported
        edit = data["edit"] & ~known_sky
        guide = np.where(known_sky[..., None], rgba[..., :3], data["guide"])
        save_condition(out, j, cam, obs, edit, guide, layer_z=data["layer_z"])
    write_report(
        out / "input.json",
        {
            "parent": meta["world_sha256"],
            "plan": digest(PLAN),
            "target": plan["anchors"][2],
            "geometry_size": list(SIZE),
        },
    )


def generate(out, model_path, depth_path, device):
    import torch
    from depth_anything_3.api import DepthAnything3
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image

    from .lora import ADAPTER_FILE, activate_adapter
    from .re10k import estimate_one
    from .structural_control import attach, condition

    torch.set_num_threads(4)
    plan, meta, world = route()
    source, sz, _, cams, sky = source_and_views(world, plan, meta)
    seed = plan["generation_seeds"][1][0]
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(model_path),
        variant="fp16",
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, bench.ADAPTER)
    pipe.to(device)
    pipe.enable_vae_tiling()
    model = DepthAnything3.from_pretrained(str(depth_path), local_files_only=True).eval().to("cpu")
    records = {}
    size = (768, 432)
    for j in range(4):
        if j == 3:
            a = cams[0]
            _, (first, edit, _) = read_condition(out, 0)
            za = rig.load_z(out, 0)
            holes = edit & ~first.supported
            for wide in (False, True):
                d, _, details = rig.choose_side(source, sz, a, holes, za, world, wide=wide)
                obs = render(world, d)
                if obs.supported.sum() >= 1280 and details["candidates"][details["winner"]]["score"] > 0:
                    break
            guide, transfer = rig.project_guide(a, za, read_rgb(out / "used-0.png"), holes, d, obs)
            rgba = sky_layer(d, [sky])[0]
            known = (rgba[..., 3] > 0) & ~obs.supported
            guide[known] = rgba[known, :3]
            save_condition(out, j, d, obs, ~obs.supported & ~known, guide)
            write_report(out / "side-camera.json", dict(details, wide=wide, transferred=transfer))
        cam, (obs, edit, guide) = read_condition(out, j)
        handle = attach(pipe, bench.CONTROL, condition(obs), size, device=device)
        try:
            with torch.inference_mode():
                image = pipe(
                    prompt=plan["prompts"]["S01"],
                    negative_prompt=plan["prompts"]["negative"],
                    image=Image.fromarray(guide).resize(size, Image.Resampling.LANCZOS),
                    mask_image=Image.fromarray(edit.astype(np.uint8) * 255).resize(
                        size, Image.Resampling.NEAREST
                    ),
                    width=size[0],
                    height=size[1],
                    strength=0.72,
                    guidance_scale=5,
                    num_inference_steps=16,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                ).images[0]
        finally:
            handle.remove()
        fresh = np.asarray(image.resize(SIZE, Image.Resampling.LANCZOS))
        if edit.any() and not fresh[edit].any():
            raise ValueError("Blank generated edit")
        rgb = np.where(edit[..., None], fresh, np.where(obs.supported[..., None], obs.rgb, guide))
        file = out / f"used-{j}.png"
        save_rgb(file, rgb)
        raw, aux = estimate_one(model, rgb, cam, with_aux=True)
        anchors = obs.supported & ~edit & np.isfinite(raw) & (raw > 0.1) & (obs.depth > 0.1)
        scale = float(np.median(obs.depth[anchors] / raw[anchors])) if anchors.any() else np.nan
        z = np.where((aux["sky"] < 0.5) & (raw > 0), scale * raw, np.nan).astype(np.float32)
        np.savez_compressed(out / f"depth-{j}.npz", z=z, sky=aux["sky"], scale=scale, rgb_sha256=digest(file))
        records[str(j)] = {
            "inpaint_pixels": int(edit.sum()),
            "anchors": int(anchors.sum()),
            "depth_scale": scale if np.isfinite(scale) else None,
            "rgb_sha256": digest(file),
        }
        print("Generated RGB and estimated depth", j, records[str(j)], flush=True)
    write_report(
        out / "generation.json",
        {
            "source": "cached S00/S01 three-view harbor",
            "prompt": plan["prompts"]["S01"],
            "negative": plan["prompts"]["negative"],
            "seed": seed,
            "device": device,
            "size": size,
            "adapter": digest(bench.ADAPTER / ADAPTER_FILE),
            "control": digest(bench.CONTROL),
            "views": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "fuse"))
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--sdxl", type=Path, default=PUBLIC / "sdxl-base-1.0")
    parser.add_argument("--da3", type=Path, default=PUBLIC / "DA3METRIC-LARGE")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.out)
    elif args.stage == "generate":
        generate(args.out, args.sdxl, args.da3, args.device)
    else:
        from .harbor_preview_fusion import finish

        finish(args.out)

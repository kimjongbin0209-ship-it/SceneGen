"""Start a harbor world from coarse footprint placement and prompt-conditioned RGB-D."""

import argparse
import gc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_learned_preview as preview
from . import harbor_wall_stereo as pair
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import composite_sky, guard_old_views
from .harbor_disocclusion import route_pose, sky_layer
from .harbor_third_view import PLAN, ROOT, pair_layer
from .initial_world import viewer
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_world
from .town_geometry import SIZE, camera_at, inside_rect
from .town_memory import SKY, guide_image

OUT = ROOT / "harbor-outline-metric"
COLORS = {
    "sky": (152, 183, 202),
    "water": (81, 155, 161),
    "land": (177, 168, 148),
    "quay": (196, 186, 161),
    "buildings": (171, 152, 130),
}
read = preview.read


def outline(plan):
    m = plan["map"]
    return {
        "bounds": m["ground_bounds_m"],
        "land": m["land_m"],
        "quay": m["sidewalks_m"],
        "buildings": [b["footprint_m"] for b in m["buildings"]],
    }


def draw_map(layout, route):
    x0, z0, x1, z1 = layout["bounds"]
    scale = 9
    img = np.full((int((z1 - z0) * scale) + 1, int((x1 - x0) * scale) + 1, 3), COLORS["water"], np.uint8)

    def pix(x, z):
        return round((x - x0) * scale), round((z1 - z) * scale)

    for cat in ("land", "quay", "buildings"):
        for a, b, c, d in layout[cat]:
            cv2.rectangle(img, pix(a, b), pix(c, d), COLORS[cat], -1)
            if cat == "buildings":
                cv2.rectangle(img, pix(a, b), pix(c, d), (89, 76, 63), 1)
    pts = [pix(p[0], p[1]) for p in route]
    cv2.arrowedLine(img, pts[0], pts[1], (15, 68, 70), 3, tipLength=0.35)
    cv2.circle(img, pts[0], 4, (15, 68, 70), -1)
    return img


def projected_layout(layout, cam, *, regions=False):
    # Project ground regions on a 64x36 grid. An angular wash above each
    # footprint suggests a building region without specifying its shape or height.
    small = cam.resized(64, 36)
    eye, rays = optical_center(small), small.rays()
    axial = np.divide(-eye[1], rays[..., 1], out=np.zeros(rays.shape[:2]), where=rays[..., 1] < -1e-6)
    pts = eye + axial[..., None] * rays
    ground = axial > 0
    color = np.full((*ground.shape, 3), COLORS["sky"], np.uint8)
    color[ground] = COLORS["water"]
    for cat in ("land", "quay"):
        for rect in layout[cat]:
            color[ground & inside_rect(pts[..., 0], pts[..., 2], rect)] = COLORS[cat]
    heat = np.zeros(ground.shape, np.float32)
    grid_y, grid_x = np.indices(ground.shape)
    for x0, z0, x1, z1 in layout["buildings"]:
        corners = np.array([[x, 0, z] for x, z in ((x0, z0), (x0, z1), (x1, z0), (x1, z1))])
        uv, z = small.project(corners)
        visible = z > 0.3
        if not visible.any():
            continue
        lo, hi = uv[visible, 0].min(), uv[visible, 0].max()
        if hi < 0 or lo >= small.width:
            continue
        base = np.median(uv[visible, 1])
        center = (lo + hi) / 2
        half = max(1.25, (hi - lo) / 2)
        # The vertical band is an image-space blur, independent of building attributes.
        heat = np.maximum(
            heat, np.exp(-0.5 * ((grid_x - center) / half) ** 2 - 0.5 * ((grid_y - (base - 4)) / 4) ** 2)
        )
    if regions:
        return {
            "water": cv2.GaussianBlur(
                ((color == COLORS["water"]).all(2) * (1 - heat)).astype(np.float32), (5, 5), 0.9
            ),
            "quay": cv2.GaussianBlur(
                ((color == COLORS["quay"]).all(2) * (1 - heat)).astype(np.float32), (5, 5), 0.9
            ),
            "buildings": cv2.GaussianBlur(heat.astype(np.float32), (5, 5), 0.9),
        }
    color = np.rint(color * (1 - heat[..., None]) + np.array(COLORS["buildings"]) * heat[..., None]).astype(
        np.uint8
    )
    return cv2.resize(
        cv2.GaussianBlur(color, (5, 5), 0.9), (cam.width, cam.height), interpolation=cv2.INTER_CUBIC
    )


def arguments(out, opts):
    return SimpleNamespace(
        plan=opts.plan,
        inputs=out / "inputs",
        output=out / "joint",
        generated=out / "joint",
        sdxl=opts.sdxl,
        da3=opts.da3,
        mode="joint",
        device=opts.device,
        control=preview.bench.CONTROL,
        adapter=preview.bench.ADAPTER,
    )


def anchor(out, opts):
    import torch
    from diffusers import StableDiffusionXLPipeline

    from .harbor_layout_attention import LayoutBias

    plan = read(opts.plan)
    out.mkdir(parents=True, exist_ok=False)
    start, end = [v[1:] for v in plan["anchors"][:2]]
    cam = camera_at(*start)
    layout = outline(plan)
    save_rgb(out / "map.png", draw_map(layout, [start, end]))
    guide = projected_layout(layout, cam)
    save_rgb(out / "S00-layout.png", guide)
    seed = plan["anchor_candidates"][0][0]
    pipe = StableDiffusionXLPipeline.from_pretrained(
        str(opts.sdxl),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    ).to(opts.device)
    pipe.enable_vae_tiling()
    size = tuple(plan["generation_size_px"])
    regional = LayoutBias(pipe, plan["prompts"]["S00"], [projected_layout(layout, cam, regions=True)])

    def early_layout(_pipe, step, _time, tensors):
        regional.active = step < 15
        return tensors

    with torch.inference_mode():
        rgb = pipe(
            width=size[0],
            height=size[1],
            callback_on_step_end=early_layout,
            prompt=plan["prompts"]["S00"],
            negative_prompt=plan["prompts"]["negative"],
            guidance_scale=6,
            num_inference_steps=32,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
    save_rgb(out / "S00.png", np.asarray(rgb))
    write_report(
        out / "anchor.json",
        {
            "plan_sha256": digest(opts.plan),
            "outline": layout,
            "conditioning_grid": [64, 36],
            "prompt": plan["prompts"]["S00"],
            "seed": seed,
            "layout_attention_calls": regional.calls,
            "layout_token_positions": regional.columns,
            "layout_unet_steps": 16,
            "layout_logit_strength": regional.strength,
            "image_sha256": digest(out / "S00.png"),
        },
    )
    del pipe
    gc.collect()
    if opts.device == "mps":
        torch.mps.empty_cache()


def ground_scale(camera, z):
    """Set one global scale using the dominant near-horizontal surface below the camera."""
    from .hypersim_layered_views import fit_planes

    rows = np.indices(z.shape)[0]
    eye_height = float(optical_center(camera)[1])
    planes = []
    for normal, _, _, region in fit_planes(camera, z):
        lower = region & (rows > 0.65 * camera.height)
        if abs(normal[1]) >= np.cos(np.deg2rad(25)) and lower.sum() >= 0.01 * z.size:
            drops = -(z[lower] * camera.rays()[lower, 1])
            median = float(np.median(drops))
            if median > 0:
                planes.append((int(lower.sum()), median))
    if not planes:
        return 1.0, {"method": "raw DA3; no supported lower horizontal patch"}
    count, drop = max(planes)
    return eye_height / drop, {
        "method": "known eye height / median downward distance of lower near-horizontal patch",
        "camera_height_m": eye_height,
        "predicted_drop_m": drop,
        "samples": count,
    }


def build_and_prepare(out, opts):
    import torch
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    torch.set_num_threads(4)
    plan = read(opts.plan)
    start, end = [v[1:] for v in plan["anchors"][:2]]
    source, a = [camera_at(*p) for p in (start, end)]
    if read(out / "anchor.json")["image_sha256"] != digest(out / "S00.png"):
        raise ValueError("Generated S00 changed")
    rgb = cv2.resize(read_rgb(out / "S00.png"), SIZE, interpolation=cv2.INTER_AREA)
    model = DepthAnything3.from_pretrained(str(opts.da3), local_files_only=True).eval().to("cpu")
    za, aux = estimate_one(model, rgb, source, with_aux=True)
    good = (aux["sky"] < 0.5) & np.isfinite(za) & (za > 0.3) & (za < 200)
    scale, stats = ground_scale(source, np.where(good, za, np.nan))
    za = za * scale
    good &= (za > 0.3) & (za < 200)
    write_report(out / "gauge.json", dict(stats, scale=scale))
    world = initialize(source, rgb, np.where(good, za, np.nan), 2, 1, max_depth_m=200)
    save_world(out / "S00-world.npz", world, SKY)
    np.savez_compressed(out / "S00-depth.npz", sky=aux["sky"], z=np.where(good, za, np.nan))
    oldsky = (source, rgb, aux["sky"] > 0.5)
    off = optical_center(a) + 0.28 * a.world_to_camera[0, :3]
    poses = [end, [float(off[0]), float(off[2]), end[2]]]
    folder = out / "inputs"
    folder.mkdir(exist_ok=True)
    views, masks, summaries = [], [], []
    for j, pose in enumerate(poses):
        cam = camera_at(*pose)
        obs = render(world, cam)
        rgba = sky_layer(cam, [oldsky])[0]
        seen_sky = rgba[..., 3] > 0
        mask = ~obs.supported & ~seen_sky
        shown = composite_sky(cam, obs, rgba)
        g = guide_image(replace(obs, rgb=shown, supported=obs.supported | seen_sky), mask)
        f = folder / f"view-{j}.npz"
        np.savez_compressed(
            f,
            pose=pose,
            supported=obs.supported,
            rgb=shown,
            alpha=obs.alpha,
            depth=obs.depth,
            edit=mask,
            guide=g,
        )
        views.append(cam)
        masks.append(mask)
        summaries.append({"pose": pose, "sha256": digest(f), "edit_pixels": int(mask.sum())})
    observed = render(world, a)
    _, idx = cv2.distanceTransformWithLabels(
        (~observed.supported).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros(idx.max() + 1)
    lut[idx[observed.supported]] = observed.depth[observed.supported]
    proxy_depth = lut[idx][masks[0]]
    pts = optical_center(a) + a.rays()[masks[0]] * proxy_depth[:, None]
    grid, valid = pair.latent_correspondences(views, masks, pts)
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("No editable two-view latent overlap")
    np.savez_compressed(folder / "coupling.npz", grid=grid, valid=valid)
    write_report(
        folder / "prepare.json",
        {
            "views": summaries,
            "plan_sha256": digest(opts.plan),
            "world_sha256": digest(out / "S00-world.npz"),
            "coupling_sha256": digest(folder / "coupling.npz"),
        },
    )


def finish(out, opts):
    cfg = arguments(out, opts)
    plan = read(opts.plan)
    start, end = [v[1:] for v in plan["anchors"][:2]]
    s = camera_at(*start)
    cloud = load_world(out / "S00-world.npz")[0]
    meta, views = pair.read_views(cfg)
    if digest(out / "S00-world.npz") != meta["world_sha256"]:
        raise ValueError("Geometry used to condition S01 changed")
    colors, priors = pair.fit_views(views, out / "joint")
    a, _, mask, _ = views[0]
    cameras = [(k, camera_at(*route_pose(start, end, k))) for k in (0, 0.595, 1.19, 1.595, 2)]
    guards = [(str(k), c, render(cloud, c)) for k, c in cameras]
    guards.append(("side", views[1][0], views[1][1]))
    raw, info = pair_layer(views, colors, priors, a, mask, [(s, guards[0][2])])
    layer = guard_old_views(raw, guards) if raw is not None else cloud.take(slice(0, 0))
    path = out / "world.npz"
    save_world(path, cloud.append(layer), SKY)
    restored = load_world(path)[0]
    if len(restored) != len(cloud) + len(layer) or any(
        not np.array_equal(v, getattr(restored, k)[: len(cloud)]) for k, v in vars(cloud).items()
    ):
        raise ValueError("S00 geometry changed")
    from .harbor_preview_fusion import compare

    checks = {name: compare(old, render(restored, cam)) for name, cam, old in guards}
    source_rgb = cv2.resize(read_rgb(out / "S00.png"), SIZE, interpolation=cv2.INTER_AREA)
    with np.load(out / "S00-depth.npz") as f:
        sky = (s, source_rgb, f["sky"] > 0.5)
    sky_obs = []
    for j, (cam, _, mask1, _) in enumerate(views):
        with np.load(out / f"joint/depth-{j}.npz") as f:
            sky_obs.append((cam, colors[j], (f["sky"] > 0.5) & mask1))
    _, original = sky_layer(s, [sky])
    wide = s.intrinsic.copy()
    wide[:2, :2] *= 0.70
    _, extended = sky_layer(replace(s, intrinsic=wide), [*sky_obs, sky])
    for name, c in (("S00", s), ("S01", a)):
        bg, _ = sky_layer(c, [*sky_obs, sky])
        save_rgb(out / (name + "-render.png"), composite_sky(c, render(restored, c), bg))
    viewer(
        out / "viewer.html",
        start,
        end,
        s,
        {"S00": out / "S00-world.npz", "S01": path},
        initial_time=0.0,
        sky_layers={"S00": original, "S01": extended},
    )
    write_report(
        out / "world.json",
        {
            "kind": "coarse map-conditioned initial harbor and first extension",
            "map_inputs": ["ground/land/quay rectangles", "building footprints"],
            "grid": [64, 36],
            "S00": read(out / "anchor.json"),
            "S01_seed": plan["generation_seeds"][0][0],
            "S01_prompt": plan["prompts"]["S01"],
            "S01_layout": "regional cross-attention, first six effective denoising steps",
            "geometry": "DA3 estimated from generated pixels; paired RGB-D fusion for S01",
            "S00_depth_gauge": read(out / "gauge.json"),
            "S00_gaussians": len(cloud),
            "added_gaussians": len(layer),
            "gaussians": len(restored),
            "world_sha256": digest(path),
            "checks": checks,
            "pair": info,
        },
    )
    print("map world", len(cloud), len(layer), checks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["anchor", "prepare", "extend", "finish"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--sdxl", type=Path, default=preview.PUBLIC / "sdxl-base-1.0")
    p.add_argument("--da3", type=Path, default=preview.PUBLIC / "DA3METRIC-LARGE")
    p.add_argument("--device", choices=("mps", "cuda"), default="mps")
    opts = p.parse_args()
    if opts.stage == "anchor":
        anchor(opts.out, opts)
    elif opts.stage == "prepare":
        build_and_prepare(opts.out, opts)
    elif opts.stage == "extend":
        from .harbor_layout_attention import LayoutBias

        plan = read(opts.plan)

        def guidance(pipe, views):
            return LayoutBias(
                pipe,
                plan["prompts"]["S01"],
                [projected_layout(outline(plan), cam, regions=True) for cam, *_ in views],
            )

        pair.generate(arguments(opts.out, opts), seed=plan["generation_seeds"][0][0], layout=guidance)
    else:
        import torch

        torch.set_num_threads(4)
        cfg = arguments(opts.out, opts)
        cfg.device = "cpu"
        pair.estimate(cfg)
        finish(opts.out, opts)

"""Generate registered keyframes across all navigable regions of the coarse harbor map."""

import gc
from dataclasses import replace

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_outline_world as outline
from . import hypersim_fusion as bench
from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import composite_sky, guard_old_views
from .harbor_disocclusion import sky_layer
from .harbor_learned_preview import PUBLIC, read
from .harbor_third_view import PLAN, ROOT
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_world
from .town_geometry import camera_at, inside_rect
from .town_memory import SKY, guide_image

OUT = ROOT / "harbor-map-patrol"
SIZE = (384, 216)


def navigable(layout, x, z):
    return any(inside_rect(x, z, r) for r in layout["land"] + layout["quay"]) and not any(
        inside_rect(x, z, (a - 0.25, b - 0.25, c + 0.25, d + 0.25)) for a, b, c, d in layout["buildings"]
    )


def look(eye, point):
    dx, dz = np.asarray(point) - eye
    return float(np.degrees(np.arctan2(dz, dx)) % 360)


def stations(plan):
    layout = outline.outline(plan)
    x0, z0, x1, z1 = layout["bounds"]
    grid = np.array(
        [
            (x, z)
            for x in np.arange(x0 + 0.5, x1, 1.0)
            for z in np.arange(z0 + 0.5, z1, 1.0)
            if navigable(layout, x, z)
        ]
    )
    sites = [(key, list(p)) for key, *p in plan["anchors"]]
    for b in plan["map"]["buildings"]:
        a, z, c, d = b["footprint_m"]
        center = np.array([(a + c) / 2, (z + d) / 2])
        dist = np.linalg.norm(grid - center, axis=1)
        old = np.array([p[:2] for _, p in sites])
        spread = np.linalg.norm(grid[:, None] - old, axis=2).min(1)
        j = int(np.argmin(abs(dist - 5.5) - 0.30 * np.minimum(spread, 8)))
        pos = grid[j]
        sites.append((b["id"], [*pos, look(pos, center)]))
    while True:
        centers = np.array([p[:2] for _, p in sites])
        distances = np.linalg.norm(grid[:, None] - centers, axis=2).min(1)
        j = int(distances.argmax())
        if distances[j] <= 9:
            break
        pos = grid[j]
        neighbor = centers[np.linalg.norm(centers - pos, axis=1).argmin()]
        sites.append((f"land-{len(sites)}", [*pos, look(pos, neighbor)]))
    return sites, grid, float(distances.max())


def camera(p):
    return camera_at(*p, size=SIZE)


def path_checks(plan, sites):
    """Predeclared inspection positions, translations, and turns independent of the learned scores."""
    checks = [(p[0], p[1:]) for p in plan["inspection"]]
    for i in range(1, len(plan["anchors"])):
        p = np.array(sites[i - 1][1])
        q = np.array(sites[i][1])
        mid = (p + q) / 2
        checks.extend([(f"leg{i}-mid", mid.tolist()), (f"leg{i}-turn", [*mid[:2], float(mid[2] + 55)])])
    layout = outline.outline(plan)
    for name, p in sites[7:]:
        rad = np.radians(p[2])
        offset = np.array([-np.sin(rad), np.cos(rad)]) * 0.65
        pos = next(
            np.array(p[:2]) + v
            for v in (offset, -offset, offset * 0)
            if navigable(layout, *(np.array(p[:2]) + v))
        )
        checks.extend([(name + "-side", [*pos, p[2] + 22]), (name + "-return", [*pos, (p[2] + 155) % 360])])
    return checks


def sample_sky(cam, skies):
    # Directional observations from a nearby station have priority at overlaps.
    eye = optical_center(cam)
    ordered = sorted(skies, key=lambda s: np.linalg.norm(eye - optical_center(s[0])), reverse=True)
    return sky_layer(cam, ordered)[0]


def initial():
    cfg = read(outline.OUT / "world.json")
    path = outline.OUT / "world.npz"
    if cfg["world_sha256"] != digest(path) or cfg["S00"]["plan_sha256"] != digest(PLAN):
        raise ValueError("The map-conditioned seed world or plan changed")
    plan = read(PLAN)
    first = camera_at(*plan["anchors"][0][1:])
    rgb = cv2.resize(
        read_rgb(outline.OUT / "S00.png"), (first.width, first.height), interpolation=cv2.INTER_AREA
    )
    with np.load(outline.OUT / "S00-depth.npz") as f:
        skies = [(first, rgb, f["sky"] > 0.5)]
    poses = [plan["anchors"][0][1:]]
    for j in range(2):
        with (
            np.load(outline.OUT / f"inputs/view-{j}.npz") as v,
            np.load(outline.OUT / f"joint/depth-{j}.npz") as z,
        ):
            poses.append(v["pose"].tolist())
            skies.append(
                (
                    camera_at(*v["pose"]),
                    read_rgb(outline.OUT / f"joint/used-{j}.png"),
                    (z["sky"] > 0.5) & v["edit"],
                )
            )
    return load_world(path)[0], skies, poses


def depth_scale(raw, cam, mask, obs, default_scale):
    ys, xs = np.indices(raw.shape)
    known = obs.supported & ~mask & np.isfinite(raw) & (raw > 0.3) & (obs.depth > 0.3)
    anchors = known & ((ys % 2 == 0) & (xs % 2 == 0))
    if anchors.sum() >= 96:
        ratios = obs.depth[anchors] / raw[anchors]
        scale = float(np.median(ratios))
        return scale, "overlap", int(anchors.sum())
    scale, diag = outline.ground_scale(cam, raw)
    if "samples" in diag:
        return scale, "camera_height", diag["samples"]
    return float(default_scale), "initial_camera_gauge", 0


class Painter:
    def __init__(self, prompts=None):
        import torch
        from depth_anything_3.api import DepthAnything3
        from diffusers import (
            StableDiffusionXLInpaintPipeline,
            StableDiffusionXLPipeline,
        )

        from .lora import activate_adapter

        torch.set_num_threads(4)
        self.paint = StableDiffusionXLInpaintPipeline.from_pretrained(
            str(PUBLIC / "sdxl-base-1.0"),
            variant="fp16",
            torch_dtype=torch.float16,
            local_files_only=True,
            add_watermarker=False,
        )
        self.fresh = StableDiffusionXLPipeline.from_pipe(self.paint, add_watermarker=False)
        activate_adapter(self.paint, bench.ADAPTER)
        self.embeddings = {}
        prompts = prompts or read(PLAN)["prompts"]
        encoders = (self.paint.text_encoder, self.paint.text_encoder_2)
        for encoder in encoders:
            encoder.to("mps")
        with torch.inference_mode():
            for key in prompts.keys() - {"negative"}:
                values = self.paint.encode_prompt(
                    prompt=prompts[key], negative_prompt=prompts["negative"], device=torch.device("mps")
                )
                self.embeddings[key] = dict(
                    zip(
                        (
                            "prompt_embeds",
                            "negative_prompt_embeds",
                            "pooled_prompt_embeds",
                            "negative_pooled_prompt_embeds",
                        ),
                        values,
                        strict=True,
                    )
                )
        for pipe in (self.fresh, self.paint):
            pipe.register_modules(text_encoder=None, text_encoder_2=None)
        del encoders, encoder
        gc.collect()
        torch.mps.empty_cache()
        self.paint.to("mps")
        print("Loaded local SDXL and adapter", flush=True)
        for pipe in (self.fresh, self.paint):
            pipe.enable_vae_tiling()
            pipe.set_progress_bar_config(disable=True)
        self.depth = (
            DepthAnything3.from_pretrained(str(PUBLIC / "DA3METRIC-LARGE"), local_files_only=True)
            .eval()
            .to("cpu")
        )

    def image(
        self,
        cam,
        obs,
        mask,
        guide,
        plan,
        seed,
        skies,
        *,
        prompt_key=None,
        regions=None,
        words=None,
        use_reference=False,
        map_initialization=False,
        use_depth_control=True,
    ):
        import torch
        from PIL import Image

        from .harbor_layout_attention import LayoutBias
        from .structural_control import attach, condition

        fresh = obs.supported.mean() < 0.10 and not use_reference
        key = prompt_key or ("S00" if fresh else "S01")
        pipe = self.fresh if fresh else self.paint
        if fresh and map_initialization:
            from diffusers import StableDiffusionXLImg2ImgPipeline
            pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(self.paint, add_watermarker=False)
            pipe.set_progress_bar_config(disable=True)
        processors = dict(pipe.unet.attn_processors)
        layout = LayoutBias(
            pipe,
            plan["prompts"][key],
            [
                regions
                if regions is not None
                else outline.projected_layout(outline.outline(plan), cam, regions=True)
            ],
            **({"words": words} if words is not None else {}),
        )
        size = (768, 432)
        hook = None
        opts = {}
        try:
            if fresh and map_initialization:
                opts = {"image": Image.fromarray(guide).resize(size, Image.Resampling.LANCZOS), "strength": 0.83}
            if not fresh:
                if use_depth_control:
                    hook = attach(pipe, bench.CONTROL, condition(obs), size, device="mps")
                opts = {
                    "image": Image.fromarray(guide).resize(size, Image.Resampling.LANCZOS),
                    "mask_image": Image.fromarray(mask.astype(np.uint8) * 255).resize(
                        size, Image.Resampling.NEAREST
                    ),
                    "strength": 0.84,
                }

            def step(_, idx, _time, tensors):
                layout.active = idx < 7
                return tensors

            with torch.inference_mode():
                img = pipe(
                    **self.embeddings[key],
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    guidance_scale=5.5,
                    num_inference_steps=20,
                    width=size[0],
                    height=size[1],
                    callback_on_step_end=step,
                    **opts,
                ).images[0]
        finally:
            pipe.unet.set_attn_processor(processors)
            if hook is not None:
                hook.remove()
        torch.mps.empty_cache()
        generated = np.asarray(img.resize((cam.width, cam.height), Image.Resampling.LANCZOS))
        if mask.any() and not generated[mask].any():
            raise ValueError("Empty generated image")
        return np.where(mask[..., None], generated, composite_sky(cam, obs, skies)), key


def build():
    from .re10k import estimate_one

    plan = read(PLAN)
    sites, grid, radius = stations(plan)
    world, skies, history = initial()
    base = OUT / "base"
    base.mkdir(parents=True, exist_ok=True)
    frozen = {
        "plan_sha256": digest(PLAN),
        "seed_world_sha256": digest(outline.OUT / "world.npz"),
        "stations": sites,
        "walkable_grid_1m": len(grid),
        "max_sample_distance_m": radius,
        "inspection": path_checks(plan, sites),
    }
    write_report(OUT / "plan.json", frozen)
    default = read(outline.OUT / "gauge.json")["scale"]
    model = None
    for i, (name, p) in enumerate(sites[2:], 2):
        folder = base / f"{i:02d}-{name}"
        folder.mkdir(exist_ok=True)
        cam = camera(p)
        if (folder / "step.json").exists():
            rec = read(folder / "step.json")
            if digest(folder / "world.npz") != rec["world_sha256"] or rec["pose"] != p:
                raise ValueError("Stale checkpoint")
            world = load_world(folder / "world.npz")[0]
            with np.load(folder / "frame.npz") as f:
                skies.append((cam, f["rgb"], f["sky"]))
            history.append(p)
            continue
        if model is None:
            model = Painter()
        obs = render(world, cam)
        bg = sample_sky(cam, skies)
        # A sky observation from another position cannot veto newly visible land.
        # Only geometry locks RGB. Record sky direction anew at translated stations.
        mask = ~obs.supported
        shown = composite_sky(cam, obs, bg)
        guide = guide_image(replace(obs, rgb=shown), mask)
        oldsky = mask & (bg[..., 3] > 0)
        guide[oldsky] = shown[oldsky]
        seed = plan["generation_seeds"][i - 1][0] if i < 7 else 379100 + i
        print("painting", name, flush=True)
        rgb, prompt = model.image(cam, obs, mask, guide, plan, seed, bg)
        print("inferring depth", name, flush=True)
        raw, aux = estimate_one(model.depth, rgb, cam, with_aux=True)
        raw = np.where((aux["sky"] < 0.5) & (raw > 0.3), raw, np.nan)
        scale, method, n = depth_scale(raw, cam, mask, obs, default)
        z = np.where(mask, raw * scale, np.nan)
        proposed = np.isfinite(z) & (z > 0.3) & (z < 200)
        layer = world.take(slice(0, 0))
        if proposed[1::3, 1::3].any():
            layer = initialize(cam, rgb, z, 3, 4, max_depth_m=200)
        raw_count = len(layer)
        guards = sorted(history, key=lambda q: np.linalg.norm(np.array(q[:2]) - p[:2]))[:3]
        witnesses = [
            ("current", cam, obs),
            *[(str(j), camera(q), render(world, camera(q))) for j, q in enumerate(guards)],
        ]
        layer = guard_old_views(layer, witnesses)
        world = world.append(layer)
        sky = (aux["sky"] > 0.5) & mask
        skies.append((cam, rgb, sky))
        history.append(p)
        np.savez_compressed(folder / "frame.npz", rgb=rgb, sky=sky)
        save_world(folder / "world.npz", world, SKY)
        stats = {
            "pose": p,
            "seed": seed,
            "prompt": prompt,
            "initial_support": float(obs.supported.mean()),
            "depth_scale": scale,
            "alignment": method,
            "anchors": n,
            "proposed": raw_count,
            "added": len(layer),
            "world_sha256": digest(folder / "world.npz"),
        }
        write_report(folder / "step.json", stats)
        print("station", i + 1, "/", len(sites), name, "added", len(layer), "total", len(world), flush=True)
    save_world(base / "world.npz", world, SKY)
    write_report(
        base / "world.json",
        {"gaussians": len(world), "stations": len(sites), "world_sha256": digest(base / "world.npz")},
    )


if __name__ == "__main__":
    build()

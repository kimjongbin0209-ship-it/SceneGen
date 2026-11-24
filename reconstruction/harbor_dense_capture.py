"""Capture a nested, map-conditioned SDXL RGB-D bank at 128 translated stations."""

import argparse
import fcntl
import json
import os
import time

import cv2
import numpy as np

from . import harbor_camera_coverage as coverage
from . import harbor_map_patrol as patrol
from . import lucid_map as design
from .bundle import digest
from .gaussian_cpu import render
from .geometry import pixels_at
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .lucid_map_first import rotate
from .lucid_world import street_guide
from .town import load_world

OUT = coverage.BASE / "dense-1024"
EVIDENCE = coverage.ROOT / "docs/experiment-04/evidence/warehouse-stereo"
PARENT = EVIDENCE / "foreground-proposal.npz"
SIZE = (384, 216)
BASE_SEED = 937800
STATIONS = 128
DIRECTIONS = 8
SETTINGS = {
    "generator": "SDXL Base 1.0 + team LoRA",
    "size": [512, 288],
    "steps": 16,
    "strength": 0.64,
    "guidance": 5.0,
    "scheduler": "DPM++ 2M Karras",
    "negative": None,
}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def plan():
    layout = patrol.read(coverage.PLAN)["map"]
    reserved = patrol.read(EVIDENCE / "pair.json")["heldout"]["pose"][:2]
    cells = coverage.ground_cells(layout)
    grid = cells[
        coverage.walkable(cells, layout, 0.30)
        & (np.linalg.norm(cells - reserved, axis=1) > 0.85)
    ]
    building = next(b for b in layout["buildings"] if b["id"] == "quay-warehouse")
    a, b = np.reshape(building["footprint_m"], (2, 2))
    center = (a + b) / 2
    near = np.linalg.norm(grid - center, axis=1) < 8
    positions = []
    delta = np.full(len(grid), np.inf)
    seed = int(np.argmin(np.linalg.norm(grid - [2.1, 10.9], axis=1)))
    for i in range(STATIONS):
        if i == 0:
            j = seed
        elif i in (5, 13, 22, 36, 48, 64, 90, 112):
            j = int(np.argmax(np.where(near, delta, -1)))
        else:
            j = int(np.argmax(delta))
        pos = grid[j]
        positions.append(pos)
        delta = np.minimum(delta, np.linalg.norm(grid - pos, axis=1))
    rows = []
    for i, position in enumerate(positions):
        base = (
            patrol.look(position, center)
            if np.linalg.norm(position - center) < 10
            else (i * 137.507764) % 360
        )
        for angle in range(DIRECTIONS):
            yaw = (base + angle * 360 / DIRECTIONS) % 360
            rows.append(
                {
                    "id": f"D{i + 1:03}-{angle + 1:02}",
                    "camera": f"D{i + 1:03}",
                    "pose": [*position.tolist(), yaw],
                    "seed": BASE_SEED + len(rows),
                }
            )
    assert len({tuple(r["pose"]) for r in rows}) == 1024
    return rows


def calibrated_depth(cam, rgb, raw, obs):
    # Fit scale to stable known pixels; compare raw ground coverage separately.
    keep = (
        obs.supported
        & (obs.alpha > 0.8)
        & (obs.depth > 0.6)
        & (obs.depth < 45)
        & (raw > 0.4)
        & (raw < 75)
        & (abs(rgb.astype(float) - obs.rgb).mean(2) < 28)
    )
    ratios = obs.depth[keep] / raw[keep]
    if len(ratios) >= 120:
        middle = np.median(ratios)
        good = ratios[abs(np.log(ratios / middle)) < 0.22]
        if len(good) >= 120:
            return float(np.clip(np.median(good), 0.25, 4)), len(good), "render"
    ray_y = cam.rays()[..., 1]
    ground = (ray_y < -0.22) & (raw > 1) & (raw < 35)
    if ground.any():
        return (
            float(np.clip(1.5 / np.median(-ray_y[ground] * raw[ground]), 0.25, 4)),
            int(ground.sum()),
            "lower-ground",
        )
    return 1.0, 0, "raw"


def splat_guide(file, old, cam):
    with np.load(file) as f:
        im, z = f["rgb"][::2, ::2], f["raw"][::2, ::2].astype("f4") * float(f["scale"])
    xyz = optical_center(old) + old.rays()[::2, ::2] * z[..., None]
    uv, zz = cam.project(xyz.reshape(-1, 3))
    xy, valid = pixels_at(uv, cam)
    valid &= (zz > 0.5) & (z.ravel() < 35)
    ids = np.flatnonzero(valid)
    idx = xy[ids, 1] * cam.width + xy[ids, 0]
    ids = ids[np.lexsort((zz[ids], idx))]
    idx = xy[ids, 1] * cam.width + xy[ids, 0]
    px, first = np.unique(idx, return_index=True)
    mask = np.zeros((cam.height, cam.width), "u1")
    mask.ravel()[px] = 1
    img = np.zeros((*mask.shape, 3), "u1")
    img.reshape(-1, 3)[px] = im.reshape(-1, 3)[ids[first]]
    # Radius one only; never broadcast a color across a deep disocclusion.
    weights = cv2.boxFilter(mask.astype("f4"), -1, (3, 3), normalize=False)
    color = cv2.boxFilter(img.astype("f4"), -1, (3, 3), normalize=False) / np.maximum(
        weights[..., None], 1
    )
    return np.uint8(np.clip(color, 0, 255)), weights >= 2


class Painter:
    def __init__(self, negative):
        import torch
        from diffusers import (
            DPMSolverMultistepScheduler,
            StableDiffusionXLImg2ImgPipeline,
        )

        from .lora import activate_adapter

        self.negative = negative
        self.pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            str(patrol.PUBLIC / "sdxl-base-1.0"),
            variant="fp16",
            torch_dtype=torch.float16,
            local_files_only=True,
            add_watermarker=False,
        )
        activate_adapter(self.pipe, patrol.bench.ADAPTER)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
        self.pipe.to("mps")
        self.pipe.set_progress_bar_config(disable=True)
        self.embeddings = {}

    def __call__(self, guide, prompt, seed):
        import torch
        from PIL import Image

        with torch.inference_mode():
            if prompt not in self.embeddings:
                enc = self.pipe.encode_prompt(
                    prompt=prompt, negative_prompt=self.negative, device="mps"
                )
                self.embeddings[prompt] = tuple(q.cpu() for q in enc)
            emb = {
                k: v.to("mps")
                for k, v in zip(
                    (
                        "prompt_embeds",
                        "negative_prompt_embeds",
                        "pooled_prompt_embeds",
                        "negative_pooled_prompt_embeds",
                    ),
                    self.embeddings[prompt],
                    strict=True,
                )
            }
            im = Image.fromarray(guide).resize(
                tuple(SETTINGS["size"]), Image.Resampling.LANCZOS
            )
            output = self.pipe(
                **emb,
                image=im,
                strength=SETTINGS["strength"],
                guidance_scale=SETTINGS["guidance"],
                num_inference_steps=SETTINGS["steps"],
                generator=torch.Generator(device="cpu").manual_seed(seed),
                original_size=(576, 1024),
                target_size=(576, 1024),
            ).images[0]
        rgb = np.asarray(output.resize(SIZE, Image.Resampling.LANCZOS))
        if rgb.std() < 5 or rgb.max() < 20:
            raise ValueError("Degenerate SDXL output")
        return rgb


def nearest_finished(rows, i):
    # Only preceding complete stations are eligible. Keep the dependency graph acyclic.
    if i < DIRECTIONS:
        return None
    p = np.asarray(rows[i]["pose"])
    poses = np.array([r["pose"] for r in rows[: i - i % DIRECTIONS]])
    dist = np.linalg.norm(poses[:, :2] - p[:2], axis=1)
    yaw = abs((poses[:, 2] - p[2] + 180) % 360 - 180)
    score = np.where((dist <= 6.5) & (yaw < 48), dist + yaw / 45, np.inf)
    j = int(score.argmin())
    return j if np.isfinite(score[j]) else None


def capture(limit):
    import torch

    from .lucid_da2 import MetricDepth

    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "frames").mkdir(exist_ok=True)
    lock = (OUT / "capture.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = plan()
    config = patrol.read(coverage.PLAN)
    manifest = {
        "rows": rows,
        "settings": {**SETTINGS, "negative": config["prompts"]["negative"]},
        "parent": digest(PARENT),
        "map": digest(coverage.PLAN),
        "overview": digest(coverage.BASE / "overview.png"),
        "adapter": digest(patrol.bench.ADAPTER / "pytorch_lora_weights.safetensors"),
        "definition": "Every counted pose runs its own SDXL denoising and DA2 inference. C40 is evaluation-only.",
    }
    index = OUT / "cameras.json"
    if index.exists() and patrol.read(index) != manifest:
        raise RuntimeError("Capture inputs changed")
    write_json(index, manifest)
    signature = digest(index)
    master = read_rgb(coverage.BASE / "overview.png")
    world = load_world(PARENT)[0]
    local = load_world(coverage.OUT.parent / "local/C14/world.npz")[0]
    gen = depth = None
    history = []
    for i, row in enumerate(rows[:limit]):
        if i % DIRECTIONS == 0:
            history = []
        cam = patrol.camera(row["pose"])
        dest = OUT / "frames" / (row["id"] + ".npz")
        if dest.exists():
            with np.load(dest) as f:
                if f["signature"].item() != signature or not np.array_equal(
                    f["pose"], row["pose"]
                ):
                    raise ValueError("Mismatched frozen view " + row["id"])
                history.append((cam, f["rgb"]))
            continue
        start = time.monotonic()
        if gen is None:
            gen = Painter(config["prompts"]["negative"])
            depth = MetricDepth("Outdoor", "mps")
            write_json(OUT / "depth-model.json", depth.info)
        target = None
        if np.linalg.norm(np.asarray(row["pose"][:2]) - [2.5, 10.5]) < 6:
            target = "quay-warehouse"
        coarse, _, _, prompt = design.street_condition(cam, config, master, target)
        obs = render(world, cam)
        guide = (
            street_guide(obs, obs.supported, coarse) if obs.supported.any() else coarse
        )
        if target:
            nearby = render(local, cam)
            good = nearby.supported & (nearby.alpha > 0.70) & (nearby.depth < 16)
            guide[good] = nearby.rgb[good]
        j = nearest_finished(rows, i)
        if j is not None:
            other = rows[j]
            projected, valid = splat_guide(
                OUT / "frames" / (other["id"] + ".npz"),
                patrol.camera(other["pose"]),
                cam,
            )
            weight = (valid * np.where(obs.supported, 0.25, 0.70))[..., None]
            guide = np.uint8(np.rint((1 - weight) * guide + weight * projected))
        if history:
            rot = rotate(history, cam)
            guide[rot.supported] = rot.rgb[rot.supported]
        rgb = gen(guide, prompt, row["seed"])
        raw, _ = depth.estimate(rgb)
        scale, count, method = calibrated_depth(cam, rgb, raw, obs)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                rgb=rgb,
                raw=raw.astype("f2"),
                scale=scale,
                anchors=count,
                fit=method,
                pose=row["pose"],
                K=cam.intrinsic,
                W2C=cam.world_to_camera,
                seed=row["seed"],
                prompt=prompt,
                signature=signature,
                neighbor=rows[j]["id"] if j is not None else "",
                pan_pixels=int(rot.supported.sum()) if history else 0,
            )
        os.replace(tmp, dest)
        history.append((cam, rgb))
        if (i + 1) % 8 == 0 or i < 4:
            print(
                f"{i + 1}/{len(rows)} {row['id']} {time.monotonic() - start:.1f}s",
                flush=True,
            )
    if limit >= len(rows):
        write_json(
            OUT / "capture-complete.json", {"count": len(rows), "manifest": signature}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=STATIONS * DIRECTIONS)
    args = parser.parse_args()
    capture(args.limit)

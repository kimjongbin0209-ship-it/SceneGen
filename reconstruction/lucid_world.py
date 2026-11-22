"""Shared point memory for numbered, map-conditioned cameras; reconstruct after the keyframes are fixed."""

from dataclasses import replace
from hashlib import file_digest

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_map as design
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import Cloud, initialize, interior, pixels_at
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .re10k import estimate_one
from .town import save_world
from .town_memory import SKY, guide_image

OUT = design.OUT
STRIDE = 3


def empty():
    return Cloud(
        *(
            np.empty((0, *s), dtype=t)
            for s, t in [
                ((3,), "f4"),
                ((3,), "f4"),
                ((3, 3), "f4"),
                ((3,), "f4"),
                ((), "f4"),
                ((), "u2"),
            ]
        )
    )


def direction_visible(cloud, cam, eyes):
    if not len(cloud):
        return cloud
    old = np.asarray(eyes)[cloud.sources] - cloud.means
    new = optical_center(cam) - cloud.means
    dot = (old * new).sum(1)
    valid = dot > 0.25 * np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1)
    return cloud.take(valid)


def align(raw, cam, obs, known, *, fallback=None):
    """Paper Eq. 2 (weighted median solves 3D L1); interpolate residuals along camera rays."""
    valid = np.isfinite(raw) & (raw > 0.1) & (raw < 200)
    overlap = known & valid & interior(np.where(known, obs.depth, np.nan))
    if overlap.sum() >= 96:
        prior = raw[overlap]
        ratio = obs.depth[overlap] / prior
        weights = prior * np.abs(cam.rays()[overlap]).sum(1)
        order = ratio.argsort()
        scale = float(
            ratio[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]
        )
        method = "overlap-3d-l1"
    elif fallback is not None:
        scale = float(fallback)
        method = "fixed-gauge"
    else:
        scale, meta = patrol.outline.ground_scale(cam, raw)
        method = meta["method"]
    scaled = raw * scale
    # Camera Z changes preserve projection. Reject boundary anchors whose discontinuity
    # makes an image-space interpolation cross different foreground/background surfaces.
    seam = overlap & (cv2.dilate((~known).astype("u1"), np.ones((9, 9), "u1")) > 0)
    discrepancy = obs.depth - scaled
    seam &= abs(discrepancy) < 0.35 * np.maximum(scaled, 0.3)
    y, x = np.nonzero(seam)
    correction = np.zeros(raw.shape, "f4")
    if len(x) >= 3:
        step = max(1, (len(x) + 1999) // 2000)
        pts = np.column_stack([x[::step], y[::step]])
        h, w = raw.shape
        corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        keep = ~((pts[:, None, :] == corners).all(2)).any(1)
        pts = pts[keep]
        delta = np.r_[discrepancy[pts[:, 1], pts[:, 0]], np.zeros(4)]
        yy, xx = np.where(~known & valid)
        if len(xx):
            from scipy.interpolate import LinearNDInterpolator

            interpolator = LinearNDInterpolator(
                np.vstack([pts, corners]), delta, fill_value=0.0
            )
            correction[yy, xx] = interpolator(xx, yy)
    aligned = scaled + correction
    aligned[~valid | (aligned <= 0.1) | (aligned >= 200)] = np.nan
    return (
        aligned,
        scaled,
        {
            "scale": scale,
            "method": method,
            "overlap": int(overlap.sum()),
            "seam_samples": len(x),
            "warp_pixels": int((abs(correction) > 0.01).sum()),
        },
    )


def new_layer(cam, rgb, z, mask, source):
    valid = mask & np.isfinite(z) & (z > 0.3) & (z < 160)
    # Avoid extremely elongated splats across depth discontinuities.
    valid &= interior(z)
    if not valid[STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE].any():
        return empty()
    full = initialize(
        cam, rgb, np.where(valid, z, np.nan), STRIDE, source, max_depth_m=160
    )
    return full


def protect(add, history):
    keep = np.ones(len(add), bool)
    for cam, depth in history:
        ids = np.flatnonzero(keep)
        if not len(ids):
            break
        uv, z = cam.project(add.means[ids])
        xy, inside = pixels_at(uv, cam)
        x, y = xy.T
        old = depth[y, x]
        conflict = (
            inside
            & (z > 0.1)
            & np.isfinite(old)
            & (z <= old + np.maximum(0.05, 0.025 * old))
        )
        keep[ids[conflict]] = False
    return add.take(keep)


def preview_depth(z):
    valid = np.isfinite(z) & (z > 0.1)
    n = np.nan_to_num(np.clip(np.log1p(np.where(valid, z, 0)) / np.log(51), 0, 1))
    out = cv2.applyColorMap(np.uint8((1 - n) * 255), cv2.COLORMAP_VIRIDIS)[
        ..., ::-1
    ].copy()
    out[~valid] = 0
    return out


def prepare():
    from .lucid_map import PLAN

    camera_path = OUT / "cameras.json"
    master_path = OUT / "overview.png"
    metadata = patrol.read(OUT / "overview.json")
    if metadata["inputs_sha256"] != digest(camera_path) or metadata[
        "image_sha256"
    ] != digest(master_path):
        raise ValueError("Camera schedule or shared overhead image changed")
    cameras = patrol.read(camera_path)
    if cameras["plan_sha256"] != digest(PLAN):
        raise ValueError("Camera schedule belongs to a different plan")
    rows = cameras["poses"]
    plan = patrol.read(PLAN)
    master = read_rgb(master_path)
    conditions = [
        design.street_condition(patrol.camera(r["pose"]), plan, master, r["target"])
        for r in rows
    ]
    prompts = {r["id"]: k[-1] for r, k in zip(rows, conditions, strict=True)}
    prompts["negative"] = (
        plan["prompts"]["negative"]
        + ", map, aerial view, top down, diagram, labels, numbers"
    )
    return rows, conditions, prompts


def record_checkpoints(root=None, *, include_control=True):
    from .harbor_learned_preview import PUBLIC

    base = PUBLIC / "sdxl-base-1.0"
    files = {
        **{
            str(p.relative_to(PUBLIC)): p
            for p in sorted(base.glob("*/*.fp16.safetensors"))
        },
        "DA3METRIC-LARGE": PUBLIC / "DA3METRIC-LARGE/model.safetensors",
        "team_lora": patrol.bench.ADAPTER / "pytorch_lora_weights.safetensors",
    }
    if include_control:
        files["team_structural_control"] = patrol.bench.CONTROL
    weights = {}
    for name, path in files.items():
        with path.open("rb") as reader:
            weights[name] = file_digest(reader, "sha256").hexdigest()
    manifest = (root or OUT) / "checkpoints.json"
    if manifest.exists() and patrol.read(manifest) != weights:
        raise ValueError("Cached keyframes belong to different model weights")
    write_report(manifest, weights)


def street_guide(obs, known, map_view):
    edit = ~known
    guided = guide_image(replace(obs, supported=known), edit)
    dist = cv2.distanceTransform(edit.astype("u1"), cv2.DIST_L2, 3)
    blend = np.minimum(dist / 40, 1)[..., None]
    return np.uint8(np.rint((1 - blend) * guided + blend * map_view))


def build():
    rows, conditions, prompts = prepare()
    record_checkpoints()
    world = empty()
    eyes = []
    history = []
    log = []
    model = None
    master_hash = digest(OUT / "overview.png")
    for i, (row, (guide, regions, words, prompt)) in enumerate(
        zip(rows, conditions, strict=True)
    ):
        cam = patrol.camera(row["pose"])
        folder = OUT / "frames" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        obs = render(direction_visible(world, cam, eyes), cam)
        known = cv2.erode(
            (obs.supported & (obs.alpha >= 0.55)).astype("u1"), np.ones((3, 3), "u1")
        ).astype(bool)
        edit = ~known
        guide = street_guide(obs, known, guide)
        path = folder / "frame.npz"
        seed = design.SEED + 700 + i
        if path.exists():
            with np.load(path) as f:
                if not (
                    f["master"].item() == master_hash
                    and f["prompt"].item() == prompt
                    and np.array_equal(f["known"], known)
                    and np.array_equal(f["pose"], row["pose"])
                    and np.array_equal(f["guide"], guide)
                    and f["seed"] == seed
                ):
                    raise ValueError("Cached generation inputs differ for " + row["id"])
                rgb = f["rgb"]
                raw = f["raw"]
                sky = f["sky"]
        else:
            if model is None:
                model = patrol.Painter(prompts)
            rgb, _ = model.image(
                cam,
                replace(obs, supported=known),
                edit,
                guide,
                {"prompts": prompts},
                seed,
                np.zeros((*edit.shape, 4), "u1"),
                prompt_key=row["id"],
                regions=regions,
                words=words,
                map_initialization=True,
            )
            raw, aux = estimate_one(model.depth, rgb, cam, with_aux=True)
            sky = aux["sky"] > 0.5
            pending = path.with_name("frame.partial.npz")
            np.savez_compressed(
                pending,
                rgb=rgb,
                raw=raw,
                sky=sky,
                known=known,
                master=master_hash,
                prompt=prompt,
                pose=row["pose"],
                K=cam.intrinsic,
                world_to_camera=cam.world_to_camera,
                guide=guide,
                seed=seed,
            )
            pending.replace(path)
        if not np.array_equal(rgb[known], obs.rgb[known]):
            raise ValueError("Known RGB changed")
        good = np.where(~sky, raw, np.nan)
        z, scaled, info = align(good, cam, obs, known)
        add = new_layer(cam, rgb, z, ~obs.supported, i)
        safe = protect(add, history)
        world = world.append(safe)
        old_observed = np.where(known, obs.depth, z)
        reliable = np.isfinite(old_observed) & interior(old_observed) & ~sky
        history.append((cam, np.where(reliable, old_observed, np.nan)))
        eyes.append(optical_center(cam))
        np.savez_compressed(
            folder / "registration.npz",
            z=z,
            scaled=scaled,
            source_depth=obs.depth,
            supported=obs.supported,
            added=safe.means,
        )
        save_rgb(folder / "sdxl.png", rgb)
        save_rgb(folder / "map-guide.png", guide)
        save_rgb(folder / "previous.png", obs.rgb)
        save_rgb(folder / "depth.png", preview_depth(z))
        log.append(
            {
                **row,
                **info,
                "known": int(known.sum()),
                "candidates": len(add),
                "added": len(safe),
                "cloud": len(world),
                "seed": seed,
            }
        )
        write_report(
            OUT / "generation.json", {"overview_sha256": master_hash, "frames": log}
        )
        print(
            i + 1,
            "/",
            len(rows),
            row["id"],
            "known",
            int(known.sum()),
            "added",
            len(safe),
            "size",
            len(world),
            flush=True,
        )
    save_world(OUT / "shared-initial.npz", world, SKY)
    print("shared cloud complete", len(world), flush=True)


if __name__ == "__main__":
    build()

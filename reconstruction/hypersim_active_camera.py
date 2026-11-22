"""Place one side camera per route from rendered holes and source geometry alone."""

import argparse
import json
import time
from dataclasses import replace

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize, pixels_at
from .harbor_depth_feedback import guard_old_views
from .hypersim_commit_routes import heldout_rows
from .hypersim_layered_views import rows as original_rows
from .hypersim_visibility import camera
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town_memory import guide_image

OUT = bench.ROOT / "hypersim-active-camera"


def routes(parent="pair"):
    if parent == "training":
        root = bench.ROOT / "hypersim-side-alignment" / "train"
        for sp, s, i, _ in original_rows("train"):
            folder = root / s / f"{i:04}"
            yield sp, sp, s, i, folder / "prior", folder
        return
    root = OUT if parent == "pair" else OUT / parent
    for group, records in (
        ("reserve", heldout_rows()),
        ("validation", original_rows("validation")),
        ("test", original_rows("test")),
    ):
        for split, scene, i, prior in records:
            yield group, split, scene, i, prior, root / group / scene / f"{i:04}"


def point_lookup(cam, points):
    uv, z = cam.project(points)
    xy, inside = pixels_at(uv, cam)
    return uv, xy, z, inside & (z > 0.3) & (z < 200)


def build_reference(split, scene, i, prior):
    source, rgb, _, cams = bench.cameras(scene, i)
    source_z = bench.old_depth(split, scene, i, rgb)
    cloud = initialize(source, rgb, source_z, 2, 1, max_depth_m=200)
    a, b = cams[:2]
    obs, _, _ = bench.read_condition(prior, 0)
    guards = [
        ("source", source, render(cloud, source)),
        ("A", a, obs),
        ("B", b, bench.read_condition(prior, 1)[0]),
    ]
    color = read_rgb(prior / "used-0.png")
    fixed, third = [np.full(obs.depth.shape, np.nan, np.float32) for _ in range(2)]
    with np.load(prior / "ranking.npz") as d:
        for z, v in zip((fixed, third), d["fixed"].T, strict=True):
            z[d["y"], d["x"]] = v
    pair = cloud
    if np.isfinite(fixed).any():
        layer = initialize(a, color, fixed, 1, 2, max_depth_m=200)
        pair = cloud.append(guard_old_views(layer, guards))
    return source, source_z, a, b, cloud, pair, guards, color, fixed, third


def load_z(folder, i):
    with np.load(folder / f"depth-{i}.npz") as file:
        if file["rgb_sha256"].item() != digest(folder / f"used-{i}.png"):
            raise ValueError("Cached depth and RGB differ")
        return file["z"]


def side_pose(a, offset, aim, lens=1.0):
    axes = a.world_to_camera[:, :3]
    center = optical_center(a) + np.asarray(offset) @ axes
    forward = aim - center
    forward /= np.linalg.norm(forward)
    right = np.cross(axes[1], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    mat = np.eye(4)
    mat[:3, :3] = np.stack([right, down, forward], 1)
    mat[:3, 3] = center
    k = a.intrinsic.copy()
    k[:2, :2] *= lens
    return replace(camera(k, mat), width=a.width, height=a.height), mat


def focus_rays(source, source_z, a, hole, prior_z):
    y, x = np.nonzero(hole)
    sample = np.arange(0, len(x), max(1, len(x) // 9000))
    x, y = x[sample], y[sample]
    z = prior_z[y, x]
    mid = np.median(source_z[np.isfinite(source_z) & (source_z > 0.3)])
    z = np.where(np.isfinite(z) & (z > 0.3), z, mid)
    rays = a.rays()[y, x]
    center = optical_center(a)
    occluded = np.zeros(len(z), bool)
    # No target labels: look for plausible background along an originally empty ray.
    for scale in (0.75, 1, 1.35, 1.8):
        _, pix, zs, inside = point_lookup(source, center + rays * (z * scale)[:, None])
        known = source_z[pix[:, 1], pix[:, 0]]
        occluded |= inside & np.isfinite(known) & (zs > known + np.maximum(0.05, 0.04 * known))
    # Choose the screen region with the most projected disocclusion opportunities.
    h, w = hole.shape
    tile_id = (y * 4 // h) * 6 + x * 6 // w
    votes = np.bincount(tile_id, weights=np.where(occluded, 1.0, 0.015), minlength=24).reshape(4, 6)
    row, col = np.unravel_index(votes.argmax(), votes.shape)
    focus = (abs(x - (col + 0.5) * w / 6) < w / 4) & (abs(y - (row + 0.5) * h / 4) < h / 3)
    weights = np.where(occluded, 5.0, 1.0) * np.where(focus, 4.0, 1.0)
    focus_ids = focus & occluded if np.any(focus & occluded) else focus
    if not focus_ids.any():
        focus_ids = np.ones(len(z), bool)
    pts = center + rays * z[:, None]
    aim = np.median(pts[focus_ids], axis=0)
    return pts, weights, aim, float(np.median(z)), [int(col), int(row)]


def choose_side(source, source_z, a, hole, prior_z, original, wide=False):
    pts, weights, aim, zmid, tile = focus_rays(source, source_z, a, hole, prior_z)
    distance = float(np.clip(0.23 * zmid, 0.22, 0.85))
    delta = a.world_to_camera[:, :3] @ (optical_center(source) - optical_center(a))
    candidates = [
        (side * distance * scale, 0.0, fwd * distance)
        for side in (-1, 1)
        for scale in (0.65, 1.2)
        for fwd in (-0.75, 0.0)
    ]
    # Positions on the path back toward the observed camera retain context on large turns.
    for t in (0.35, 0.65):
        for side in (-1, 1):
            candidates.append(tuple(t * delta + np.array([side * 0.4 * distance, 0, 0])))
    configs = [(offset, aim, 1.0) for offset in candidates]
    if wide:
        old_geom = np.median(original.means, axis=0)
        configs = []
        for t in (0.0, 0.4, 0.85):
            origin = optical_center(a) + t * (optical_center(source) - optical_center(a))
            # Move back from the two surfaces, then turn between the hole and the known geometry.
            v = (aim - origin) / max(1e-6, np.linalg.norm(aim - origin))
            w = (old_geom - origin) / max(1e-6, np.linalg.norm(old_geom - origin))
            for shift in (0.55, -0.55):
                pos = origin - 0.40 * zmid * (v + w) + shift * distance * a.world_to_camera[0, :3]
                off = a.world_to_camera[:, :3] @ (pos - optical_center(a))
                for blend in (0.30, 0.55):
                    av = (aim - pos) / np.linalg.norm(aim - pos)
                    bv = (old_geom - pos) / np.linalg.norm(old_geom - pos)
                    direction = (1 - blend) * av + blend * bv
                    for lens in (0.50, 0.72):
                        configs.append((off, pos + direction * zmid, lens))
    choice = None
    stats = []
    for offset, look, lens in configs:
        d, mat = side_pose(a, offset, look, lens)
        small = d.resized(128, 96)
        obs = render(original, small)
        _, xy, _zz, inside = point_lookup(small, pts)
        x, y = xy.T
        unknown = ~obs.supported[y, x]
        usable = inside & unknown
        relative_support = float(obs.supported.mean())
        overlap = float(weights[usable].sum() / weights.sum())
        left = pts - optical_center(a)
        right = pts - optical_center(d)
        stereo = np.linalg.norm(np.cross(left, right), axis=1) / np.maximum(
            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-8
        )
        value = float(np.sum(weights * usable * np.clip(stereo / 0.20, 0, 1)) / weights.sum())
        # Both a clear ray to the gap and some visible metric anchors are required.
        score = value * min(1.0, relative_support / 0.18)
        stats.append(
            {
                "offset_m": list(map(float, offset)),
                "lens_factor": lens,
                "score": score,
                "weighted_gap_fraction": overlap,
                "source_support": relative_support,
            }
        )
        if choice is None or score > choice[0]:
            choice = score, d, mat, len(stats) - 1
    return (
        choice[1],
        choice[2],
        {"aim_xyz_m": aim.tolist(), "focus_tile_xy": tile, "candidates": stats, "winner": choice[3]},
    )


def project_guide(a, za, color, holes_a, d, obs):
    guide = guide_image(obs, ~obs.supported)
    ok = holes_a & np.isfinite(za) & (za > 0.3)
    pts = optical_center(a) + a.rays()[ok] * za[ok, None]
    _, xy, z, inside = point_lookup(d, pts)
    ids = np.flatnonzero(inside & ~obs.supported[xy[:, 1], xy[:, 0]])
    ids = ids[np.argsort(z[ids], kind="stable")]
    pix = xy[ids]
    _, first = np.unique(pix[:, 1] * d.width + pix[:, 0], return_index=True)
    ids = ids[first]
    x, y = xy[ids].T
    guide[y, x] = np.rint(0.55 * color[ok][ids] + 0.45 * guide[y, x]).astype(np.uint8)
    return guide, len(ids)


def chosen_folder(folder):
    with (folder / "input.json").open() as f:
        plan = json.load(f)
    return (
        folder / "wide"
        if plan["side_anchor_pixels"] < 1280 or plan["candidates"][plan["winner"]]["score"] <= 0
        else folder
    )


def dense_training():
    from . import hypersim_commit_context as ctx
    from . import hypersim_layered_fusion as layered

    for record, (_, sp, s, i, prior, _) in zip(original_rows("train"), routes("training"), strict=True):
        prior.mkdir(parents=True, exist_ok=True)
        for j in range(3):
            for name in (f"view-{j}.npz", f"depth-{j}.npz", f"used-{j}.png"):
                link = prior / name
                if not link.exists():
                    link.symlink_to(record[3] / name)
        if not (prior / "ranking.npz").exists():
            layered.features(sp, s, i, prior, sample_train=False)
        ctx.extract(sp, s, i, prior, destination=prior / "context.npz")


def wait_for(path, wait):
    start = time.monotonic()
    while not path.exists():
        if not wait or time.monotonic() - start > 1200:
            raise FileNotFoundError(path)
        time.sleep(2)


def ranked_depths(parent="ranked", wait=False):
    import torch

    from . import hypersim_commit_learning as model
    from .hypersim_commit_routes import OUT as previous
    from .hypersim_commit_trace import frozen

    torch.set_num_threads(3)
    ck = previous / "anchored" / "ranker.pt"
    state = torch.load(ck, weights_only=True, map_location="cpu")
    if digest(ck) != json.loads((ck.parent / "validation.json").read_text())["checkpoint_sha256"] or state[
        "gate"
    ] != digest(bench.GATE):
        raise ValueError("Frozen selector or gate changed")
    old, _ = frozen()
    rank = model.module(model.N_INPUT, 1).eval()
    rank.load_state_dict(state["rank"])
    commit = model.module(model.N_INPUT + 7, 2).eval()
    commit.load_state_dict(state["commit"])
    q, risk = state["cutoffs"]["new"]
    for group, sp, s, i, prior, folder in routes(parent):
        location = prior / "context.npz" if parent == "training" else None
        if location is not None:
            wait_for(location, wait)
        with np.load(prior / "ranking.npz") as f:
            data = {k: f[k] for k in ("features", "depth", "allowed", "fixed")}
            y, x = f["y"], f["x"]
        z, score, hazard, _, valid = model.predict(
            data, model.extras(sp, s, i, location=location), old, rank, commit, True
        )["new_new"]
        keep = valid & (score >= q) & (hazard <= risk)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "selection.partial.npz"
        np.savez_compressed(tmp, y=y[keep], x=x[keep], z=z[keep], checkpoint=digest(ck))
        tmp.replace(folder / "selection.npz")


def ranked_parent(folder, cloud, a, color, guards, shape):
    with np.load(folder / "selection.npz") as f:
        depth = np.full(shape, np.nan, np.float32)
        depth[f["y"], f["x"]] = f["z"]
    if not np.isfinite(depth).any():
        return cloud, depth
    layer = initialize(a, color, depth, 1, 4, max_depth_m=200)
    return cloud.append(guard_old_views(layer, guards)), depth


def prepare(wide_only=False, parent="pair", wait=False):
    for group, sp, s, i, prior, folder in routes(parent):
        if parent == "training":
            wait_for(folder / "selection.npz", wait)
        if wide_only and chosen_folder(folder) == folder:
            continue
        source, sz, a, _b, cloud, pair, guards, color, fixed, _ = build_reference(sp, s, i, prior)
        if parent in ("ranked", "training"):
            pair, _ = ranked_parent(
                folder,
                cloud,
                a,
                color,
                [*guards, ("C", bench.cameras(s, i)[3][2], bench.read_condition(prior, 2)[0])],
                fixed.shape,
            )
        baseline = render(pair, a)
        hole = ~baseline.supported
        if not hole.any():
            raise ValueError(f"No residual for {s}/{i}")
        za = load_z(prior, 0)
        for wide in (True,) if wide_only else (False, True):
            if wide and chosen_folder(folder) == folder:
                break
            d, mat, details = choose_side(source, sz, a, hole, za, cloud, wide=wide)
            obs = render(cloud, d)
            guide, count = project_guide(a, za, color, hole, d, obs)
            dest = folder / "wide" if wide else folder
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dest / "view-0.npz",
                rgb=obs.rgb,
                depth=obs.depth,
                alpha=obs.alpha,
                supported=obs.supported,
                edit=~obs.supported,
                guide=guide,
                c2w=mat,
                k=d.intrinsic,
            )
            write_report(
                dest / "input.json",
                dict(
                    source_frame=i,
                    scene=s,
                    group=group,
                    **details,
                    condition_sha256=digest(dest / "view-0.npz"),
                    parent_holes=int(hole.sum()),
                    parent=parent,
                    transferred_pixels=count,
                    a_depth_missing=not bool(np.isfinite(za).any()),
                    side_anchor_pixels=int(obs.supported.sum()),
                ),
            )
            print(
                group,
                s,
                i,
                "holes",
                int(hole.sum()),
                "anchors",
                int(obs.supported.sum()),
                "offset",
                details["candidates"][details["winner"]]["offset_m"],
                flush=True,
            )


def ready(file, wait, wide_only=False, parent="pair"):
    for _, sp, s, i, _, folder in routes(parent):
        start = time.monotonic()
        while not (folder / "input.json").exists():
            if not wait or time.monotonic() - start > 1200:
                raise FileNotFoundError(folder / "input.json")
            time.sleep(2)
        actual = chosen_folder(folder)
        if wide_only and actual == folder:
            continue
        folder = actual
        while not (folder / file).exists():
            if not wait or time.monotonic() - start > 1200:
                raise FileNotFoundError(folder / file)
            time.sleep(2)
        yield sp, s, i, folder


def estimate(args):
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    model = DepthAnything3.from_pretrained(str(args.model), local_files_only=True).eval().to("cpu")
    inputs = {(sp, s, i): prior for _, sp, s, i, prior, _ in routes(args.parent)}
    for sp, s, i, folder in ready("generation.json", args.wait, args.wide_only, args.parent):
        prior = inputs[sp, s, i]
        meta = json.loads((folder / "generation.json").read_text())
        obs, edit, _ = bench.read_condition(folder, 0)
        with np.load(folder / "view-0.npz") as v:
            d = camera(v["k"], v["c2w"])
        image = folder / "used-0.png"
        rgb = read_rgb(image)
        if (
            meta["input_sha256"] != digest(folder / "input.json")
            or digest(image) != meta["rgb_sha256"][0]
            or not np.array_equal(rgb[~edit], obs.rgb[~edit])
        ):
            raise ValueError("Generation inputs or fixed RGB changed")
        raw, aux = estimate_one(model, rgb, d, with_aux=True)
        anchors = obs.supported & ~edit & np.isfinite(raw) & (raw > 0.1)
        scale = float(np.median(obs.depth[anchors] / raw[anchors])) if anchors.any() else np.nan
        z = np.where((aux["sky"] < 0.5) & (raw > 0.3), scale * raw, np.nan).astype(np.float32)
        np.savez_compressed(folder / "depth-0.npz", z=z, scale=scale, rgb_sha256=digest(image))
        if not np.isfinite(load_z(prior, 0)).any():
            # Metric DA3 on A supplies a second depth check when A has no scale anchors.
            # Its scale is not fitted to the side image that it will be checked against.
            _, _, _, cams = bench.cameras(s, i)
            path = prior / "used-0.png"
            raw, aux = estimate_one(model, read_rgb(path), cams[0], with_aux=True)
            np.savez_compressed(
                folder / "A-metric.npz",
                z=np.where((aux["sky"] < 0.5) & (raw > 0.3), raw, np.nan),
                rgb_sha256=digest(path),
            )
        print("depth", s, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dense-training", "ranked-depths", "prepare", "generate", "estimate"])
    p.add_argument("--parent", choices=["ranked", "pair", "training"], default="ranked")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--wide-only", action="store_true")
    p.add_argument("--model")
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    if args.stage == "dense-training":
        dense_training()
    elif args.stage == "ranked-depths":
        ranked_depths(args.parent, args.wait)
    elif args.stage == "prepare":
        prepare(args.wide_only, args.parent, args.wait)
    elif args.stage == "generate":
        bench.generate(args, ready("input.json", args.wait, args.wide_only, args.parent), view_count=1)
    else:
        estimate(args)

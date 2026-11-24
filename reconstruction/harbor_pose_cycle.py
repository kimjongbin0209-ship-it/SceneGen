"""Explore the mapped harbor, measure pose feedback, repair it, and replay an independent tour."""

import argparse
import shutil
import subprocess
from base64 import b64encode
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import harbor_outline_world as outline
from . import harbor_patrol_routes as walking
from . import harbor_wall_stereo as stereo
from . import pose_feedback as policy
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import composite_sky
from .harbor_learned_preview import PUBLIC, read
from .harbor_preview_fusion import compare
from .harbor_third_view import PLAN
from .hypersim_active_fusion import fuse
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY, Projection, guide_image
from .town_viewer import encode_world, write_viewer

ROOT = patrol.OUT
BASE = ROOT / "base"
AUDIT = ROOT / "walk"
SIZE = patrol.SIZE


def panorama():
    path = BASE / "sky-atlas.png"
    if path.exists():
        return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    _, skies, _ = patrol.initial()
    sites = read(ROOT / "plan.json")["stations"]
    for i, (name, p) in enumerate(sites[2:], 2):
        with np.load(BASE / f"{i:02d}-{name}" / "frame.npz") as f:
            skies.append((patrol.camera(p), f["rgb"], f["sky"]))
    h, w = 256, 512
    y, x = np.indices((h, w))
    yaw = 2 * np.pi * ((x + 0.5) / w - 0.5)
    pitch = np.pi * (0.5 - (y + 0.5) / h)
    rays = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(pitch), np.sin(yaw) * np.cos(pitch)], -1)
    rgba = np.zeros((h, w, 4), np.uint8)
    priority = np.full((h, w), -np.inf)
    for cam, color, mask in skies:
        proj = rays @ cam.world_to_camera[:, :3].T @ cam.intrinsic.T
        z = proj[..., 2]
        uv = proj[..., :2] / np.where(z[..., None] > 1e-6, z[..., None], 1)
        u, v = np.rint(uv).astype(int).transpose(2, 0, 1)
        ok = (z > priority) & (z > 0) & (u >= 0) & (v >= 0) & (u < cam.width) & (v < cam.height)
        u = u.clip(0, cam.width - 1)
        v = v.clip(0, cam.height - 1)
        ok &= mask[v, u]
        priority[ok] = z[ok]
        rgba[ok, :3] = color[v[ok], u[ok]]
        rgba[ok, 3] = 255
    cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return rgba


def sky_at(cam, atlas):
    rays = cam.rays()
    yaw = np.arctan2(rays[..., 2], rays[..., 0])
    pitch = np.arcsin((rays[..., 1] / np.linalg.norm(rays, axis=2)).clip(-1, 1))
    h, w = atlas.shape[:2]
    return atlas[
        ((0.5 - pitch / np.pi) * h).astype(int).clip(0, h - 1),
        ((0.5 + yaw / (2 * np.pi)) * w).astype(int) % w,
    ]


def observe(world, cam, atlas):
    obs = render(world, cam)
    rgba = sky_at(cam, atlas)
    return replace(obs, rgb=composite_sky(cam, obs, rgba)), rgba[..., 3] > 0


def audit():
    AUDIT.mkdir(exist_ok=True)
    world, _ = load_world(BASE / "world.npz")
    manifest = read(ROOT / "plan.json")
    atlas = panorama()
    walk = []
    for i, (name, pose) in enumerate(manifest["stations"]):
        p = [*pose[:2], (pose[2] + 45) % 360]
        cam = patrol.camera(p)
        obs, sky = observe(world, cam, atlas)
        holes = ~obs.supported & ~sky
        q = policy.query(world, cam)
        feedback = [
            float(q["obs"].supported.mean()),
            float((q["distance"] < 4).mean()) if len(q["distance"]) else 0.0,
        ]
        support = float(obs.supported.mean())
        score = float(holes.mean() * np.sqrt(support))
        walk.append(
            {
                "name": name,
                "pose": p,
                "raw_missing": int((~obs.supported).sum()),
                "non_sky_missing": int(holes.sum()),
                "support": support,
                "score": score,
                "feedback": feedback,
                "region": "spine" if i < 7 else "landmark" if i < 15 else "outer",
            }
        )
    targets = [
        max((r for r in walk if r["region"] == zone), key=lambda r: r["score"])
        for zone in ("spine", "landmark", "outer")
    ]
    write_report(
        AUDIT / "selection.json",
        {"world_sha256": digest(BASE / "world.npz"), "survey": walk, "targets": targets},
    )
    for name, p in manifest["inspection"]:
        cam = patrol.camera(p)
        obs, sky = observe(world, cam, atlas)
        np.savez_compressed(
            AUDIT / (name + ".npz"),
            rgb=obs.rgb,
            depth=obs.depth,
            alpha=obs.alpha,
            supported=obs.supported,
            sky=sky,
        )
    print(
        "baseline tour",
        len(manifest["inspection"]),
        "repair targets",
        [(r["name"], r["non_sky_missing"]) for r in targets],
        flush=True,
    )


def candidates(p, layout):
    q = patrol.camera(p)
    r = q.world_to_camera[0, [0, 2]]
    f = q.world_to_camera[2, [0, 2]]
    poses = []
    for lateral, forward in (
        (0.28, 0),
        (-0.28, 0),
        (0.60, 0),
        (-0.60, 0),
        (0.50, 0.30),
        (-0.50, 0.30),
        (0, 0.60),
        (0, -0.60),
        (1.20, 0),
        (-1.20, 0),
        (2.40, 0),
        (-2.40, 0),
        (0, 1.20),
        (0, -1.20),
    ):
        pos = np.array(p[:2]) + lateral * r + forward * f
        if walking.segment(layout, p[:2], pos):
            poses.extend([[*pos, (p[2] + angle) % 360] for angle in (0, -15, 15)])
    if not poses:
        raise ValueError("No walkable auxiliary camera for " + str(p))
    return poses


def select(world, target, layout, weights):
    q = policy.query(world, patrol.camera(target))
    poses = candidates(target, layout)
    cams = [policy.small(patrol.camera(p)) for p in poses]
    x = np.stack([policy.features(q, c, render(world, c)) for c in cams])
    fixed = policy.nearest_fixed(q, cams)
    scores = policy.scores(x, weights)
    return poses, fixed, int(np.argmax(scores)), scores


def prepare(args, world, poses, atlas):
    args.inputs.mkdir(parents=True, exist_ok=True)
    q = policy.query(world, patrol.camera(poses[0]))
    pts = np.concatenate([q["eye"] + q["rays"] * (q["hint"] * factor)[:, None] for factor in policy.FACTORS])
    cams = []
    masks = []
    records = []
    for i, p in enumerate(poses):
        cam = camera_at(*p, size=(512, 288))
        obs, sky = observe(world, cam, atlas)
        edit = ~obs.supported & ~sky
        guide = guide_image(replace(obs, supported=obs.supported | sky), edit)
        fname = args.inputs / f"view-{i}.npz"
        np.savez_compressed(
            fname,
            rgb=obs.rgb,
            depth=obs.depth,
            alpha=obs.alpha,
            supported=obs.supported,
            edit=edit,
            guide=guide,
            pose=p,
        )
        records.append({"pose": p, "edit_pixels": int(edit.sum()), "sha256": digest(fname)})
        cams.append(cam)
        masks.append(edit)
    grids, valid = stereo.latent_correspondences(cams, masks, pts)
    np.savez_compressed(args.inputs / "coupling.npz", grid=grids, valid=valid)
    write_report(
        args.inputs / "prepare.json",
        {
            "plan_sha256": digest(PLAN),
            "views": records,
            "coupling_sha256": digest(args.inputs / "coupling.npz"),
            "linked": valid.sum(axis=(1, 2)).tolist(),
        },
    )


def conservative_guard(layer, witnesses):
    """Upper-bound the raster footprint and keep every protected depth in front of a new splat."""
    if not len(layer):
        return layer
    var = np.linalg.eigvalsh(layer.covars)[:, -1]
    keep = np.ones(len(layer), bool)
    for cam, obs in witnesses:
        uv, z = cam.project(layer.means)
        ids = np.flatnonzero(keep & (z > 0.03) & (z < 200) & np.isfinite(uv).all(1))
        if not len(ids):
            continue
        center = uv[ids]
        depth = z[ids]
        k = cam.intrinsic
        slope = (center - k[:2, 2]) / np.diag(k)[:2]
        rad = np.ceil(
            3.34
            * np.sqrt(0.3 + var[ids] * (max(k[0, 0], k[1, 1]) / depth) ** 2 * (1 + (slope * slope).sum(1)))
            + 1
        )
        x, y = np.floor(center).T
        intersects = (x + rad >= 0) & (x - rad < cam.width) & (y + rad >= 0) & (y - rad < cam.height)
        bins = 2 ** np.ceil(np.log2(rad.clip(1, 1024))).astype(int)
        front = np.where(obs.supported, obs.depth + np.maximum(0.05, 0.025 * obs.depth), 0).astype(np.float32)
        for b in np.unique(bins[intersects]):
            js = np.flatnonzero(intersects & (bins == b))
            if b >= max(cam.width, cam.height):
                near = front.max()
            else:
                extrema = cv2.dilate(front, np.ones((2 * b + 1, 2 * b + 1), np.uint8))
                near = extrema[
                    y[js].astype(int).clip(0, cam.height - 1), x[js].astype(int).clip(0, cam.width - 1)
                ]
            keep[ids[js]] &= depth[js] > near
    return layer.take(keep)


def repair(arm):
    import torch

    from .harbor_layout_attention import LayoutBias

    torch.set_num_threads(4)
    plan = read(PLAN)
    layout = outline.outline(plan)
    world, _ = load_world(BASE / "world.npz")
    base = world
    atlas = panorama()
    weights = dict(np.load(policy.DATA / "pose-policy.npz"))
    manifest = read(ROOT / "plan.json")
    selection = read(AUDIT / "selection.json")
    if selection["world_sha256"] != digest(BASE / "world.npz"):
        raise ValueError("Base changed")
    out = ROOT / arm
    out.mkdir(exist_ok=True)
    policy_hash = digest(policy.DATA / "pose-policy.npz")
    parent_hash = selection["world_sha256"]
    records = []
    for i, rec in enumerate(selection["targets"]):
        folder = out / rec["name"]
        folder.mkdir(exist_ok=True)
        if (folder / "step.json").exists():
            entry = read(folder / "step.json")
            if (
                entry["world_sha256"] != digest(folder / "world.npz")
                or entry["parent_sha256"] != parent_hash
                or entry["policy_sha256"] != policy_hash
            ):
                raise ValueError("Repair changed")
            world = load_world(folder / "world.npz")[0]
            records.append(entry)
            parent_hash = entry["world_sha256"]
            continue
        p = rec["pose"]
        choices, fix, best, pred = select(base, p, layout, weights)
        chosen = fix if arm == "fixed" else best
        poses = [p, choices[chosen]]
        opts = SimpleNamespace(
            plan=PLAN, sdxl=PUBLIC / "sdxl-base-1.0", da3=PUBLIC / "DA3METRIC-LARGE", device="mps"
        )
        args = outline.arguments(folder, opts)
        if not (args.inputs / "prepare.json").exists():
            prepare(args, base, poses, atlas)
        info = read(args.inputs / "prepare.json")
        if info["views"][1]["pose"] != poses[1]:
            raise ValueError("Prepared pose changed")
        args.mode = "joint" if min(info["linked"]) else "independent"
        seed = 379800 + i

        def regional(pipe, views):
            return LayoutBias(
                pipe,
                plan["prompts"]["S01"],
                [outline.projected_layout(layout, v[0], regions=True) for v in views],
            )

        if arm == "learned" and chosen == fix and not args.output.exists():
            fixed_args = outline.arguments(ROOT / "fixed" / rec["name"], opts)
            if digest(fixed_args.inputs / "prepare.json") != digest(args.inputs / "prepare.json"):
                raise ValueError("Identical camera pair produced different conditions")
            fixed_gen = read(fixed_args.output / "generation.json")
            if fixed_gen["seed"] != seed or fixed_gen["mode"] != args.mode:
                raise ValueError("Unmatched paired control")
            shutil.copytree(fixed_args.output, args.output)
        if not (args.output / "generation.json").exists():
            stereo.generate(args, seed=seed, layout=regional)
        if not (args.generated / "depth-1.npz").exists():
            args.device = "cpu"
            torch.mps.empty_cache()
            stereo.estimate(args)
        _, views = stereo.read_views(args)
        colors = []
        zs = []
        scales = []
        for j, (cam, obs, edit, _) in enumerate(views):
            color = read_rgb(args.generated / f"used-{j}.png")
            with np.load(args.generated / f"depth-{j}.npz") as d:
                if d["rgb_sha256"].item() != digest(args.generated / f"used-{j}.png"):
                    raise ValueError("Depth provenance")
                raw = np.where((d["sky"] < 0.5) & (d["raw"] > 0.3), d["raw"], np.nan)
            scale, method, count = patrol.depth_scale(
                raw, cam, edit, obs, read(outline.OUT / "gauge.json")["scale"]
            )
            colors.append(color)
            zs.append(raw * scale)
            scales.append([scale, method, count])
        a, b = [v[0] for v in views]
        near = sorted(manifest["stations"], key=lambda s: np.linalg.norm(np.array(s[1][:2]) - p[:2]))[:3]
        guards = [(patrol.camera(s), render(world, patrol.camera(s))) for _, s in near]
        src, old = guards[0]
        z, color, stages = fuse(
            a,
            zs[0],
            colors[0],
            b,
            zs[1],
            colors[1],
            views[1][2],
            views[0][2],
            src,
            np.where(old.supported, old.depth, np.nan),
        )
        layer = world.take(slice(0, 0))
        if np.isfinite(z[1::2, 1::2]).any():
            layer = initialize(a, color, z, 2, 8, max_depth_m=200)
        proposed = len(layer)
        layer = conservative_guard(layer, guards + [(c, render(world, c)) for c in (a, b)])
        world = world.append(layer)
        save_world(folder / "world.npz", world, SKY)
        entry = {
            "name": rec["name"],
            "parent_sha256": parent_hash,
            "policy_sha256": policy_hash,
            "pose": p,
            "side": poses[1],
            "seed": seed,
            "choice": chosen,
            "fixed": fix,
            "learned": best,
            "candidates": len(choices),
            "scores": pred.tolist(),
            "depth_scales": scales,
            "stages": {k: int(m.sum()) for k, m in stages.items()},
            "proposed": proposed,
            "added": len(layer),
            "mode": args.mode,
            "world_sha256": digest(folder / "world.npz"),
        }
        write_report(folder / "step.json", entry)
        records.append(entry)
        parent_hash = entry["world_sha256"]
        print(arm, rec["name"], "added", len(layer), flush=True)
    save_world(out / "world.npz", world, SKY)
    write_report(
        out / "repairs.json",
        {
            "records": records,
            "gaussians": len(world),
            "policy_sha256": digest(policy.DATA / "pose-policy.npz"),
            "world_sha256": digest(out / "world.npz"),
        },
    )


def compare_tour(arm, manifest, atlas):
    cloud, _ = load_world(ROOT / arm / "world.npz")
    base, _ = load_world(BASE / "world.npz")
    if any(not np.array_equal(getattr(cloud, k)[: len(base)], v) for k, v in vars(base).items()):
        raise ValueError("Seed geometry or appearance changed")
    records = []
    frames = {}
    for name, p in manifest["inspection"]:
        cam = patrol.camera(p)
        with np.load(AUDIT / (name + ".npz")) as d:
            before = Projection(*(d[k] for k in ("rgb", "depth", "alpha", "supported")))
            sky = d["sky"]
        after, _ = observe(cloud, cam, atlas)
        record = compare(before, after)
        record.update(
            name=name,
            pose=p,
            non_sky_before=int((~before.supported & ~sky).sum()),
            non_sky_after=int((~after.supported & ~sky).sum()),
        )
        records.append(record)
        diff = ~before.supported & after.supported
        fg = (
            before.supported
            & after.supported
            & (before.depth - after.depth > np.maximum(0.05, 0.025 * before.depth))
        )
        overlay = after.rgb.copy()
        overlay[diff] = [37, 234, 120]
        overlay[fg] = [239, 65, 39]
        frames[name] = (before.rgb, after.rgb, overlay)
    counts = {key: sum(r[key] for r in records) for key in records[0] if key not in ("pose", "name")}
    return {
        "poses": records,
        "totals": counts,
        "views_with_fill": sum(r["new_support"] > 0 for r in records),
        "views_with_foreground": sum(r["new_foreground"] > 0 for r in records),
    }, frames


def viewer(manifest, promoted, guarded=False):
    plan = read(PLAN)
    layout = outline.outline(plan)
    cam = patrol.camera(manifest["stations"][0][1])
    sky = {
        "equirectangular": True,
        "png": "data:image/png;base64," + b64encode((BASE / "sky-atlas.png").read_bytes()).decode(),
    }
    scenes = {}
    labels = {"base": "학습 전", "fixed": "고정 카메라", "learned": "학습 카메라"}
    if guarded:
        labels.update({"fixed-guarded": "고정 · 전역 보호", "learned-guarded": "학습 · 전역 보호"})
    for arm, label in (
        ("fusion-ml", "학습 융합"),
        ("fusion-ml-protected", "학습 융합 · 보호"),
        ("fusion-geometry-control", "기하 보호만"),
    ):
        if (ROOT / arm / "world.npz").is_file():
            labels[arm] = label
    for arm in labels:
        scenes[arm] = encode_world(ROOT / arm / "world.npz")
        scenes[arm]["skyLayer"] = sky
    anchors = [s[1] for s in manifest["stations"][:7]]
    route = anchors + list(reversed(anchors[:-1]))
    times = list(range(0, len(route) * 2, 2))
    tours = walking.routes(plan)
    tracks = []
    for i, tour in enumerate(tours):
        n = len(tour["visits"])
        idx = np.linspace(0, n - 1, min(n, 5), dtype=int)
        tracks.append(
            {
                "name": "본토 탐방" if i == 0 else "동쪽 섬 탐방",
                "path": tour["path"],
                "inspection_seconds": [tour["visit_seconds"][j] for j in idx],
                "inspectionLabels": [tour["visits"][j] for j in idx],
            }
        )
    tracks.append(
        {
            "name": "부두 왕복",
            "path": [[t, *p] for t, p in zip(times, route, strict=True)],
            "inspection_seconds": [0, 6, 12, 24],
            "inspectionLabels": ["출발", "부두 중간", "부두 끝", "재방문"],
        }
    )
    targets = read(AUDIT / "selection.json")["targets"]
    aux = read(ROOT / "learned" / "repairs.json")["records"]
    stations = (
        manifest["stations"]
        + [[r["name"] + " · 보완 대상", r["pose"]] for r in targets]
        + [[r["name"] + " · 보조 카메라", r["side"]] for r in aux]
    )
    write_report(ROOT / "walking-routes.json", tours)
    write_viewer(
        {
            "title": "고대 항구 · 지도 탐색",
            "referenceGallery": "landmark-references/index.html"
            if (ROOT / "landmark-references/index.html").is_file()
            else None,
            "scenes": scenes,
            "sceneLabels": labels,
            "initialScene": "learned" if promoted else "base",
            "path": tracks[0]["path"],
            "tours": tracks,
            "stations": stations,
            "inspection_seconds": tracks[0]["inspection_seconds"],
            "inspectionLabels": tracks[0]["inspectionLabels"],
            "size": list(SIZE),
            "focal": cam.focal,
            "center": cam.intrinsic[:2, 2].tolist(),
            "eyeY": float(optical_center(cam)[1]),
            "ground_bounds_m": layout["bounds"],
            "sidewalks_m": layout["land"] + layout["quay"],
            "buildings": plan["map"]["buildings"],
            "mapTriangles": [],
            "mapFar": 200,
            "background": SKY,
            "farPlane": 200,
        },
        ROOT / "viewer.html",
    )


def replay(*, guarded=False):
    atlas = panorama()
    manifest = read(ROOT / "plan.json")
    tours = read(ROOT / "walking-routes.json")
    suffix = "-guarded" if guarded else ""
    clouds = {
        arm: load_world(ROOT / (arm + suffix if arm != "base" else arm) / "world.npz")[0]
        for arm in ("base", "fixed", "learned")
    }
    captions = (
        ("Base", "Fixed + global guard", "Learned + global guard")
        if guarded
        else ("Base", "Fixed side camera", "Learned side camera")
    )
    ledger = {}
    for target in read(AUDIT / "selection.json")["targets"]:
        cam = patrol.camera(target["pose"])
        obs = {arm: render(c, cam) for arm, c in clouds.items()}
        ledger[target["name"]] = {arm: compare(obs["base"], obs[arm]) for arm in ("fixed", "learned")}
    plan = read(PLAN)
    layout = outline.outline(plan)
    xmin, _, _, zmax = layout["bounds"]

    def pix(p):
        return (round((p[0] - xmin) * 9), round((zmax - p[1]) * 9))

    map_img = outline.draw_map(layout, [p[1] for p in manifest["stations"][:2]])
    for tour in tours:
        points = [pix(p[1:3]) for p in tour["path"]]
        cv2.polylines(map_img, [np.array(points, np.int32)], False, (28, 80, 73), 2, cv2.LINE_AA)
    for _, p in manifest["stations"]:
        cv2.circle(map_img, pix(p[:2]), 4, (252, 229, 161), -1, cv2.LINE_AA)
    save_rgb(ROOT / "walk-map.png", map_img)
    stamps = []
    size = (288, 162)
    width, height = 3 * size[0], 216
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "8",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(ROOT / ("walkthrough" + suffix + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for idx, tour in enumerate(tours):
            path = tour["path"]
            for t in np.linspace(0, path[-1][0], max(10, int(np.ceil(path[-1][0] / 1.3)))):
                p = walking.interpolate(path, t)
                cam = camera_at(*p, size=size)
                obs = {name: observe(world, cam, atlas)[0] for name, world in clouds.items()}
                frame = np.full((height, width, 3), 24, np.uint8)
                for j, arm in enumerate(("base", "fixed", "learned")):
                    x = j * size[0]
                    frame[26 : 26 + size[1], x : x + size[0]] = obs[arm].rgb
                    cv2.putText(
                        frame,
                        captions[j],
                        (x + 6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.49,
                        (232, 232, 232),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.putText(
                    frame,
                    f"{'Mainland' if idx == 0 else 'Eastern island'}   x {p[0]:.2f} m   z {p[1]:.2f} m   yaw {p[2]:.1f} deg   route {t:.1f} s",
                    (7, 207),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.47,
                    (222, 222, 222),
                    1,
                    cv2.LINE_AA,
                )
                proc.stdin.write(frame.tobytes())
                stamps.append(
                    {
                        "component": idx,
                        "seconds": float(t),
                        "pose": p,
                        **{arm: compare(obs["base"], obs[arm]) for arm in ("fixed", "learned")},
                    }
                )
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Walkthrough video encoding failed")
    write_report(
        ROOT / ("replay" + suffix + ".json"),
        {"repair_targets": ledger, "video_size": list(size), "frames": stamps},
    )
    print("Replayed", len(stamps), "moving poses", flush=True)


def report():
    manifest = read(ROOT / "plan.json")
    atlas = panorama()
    results = {}
    frames = {}
    for arm in ("fixed", "learned"):
        results[arm], frames[arm] = compare_tour(arm, manifest, atlas)
    chosen = list(
        dict.fromkeys(
            [
                max(results["learned"]["poses"], key=lambda r: r["new_support"])["name"],
                max(results["learned"]["poses"], key=lambda r: r["new_foreground"])["name"],
                max(results["fixed"]["poses"], key=lambda r: r["new_support"])["name"],
                "E1",
            ]
        )
    )
    rows = []
    for name in chosen:
        a = frames["fixed"][name]
        b = frames["learned"][name]
        row = np.hstack(
            [cv2.resize(img, (224, 126), interpolation=cv2.INTER_AREA) for img in (a[0], a[1], b[1], b[2])]
        )
        title = np.full((22, row.shape[1], 3), 29, np.uint8)
        cv2.putText(title, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA)
        rows.extend([title, row])
    header = np.full((30, 896, 3), 23, np.uint8)
    for i, s in enumerate(("Base", "Fixed camera", "Learned camera", "Gain (green) / front (red)")):
        cv2.putText(
            header, s, (i * 224 + 4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (242, 242, 242), 1, cv2.LINE_AA
        )
    save_rgb(ROOT / "tour-comparison.png", np.vstack([header, *rows]))
    test = read(policy.DATA / "evaluation.json")["test"]
    benchmark_ok = all(
        v["learned"]["correct_novel"] > v["fixed"]["correct_novel"]
        and v["learned"]["foreground_conflict"] <= v["fixed"]["foreground_conflict"]
        for v in test.values()
    )
    fixed = results["fixed"]["totals"]
    learned = results["learned"]["totals"]
    harbor_ok = (
        learned["non_sky_after"] < fixed["non_sky_after"]
        and learned["new_foreground"] <= fixed["new_foreground"]
        and learned["lost_support"] == 0
    )
    archive = read(policy.DATA / "original-fusion-gate.json")
    gate_ok = all(all(archive[name]["passed"].values()) for name in ("validation", "test"))
    promoted = benchmark_ok and harbor_ok and gate_ok
    write_report(
        ROOT / "comparison.json",
        dict(
            size=list(SIZE),
            views=len(manifest["inspection"]),
            promotion={
                "pose_feasibility_passed": benchmark_ok,
                "archived_fusion_gate_passed": gate_ok,
                "harbor_passed": harbor_ok,
                "promoted": promoted,
            },
            total_rays=len(manifest["inspection"]) * np.prod(SIZE).item(),
            **results,
        ),
    )
    viewer(manifest, promoted, guarded=(ROOT / "global-guard.json").exists())
    replay()
    print({k: v["totals"] for k, v in results.items()}, flush=True)


def guard_tour():
    """Replay the same proposals against a panorama of prior rays at each surveyed location."""
    manifest = read(ROOT / "plan.json")
    base, _ = load_world(BASE / "world.npz")
    layers = {}
    for arm in ("fixed", "learned"):
        cloud, _ = load_world(ROOT / arm / "world.npz")
        layers[arm] = cloud.take(slice(len(base), None))
    witnesses = []
    for name, p in manifest["stations"]:
        for turn in range(0, 360, 60):
            witnesses.append([name, [*p[:2], (p[2] + turn) % 360]])
    for i, tour in enumerate(walking.routes(read(PLAN))):
        for t in np.arange(1.5, tour["path"][-1][0], 3.0):
            witnesses.append([f"walk-{i}-{t:.1f}", walking.interpolate(tour["path"], t)])

    def pose_id(p):
        return tuple(np.round([p[0], p[1], p[2] % 360], 5))

    if {pose_id(p) for _, p in witnesses} & {pose_id(p) for _, p in manifest["inspection"]}:
        raise ValueError("Survey cameras overlap inspection cameras")
    counts = {arm: len(layer) for arm, layer in layers.items()}
    trajectory = []
    for name, pose in witnesses:
        cam = patrol.camera(pose)
        obs = render(base, cam)
        for arm, new in layers.items():
            layers[arm] = conservative_guard(new, [(cam, obs)])
        trajectory.append(
            {"name": name, "pose": pose, "remaining": {arm: len(new) for arm, new in layers.items()}}
        )
    atlas = panorama()
    comparisons = {}
    frame_maps = {}
    for arm, new in layers.items():
        out = ROOT / (arm + "-guarded")
        out.mkdir(exist_ok=True)
        save_world(out / "world.npz", base.append(new), SKY)
        comparisons[arm], frame_maps[arm] = compare_tour(arm + "-guarded", manifest, atlas)
    rows = []
    order = sorted(comparisons["learned"]["poses"], key=lambda r: -r["new_support"])
    examples = list(dict.fromkeys([r["name"] for r in order[:3]] + [manifest["inspection"][0][0]]))
    for name in examples:
        if name not in frame_maps["learned"]:
            continue
        orig, after, delta = frame_maps["learned"][name]
        row = np.hstack(
            [cv2.resize(im, (288, 162), interpolation=cv2.INTER_AREA) for im in (orig, after, delta)]
        )
        header = np.full((22, row.shape[1], 3), 25, np.uint8)
        cv2.putText(header, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
        rows.extend([header, row])
    if rows:
        save_rgb(ROOT / "guarded-comparison.png", np.vstack(rows))
    write_report(
        ROOT / "global-guard.json",
        {
            "survey_poses": len(witnesses),
            "initial_proposals": counts,
            "accepted": {arm: len(new) for arm, new in layers.items()},
            "survey": trajectory,
            "inspection": comparisons,
        },
    )
    viewer(manifest, False, guarded=True)
    replay(guarded=True)
    print("guarded", {k: v["totals"] for k, v in comparisons.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["audit", "fixed", "learned", "report", "guard"])
    stage = p.parse_args().stage
    if stage == "audit":
        audit()
    elif stage == "guard":
        guard_tour()
    elif stage == "report":
        report()
    else:
        repair(stage)

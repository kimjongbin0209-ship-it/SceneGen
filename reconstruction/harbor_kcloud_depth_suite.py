"""Replay trained depth heads and compare registered depths on KCLOUD, with fixed RGB."""

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .cuda import Renderer
from .harbor_kcloud_placement import IDS, camera, native_sky, optimize, screen
from .harbor_metric_depth import ARMS, Correction, inputs, scores
from .harbor_outline_world import ground_scale
from .harbor_pose_sampling import checksum, write_record
from .lucid_da2 import MetricDepth
from .lucid_station_world import fit_depth
from .lucid_world import align, empty, new_layer, protect
from .re10k import estimate_one


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def load_heads(root):
    result = {}
    for name in ARMS:
        head = Correction()
        head.load_state_dict(
            torch.load(root / (name + ".pt"), map_location="cpu", weights_only=True)
        )
        result[name] = head.eval().to("cuda")
    return result


def correct(head, rgb, z, k):
    with torch.inference_mode():
        log_delta = head(inputs(rgb, z, k)[None].to("cuda"))[0, 0].cpu().numpy()
    return z * np.exp(
        cv2.resize(log_delta, z.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    )


def estimator(name, args):
    if name.startswith("da2"):
        dom = name.split("-")[1]
        return MetricDepth(dom.title(), "cuda", args.models / name)
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3.from_pretrained(str(args.da3)).eval().to("cuda")


def predict(name, model, rgb, cam):
    if name.startswith("da2"):
        return model.estimate(rgb)[0]
    return estimate_one(model, rgb, cam)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["scene"], row["zoom"], row["arm"])].append(row)
    return [
        dict(
            split=split,
            scene=scene,
            zoom=zoom,
            arm=arm,
            frames=len(v),
            pixels=sum(x["pixels"] for x in v),
            **{k: float(np.mean([x["scores"][k] for x in v])) for k in v[0]["scores"]},
        )
        for (split, scene, zoom, arm), v in sorted(groups.items())
    ]


def hypersim(args):
    from dataclasses import replace

    root = args.benchmark
    protocol = json.loads((root / "protocol.json").read_text())
    paths = []
    for split in ("validation", "test"):
        dirs = sorted((root / "observations" / split).glob("*"))
        if {d.name for d in dirs} != set(protocol["split"][split]):
            raise ValueError("Wrong benchmark scene split")
        for path in sorted((root / "observations" / split).glob("*/*.npz")):
            paths.append((split, path, checksum(path)))
    if (
        len(paths) != len({(s, p.parent.name, p.name) for s, p, h in paths})
        or not paths
    ):
        raise ValueError("Invalid Hypersim frame list")
    heads = load_heads(root)
    rows = []
    predictions = defaultdict(dict)
    # Crop and intrinsics are fixed for every method. Target RGB is a real observation.
    for name in ("da2-outdoor", "da2-indoor", "da3-metric"):
        model = estimator(name, args)
        for split, path, signature in paths:
            with np.load(path) as data:
                rgb, k, ztrue, zoom = (
                    data["rgb"],
                    data["K"],
                    data["truth"],
                    float(data["zoom"]),
                )
            # DA2 Outdoor corrections use all zooms; estimator comparison uses native zoom.
            if name != "da2-outdoor" and zoom != 1.0:
                continue
            cam = replace(
                camera((0, 0, 0)).resized(rgb.shape[1], rgb.shape[0]), intrinsic=k
            )
            raw = predict(name, model, rgb, cam)
            variants = {name: raw}
            if name == "da2-outdoor":
                variants.update(
                    {arm: correct(head, rgb, raw, k) for arm, head in heads.items()}
                )
            predictions[path].update(variants)
        del model
        cleanup()
        print("Hypersim", name, flush=True)
    for split, path, signature in paths:
        with np.load(path) as data:
            ztrue, zoom = data["truth"], float(data["zoom"])
        variants = predictions.pop(path)
        mask = np.isfinite(ztrue) & (ztrue > 0.2) & (ztrue < 80)
        for values in variants.values():
            mask &= np.isfinite(values) & (values > 0)
        for arm, pred in variants.items():
            rows.append(
                {
                    "split": split,
                    "scene": path.parent.name,
                    "frame": path.name,
                    "source_sha256": signature,
                    "zoom": zoom,
                    "arm": arm,
                    "pixels": int(mask.sum()),
                    "scores": scores(pred[mask], ztrue[mask]),
                }
            )
    write_record(args.output / "hypersim-frames.json", rows)
    write_record(args.output / "hypersim.json", summarize(rows))


def fit_one(method, cam, raw, obs, rgb):
    if method == "raw":
        return raw, {}
    if method == "ground":
        factor, info = ground_scale(cam, raw)
        return raw * factor, dict(scale=factor, **info)
    if method in ("scale", "seam"):
        aligned, scaled, info = align(raw, cam, obs, obs.supported, fallback=1.0)
        return (scaled if method == "scale" else aligned), info
    consistent = obs.supported.copy()
    if method == "color_fit":
        consistent &= np.abs(obs.rgb.astype("f4") - rgb).mean(-1) < 20
    return fit_depth(raw, obs.depth, consistent)


def replay(name, zs, method, cams, images, renderer, edit):
    cloud = empty()
    prior = []
    trace = []
    for i, (cam, im, raw) in enumerate(zip(cams[:-1], images[:-1], zs, strict=True)):
        obs = screen(renderer, cloud, cam)
        raw = np.where(~native_sky(im) & (raw > 0.15) & (raw < 160), raw, np.nan)
        z, info = fit_one(method, cam, raw, obs, im)
        layer = new_layer(cam, im, z, ~obs.supported, i)
        kept = protect(layer, list(zip(cams[:i], prior, strict=True)))
        prior.append(z)
        cloud = cloud.append(kept)
        trace.append({"candidates": len(layer), "added": len(kept), "alignment": info})
        if i == 1:
            previous = [screen(renderer, cloud, c) for c in cams[:2]]
    centers = cloud.means.copy()
    optimize(
        cloud,
        renderer,
        cams[:-1],
        images[:-1],
        depth_targets=prior if method.startswith("xyz_") else None,
        learn_xyz=method == "xyz_on",
    )
    moved = np.linalg.norm(cloud.means - centers, axis=1)
    guards = []
    for c, old in zip(cams[:2], previous, strict=True):
        now = screen(renderer, cloud, c)
        lost = old.supported & ~now.supported
        front = (
            old.supported
            & now.supported
            & (now.depth < old.depth - np.maximum(0.05, 0.025 * old.depth))
        )
        guards.append(np.stack((old.supported, front, lost)))
    guards = np.concatenate(guards, axis=-1)
    res = screen(renderer, cloud, cams[-1])
    wall = ~native_sky(images[-1])
    keep = res.supported & wall
    err = np.abs(images[-1].astype("f4") - res.rgb).mean(2) / 255.0
    valid = keep & edit

    def sumerr(mask):
        return float(err[mask].mean()) if mask.any() else None

    return (
        {
            "arm": name,
            "alignment": method,
            "gaussians": len(cloud),
            "centers_moved": int((moved > 1.0e-6).sum()),
            "max_move_m": float(moved.max()),
            "previous_supported": int(guards[0].sum()),
            "previous_lost": int(guards[2].sum()),
            "newly_in_front": int(guards[1].sum()),
            "source_steps": trace,
            "support": int(keep.sum()),
            "denominator": int(wall.sum()),
            "fresh_support": int(valid.sum()),
            "fresh_denominator": int((wall & edit).sum()),
            "fresh_rgb_mae": sumerr(valid),
            "supported_rgb_mae": sumerr(keep),
        },
        keep,
        err,
        guards,
    )


def track_depths(cams, images, raws, *, require_depth=True):
    from .harbor_native_world import mutual_tracks
    from .harbor_surface_fusion import sample, surface_scales

    records = [
        {"cam": c, "rgb": im, "z": z, "sky": native_sky(im)}
        for c, im, z in zip(cams, images, raws, strict=True)
    ]
    totals = [np.zeros_like(z) for z in raws]
    hits = [np.zeros_like(z) for z in raws]
    ratios = [[] for _ in raws]
    trace = []
    for a, b in ((0, 2), (1, 2)):
        xyz, stats = mutual_tracks(records[a], records[b], require_depth=require_depth)
        stats.update(pair=[IDS[a], IDS[b]], local_supported=0)
        trace.append(stats)
        if not len(xyz):
            continue
        projects = [cams[i].project(xyz) for i in (a, b)]
        uv = np.stack([v[0] for v in projects], axis=1)
        log_ratio = np.column_stack(
            [
                np.log(z / sample(raws[i], xy))
                for i, (xy, z) in zip((a, b), projects, strict=True)
            ]
        )
        inside = np.isfinite(log_ratio).all(1) & (uv >= 0).all(axis=(1, 2))
        for side, i in enumerate((a, b)):
            inside &= (uv[:, side] < [cams[i].width - 1, cams[i].height - 1]).all(1)
        xyz, uv, log_ratio = xyz[inside], uv[inside], log_ratio[inside]
        factors, _ = surface_scales(xyz, uv, log_ratio)
        valid = np.isfinite(factors).all(1)
        stats["local_supported"] = int(valid.sum())
        stats["triangulated_over_raw_median"] = (
            np.exp(np.median(log_ratio, axis=0)).tolist() if len(log_ratio) else []
        )
        for side, i in enumerate((a, b)):
            ratios[i].extend(log_ratio[:, side])
            for (u, v), f in zip(uv[valid, side], factors[valid, side], strict=True):
                x, y = np.rint([u, v]).astype(int)
                y0, y1 = max(0, y - 5), min(raws[i].shape[0], y + 6)
                x0, x1 = max(0, x - 5), min(raws[i].shape[1], x + 6)
                patch = np.s_[y0:y1, x0:x1]
                same = np.abs(raws[i][patch] / raws[i][y, x] - 1) < 0.08
                totals[i][patch] += same * np.log(f)
                hits[i][patch] += same
    local = [
        z * np.exp(t / np.maximum(n, 1))
        for z, t, n in zip(raws, totals, hits, strict=True)
    ]
    global_z = [
        z * np.exp(np.median(v)) if len(v) >= 6 else z
        for z, v in zip(raws, ratios, strict=True)
    ]
    return local, global_z, trace


def harbor(args):
    from .dl3dv_posed_depth import Observation, base_depths, load_base

    world = args.world
    rows = [json.loads((world / (k + ".json")).read_text()) for k in IDS]
    cams = [camera(r["pose"]) for r in rows]
    images = []
    native = []
    raws = []
    variants = {}
    for row, cam in zip(rows, cams, strict=True):
        name = row["id"]
        path = world / (name + ".png")
        if checksum(path) != row["sha256"]:
            raise ValueError("RGB mismatch " + name)
        native.append(np.asarray(Image.open(path).convert("RGB")))
        with np.load(world / (name + "-rgbd.npz")) as d:
            if str(d["source"]) != row["sha256"] or not np.allclose(
                d["W2C"], cam.world_to_camera
            ):
                raise ValueError("RGB-D mismatch")
            images.append(d["rgb"])
            raws.append(d["raw"])
    # The fourth frame is excluded from all depth fits, fusion, and appearance optimization.
    variants["da2-outdoor"] = raws[:3]
    variants["track-local"], variants["track-global"], tracks = track_depths(
        cams[:3], images[:3], raws[:3]
    )
    variants["reproject-local"], variants["reproject-global"], unfiltered = (
        track_depths(cams[:3], images[:3], raws[:3], require_depth=False)
    )
    write_record(
        args.output / "tracks.json",
        {"depth_checked": tracks, "reproject_only": unfiltered},
    )
    for arm, head in load_heads(args.benchmark).items():
        variants[arm] = [
            correct(head, im, z, cam.intrinsic)
            for im, z, cam in zip(images[:3], raws[:3], cams[:3], strict=True)
        ]
    del head
    cleanup()
    for name in ("da2-indoor", "da3-metric"):
        model = estimator(name, args)
        variants[name] = []
        for im, cam in zip(native[:3], cams[:3], strict=True):
            pred = predict(name, model, im, cam.resized(im.shape[1], im.shape[0]))
            variants[name].append(
                cv2.resize(
                    pred, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST_EXACT
                )
            )
        del model
        cleanup()
    model = load_base(str(args.da3base))
    pairs = [
        Observation(im, c, np.ones(im.shape[:2], bool))
        for im, c in zip(images[:3], cams[:3], strict=True)
    ]
    # One metric gauge per jointly inferred group, supplied exclusively by source DA2.
    # DA3-Base is relative. A same-center pair alone has no translation baseline.
    for name, groups in [
        ("base-mono", [[0], [1], [2]]),
        ("base-pose2", [[0, 2], [1, 2]]),
        ("base-pose3", [[0, 1, 2]]),
    ]:
        resolved = {}
        for ids in groups:
            d = base_depths(
                model, [pairs[i] for i in ids], pose_conditioned=len(ids) > 1
            )
            ratios = []
            for i, di in zip(ids, d, strict=True):
                ok = (
                    np.isfinite(di)
                    & (di > 0.01)
                    & (raws[i] > 0.2)
                    & ~native_sky(images[i])
                )
                ratios.append(raws[i][ok] / di[ok])
            s = float(np.median(np.concatenate(ratios)))
            for i, di in zip(ids, d, strict=True):
                resolved.setdefault(i, di * s)
        variants[name] = [resolved[i] for i in range(3)]
    del model
    cleanup()
    edit = (
        np.asarray(
            Image.open(world / (IDS[-1] + "-edit.png")).resize(
                (cams[-1].width, cams[-1].height), Image.Resampling.NEAREST
            )
        )
        > 0
    )
    renderer = Renderer(200)
    from .town import load_world
    from .town_depth import render_depths

    saved, _ = load_world(world / "world.npz")
    readings = []
    for cam, r, ref in zip(cams, rows, raws, strict=True):
        _, alpha, _, ds, stats = render_depths(saved, cam, renderer, True)
        stable = (alpha >= 0.8) & np.isfinite(ref) & (ref > 0.2)
        for d in ds.values():
            stable &= np.isfinite(d) & (d > 0.2)
        readings.append(
            {
                "id": r["id"],
                "rays": int(stable.sum()),
                "stats": stats,
                "against_source_DA2": {
                    k: scores(z[stable], ref[stable]) for k, z in ds.items()
                },
            }
        )
    write_record(args.output / "raster-depth.json", readings)
    table = []
    masks = []
    errors = []
    guard_maps = []
    for name, zs in variants.items():
        for method in (
            (
                "raw",
                "fit",
                "ground",
                "scale",
                "seam",
                "color_fit",
                "xyz_fixed",
                "xyz_on",
            )
            if name == "da2-outdoor"
            else ("raw", "fit")
        ):
            row, mask, err, guards = replay(
                name, zs, method, cams, images, renderer, edit
            )
            table.append(row)
            masks.append(mask)
            errors.append(err)
            guard_maps.append(guards)
            print("harbor", name, method, row["support"], flush=True)
    common = np.logical_and.reduce(masks)
    old_common = np.logical_and.reduce([g[0] for g in guard_maps])
    for row, err, guards in zip(table, errors, guard_maps, strict=True):
        row["common_previous_supported"] = int(old_common.sum())
        row["common_newly_in_front"] = int((old_common & guards[1]).sum())
        row["common_previous_lost"] = int((old_common & guards[2]).sum())
        row["common_support"] = int(common.sum())
        row["common_rgb_mae"] = float(err[common].mean()) if common.any() else None
    write_record(
        args.output / "harbor.json",
        {
            "source": IDS[:3],
            "held_out": IDS[-1],
            "hashes": [r["sha256"] for r in rows],
            "gaussian_stride": 3,
            "common_optimizer_steps": 32,
            "alpha_threshold": 0.8,
            "arms": table,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("hypersim", "harbor"))
    for k in ("world", "benchmark", "models", "da3", "da3base", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("One KCLOUD CUDA device required")
    tag = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "checkpoint_sha256": {
            str(p): checksum(p)
            for p in [
                args.da3 / "model.safetensors",
                args.da3base / "model.safetensors",
                *[args.benchmark / (n + ".pt") for n in ARMS],
                *[
                    args.models / n / "model.safetensors"
                    for n in ("da2-outdoor", "da2-indoor")
                ],
            ]
        },
        "code_sha256": checksum(Path(__file__)),
        "device": "cuda",
    }
    write_record(args.output / (args.stage + "-backend.json"), tag)
    (hypersim if args.stage == "hypersim" else harbor)(args)

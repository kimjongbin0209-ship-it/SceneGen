"""Fuse fresh native pose references into a shared harbor Gaussian world and render it."""

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import harbor_map_patrol as patrol
from . import lucid_bake, lucid_reference_fusion, lucid_world
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import Cloud, interior, pixels_at
from .harbor_camera_coverage import PLAN
from .harbor_dense_capture import DIRECTIONS, write_json
from .harbor_patrol_routes import interpolate
from .harbor_pose_rgbd import REFS, read_schedule, validate_reference
from .keyframe_mask import optical_center
from .lucid_station_world import pan_depth
from .town import load_world, save_world
from .town_memory import SKY
from .town_viewer import encode_world, write_viewer


def read_views(refs, rows, backend):
    root = refs / "world"
    weights = json.loads((root / "depth-model.json").read_text())["weights_sha256"]
    images, raw, cams, sources = [], [], [], []
    for row in rows:
        record = validate_reference(refs, row, backend)
        cam = patrol.camera(row["pose"])
        with np.load(root / "rgbd" / (row["id"] + ".npz")) as f:
            if (
                str(f["source"]) != record["sha256"]
                or str(f["weights"]) != weights
                or not np.array_equal(f["pose"], row["pose"])
                or not np.allclose(f["K"], cam.intrinsic)
                or not np.allclose(f["W2C"], cam.world_to_camera)
            ):
                raise ValueError("RGB-D calibration mismatch at " + row["id"])
            z = f["raw"]
            raw.append(np.where(~f["sky"] & (z > 0.1) & (z < 200), z, np.nan))
            images.append(f["rgb"])
        sources.append(record["sha256"])
        cams.append(cam)
    if len(set(sources)) != len(rows):
        raise ValueError("Repeated native reference")
    return cams, images, raw, sources


def neighbors(rows):
    # Same eight-nearest translated stations / 11 m radius as the dense harbor bank.
    # Make the pairs symmetric for global scale fitting.
    centers = np.array([r["pose"][:2] for r in rows[::DIRECTIONS]])
    links = [{i} for i in range(len(centers))]
    for i, center in enumerate(centers):
        dist = np.linalg.norm(centers - center, axis=1)
        near = [j for j in np.argsort(dist, kind="stable") if 0.7 < dist[j] <= 11][:8]
        links[i].update(near)
        for j in near:
            links[j].add(i)
    return [
        sorted(
            s * DIRECTIONS + k
            for s in links[i // DIRECTIONS]
            for k in range(DIRECTIONS)
        )
        for i in range(len(rows))
    ]


def fuse(rows, cams, images, raw):
    near = neighbors(rows)
    audit = {}
    scales, _, constraints = lucid_reference_fusion.gauges(
        rows, cams, images, raw, audit=audit, neighboring=near
    )
    depths = [
        np.where(interior(z), z * scale, np.nan).astype("f4")
        for z, scale in zip(raw, scales, strict=True)
    ]
    layers, scores, stats = [], [], []
    for i, row in enumerate(rows):
        cam, image, z = cams[i], images[i], depths[i]
        layer = lucid_world.new_layer(cam, image, z, np.isfinite(z), i)
        indices = near[i]
        cameras, other_rows, colors, measured = (
            [items[j] for j in indices] for items in (cams, rows, images, depths)
        )
        agree, conflict, seen, pan = lucid_reference_fusion.evidence(
            indices.index(i), layer, cameras, other_rows, colors, measured
        )
        supported = (agree > 0) & (agree >= conflict)
        fallback = (conflict == 0) & (pan | (seen == 0))
        # A second heading at one position cannot supply independent parallax.
        # Keep uncorroborated rays already owned by the earlier heading only once.
        first = i - (i % DIRECTIONS)
        if first != i:
            previous = [(cams[j], images[j], depths[j]) for j in range(first, i)]
            prior, _ = pan_depth(cam, previous)
            uv, _ = cam.project(layer.means)
            xy, inside = pixels_at(uv, cam)
            fallback &= inside & ~np.isfinite(prior[xy[:, 1], xy[:, 0]])
        keep = supported | fallback
        layers.append(layer.take(keep))
        scores.append((agree * 4 + pan.astype(int) - conflict)[keep])
        stats.append(
            {
                "id": row["id"],
                "scale": float(scales[i]),
                "candidates": len(layer),
                "translated_supported": int(supported.sum()),
                "accepted": int(keep.sum()),
            }
        )
    cloud = Cloud(
        *(
            np.concatenate([getattr(layer, field) for layer in layers])
            for field in Cloud.__dataclass_fields__
        )
    )
    if not len(cloud):
        raise ValueError("No registered surface")
    order = np.argsort(-np.concatenate(scores), kind="stable")
    voxel = np.floor(cloud.means[order] / 0.07).astype("i4")
    _, chosen = np.unique(voxel, axis=0, return_index=True)
    return cloud.take(np.sort(order[chosen])), {
        "gauges": audit,
        "constraints": len(constraints),
        "frames": stats,
        "before_voxel": len(cloud),
    }


def tours_for(rows, final):
    first = rows[0]["pose"]
    if len(rows) > DIRECTIONS:
        from .harbor_patrol_routes import routes

        sites = [(r["id"], r["pose"]) for r in rows[::DIRECTIONS]]
        tours = []
        for r in routes(patrol.read(PLAN), sites):
            path = r["path"]
            if len(path) == 1:
                _, x, z, yaw = path[0]
                path = [path[0], [2.0, x, z, yaw + 45]]
            tours.append(
                {
                    "name": f"항구 탐방 {len(tours) + 1}",
                    "path": path,
                    "inspection_seconds": r["visit_seconds"],
                    "inspectionLabels": r["visits"],
                }
            )
    else:
        # A short on-foot approach to the first camera, followed by a turn.
        from .harbor_patrol_routes import segment

        layout = patrol.outline.outline(patrol.read(PLAN))
        a = np.deg2rad(first[2])
        step = 0.18 * np.array([np.cos(a), np.sin(a)])
        xy = first[:2] - step
        if not segment(layout, first[:2], xy):
            xy = first[:2]
        tours = [
            {
                "name": "첫 위치 미리보기",
                "path": [
                    [0, *first],
                    [1, *xy, first[2] + 12],
                    [2, *first[:2], rows[1]["pose"][2]],
                ],
                "inspection_seconds": [0, 1, 2],
                "inspectionLabels": [rows[0]["id"], "중간 시점", rows[1]["id"]],
            }
        ]
    return tours


def publish(out, refs, rows, final, tours):
    scene, _ = load_world(out / "world.npz")
    if not len(scene) or not all(np.isfinite(x).all() for x in vars(scene).values()):
        raise ValueError("Invalid saved Gaussian world")
    first = rows[0]["pose"]
    route = tours[0]
    cam = patrol.camera(first).resized(768, 432)
    m = patrol.read(PLAN)["map"]
    label = "항구 월드" if final else f"항구 미리보기 · {len(rows)}/1,024뷰"
    payload = {
        "title": label,
        "initialScene": "harbor",
        "scenes": {"harbor": encode_world(out / "world.npz")},
        "sceneLabels": {"harbor": label},
        "stationLinks": True,
        "stations": [[r["id"], r["pose"]] for r in rows],
        "initialStation": rows[0]["id"],
        "referenceGallery": os.path.relpath(refs / "index.html", out),
        **route,
        "tours": tours,
        "size": [cam.width, cam.height],
        "focal": cam.focal,
        "center": cam.intrinsic[:2, 2].tolist(),
        "eyeY": float(optical_center(cam)[1]),
        "ground_bounds_m": m["ground_bounds_m"],
        "sidewalks_m": m["land_m"] + m["sidewalks_m"],
        "buildings": m["buildings"],
        "mapTriangles": [],
        "mapFar": 200,
        "farPlane": 200,
        "background": list(SKY),
    }
    viewer = out / "viewer.partial.html"
    write_viewer(payload, viewer)
    viewer.replace(out / "viewer.html")
    # Render an excerpt from the saved world, including off-reference camera poses.
    fps = 8
    duration = min(4.0, route["path"][-1][0])
    # In multi-station clips, include the arrival at the next physical camera.
    # The interactive viewer retains the full route and original walking speed.
    clip_end = (
        route["inspection_seconds"][1]
        if len(rows) > DIRECTIONS and len(route["inspection_seconds"]) > 1
        else duration
    )
    frames = []
    movie = out / "walk.partial.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "384x216",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for t in np.linspace(0, clip_end, round(fps * duration) + 1):
            pose = interpolate(route["path"], t)
            obs = render(scene, patrol.camera(pose))
            encoder.stdin.write(obs.rgb.tobytes())
            frames.append({"pose": pose, "supported_pixels": int(obs.supported.sum())})
        encoder.stdin.close()
        if encoder.wait() or not any(f["supported_pixels"] for f in frames):
            raise RuntimeError("Unusable walk render")
    movie.replace(out / "walk.mp4")
    snap = render(scene, cam)
    save_rgb(out / "D001-01-render.png", snap.rgb)
    return frames


def build(refs, count):
    all_rows, backend = read_schedule(refs)
    if count < DIRECTIONS or count > len(all_rows) or count % DIRECTIONS:
        raise ValueError(
            "A complete set of eight headings is required for each station"
        )
    final = count == len(all_rows)
    root = refs / "world"
    if final:
        for path, expected in [
            (refs / "verified.json", len(all_rows)),
            (root / "depth-complete.json", len(all_rows)),
        ]:
            record = patrol.read(path)
            if (
                record["count"] != expected
                or record["manifest_sha256"] != backend["manifest_sha256"]
            ):
                raise ValueError("Incomplete or foreign bank " + str(path))
    out = root / ("final" if final else f"preview-{count:04}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cams, images, raw, hashes = read_views(refs, all_rows[:count], backend)
        rows = [{**r, "camera": r["id"].split("-")[0]} for r in all_rows[:count]]
        scene, fusion = fuse(rows, cams, images, raw)
        write_json(out / "fusion.json", fusion)
        save_world(out / "shared-initial.npz", scene, SKY)
        print("fused", count, len(scene), flush=True)
        lucid_bake.bake(
            out,
            rows=rows,
            read_frame=lambda i: (images[i], ~np.isfinite(raw[i])),
            fixed_xyz=True,
        )
        result, _ = load_world(out / "world.npz")
        if not np.array_equal(scene.means, result.means):
            raise ValueError("Fixed Gaussian centers moved")
        tours = tours_for(rows, final)
        from .harbor_pose_repair import repair_route

        completion = repair_route(out, refs, rows, cams, images, result, tours)
        frames = publish(out, refs, rows, final, tours)
        write_json(
            out / "result.json",
            {
                "final": final,
                "input_count": count,
                "expected": len(all_rows),
                "stations": count // 8,
                "manifest_sha256": backend["manifest_sha256"],
                "rgb_sha256": dict(zip((r["id"] for r in rows), hashes, strict=True)),
                "world_sha256": digest(out / "world.npz"),
                "gaussians": completion["final_count"],
                "completion": completion,
                "depth_sha256": digest(root / "depth-model.json"),
                "walk": frames,
            },
        )
        print("world rendered", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refs", type=Path, default=REFS)
    p.add_argument("--views", type=int, default=1024)
    p.add_argument("--wait-for-bank", action="store_true")
    args = p.parse_args()
    if args.wait_for_bank:
        while not (
            (args.refs / "verified.json").is_file()
            and (args.refs / "world/depth-complete.json").is_file()
        ):
            time.sleep(45)
    cv2.setNumThreads(3)
    build(args.refs, args.views)

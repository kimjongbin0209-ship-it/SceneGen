"""Publish the new image-based world and a protected extension of the surrounding harbor."""

import argparse
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .bundle import digest
from .harbor_camera_coverage import PLAN
from .harbor_dense_capture import EVIDENCE, write_json
from .harbor_endpoint_capture import BASE, SOURCES
from .harbor_map_patrol import camera
from .harbor_native_world import OUT, SIZE, projected_view
from .harbor_patrol_routes import interpolate
from .town import load_world, save_world
from .town_viewer import encode_world, write_viewer
from .warehouse_budget import protect


def city():
    old, sky = load_world(BASE)
    local, _ = load_world(OUT / "world.npz")
    # Keep the original harbor and remove nearly coincident native centers.
    distance = cKDTree(old.means).query(local.means)[0]
    incoming = local.take(distance > 0.045)
    with np.load(EVIDENCE / "guards.npz") as f:
        guards = [
            (r["id"], camera(r["pose"]), f[r["id"]])
            for r in json.loads((EVIDENCE / "guards.json").read_text())
        ]
    keep = protect(incoming, guards, True)
    added = incoming.take(keep)
    combined = old.append(added)
    results = {}
    for name, c, ref in guards:
        left = projected_view(old, c, sky)
        right = projected_view(combined, c, sky)
        fixed = np.isfinite(ref)
        near = (
            fixed
            & left.supported
            & right.supported
            & (right.depth < left.depth - np.maximum(0.12, 0.1 * left.depth))
        )
        lost = fixed & left.supported & ~right.supported
        results[name] = [int(fixed.sum()), int(near.sum()), int(lost.sum())]
    totals = np.sum(list(results.values()), axis=0).tolist()
    if any(totals[1:]):
        raise ValueError("New foreground or support loss on protected walls")
    save_world(OUT / "city.npz", combined, sky)
    write_json(
        OUT / "city.json",
        {
            "original_path": str(BASE),
            "original_sha256": digest(BASE),
            "old_count": len(old),
            "local_count": len(local),
            "coincident_centers_removed": int((distance <= 0.045).sum()),
            "added": len(added),
            "added_by_source": dict(
                zip(
                    *[
                        a.tolist()
                        for a in np.unique(
                            added.sources.astype(str), return_counts=True
                        )
                    ],
                    strict=True,
                )
            ),
            "total": len(combined),
            "protected_rays_foreground_lost": totals,
            "guard_per_pose": results,
        },
    )
    print("city", len(combined), len(added), totals, flush=True)


def export_viewer():
    m = json.loads(PLAN.read_text())["map"]
    route = json.loads((OUT / "route.json").read_text())
    path = route["path"]
    c = camera(path[0][1:]).resized(1280, 720)
    stations = [
        [SOURCES[0], path[0][1:]],
        ["중간 시점", interpolate(path, 2)],
        [SOURCES[1], path[-1][1:]],
    ]
    native_tour = {
        "name": "새 창고 사이 산책",
        "path": path,
        "inspection_seconds": [0.0, 2.0, 4.0],
        "inspectionLabels": [SOURCES[0], "중간", SOURCES[1]],
    }
    data = {
        "title": "항구 창고 · 고해상도 참조로 만든 월드",
        "initialScene": "native",
        "stationLinks": True,
        "scenes": {
            "native": encode_world(OUT / "world.npz"),
            "city": encode_world(OUT / "city.npz"),
        },
        "sceneLabels": {"native": "새 참조 월드", "city": "기존 항구 + 새 표면"},
        "initialStation": SOURCES[0],
        "stations": stations,
        "referenceGallery": "../comparison.jpg",
        "path": path,
        "inspection_seconds": native_tour["inspection_seconds"],
        "inspectionLabels": native_tour["inspectionLabels"],
        "size": [c.width, c.height],
        "center": c.intrinsic[:2, 2].tolist(),
        "focal": c.focal,
        "eyeY": 1.5,
        "ground_bounds_m": m["ground_bounds_m"],
        "sidewalks_m": m["land_m"] + m["sidewalks_m"],
        "buildings": m["buildings"],
        "mapTriangles": [],
        "mapFar": 200,
        "farPlane": 200,
        "background": [176, 190, 203],
    }
    write_viewer(data, OUT / "viewer.html")


def render_walk():
    from .harbor_native_route import sky_rays
    from .harbor_native_world import source_scores, surface_observations

    route = json.loads((OUT / "route.json").read_text())
    world, sky = load_world(OUT / "world.npz")
    scores = source_scores(world, surface_observations(), sky)
    size = (640, 360)
    # Each frame comes from the same saved geometry. No image interpolator is used.
    fps = 12
    names = {0: SOURCES[0], 24: "middle", 48: SOURCES[1]}
    panels = []
    coverage = []
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "640x360",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "walk.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in range(49):
            pose = interpolate(route["path"], i / fps)
            c = camera(pose).resized(*size)
            obs = projected_view(world, c, sky)
            nonsky = ~sky_rays(c)
            coverage.append(float(obs.supported[nonsky].mean()))
            encoder.stdin.write(obs.rgb.tobytes())
            if i in names:
                big = projected_view(world, c.resized(*SIZE), sky)
                im = Image.fromarray(big.rgb)
                im.save(OUT / (names[i] + "-render.png"))
                panels.append(im.resize((432, 243), Image.Resampling.LANCZOS))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Failed to encode the rendered path")
    sheet = Image.new("RGB", (1304, 276), "#f9faf5")
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate(
        zip([SOURCES[0], "Intermediate view", SOURCES[1]], panels, strict=True)
    ):
        draw.text((8 + 434 * i, 8), label, fill="#24342c")
        sheet.paste(image, (4 + 434 * i, 29))
    sheet.save(OUT / "walk-preview.jpg", quality=93)
    write_json(
        OUT / "render.json",
        {
            "world_sha256": digest(OUT / "world.npz"),
            "frame_count": len(coverage),
            "fps": fps,
            "video_size": size,
            "source_renders": scores,
            "coverage_non_sky_by_frame": coverage,
            "coverage_min": min(coverage),
            "coverage_median": float(np.median(coverage)),
        },
    )
    print("rendered", len(coverage), scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["city", "viewer", "walk"])
    {"city": city, "viewer": export_viewer, "walk": render_walk}[p.parse_args().stage]()

"""Check the old route, then render an expanded meadow tour and its portable viewer on CUDA."""

import argparse
import itertools
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .cuda import MemoryBudget, Renderer
from .harbor_kcloud_placement import screen
from .harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from .keyframe_mask import optical_center
from .lucid_world import empty
from .meadow_disocclusion import inspect_route
from .meadow_expand import read_json, stations
from .meadow_expand_gaps import BACKGROUND_SOURCE, BackgroundRenderer
from .meadow_world import FRAME, KEYFRAMES, route
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY
from .town_viewer import encode_world, write_viewer

TOUR = [
    "Back",
    "LeftOuterBack",
    "LeftOuterFront",
    "Front",
    "RightOuterFront",
    "RightOuterBack",
    "Back",
]
LABELS = ["들판 뒤쪽", "왼쪽 뒤", "왼쪽 앞", "처음 위치", "오른쪽 앞", "오른쪽 뒤"]
STEPS = 24


def tour():
    poses = dict(KEYFRAMES + stations())
    path = []
    for first, last in itertools.pairwise(TOUR):
        a, b = np.array(poses[first]), np.array(poses[last])
        for j in range(STEPS):
            t = j / STEPS
            s = t * t * (3 - 2 * t)
            path.append([len(path) / 12.0, *((1 - s) * a + s * b).tolist()])
    return path + [[len(path) / 12.0, *poses[TOUR[-1]]]]


def boundary_reject(parent, extra, renderer, path, previous):
    # A splat centered outside the frame can still color an edge pixel.
    reject = np.zeros(len(extra), bool)
    sigma = np.sqrt(np.trace(extra.covars, axis1=1, axis2=2))
    cloud = parent.append(extra)
    for row, counts in zip(path, previous, strict=True):
        if not (
            counts["front"]
            or counts["lost"]
            or counts["color_changes_over_8_on_opaque"]
        ):
            continue
        cam = camera_at(*row[1:], size=FRAME)
        old = screen(renderer, parent, cam)
        new = screen(renderer, cloud, cam)
        fail = old.supported & (
            ~new.supported
            | (new.depth < old.depth - np.maximum(0.05, 0.025 * old.depth))
        )
        fail |= (old.alpha > 0.97) & (
            np.abs(old.rgb.astype("i2") - new.rgb.astype("i2")).mean(2) > 8
        )
        uv, z = cam.project(extra.means)
        uv = np.nan_to_num(uv, nan=-1e6, neginf=-1e6, posinf=1e6)
        pixel = np.rint(uv).clip([0, 0], np.array(FRAME) - 1).astype("i4")
        distance = cv2.distanceTransform((~fail).astype("u1"), cv2.DIST_L2, 5)
        reach = 3 + 5 * sigma * (
            cam.focal + np.linalg.norm(uv - cam.intrinsic[:2, 2], axis=1)
        ) / np.maximum(0.03, z - 5 * sigma)
        reject |= (z > 0.03) & (
            np.maximum(
                np.linalg.norm(uv - pixel, axis=1), distance[pixel[:, 1], pixel[:, 0]]
            )
            <= reach
        )
    return reject


def publish(root, out, repair=None):
    parent_file = root / "completed" / "world.npz"
    stamp = read_json(out / "expansion.json")
    if stamp["parent_sha256"] != checksum(parent_file):
        raise ValueError("Frozen parent mismatch")
    parent, _ = load_world(parent_file)
    build = read_json(out / "build.json")
    extra = empty()
    for record in build["sources"]:
        path = out / "references" / (record["id"] + "-layer.npz")
        if checksum(path) != record["sha256"][2]:
            raise ValueError(f"Layer checksum mismatch: {path}")
        layer, _ = load_world(path)
        extra = extra.append(layer)
    assert len(parent) + len(extra) == build["count"]
    locked = 0
    background_pass = False
    if repair is not None:
        journal = read_json(repair / "repair.json")
        background_pass = journal.get("mode") == "background"
        baseline_dir = out / "refined" if background_pass else out
        baseline = read_json(baseline_dir / "world.json")
        if (
            checksum(baseline_dir / "world.npz") != journal["base"]
            or baseline["world_sha256"] != journal["base"]
            or checksum(repair / "supplement.npz") != journal["layer"]
            or journal["parent"] != stamp["parent_sha256"]
        ):
            raise ValueError("Repair does not match this pasture")
        saved_base, _ = load_world(baseline_dir / "world.npz")
        previous = saved_base.take(np.arange(len(parent), len(saved_base)))
        supplement, _ = load_world(repair / "supplement.npz")
        locked = len(previous)
        extra = previous.append(supplement)
        out = repair
    renderer = BackgroundRenderer(160) if background_pass else Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    orig = route()
    trip = tour()
    removed = []
    start = time.monotonic()
    with meter:
        with meter.measure("original_path_guard"):
            while True:
                check, reject = inspect_route(parent, extra, renderer, orig)
                reject[:locked] = False
                n = sum(
                    x["front"] + x["lost"] + x["color_changes_over_8_on_opaque"]
                    for x in check
                )
                print("original_route", n, int(reject.sum()), flush=True)
                if not n:
                    break
                if not reject.any() or len(removed) >= 2:
                    reject |= boundary_reject(parent, extra, renderer, orig, check)
                    reject[:locked] = False
                if not reject.any() or len(removed) >= 7:
                    raise ValueError("Could not isolate all changes to original route")
                removed.append(int(reject.sum()))
                extra = extra.take(~reject)
        world = parent.append(extra)
        if background_pass:
            assert (world.sources[len(parent) + locked :] >= BACKGROUND_SOURCE).all()
            np.savez_compressed(
                out / "world.npz",
                **vars(world),
                sky=np.asarray(SKY, dtype="u1"),
                background_start=len(parent) + locked,
                layer_order="background_first",
            )
        else:
            save_world(out / "world.npz", world, SKY)
        saved, _ = load_world(out / "world.npz")
        assert all(
            np.array_equal(arr, getattr(saved, field)[: len(arr)], equal_nan=True)
            for field, arr in vars(parent).items()
        )
        with meter.measure("extended_tour"):
            frames, checks = [], []
            labels = [
                "Rear center",
                "Left rear",
                "Left front",
                "Original center",
                "Right front",
                "Right rear",
            ]
            sheet = Image.new("RGB", (960, 3 * 295), "#14201b")
            draw = ImageDraw.Draw(sheet)
            poses = {tuple(p) for _, p in KEYFRAMES + stations()}
            for i, row in enumerate(trip):
                cam = camera_at(*row[1:], size=FRAME)
                new = screen(renderer, saved, cam)
                before = screen(renderer, parent, cam)
                checks.append(
                    {
                        "i": i,
                        "captured": any(np.allclose(row[1:], p) for p in poses),
                        "before": int(before.supported.sum()),
                        "after": int(new.supported.sum()),
                        "gained": int((new.supported & ~before.supported).sum()),
                        "lost": int((~new.supported & before.supported).sum()),
                    }
                )
                frames.append(Image.fromarray(new.rgb))
                if i == 0:
                    Image.fromarray(before.rgb).save(out / "back-before.png")
                    frames[-1].save(out / "back-after.png")
                if i == STEPS // 2:
                    frames[-1].save(out / "intermediate.png")
                if i % STEPS == 0 and i < len(trip) - 1:
                    j = i // STEPS
                    origin = (j % 2 * 480, j // 2 * 295)
                    sheet.paste(
                        frames[-1].resize((480, 270), Image.Resampling.LANCZOS), origin
                    )
                    draw.text((origin[0] + 7, origin[1] + 276), labels[j], fill="white")
                if i % STEPS == 0:
                    print(
                        "tour", i, checks[-1]["before"], checks[-1]["after"], flush=True
                    )
            sheet.save(out / "tour.jpg", quality=94)
            frames[0].save(
                out / "walk.webp",
                save_all=True,
                append_images=frames[1:],
                duration=83,
                loop=0,
                quality=89,
                method=2,
            )
            with Image.open(out / "walk.webp") as clip:
                if clip.n_frames != len(trip):
                    raise ValueError("Walk frame count mismatch")
            mid = screen(renderer, saved, camera_at(*trip[STEPS // 2][1:], size=FRAME))
            diff = np.abs(mid.rgb.astype("i2") - np.asarray(frames[STEPS // 2]))
            cam = camera_at(*trip[0][1:], size=FRAME)
            payload = {
                "title": "소 두 마리가 풀을 뜯는 넓은 들판",
                "initialScene": "meadow",
                "scenes": {"meadow": encode_world(out / "world.npz")},
                "sceneLabels": {"meadow": "들판"},
                "stations": KEYFRAMES + stations(),
                "stationLinks": True,
                "initialStation": "Back",
                "path": trip,
                "inspection_seconds": [i * STEPS / 12 for i in range(len(LABELS))],
                "inspectionLabels": LABELS,
                "size": list(FRAME),
                "focal": cam.focal,
                "center": cam.intrinsic[:2, 2].tolist(),
                "eyeY": float(optical_center(cam)[1]),
                "ground_bounds_m": [-4.7, -4.8, 1.8, 4.8],
                "sidewalks_m": [[-3.2, -3.6, 0.0, 3.6], [0.0, -0.6, 0.38, 0.6]],
                "walkSpeed": 0.9,
                "buildings": [],
                "mapTriangles": [],
                "mapFar": 160,
                "farPlane": 160,
                "background": list(SKY),
            }
            if background_pass:
                payload["scenes"]["meadow"]["backgroundStart"] = len(parent) + locked
            write_viewer(payload, out / "viewer.html")
    write_record(
        out / "world.json",
        {
            "parent_sha256": stamp["parent_sha256"],
            "world_sha256": checksum(out / "world.npz"),
            "exporter_sha256": checksum(Path(__file__)),
            "walk_sha256": checksum(out / "walk.webp"),
            "gsplat_memory": meter.report(),
            "original_path": check,
            "removed_each_pass": removed,
            "parent_gaussians": len(parent),
            "added_gaussians": len(extra),
            "compositing": "background_first" if background_pass else "depth_sorted",
            "primary_gaussians": len(parent) + locked
            if background_pass
            else len(saved),
            "viewer_template_sha256": checksum(
                Path(__file__).with_name("town_viewer.html")
            ),
            "repair_gaussians": len(extra) - locked if repair is not None else 0,
            "frame_size": FRAME,
            "minimum_alpha": 0.8,
            "captured_views": len(poses),
            "path_t_x_z_yaw": trip,
            "coverage": checks,
            "held_out_rerender_changed": int((diff.max(axis=2) > 0).sum()),
            "elapsed_s": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--repair", type=Path, help="Publish a checked supplement in this directory"
    )
    args = parser.parse_args()
    publish(args.root, args.output, args.repair)

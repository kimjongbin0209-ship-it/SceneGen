"""Export the map/camera browser, free-view 3D scene, and corresponding rendered examples."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_map as design
from .completion import save_rgb
from .gaussian_cpu import render
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .lucid_world import preview_depth, street_guide
from .town import load_world
from .town_memory import SKY, Projection
from .town_viewer import encode_world, write_viewer

OUT = design.OUT
LABELS = {
    "library": "도서관·천문대",
    "quay-warehouse": "부두 창고",
    "customs-hall": "세관",
    "sailmaking-shed": "돛 제작소",
    "rope-store": "밧줄 창고",
    "harbor-house": "항구 주택",
    "lighthouse": "등대",
}


def export(*, map_first=False, da2=False):
    map_first = map_first or da2
    depth_name = "DA2" if da2 else "DA3"
    root = OUT / ("map-first-da2" if da2 else "map-first") if map_first else OUT
    rows = patrol.read(root / ("references.json" if map_first else "generation.json"))[
        "frames"
    ]
    plan = patrol.read(design.PLAN)
    layout = design.outline.outline(plan)
    master = read_rgb(OUT / "overview.png")
    flat_map = np.broadcast_to(
        np.uint8(np.rint(master.mean((0, 1)))), master.shape
    ).copy()
    checks = []
    assert len(rows) == len(patrol.read(OUT / "cameras.json")["poses"])
    scene = load_world(root / "world.npz")[0]
    # A plan-view check of where the reconstructed surfaces actually landed.
    plan_view = read_rgb(OUT / "footprints.png")
    above = scene.means[scene.means[:, 1] > 0.4]
    mx, my = design.map_xy(above[:, 0], above[:, 2], layout)
    px, py = np.rint(mx).astype(int), np.rint(my).astype(int)
    inside = (px >= 0) & (px < design.W) & (py >= 0) & (py < design.H)
    counts = np.zeros((design.H, design.W), "f4")
    np.add.at(counts, (py[inside], px[inside]), 1)
    density = np.clip(
        np.log1p(cv2.GaussianBlur(counts, (3, 3), 0.7)) / np.log(12), 0, 1
    )[..., None]
    plan_view = np.uint8(
        np.rint(plan_view * (1 - density) + np.array([255, 210, 85]) * density)
    )
    for x0, z0, x1, z1 in layout["buildings"]:
        p = tuple(np.rint(design.map_xy(x0, z0, layout)).astype(int))
        q = tuple(np.rint(design.map_xy(x1, z1, layout)).astype(int))
        cv2.rectangle(plan_view, p, q, (44, 37, 40), 1, cv2.LINE_AA)
    save_rgb(root / "world-footprint.png", plan_view)
    for i, r in enumerate(rows):
        camera = patrol.camera(r["pose"])
        image = render(scene, camera)
        folder = root / "frames" / r["id"]
        projected_map, regions, _, _ = design.street_condition(
            camera, plan, master, r["target"]
        )
        save_rgb(folder / "map-projection.png", projected_map)
        r["regional_conditions"] = [
            LABELS.get(k, k) for k in regions if k not in ("quay", "water")
        ]
        with (
            np.load(folder / ("reference.npz" if map_first else "frame.npz")) as f,
            np.load(folder / "registration.npz") as g,
        ):
            known = f["known"]
            prior = Projection(
                read_rgb(folder / "previous.png"),
                np.zeros(known.shape, "f4"),
                known.astype("f4"),
                known,
            )
            fed = f["guide"]
            restored = street_guide(prior, known, projected_map)
            flat_view = design.street_condition(camera, plan, flat_map, r["target"])[0]
            neutral = street_guide(prior, known, flat_view)
            changed = np.any(neutral != fed, axis=-1) & ~known
            checks.append(
                {
                    "pose": r["id"],
                    "input_exact_match": bool(np.array_equal(fed, restored)),
                    "editable_pixels": int((~known).sum()),
                    "different_with_flat_overview": int(changed.sum()),
                    "regional_keys": list(regions),
                }
            )
            if map_first:
                r["known"] = int(known.sum())
                r["added"] = int((scene.sources == i).sum())
                with np.load(folder / "depth.npz") as measured:
                    save_rgb(
                        folder / "raw-depth.png",
                        preview_depth(
                            np.where(measured["sky"], np.nan, measured["raw"])
                        ),
                    )
            else:
                save_rgb(
                    folder / "raw-depth.png",
                    preview_depth(np.where(f["sky"], np.nan, f["raw"])),
                )
                save_rgb(folder / "scaled-depth.png", preview_depth(g["scaled"]))
        save_rgb(
            folder / "render.png",
            np.where(image.supported[..., None], image.rgb, [35, 41, 42]).astype("u1"),
        )
        r["xy"] = list(design.map_xy(*r["pose"][:2], layout))
        r["place"] = LABELS.get(r["target"], r["target"] or "부두")
    write_report(root / "map-input-check.json", checks)
    template = Path(__file__).with_name("lucid_gallery.html").read_text()
    template = template.replace("@@MAP_PATH@@", "../" if map_first else "").replace(
        "@@FIRST@@", "true" if map_first else "false"
    )
    template = template.replace("DA3", depth_name).replace(
        "항구 · 경관 선생성", f"항구 · 경관 선생성 · {depth_name}"
    )
    if map_first:
        sibling = "map-first" if da2 else "map-first-da2"
        if (OUT / sibling / "world.npz").exists():
            other_depth = "DA3" if da2 else "DA2"
            template = template.replace(
                "@@ALTERNATE@@",
                f'<a href="../{sibling}/index.html" id="depthmethod">같은 포즈 {other_depth}</a>@@ALTERNATE@@',
            )
    alt = OUT if map_first else OUT / "map-first"
    if (alt / "world.npz").is_file():
        other_url = "../index.html" if map_first else "map-first/index.html"
        other_name = "순차 생성과 비교" if map_first else "경관 선생성과 비교"
        template = template.replace(
            "@@ALTERNATE@@", f'<a href="{other_url}" id="alternate">{other_name}</a>'
        )
    else:
        template = template.replace("@@ALTERNATE@@", "")
    (root / "index.html").write_text(
        template.replace(
            "@@PAYLOAD@@", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
        )
    )
    cam = patrol.camera(rows[0]["pose"])
    if (
        design.PLAN.resolve() == design.HARBOR_PLAN.resolve()
        and (patrol.OUT / "walking-routes.json").is_file()
    ):
        routes = patrol.read(patrol.OUT / "walking-routes.json")
    else:
        # A camera inspection path for a new map has no implied walkability between stations.
        stops = rows if len(rows) > 1 else [rows[0], rows[0]]
        routes = [
            {
                "visits": [r["id"] for r in stops],
                "path": [[float(i), *r["pose"]] for i, r in enumerate(stops)],
                "visit_seconds": list(range(len(stops))),
            }
        ]
    tours = []
    for j, route in enumerate(routes):
        ix = np.linspace(
            0, len(route["visits"]) - 1, min(6, len(route["visits"])), dtype=int
        )
        tours.append(
            {
                "name": ("본토 탐방" if j == 0 else "동쪽 섬")
                if design.PLAN.resolve() == design.HARBOR_PLAN.resolve()
                else "카메라 경로",
                "path": route["path"],
                "inspection_seconds": [route["visit_seconds"][k] for k in ix],
                "inspectionLabels": [route["visits"][k] for k in ix],
            }
        )
    payload = {
        "title": f"항구 · 경관 선생성 월드 · {depth_name}"
        if map_first
        else "항구 · 순차 생성 월드",
        "scenes": {
            "initial": encode_world(root / "shared-initial.npz"),
            "baked": encode_world(root / "world.npz"),
        },
        "initialScene": "baked",
        "sceneLabels": {"initial": "융합 직후", "baked": "검증 선택 월드"},
        "stationLinks": True,
        "referenceGallery": "index.html",
        "stations": [[r["id"], r["pose"]] for r in rows],
        "path": tours[0]["path"],
        "tours": tours,
        "inspection_seconds": tours[0]["inspection_seconds"],
        "inspectionLabels": tours[0]["inspectionLabels"],
        "size": patrol.SIZE,
        "focal": cam.focal,
        "center": cam.intrinsic[:2, 2].tolist(),
        "eyeY": float(optical_center(cam)[1]),
        "ground_bounds_m": layout["bounds"],
        "sidewalks_m": layout["land"] + layout["quay"],
        "buildings": plan["map"]["buildings"],
        "background": SKY,
        "mapTriangles": [],
        "mapFar": 200,
        "farPlane": 200,
    }
    write_viewer(payload, root / "viewer.html")
    strips = []
    subjects = [
        (None, "A"),
        ("library", "front"),
        ("library", "far-side"),
        ("lighthouse", "front"),
    ]
    examples = [
        r
        for n, label in subjects
        for r in rows
        if r["target"] == n and r["view"] == label
    ]
    if not examples:
        examples = rows[:4]
    for r in examples:
        n = r["target"]
        folder = root / "frames" / r["id"]
        images = [
            cv2.resize(
                read_rgb(folder / (k + ".png")),
                (256, 144),
                interpolation=cv2.INTER_AREA,
            )
            for k in ("map-guide", "sdxl", "depth", "render")
        ]
        if map_first:
            overhead = master.copy()
            if n:
                footprint = next(
                    b["footprint_m"] for b in plan["map"]["buildings"] if b["id"] == n
                )
                x0, z0, x1, z1 = footprint
                cv2.rectangle(
                    overhead,
                    tuple(np.rint(design.map_xy(x0, z0, layout)).astype(int)),
                    tuple(np.rint(design.map_xy(x1, z1, layout)).astype(int)),
                    (255, 222, 108),
                    1,
                    cv2.LINE_AA,
                )
            pt = np.rint(r["xy"]).astype(int)
            angle = np.deg2rad(r["pose"][2])
            end = np.rint(pt + np.array([np.cos(angle), -np.sin(angle)]) * 23).astype(
                int
            )
            cv2.arrowedLine(
                overhead,
                tuple(pt),
                tuple(end),
                (24, 29, 31),
                5,
                cv2.LINE_AA,
                tipLength=0.33,
            )
            cv2.arrowedLine(
                overhead,
                tuple(pt),
                tuple(end),
                (255, 202, 66),
                2,
                cv2.LINE_AA,
                tipLength=0.33,
            )
            cv2.circle(overhead, tuple(pt), 4, (255, 250, 233), -1, cv2.LINE_AA)
            height, width = overhead.shape[:2]
            left = int(np.clip(pt[0] - width // 4, 0, width // 2))
            top = int(np.clip(pt[1] - height // 4, 0, height // 2))
            images[0] = cv2.resize(
                overhead[top : top + height // 2, left : left + width // 2],
                (256, 144),
                interpolation=cv2.INTER_AREA,
            )
        bar = np.full((23, 1024, 3), 28, np.uint8)
        for j, caption in enumerate(
            [
                r["id"]
                + (" | camera on master map" if map_first else " | map + reprojection"),
                "SDXL | " + (n or "quay"),
                depth_name + " | aligned depth",
                "3D render",
            ]
        ):
            cv2.putText(
                bar,
                caption,
                (6 + j * 256, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 239, 237),
                1,
                cv2.LINE_AA,
            )
        strips.extend([bar, np.hstack(images)])
    save_rgb(root / "pose-comparison.png", np.vstack(strips))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-first", action="store_true")
    p.add_argument("--da2", action="store_true")
    args = p.parse_args()
    export(map_first=args.map_first, da2=args.da2)

"""Paired SDXL comparison on held-out Hypersim cameras and two authored quay corners."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, save_rgb
from .geometry import initialize
from .harbor_s00 import HarborGuide
from .hypersim_visibility import SIZE, visibility
from .lora import ADAPTER_FILE, masked_rgb
from .re10k import estimate_one
from .town_geometry import camera_at, inside_rect
from .town_memory import guide_image, holes, observe
from .visibility_cnn import counts, load_model, metrics, predict, projection


INDOOR = "A photograph of the same interior from a neighboring camera, with continuous walls, floor, doorways and furniture, consistent materials and lighting."
NEG = "text, watermark, warped walls, duplicated objects, distorted perspective"


def corners(plan, out, renderer):
    g = HarborGuide(plan)
    poses = dict((name, pose) for name, *pose in plan["anchors"])
    rows = []
    for a, b in (("B2", "B4"), ("B4", "B6")):
        ref, cam = (camera_at(*poses[k], size=SIZE) for k in (a, b))
        source_z, _, rgb = g.cast(ref, shade=True)
        z, plane, target = g.cast(cam, shade=True)
        world = initialize(ref, rgb, source_z, 2, 1, max_depth_m=200.0)
        p = observe(world, cam, renderer)
        valid, edit, hidden = visibility(ref, source_z, cam, z)
        xyz = cam.pose.center * CELL_METERS + cam.rays() * z[..., None]
        water = (plane == 1) & ~np.logical_or.reduce(
            [inside_rect(xyz[..., 0], xyz[..., 2], rect) for rect in g.land]
        )
        name = f"corner-{a}-{b}"
        np.savez_compressed(
            out / (name + ".npz"),
            rgb=p.rgb,
            render_z=p.depth,
            alpha=p.alpha,
            supported=p.supported,
            edit=edit,
            valid=valid,
            hidden=hidden,
            target=target,
            target_z=z,
            plane=plane,
            water=water,
        )
        rows.append(
            {
                "name": name,
                "file": out / (name + ".npz"),
                "route": "building_corner",
                "prompt": plan["prompts"]["S01"],
                "negative": plan["prompts"]["negative"],
                "source_geometry": "authored layout ground truth",
            }
        )
    return rows


def benchmark_cases(root):
    rows = json.loads((root / "pairs.json").read_text())["rows"]
    test = [r for r in rows if r["id"].startswith("test/")]
    cases = []
    for scene in sorted({r["scene"] for r in test}):
        for route in ("yaw", "translation"):
            # First eligible pair by ID, fixed independently of model predictions.
            r = min((r for r in test if r["scene"] == scene and r["route"] == route), key=lambda r: r["id"])
            cases.append(
                {
                    "name": scene + "-" + route,
                    "file": root / (r["id"] + ".npz"),
                    "route": route,
                    "id": r["id"],
                    "prompt": INDOOR,
                    "negative": NEG,
                    "source_geometry": "DA3 from source RGB",
                }
            )
    return cases


def outline(image, target, depth, edit, valid):
    # Measure visible RGB edges coinciding with real depth discontinuities in the edited area.
    def edges(a):
        return cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 40, 100) > 0

    kernel = np.ones((5, 5), np.uint8)
    logz = np.log(np.maximum(np.nan_to_num(depth.astype(np.float32)), 0.03))
    jumps = (cv2.dilate(logz, np.ones((3, 3), np.uint8)) - cv2.erode(logz, np.ones((3, 3), np.uint8))) > 0.07
    zone = edit & valid & (cv2.erode(valid.astype(np.uint8), kernel) > 0)
    actual = edges(target) & jumps & zone
    pred = edges(image) & zone
    hits = actual & (cv2.dilate(pred.astype(np.uint8), kernel) > 0)
    return {
        "reference_edge_pixels": int(actual.sum()),
        "matched_edge_pixels": int(hits.sum()),
        "recall_2px": float(hits.sum() / actual.sum()) if actual.any() else None,
    }


def score(image, d):
    truth, edit, valid = d["target"], d["edit"], d["valid"]
    return {
        "new_rgb": masked_rgb(image, truth, edit & valid),
        "seen_rgb": masked_rgb(image, truth, ~edit & valid),
        "occluded_rgb": masked_rgb(image, truth, d["hidden"]),
        "outline": outline(image, truth, d["target_z"], edit, valid),
    }


def audit_water(out, plan_path, da3):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget
    from .lora_reconstruction import read_rgb

    plan = json.loads(plan_path.read_text())
    poses = dict((name, pose) for name, *pose in plan["anchors"])
    rows = []
    with MemoryBudget(BUDGET) as mem, mem.measure("water_normals"):
        model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
        for f in sorted(out.glob("corner-*.npz")):
            folder = out / f.stem
            cam = camera_at(*poses[f.stem.split("-")[-1]], size=SIZE)
            with np.load(f) as d:
                pixels = (
                    (cv2.erode(d["water"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    & d["edit"]
                    & d["valid"]
                )
                oracle_mask = np.where(d["valid"], d["edit"], holes(projection(d)))
                images = {
                    "true_target": d["target"],
                    "oracle_target_splice": np.where(oracle_mask[..., None], d["target"], d["rgb"]),
                }
                for arm in ("geometry", "cnn", "oracle"):
                    if (folder / (arm + ".png")).exists():
                        images[arm] = read_rgb(folder / (arm + ".png"))
                row = {"case": f.stem, "pixels": int(pixels.sum()), "arms": {}}
                for arm, img in images.items():
                    z = estimate_one(model, img, cam)
                    xyz = cam.rays() * z[..., None]
                    normal = np.cross(
                        np.roll(xyz, -1, 0) - np.roll(xyz, 1, 0), np.roll(xyz, -1, 1) - np.roll(xyz, 1, 1)
                    )
                    length = np.linalg.norm(normal, axis=2)
                    valid = pixels & np.isfinite(length) & (length > 1e-9)
                    valid[[0, -1], :] = False
                    valid[:, [0, -1]] = False
                    vertical = valid & (abs(normal[..., 1]) < 0.5 * length)
                    row["arms"][arm] = {
                        "near_vertical_normals": int(vertical.sum()),
                        "valid": int(valid.sum()),
                    }
                rows.append(row)
    write_report(
        out / "water.json",
        {
            "cases": rows,
            "criterion": "absolute dot of estimated normal with world up below 0.5",
            "vram": mem.report(),
        },
    )


def run(args):
    from .cuda import MemoryBudget, Renderer

    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    model = load_model(args.cnn)
    results = []
    with MemoryBudget(BUDGET) as mem:
        cases = benchmark_cases(args.pairs) + corners(plan, args.output, Renderer(far_plane=200.0))
        for case in cases:
            folder = args.output / case["name"]
            folder.mkdir()
            with np.load(case["file"]) as d:
                p = projection(d)
                base = holes(p)
                oracle = np.where(d["valid"], d["edit"], base)
                save_rgb(folder / "target.png", d["target"])
                save_rgb(folder / "before.png", p.rgb)
                row = {k: v for k, v in case.items() if k != "file"}
                row.update(arms={}, target_reference=score(d["target"], d))
                upper = np.where(oracle[..., None], d["target"], p.rgb)
                row["oracle_target_splice"] = score(upper, d)
                arms = [("cnn", predict(p, model)), ("oracle", oracle)]
                if not args.control:
                    arms.insert(0, ("geometry", base))
                control = {}
                if args.control:
                    from .structural_control import condition

                    control = dict(control_checkpoint=args.control, control_image=condition(p))
                for arm, mask in arms:
                    cv2.imwrite(str(folder / (arm + "-mask.png")), mask.astype(np.uint8) * 255)
                    guide = guide_image(p, mask)
                    raw, settings = generate(
                        args.sdxl,
                        guide,
                        mask,
                        args.seed,
                        mem,
                        case["name"] + "/" + arm,
                        prompt=case["prompt"],
                        negative=case["negative"],
                        size=(768, 576),
                        strength=0.72,
                        frozen_offload_mib=2304,
                        adapter=args.adapter,
                        **control,
                    )
                    image = cv2.resize(raw, SIZE, interpolation=cv2.INTER_AREA)
                    image[~mask] = p.rgb[~mask]
                    save_rgb(folder / (arm + ".png"), image)
                    row["arms"][arm] = {
                        "mask": metrics(counts(mask, d["edit"], d["valid"], d["hidden"])),
                        "sampling": settings,
                        **score(image, d),
                    }
                results.append(row)
                write_report(
                    args.output / "comparison.json",
                    {"cases": results, "seed": args.seed, "status": "running"},
                )
                print(case["name"], flush=True)
    write_report(
        args.output / "comparison.json",
        {
            "cases": results,
            "seed": args.seed,
            "status": "complete",
            "mask_sha256": digest(args.cnn),
            "lora_sha256": digest(args.adapter / ADAPTER_FILE),
            "vram": mem.report(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["water"]:
        for arg in ("output", "plan", "da3"):
            p.add_argument("--" + arg, type=Path, required=True)
        a = p.parse_args(sys.argv[2:])
        audit_water(a.output, a.plan, a.da3)
    else:
        for arg in ("sdxl", "adapter", "cnn", "pairs", "plan", "output"):
            p.add_argument("--" + arg, type=Path, required=True)
        p.add_argument("--seed", type=int, default=378503)
        p.add_argument("--control", type=Path)
        run(p.parse_args())

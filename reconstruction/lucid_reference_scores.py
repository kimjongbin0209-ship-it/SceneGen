"""Compare both assembly orders on the fixed harbor route and the same final 2D references."""

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_compare as previous
from . import lucid_map_first as refs
from . import lucid_world as lucid
from .completion import save_rgb
from .gaussian_cpu import render
from .lora_reconstruction import read_rgb
from .town import load_world


def evaluate():
    root = refs.OUT
    rows = patrol.read(root / "references.json")["frames"]
    a = load_world(lucid.OUT / "world.npz")[0]
    b = load_world(root / "world.npz")[0]
    registered = load_world(root / "shared-initial.npz")[0]
    prefix = registered.take(registered.sources < len(rows) // 2)
    route = patrol.read(patrol.OUT / "plan.json")["inspection"]
    coverage = []
    changes = []
    for name, p in route:
        cam = patrol.camera(p)
        ar = render(a, cam).supported
        baked = render(b, cam)
        br = baked.supported
        before = render(prefix, cam)
        changes.append(
            {
                "id": name,
                "registered": previous.compare(before, render(registered, cam)),
                "baked": previous.compare(before, baked),
            }
        )
        coverage.append(
            {
                "id": name,
                "sequential": int(ar.sum()),
                "map_first": int(br.sum()),
                "either": int((ar | br).sum()),
                "common": int((ar & br).sum()),
            }
        )
    rects = {
        r["id"]: r["footprint_m"]
        for r in patrol.read(lucid.design.PLAN)["map"]["buildings"]
    }
    center = {}
    images = []
    for row in rows:
        cam = patrol.camera(row["pose"])
        ra, rb = render(a, cam), render(b, cam)
        folder = root / "frames" / row["id"]
        with np.load(folder / "reference.npz") as f, np.load(folder / "depth.npz") as d:
            ok = ra.supported & rb.supported & ~d["sky"]
            result = {"id": row["id"], "non_sky_common": int(ok.sum())}
            for k, p in [("sequential", ra), ("map_first", rb)]:
                result[k + "_rgb_abs_sum"] = float(
                    abs(p.rgb.astype(float) - f["rgb"])[ok].sum() / 255
                )
        images.append(result)
        n = row["target"]
        if n and "pan" not in row["view"]:
            rec = center.setdefault(
                n, {"sequential": np.zeros(3, int), "map_first": np.zeros(3, int)}
            )
            rec["sequential"] += previous.placement(a, cam, rects[n])
            rec["map_first"] += previous.placement(b, cam, rects[n])
    pixels = sum(r["non_sky_common"] for r in images)
    totals = {
        k: sum(r[k] for r in coverage)
        for k in ("sequential", "map_first", "either", "common")
    }
    reg = patrol.read(root / "registration.json")["frames"]
    write_report(
        root / "comparison.json",
        {
            "inspection_pixels": len(route) * 384 * 216,
            "inspection": coverage,
            "support": totals,
            "prefix_changes": {
                name: {k: sum(r[name][k] for r in changes) for k in changes[0][name]}
                for name in ("registered", "baked")
            },
            "prefix_by_pose": changes,
            "input_pose_matches": sum(
                any(np.allclose(p, r["pose"]) for r in rows) for _, p in route
            ),
            "placement": {
                n: {k: v.tolist() for k, v in rec.items()} for n, rec in center.items()
            },
            "refit_reference_common_pixels": pixels,
            "reference_rgb_mae": {
                k: sum(r[k + "_rgb_abs_sum"] for r in images) / max(1, 3 * pixels)
                for k in ("sequential", "map_first")
            },
            "by_reference": images,
            "gaussians": {"sequential": len(a), "map_first": len(b)},
            "translated_supported_candidates": sum(
                r["translated_supported"] for r in reg
            ),
            "fallback_candidates": sum(r["fallback_only"] for r in reg),
        },
    )
    strips = []
    for r in rows:
        if (r["target"], r["view"]) not in {
            ("library", "front"),
            ("quay-warehouse", "pan"),
            ("lighthouse", "front"),
        }:
            continue
        bar = np.full((22, 1024, 3), 29, "u1")
        views = []
        for j, (base, kind, label) in enumerate(
            (
                (lucid.OUT, "sdxl", "sequential SDXL"),
                (lucid.OUT, "render", "sequential 3D"),
                (root, "sdxl", "map-first SDXL"),
                (root, "render", "map-first 3D"),
            )
        ):
            im = read_rgb(base / "frames" / r["id"] / (kind + ".png"))
            views.append(cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA))
            cv2.putText(
                bar,
                ((r["id"] + " | ") if j == 0 else "") + label,
                (j * 256 + 5, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 239, 237),
                1,
                cv2.LINE_AA,
            )
        strips.extend((bar, np.hstack(views)))
    if strips:
        save_rgb(root / "assembly-comparison.png", np.vstack(strips))
    print(totals, "common reference pixels", pixels, flush=True)


if __name__ == "__main__":
    evaluate()

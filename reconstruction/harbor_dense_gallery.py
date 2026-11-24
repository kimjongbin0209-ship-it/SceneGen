"""Export captured directions, comparable Gaussian worlds, and a measured experiment report."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from . import harbor_camera_coverage as coverage
from .harbor_dense_capture import EVIDENCE, OUT, PARENT, write_json
from .harbor_metric_depth import ARMS, ROOT
from .lucid_world import preview_depth
from .town_viewer import encode_world, write_viewer


def summarize(rec):
    val = rec["scores"]["result"]
    w = val["warehouse"]
    g = rec["guards"]
    r = rec["route"]
    return {
        "warehouse_pct": 100 * w["matching_depth"] / w["pixels"],
        "warehouse_px": w["matching_depth"],
        "warehouse_front": w["too_near"],
        "side_longest": val["side"]["longest"],
        "side_hits": val["side"]["both"],
        "guard_rays": sum(x["rays"] for x in g),
        "guard_front": sum(x["nearer"] for x in g),
        "guard_lost": sum(x["lost"] for x in g),
        "guard_max_shift_m": max(x["max_shift_m"] for x in g),
        "route_views": len(r),
        "route_gain": sum(x["gained"] for x in r),
        "route_loss": sum(x["lost"] for x in r),
        "route_net": sum(x["gained"] - x["lost"] for x in r),
    }


def save_preview(path, rgb):
    if not cv2.imwrite(
        str(path),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 91],
    ):
        raise OSError(path)


def publish(viewer=False):
    manifest = json.loads((OUT / "cameras.json").read_text())
    rows = []
    folder = OUT / "previews"
    folder.mkdir(exist_ok=True)
    for r in manifest["rows"]:
        p = OUT / "frames" / (r["id"] + ".npz")
        if not p.exists():
            break
        dest = [folder / (r["id"] + "-" + name + ".jpg") for name in ("rgb", "depth")]
        if not all(x.exists() for x in dest):
            with np.load(p) as f:
                for file, img in zip(
                    dest, (f["rgb"], preview_depth(f["raw"].astype("f4"))), strict=True
                ):
                    save_preview(file, img)
        corrected = ROOT / "harbor" / p.name
        if corrected.exists():
            missing = [(arm, folder / f"{r['id']}-{arm}.jpg") for arm in ARMS]
            missing = [(arm, file) for arm, file in missing if not file.exists()]
            if missing:
                with np.load(corrected) as f:
                    for arm, file in missing:
                        save_preview(file, preview_depth(f[arm].astype("f4")))
        rows.append({**r, "corrected": corrected.exists()})
    if not rows:
        raise ValueError("No captured frames")
    dirs = sorted(p.parent for p in OUT.glob("world-*/results.json"))
    data = {}
    labels = {}
    for d in dirs:
        rec = json.loads((d / "results.json").read_text())
        n = rec["frames"]
        arm = rec["depth_arm"]
        label = (
            f"{n}뷰 · "
            + (
                {
                    "raw": "기존 깊이",
                    "metric": "미터 손실",
                    "pearson": "미터 + Pearson",
                    "pearson_zoom": "미터 + Pearson + 줌",
                }[arm]
            )
        )
        if "fit_arm" in rec:
            label = (
                f"{n}뷰 · 3D 최적화 "
                + {
                    "metric": "미터",
                    "pearson": "미터 + Pearson",
                    "pearson_zoom": "미터 + Pearson + 줌",
                }[rec["fit_arm"]]
            )
        if rec.get("paired"):
            label += " · 근접 위치 쌍"
        labels[d.name] = label
        data[d.name] = summarize(rec)
    if viewer and dirs:
        template = (EVIDENCE / "viewer.html").read_text()
        payload = json.loads(
            re.search(
                r'<script type="application/json" id="town-data">(.*?)</script>',
                template,
                re.DOTALL,
            )[1]
        )
        payload["scenes"] = {"parent": encode_world(PARENT)}
        # Keep both size controls and the requested metric-depth and optical-zoom comparisons.
        include = [
            d
            for d in dirs
            if d.name
            in (
                "world-0080",
                "world-0080-paired",
                "world-0320",
                "world-1024",
                "world-1024-metric",
                "world-1024-pearson",
                "world-1024-pearson_zoom",
                "world-1024-fit-metric",
                "world-1024-fit-pearson",
                "world-1024-fit-pearson_zoom",
            )
        ]
        for d in include:
            payload["scenes"][d.name] = encode_world(d / "world.npz")
        payload["sceneLabels"] = {
            "parent": "기존 항구",
            **{d.name: labels[d.name] for d in include},
        }
        payload.update(
            title="항구 · 다중 시점 월드",
            initialScene=next(
                (
                    name
                    for name in (
                        "world-1024-fit-pearson_zoom",
                        "world-1024",
                        "world-0320",
                        "world-0080",
                    )
                    if name in payload["scenes"]
                ),
                "parent",
            ),
            stations=[
                ["C14-02", list(np.load(EVIDENCE / "anchor.npz")["pose"])],
                [
                    "C40-01",
                    json.loads((EVIDENCE / "pair.json").read_text())["heldout"]["pose"],
                ],
            ]
            + [[r["id"], r["pose"]] for r in rows],
            initialStation="C14-02",
            referenceGallery="index.html",
        )
        write_viewer(payload, OUT / "viewer.html")
    table = [
        [
            labels[k],
            f"{v['warehouse_pct']:.2f}%",
            v["side_longest"],
            v["guard_front"],
            v["route_net"],
        ]
        for k, v in data.items()
    ]
    cfg = {
        "map": json.loads(coverage.PLAN.read_text())["map"],
        "rows": rows,
        "results": table,
        "viewer": (OUT / "viewer.html").exists(),
    }
    atomic = OUT / "index.tmp"
    atomic.write_text(
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("@@DATA@@", json.dumps(cfg, ensure_ascii=False))
    )
    atomic.replace(OUT / "index.html")
    write_json(
        OUT / "comparison.json",
        {
            "captured": len(rows),
            "stations": len({r["camera"] for r in rows}),
            "worlds": data,
        },
    )
    print("available", len(rows), "worlds", list(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--viewer", action="store_true")
    publish(p.parse_args().viewer)

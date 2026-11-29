"""C40 evaluation-only seam diagnostics and a controlled global depth-scale swap."""

import json

import numpy as np

from .gaussian_cpu import render
from .harbor_dense_capture import EVIDENCE, OUT, PARENT, write_json
from .harbor_dense_fusion import Bank, fuse_bank, score_world
from .town import load_world, save_world
from .warehouse_budget import continuity, observation, seam_evidence

ROOT = OUT / "warehouse-local"
ZOOM = OUT / "world-1024-pearson_zoom"
RAW = OUT / "world-1024"


def trace(worlds):
    cam, rgb, _, truth = observation(EVIDENCE, "C40-01")
    line = json.loads((EVIDENCE / "side-seam.json").read_text())["vertices"]
    maps = {}
    traces = {}
    for key, world in worlds.items():
        obs = render(world, cam)
        pts, ok, edge = seam_evidence(obs, rgb, truth, line)
        maps[key] = (ok, edge)
        traces[key] = {
            **continuity(obs, rgb, truth, line),
            "both_bits": (ok & edge).any((1, 2)).astype(int).tolist(),
            "depth_bits": ok.any((1, 2)).astype(int).tolist(),
            "edge_bits": edge.any((1, 2)).astype(int).tolist(),
        }
    mix = {}
    for a, (depth, _) in maps.items():
        for b, (_, edge) in maps.items():
            bits = (depth & edge).any((1, 2))
            mix[a + "__" + b] = {
                "hits": int(bits.sum()),
                "longest": max(
                    map(len, "".join("1" if x else "0" for x in bits).split("0"))
                ),
            }
    return {"points_xy": pts.tolist(), "conditions": traces, "crossed_depth_edge": mix}


def evaluate_world(label, world, sky, parent, guards, anchor, metadata):
    folder = ROOT / label
    folder.mkdir(exist_ok=True, parents=True)
    save_world(folder / "world.npz", world, sky)
    scores, wall, route = score_world(world, parent, guards, anchor, folder)
    result = dict(metadata, scores=scores, guards=wall, route=route)
    write_json(folder / "results.json", result)
    print(
        label,
        scores["result"],
        "near/lost",
        sum(g["nearer"] + g["lost"] for g in wall),
        flush=True,
    )


def scale_swaps():
    ROOT.mkdir(parents=True, exist_ok=True)
    world, sky = load_world(PARENT)
    with np.load(EVIDENCE / "anchor.npz") as f:
        anchor = dict(f)
    bank = Bank(1024, "pearson_zoom")
    zm = bank.metric
    zm_scale = np.asarray(bank.scales)
    raw_scale = []
    for r in bank.rows:
        with np.load(OUT / "frames" / (r["id"] + ".npz")) as f:
            raw_scale.append(float(f["scale"]))
    raw_scale = np.asarray(raw_scale)
    ratios = []
    for raw, z in zip(bank.raw, zm, strict=True):
        valid = np.isfinite(raw) & np.isfinite(z) & (raw > 0.1) & (z > 0.1)
        ratios.append(
            float(np.median(raw[valid].astype("f4")) / np.median(z[valid].astype("f4")))
        )
    ratios = np.array(ratios)
    for label, shape, scale in [
        ("raw-shape-zoom-scale", bank.raw, zm_scale / ratios),
        ("zoom-shape-raw-scale", zm, raw_scale * ratios),
    ]:
        bank.metric = shape
        bank.scales = scale
        scene, stats, guards = fuse_bank(bank, world, anchor)
        evaluate_world(
            label,
            scene,
            sky,
            world,
            guards,
            anchor,
            {
                "fusion": stats,
                "scale": "matched per-view median calibrated depth",
                "frames": 1024,
            },
        )
    worlds = {
        k: load_world(p / "world.npz")[0]
        for k, p in [
            ("raw", RAW),
            ("zoom", ZOOM),
            ("raw-shape-zoom-scale", ROOT / "raw-shape-zoom-scale"),
            ("zoom-shape-raw-scale", ROOT / "zoom-shape-raw-scale"),
        ]
    }
    write_json(
        ROOT / "scale-audit.json",
        dict(
            **trace(worlds),
            median_calibrated_zoom_over_raw_percentiles=np.percentile(
                zm_scale / (raw_scale * ratios), [10, 50, 90]
            ).tolist(),
        ),
    )


if __name__ == "__main__":
    scale_swaps()

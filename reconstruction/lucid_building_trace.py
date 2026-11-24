"""Attribute lost building samples and final foreground depth to their source cameras."""

from collections import Counter

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_reference_fusion as fusion
from . import lucid_world as lucid
from .gaussian_cpu import fragments, render
from .geometry import pixels_at
from .lucid_building_surfaces import ANCHORS, read_view, silhouette
from .town import load_world


def foreground_sources(scene, cam, raw, valid, rows, row):
    samples = fragments(scene, cam)
    obs = render(scene, cam, samples=samples)
    near = valid & obs.supported & (obs.depth < raw - np.maximum(0.12, 0.1 * raw))
    px, ids, z, a = samples
    take = near.ravel()[px]
    px, ids, z, a = (v[take] for v in (px, ids, z, a))
    classes = Counter()
    sources = Counter()
    if len(px):
        order = np.lexsort((ids, z, px))
        px, ids, a = px[order], ids[order], a[order].astype(float)
        split = np.r_[0, np.flatnonzero(np.diff(px)) + 1]
        n = np.diff(np.r_[split, len(px)])
        cumulative = np.r_[0.0, np.cumsum(np.log1p(-a))]
        trans = np.exp(cumulative[:-1] - np.repeat(cumulative[split], n))
        crossing = (trans > 0.5) & (trans * (1 - a) <= 0.5) & (trans * (1 - a) > 1e-4)
        for source, count in zip(
            *np.unique(scene.sources[ids[crossing]], return_counts=True), strict=True
        ):
            origin = rows[source]
            key = (
                "self"
                if row["id"] == origin["id"]
                else "same_station"
                if row["camera"] == origin["camera"]
                else "other_station"
            )
            classes[key] += int(count)
            sources[origin["id"]] += int(count)
    return {
        "too_near": int(near.sum()),
        "depth_crossing": dict(classes),
        "weighted_mean_without_id": int(near.sum() - sum(classes.values())),
        "sources": dict(sources.most_common()),
    }


def run():
    root = lucid.OUT / "map-first-da2"
    rows = patrol.read(root / "references.json")["frames"]
    cams = [patrol.camera(r["pose"]) for r in rows]
    images, raw, depths, _added = map(
        list, zip(*(read_view(root, r) for r in rows), strict=True)
    )
    rects = {
        b["id"]: np.reshape(b["footprint_m"], (2, 2))
        for b in patrol.read(lucid.design.PLAN)["map"]["buildings"]
    }
    cloud = load_world(root / "world.npz")[0]
    results = {}
    for name, vertices in ANCHORS.items():
        i = next(i for i, r in enumerate(rows) if r["id"] == name)
        cam, row, rgb, z = cams[i], rows[i], images[i], depths[i]
        mask = (
            silhouette(z.shape, vertices)
            & np.isfinite(raw[i])
            & (raw[i] > 0.3)
            & (raw[i] < 160)
        )
        own = lucid.new_layer(cam, rgb, z, np.isfinite(z), i)
        uv, _ = cam.project(own.means)
        xy, inside = pixels_at(uv, cam)
        own = own.take(inside & mask[xy[:, 1], xy[:, 0]])
        agree, conflict, seen, pan = fusion.evidence(i, own, cams, rows, images, depths)
        keep = ((agree > 0) & (agree >= conflict)) | (
            (conflict == 0) & (pan | (seen == 0))
        )
        # XZ ray / footprint slab intersection in meters. No map points go into the reconstruction.
        eye = np.array(row["pose"][:2])
        rays = cam.rays()[mask][:, [0, 2]]
        with np.errstate(divide="ignore"):
            t = (rects[row["target"]][:, None, :] - eye) / rays
        near, far = t.min(0).max(1), t.max(0).min(1)
        hit = (far >= near) & (near > 0)
        d = raw[i][mask]
        results[name] = {
            "source_candidates": len(own),
            "kept": int(keep.sum()),
            "rejected_more_conflicts_than_agreements": int(
                (~keep & (conflict > agree)).sum()
            ),
            "rejected_no_positive_evidence": int((~keep & (conflict == 0)).sum()),
            "foreground": foreground_sources(cloud, cam, raw[i], mask, rows, row),
            "outline_rays": int(hit.sum()),
            "outline_near_m": float(np.median(near[hit])),
            "outline_far_m": float(np.median(far[hit])),
            "observed_on_outline_rays_m": float(np.median(d[hit])),
            "beyond_far": int((hit & (d > far + 0.75)).sum()),
        }
    write_report(root / "building-surfaces" / "attribution.json", results)
    print(results)


if __name__ == "__main__":
    run()

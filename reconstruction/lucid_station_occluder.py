"""Probe nearer stationary evidence when an already opaque global render hides a landmark."""

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_da2 as da2
from . import lucid_station_world as station
from .bundle import digest
from .gaussian_cpu import fragments, render
from .geometry import pixels_at
from .lucid_building_surfaces import (
    ANCHORS,
    make_figure,
    metrics,
    read_view,
    silhouette,
)
from .lucid_station_revisit import support
from .town import load_world, save_world
from .town_memory import SKY


def prefer_local(layer, cam, row, rect, height, global_view):
    uv, z = cam.project(layer.means)
    xy, inside = pixels_at(uv, cam)
    x, y = xy.T
    eye = np.array(row["pose"][:2])
    rays = cam.rays()[y, x][:, [0, 2]]
    bounds = np.reshape(rect, (2, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (bounds[:, None, :] - eye) / rays
    near = t.min(0).max(1)
    far = t.max(0).min(1)
    hit = (far > np.maximum(0.2, near)) & (near > 0)
    old = global_view.depth[y, x]
    # This is a coarse placement prior. The footprint supplies a direction and a tolerance;
    # Gaussian shapes and depths still come from the observed local RGB-D.
    gap = np.maximum.reduce([near - z, z - far, np.zeros_like(z)])
    oldgap = np.maximum.reduce([near - old, old - far, np.zeros_like(z)])
    near_evidence = (gap < np.linalg.norm(bounds[1] - bounds[0])) & (
        gap + 0.25 < oldgap
    )
    vertical = (layer.means[:, 1] > -0.15) & (layer.means[:, 1] < height + 1.0)
    return (
        inside
        & hit
        & near_evidence
        & vertical
        & global_view.supported[y, x]
        & (z < 0.88 * old)
    )


def run(root=da2.ROOT, out=station.OUT, st="C14"):
    rows = patrol.read(root / "references.json")["frames"]
    groups = station.groups(rows)
    seed = patrol.read(out / "walk.json")["seed_station"]
    buildings = {
        b["id"]: b for b in patrol.read(station.lucid.design.PLAN)["map"]["buildings"]
    }
    cams = [patrol.camera(r["pose"]) for r in rows]
    frozen = [read_view(root, r)[:2] for r in rows]
    depths = []
    parent = out / "revisited.npz"
    original = load_world(parent)[0]
    state = original
    protect = []
    for i, (row, cam) in enumerate(zip(rows, cams, strict=True)):
        with np.load(out / "local" / row["camera"] / row["id"] / "view.npz") as f:
            depths.append(f["z"])
        if row["camera"] == st:
            continue
        obs = render(state, cam)
        rgb, z = frozen[i]
        credible = (
            obs.supported
            & np.isfinite(z)
            & (abs(obs.depth - z) < np.maximum(0.12, 0.10 * z))
            & (abs(obs.rgb.astype(float) - rgb).mean(2) < 20)
        )
        if row["camera"] == seed:
            credible = obs.supported
        protect.append((cam, np.where(credible, obs.depth, np.nan)))
    local = load_world(out / "local" / st / "world.npz")[0]
    report = {}
    for i, row in groups[st]:
        b = buildings.get(row["target"])
        if b is None:
            continue
        cam = cams[i]
        own = local.take(local.sources == i)
        obs = render(state, cam)
        proposal = own.take(
            prefer_local(own, cam, row, b["footprint_m"], b["height_m"], obs)
        )
        same, other = support(proposal, i, cams, rows, depths, [v[0] for v in frozen])
        # Same-center support is deliberately tested as a provisional generative prior.
        # The strict different-center gate is available as the parent comparison.
        sample = proposal.take(same)
        keep = np.ones(len(sample), bool)
        for camera, target in protect:
            current = np.flatnonzero(keep)
            if not len(current):
                break
            px, ids, z, alpha = fragments(sample.take(current), camera)
            old = target.ravel()[px]
            conflict = (
                (alpha > 1 / 255.0)
                & np.isfinite(old)
                & (z < old + np.maximum(0.04, 0.02 * old))
            )
            keep[current[ids[conflict]]] = False
        state = state.append(sample.take(keep))
        report[row["id"]] = {
            "closer_on_map_rays": len(proposal),
            "same_station": int(same.sum()),
            "also_translated": int((other & same).sum()),
            "added": int(keep.sum()),
        }
    dest = out / "foreground-proposal.npz"
    save_world(dest, state, SKY)
    checked = harm = lost = 0
    for cam, reference in protect:
        valid = np.isfinite(reference)
        after = render(state, cam)
        checked += int(valid.sum())
        harm += int(
            (
                valid
                & after.supported
                & (after.depth < reference - np.maximum(0.12, 0.1 * reference))
            ).sum()
        )
        lost += int((valid & ~after.supported).sum())
    results = {}
    figures = []
    comparisons = []
    baseline = load_world(root / "world.npz")[0]
    for i, r in enumerate(rows):
        if r["id"] not in ANCHORS:
            continue
        rgb, z = frozen[i]
        mask = silhouette(z.shape, ANCHORS[r["id"]]) & (z > 0.3) & (z < 160)
        a = render(original, cams[i])
        b = render(state, cams[i])
        results[r["id"]] = {
            k: metrics(o, rgb, z, mask) for k, o in (("strict", a), ("proposal", b))
        }
        figures.append((r["id"], [rgb, a.rgb, b.rgb]))
        local_world = load_world(out / "local" / r["camera"] / "world.npz")[0]
        comparisons.append(
            (
                r["id"],
                [
                    rgb,
                    render(baseline, cams[i]).rgb,
                    render(local_world, cams[i]).rgb,
                    b.rgb,
                ],
            )
        )
    write_report(
        out / "foreground-proposal.json",
        {
            "station": st,
            "protected_views": len(protect),
            "protected_rays": checked,
            "new_front_on_protected": harm,
            "lost_on_protected": lost,
            "parent": digest(parent),
            "world_sha256": digest(dest),
            "counts": report,
            "buildings": results,
        },
    )
    make_figure(
        figures,
        ["Frozen reference", "Translation check", "Nearer surface proposal"],
        out / "foreground-proposal.png",
    )
    make_figure(
        comparisons,
        [
            "Original SDXL",
            "Previous global 3D",
            "All views at one station",
            "Connected 3D + foreground",
        ],
        out / "summary-buildings.png",
    )
    print(report, results)


if __name__ == "__main__":
    run()

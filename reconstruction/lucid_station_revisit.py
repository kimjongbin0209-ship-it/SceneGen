"""Revisit occluded local observations using reciprocal evidence from a different station."""

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_da2 as da2
from . import lucid_station_world as station
from .bundle import digest
from .gaussian_cpu import fragments, render
from .geometry import pixels_at
from .keyframe_mask import optical_center
from .lucid_building_surfaces import ANCHORS, metrics, read_view, silhouette
from .town import load_world, save_world
from .town_memory import SKY


def support(layer, origin, cams, rows, depths, images):
    """A depth sample from the other camera must return to the original texel."""
    cam = cams[origin]
    uv, own_z = cam.project(layer.means)
    first = optical_center(cam) - layer.means
    length = np.linalg.norm(first, axis=1)
    same = np.zeros(len(layer), bool)
    other = np.zeros(len(layer), bool)
    for j, c in enumerate(cams):
        if origin == j:
            continue
        is_pan = rows[origin]["camera"] == rows[j]["camera"]
        eye = optical_center(c)
        baseline = np.linalg.norm(eye - optical_center(cam))
        if baseline > 14:
            continue
        xy, z = c.project(layer.means)
        pix, inside = pixels_at(xy, c)
        x, y = pix.T
        measured = depths[j][y, x]
        color = abs(layer.rgb - images[j][y, x] / 255.0).mean(1)
        allow = (
            inside
            & (z > 0.3)
            & np.isfinite(measured)
            & (abs(z - measured) < np.maximum(0.12, 0.12 * z))
            & (color < 0.075)
        )
        if is_pan:
            same |= allow
            continue
        view = eye - layer.means
        cos = (first * view).sum(1) / (
            np.maximum(length * np.linalg.norm(view, axis=1), 1.0e-6)
        )
        allow &= (cos > 0.35) & (cos < np.cos(np.deg2rad(2)))
        if not allow.any():
            continue
        ids = np.flatnonzero(allow)
        back = eye + (layer.means[ids] - eye) * (measured[ids] / z[ids])[:, None]
        back_uv, back_z = cam.project(back)
        tol = np.maximum(0.1, 0.1 * own_z[ids])
        passed = (np.linalg.norm(uv[ids] - back_uv, axis=1) <= 1.5) & (
            abs(own_z[ids] - back_z) < tol
        )
        other[ids[passed]] = True
    return same, other


def run(root=da2.ROOT, out=station.OUT):
    rows = patrol.read(root / "references.json")["frames"]
    route = patrol.read(out / "walk.json")
    seed = route["seed_station"]
    world = load_world(out / "world.npz")[0]
    cams = [patrol.camera(r["pose"]) for r in rows]
    imgs = []
    depths = []
    seed_views = []
    for r, c in zip(rows, cams, strict=True):
        rgb, _, _, _ = read_view(root, r)
        imgs.append(rgb)
        with np.load(out / "local" / r["camera"] / r["id"] / "view.npz") as f:
            depths.append(f["z"])
        if r["camera"] == seed:
            seed_views.append((c, render(world, c)))
    trace = {}
    original = world
    groups = station.groups(rows)
    for st, group in station.walk_order(groups, seed):
        if st == seed:
            continue
        local = load_world(out / "local" / st / "world.npz")[0]
        for i, r in group:
            name = r["id"]
            own = local.take(local.sources == i)
            cam = cams[i]
            obs = render(world, cam)
            uv, z = cam.project(own.means)
            xy, inside = pixels_at(uv, cam)
            x, y = xy.T
            old = obs.depth[y, x]
            reorder = (
                inside & obs.supported[y, x] & (z < old - np.maximum(0.12, 0.12 * old))
            )
            eligible = inside & (reorder | ~obs.supported[y, x])
            own = own.take(eligible)
            same, other = support(own, i, cams, rows, depths, imgs)
            safe = own.take(same & other)
            keep = np.ones(len(safe), bool)
            # Protect the silhouette of every reliably rendered surface in both starting yaws,
            # using actual projected Gaussian footprints, before committing a nearer surface.
            for cc, old_obs in seed_views:
                px, ids, zz, alpha = fragments(safe, cc)
                ref = old_obs.depth.ravel()[px]
                bad = (
                    (alpha > 1 / 255.0)
                    & old_obs.supported.ravel()[px]
                    & (zz < ref + np.maximum(0.04, 0.02 * ref))
                )
                keep[ids[bad]] = False
            safe = safe.take(keep)
            world = world.append(safe)
            trace[name] = {
                "eligible": len(own),
                "pan": int(same.sum()),
                "different_center": int(other.sum()),
                "both": int((same & other).sum()),
                "added": len(safe),
                "old_ray_nearer_candidates": int(reorder.sum()),
            }
    dest = out / "revisited.npz"
    save_world(dest, world, SKY)
    detail = {}
    for i, r in enumerate(rows):
        if (
            station.lucid.design.PLAN.resolve()
            != station.lucid.design.HARBOR_PLAN.resolve()
            or r["id"] not in ANCHORS
        ):
            continue
        c = cams[i]
        rgb, raw, _, _ = read_view(root, r)
        mask = silhouette(raw.shape, ANCHORS[r["id"]]) & (raw > 0.3) & (raw < 160)
        detail[r["id"]] = {
            k: metrics(render(v, c), rgb, raw, mask)
            for k, v in (("walk", original), ("revisit", world))
        }
    write_report(
        out / "revisited.json",
        {
            "parent": digest(out / "world.npz"),
            "result": digest(dest),
            "net_add": len(world) - len(original),
            "frames": trace,
            "buildings": detail,
        },
    )
    print("registered from local worlds", len(world) - len(original), detail)


if __name__ == "__main__":
    run()

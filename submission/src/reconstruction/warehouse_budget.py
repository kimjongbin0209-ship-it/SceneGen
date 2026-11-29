"""Fixed-count warehouse ablation using reciprocal depth and an edge-weighted allocation."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .bundle import digest
from .gaussian_cpu import fragments, render
from .geometry import Cloud, pixels_at
from .keyframe_mask import optical_center
from .lucid_building_surfaces import metrics
from .town import load_world, save_world
from .town_geometry import camera_at

BUDGET = 128


def observation(src, name):
    with np.load(src / (name + ".npz")) as f, np.load(src / (name + "-depth.npz")) as d:
        if d["source"].item() != digest(src / (name + ".npz")):
            raise ValueError("RGB-D mismatch")
        return (
            camera_at(*f["pose"], size=f["rgb"].shape[1::-1]),
            f["rgb"],
            f["edit"],
            d["z"],
        )


def depth_pool(views, anchor_cam, region):
    (left, im, mask, da), (right, other, other_mask, db) = views
    y, x = np.where(mask)
    zz = da[y, x]
    xyz = optical_center(left) + left.rays()[y, x] * zz[:, None]
    uv, projected = right.project(xyz)
    xy, inside = pixels_at(uv, right)
    bx, by = xy.T
    left_ok = (zz > 0.4) & (zz < 100)
    shared = (
        left_ok & inside & other_mask[by, bx] & (projected > 0.4) & (db[by, bx] > 0.4)
    )
    agree = shared & (abs(db[by, bx] - projected) <= np.maximum(0.12, 0.10 * projected))
    right_xyz = optical_center(right) + right.rays()[by, bx] * db[by, bx, None]
    back, _ = left.project(right_xyz)
    reciprocal = agree & (np.linalg.norm(back - np.column_stack((x, y)), axis=1) <= 1.5)
    mid = (xyz + right_xyz) / 2
    uv, az = anchor_cam.project(mid)
    pix, valid = pixels_at(uv, anchor_cam)
    use = reciprocal & valid & (az > 0.4) & region[pix[:, 1], pix[:, 0]]
    idx = np.flatnonzero(use)
    idx = idx[np.unique(pix[idx], axis=0, return_index=True)[1]]
    mid = mid[idx]
    normal = optical_center(left) - mid
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    sigma = 0.70 * zz[idx] / left.focal
    color = (im[y[idx], x[idx]].astype(float) + other[by[idx], bx[idx]]) / 510.0
    cloud = Cloud(
        mid,
        normal,
        sigma[:, None, None] ** 2 * np.eye(3),
        color,
        np.full(len(mid), 0.94),
        np.full(len(mid), 100),
    )

    # Edge score uses only the two SDXL inputs and their registered DA2 depths.
    def edge(rgb, z):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4") / 255

        def grad(v):
            return np.hypot(cv2.Sobel(v, -1, 1, 0), cv2.Sobel(v, -1, 0, 1))

        return grad(gray) + grad(np.log(np.clip(z, 0.4, 100)).astype("f4"))

    score = np.minimum(edge(im, da)[y[idx], x[idx]], edge(other, db)[by[idx], bx[idx]])
    stages = {
        "left_edited": len(y),
        "shared": int(shared.sum()),
        "agree": int(agree.sum()),
        "round_trip": int(reciprocal.sum()),
        "target": int(use.sum()),
        "unique_target": len(idx),
    }
    return cloud, pix[idx], score, stages


def single_depth_pool(views, anchor_cam, region):
    """The existing RGB-D lift is applied independently to both fixed input RGBs."""
    clouds = []
    texels = []
    for cam, rgb, edit, z in views:
        y, x = np.where(edit & (z > 0.4) & (z < 100))
        d = z[y, x]
        xyz = optical_center(cam) + cam.rays()[y, x] * d[:, None]
        uv, az = anchor_cam.project(xyz)
        xy, inside = pixels_at(uv, anchor_cam)
        take = inside & (az > 0.4) & region[xy[:, 1], xy[:, 0]]
        n = optical_center(cam) - xyz
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        sigma = 0.70 * d / cam.focal
        clouds.append(
            Cloud(
                xyz,
                n,
                sigma[:, None, None] ** 2 * np.eye(3),
                rgb[y, x] / 255.0,
                np.full(len(x), 0.94),
                np.full(len(x), 100),
            ).take(take)
        )
        texels.append(xy[take])
    pixels = np.vstack(texels)
    # Interleave single-view evidence when both project to the same target texel.
    rng = np.random.default_rng(378)
    order = rng.permutation(len(pixels))
    ids = order[np.unique(pixels[order], axis=0, return_index=True)[1]]
    return clouds[0].append(clouds[1]).take(ids), pixels[ids]


def protect(cloud, guards, removal):
    keep = np.ones(len(cloud), bool)
    for _, cam, ref in guards:
        ids = np.flatnonzero(keep)
        if not len(ids):
            break
        px, source, z, alpha = fragments(cloud.take(ids), cam)
        rz = ref.ravel()[px]
        bad = np.isfinite(rz) & (alpha > 1 / 255)
        if not removal:
            bad &= z < rz + np.maximum(0.04, 0.02 * rz)
        keep[ids[source[bad]]] = False
    return keep


def spread(pixels, edge, budget, density):
    """Farthest-first surface sampling. Both variants start at the same texel."""
    if not budget:
        return np.array([], int)
    first = np.linalg.norm(pixels - np.median(pixels, axis=0), axis=1).argmin()
    weight = np.ones(len(pixels))
    if density:
        weight += 2.0 * np.minimum(edge / max(np.percentile(edge, 90), 1e-6), 1.0)
    chosen = []
    nearest = np.full(len(pixels), np.inf)
    current = first
    for _ in range(budget):
        chosen.append(current)
        nearest = np.minimum(nearest, ((pixels - pixels[current]) ** 2).sum(1))
        nearest[chosen] = -1.0
        current = np.argmax(nearest * weight**2)
    return np.array(chosen, int)


def seam_samples(vertices):
    parts = []
    for a, b in itertools.pairwise(vertices):
        length = round(np.linalg.norm(np.array(b) - a))
        parts.extend(np.linspace(a, b, max(1, length), endpoint=False))
    return np.unique(
        np.rint([*parts, vertices[-1]]).astype(int), axis=0, return_index=True
    )


def seam_evidence(obs, rgb, depth, line):
    """Per-pixel depth and directional edge tests in each ordered 5×5 neighborhood."""
    pts, ids = seam_samples(line)
    pts = pts[np.argsort(ids)]
    orientation = np.degrees(np.arctan2(*(pts[-1] - pts[0])[::-1]))
    angle = np.radians(orientation)

    def directional(im):
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f4")
        return abs(
            -np.sin(angle) * cv2.Sobel(g, -1, 1, 0)
            + np.cos(angle) * cv2.Sobel(g, -1, 0, 1)
        )

    old_grad = directional(rgb)
    measured = directional(obs.rgb)
    depths, edges = [], []
    for x, y in pts:
        tile = np.s_[y - 2 : y + 3, x - 2 : x + 3]
        ok = obs.supported[tile] & (
            abs(obs.depth[tile] - depth[tile]) <= np.maximum(0.12, 0.10 * depth[tile])
        )
        edge = measured[tile] >= max(20.0, 0.40 * old_grad[tile].max())
        depths.append(ok)
        edges.append(edge)
    return pts, np.stack(depths), np.stack(edges)


def continuity(obs, rgb, depth, line):
    _, depths, edges = seam_evidence(obs, rgb, depth, line)
    hit = (depths & edges).any(axis=(1, 2))
    streak = longest = 0
    for good in hit:
        streak = streak + 1 if good else 0
        longest = max(longest, streak)
    return {
        "samples": len(hit),
        "depth_support": int(depths.any(axis=(1, 2)).sum()),
        "appearance_edge": int(edges.any(axis=(1, 2)).sum()),
        "both": int(sum(hit)),
        "longest": int(longest),
    }


def donor_visibility(world, rows, protected):
    """Track strict visibility, protected-ray contacts, and total rendering weight."""
    unseen = np.ones(len(world), bool)
    eligible = unseen.copy()
    mass = np.zeros(len(world))
    for row in rows:
        cam = camera_at(*row["pose"], size=(384, 216))
        px, ids, z, alpha = fragments(world, cam)
        if not len(px):
            continue
        order = np.lexsort((ids, z, px))
        px, ids, alpha = px[order], ids[order], alpha[order].astype(float)
        starts = np.r_[0, np.flatnonzero(np.diff(px)) + 1]
        counts = np.diff(np.r_[starts, len(px)])
        prefix = np.r_[0.0, np.cumsum(np.log1p(-alpha))]
        # Include the termination-crossing fragment itself in the protected set.
        logs = prefix[:-1] - np.repeat(prefix[starts], counts)
        live = logs >= np.log(1.0e-4) - 1.0e-8
        unseen[ids[live]] = False
        guard = protected.get(row["id"])
        if guard is not None:
            eligible[ids[live & guard.ravel()[px]]] = False
        mass += np.bincount(
            ids[live], weights=alpha[live] * np.exp(logs[live]), minlength=len(world)
        )
    return unseen, eligible, mass


def evaluate(src, parent, out, donor_policy="protected"):
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((src / "pair.json").read_text())
    if digest(parent) != config["baseline_sha256"]:
        raise ValueError("Incorrect frozen scene")
    w, sky = load_world(parent)
    # The baseline's last 819 entries are the accepted C14 foreground proposal.
    with np.load(src / "anchor.npz") as f:
        anchor = dict(f)
    ac = camera_at(*anchor["pose"], size=anchor["rgb"].shape[1::-1])
    views = [observation(src, r["id"]) for r in config["pair"]]
    cloud, pixels, score, stages = depth_pool(views, ac, anchor["corner"])
    guard_rows = json.loads((src / "guards.json").read_text())
    with np.load(src / "guards.npz") as f:
        guards = [
            (r["id"], camera_at(*r["pose"], size=(384, 216)), f[r["id"]])
            for r in guard_rows
        ]
    valid = protect(cloud, guards, False)
    cloud, pixels, score = cloud.take(valid), pixels[valid], score[valid]
    donor_ids = np.arange(len(w) - 819, len(w))
    valid_donors = donor_ids[protect(w.take(donor_ids), guards, True)]
    if donor_policy == "local":
        spacing = cKDTree(w.means[donor_ids]).query(w.means[valid_donors], k=2)[0][:, 1]
    else:
        schedule = json.loads((src / "coverage.json").read_text())
        protected = {name: np.isfinite(ref) for name, _, ref in guards}
        protected["C14-02"] = anchor["region"]
        unseen, eligible, mass = donor_visibility(
            w, schedule["original"] + config["pair"], protected
        )
        stages["invisible_all_views"] = int(unseen.sum())
        valid_donors = np.flatnonzero(unseen if donor_policy == "hidden" else eligible)
        spacing = mass[valid_donors]
    mono, mono_pixels = single_depth_pool(views, ac, anchor["corner"])
    available = protect(mono, guards, False)
    mono, mono_pixels = mono.take(available), mono_pixels[available]
    number = min(len(cloud), len(mono), len(valid_donors), BUDGET)
    donors = valid_donors[np.argsort(spacing, kind="stable")[:number]]
    stays = np.ones(len(w), bool)
    stays[donors] = False
    stages.update(
        safe_single_depth_candidates=len(mono),
        safe_candidates=len(cloud),
        safe_donors=len(valid_donors),
        reallocated=number,
    )
    variants = {"existing": w}
    selections = {}
    for name in ["single_depth", "multi_depth", "corner_density"]:
        pool, xy, edges = (
            (mono, mono_pixels, np.zeros(len(mono)))
            if name == "single_depth"
            else (cloud, pixels, score)
        )
        sel = spread(xy, edges, number, name == "corner_density")
        variants[name] = w.take(stays).append(pool.take(sel)) if number else w
        selections[name] = sel
        if len(variants[name]) != len(w):
            raise AssertionError("Budget changed")
    # The independent side observation first enters here, after the worlds are fixed.
    side_id = config["heldout"]["id"]
    sc, srgb, _, sd = observation(src, side_id)
    seam = json.loads((src / "side-seam.json").read_text())
    if seam["frame"] != side_id or seam["rgb_archive_sha256"] != digest(
        src / (side_id + ".npz")
    ):
        raise ValueError("Held-out annotation and RGB differ")
    line = seam["vertices"]
    results = {}
    for name, world in variants.items():
        save_world(out / (name + ".npz"), world, sky)
        img = render(world, ac)
        side = render(world, sc)
        results[name] = {
            "count": len(world),
            "warehouse": metrics(img, anchor["rgb"], anchor["depth"], anchor["region"]),
            "side": continuity(side, srgb, sd, line),
            "guards": [],
        }
        for label, frame in [("warehouse", img.rgb), ("side", side.rgb)]:
            cv2.imwrite(
                str(out / (name + "-" + label + ".png")),
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            )
    for identity, cam, ref in guards:
        prior = render(w, cam)
        good = np.isfinite(ref)
        for name, world in variants.items():
            obs = prior if name == "existing" else render(world, cam)
            conflict = (
                good
                & obs.supported
                & (obs.depth < prior.depth - np.maximum(0.12, 0.1 * prior.depth))
            )
            lost = good & prior.supported & ~obs.supported
            results[name]["guards"].append(
                {
                    "id": identity,
                    "rays": int(good.sum()),
                    "nearer": int(conflict.sum()),
                    "lost": int(lost.sum()),
                    "max_shift": float(
                        abs(prior.depth - obs.depth)[good].max(initial=0)
                    ),
                }
            )
    np.savez_compressed(
        out / "selections.npz",
        donors=donors,
        single_pixels=mono_pixels,
        pixels=pixels,
        edge_score=score,
        **selections,
    )
    (out / "ablation.json").write_text(
        json.dumps(
            {
                "donor_policy": donor_policy,
                "stages": stages,
                "variants": results,
                "training_ids": [r["id"] for r in config["pair"]],
                "heldout_id": side_id,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        stages, {k: (v["warehouse"], v["side"]) for k, v in results.items()}, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["inputs", "parent", "output"]:
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--donors", choices=["local", "hidden", "protected"], default="protected"
    )
    args = p.parse_args()
    evaluate(args.inputs, args.parent, args.output, args.donors)

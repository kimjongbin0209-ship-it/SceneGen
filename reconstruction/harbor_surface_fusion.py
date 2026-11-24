"""Cross-fit local metric scales on independent stereo patches, fuse and test frozen XYZ."""

import json
from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .geometry import Cloud
from .harbor_dense_capture import EVIDENCE, PARENT, write_json
from .harbor_dense_fusion import BUDGET, Bank, fuse_bank, guard_setup
from .harbor_surface_audit import ROOT, ZOOM, evaluate_world
from .harbor_surface_tracks import bounds
from .keyframe_mask import optical_center
from .town import load_world, save_world
from .warehouse_budget import protect


def surface_scales(xyz, uv, log_ratio):
    """Leave this patch out. Independent 11px support windows, same local 3D slab and image neighborhood."""
    n = len(xyz)
    factors = np.full((n, 2), np.nan)
    evidence = np.zeros(n, int)
    for i in range(n):
        du = np.max(abs(uv - uv[i]), axis=2)
        dist = np.linalg.norm(xyz - xyz[i], axis=1)
        nearby = (du.max(1) < 65) & (du.min(1) >= 11) & (dist < 1.8)
        ids = np.flatnonzero(nearby)
        ids = ids[np.argsort(dist[ids], kind="stable")]
        # Distinct non-overlapping calibration patches in both source and target.
        take = []
        for j in ids:
            if not take or (np.max(abs(uv[take] - uv[j]), axis=2) >= 11).all():
                take.append(j)
        if len(take) < 3:
            continue
        # Local tangent planes come only from independent triangulated supports.
        # Drop one-dimensional texture and depth layers unrelated to this surface.
        best = []
        for a, b, c in combinations(take[:12], 3):
            normal = np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a])
            size = np.linalg.norm(normal)
            if size < 0.025:
                continue
            normal /= size
            if abs((xyz[i] - xyz[a]) @ normal) > 0.12:
                continue
            ok = np.asarray(take)[abs((xyz[take] - xyz[a]) @ normal) < 0.12]
            if len(ok) > len(best):
                best = ok
        if len(best) < 3:
            continue
        evidence[i] = len(best)
        val = log_ratio[best]
        center = np.median(val, axis=0)
        if (np.median(abs(val - center), axis=0) > 0.15).any():
            continue
        # Reject unconstrained metric extrapolation.
        scale = np.exp(center)
        if ((scale >= 0.25) & (scale <= 4.0)).all():
            factors[i] = scale
    return factors, evidence


def sample(image, uv):
    return cv2.remap(
        image.astype("f4"),
        uv[:, 0, None].astype("f4"),
        uv[:, 1, None].astype("f4"),
        cv2.INTER_LINEAR,
    )[:, 0]


def extract(bank, tracks, control=False):
    valid = tracks["control"] == control
    views, xyz, rect, conf = [
        tracks[k][valid] for k in ("views", "xyz", "rect_uv", "confidence")
    ]
    n = len(xyz)
    tri = np.zeros((n, 2))
    depth = tri.copy()
    raw = tri.copy()
    uv = np.zeros((n, 2, 2))
    color = np.zeros((n, 2, 3))
    origins = np.zeros_like(color)
    for axis in (0, 1):
        for j in np.unique(views[:, axis]):
            ix = np.flatnonzero(views[:, axis] == j)
            cam = bank.cameras[j]
            coords, z = cam.project(xyz[ix])
            uv[ix, axis] = coords
            tri[ix, axis] = z
            # Control tracks have a displaced right row. They are used only to audit geometrical clustering.
            depth[ix, axis] = sample(bank.metric[j], coords) * bank.scales[j]
            raw[ix, axis] = sample(bank.raw[j], coords) * bank.raw_scales[j]
            color[ix, axis] = sample(bank.color[j], coords) / 255
            origins[ix, axis] = optical_center(cam)
    if not control and ((tri <= 0).any() or (depth <= 0).any() or (raw <= 0).any()):
        raise ValueError(
            "A visible appearance track must be in front of both native cameras"
        )
    ratios = np.zeros_like(tri) if control else np.log(tri / depth)
    scales = np.full_like(ratios, np.nan)
    support = np.zeros(n, int)
    for pair in np.unique(views, axis=0):
        ix = np.flatnonzero((views == pair).all(1))
        scales[ix], support[ix] = surface_scales(xyz[ix], rect[ix], ratios[ix])
    return {
        "views": views,
        "tri": tri,
        "d": depth,
        "raw": raw,
        "uv": uv,
        "color": color,
        "eyes": origins,
        "xyz": xyz,
        "factors": scales,
        "support": support,
        "confidence": conf,
    }


def hypotheses(bank, data, aligned):
    ref = data["xyz"]
    eyes = data["eyes"]
    truth = data["tri"]
    rays = (ref[:, None, :] - eyes) / truth[..., None]
    depth = data["d"] * (data["factors"] if aligned else 1.0)
    xyz = (eyes + rays * depth[..., None]).mean(1)
    usable = np.isfinite(data["factors"]).all(1)
    errs = np.full((len(ref), 2), np.inf)
    reciprocal = errs.copy()
    for axis in (0, 1):
        for j in np.unique(data["views"][:, axis]):
            ix = np.flatnonzero((data["views"][:, axis] == j) & usable)
            if not len(ix):
                continue
            other = 1 - axis
            cam = bank.cameras[j]
            uv, z = cam.project(
                eyes[ix, other] + rays[ix, other] * depth[ix, other, None]
            )
            errs[ix, axis] = abs(z - depth[ix, axis]) / np.maximum(depth[ix, axis], 0.1)
            reciprocal[ix, axis] = np.linalg.norm(uv - data["uv"][ix, axis], axis=1)
    consistent = usable & (errs.max(1) <= 0.10) & (reciprocal.max(1) <= 1.5)
    return xyz, depth, usable, consistent


def feature_fusion(bank, data, depth, usable):
    """Weighted least squares on two RGB feature positions and two independent metric depths."""
    xyz = data["xyz"].copy()
    ids = np.flatnonzero(usable)
    if not len(ids):
        return xyz, usable.copy()
    matrices = np.stack(
        [bank.cameras[i].world_to_camera for i in data["views"][ids].ravel()]
    ).reshape(-1, 2, 3, 4)
    rotations = matrices[..., :3]
    pixels = data["uv"][ids]
    focal = bank.cameras[0].intrinsic[[0, 1], [0, 1]]
    principal = bank.cameras[0].intrinsic[:2, 2]
    scales = np.maximum(0.12, 0.06 * depth[ids])
    p = xyz[ids]

    def observe(p):
        local = (rotations @ p[:, None, :, None])[..., 0] + matrices[..., 3]
        z = local[..., 2]
        q = local[..., :2] / z[..., None]
        return z, q, q * focal + principal

    for _ in range(4):
        z, q, uv = observe(p)
        j = (
            focal[None, None, :, None]
            * (rotations[..., :2, :] - q[..., None] * rotations[..., 2:3, :])
            / z[..., None, None]
        )
        jac = np.concatenate(
            (j / 0.55, rotations[..., 2:3, :] / scales[..., None, None]), axis=2
        ).reshape(-1, 6, 3)
        residual = np.concatenate(
            ((uv - pixels) / 0.55, ((z - depth[ids]) / scales)[..., None]), axis=2
        ).reshape(-1, 6, 1)
        jt = jac.swapaxes(1, 2)
        p -= np.linalg.solve(jt @ jac + 1e-8 * np.eye(3), jt @ residual)[..., 0]
    z, q, uv = observe(p)
    passed = np.zeros(len(xyz), bool)
    passed[ids] = (
        (np.linalg.norm(uv - pixels, axis=2).max(1) <= 1.5)
        & (abs(z - depth[ids]) <= np.maximum(0.12, 0.10 * z)).all(1)
        & (z > 0).all(1)
    )
    xyz[ids] = p
    return xyz, passed


def apply_patches(bank, data):
    """Apply cross-fitted pair-local scales only on bounded, appearance/depth-consistent image patches."""
    changed = 0
    updated_views = 0
    for j in np.unique(data["views"]):
        ids, axis = np.where((data["views"] == j) & np.isfinite(data["factors"]))
        if not len(ids):
            continue
        d = bank.metric[j].astype("f4")
        im = bank.color[j].astype("f4")
        h, w = d.shape
        total = np.zeros_like(d)
        logsum = np.zeros_like(d)
        for n, side in zip(ids, axis, strict=True):
            x, y = np.rint(data["uv"][n, side]).astype(int)
            roi = np.s_[max(0, y - 5) : min(h, y + 6), max(0, x - 5) : min(w, x + 6)]
            yy, xx = np.mgrid[
                max(0, y - 5) : min(h, y + 6), max(0, x - 5) : min(w, x + 6)
            ]
            weight = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 18)
            weight *= (abs(im[roi] - im[y, x]).mean(-1) < 30) & (
                abs(d[roi] - d[y, x]) < 0.10 * d[y, x]
            )
            total[roi] += weight
            logsum[roi] += weight * np.log(data["factors"][n, side])
        mask = total > 0.06
        d[mask] *= np.exp(logsum[mask] / total[mask])
        changed += int(mask.sum())
        updated_views += int(mask.any())
        bank.metric[j] = d
    return {"local_depth_pixels": changed, "locally_adjusted_views": updated_views}


def stat(v):
    return (
        [round(float(x), 5) for x in np.percentile(v, [10, 50, 90])]
        if np.size(v)
        else []
    )


def fit_attributes(bank, cloud, ids, data, target, freeze):
    """Same two-view RGB, reprojection and metric-depth losses. Only XYZ gradient routing changes."""
    w = cloud
    initial = torch.from_numpy(w.means.astype("f4"))
    delta = torch.zeros_like(initial, requires_grad=not freeze)
    colors = torch.nn.Parameter(torch.from_numpy(w.rgb.astype("f4")).clone())
    cams = [bank.cameras[j] for j in data["views"][ids].ravel()]
    matrix = torch.from_numpy(
        np.stack([c.world_to_camera for c in cams])
        .reshape(len(ids), 2, 3, 4)
        .astype("f4")
    )
    k = torch.from_numpy(
        np.stack([c.intrinsic for c in cams]).reshape(len(ids), 2, 3, 3).astype("f4")
    )
    uv_target = torch.tensor(data["uv"][ids], dtype=torch.float32)
    z_target = torch.tensor(target[ids], dtype=torch.float32)
    rgb_target = torch.tensor(data["color"][ids], dtype=torch.float32)
    opt = torch.optim.Adam([colors] if freeze else [colors, delta], lr=0.012)
    loss_history = []
    for step in range(100):
        xyz = initial + 0.06 * delta.tanh()
        cam = (matrix[..., :3] @ xyz[:, None, :, None]).squeeze(-1) + matrix[..., 3]
        pix = (k @ cam[..., None]).squeeze(-1)
        uv = pix[..., :2] / pix[..., 2:]
        rgb = F.smooth_l1_loss(
            colors[:, None, :].expand_as(rgb_target), rgb_target, beta=0.05
        )
        residual = F.smooth_l1_loss(uv, uv_target, beta=0.6)
        depth = F.smooth_l1_loss(cam[..., 2], z_target, beta=0.12)
        loss = rgb + 0.1 * residual + depth
        opt.zero_grad()
        loss.backward()
        opt.step()
        if freeze and delta.grad is not None:
            raise AssertionError("XYZ gradient escaped stop")
        if step in (0, 99):
            loss_history.append(float(loss.detach()))
    centers = (initial + 0.06 * delta.tanh()).detach().numpy()
    if freeze and not np.array_equal(w.means, centers):
        raise AssertionError("Center drift in frozen arm")
    final = replace(w, means=centers, rgb=colors.detach().numpy().clip(0, 1))
    return final, loss_history


def geometry_measure(start, proposed, ref, cam_views):
    """Robust camera-axis depth span and local normal spread; tiny groups remain unreported."""
    spans = []
    thickness = []
    for pair in np.unique(cam_views, axis=0):
        ids = np.flatnonzero((cam_views == pair).all(1))
        if len(ids) < 4:
            continue
        coords = ref[ids]
        axes = np.linalg.svd(coords - coords.mean(0), full_matrices=False)[2]
        # Reference orientation comes solely from independent image triangulation.
        for axis, out in [(axes[0], spans), (axes[-1], thickness)]:
            old = np.ptp(start[ids] @ axis)
            new = np.ptp(proposed[ids] @ axis)
            if old > 0.005:
                out.append(float(new / old))
    return {
        "surface_extent_ratio_p10_p50_p90": stat(spans),
        "normal_thickness_ratio_p10_p50_p90": stat(thickness),
        "thickness_groups": len(thickness),
    }


def cloud_from_tracks(ids, data, xyz, depth, focal):
    ref = data["eyes"][ids, 0] - xyz[ids]
    normal = ref / np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-8)
    sigma = np.clip(3 * depth[ids].mean(1) / focal, 0.009, 0.16)
    return Cloud(
        xyz[ids].astype("f4"),
        normal.astype("f4"),
        (sigma[:, None, None] ** 2 * np.eye(3)).astype("f4"),
        data["color"][ids, 0].astype("f4"),
        np.full(len(ids), 0.86, "f4"),
        np.full(len(ids), 201, "u2"),
    )


def write_variant(label, base, slots, local, sky):
    if len(local) != len(slots):
        raise ValueError("Unbalanced local Gaussian allocation")
    new = base.take(np.arange(len(base)))
    for field in vars(new):
        getattr(new, field)[slots] = getattr(local, field)
    path = ROOT / label
    path.mkdir(exist_ok=True)
    save_world(path / "world.npz", new, sky)


def run():
    ROOT.mkdir(exist_ok=True)
    bank = Bank(1024, "pearson_zoom")
    bank.raw_scales = []
    from .harbor_dense_capture import OUT

    for row in bank.rows:
        with np.load(OUT / "frames" / (row["id"] + ".npz")) as f:
            bank.raw_scales.append(float(f["scale"]))
    world, sky = load_world(PARENT)
    zoom = load_world(ZOOM / "world.npz")[0]
    with np.load(EVIDENCE / "anchor.npz") as f:
        anchor = dict(f)
    guards, all_guards, donors = guard_setup(world, anchor)
    with np.load(ROOT / "tracks.npz") as f:
        data = extract(bank, f)
        null = extract(bank, f, True)
    first = len(zoom) - BUDGET
    lo, hi = bounds()
    # Only the legacy warehouse allocation and new centers inside the warehouse volume may be replaced.
    # Unused slots get their unique, original donor back. All other zoom Gaussians stay bit-identical.
    count = json.loads((ZOOM / "results.json").read_text())["fusion"]["corner_inserted"]
    slots = np.flatnonzero(
        (np.arange(BUDGET) < count)
        | ((zoom.means[first:] >= lo) & (zoom.means[first:] <= hi)).all(1)
    )
    if len(np.unique(donors[:BUDGET])) != BUDGET or len(zoom) != len(world):
        raise ValueError("Invalid donor budget")
    base = zoom.take(np.arange(len(zoom)))
    for field in vars(base):
        getattr(base, field)[first + slots] = getattr(world, field)[donors[slots]]
    base_path = ROOT / "prune-only"
    base_path.mkdir(exist_ok=True)
    save_world(base_path / "world.npz", base, sky)
    # All construction and optimizer settings are frozen prior to reading C40. Render outputs in a separate stage.
    variants = {"prune-only": {"slots": len(slots), "inserted": 0}}
    diagnostics = {
        "tracks": len(data["xyz"]),
        "negative_tracks": len(null["xyz"]),
        "supported_null": int((null["support"] >= 3).sum()),
        "supported_true": int((data["support"] >= 3).sum()),
        "calibration_patches": int(np.isfinite(data["factors"]).all(1).sum()),
    }
    for key in ("raw", "d"):
        rel = data[key] / data["tri"]
        diagnostics[key + "_relative_disagreement_p10_p50_p90"] = stat(
            abs(np.log(rel[:, 0] / rel[:, 1]))
        )
        diagnostics[key + "_metric_absrel_p10_p50_p90"] = stat(abs(rel - 1))
    for aligned, variant in ((False, "match-only"), (True, "local-aligned")):
        xyz, depth, usable, consistent = hypotheses(bank, data, aligned)
        if aligned:
            rel = depth[usable] / data["tri"][usable]
            diagnostics["heldout_patch_errors"] = {
                label: stat(abs(depths[usable] / data["tri"][usable] - 1))
                for label, depths in [("global", data["d"]), ("local", depth)]
            }
            diagnostics["local_scales"] = stat(data["factors"][usable])
            diagnostics["pair_log_scale_disagreement"] = {
                label: stat(abs(np.log(r[:, 0] / r[:, 1])))
                for label, r in [
                    ("global", data["d"][usable] / data["tri"][usable]),
                    ("local", rel),
                ]
            }
        depth_only_count = int(consistent.sum())
        xyz, consistent = feature_fusion(bank, data, depth, usable)
        poolids = np.flatnonzero(consistent)
        selected = np.array([], int)
        if len(poolids):
            order = poolids[np.argsort(-data["confidence"][poolids], kind="stable")]
            _, u = np.unique(
                np.floor(xyz[order] / 0.06).astype(int), axis=0, return_index=True
            )
            selected = order[np.sort(u)]

        cand = cloud_from_tracks(selected, data, xyz, depth, bank.cameras[0].focal)
        safe = protect(cand, all_guards, False)
        ids = selected[safe][: len(slots)]
        cand = cand.take(np.flatnonzero(safe)[: len(slots)])

        metadata = {
            "slots": len(slots),
            "independent_scale_tests": int(usable.sum()),
            "depth_only_round_trip": depth_only_count,
            "feature_and_depth_pass": len(poolids),
            "unique_voxels": len(selected),
            "protected_safe": int(safe.sum()),
            "inserted": len(ids),
        }

        write_variant(variant, base, first + slots[: len(ids)], cand, sky)
        variants[variant] = metadata
        if aligned:
            for freeze, name in [(False, "local-xyz-on"), (True, "local-xyz-stop")]:
                proposal, history = (
                    fit_attributes(bank, cand, ids, data, depth, freeze)
                    if len(ids)
                    else (cand, [])
                )
                safe_fit = protect(proposal, all_guards, False)
                proposal.means[~safe_fit] = cand.means[~safe_fit]
                delta = np.linalg.norm(proposal.means - cand.means, axis=1)
                write_variant(name, base, first + slots[: len(ids)], proposal, sky)
                variants[name] = {
                    **metadata,
                    "center_gradient": not freeze,
                    "color_gradient": True,
                    "loss_start_end": history,
                    "center_moved": int((delta > 1e-6).sum()),
                    "max_shift_m": float(delta.max(initial=0)),
                    "restored": int((~safe_fit).sum()),
                    **geometry_measure(
                        cand.means,
                        proposal.means,
                        data["xyz"][ids],
                        data["views"][ids],
                    ),
                }
            np.savez_compressed(
                ROOT / "fit-tracks.npz",
                views=data["views"],
                xyz=data["xyz"],
                uv=data["uv"],
                tri_depth=data["tri"],
                zoom_depth=data["d"],
                local_scales=data["factors"],
                confidence=data["confidence"],
                selected=ids,
            )
    patch_stats = apply_patches(bank, data)
    global_scene, global_stats, _ = fuse_bank(bank, world, anchor)
    patch_dir = ROOT / "full-local-depth"
    patch_dir.mkdir(exist_ok=True)
    save_world(patch_dir / "world.npz", global_scene, sky)
    variants["full-local-depth"] = {**patch_stats, "fusion": global_stats}
    write_json(ROOT / "local-diagnosis.json", diagnostics)
    write_json(ROOT / "construction.json", variants)
    print(diagnostics, variants, flush=True)
    for name, metadata in variants.items():
        scene, sky = load_world(ROOT / name / "world.npz")
        evaluate_world(name, scene, sky, world, guards, anchor, metadata)


if __name__ == "__main__":
    run()

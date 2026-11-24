"""Triangulate jointly edited pixels only, keep all centers fixed, and re-render the protected poses."""

import json
from collections import Counter
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .gaussian_cpu import fragments, render
from .geometry import Cloud
from .harbor_dense_capture import EVIDENCE, PARENT, write_json
from .harbor_dense_fusion import guard_setup
from .harbor_endpoint_capture import BASE, OUT, auxiliary
from .harbor_surface_audit import RAW
from .keyframe_mask import optical_center
from .town import load_world, save_world
from .warehouse_budget import continuity, observation, protect, seam_evidence

CONDITIONS = {
    "standard-joint": ("standard", "joint", 512),
    "high-independent": ("high", "independent", 1280),
    "high-joint-downsampled": ("high", "joint", 512),
    "high-joint": ("high", "joint", 1280),
    "outline-joint": ("outline", "joint", 1280),
}


DIRECTIONAL = {"directional-joint": ("directional", "joint", 1280)}


def patch_search(src, dst, mask, x, y, dy, lo, hi, r, scale, counts):
    h, w = src.shape
    yy = y + dy
    lo = max(r, int(np.floor(lo)))
    hi = min(w - r - 1, int(np.ceil(hi)))
    if lo >= hi - 3 or y < r or y >= h - r or yy < r or yy >= h - r:
        counts["off_screen"] += 1
        return None
    p = src[y - r : y + r + 1, x - r : x + r + 1]
    if p.std() < 5.5:
        counts["low_contrast"] += 1
        return None
    cc = cv2.matchTemplate(
        dst[yy - r : yy + r + 1, lo - r : hi + r + 1], p, cv2.TM_CCOEFF_NORMED
    )[0]
    if not mask[yy, lo : hi + 1].any():
        counts["outside_mask"] += 1
        return None
    cc[~mask[yy, lo : hi + 1]] = -2
    i = int(cc.argmax())
    peak = float(cc[i])
    if peak < 0.84:
        counts["low_ncc"] += 1
        return None
    radius = max(2, int(np.ceil(2.5 * scale)))
    others = cc.copy()
    others[max(0, i - radius) : i + radius + 1] = -2
    if peak - float(others.max()) < 0.06:
        counts["ambiguous"] += 1
        return None
    counts["accepted"] += 1
    offset = 0.0
    if 0 < i < len(cc) - 1 and cc[i - 1 : i + 2].min() > 0:
        den = 2 * cc[i] - cc[i - 1] - cc[i + 1]
        if den > 1e-6:
            offset = np.clip(0.5 * (cc[i + 1] - cc[i - 1]) / den, -0.5, 0.5)
    return lo + i + offset, peak


def measure(cams, rgbs, masks, plan):
    a, b = cams
    w, h = a.width, a.height
    scale = w / 384.0
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgbs]
    eye = optical_center(a)
    eye2 = optical_center(b)
    translation = a.world_to_camera[:, :3] @ (eye2 - eye)
    if (
        max(abs(translation[1:])) > 1e-6
        or translation[0] <= 0
        or not np.allclose(a.world_to_camera[:, :3], b.world_to_camera[:, :3])
    ):
        raise ValueError("Unrectified stereo cameras")
    d0, d1 = plan["height_range_m"]
    xz = plan["proxy_xz"]
    center = np.array([xz[0], 0.5 * (d0 + d1), xz[1]])
    zcenter = a.project(center[None])[1][0]
    fb = a.focal * translation[0]
    disparity = (fb / (zcenter + 3.5), fb / max(1.0, zcenter - 3.5))
    rr = max(4, round(4.0 * scale))
    block = max(3, 2 * int(scale) + 1)
    valid = [
        cv2.erode(
            v.astype("u1"),
            np.ones((2 * rr + 3, 2 * rr + 3), "u1"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        for v in masks
    ]
    features = cv2.goodFeaturesToTrack(
        gray[0],
        5500,
        0.002,
        max(2.0, 1.7 * scale),
        mask=valid[0].astype("u1"),
        blockSize=block,
    )
    feats = (
        np.empty((0, 2), int)
        if features is None
        else np.rint(features.reshape(-1, 2)).astype(int)
    )
    yy, xx = np.mgrid[:h, :w]
    st = max(3, round(3.0 * scale))
    edge = abs(cv2.Sobel(gray[0], cv2.CV_32F, 1, 0))
    y, x = np.where(
        valid[0] & (xx % st == st // 2) & (yy % st == st // 2) & (edge > 22)
    )
    pts = np.unique(np.vstack((feats, np.c_[x, y])), axis=0)

    forward_counts, reverse_counts, control = Counter(), Counter(), Counter()

    def reciprocal(x, y, dy):
        v = patch_search(
            gray[0],
            gray[1],
            valid[1],
            x,
            y,
            dy,
            x - disparity[1],
            x - disparity[0],
            rr,
            scale,
            forward_counts if dy == 0 else control,
        )
        if v is None:
            return None
        u, peak = v
        ux = round(u)
        yy = y + dy
        back = patch_search(
            gray[1],
            gray[0],
            valid[0],
            ux,
            yy,
            -dy,
            ux + disparity[0],
            ux + disparity[1],
            rr,
            scale,
            reverse_counts if dy == 0 else control,
        )
        if back is None or abs(back[0] - x - (ux - u)) > 0.85 * scale:
            return None
        ca = rgbs[0][y - 2 : y + 3, x - 2 : x + 3].mean((0, 1))
        cb = rgbs[1][yy - 2 : yy + 3, ux - 2 : ux + 3].mean((0, 1))
        if abs(ca - cb).mean() > 35:
            return None
        return x, y, u, yy, min(peak, back[1])

    pos = []
    negative = 0
    for x, y in pts:
        positive = reciprocal(x, y, 0)
        negative += int(reciprocal(x, y, round(19 * scale)) is not None)
        if positive is not None:
            pos.append(positive)
    stats = {
        "probes": len(pts),
        "reciprocal": len(pos),
        "wrong_row_reciprocal": negative,
    }
    stats.update(
        forward=dict(forward_counts),
        reverse=dict(reverse_counts),
        mask_gray_std=[
            round(float(g[m].std()), 2) if m.any() else None
            for g, m in zip(gray, valid, strict=True)
        ],
    )
    if not pos:
        return (
            np.empty((0, 3)),
            np.empty((0, 2, 2)),
            np.empty(0),
            stats | {"lk": 0, "triangulated": 0, "neighbor_supported": 0},
        )
    pos = np.asarray(pos)
    left = pos[:, :2].astype("f4").reshape(-1, 1, 2)
    right = pos[:, 2:4].astype("f4").reshape(-1, 1, 2)
    opts = {
        "winSize": (2 * rr + 1, 2 * rr + 1),
        "maxLevel": 0,
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
    }
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(*gray, left, right.copy(), **opts)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(
        gray[1], gray[0], forward, left.copy(), **opts
    )
    p, q = left[:, 0], forward[:, 0]
    good = (
        ok.ravel().astype(bool)
        & ok2.ravel().astype(bool)
        & (np.linalg.norm(back[:, 0] - p, axis=1) < 0.85 * scale)
        & (np.linalg.norm(q - right[:, 0], axis=1) < 1.1 * scale)
        & (abs(p[:, 1] - q[:, 1]) < 0.65 * scale)
    )
    target_xy = np.rint(q).astype(int)
    good &= valid[1][
        np.clip(target_xy[:, 1], 0, h - 1), np.clip(target_xy[:, 0], 0, w - 1)
    ]
    p, q, score = p[good].astype("f8"), q[good].astype("f8"), pos[good, 4]
    stats["lk"] = len(p)
    if not len(p):
        return (
            np.empty((0, 3)),
            np.empty((0, 2, 2)),
            score,
            stats | {"triangulated": 0, "neighbor_supported": 0},
        )
    homo = cv2.triangulatePoints(
        a.intrinsic @ a.world_to_camera, b.intrinsic @ b.world_to_camera, p.T, q.T
    ).T
    xyz = homo[:, :3] / homo[:, 3, None]
    uv, z = a.project(xyz)
    vq, zq = b.project(xyz)
    va = xyz - eye
    vb = xyz - eye2
    cos = (va * vb).sum(1) / np.maximum(
        np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1), 1e-9
    )
    ok = (
        (z > 0.5)
        & (zq > 0.5)
        & (cos < np.cos(np.deg2rad(2.5)))
        & (cos > 0.5)
        & (np.linalg.norm(uv - p, axis=1) <= 1.2 * scale)
        & (np.linalg.norm(vq - q, axis=1) <= 1.2 * scale)
        & (np.linalg.norm(xyz[:, [0, 2]] - xz, axis=1) <= 2.6)
        & (xyz[:, 1] >= d0 - 0.3)
        & (xyz[:, 1] <= d1 + 0.3)
    )
    xyz, p, q, score = xyz[ok], p[ok], q[ok], score[ok]
    stats["triangulated"] = len(p)
    keep = np.zeros(len(xyz), bool)
    if len(xyz):
        tree = cKDTree(xyz)
        for i, group in enumerate(tree.query_ball_point(xyz, 1.0)):
            # Require spatially separate evidence in both views, not just adjacent pixels on a line.
            near = sorted(
                (j for j in group if j != i),
                key=lambda j: np.linalg.norm(xyz[j] - xyz[i]),
            )
            independent = []
            for j in near:
                old = [i, *independent]
                if (
                    min(
                        np.max(abs(p[old] - p[j]), axis=1).min(),
                        np.max(abs(q[old] - q[j]), axis=1).min(),
                    )
                    > 2 * rr
                ):
                    independent.append(j)
                    if len(independent) == 8:
                        break
            for j, k, l in combinations(independent, 3):
                normal = np.cross(xyz[k] - xyz[j], xyz[l] - xyz[j])
                length = np.linalg.norm(normal)
                if length > 0.012 and abs((xyz[i] - xyz[j]) @ normal) / length < 0.10:
                    keep[i] = True
                    break
    stats["neighbor_supported"] = int(keep.sum())
    return xyz[keep], np.stack((p[keep], q[keep]), 1), score[keep], stats


def capture_matches(conditions=CONDITIONS, *, verify=False):
    plan = json.loads((OUT / "plan.json").read_text())
    results = {}
    for label, (folder, mode, w) in conditions.items():
        size = (w, w * 9 // 16)
        cams = [auxiliary(row, size) for row in plan["pair"]]
        images = []
        masks = []
        for i in range(2):
            im = cv2.imread(str(OUT / folder / f"{mode}-{i}.png"))
            if im is None:
                raise FileNotFoundError((folder, mode, i))
            images.append(
                cv2.resize(
                    cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
                    size,
                    interpolation=cv2.INTER_AREA,
                )
            )
            m = cv2.imread(str(OUT / folder / f"mask-{i}.png"), 0)
            masks.append(cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0)
        xyz, xy, quality, stats = measure(cams, images, masks, plan)
        # Deduplicate metric 4cm voxels before applying the same Gaussian budget in each arm.
        order = np.argsort(-quality, kind="stable")
        _, unique = np.unique(
            np.floor(xyz[order] / 0.04).astype("i4"), axis=0, return_index=True
        )
        ids = order[np.sort(unique)]
        xyz, xy, quality = xyz[ids].astype("f4"), xy[ids], quality[ids]
        color = np.zeros((len(ids), 3), "f4")
        for i, im in enumerate(images):
            x, y = np.rint(xy[:, i]).astype(int).T
            color += im[y, x] / 510.0
        delta = optical_center(cams[0]) - xyz
        normal = delta / np.maximum(1e-9, np.linalg.norm(delta, axis=1, keepdims=True))
        depth = cams[0].project(xyz)[1]
        sigma = np.clip(2 * depth / (cams[0].focal * 384 / w), 0.015, 0.13)
        cloud = Cloud(
            xyz,
            normal.astype("f4"),
            (sigma[:, None, None] ** 2 * np.eye(3)).astype("f4"),
            color,
            np.full(len(ids), 0.86, "f4"),
            np.full(len(ids), 202, "u2"),
        )
        stats["unique_voxels"] = len(ids)
        payload = {"xyz": xyz, "xy": xy, "quality": quality, "rgb": color}
        path = OUT / (label + "-matches.npz")
        if verify:
            with np.load(path) as f:
                if any(
                    not np.array_equal(value, f[key]) for key, value in payload.items()
                ):
                    raise ValueError("Saved triangulation differs for " + label)
        else:
            np.savez_compressed(path, **payload)
        results[label] = (cloud, quality, stats)
    return results


def protected_difference(valid, actual, ref):
    near = (
        valid
        & actual.supported
        & (actual.depth < ref.depth - np.maximum(0.12, 0.1 * ref.depth))
    )
    return int(near.sum()), int((valid & ref.supported & ~actual.supported).sum())


def assess(directional=False):
    if not (OUT / "outline" / "joint.json").is_file():
        raise FileNotFoundError("Generate the outline condition first")
    plan = json.loads((OUT / "plan.json").read_text())
    matches = capture_matches(DIRECTIONAL if directional else CONDITIONS)
    original = load_world(PARENT)[0]
    with np.load(EVIDENCE / "anchor.npz") as f:
        anchor = dict(f)
    # Both parent worlds, all candidate positions, colors and Gaussian budgets are fixed before C40 evaluation.
    trials = []
    cache = {}
    for name, source in [("xyz-stop", BASE), ("raw", RAW / "world.npz")]:
        parent, sky = load_world(source)
        guards, safety, donors = guard_setup(parent, anchor)
        guard_cache = []
        for label, cam, ref in guards:
            before = render(parent, cam)
            canonical = render(original, cam)
            valid = np.isfinite(ref)
            guard_cache.append((cam, valid, before, canonical))
        cache[name] = (parent, sky, guard_cache)
        for mode, (cloud, quality, stats) in matches.items():
            safe = protect(cloud, safety, False)
            ids = np.flatnonzero(safe)
            # Within fixed height bins rank by stereo support; cycle through bins to protect both ends.
            bins = np.clip(
                np.floor(
                    12
                    * (cloud.means[ids, 1] - plan["height_range_m"][0])
                    / np.ptp(plan["height_range_m"])
                ).astype(int),
                0,
                11,
            )
            groups = [
                ids[bins == i][np.argsort(-quality[ids[bins == i]], kind="stable")]
                for i in range(12)
            ]
            selected = np.array(
                [
                    g[k]
                    for k in range(max(map(len, groups), default=0))
                    for g in groups
                    if k < len(g)
                ][: min(512, len(donors))],
                int,
            )
            world = parent.take(np.arange(len(parent)))
            local = cloud.take(selected)
            slots = donors[: len(selected)]
            for field in vars(world):
                getattr(world, field)[slots] = getattr(local, field)
            if not np.array_equal(world.means[slots], cloud.means[selected]) or len(
                world
            ) != len(parent):
                raise ValueError("Center/budget changed")
            path = OUT / (name + "-" + mode)
            path.mkdir(exist_ok=True)
            save_world(path / "world.npz", world, sky)
            np.savez_compressed(
                path / "allocation.npz",
                matched=selected,
                slots=slots,
                xyz=world.means[slots],
            )
            h = local.means[:, 1]
            bands = np.digitize(
                h, np.percentile(np.linspace(*plan["height_range_m"], 81), [25, 75])
            )
            trials.append(
                (
                    name,
                    mode,
                    path,
                    world,
                    local,
                    dict(
                        stats,
                        safe=int(safe.sum()),
                        inserted=len(selected),
                        lower_middle_upper=np.bincount(bands, minlength=3).tolist(),
                        center_motion_m=0.0,
                    ),
                )
            )
    # Only now open held-out evidence.
    side, rgb, _, zref = observation(EVIDENCE, "C40-01")
    seam = json.loads((EVIDENCE / "side-seam.json").read_text())["vertices"]
    result = {
        "matching": {k: v[2] for k, v in matches.items()},
        "parents": {},
        "trials": {},
    }
    for name, (parent, _, _) in cache.items():
        obs = render(parent, side)
        pts, d, e = seam_evidence(obs, rgb, zref, seam)
        result["parents"][name] = dict(
            continuity(obs, rgb, zref, seam),
            depth_bits=d.any((1, 2)).astype(int).tolist(),
            bits=(d & e).any((1, 2)).astype(int).tolist(),
        )
        cv2.imwrite(
            str(OUT / (name + "-before.png")), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR)
        )
    for name, mode, path, world, local, record in trials:
        obs = render(world, side)
        pts, d, e = seam_evidence(obs, rgb, zref, seam)
        before = result["parents"][name]
        base_d = np.array(before["depth_bits"], bool)
        depth = d.any((1, 2))
        both = (d & e).any((1, 2))
        holes = np.flatnonzero(~base_d)
        mid = len(depth) // 2
        endpoint = []
        px, _, _, _ = fragments(local, side)
        for group in (holes[holes < mid], holes[holes >= mid]):
            band = np.zeros((side.height, side.width), bool)
            for x, y in pts[group]:
                band[y - 2 : y + 3, x - 2 : x + 3] = True
            endpoint.append(
                {
                    "missing_steps": (group + 1).tolist(),
                    "recovered_depth": int(depth[group].sum()),
                    "recovered_both": int(both[group].sum()),
                    "new_fragment_pixels": len(np.unique(px[band.ravel()[px]])),
                }
            )
        gstats = []
        for cam, valid, b, c in cache[name][2]:
            a = render(world, cam) if len(local) else b

            gstats.append(
                [
                    int(valid.sum()),
                    *protected_difference(valid, a, b),
                    *protected_difference(valid, a, c),
                ]
            )
        guard = np.array(gstats).sum(0).tolist()
        metrics = continuity(obs, rgb, zref, seam)
        result["trials"][name + "-" + mode] = dict(
            record,
            **metrics,
            endpoints=endpoint,
            depth_bits=depth.astype(int).tolist(),
            bits=both.astype(int).tolist(),
            guard_rays_near_lost_vs_parent_vs_original=guard,
            protected_poses=len(gstats),
            passed=bool(metrics["longest"] > 46 and not any(guard[1:])),
        )
        write_json(path / "guard-per-pose.json", gstats)
        cv2.imwrite(
            str(path / "result-side.png"), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR)
        )
        print(
            name, mode, record["triangulated"], len(local), metrics, guard, flush=True
        )
    write_json(
        OUT / ("directional-results.json" if directional else "results.json"), result
    )


def check_depth(directional=False):
    """Measure the two post-inpaint DA2 predictions against frozen stereo, outside-mask scale fit."""
    from .lucid_da2 import MetricDepth

    model = MetricDepth("Outdoor", "cpu")
    plan = json.loads((OUT / "plan.json").read_text())
    parent = load_world(BASE)[0]
    summaries = {}
    for label in (
        ("directional-joint",)
        if directional
        else ("standard-joint", "high-joint", "outline-joint")
    ):
        folder, mode, w = (DIRECTIONAL if directional else CONDITIONS)[label]
        with np.load(OUT / (label + "-matches.npz")) as f:
            xyz, xy = f["xyz"], f["xy"]
        errors = []
        stats = []
        for i, r in enumerate(plan["pair"]):
            cam = auxiliary(r, (w, w * 9 // 16))
            path = OUT / folder
            rgb = cv2.cvtColor(
                cv2.imread(str(path / f"{mode}-{i}.png")), cv2.COLOR_BGR2RGB
            )
            mask = cv2.imread(str(path / f"mask-{i}.png"), 0) > 0
            raw, _ = model.estimate(rgb)
            obs = render(parent, cam)
            anchors = (
                (~mask)
                & obs.supported
                & (obs.alpha > 0.8)
                & (obs.depth > 0.6)
                & (obs.depth < 45)
                & (raw > 0.4)
                & (raw < 75)
                & (abs(rgb.astype(float) - obs.rgb).mean(2) < 28)
            )
            ratios = obs.depth[anchors] / raw[anchors]
            if len(ratios) >= 120:
                ratios = ratios[abs(np.log(ratios / np.median(ratios))) < 0.22]
            scale = (
                float(np.clip(np.median(ratios), 0.25, 4))
                if len(ratios) >= 120
                else None
            )
            stats.append({"scale_from_render": scale, "anchors": len(ratios)})
            np.savez_compressed(
                path / f"{mode}-{i}-depth.npz", metric_z=raw.astype("f4")
            )
            if scale is not None:
                x, y = np.rint(xy[:, i]).astype(int).T
                expected = cam.project(xyz)[1]
                errors.append(abs(raw[y, x] * scale / expected - 1))
        complete = len(errors) == 2
        summaries[label] = {
            "views": stats,
            "tracks": len(xyz),
            "both_within_15_percent": int((np.stack(errors) < 0.15).all(0).sum())
            if complete
            else None,
            "median_relative_error": np.median(np.stack(errors), axis=1).tolist()
            if complete and len(xyz)
            else None,
        }
        print(label, summaries[label], flush=True)
    write_json(
        OUT / ("directional-depth.json" if directional else "post-inpaint-depth.json"),
        {"model": model.info, "trials": summaries},
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-depth", action="store_true")
    parser.add_argument("--directional", action="store_true")
    options = parser.parse_args()
    if options.check_depth:
        check_depth(options.directional)
    else:
        assess(options.directional)

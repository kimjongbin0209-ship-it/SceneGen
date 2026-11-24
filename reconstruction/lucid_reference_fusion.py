"""Register the finished map-first image bank and fuse surfaces across camera positions."""

from collections import Counter, defaultdict

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_map_first as refs
from . import lucid_world as lucid
from .bundle import digest
from .completion import save_rgb
from .geometry import interior, pixels_at
from .keyframe_mask import optical_center
from .town import save_world
from .town_memory import SKY


def ray_samples(cam, xy):
    pixels = np.column_stack((xy, np.ones(len(xy))))
    return pixels @ np.linalg.inv(cam.intrinsic).T @ cam.world_to_camera[:, :3]


def feature_depths(a, b, points_a, points_b):
    """Triangulate mutually matched image features with the known metric camera poses."""
    if len(points_a) == 0:
        return np.zeros(0, bool), np.empty(0), np.empty(0)
    xyz4 = cv2.triangulatePoints(
        a.intrinsic @ a.world_to_camera,
        b.intrinsic @ b.world_to_camera,
        points_a.T,
        points_b.T,
    ).T
    good = np.abs(xyz4[:, 3]) > 1e-8
    xyz = xyz4[:, :3] / np.where(good, xyz4[:, 3], 1)[:, None]
    aa, za = a.project(xyz)
    bb, zb = b.project(xyz)
    va = ray_samples(a, points_a)
    vb = ray_samples(b, points_b)
    cosine = (va * vb).sum(1) / (
        np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
    )
    good &= (
        (za > 0.4)
        & (zb > 0.4)
        & (za < 100)
        & (zb < 100)
        & (cosine < np.cos(np.deg2rad(2.5)))
    )
    good &= (np.linalg.norm(aa - points_a, axis=1) < 1.2) & (
        np.linalg.norm(bb - points_b, axis=1) < 1.2
    )
    return good, za, zb


def mutual_matches(a, b, matcher):
    if a is None or b is None or min(len(a), len(b)) < 2:
        return []

    def candidates(left, right):
        return {
            (m.queryIdx, m.trainIdx)
            for m, n in matcher.knnMatch(left, right, k=2)
            if m.distance < 0.74 * n.distance
        }

    ab = candidates(a, b)
    ba = candidates(b, a)
    return sorted((i, j) for i, j in ab if (j, i) in ba)


def pan_equation(a, b, raw_a, raw_b):
    y, x = np.indices(raw_a.shape)
    select = np.isfinite(raw_a) & (x % 5 == 2) & (y % 5 == 2)
    if not select.any():
        return None
    y, x = y[select], x[select]
    pts = optical_center(a) + ray_samples(a, np.c_[x, y]) * raw_a[y, x, None]
    uv, z = b.project(pts)
    xy, inside = pixels_at(uv, b)
    v = raw_b[xy[:, 1], xy[:, 0]]
    keep = inside & (z > 0.1) & np.isfinite(v)
    if keep.sum() < 96:
        return None
    return float(np.median(np.log(z[keep] / v[keep])))


def gauges(rows, cams, images, raw, *, audit=None, neighboring=None):
    from scipy.optimize import least_squares

    count = len(rows)
    sift = cv2.SIFT_create(nfeatures=1100)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    feats = []
    coefficients = []
    targets = []
    weights = []
    ground = []
    pairs = []
    audit = audit if audit is not None else {}
    audit.update(
        eligible=0, six_mutual=0, six_triangulated=0, sufficient_spread=0, accepted=0
    )
    n_translated = []
    n_pan = []
    for i, (cam, image, z) in enumerate(zip(cams, images, raw, strict=True)):
        scale, meta = patrol.outline.ground_scale(cam, z)
        ground.append(float(scale))
        coefficients.append([(i, 1.0)])
        targets.append(np.log(scale))
        weights.append(1 if "samples" in meta else 0.22)
        k, d = sift.detectAndCompute(
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), np.uint8(interior(z)) * 255
        )
        feats.append((np.asarray([p.pt for p in k], dtype=float), d))
    for j, b in enumerate(cams):
        previous = (
            range(j) if neighboring is None else (i for i in neighboring[j] if i < j)
        )
        for i in previous:
            a = cams[i]
            baseline = np.linalg.norm(optical_center(a) - optical_center(b))
            if baseline < 1e-5:
                ratio = pan_equation(a, b, raw[i], raw[j])
                if ratio is None:
                    continue
                n_pan.append(len(mutual_matches(feats[i][1], feats[j][1], matcher)))
                coefficients.append([(i, -1.0), (j, 1.0)])
                targets.append(ratio)
                weights.append(2.0)
                pairs.append(
                    {"i": i, "j": j, "kind": "same_center", "log_ratio": ratio}
                )
                continue
            angle = abs((rows[i]["pose"][2] - rows[j]["pose"][2] + 180) % 360 - 180)
            if baseline > 14 or angle > 85:
                continue
            audit["eligible"] += 1
            matches = mutual_matches(feats[i][1], feats[j][1], matcher)
            n_translated.append(len(matches))
            if len(matches) < 6:
                continue
            audit["six_mutual"] += 1
            u, v = np.array(matches).T
            pa, pb = feats[i][0][u], feats[j][0][v]
            good, za, zb = feature_depths(a, b, pa, pb)
            xa, ya = np.rint(pa).astype(int).T
            xb, yb = np.rint(pb).astype(int).T
            ar, br = raw[i][ya, xa], raw[j][yb, xb]
            good &= np.isfinite(ar) & np.isfinite(br)
            if good.sum() < 6:
                continue
            audit["six_triangulated"] += 1
            # Repeated stonework can satisfy one epipolar ray. Require spread across the image.
            if min(np.ptp(pa[good], axis=0).max(), np.ptp(pb[good], axis=0).max()) < 35:
                continue
            audit["sufficient_spread"] += 1
            ratios = [np.log(za[good] / ar[good]), np.log(zb[good] / br[good])]
            if max(np.median(abs(r - np.median(r))) for r in ratios) > 0.23:
                continue
            audit["accepted"] += 1
            for idx, r in zip((i, j), ratios, strict=True):
                coefficients.append([(idx, 1.0)])
                targets.append(np.median(r))
                weights.append(min(2.5, np.sqrt(good.sum() / 6)))
            pairs.append(
                {
                    "i": i,
                    "j": j,
                    "kind": "translated_triangulation",
                    "features": int(good.sum()),
                }
            )
    audit["translated_mutual_histogram"] = {
        str(k): v for k, v in sorted(Counter(n_translated).items())
    }
    audit["same_center_mutual_median"] = float(np.median(n_pan)) if n_pan else None
    audit["same_center_six_mutual"] = sum(v >= 6 for v in n_pan)
    from scipy.sparse import csr_matrix

    entries = [
        (r, c, value * weights[r])
        for r, terms in enumerate(coefficients)
        for c, value in terms
    ]
    ri, ci, values = zip(*entries, strict=True)
    design = csr_matrix((values, (ri, ci)), shape=(len(coefficients), count))
    if neighboring is None:
        design = design.toarray()
    y = np.asarray(weights) * targets
    result = least_squares(
        lambda xx: design @ xx - y,
        np.log(ground),
        jac=lambda xx: design.copy(),
        loss="soft_l1",
        f_scale=0.22,
    )
    return np.exp(result.x), ground, pairs


def evidence(i, layer, cams, views, images, depths):
    source = cams[i]
    old_eye = optical_center(source)
    first = old_eye - layer.means
    pan = np.zeros(len(layer), bool)
    # Several yaws at a station are one independent translation, so vote once per position.
    votes = defaultdict(dict)
    for j, cam in enumerate(cams):
        if j == i:
            continue
        xy, z = cam.project(layer.means)
        uv, inside = pixels_at(xy, cam)
        x, y = uv.T
        measurement = depths[j][y, x]
        eye = optical_center(cam)
        other = eye - layer.means
        side = (other * first).sum(1) > 0.22 * np.linalg.norm(
            other, axis=1
        ) * np.linalg.norm(first, axis=1)
        comparable = inside & side & (z > 0.3) & np.isfinite(measurement)
        if not comparable.any():
            continue
        consistent = (
            comparable
            & (abs(z - measurement) <= np.maximum(0.12, 0.13 * measurement))
            & (abs(layer.rgb - images[j][y, x] / 255.0).mean(1) < 0.16)
        )
        if np.linalg.norm(eye - old_eye) < 0.4:
            pan |= consistent
            continue
        station = views[j]["camera"]
        item = votes[station]
        closer = comparable & (z < measurement - np.maximum(0.18, 0.18 * measurement))
        for name, mask in [
            ("agree", consistent),
            ("conflict", closer),
            ("seen", comparable),
        ]:
            if name in item:
                item[name] |= mask
            else:
                item[name] = mask
    zeros = np.zeros(len(layer), int)
    agree = sum((v["agree"] for v in votes.values()), start=zeros.copy())
    conflict = sum((v["conflict"] for v in votes.values()), start=zeros.copy())
    seen = sum((v["seen"] for v in votes.values()), start=zeros.copy())
    return agree, conflict, seen, pan


def assemble(root=None):
    from . import lucid_bake

    cv2.setNumThreads(4)
    root = root or refs.OUT
    rows = patrol.read(root / "references.json")["frames"]
    if len(rows) != len(patrol.read(lucid.OUT / "cameras.json")["poses"]):
        raise ValueError("Incomplete references")
    images = []
    raw = []
    cams = []
    for row in rows:
        folder = root / "frames" / row["id"]
        ref = folder / "reference.npz"
        if digest(ref) != row["reference_sha256"]:
            raise ValueError("Reference changed")
        with np.load(ref) as r, np.load(folder / "depth.npz") as d:
            if d["input"].item() != row["reference_sha256"]:
                raise ValueError("Depth source changed")
            images.append(r["rgb"])
            raw.append(
                np.where(
                    ~d["sky"] & (d["raw"] > 0.1) & (d["raw"] < 200), d["raw"], np.nan
                )
            )
        cams.append(patrol.camera(row["pose"]))
    audit = {}
    scales, base, pairs = gauges(rows, cams, images, raw, audit=audit)
    depths = [
        np.where(interior(z), z * s, np.nan) for z, s in zip(raw, scales, strict=True)
    ]
    cloud = lucid.empty()
    scores = []
    stats = []
    for i, (row, cam, image, z) in enumerate(
        zip(rows, cams, images, depths, strict=True)
    ):
        layer = lucid.new_layer(cam, image, z, np.isfinite(z), i)
        agree, conflict, seen, pan = evidence(i, layer, cams, rows, images, depths)
        corroborated = (agree > 0) & (agree >= conflict)
        fallback = (conflict == 0) & (pan | (seen == 0))
        keep = corroborated | fallback
        cloud = cloud.append(layer.take(keep))
        scores.append((agree * 4 + pan.astype(int) - conflict)[keep])
        folder = root / "frames" / row["id"]
        np.savez_compressed(
            folder / "registration.npz",
            z=z,
            scale=scales[i],
            ground_scale=base[i],
            added=layer.means[keep],
            corroborated=corroborated[keep],
        )
        save_rgb(folder / "depth.png", lucid.preview_depth(z))
        stats.append(
            {
                "id": row["id"],
                "scale": float(scales[i]),
                "ground": base[i],
                "candidates": len(layer),
                "translated_supported": int(corroborated.sum()),
                "fallback_only": int((fallback & ~corroborated).sum()),
                "conflicting": int((conflict > 0).sum()),
                "kept": int(keep.sum()),
            }
        )
    # One observation per 7 cm cell, favoring the most cross-view evidence.
    order = np.argsort(-np.concatenate(scores), kind="stable")
    voxel = np.floor(cloud.means[order] / 0.07).astype("i4")
    _, sel = np.unique(voxel, axis=0, return_index=True)
    scene = cloud.take(np.sort(order[sel]))
    save_world(root / "shared-initial.npz", scene, SKY)
    write_report(
        root / "registration.json",
        {
            "frames": stats,
            "pair_counts": dict(Counter(p["kind"] for p in pairs)),
            "constraints": pairs,
            "translated_pair_audit": audit,
            "pre_voxel": len(cloud),
            "gaussians": len(scene),
            "references_sha256": digest(root / "references.json"),
        },
    )
    print("registered map-first", len(scene), flush=True)
    lucid_bake.bake(root, map_first=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="frozen RGB bank with depth estimates"
    )
    assemble(parser.parse_args().root)

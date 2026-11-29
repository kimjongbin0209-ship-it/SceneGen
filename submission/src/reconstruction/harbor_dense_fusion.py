"""Evaluate nested camera banks with the same multi-view verification and Gaussian budget."""

import argparse
import hashlib
import json

import cv2
import numpy as np

from . import harbor_camera_coverage as coverage
from . import harbor_map_patrol as patrol
from .gaussian_cpu import render
from .geometry import Cloud, pixels_at
from .harbor_dense_capture import DIRECTIONS, EVIDENCE, OUT, PARENT, SIZE, write_json
from .keyframe_mask import optical_center
from .lucid_building_surfaces import metrics
from .town import load_world, save_world
from .warehouse_budget import continuity, donor_visibility, observation, protect

BUDGET = 8192
CORNER_BUDGET = 512
STRIDE = 5


def paired_stations(rows, n):
    """Choose a spread of station pairs from the planned poses only, before reading RGB-D."""
    positions = np.array([r["pose"][:2] for r in rows[::DIRECTIONS]])
    chosen = []
    distance = np.full(len(positions), np.inf)
    for _ in range(n // (2 * DIRECTIONS)):
        center = int(distance.argmax())
        separation = np.linalg.norm(positions - positions[center], axis=1)
        valid = (separation > 0.7) & (separation <= 11)
        valid[chosen] = False
        neighbor = int(np.argmin(np.where(valid, separation, np.inf)))
        if not valid[neighbor]:
            raise ValueError("No translated neighbor")
        chosen.extend([center, neighbor])
        distance = np.minimum(
            distance,
            np.minimum(
                separation, np.linalg.norm(positions - positions[neighbor], axis=1)
            ),
        )
        distance[chosen] = -1.0
    return [
        r for i in sorted(chosen) for r in rows[i * DIRECTIONS : (i + 1) * DIRECTIONS]
    ]


class Bank:
    def __init__(self, n, depth_arm="raw", paired=False):
        all_rows = json.loads((OUT / "cameras.json").read_text())["rows"]
        self.rows = paired_stations(all_rows, n) if paired else all_rows[:n]
        self.cameras = [patrol.camera(r["pose"]) for r in self.rows]
        self.poses = np.array([r["pose"] for r in self.rows])
        self.centers = self.poses[::DIRECTIONS, :2]
        self.color = []
        self.raw = []
        self.metric = []
        self.scales = []
        self.depth_arm = depth_arm
        hashes = set()
        for cam, row in zip(self.cameras, self.rows, strict=True):
            with np.load(OUT / "frames" / (row["id"] + ".npz")) as f:
                rgb = f["rgb"]
                raw = f["raw"]
                if (
                    not np.allclose(row["pose"], f["pose"])
                    or f["seed"] != row["seed"]
                    or not np.allclose(cam.world_to_camera, f["W2C"])
                    or not np.allclose(cam.intrinsic, f["K"])
                    or rgb.shape != (SIZE[1], SIZE[0], 3)
                    or raw.shape != rgb.shape[:2]
                    or not np.isfinite(raw).all()
                ):
                    raise ValueError("Invalid RGB-D frame " + row["id"])
                hashes.add(hashlib.sha256(rgb).digest())
                self.color.append(rgb)
                self.raw.append(raw)
                if depth_arm == "raw":
                    self.metric.append(raw)
                    self.scales.append(float(f["scale"]))
                else:
                    with np.load(
                        OUT / "metric-depth/harbor" / (row["id"] + ".npz")
                    ) as d:
                        self.metric.append(d[depth_arm])
                        self.scales.append(float(d[depth_arm + "_scale"]))
        if len(hashes) != n:
            raise ValueError("Duplicated RGB in the bank")

    def neighbors(self, station):
        dist = np.linalg.norm(self.centers - self.centers[station], axis=1)
        return [j for j in np.argsort(dist, kind="stable") if 0.7 < dist[j] <= 11][:8]

    def candidates(self, i, anchor, region):
        cam = self.cameras[i]
        station = i // DIRECTIONS
        offset = STRIDE // 2
        y, x = np.mgrid[
            offset : cam.height : STRIDE, offset : cam.width : STRIDE
        ].reshape(2, -1)
        d = self.metric[i][y, x].astype("f4") * self.scales[i]
        eye = optical_center(cam)
        rays = cam.rays()
        xyz = eye + rays[y, x] * d[:, None]
        eligible = (d > 0.6) & (d < 32) & (xyz[:, 1] > -0.25) & (xyz[:, 1] < 11)
        x, y, d, xyz = x[eligible], y[eligible], d[eligible], xyz[eligible]
        color = self.color[i][y, x].astype("f4")
        votes = np.zeros(len(x), "i2")
        photo = np.zeros(len(x))
        z_error = np.zeros(len(x))
        sums = xyz.copy()
        colors = color.copy()
        for j in self.neighbors(station):
            other_center = self.centers[j]
            azimuth = np.degrees(
                np.arctan2(xyz[:, 2] - other_center[1], xyz[:, 0] - other_center[0])
            )
            index = (
                np.rint((azimuth - self.poses[j * DIRECTIONS, 2]) / 45).astype(int)
                % DIRECTIONS
            )
            for k in np.unique(index):
                ids = np.flatnonzero(index == k)
                b = j * DIRECTIONS + k
                other = self.cameras[b]
                uv, z = other.project(xyz[ids])
                pix, on = pixels_at(uv, other)
                bx, by = pix.T
                dz = self.metric[b][by, bx].astype("f4") * self.scales[b]
                error = np.abs(dz - z) / np.maximum(0.5, z)
                rgb = self.color[b][by, bx]
                diff = abs(rgb.astype("f4") - color[ids]).mean(1)
                e2 = optical_center(other)
                v1 = xyz[ids] - eye
                v2 = xyz[ids] - e2
                cos = (v1 * v2).sum(1) / (
                    np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
                ).clip(1.0e-6)
                valid = (
                    on
                    & (z > 0.6)
                    & (dz > 0.6)
                    & (error < 0.10)
                    & (diff < 32)
                    & (cos < np.cos(np.deg2rad(2.5)))
                    & (cos > 0.3)
                )
                use = np.flatnonzero(valid)
                if not len(use):
                    continue
                idx = ids[use]
                back = e2 + (xyz[idx] - e2) * (dz[use] / z[use])[:, None]
                projected, _ = cam.project(back)
                passed = (
                    np.linalg.norm(
                        projected - np.column_stack((x[idx], y[idx])), axis=1
                    )
                    < 1.5
                )
                use = use[passed]
                idx = ids[use]
                votes[idx] += 1
                sums[idx] += back[passed]
                colors[idx] += rgb[use]
                photo[idx] += diff[use]
                z_error[idx] += error[use]
        take = votes > 0
        mid = sums[take] / (1 + votes[take, None])
        rgb = colors[take] / (1 + votes[take, None]) / 255
        score = (
            votes[take]
            + 0.45 * (1 - photo[take] / votes[take] / 32)
            + 0.45 * (1 - z_error[take] / votes[take] / 0.10)
        )
        uv, z = anchor.project(mid)
        pix, on = pixels_at(uv, anchor)
        corner = on & (z > 0.4) & region[pix[:, 1], pix[:, 0]]
        sigma = np.clip(0.60 * STRIDE * d[take] / cam.focal, 0.009, 0.16)
        return mid, rgb, sigma, score, corner

    def coverage_cells(self):
        m = json.loads(coverage.PLAN.read_text())["map"]
        cells = coverage.ground_cells(m)
        xyz = np.column_stack((cells[:, 0], np.zeros(len(cells)), cells[:, 1]))
        names = ("geometric", "raw_depth", "corrected_depth", "aligned_depth")
        counts = np.zeros((len(names), len(cells)), int)
        for station, position in enumerate(self.centers):
            seen = np.zeros_like(counts, dtype=bool)
            delta, valid = coverage.sight(position, cells, m, 12.0)
            for i in range(station * DIRECTIONS, (station + 1) * DIRECTIONS):
                cam = self.cameras[i]
                uv, z = cam.project(xyz)
                pix, on = pixels_at(uv, cam)
                mask = on & coverage.view(delta, valid, self.poses[i, 2])
                x, y = pix.T
                raw = self.raw[i][y, x].astype("f4")
                prediction = self.metric[i][y, x].astype("f4")
                tol = np.maximum(0.3, 0.20 * z)
                seen[0] |= mask
                seen[1] |= mask & (abs(raw - z) <= tol)
                seen[2] |= mask & (abs(prediction - z) <= tol)
                seen[3] |= mask & (abs(prediction * self.scales[i] - z) <= tol)
            counts += seen
        return cells, dict(zip(names, counts, strict=True))

    def coverage(self):
        cells, counts = self.coverage_cells()
        return {
            k: {str(num): int((c >= num).sum()) for num in (1, 2, 3)}
            for k, c in counts.items()
        } | {"cells": len(cells)}


def spatial_order(xyz, score):
    # Round robin across 2-metre floor tiles. Rank competing surfaces by votes and residuals.
    if not len(xyz):
        return np.empty(0, int)
    _, tile = np.unique(
        np.floor(xyz[:, [0, 2]] / 2).astype("i4"), axis=0, return_inverse=True
    )
    ids = np.lexsort((np.arange(len(tile)), -score, tile))
    start = np.r_[0, np.flatnonzero(np.diff(tile[ids])) + 1]
    rank = np.arange(len(ids)) - np.repeat(start, np.diff(np.r_[start, len(ids)]))
    return ids[np.lexsort((-score[ids], rank))]


def pool(bank, cam, corner):
    parts = [bank.candidates(i, cam, corner) for i in range(len(bank.rows))]
    xyz, rgb, sigma, score, roi = (np.concatenate(v) for v in zip(*parts, strict=True))
    verified = len(xyz)
    # A single observation and all its corroborating cameras give one voxel vote.
    # 6-cm quantization prevents the enlarged bank from repeatedly placing the same primitive.
    keys = np.floor(xyz / 0.06).astype("i4")
    order = np.argsort(-score, kind="stable")
    idx = order[np.unique(keys[order], axis=0, return_index=True)[1]]
    xyz, rgb, sigma, score, roi = xyz[idx], rgb[idx], sigma[idx], score[idx], roi[idx]
    c = np.flatnonzero(roi)
    rest = np.flatnonzero(~roi)
    ci = c[spatial_order(xyz[c], score[c])[: CORNER_BUDGET * 12]]
    ri = rest[spatial_order(xyz[rest], score[rest])[: BUDGET * 6]]
    ids = np.r_[ci, ri]
    xyz = xyz[ids]
    normal = optical_center(cam) - xyz
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    cloud = Cloud(
        xyz.astype("f4"),
        normal.astype("f4"),
        (sigma[ids, None, None] ** 2 * np.eye(3)).astype("f4"),
        rgb[ids].astype("f4"),
        np.full(len(ids), 0.86, "f4"),
        np.full(len(ids), 200, "u2"),
    )
    return (
        cloud,
        roi[ids],
        {
            "verified_samples": verified,
            "unique_voxels": len(idx),
            "tested_voxels": len(ids),
        },
    )


def guard_setup(parent, anchor):
    with np.load(EVIDENCE / "guards.npz") as f:
        rows = json.loads((EVIDENCE / "guards.json").read_text())
        guards = [(r["id"], patrol.camera(r["pose"]), f[r["id"]]) for r in rows]
    cam = patrol.camera(anchor["pose"])
    protected = {name: np.isfinite(z) for name, _, z in guards}
    protected["C14-02"] = anchor["region"]
    schedule = json.loads((EVIDENCE / "coverage.json").read_text())
    _, eligible, mass = donor_visibility(
        parent, schedule["original"] + schedule["pair"], protected
    )
    ids = np.flatnonzero(eligible)
    donors = ids[np.argsort(mass[ids], kind="stable")[:BUDGET]]
    old = render(parent, cam)
    # C14 silhouettes have already been traced. Retain its walls outside the frozen repair ROI.
    lock = anchor["region"] & ~anchor["corner"] & old.supported
    return (
        guards,
        guards + [("C14-static", cam, np.where(lock, old.depth, np.nan))],
        donors,
    )


def score_world(world, original, guards, anchor, out):
    cam = patrol.camera(anchor["pose"])
    sc, srgb, _, sd = observation(EVIDENCE, "C40-01")
    seam = json.loads((EVIDENCE / "side-seam.json").read_text())
    scores = {}
    for label, scene in [("parent", original), ("result", world)]:
        ref = render(scene, cam)
        side = render(scene, sc)
        for name, img in [("warehouse", ref.rgb), ("side", side.rgb)]:
            cv2.imwrite(
                str(out / (label + "-" + name + ".png")),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            )
        scores[label] = {
            "warehouse": metrics(ref, anchor["rgb"], anchor["depth"], anchor["region"]),
            "side": continuity(side, srgb, sd, seam["vertices"]),
        }
    wall = []
    for name, c, z in guards:
        before = render(original, c)
        after = render(world, c)
        valid = np.isfinite(z)
        wall.append(
            {
                "id": name,
                "rays": int(valid.sum()),
                "nearer": int(
                    (
                        valid
                        & after.supported
                        & (
                            after.depth
                            < before.depth - np.maximum(0.12, 0.10 * before.depth)
                        )
                    ).sum()
                ),
                "lost": int((valid & before.supported & ~after.supported).sum()),
                "max_shift_m": float(
                    abs(after.depth - before.depth)[valid].max(initial=0)
                ),
            }
        )
    route = []
    layout = json.loads(coverage.PLAN.read_text())["map"]
    cells = coverage.ground_cells(layout)
    ground = np.column_stack((cells[:, 0], np.zeros(len(cells)), cells[:, 1]))
    for name, p in json.loads((patrol.OUT / "plan.json").read_text())["inspection"]:
        c = patrol.camera(p)
        a = render(original, c)
        b = render(world, c)
        uv, expected = c.project(ground)
        xy, on = pixels_at(uv, c)
        delta, free = coverage.sight(np.array(p[:2]), cells, layout, 12.0)
        valid = on & coverage.view(delta, free, p[2])
        x, y = xy.T
        tol = np.maximum(0.3, 0.20 * expected)
        floor_before = (
            valid & a.supported[y, x] & (abs(a.depth[y, x] - expected) <= tol)
        )
        floor_after = valid & b.supported[y, x] & (abs(b.depth[y, x] - expected) <= tol)
        route.append(
            {
                "name": name,
                "pose": p,
                "floor_projected": int(valid.sum()),
                "floor_before": int(floor_before.sum()),
                "floor_after": int(floor_after.sum()),
                "before": int(a.supported.sum()),
                "after": int(b.supported.sum()),
                "gained": int((b.supported & ~a.supported).sum()),
                "lost": int((a.supported & ~b.supported).sum()),
            }
        )
    return scores, wall, route


def fuse_bank(bank, original, anchor):
    cam = patrol.camera(anchor["pose"])
    guards, all_guards, donors = guard_setup(original, anchor)
    cloud, corner, stats = pool(bank, cam, anchor["corner"])
    safe = protect(cloud, all_guards, False)
    count = min(BUDGET, len(donors), int(safe.sum()))
    ci = np.flatnonzero(safe & corner)[: min(CORNER_BUDGET, count)]
    ri = np.flatnonzero(safe & ~corner)[: count - len(ci)]
    indices = np.r_[ci, ri]
    number = len(indices)
    keep = np.ones(len(original), bool)
    keep[donors[:number]] = False
    world = original.take(keep).append(cloud.take(indices))
    if len(world) != len(original):
        raise AssertionError("Geometry budget changed")
    stats.update(
        safe=int(safe.sum()),
        tested_corner=int(corner.sum()),
        safe_corner=int((safe & corner).sum()),
        inserted=number,
        corner_inserted=len(ci),
        gaussians=len(world),
    )
    return world, stats, guards


def evaluate(n, depth_arm="raw", paired=False):
    if n <= 0 or n > 1024 or n % DIRECTIONS:
        raise ValueError("A complete set of station yaws is required")
    bank = Bank(n, depth_arm, paired)
    out = OUT / (
        f"world-{n:04}"
        + ("-paired" if paired else "")
        + ("" if depth_arm == "raw" else "-" + depth_arm)
    )
    out.mkdir(exist_ok=True)
    original, sky = load_world(PARENT)
    with np.load(EVIDENCE / "anchor.npz") as f:
        anchor = dict(f)
    world, stats, guards = fuse_bank(bank, original, anchor)
    save_world(out / "world.npz", world, sky)
    scores, wall, route = score_world(world, original, guards, anchor, out)
    result = {
        "depth_arm": depth_arm,
        "paired": paired,
        "frames": n,
        "stations": len(bank.centers),
        "fusion": stats,
        "coverage": bank.coverage(),
        "scores": scores,
        "guards": wall,
        "route": route,
        "source_ids": [r["id"] for r in bank.rows],
    }
    write_json(out / "results.json", result)
    print(n, stats, scores["result"], result["coverage"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("views", type=int)
    p.add_argument(
        "--depth", choices=("raw", "metric", "pearson", "pearson_zoom"), default="raw"
    )
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    evaluate(args.views, args.depth, args.paired)

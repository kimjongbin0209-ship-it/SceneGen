"""Validate translated image matches and evaluate a frozen Gaussian scene on 60 poses."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .bundle import digest
from .gaussian_cpu import fragments, render
from .geometry import Cloud, pixels_at
from .keyframe_mask import optical_center
from .lucid_building_surfaces import metrics
from .lucid_reference_fusion import feature_depths, mutual_matches
from .town import load_world, save_world
from .town_geometry import camera_at


def freeze(src):
    from .lucid_building_surfaces import read_view
    from .warehouse_capture import FROZEN, STATION

    previous = load_world(STATION / "revisited.npz")[0]
    rows = json.loads((FROZEN / "references.json").read_text())["frames"]
    seed = json.loads((STATION / "walk.json").read_text())["seed_station"]
    arrays = {}
    guards = []
    for row in rows:
        if row["camera"] == "C14":
            continue
        cam = camera_at(*row["pose"], size=(384, 216))
        rgb, z = read_view(FROZEN, row)[:2]
        before = render(previous, cam)
        good = before.supported.copy()
        if row["camera"] != seed:
            good &= (abs(before.depth - z) < np.maximum(0.12, 0.10 * z)) & (
                abs(before.rgb.astype(float) - rgb).mean(2) < 20
            )
        name = row["id"]
        arrays[name] = np.where(good, before.depth, np.nan)
        guards.append({"id": name, "pose": row["pose"], "rays": int(good.sum())})
    recorded = json.loads((STATION / "foreground-proposal.json").read_text())
    if (
        len(guards) != recorded["protected_views"]
        or sum(g["rays"] for g in guards) != recorded["protected_rays"]
    ):
        raise ValueError("Mismatched legacy protection set")
    np.savez_compressed(src / "guards.npz", **arrays)
    (src / "guards.json").write_text(json.dumps(guards, indent=2) + "\n")


def matches(views):
    images = [cv2.cvtColor(v["rgb"], cv2.COLOR_RGB2GRAY) for v in views]
    binary = [v["edit"].astype("u1") for v in views]
    distance = [cv2.distanceTransform(m, cv2.DIST_L2, 5) for m in binary]
    sift = cv2.SIFT_create(contrastThreshold=0.015)
    keypoints = []
    descriptors = []
    for im, mask, dist in zip(images, binary, distance, strict=True):
        keys, desc = sift.detectAndCompute(im, mask)
        keep = [
            i
            for i, k in enumerate(keys)
            if dist[round(k.pt[1]), round(k.pt[0])] > max(5.0, 5.4 * k.size)
        ]
        keypoints.append([keys[i] for i in keep])
        descriptors.append(desc[keep] if keep else None)
    matched = mutual_matches(*descriptors, cv2.BFMatcher(cv2.NORM_L2))
    pairs = [(keypoints[0][i].pt, keypoints[1][j].pt) for i, j in matched]

    # Rectified epipolar patch search in both directions. Only a distinct peak
    # and a textured support window wholly inside each generated mask can vote.
    def search(src, dst, point, sign, rad=5):
        x, y = map(int, point)
        w = images[src].shape[1]
        lo, hi = (
            (max(rad, x - 128), x - 1)
            if sign < 0
            else (x + 1, min(w - rad - 1, x + 128))
        )
        if (
            x < rad
            or x + rad >= w
            or lo > hi
            or y < rad
            or y + rad >= images[src].shape[0]
        ):
            return None
        patch = images[src][y - rad : y + rad + 1, x - rad : x + rad + 1]
        if patch.std() < 6:
            return None
        stripe = images[dst][y - rad : y + rad + 1, lo - rad : hi + rad + 1]
        scores = cv2.matchTemplate(stripe, patch, cv2.TM_CCOEFF_NORMED)[0]
        scores[distance[dst][y, lo : hi + 1] <= 8] = -2
        idx = int(np.argmax(scores))
        score = float(scores[idx])
        scores[max(0, idx - 2) : idx + 3] = -2
        if score < 0.85 or score - float(scores.max()) < 0.08:
            return None
        return (lo + idx, y)

    corners = cv2.goodFeaturesToTrack(
        images[0], 1200, 0.004, 2, mask=(distance[0] > 8).astype("u1"), blockSize=5
    )
    corners = np.rint(corners.reshape(-1, 2)).astype(int) if corners is not None else []
    unique = reciprocal = 0
    # Recover subpixel vertical displacement independently of the rectified search.
    for pt in corners:
        right = search(0, 1, pt, -1)
        if right is None:
            continue
        unique += 1
        back = search(1, 0, right, 1)
        if back is None or np.linalg.norm(np.asarray(back) - pt) > 1:
            continue
        reciprocal += 1
        a = pt.astype("f4").reshape(1, 1, 2)
        b = np.array(right, "f4").reshape(1, 1, 2)
        opts = {
            "winSize": (11, 11),
            "maxLevel": 0,
            "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
        }
        b, ok, _ = cv2.calcOpticalFlowPyrLK(*images, a, b, **opts)
        if not ok.item() or np.linalg.norm(b.ravel() - right) > 1.5:
            continue
        c, ok, _ = cv2.calcOpticalFlowPyrLK(images[1], images[0], b, a.copy(), **opts)
        if ok.item() and np.linalg.norm(c - a) < 0.8:
            pairs.append((pt, b.ravel()))
    pts = np.array(pairs, "f8").reshape(-1, 2, 2)
    return pts, {
        "sift_keypoints": [len(k) for k in keypoints],
        "sift_mutual": len(matched),
        "corners": len(corners),
        "unique_ncc": unique,
        "reciprocal_ncc": reciprocal,
        "flow_confirmed": len(pairs) - len(matched),
    }


def evaluate(src, parent, output):
    output.mkdir(parents=True, exist_ok=True)
    pair = json.loads((src / "pair.json").read_text())
    if digest(parent) != pair["baseline_sha256"]:
        raise ValueError("Unexpected baseline cloud")
    world, sky = load_world(parent)
    with np.load(src / "anchor.npz") as f:
        anchor = dict(f)
    views = []
    for row in pair["pair"]:
        with np.load(src / (row["id"] + ".npz")) as f:
            views.append(dict(f))
    cams = [camera_at(*v["pose"], size=v["rgb"].shape[1::-1]) for v in views]
    for v, c in zip(views, cams, strict=True):
        if not np.allclose(v["K"], c.intrinsic) or not np.allclose(
            v["W2C"], c.world_to_camera
        ):
            raise ValueError("Unexpected calibration")
    coords, stages = matches(views)
    # Registered context is a positive control only. It cannot add a new surface.
    controls = []
    for v in views:
        band = (
            cv2.dilate(v["edit"].astype("u1"), np.ones((45, 45), "u1")).astype(bool)
            & ~v["edit"]
        )
        controls.append({**v, "edit": band})
    cp, cs = matches(controls)
    ok = feature_depths(*cams, cp[:, 0], cp[:, 1])[0]
    stages["context_control"] = {**cs, "triangulated": int(ok.sum())}
    a, b = coords[:, 0], coords[:, 1]
    passed, z, _ = feature_depths(*cams, a, b)
    xyz = np.empty((0, 3))
    # Use the actual two-ray DLT solution for placing the splat, including its reprojection residual.
    if len(coords):
        h = cv2.triangulatePoints(
            *(c.intrinsic @ c.world_to_camera for c in cams), a.T, b.T
        ).T
        xyz = h[:, :3] / np.where(abs(h[:, 3:]) > 1.0e-8, h[:, 3:], 1.0)
    anchor_cam = camera_at(*anchor["pose"], size=anchor["rgb"].shape[1::-1])
    uv, depth = anchor_cam.project(xyz)
    xy, inside = pixels_at(uv, anchor_cam)
    target = passed & inside & (depth > 0.3) & anchor["corner"][xy[:, 1], xy[:, 0]]
    # A texel earns at most one splat even if both descriptors returned it.
    ids = np.flatnonzero(target)
    if len(ids):
        ids = ids[np.sort(np.unique(xy[ids], axis=0, return_index=True)[1])]
    xyz = xyz[ids]
    d = z[ids]
    sigma = 0.70 * d / cams[0].focal
    rgb = np.zeros((len(ids), 3))
    for i in range(2):
        xx, yy = np.rint(coords[ids, i]).astype(int).T
        rgb += views[i]["rgb"][yy, xx] / 510.0
    delta = optical_center(cams[0]) - xyz
    cloud = Cloud(
        xyz,
        delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8),
        sigma[:, None, None] ** 2 * np.eye(3),
        rgb,
        np.full(len(ids), 0.94),
        np.full(len(ids), max(world.sources) + 1),
    )
    guards = json.loads((src / "guards.json").read_text())
    keep = np.ones(len(ids), bool)
    stats = []
    with np.load(src / "guards.npz") as refs:
        for r in guards:
            cam = camera_at(*r["pose"], size=(384, 216))
            current = np.flatnonzero(keep)
            if not len(current):
                break
            px, ind, zz, alpha = fragments(cloud.take(current), cam)
            ref = refs[r["id"]].ravel()[px]
            bad = (
                np.isfinite(ref)
                & (alpha > 1 / 255)
                & (zz < ref + np.maximum(0.04, 0.02 * ref))
            )
            keep[current[ind[bad]]] = False
        after = world.append(cloud.take(keep)) if keep.any() else world
        for r in guards:
            cam = camera_at(*r["pose"], size=(384, 216))
            valid = np.isfinite(refs[r["id"]])
            before, post = render(world, cam), render(after, cam)
            near = (
                valid
                & post.supported
                & (post.depth < before.depth - np.maximum(0.12, 0.10 * before.depth))
            )
            lost = valid & before.supported & ~post.supported
            stats.append(
                {
                    "id": r["id"],
                    "rays": int(valid.sum()),
                    "nearer": int(near.sum()),
                    "lost": int(lost.sum()),
                    "max_depth_shift": float(
                        abs(post.depth - before.depth)[valid].max(initial=0)
                    ),
                }
            )
    before, post = render(world, anchor_cam), render(after, anchor_cam)
    mask = anchor["region"]
    scores = {
        k: metrics(o, anchor["rgb"], anchor["depth"], mask)
        for k, o in [("before", before), ("after", post)]
    }
    stages.update(
        triangulated=int(passed.sum()),
        in_corner=int(target.sum()),
        unique_anchor_texels=len(ids),
        wall_rejected=int((~keep).sum()),
        fused=int(keep.sum()),
    )
    summary = {
        "stages": stages,
        "warehouse": scores,
        "guards": stats,
        "source_world_size": len(world),
        "result_world_size": len(after),
    }
    if sum(r["nearer"] + r["lost"] for r in stats):
        raise ValueError("Guard regression")
    save_world(output / "world.npz", after, sky)
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        output / "matches.npz",
        coords=coords,
        passes_geometry=passed,
        proposals=ids,
        accepted=ids[keep],
    )
    for key, img in [("before", before.rgb), ("after", post.rgb)]:
        cv2.imwrite(str(output / (key + ".png")), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(stages, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.inputs)
    elif args.parent is None or args.output is None:
        parser.error("evaluate needs --parent and --output")
    else:
        evaluate(args.inputs, args.parent, args.output)

"""Build a static, navigable Gaussian world from the two native harbor references."""

import argparse
import json
from dataclasses import replace

import cv2
import numpy as np

from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize, pixels_at
from .harbor_dense_capture import write_json
from .harbor_endpoint_capture import SOURCES
from .harbor_map_patrol import camera
from .harbor_native_references import OUT as REFS
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import save_world

OUT = REFS / "world"
SIZE = (768, 432)
STRIDE = 3


def inputs():
    records = []
    for name in SOURCES:
        path = REFS / (name + ".png")
        data = json.loads((REFS / (name + ".json")).read_text())
        if digest(path) != data["sha256"]:
            raise ValueError("Changed native image: " + name)
        rgb = read_rgb(path)
        if list(rgb.shape[1::-1]) != data["size"]:
            raise ValueError("Changed image geometry")
        cam = camera(data["pose"]).resized(*data["size"])
        records.append((name, data, rgb, cam))
    return records


def estimate():
    from .lucid_da2 import MetricDepth

    OUT.mkdir(exist_ok=True)
    model = MetricDepth("Outdoor", "cpu")
    for name, data, rgb, cam in inputs():
        z, net_size = model.estimate(rgb)
        np.savez_compressed(
            OUT / (name + "-depth.npz"), z=z, source=data["sha256"], weights=model.hash
        )
        print(name, net_size, np.percentile(z, [5, 25, 50, 75, 95]), flush=True)
    write_json(OUT / "depth-model.json", model.info)


def native_sky(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    row = np.arange(rgb.shape[0])[:, None]
    blue = (
        (hsv[..., 0] >= 92)
        & (hsv[..., 0] <= 121)
        & (hsv[..., 1] >= 36)
        & (rgb[..., 2].astype(float) > rgb[..., 0].astype(float) + 15)
        & (row < 0.55 * rgb.shape[0])
    )
    _, labels = cv2.connectedComponents(blue.astype("u1"))
    return np.isin(labels, np.setdiff1d(np.unique(labels[0]), [0]))


def surface_observations():
    records = []
    for i, (name, meta, rgb, cam) in enumerate(inputs()):
        with np.load(OUT / (name + "-depth.npz")) as f:
            if (
                str(f["source"]) != meta["sha256"]
                or str(f["weights"])
                != json.loads((OUT / "depth-model.json").read_text())["weights_sha256"]
            ):
                raise ValueError("Depth and source provenance differ")
            raw = f["z"]
        sky = native_sky(rgb)
        down = -cam.rays()[..., 1]
        ground = (down > 0.32) & (raw > 0)
        heights = (down * raw)[ground]
        middle = np.median(heights)
        inliers = abs(heights - middle) < 0.15 * middle
        scale = optical_center(cam)[1] / np.median(heights[inliers])
        z = (raw * scale).astype("f4")
        z[sky] = np.nan
        cloud = initialize(cam, rgb, z, STRIDE, 1 << i, max_depth_m=65)
        # Compensate tangent foreshortening on oblique surfaces, bounded near silhouettes.
        view = optical_center(cam) - cloud.means
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cosine = (view * cloud.normals).sum(1)
        tangent = view - cosine[:, None] * cloud.normals
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-7)
        zcloud = cam.project(cloud.means)[1]
        footprint = 0.68 * STRIDE * zcloud / cam.focal
        stretch = footprint**2 * (1 / np.clip(abs(cosine), 0.32, 1) ** 2 - 1)
        stretch[np.linalg.norm(cloud.normals, axis=1) < 0.5] = 0.0
        cloud.covars += (
            stretch[:, None, None] * tangent[:, :, None] * tangent[:, None, :]
        ).astype("f4")
        cloud.opacity[:] = 0.93
        skycolor = np.median(rgb[sky], axis=0) if sky.any() else [140, 184, 226]
        records.append(
            {
                "name": name,
                "rgb": rgb,
                "cam": cam,
                "z": z,
                "sky": sky,
                "cloud": cloud,
                "pose": np.array(meta["pose"]),
                "skycolor": skycolor,
                "scale": float(scale),
                "ground_inliers": int(inliers.sum()),
                "ground_median": float(middle),
            }
        )
    return records


def mutual_tracks(a, b, *, require_depth=True):
    """Match independent RGB textures, then test the two prescribed cameras and both depths."""
    sift = cv2.SIFT_create(nfeatures=7000)
    kp = []
    desc = []
    for rec in (a, b):
        key, ds = sift.detectAndCompute(
            cv2.cvtColor(rec["rgb"], cv2.COLOR_RGB2GRAY),
            (~rec["sky"]).astype("u1") * 255,
        )
        kp.append(np.array([q.pt for q in key]))
        desc.append(ds)
    match = cv2.BFMatcher()

    def ratio(x, y):
        return {
            m.queryIdx: m.trainIdx
            for pair in match.knnMatch(x, y, k=2)
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.75 * n.distance
        }

    forward, reverse = ratio(*desc), ratio(*desc[::-1])
    pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    good = np.empty((0, 3))
    stats = {
        "mutual_descriptor_pairs": len(pairs),
        "both_reproject": 0,
        "both_depths": 0,
    }
    if not pairs:
        return good, stats
    i, j = np.array(pairs).T
    p, q = kp[0][i], kp[1][j]
    c, d = a["cam"], b["cam"]
    hom = cv2.triangulatePoints(
        c.intrinsic @ c.world_to_camera, d.intrinsic @ d.world_to_camera, p.T, q.T
    ).T
    xyz = hom[:, :3] / hom[:, 3, None]
    k, za = c.project(xyz)
    l, zb = d.project(xyz)
    v = xyz - optical_center(c)
    w = xyz - optical_center(d)
    cos = (v * w).sum(1) / np.maximum(
        np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1), 1e-9
    )
    ok = (
        (za > 0.2)
        & (zb > 0.2)
        & (cos < np.cos(np.deg2rad(2.5)))
        & (np.linalg.norm(k - p, axis=1) < 2)
        & (np.linalg.norm(l - q, axis=1) < 2)
    )
    stats["both_reproject"] = int(ok.sum())
    triangulated = xyz[ok]
    for rec, uv, z in ((a, p, za), (b, q, zb)):
        x, y = np.rint(uv).astype(int).T
        ok &= abs(rec["z"][y, x] - z) < np.maximum(0.12, 0.12 * z)
    good = xyz[ok]
    stats["both_depths"] = len(good)
    return (good if require_depth else triangulated), stats


def assemble(first, other, tracks):
    """Keep the first observed facade. Grow from the second along otherwise unobserved rays."""
    from scipy.spatial import cKDTree

    anchor = first["cloud"].take(np.arange(len(first["cloud"])))
    incoming = other["cloud"]
    cam = first["cam"]
    uv, z = cam.project(incoming.means)
    pix, on = pixels_at(uv, cam)
    x, y = pix.T
    inside = on & (z > 0.03)
    front = first["z"][y, x]
    observed = inside & np.isfinite(front)
    tol = np.maximum(0.12, 0.08 * front)
    behind = observed & (z > front + tol)
    own = other["cam"].resized(*SIZE)
    old = render(anchor, own)
    uvb, zb = own.project(incoming.means)
    pb, within = pixels_at(uvb, own)
    xb, yb = pb.T
    revealed = within & (
        ~old.supported[yb, xb] | (zb < old.depth[yb, xb] - np.maximum(0.12, 0.08 * zb))
    )
    # Reject points occupying measured free space, including projected sky.
    add = (~inside | behind) & revealed
    same = observed & (abs(z - front) <= tol)
    marked = 0
    if len(tracks):
        tree = cKDTree(anchor.means)
        dist, idx = tree.query(tracks)
        valid = dist < 0.05
        anchor.sources[idx[valid]] |= int(other["cloud"].sources[0])
        marked = len(np.unique(idx[valid]))
    stats = {
        "anchor": first["name"],
        "anchor_gaussians": len(anchor),
        "secondary": other["name"],
        "secondary_candidates": len(incoming),
        "outside_added": int((add & ~inside).sum()),
        "occluded_in_anchor_added": int((add & behind).sum()),
        "depth_compatible_not_duplicated": int(same.sum()),
        "independent_tracks_marked": marked,
        "secondary_added": int(add.sum()),
    }
    return anchor.append(incoming.take(add)), stats


def posed(a, b, t):
    delta = (b[2] - a[2] + 180) % 360 - 180
    blend = t * t * (3 - 2 * t)
    return [*list(a[:2] * (1 - t) + b[:2] * t), float((a[2] + delta * blend) % 360)]


def projected_view(world, cam, sky):
    from .town import sky_image
    from .town_memory import SKY

    obs = render(world, cam)
    correction = (1 - obs.alpha[..., None]) * (
        sky_image(cam, sky).astype(float) - sky_image(cam, SKY).astype(float)
    )
    return replace(obs, rgb=np.uint8(np.clip(np.rint(obs.rgb + correction), 0, 255)))


def source_scores(world, recs, sky):
    scores = {}
    for r in recs:
        cam = r["cam"].resized(*SIZE)
        obs = projected_view(world, cam, sky)
        target = cv2.resize(r["rgb"], SIZE, interpolation=cv2.INTER_AREA)
        geom = (
            cv2.resize((~r["sky"]).astype("u1"), SIZE, interpolation=cv2.INTER_NEAREST)
            > 0
        )
        valid = obs.supported & geom
        reference_depth = cv2.resize(r["z"], SIZE, interpolation=cv2.INTER_NEAREST)
        rgb_error = abs(target.astype(float) - obs.rgb).mean(2)
        scores[r["name"]] = {
            "geometry_coverage": float(valid.sum() / geom.sum()),
            "rgb_mae_non_sky": float(rgb_error[geom].mean()),
            "depth_agree_fraction": float(
                (
                    valid
                    & (
                        abs(obs.depth - reference_depth)
                        < np.maximum(0.12, 0.12 * reference_depth)
                    )
                ).sum()
                / geom.sum()
            ),
        }
    return scores


def core():
    recs = surface_observations()
    tracks, track_stats = mutual_tracks(*recs)
    trials = []
    for first, other in (recs, recs[::-1]):
        world, stats = assemble(first, other, tracks)
        sky = np.rint(first["skycolor"]).astype("u1")
        scores = source_scores(world, recs, sky)
        trials.append(
            (
                max(m["rgb_mae_non_sky"] for m in scores.values()),
                stats,
                scores,
                world,
                sky,
            )
        )
    _, stats, scores, world, sky = min(trials, key=lambda t: t[0])
    save_world(OUT / "two-views.npz", world, sky)
    write_json(
        OUT / "build.json",
        {
            "sources": [
                {
                    "name": r["name"],
                    "sha256": digest(REFS / (r["name"] + ".png")),
                    "pose": r["pose"].tolist(),
                    "cloud_size": len(r["cloud"]),
                    "scale": r["scale"],
                    "ground_inliers": r["ground_inliers"],
                }
                for r in recs
            ],
            "selection": "minimize the larger of the two non-sky source-view RGB mean absolute errors at 768x432",
            "tracks": track_stats,
            "orientations": [
                {"assembly": s, "source_renders": m} for _, s, m, _, _ in trials
            ],
            "selected": stats,
            "source_renders": scores,
            "count": len(world),
            "scale_unit": "meter",
        },
    )
    print("native build", len(world), stats, scores, track_stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["depth", "build"])
    stage = parser.parse_args().stage
    (estimate if stage == "depth" else core)()

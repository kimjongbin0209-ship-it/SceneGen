"""Read-only source-image and Gaussian contribution audit on the frozen C40 trace."""

import json

import cv2
import numpy as np

from .gaussian_cpu import fragments
from .harbor_dense_capture import EVIDENCE, OUT, write_json
from .harbor_dense_fusion import BUDGET, Bank
from .harbor_surface_audit import RAW, ROOT, ZOOM
from .keyframe_mask import optical_center
from .town import load_world
from .warehouse_budget import observation, seam_samples


def contributions(world, cam, pts):
    px, ids, z, a = fragments(world, cam)
    h, w = cam.height, cam.width
    band = np.zeros((h, w), bool)
    for x, y in pts:
        band[y - 2 : y + 3, x - 2 : x + 3] = True
    use = band.ravel()[px]
    px, ids, z, a = px[use], ids[use], z[use], a[use].astype("f8")
    order = np.lexsort((ids, z, px))
    px, ids, z, a = (p[order] for p in (px, ids, z, a))
    start = np.r_[0, np.flatnonzero(np.diff(px)) + 1]
    count = np.diff(np.r_[start, len(px)])
    pref = np.r_[0.0, np.cumsum(np.log1p(-a))]
    trans = np.exp(pref[:-1] - np.repeat(pref[start], count))
    weight = trans * a
    weight[trans * (1 - a) <= 1e-4] = 0
    first = len(world) - BUDGET
    new = (ids >= first) & (weight > 1e-5)
    mass = np.bincount(ids[new] - first, weights=weight[new], minlength=BUDGET)
    active = np.flatnonzero(mass > 0)
    return {
        "rays": int(band.sum()),
        "new_contributors": len(active),
        "new_weight_fraction": float(weight[new].sum() / weight.sum()),
        "top": [
            {
                "index": int(j),
                "summed_weight": round(float(mass[j]), 4),
                "xyz": world.means[first + j].tolist(),
            }
            for j in active[np.argsort(-mass[active])[:8]]
        ],
    }


def run():
    cam, ref, _, depth = observation(EVIDENCE, "C40-01")
    lines = json.loads((EVIDENCE / "side-seam.json").read_text())["vertices"]
    pts, ind = seam_samples(lines)
    pts = pts[np.argsort(ind)]
    raw = json.loads((ROOT / "scale-audit.json").read_text())["conditions"]
    lost = np.asarray(raw["raw"]["both_bits"], bool) & ~np.asarray(
        raw["zoom"]["both_bits"], bool
    )
    source = Bank(1024, "pearson_zoom")
    raw_scale = []
    for row in source.rows:
        with np.load(OUT / "frames" / (row["id"] + ".npz")) as f:
            raw_scale.append(float(f["scale"]))
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in source.color]
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    eye = optical_center(cam)
    rays = cam.rays()
    dy, dx = np.mgrid[-4:5, -4:5]
    records = []
    for row, (x, y) in enumerate(pts):
        z0 = depth[y, x]
        # A constant local depth avoids warping the opposite side of a silhouette onto its foreground.
        patch = eye + rays[y + dy, x + dx] * z0
        point = patch[4, 4]
        reference = ref_gray[y + dy, x + dx].astype("f4")
        source_centers = []
        for s, center in enumerate(source.centers):
            delta = point[[0, 2]] - center
            angle = np.degrees(np.arctan2(delta[1], delta[0]))
            i = s * 8 + int(
                np.argmin(
                    abs((source.poses[s * 8 : s * 8 + 8, 2] - angle + 180) % 360 - 180)
                )
            )
            b = source.cameras[i]
            dest_eye = optical_center(b)
            v1 = point - eye
            v2 = point - dest_eye
            cos = (v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            if not np.cos(np.deg2rad(40)) <= cos <= np.cos(np.deg2rad(2.5)):
                continue
            uv, z = b.project(patch.reshape(-1, 3))
            if (
                z.min() < 0.5
                or z.max() > 24
                or (uv.min(0) < 4).any()
                or (uv.max(0) > [b.width - 5, b.height - 5]).any()
            ):
                continue
            cx, cy = np.rint(uv[40]).astype(int)
            expected = z[40]
            actual = [
                source.raw[i][cy, cx] * raw_scale[i],
                source.metric[i][cy, cx] * source.scales[i],
            ]
            tol = max(0.20, 0.15 * expected)
            compatible = all(abs(value - expected) <= tol for value in actual)
            state = (
                "depth_compatible"
                if compatible
                else (
                    "likely_occluded"
                    if max(actual) < expected - tol
                    else "indeterminate"
                )
            )
            coords = uv.astype("f4").reshape(9, 9, 2)
            peak = -1
            strong = False
            ref_edge = abs(cv2.Sobel(reference, -1, 1, 0))[2:-2, 2:-2].max()
            for oy, ox in [(a, b) for a in (-2, 0, 2) for b in (-2, 0, 2)]:
                g = cv2.remap(
                    gray[i], coords + np.array([ox, oy], "f4"), None, cv2.INTER_LINEAR
                ).astype("f4")
                edge = abs(cv2.Sobel(g, -1, 1, 0))[2:-2, 2:-2].max()
                strong |= edge >= max(20.0, 0.40 * ref_edge)
                if min(reference.std(), g.std()) >= 3:
                    peak = max(
                        peak, float(np.corrcoef(g.ravel(), reference.ravel())[0, 1])
                    )
            source_centers.append(
                {
                    "view": source.rows[i]["id"],
                    "visibility": state,
                    "edge_present": bool(strong),
                    "patch_agrees": bool(strong and peak >= 0.65),
                    "peak_corr": round(peak, 3),
                }
            )
        records.append(
            {"step": row + 1, "lost": bool(lost[row]), "samples": source_centers}
        )

    def summarize(group):
        v = [s for r in group for s in r["samples"]]
        near = [s for s in v if s["visibility"] == "depth_compatible"]
        return {
            "ray_station_pairs": len(v),
            "likely_occluded": sum(s["visibility"] == "likely_occluded" for s in v),
            "indeterminate": sum(s["visibility"] == "indeterminate" for s in v),
            "depth_compatible": len(near),
            "depth_compatible_stations": len({s["view"].split("-")[0] for s in near}),
            "edge_present": sum(s["edge_present"] for s in near),
            "patch_agrees": sum(s["patch_agrees"] for s in near),
            "without_directional_edge": sum(not s["edge_present"] for s in near),
        }

    result = {
        "method": "Read-only C40 reference depth and appearance. ±2-pixel patch shift, 2.5–40 degree parallax, both registered source depth estimates within max(.20 m, 15%) for compatibility. Repeated observations are ray/station pairs.",
        "lost": summarize([r for r in records if r["lost"]]),
        "other_steps": summarize([r for r in records if not r["lost"]]),
        "records": records,
    }
    result["lost_window_gaussians"] = {
        key: contributions(load_world(path / "world.npz")[0], cam, pts[lost])
        for key, path in [("raw", RAW), ("zoom", ZOOM)]
    }
    write_json(ROOT / "source-evidence.json", result)
    print(result["lost"], result["lost_window_gaussians"], flush=True)


if __name__ == "__main__":
    run()

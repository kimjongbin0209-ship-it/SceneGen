"""Depth witnesses and diagnostics for the frozen adaptive Hypersim views."""

import json
from dataclasses import replace

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as baseline
from . import hypersim_fusion as bench
from .bundle import digest
from .hypersim_visibility import camera, view
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb

OUT = bench.ROOT / "hypersim-side-alignment"


def triplet(sp, s, i, prior, root):
    chosen = rig.chosen_folder(root)
    gen = json.loads((chosen / "generation.json").read_text())
    plan = json.loads((chosen / "input.json").read_text())
    if gen["input_sha256"] != digest(chosen / "input.json") or plan["condition_sha256"] != digest(
        chosen / "view-0.npz"
    ):
        raise ValueError("Frozen side camera or input differs")
    source, rgb, _, cams = bench.cameras(s, i)
    sz = bench.old_depth(sp, s, i, rgb)
    with np.load(chosen / "view-0.npz") as f:
        side = camera(f["k"], f["c2w"])
    A, D = bench.read_condition(prior, 0), bench.read_condition(chosen, 0)
    za = rig.load_z(prior, 0)
    if not np.isfinite(za).any():
        with np.load(chosen / "A-metric.npz") as f:
            if f["rgb_sha256"].item() != digest(prior / "used-0.png"):
                raise ValueError("Metric fallback RGB changed")
            za = f["z"]
    with np.load(root / "selection.npz") as f:
        parent = np.full(za.shape, np.nan, np.float32)
        parent[f["y"], f["x"]] = f["z"]
    return {
        "a": cams[0],
        "d": side,
        "s": source,
        "sz": sz,
        "src_rgb": rgb,
        "A": A,
        "D": D,
        "za": za,
        "zd": rig.load_z(chosen, 0),
        "ca": read_rgb(prior / "used-0.png"),
        "cd": read_rgb(chosen / "used-0.png"),
        "parent": parent,
    }


def raster(cam, points):
    _, xy, z, ok = rig.point_lookup(cam, points)
    dst = np.full((cam.height, cam.width), np.inf, np.float32)
    np.minimum.at(dst, (xy[ok, 1], xy[ok, 0]), z[ok].astype(np.float32))
    return dst


def depth_witness(scene, side):
    # Only ground-truth supervision/diagnostics. Independent full-FOV captures
    # vote on visibility at D, which is not one of the captured camera poses.
    projections = []
    for path in sorted((bench.FRAMES / scene).glob("????.npz")):
        with np.load(path) as f:
            depth = f["depth"]
            cam = replace(camera(f["K"], f["c2w"]), width=depth.shape[1], height=depth.shape[0])
        ok = np.isfinite(depth) & (depth > 0.3)
        projections.append(raster(side, optical_center(cam) + cam.rays()[ok] * depth[ok, None]))
    if len(projections) < 2:
        return np.full((side.height, side.width), np.nan, np.float32)
    ordered = np.sort(np.stack(projections), axis=0)
    first, second = ordered[:2]
    valid = np.isfinite(second) & (second <= first * 1.04 + 0.025)
    return np.where(valid, (first + second) * 0.5, np.nan).astype(np.float32)


def dist(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return (
        {
            "n": len(v),
            "p10": float(np.quantile(v, 0.1)),
            "median": float(np.median(v)),
            "p90": float(np.quantile(v, 0.9)),
        }
        if len(v)
        else {"n": 0}
    )


def oracle_scale(x, target):
    ok = np.isfinite(x) & np.isfinite(target) & (x > 0.3) & (target > 0.3)
    return float(np.exp(np.median(np.log(target[ok] / x[ok])))) if ok.any() else 1.0


def scaled_replay(t, mask, fa, fd, truth):
    z, _, stages = baseline.fuse(
        t["a"], t["za"] * fa, t["ca"], t["d"], t["zd"] * fd, t["cd"], t["D"][1], mask, t["s"], t["sz"]
    )
    return {
        **{k: int(v.sum()) for k, v in stages.items()},
        "chosen": int(np.isfinite(z).sum()),
        "within_gt_10pct": int((mask & (abs(z / np.maximum(0.001, truth) - 1) <= 0.1)).sum()),
    }


def second(t, truth, hidden, s):
    a, d = t["a"], t["d"]
    y, x = np.nonzero(hidden)
    pts = optical_center(a) + a.rays()[y, x] * truth[y, x, None]
    _, uv, z, inside = rig.point_lookup(d, pts)
    u, v = uv.T
    witness = depth_witness(s, d)
    wz = witness[v, u]
    shared = inside & np.isfinite(wz) & (abs(wz / z - 1) <= 0.05)
    blocked = inside & np.isfinite(wz) & (wz < z * 0.95)
    finite = shared & np.isfinite(t["za"][y, x]) & np.isfinite(t["zd"][v, u])
    # Original A/D residuals on source-anchored rays; local cohort scale
    # cross-checked on spatial blocks so a ratio cannot trivially explain itself.
    za, zd = t["za"][y, x], t["zd"][v, u]
    scales = [
        oracle_scale(p[obs.supported & ~edit], obs.depth[obs.supported & ~edit])
        for p, (obs, edit, _) in [(t["za"], t["A"]), (t["zd"], t["D"])]
    ]
    contrast = lambda im: np.sqrt(np.maximum(cv2.blur(im**2, (7, 7)) - cv2.blur(im, (7, 7)) ** 2, 0)).mean(2)
    ia, idd = t["ca"].astype(np.float32) / 255, t["cd"].astype(np.float32) / 255
    pa, pd = cv2.blur(ia, (5, 5)), cv2.blur(idd, (5, 5))
    colerr = abs(pa[y, x] - pd[v, u]).mean(1)
    texture = np.minimum(contrast(ia)[y, x], contrast(idd)[v, u])
    blocks = (x // 8 + y // 8) % 2
    local = []
    for fold in (0, 1):
        fit = finite & (blocks != fold)
        ev = finite & (blocks == fold)
        if not fit.any() or not ev.any():
            continue
        fa = oracle_scale(za[fit], truth[y[fit], x[fit]])
        fd = oracle_scale(zd[fit], z[fit])
        mask = np.zeros_like(hidden)
        mask[y[ev], x[ev]] = True
        local.append(
            {
                "fit": int(fit.sum()),
                "eval": int(ev.sum()),
                "scale_A": fa,
                "scale_D": fd,
                "replay": scaled_replay(t, mask, fa, fd, truth),
            }
        )
    broadD = oracle_scale(t["zd"][np.isfinite(witness)], witness[np.isfinite(witness)])
    broadA = oracle_scale(t["za"], truth)
    return {
        "n": len(y),
        "in_D_field": int(inside.sum()),
        "in_D_edit": int((inside & t["D"][1][v, u]).sum()),
        "shared": int(shared.sum()),
        "occluded": int(blocked.sum()),
        "unconfirmed": int((~(shared | blocked)).sum()),
        "truth_A_m": dist(truth[y, x]),
        "generated_A_m": dist(za),
        "truth_projection_D_m": dist(z[inside]),
        "generated_D_m": dist(zd[inside]),
        "ratio_A_to_truth": dist((za / truth[y, x])[finite]),
        "ratio_D_to_truth": dist((zd / z)[finite]),
        "color_error_true_warp": dist(colerr[finite]),
        "low_texture": int((finite & (texture < 0.02)).sum()),
        "photo_pass": int((finite & (colerr <= 35 / 255)).sum()),
        "global_anchor_scales": scales,
        "global_anchor_replay": scaled_replay(t, hidden, *scales, truth),
        "diagnostic_scene_scales": [broadA, broadD],
        "diagnostic_scene_replay": scaled_replay(t, hidden, broadA, broadD, truth),
        "local_crossfit": local,
    }


def first(t, truth, seen, root, source_truth):
    with np.load(root / "result" / "fusion.npz") as f:
        added = f["added_z"]
    result = {}
    for name, z in [("parent", t["parent"]), ("side", added)]:
        mask = seen & np.isfinite(z) & (truth - z > np.maximum(0.05, 0.025 * truth))
        y, x = np.nonzero(mask)
        ray = t["a"].rays()[y, x]
        origin = optical_center(t["a"])
        _, p, zs, inside = rig.point_lookup(t["s"], origin + ray * z[y, x, None])
        u, v = p.T
        ref = t["sz"][v, u]
        _, pt, zt, _ = rig.point_lookup(t["s"], origin + ray * truth[y, x, None])
        _, dv, dz, din = rig.point_lookup(t["d"], origin + ray * z[y, x, None])
        dz_pred = t["zd"][dv[:, 1], dv[:, 0]]
        dd = np.linalg.norm(p.astype(float) - pt, axis=1)
        measured = source_truth[v, u]
        real_anchor_pass = (
            inside & np.isfinite(measured) & (zs >= measured + np.maximum(0.05, 0.025 * measured))
        )
        result[name] = {
            "count": len(y),
            "still_behind_with_gt_source": int(real_anchor_pass.sum()),
            "outside_old_view": int((~inside).sum()),
            "missing_source_depth": int((inside & ~np.isfinite(ref)).sum()),
            "behind_old_surface": int(
                (inside & np.isfinite(ref) & (zs >= ref + np.maximum(0.05, 0.025 * ref))).sum()
            ),
            "shortfall_m": dist(truth[y, x] - z[y, x]),
            "depth_over_truth": dist(z[y, x] / truth[y, x]),
            "source_pixel_displacement": dist(dd[inside]),
            "seen_ground_truth_source_over_estimate": dist(zt / t["sz"][pt[:, 1], pt[:, 0]]),
            "side_depth_agreement": dist(abs(dz_pred[din] / dz[din] - 1)),
            "inferred_source_margin_m": dist((zs - ref)[inside]),
        }
    return result


def diagnose():
    report = {}
    for group, sp, s, i, prior, root in rig.routes("ranked"):
        if group != "reserve":
            continue
        t = triplet(sp, s, i, prior, root)
        truth, seen, hidden = baseline.lookup_truth(sp, s, i)
        if s == "ai_001_010":
            with np.load(bench.FRAMES / s / f"{i:04}.npz") as f:
                _, _, source_truth = view(f, 0)
            report[f"{s}/{i}"] = first(t, truth, seen, root, source_truth)
        elif i == 36:
            report[f"{s}/{i}"] = second(t, truth, hidden, s)
    write_report(OUT / "diagnosis.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    diagnose()

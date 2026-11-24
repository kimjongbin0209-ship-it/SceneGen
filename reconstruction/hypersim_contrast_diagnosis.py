"""Paired model-input interventions on the previous shared and wall failures. Evaluation only."""

import math

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_fusion as bench
from . import hypersim_shared_eval as prev
from . import hypersim_shared_learning as learned
from .hypersim_side_alignment import dist, triplet
from .hypersim_wall_guard import OUT as CACHE
from .keyframe_mask import optical_center

OUT = bench.ROOT / "hypersim-boundary-contrast"


def feature_groups():
    starts = [4 + 6 * j for j in range(4)]
    ctx = [31 + 9 * j for j in range(3)]
    return {
        "A_depth_texture_support_distance": list(range(4)),
        "D_field_and_depth": [s + j for s in starts for j in (0, 1)],
        "A_zbuffer_and_observed_D": [s + j for s in starts for j in (2, 3)],
        "warped_RGB_and_texture": [s + j for s in starts for j in (4, 5)],
        "A_reference_support_distance": [28, 29, 30],
        "B_C_and_plane_gaps": [s + j for s in ctx for j in range(6)],
        "D_frustum_and_reference_distances": [s + j for s in ctx for j in (6, 7, 8)],
    }


def replacement(a, b, groups, net):
    """Exact group Shapley differences, averaged over every shared/occluded pair."""
    n = len(groups)
    columns = list(groups.values())
    if sorted(c for group in columns for c in group) != list(range(a.shape[1])):
        raise ValueError("Incomplete feature partition")
    left = np.repeat(a, len(b), axis=0)
    right = np.tile(b, (len(a), 1))
    values = []
    for mask in range(1 << n):
        x = left.copy()
        for j, ids in enumerate(columns):
            if mask & (1 << j):
                x[:, ids] = right[:, ids]
        values.append(float(learned.probability(x, net).astype(np.float64).mean()))
    parts = {}
    for j, name in enumerate(groups):
        parts[name] = sum(
            (values[m | 1 << j] - values[m]) / (n * math.comb(n - 1, m.bit_count()))
            for m in range(1 << n)
            if not m & (1 << j)
        )
    np.testing.assert_allclose(sum(parts.values()), values[-1] - values[0], atol=1e-7)
    return {"shared_mean": values[0], "occluded_mean": values[-1], "contributions": parts}


def auc(good, bad):
    if not len(good) or not len(bad):
        return None
    neg = np.sort(bad)
    return float(
        np.mean((np.searchsorted(neg, good, "left") + np.searchsorted(neg, good, "right")) / (2 * len(neg)))
    )


def run():
    result = {}
    import json

    params = json.loads((CACHE / "context/frozen.json").read_text())["params"]
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != "reserve" or i != 36:
            continue
        dest = CACHE / g / s / f"{i:04}"
        folder = CACHE / "context" / g / s / f"{i:04}"
        t = triplet(sp, s, i, p, r)
        truth, seen, hidden = old.lookup_truth(sp, s, i)
        with np.load(folder / "prediction.npz") as f:
            d = {k: f[k] for k in f}
        if s == "ai_003_007":
            vis = learned.labels(t, s, truth)
            masks = [hidden & (vis == j) for j in (2, 1)]
            with np.load(dest / "local.npz") as l, np.load(dest / "context.npz") as c:
                groups = [
                    np.concatenate([l["features"][m], c["features"][m]], axis=1).astype(np.float32)
                    for m in masks
                ]
            with np.load(CACHE / "v-context.npz") as w:
                report = replacement(*groups, feature_groups(), w)
                for x, m in zip(groups, masks, strict=True):
                    np.testing.assert_allclose(learned.probability(x, w), d["visible"][m], rtol=2e-5)
                left = np.repeat(groups[0], len(groups[1]), axis=0)
                right = np.tile(groups[1], (len(groups[0]), 1))
                probes = [4 + 6 * j for j in range(4)]
                change = {}
                for name, cols in {
                    "A_depth": [0],
                    "A_texture": [1],
                    "A_support_distance": [2, 3],
                    "photo_difference": [j + 4 for j in probes],
                    "D_texture": [j + 5 for j in probes],
                }.items():
                    x = left.copy()
                    x[:, cols] = right[:, cols]
                    change[name] = float(learned.probability(x, w).mean()) - report["shared_mean"]
                report["single_block_swap_from_shared"] = change
            report["auc"] = auc(d["visible"][masks[0]], d["visible"][masks[1]])
            for name, x, m in zip(("shared", "occluded"), groups, masks, strict=True):
                rays = t["a"].rays()[m]
                origin = optical_center(t["a"])
                _, raw_xy, _, ok = rig.point_lookup(t["d"], origin + rays * t["za"][m, None])
                _, gt_xy, _, gtok = rig.point_lookup(t["d"], origin + rays * truth[m, None])
                report[name] = {
                    "features_median": np.median(x, axis=0).tolist(),
                    "score": dist(d["visible"][m]),
                    "raw_target_displacement_px": dist(np.linalg.norm(raw_xy - gt_xy, axis=1)[ok & gtok]),
                }
            result["visibility"] = report
        else:
            z = d["parent"]
            wall = prev.wall_pass(d, "parent", params)
            fg = seen & (truth - z > np.maximum(0.05, 0.025 * truth))
            good = hidden & (abs(z / truth - 1) <= 0.1)
            groups = [good & ~wall, fg]
            c = learned.wall_inputs(t)
            wall_groups = {
                "candidate_source_patch": list(range(9)),
                "farther_source_patches": list(range(9, 36)),
                "depth_and_swept_wall": list(range(36, 41)),
                "color_and_coverage": list(range(41, 45)),
            }
            xs = [learned.wall_features(t, c, np.flatnonzero(m), z[m]) for m in groups]
            with np.load(CACHE / "w.npz") as w:
                report = replacement(*xs, wall_groups, w)
            for name, m, x in zip(("correct_rejected", "foreground"), groups, xs, strict=True):
                report[name] = {
                    "risk": dist(d["parent_risk"][m]),
                    "envelope": dist(d["parent_envelope"][..., params["envelope"]][m]),
                    "risk_veto": int((d["parent_risk"][m] > params["risk"]).sum()),
                    "negative_envelope": int((d["parent_envelope"][..., params["envelope"]][m] < 0).sum()),
                    "features_median": np.median(x, axis=0).tolist(),
                }
            report["foreground_auc"] = auc(d["parent_risk"][fg], d["parent_risk"][groups[0]])
            result["wall"] = report
    write_report(OUT / "diagnosis.json", result)


if __name__ == "__main__":
    run()

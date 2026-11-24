"""Fuse side-view inpaints and measure geometric decisions and rendered holes at the original pose."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as placement
from . import hypersim_fusion as bench
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import guard_old_views
from .hypersim_visibility import camera, view, visibility
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import save_world

# Same constants for every route and both parents, fixed before scoring.
RULE = {
    "probe_scales": [0.85, 0.93, 1.0, 1.07, 1.15],
    "max_relative_depth": 0.12,
    "max_roundtrip_px": 1.5,
    "max_patch_difference": 35 / 255,
    "min_parallax_sine": 0.035,
    "side_disparity_weight": 0.75,
}


def fuse(a, za, ca, side, zd, cd, side_edit, empty, source, source_z):
    y, x = np.nonzero(empty & np.isfinite(za) & (za > 0.3))
    shape = za.shape
    z_out = np.full(shape, np.nan, np.float32)
    color = ca.copy()
    origin = optical_center(a)
    eye = optical_center(side)
    ra = a.rays()[y, x]
    rd = side.rays()
    a_depth = za[y, x]
    a_patch = cv2.blur(ca.astype(np.float32) / 255, (5, 5))[y, x]
    d_patch = cv2.blur(cd.astype(np.float32) / 255, (5, 5))
    best = np.full(len(y), np.inf)
    stage = {
        name: np.zeros(len(y), bool)
        for name in ("side_overlap", "depth_agreement", "reciprocal", "appearance", "source_safe")
    }
    for scale in RULE["probe_scales"]:
        pts = origin + ra * (a_depth * scale)[:, None]
        _, pix, _, inside = placement.point_lookup(side, pts)
        u, v = pix.T
        ds = zd[v, u]
        ok = inside & side_edit[v, u] & np.isfinite(ds) & (ds > 0.3)
        stage["side_overlap"] |= ok
        surface = eye + rd[v, u] * np.nan_to_num(ds)[:, None]
        uv, _, zback, valid = placement.point_lookup(a, surface)
        delta = abs(zback / a_depth - 1)
        ok &= valid & (delta <= RULE["max_relative_depth"])
        stage["depth_agreement"] |= ok
        err = np.hypot(uv[:, 0] - x, uv[:, 1] - y)
        w = RULE["side_disparity_weight"]
        fused = 1 / (w / np.maximum(zback, 0.01) + (1 - w) / a_depth)
        world = origin + ra * fused[:, None]
        uv2, _, _, valid2 = placement.point_lookup(side, world)
        back_error = np.hypot(uv2[:, 0] - u, uv2[:, 1] - v)
        left = world - origin
        right = world - eye
        parallax = np.linalg.norm(np.cross(left, right), axis=1) / np.maximum(
            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-8
        )
        ok &= (
            valid2
            & (np.maximum(err, back_error) <= RULE["max_roundtrip_px"])
            & (parallax >= RULE["min_parallax_sine"])
        )
        stage["reciprocal"] |= ok
        photo = abs(a_patch - d_patch[v, u]).mean(1)
        ok &= photo <= RULE["max_patch_difference"]
        stage["appearance"] |= ok
        _, p, zs, in_source = placement.point_lookup(source, world)
        measured = source_z[p[:, 1], p[:, 0]]
        ok &= ~in_source | ~np.isfinite(measured) | (zs >= measured + np.maximum(0.05, 0.025 * measured))
        stage["source_safe"] |= ok
        cost = delta + photo + 0.12 * (err + back_error)
        keep = ok & (cost < best)
        best[keep] = cost[keep]
        yy, xx = y[keep], x[keep]
        z_out[yy, xx] = fused[keep]
        color[yy, xx] = np.rint(0.70 * cd[v[keep], u[keep]] + 0.30 * ca[yy, xx]).astype(np.uint8)
    masks = {}
    for k, mask in stage.items():
        plane = np.zeros(shape, bool)
        plane[y, x] = mask
        masks[k] = plane
    return z_out, color, masks


def fill_layer(a, depth, color, parent, guards):
    output = np.full_like(depth, np.nan)
    if not np.isfinite(depth).any():
        return parent, output
    new = guard_old_views(initialize(a, color, depth, 1, 8, max_depth_m=200), guards)
    _, xy, z, valid = placement.point_lookup(a, new.means)
    x, y = xy[valid].T
    output[y, x] = z[valid]
    return parent.append(new), output


def lookup_truth(sp, s, i):
    with np.load(bench.FRAMES / s / f"{i:04}.npz") as f:
        source, _, old = view(f, 0)
    _, _, target, _ = bench.cameras(s, i)
    with np.load(target) as f:
        a, _, truth = view(f, 0)
    valid, edit, hidden = visibility(source, old, a, truth)
    return truth, valid & ~edit, hidden


def delta_render(before, after, truth, seen, hidden):
    filled = ~before.supported & after.supported
    tol = np.maximum(0.05, 0.025 * truth)
    wrong_before = before.supported & seen & (truth - before.depth > tol)
    wrong_after = after.supported & seen & (truth - after.depth > tol)
    correct_hidden = filled & hidden & (abs(after.depth / truth - 1) <= 0.1)
    previously_in_front = (
        before.supported
        & after.supported
        & (before.depth - after.depth > np.maximum(0.05, 0.025 * before.depth))
    )
    return {
        "holes_before": int((~before.supported).sum()),
        "holes_after": int((~after.supported).sum()),
        "filled": int(filled.sum()),
        "reopened": int((before.supported & ~after.supported).sum()),
        "filled_gt_hidden": int((filled & hidden).sum()),
        "filled_correct_hidden": int(correct_hidden.sum()),
        "filled_visible_in_front": int((filled & wrong_after).sum()),
        "rendered_fg_before": int(wrong_before.sum()),
        "rendered_fg_after": int(wrong_after.sum()),
        "new_rendered_fg": int((wrong_after & ~wrong_before).sum()),
        "old_surface_occluded": int(previously_in_front.sum()),
    }


def plane_rejections(prior, truth, hidden):
    # Replay the exact previous oracle stratum only after computing the new world.
    with np.load(prior / "ranking.npz") as f:
        y, x = f["y"], f["x"]
        error = abs(f["depth"] / np.maximum(0.001, truth[y, x, None]) - 1)
        feat = f["features"].astype(np.float32)
        support = (error <= 0.10) & f["allowed"] & (feat[..., 9] > 0.5) & (feat[..., 8] > 0.035)
        rejected = hidden[y, x] & support.any(1) & ~(support & (feat[..., 2] < 0.11)).any(1)
    cohort = np.zeros_like(hidden)
    cohort[y, x] = rejected
    return cohort


def run(parent):
    per_group = {}
    for group, sp, s, i, prior, root in placement.routes(parent):
        active = placement.chosen_folder(root)
        plan = json.loads((active / "input.json").read_text())
        generation = json.loads((active / "generation.json").read_text())
        if digest(active / "view-0.npz") != plan["condition_sha256"] or generation["input_sha256"] != digest(
            active / "input.json"
        ):
            raise ValueError("Camera or inpaint inputs changed")
        source, sz, a, _b, cloud, pair, guards, ca, fixed, third = placement.build_reference(sp, s, i, prior)
        base, z0 = pair, fixed
        if parent == "ranked":
            guards = [*guards, ("C", bench.cameras(s, i)[3][2], bench.read_condition(prior, 2)[0])]
            base, z0 = placement.ranked_parent(root, cloud, a, ca, guards, fixed.shape)
        before = render(base, a)
        if int((~before.supported).sum()) != plan.get("parent_holes", plan.get("pair_holes")):
            raise ValueError("Planner and evaluation used different input geometry")
        obs, edit, _ = bench.read_condition(active, 0)
        with np.load(active / "view-0.npz") as f:
            d = camera(f["k"], f["c2w"])
        za = placement.load_z(prior, 0)
        if not np.isfinite(za).any():
            with np.load(active / "A-metric.npz") as f:
                if f["rgb_sha256"].item() != digest(prior / "used-0.png"):
                    raise ValueError("Mismatched reference depth")
                za = f["z"]
        zd = placement.load_z(active, 0)
        cd = read_rgb(active / "used-0.png")
        # Keep previously accepted rays fixed as well as the full footprint of supported surfaces.
        z, color, funnel = fuse(a, za, ca, d, zd, cd, edit, ~before.supported & ~np.isfinite(z0), source, sz)
        merged, new_z = fill_layer(a, z, color, base, [*guards, ("parent", a, before), ("side", d, obs)])
        after = render(merged, a)
        result = root / "result"
        result.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            result / "fusion.npz",
            added_z=new_z,
            holes_before=~before.supported,
            holes_after=~after.supported,
            added_rgb=color[np.isfinite(new_z)],
        )
        if group == "reserve" and parent == "ranked":
            save_world(result / "world.npz", merged, (176, 190, 203))
        save_rgb(result / "original.png", before.rgb)
        save_rgb(result / "fused.png", after.rgb)

        # Ground truth enters only after pose selection, generation, fusion and rasterization.
        truth, seen, hidden = lookup_truth(sp, s, i)
        data = {
            "truth": truth.ravel(),
            "seen": seen.ravel(),
            "hidden": hidden.ravel(),
            "total_hidden": hidden.sum(),
            "total_seen": seen.sum(),
        }
        delta = delta_render(before, after, truth, seen, hidden)
        from_source = render(cloud, a)
        pair_render = delta_render(from_source, render(pair, a), truth, seen, hidden)
        source_to_final = delta_render(from_source, after, truth, seen, hidden)
        row = {
            "scene": s,
            "frame": i,
            "group": group,
            "plan": plan["candidates"][plan["winner"]],
            "wide": active != root,
            "source_anchors": plan["side_anchor_pixels"],
            "edit_pixels": int(edit.sum()),
            "depth_source": "raw_metric" if plan["a_depth_missing"] else "source_aligned",
            "parent": parent,
            "input_sha256": generation["input_sha256"],
            "rgb_sha256": generation["rgb_sha256"][0],
            "depth_sha256": digest(active / "depth-0.npz"),
            "fusion_sha256": digest(result / "fusion.npz"),
            "added": int(np.isfinite(new_z).sum()),
            "render": delta,
            "source_to_pair": pair_render,
            "source_to_final": source_to_final,
            "funnel": {
                k: {"rays": int(mask.sum()), "gt_hidden": int((mask & hidden).sum())}
                for k, mask in funnel.items()
            },
        }
        if group == "reserve":
            cohort = plane_rejections(prior, truth, hidden)
            filled = ~before.supported & after.supported
            correct = abs(after.depth / np.maximum(truth, 0.001) - 1) <= 0.10
            front = seen & (truth - after.depth > np.maximum(0.05, 0.025 * truth))
            row["plane_cohort"] = {
                "total": int(cohort.sum()),
                "originally_empty": int((cohort & ~before.supported).sum()),
                "new_centers": int((cohort & np.isfinite(new_z)).sum()),
                "correct_new_centers": int(
                    (cohort & (abs(new_z / np.maximum(0.001, truth) - 1) <= 0.1)).sum()
                ),
                "new_render_pixels": int((cohort & filled).sum()),
                "correct_new_render_pixels": int((cohort & filled & correct).sum()),
            }
            np.savez_compressed(
                result / "evaluation-masks.npz",
                cohort=cohort,
                correct_hidden=filled & hidden & correct,
                false_foreground=filled & front,
                other=filled & ~(hidden & correct) & ~front,
            )
        write_report(result / "route.json", row)
        aggregate = per_group.setdefault(group, {"rows": [], "data": {}, "methods": {}})
        aggregate["rows"].append(row)
        key = s, i
        aggregate["data"][key] = data
        for name, v in [
            ("fixed2", fixed),
            ("fixed3", third),
            ("parent", z0),
            ("active", np.where(np.isfinite(z0), z0, new_z)),
        ]:
            f = v.ravel()
            aggregate["methods"].setdefault(name, {})[key] = (f, np.where(np.isfinite(f), 1.0, -np.inf))
        print(
            group,
            s,
            i,
            "new points",
            row["added"],
            "net filled",
            delta["holes_before"] - delta["holes_after"],
            flush=True,
        )
    reports = {}
    for group, g in per_group.items():
        methods = {k: bench.summarize(g["data"], v, 0) for k, v in g["methods"].items()}
        matched = {k: methods[k] for k in ("fixed2", "fixed3")}
        if group == "reserve":
            base = matched
        else:
            base = json.loads((bench.OUT / f"{group}.json").read_text())["baselines"]
        passed, _ = bench.decision(methods["active"], base)
        render_stats = {}
        for row in g["rows"]:
            counts = render_stats.setdefault(
                row["scene"], {k: Counter() for k in ("render", "source_to_pair", "source_to_final")}
            )
            for k, v in counts.items():
                v.update(row[k])
        reports[group] = {
            "methods": methods,
            "baselines": base,
            "passed": passed,
            "matched_passed": bench.decision(methods["active"], matched)[0],
            "rendered": render_stats,
            "routes": g["rows"],
        }
    summary = {
        "parent": parent,
        "gate_sha256": digest(bench.GATE),
        "rule": RULE,
        "groups": reports,
        "deploy": all(all(r["passed"].values()) for r in reports.values()),
    }
    write_report(placement.OUT / f"{parent}-comparison.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", choices=["ranked", "pair"], default="ranked")
    run(p.parse_args().parent)

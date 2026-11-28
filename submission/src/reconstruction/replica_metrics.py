"""Held-out RGB-D evaluation for the Replica completion experiment."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .completion_geometry import deltas, depth_tolerance, project
from .completion_metrics import previously_visible
from .geometry import interior
from .metrics import ALPHA, error_statistics


def inspect(view, world_states, reference_truth, renderer):
    truth = view.read_depth()
    rgb_truth = view.read_rgb().astype(np.float32) / 255
    target = np.isfinite(truth) & (truth > 0)
    novel = target & ~previously_visible(view.camera, truth, reference_truth)
    tol = depth_tolerance(truth)
    renders = {name: project(world, view.camera, renderer) for name, world in world_states.items()}
    alpha_valid = {name: render.alpha >= ALPHA for name, render in renders.items()}
    depth_valid = {name: np.isfinite(render.depth) & (render.depth > 0.03) for name, render in renders.items()}
    depth_match = {name: depth_valid[name] & (np.abs(render.depth - truth) <= tol)
                   for name, render in renders.items()}
    point_match = {name: (render.points > 0) & (np.abs(render.points - truth) <= tol)
                   for name, render in renders.items()}
    initial = renders["initial"]
    protected = target & alpha_valid["initial"] & depth_match["initial"] & point_match["initial"]
    paired = protected.copy()
    for name in renders:
        paired &= alpha_valid[name] & depth_valid[name]
    row = {"id": view.id, "frame": view.index, "target_rays": int(target.sum()), "novel_rays": int(novel.sum()),
           "protected_rays": int(protected.sum()), "shared_protected_rays": int(paired.sum()), "arms": {}}
    arrays = {"truth_depth_m": truth, "truth_rgb": rgb_truth, "valid_truth": target, "novel_surface": novel,
              "protected": protected, "shared_protected": paired}
    errors = {}
    source_bits = (1 << len(reference_truth)) - 1
    for name, render in renders.items():
        covered = target & alpha_valid[name] & depth_match[name] & point_match[name]
        lost = protected & ~covered
        lost_alpha = lost & ~alpha_valid[name]
        lost_depth = lost & alpha_valid[name] & ~depth_match[name]
        lost_points = lost & alpha_valid[name] & depth_match[name] & ~point_match[name]
        new_center = (render.index >= 0) & ((world_states[name].sources[np.maximum(render.index, 0)] & source_bits) == 0)
        near_occlusion = protected & alpha_valid[name] & depth_valid[name] & (
            render.depth < initial.depth - depth_tolerance(initial.depth))
        error_depth = np.abs(render.depth[paired] - truth[paired])
        error_rgb = np.abs(render.rgb[paired] - rgb_truth[paired]).mean(axis=1)
        errors[name] = (error_depth, error_rgb)
        row["arms"][name] = deltas(initial, render, protected) | {
            "covered_rays": int(covered.sum()), "covered_novel_rays": int((covered & novel).sum()),
            "newly_covered_rays": int((covered & ~protected).sum()), "lost_covered_rays": int(lost.sum()),
            "lost_alpha": int(lost_alpha.sum()), "lost_render_depth": int(lost_depth.sum()),
            "lost_render_nearer": int((lost_depth & depth_valid[name] & (render.depth < truth - tol)).sum()),
            "lost_point_support": int(lost_points.sum()),
            "lost_point_support_new_center": int((lost_points & new_center).sum()),
            "lost_point_support_new_behind": int((lost_points & new_center & (render.points > truth + tol)).sum()),
            "coverage": float(covered.sum() / target.sum()) if target.any() else None,
            "novel_coverage": float((covered & novel).sum() / novel.sum()) if novel.any() else None,
            "protected_depth": error_statistics(error_depth),
            "protected_rgb_mae": float(error_rgb.mean()) if len(error_rgb) else None,
        }
        arrays.update({
            f"{name}_rgb": render.rgb, f"{name}_depth_m": render.depth, f"{name}_alpha": render.alpha,
            f"{name}_covered": covered, f"{name}_new_occlusion": near_occlusion,
            f"{name}_lost_alpha": lost_alpha, f"{name}_lost_render_depth": lost_depth, f"{name}_lost_point": lost_points,
        })
    return row, errors, arrays


def pooled(rows, errors):
    total = {key: sum(row[key] for row in rows) for key in
             ("target_rays", "novel_rays", "protected_rays", "shared_protected_rays")}
    arms = {}
    for name, paired in errors.items():
        values = [row["arms"][name] for row in rows]
        result = {key: sum(score[key] for score in values) for key in (
            "covered_rays", "covered_novel_rays", "newly_covered_rays", "lost_covered_rays",
            "lost_alpha", "lost_render_depth", "lost_render_nearer", "lost_point_support",
            "lost_point_support_new_center", "lost_point_support_new_behind", "new_occlusion_rays")}
        result["coverage"] = result["covered_rays"] / total["target_rays"] if total["target_rays"] else None
        result["novel_coverage"] = result["covered_novel_rays"] / total["novel_rays"] if total["novel_rays"] else None
        result["new_occlusion_fraction"] = result["new_occlusion_rays"] / max(1, total["protected_rays"])
        depth = np.concatenate([pair[0] for pair in paired])
        rgb = np.concatenate([pair[1] for pair in paired])
        result["protected_depth"] = error_statistics(depth)
        result["protected_rgb_mae"] = float(rgb.mean()) if len(rgb) else None
        for key in ("mean_rgb_drift", "mean_depth_drift_m"):
            numerator = sum((score[key] or 0) * score["protected_rays"] for score in values)
            result[key] = numerator / max(1, total["protected_rays"])
        arms[name] = result
    return total | {"arms": arms}


def heldout_seam(arrays, band_px=8):
    """Compare depths on both sides of the held-out visibility boundary."""
    truth = arrays["truth_depth_m"]
    novel = arrays["novel_surface"]
    known = arrays["valid_truth"] & ~novel
    near_novel = cv2.distanceTransform((~novel).astype(np.uint8), cv2.DIST_L2, 5) <= band_px
    near_known = cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 5) <= band_px
    band = arrays["valid_truth"] & near_novel & near_known & interior(truth)
    names = ("initial", "scale", "affine")
    valid = {name: (arrays[f"{name}_alpha"] >= ALPHA) & np.isfinite(arrays[f"{name}_depth_m"])
             & (arrays[f"{name}_depth_m"] > 0.03) for name in names}
    paired = band & valid["initial"] & valid["scale"] & valid["affine"]
    completed = band & valid["scale"] & valid["affine"]
    errors = {name: np.abs(arrays[f"{name}_depth_m"][paired] - truth[paired]) for name in names}
    after_errors = {name: np.abs(arrays[f"{name}_depth_m"][completed] - truth[completed])
                    for name in ("scale", "affine")}
    return int(band.sum()), {name: int((band & valid[name]).sum()) for name in names}, errors, after_errors


def measure_saved_seams(run, band_px):
    report = json.loads((run / "metrics.json").read_text())
    if report["status"] != "completed":
        raise ValueError("The Replica run is incomplete.")
    rows = []
    shared, after = {}, {}
    for view in report["inspection"]:
        with np.load(run / "inspection" / f"{view['id']}.npz", allow_pickle=False) as arrays:
            count, valid, errors, after_errors = heldout_seam(arrays, band_px)
        for name, values in errors.items():
            shared.setdefault(name, []).append(values)
        for name, values in after_errors.items():
            after.setdefault(name, []).append(values)
        rows.append({"id": view["id"], "frame": view["frame"], "band_rays": count, "valid_rays": valid,
                     "shared": {name: error_statistics(values) for name, values in errors.items()},
                     "after_only": {name: error_statistics(values) for name, values in after_errors.items()}})
    return {"band_px": band_px, "inspection": rows, "pooled": {
        "band_rays": sum(row["band_rays"] for row in rows),
        "valid_rays": {name: sum(row["valid_rays"][name] for row in rows) for name in shared},
        "shared": {name: error_statistics(np.concatenate(values)) for name, values in shared.items()},
        "after_only": {name: error_statistics(np.concatenate(values)) for name, values in after.items()},
    }}


def main():
    parser = ArgumentParser(description="Evaluate held-out depth at the existing-to-novel boundary.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--band-px", type=int, default=8)
    args = parser.parse_args()
    if args.band_px < 1:
        parser.error("--band-px must be positive")
    write_report(args.output, measure_saved_seams(args.run, args.band_px))


if __name__ == "__main__":
    main()

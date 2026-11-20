"""Independent rendered measurements for the bedroom completion experiment."""

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from .completion_geometry import deltas, depth_tolerance, project, classify
from .geometry import pixels_at
from .metrics import ALPHA, MAP_MATCH_M, error_statistics


def seam_holdout(camera):
    y, x = np.indices((camera.height, camera.width))
    return ((x // 12 + 2 * (y // 12)) % 5) == 1


def seam_metrics(reference, surface, unaligned, aligned, camera, renderer):
    """Use a separate band of common pixels excluded from both depth and affine fitting."""
    unaligned = project(unaligned, camera, renderer)
    aligned = project(aligned, camera, renderer)
    near_hole = cv2.distanceTransform((~surface.hole).astype(np.uint8), cv2.DIST_L2, 5) <= 32
    eligible = seam_holdout(camera) & near_hole & surface.known & reference.trusted
    paired = eligible & (unaligned.alpha >= ALPHA) & (aligned.alpha >= ALPHA)
    errors = {name: np.abs(render.depth[paired] - reference.depth[paired])
              for name, render in (("scale", unaligned), ("affine", aligned))}
    return {"eligible_rays": int(eligible.sum()), "shared_rays": int(paired.sum()),
            "arms": {name: error_statistics(error) for name, error in errors.items()}}, errors


def previously_visible(camera, truth, references):
    """Use authored depth only after fusion, for classifying evaluation rays."""
    world = camera.pose.center * CELL_METERS + camera.rays() * truth[..., None]
    world = world.reshape(-1, 3)
    seen = np.zeros(len(world), dtype=bool)
    for prior_camera, prior_truth in references:
        uv, z = prior_camera.project(world)
        pixels, inside = pixels_at(uv, prior_camera)
        x, y = pixels.T
        seen |= inside & (z > 0) & (np.abs(prior_truth[y, x] - z) <= np.maximum(0.025, 0.01 * z))
    return seen.reshape(truth.shape)


def inspect(view, layout, worlds, reference_truth, renderer):
    truth = view.read_inspection_depth()
    rgb_truth = view.read_rgb().astype(np.float32) / 255
    tolerance = depth_tolerance(truth)
    renders = {name: project(world, view.camera, renderer) for name, world in worlds.items()}
    surfaces = {name: classify(layout, view.camera, r) for name, r in renders.items()}
    baseline = renders["initial"]
    surface = surfaces["initial"]
    expected = surface.expected
    visible = expected & (np.abs(surface.depth - truth) <= MAP_MATCH_M)
    novel = visible & ~previously_visible(view.camera, truth, reference_truth)
    per_arm_valid = {name: (r.alpha >= ALPHA) & (r.depth > 0) & np.isfinite(r.depth)
                     for name, r in renders.items()}
    supported = {name: (r.points > 0) & (np.abs(r.points - truth) <= tolerance) & (np.abs(r.depth - truth) <= tolerance)
                 for name, r in renders.items()}
    protected = per_arm_valid["initial"] & supported["initial"]
    shared = protected & np.logical_and.reduce(list(per_arm_valid.values()))
    row = {"id": view.id, "map_rays": int(expected.sum()), "visible_rays": int(visible.sum()),
           "novel_rays": int(novel.sum()), "shared_protected_rays": int(shared.sum()), "arms": {}}
    arrays = {"truth_depth_m": truth, "truth_rgb": rgb_truth, "visible_map": visible, "novel_surface": novel,
              "protected": protected, "shared_protected": shared}
    errors = {}
    baseline_covered = initial_covered = visible & protected
    for name, render in renders.items():
        covered = visible & per_arm_valid[name] & supported[name]
        depth_error = np.abs(render.depth[shared] - truth[shared])
        rgb_error = np.abs(render.rgb[shared] - rgb_truth[shared]).mean(axis=1)
        drift = deltas(baseline, render, protected)
        row["arms"][name] = {"covered_rays": int(covered.sum()),
                              "newly_covered_rays": int((covered & ~baseline_covered).sum()),
                              "lost_covered_rays": int((initial_covered & ~covered).sum()),
                              "covered_novel_rays": int((covered & novel).sum()),
                              "map_coverage": float(covered.sum() / max(1, expected.sum())),
                              "visible_coverage": float(covered.sum() / max(1, visible.sum())),
                              "novel_coverage": float((covered & novel).sum() / novel.sum()) if novel.any() else None,
                              "ray_categories": surfaces[name].counts(),
                              "protected_depth": error_statistics(depth_error),
                              "protected_rgb_mae": float(rgb_error.mean()) if len(rgb_error) else None,
                              **drift}
        errors[name] = (depth_error, rgb_error)
        arrays.update({f"{name}_rgb": render.rgb, f"{name}_depth_m": render.depth, f"{name}_alpha": render.alpha,
                       f"{name}_covered": covered, f"{name}_labels": surfaces[name].labels,
                       f"{name}_new_occlusion": protected & per_arm_valid[name]
                       & (render.depth < baseline.depth - depth_tolerance(baseline.depth))})
    return row, errors, arrays


def pool(rows, errors):
    total = {key: sum(row[key] for row in rows) for key in (
        "map_rays", "visible_rays", "novel_rays", "shared_protected_rays")}
    arms = {}
    for name, pairs in errors.items():
        values = [row["arms"][name] for row in rows]
        arm = {key: sum(value[key] for value in values) for key in (
            "covered_rays", "newly_covered_rays", "lost_covered_rays", "covered_novel_rays",
            "new_occlusion_rays", "protected_rays")}
        arm["map_coverage"] = arm["covered_rays"] / total["map_rays"]
        arm["visible_coverage"] = arm["covered_rays"] / total["visible_rays"]
        arm["novel_coverage"] = arm["covered_novel_rays"] / total["novel_rays"] if total["novel_rays"] else None
        arm["new_occlusion_fraction"] = arm["new_occlusion_rays"] / max(1, arm["protected_rays"])
        depth = np.concatenate([pair[0] for pair in pairs])
        rgb = np.concatenate([pair[1] for pair in pairs])
        arm["protected_depth"] = error_statistics(depth)
        arm["protected_rgb_mae"] = float(rgb.mean()) if len(rgb) else None
        for key in ("mean_rgb_drift", "mean_depth_drift_m"):
            numerator = sum((value[key] or 0) * value["protected_rays"] for value in values)
            arm[key] = numerator / max(1, arm["protected_rays"])
        arm["unobserved_map_rays"] = sum(value["ray_categories"]["unobserved"] for value in values)
        arms[name] = arm
    return total | {"arms": arms}

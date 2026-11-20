"""Compare two reconstructions on shared, held-out camera rays."""

import numpy as np

from .geometry import map_surfaces, nearest_observations


ALPHA = 0.35
MAP_MATCH_M = 0.035


def error_statistics(errors):
    if not len(errors):
        return {"rays": 0, "mae_m": None, "rmse_m": None, "p90_m": None}
    errors = errors.astype(np.float64)
    return {"rays": len(errors), "mae_m": float(errors.mean()), "rmse_m": float(np.sqrt(np.mean(errors**2))),
            "p90_m": float(np.percentile(errors, 90))}


def evaluate_pair(view, layout, before, after, renderer):
    # Inspection depths are loaded here, after both worlds have been frozen.
    truth = view.read_inspection_depth()
    map_z, expected = map_surfaces(layout, view.camera)
    visible = expected & (np.abs(truth - map_z) <= MAP_MATCH_M)
    occluded = expected & (truth < map_z - MAP_MATCH_M)
    map_conflict = expected & ~visible & ~occluded
    tolerance = np.maximum(0.10, 0.035 * truth)
    base = {"map_rays": int(expected.sum()), "visible_map_rays": int(visible.sum()),
            "occluded_map_rays": int(occluded.sum()), "map_conflict_rays": int(map_conflict.sum())}
    renders, scores, valid_maps = {}, {}, {}
    for name, cloud in (("before", before), ("after", after)):
        rgba_depth, alpha, stats = renderer.rasterize(cloud, view.camera)
        depth = rgba_depth[..., 3]
        valid = np.isfinite(depth) & (depth > 0) & (alpha >= ALPHA)
        _, point_depth = nearest_observations(cloud, view.camera, 4.5)
        support = (point_depth > 0) & (np.abs(point_depth - truth) <= tolerance)
        close = np.abs(depth - truth) <= tolerance
        covered = visible & valid & close & support
        hit = visible & valid
        valid_maps[name] = hit
        scores[name] = stats | {
            "valid_visible_rays": int(hit.sum()), "covered_visible_rays": int(covered.sum()),
            "missing_surface_rays": int((visible & ~support & ~valid).sum()),
            "raster_hole_rays": int((visible & support & ~valid).sum()),
            "bad_depth_or_unsupported_rays": int((hit & ~covered).sum()),
            "visible_coverage": float(covered.sum() / visible.sum()) if visible.any() else None,
            "map_coverage": float(covered.sum() / expected.sum()) if expected.any() else None,
            "error_on_own_valid_rays": error_statistics(np.abs(depth[hit] - truth[hit])),
        }
        renders[name] = {"rgb": rgba_depth[..., :3], "depth_m": depth, "alpha": alpha, "covered": covered}
    shared = valid_maps["before"] & valid_maps["after"]
    errors = {name: np.abs(frames["depth_m"][shared] - truth[shared]) for name, frames in renders.items()}
    for name, value in errors.items():
        scores[name]["error_on_paired_rays"] = error_statistics(value)
    return base | {"shared_valid_rays": int(shared.sum()), "arms": scores}, errors, renders


def pooled(rows, errors):
    counts = {key: sum(row[key] for row in rows) for key in ("map_rays", "visible_map_rays", "shared_valid_rays")}
    output = {}
    for name, values in errors.items():
        covered = sum(row["arms"][name]["covered_visible_rays"] for row in rows)
        visible = counts["visible_map_rays"]
        output[name] = {
            "covered_visible_rays": covered, "visible_coverage": covered / visible if visible else None,
            "map_coverage": covered / counts["map_rays"] if counts["map_rays"] else None,
            "error_on_paired_rays": error_statistics(np.concatenate(values)),
        }
    return counts | {"arms": output}

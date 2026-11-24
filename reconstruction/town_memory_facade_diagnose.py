"""Reproduce the D3 facade with the same Gaussian identities before and after affine alignment."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_surface_affine import lattice_pixels
from .geometry import initialize
from .lora_reconstruction import STRIDE, read_rgb
from .town import load_world
from .town_geometry import camera_at
from .town_memory import MIN_DEPTH_M, candidate_visibility, depth_layer, observe
from .town_memory_diagnose import FAR_M, apply_affine, compare_clouds, load_sources, quantiles


# Regions annotated on the saved D3 SDXL image and E5 render at 640 by 360.
FACADE_D3 = (165, 54, 350, 265)
SEAM_D3 = (160, 264, 371, 326)
SEAM_E5 = (165, 235, 380, 345)
SEAM_STD_CONTROL = .8


def rectangle(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def plane(points):
    centered = points - points.mean(axis=0, dtype=np.float64)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    normal = basis[-1]
    if normal[1] < 0:
        normal = -normal
    residual = abs(centered @ normal)
    tangent = centered @ basis[:2].T
    span = np.ptp(np.percentile(tangent, [5, 95], axis=0), axis=0)
    return {"gaussians": len(points), "orthogonal_error_m": quantiles(residual),
            "in_plane_span_m": span.tolist(), "normal_world": normal.tolist()}


def fade_profile(top, bottom):
    """Measure median opacity transition across fixed E5 columns at the wall-foot band."""
    line = np.median(top.alpha[rectangle(SEAM_E5)], axis=1)
    floor = np.median(bottom.alpha[rectangle(SEAM_E5)], axis=1)
    y = np.arange(SEAM_E5[1], SEAM_E5[3])

    def descending(level):
        crossings = np.flatnonzero((line[:-1] >= level) & (line[1:] < level))
        if not len(crossings):
            return None
        idx = crossings[-1]
        return float(y[idx] + (line[idx] - level) / (line[idx] - line[idx + 1]))

    a80, a50, a20 = (descending(level) for level in (.8, .5, .2))
    ground = y[floor >= .35]
    return {"facade_alpha_80_y": a80, "facade_alpha_50_y": a50, "facade_alpha_20_y": a20,
            "fade_80_to_20_px": a20 - a80 if a80 is not None and a20 is not None else None,
            "frozen_ground_alpha_35_y": int(ground[0]) if len(ground) else None,
            "ground_gap_from_alpha_50_px": float(ground[0] - a50) if len(ground) and a50 is not None else None,
            "y": y.tolist(), "median_facade_alpha": line.tolist(), "median_frozen_alpha": floor.tolist()}


def source_stats(raw_rgb, locked_rgb, clip_depth, remaining):
    base = cv2.resize(raw_rgb, (locked_rgb.shape[1], locked_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    texture = {}
    for name, rgb in (("sdxl", base), ("da3_input", locked_rgb)):
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        facade = luma[rectangle(FACADE_D3)].astype(np.float32)
        y0, y1 = SEAM_D3[1], SEAM_D3[3]
        seam = luma[rectangle(SEAM_D3)]
        texture[name] = {"facade_luma": quantiles(facade.ravel()),
                         "facade_abs_vertical_difference_mean": float(abs(np.diff(facade, axis=0)).mean()),
                         "seam_median_luma_by_y": np.median(seam, axis=1).tolist(),
                         "seam_y": list(range(y0, y1))}
    roi = rectangle(FACADE_D3)
    eligible = np.isfinite(clip_depth[roi]) & remaining[roi]
    return {"rgb": texture, "wall_depth_before_affine_m": quantiles(clip_depth[roi][eligible]),
            "wall_depth_initialized_pixels": int(eligible.sum()), "wall_pixels": int(eligible.size)}


def replay(args, renderer):
    route_path = args.run / "roundtrip.json"
    route = json.loads(route_path.read_text())
    comparison_path = args.ablation / "result.json"
    comparison = json.loads(comparison_path.read_text())
    original_file = args.run / "world.npz"
    if (digest(route_path) != comparison["input_report_sha256"]
            or digest(original_file) != comparison["frozen_world_sha256"]):
        raise ValueError("Use the route and frozen world of the D3–B4 ablation")
    frozen, _ = load_world(original_file)
    anchor = camera_at(*route["roundtrip"]["start"])
    steps = [row for row in route["steps"] if row["accepted"]]
    witnesses = [("A", anchor, observe(frozen, anchor, renderer))]
    for row in steps:
        camera = camera_at(*row["pose"])
        witnesses.append((row["name"], camera, observe(frozen, camera, renderer)))
    candidate = comparison["arms"]["base_pose2"]
    record = next(shot for shot in candidate["shots"] if shot["shot"] == "D3")
    source_row = next(row for row in steps if row["name"] == "D3")
    _, folder, rgb, original_edit, _ = load_sources([source_row], [args.run])[0]
    raw_rgb = read_rgb(folder / f"sdxl-{record['seed']}.png")
    source = camera_at(*source_row["pose"])
    old = next(frame for name, _, frame in witnesses if name == "D3")
    with np.load(args.ablation / "base_pose2" / "D3.npz") as arrays:
        edit = arrays["edit"]
        raw_depth, calibrated = arrays["depth_raw"], arrays["depth_calibrated"]
        if (not np.array_equal(arrays["original_edit"], original_edit)
                or not np.array_equal(edit, original_edit & ~old.supported)):
            raise ValueError("The saved D3 mask changed")
    depth = depth_layer(calibrated)
    full = initialize(source, rgb, depth, STRIDE, 2)
    raw_layer = initialize(source, rgb, np.where(edit, depth, np.nan), STRIDE, 2)
    prev_row = steps[steps.index(source_row) - 1]
    prev_cam = camera_at(*prev_row["pose"])
    historical = frozen.take(slice(0, prev_row["world_gaussians"]))
    previous = (prev_row["name"], prev_cam, observe(historical, prev_cam, renderer))
    aligned = apply_affine(raw_layer, full, source, record["selected_method"], record, previous)
    _, z = source.project(aligned.means)
    inside, blocked = candidate_visibility(aligned, source, edit, [*witnesses, ("current_source", source, old)])
    kept = inside & ~blocked & (z > MIN_DEPTH_M) & (z < FAR_M)
    restored, _ = load_world(args.ablation / "base_pose2" / "added.npz")
    accepted = restored.take(slice(0, record["added"]))
    exact = compare_clouds(aligned.take(kept), accepted)
    before = raw_layer.take(kept)
    if not np.array_equal(before.rgb, accepted.rgb):
        raise ValueError("The paired affine comparison must keep the accepted source colors")

    x, y = lattice_pixels(before, source)
    x0, y0, x1, y1 = FACADE_D3
    wall = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    x0, y0, x1, y1 = SEAM_D3
    narrow = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    covars = accepted.covars.copy()
    covars[narrow] *= SEAM_STD_CONTROL ** 2
    reduced = replace(accepted, covars=covars)
    check = camera_at(*next(row["pose"] for row in route["heldout"] if row["id"] == "E5"))
    base = observe(frozen, check, renderer)
    original_e5 = observe(frozen.append(restored), check, renderer)
    with np.load(args.ablation / "base_pose2" / "renders.npz") as stored_raster:
        if (not np.array_equal(original_e5.depth, stored_raster["e5_depth"], equal_nan=True)
                or not np.array_equal(original_e5.alpha, stored_raster["e5_alpha"])):
            raise ValueError("The saved E5 result did not replay")

    save_rgb(args.output / "frozen-e5.png", base.rgb)
    save_rgb(args.output / "full-pair-e5.png", original_e5.rgb)
    stats = {}
    for name, layer in (("pre_affine", before), ("post_affine", accepted), ("smaller_covariance", reduced)):
        rendered = observe(frozen.append(layer), check, renderer)
        only_d3 = observe(layer, check, renderer)
        stats[name] = {"E5_coverage": float(rendered.supported.mean()),
                       "new_E5_rays": int((~base.supported & rendered.supported).sum()),
                       "layer_seam": fade_profile(only_d3, base)}
        save_rgb(args.output / f"{name}.png", rendered.rgb)
        np.savez_compressed(args.output / f"{name}.npz", alpha=rendered.alpha, depth=rendered.depth,
                            layer_alpha=only_d3.alpha, layer_depth=only_d3.depth, support=rendered.supported)
    uv, _ = check.project(before.means[wall])
    moved, _ = check.project(accepted.means[wall])
    plane_before, plane_after = plane(before.means[wall]), plane(accepted.means[wall])
    tilt = np.clip(abs(np.dot(plane_before["normal_world"], plane_after["normal_world"])), 0., 1.)
    np.savez_compressed(args.output / "D3-depth.npz", raw_depth=raw_depth, calibrated=calibrated,
                        applied=depth, edit=edit, accepted_source_xy=np.column_stack((x, y)))
    return {"source": source_row["name"], "seed": record["seed"], "affine": record["selected_method"],
            "orig_world_sha256": digest(original_file), "comparison_sha256": digest(comparison_path),
            "paired_gaussians": len(before), "saved_max_field_difference": exact,
            "full_pair_e5_coverage": float(original_e5.supported.mean()),
            "frozen_e5_coverage": float(base.supported.mean()),
            "source_stats": source_stats(raw_rgb, rgb, depth, edit),
            "facade_planes": {"before": plane_before, "after": plane_after, "normal_change_deg": float(
                np.degrees(np.arccos(tilt))), "E5_point_shift_px": quantiles(np.linalg.norm(moved - uv, axis=1))},
            "regions": {"facade_in_D3": FACADE_D3, "seam_in_D3": SEAM_D3, "seam_in_E5": SEAM_E5},
            "reduced_footprint_centers": int(narrow.sum()), "reduced_std_factor": SEAM_STD_CONTROL,
            "render_stages": stats}


def main():
    from .cuda import MemoryBudget, Renderer

    parser = ArgumentParser(description=__doc__)
    for name in ("run", "ablation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("D3_saved_layer_replay"):
            statistics = replay(args, Renderer())
    write_report(args.output / "diagnosis.json", statistics | {"vram": memory.report()})


if __name__ == "__main__":
    main()

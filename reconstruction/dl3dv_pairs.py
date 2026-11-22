"""Compare fixed and visibility-based DL3DV view pairs at the same target cameras."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import gc
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import Scene, open_dl3dv, resize_intrinsic
from pose_validation.geometry import (
    LONG_EDGE, MIN_OCCUPIED_CELLS, MIN_SHARED_TRACKS, P90_LIMIT_PX,
    LinkVerifier, View, occupied_cells, project, triangulate,
)
from .completion import BUDGET, save_rgb
from .geometry import Camera
from .lora_pairs import MIN_EDIT, MIN_KEEP
from .re10k import CapturedPose, estimate_one


REFERENCE_GAPS = (8, 16, 24, 32)
SUPPORT_GAPS = (4, 8, 16, 24, 32)
PREFERRED_ANGLE_DEG = 5.0
MIN_FIT_ANCHORS = 12


@dataclass
class Anchors:
    source: int
    support: int
    pixels: np.ndarray
    depth: np.ndarray
    diagnostics: dict

    @property
    def rank(self):
        m = self.diagnostics
        return (m["has_geometric_support"], m["angle_weighted_tracks"], m["projected_tracks"],
                m["shared_cells"], -abs(self.support - self.source), -self.support)


def heldout_inputs(scene, indices):
    names = frozenset(scene.frames[index].image_path for index in indices)

    def read(name):
        if name in names:
            raise ValueError(f"The selector attempted to read the target image {name}.")
        return scene.read_image(name)

    return Scene(scene.frames, read)


def metadata_view(frame):
    scale = LONG_EDGE / max(frame.image_size)
    size = tuple(max(1, round(length * scale)) for length in frame.image_size)
    return View(frame, resize_intrinsic(frame.intrinsic, frame.image_size, size), size, np.empty((0, 2)), None)


def shared_anchors(verifier, source, target, support):
    a, b, c = verifier.view(source), metadata_view(verifier.scene.frames[target]), verifier.view(support)
    mapping = verifier.pair(source, support)
    matching = np.flatnonzero(mapping >= 0)
    pixels_a = a.pixels[matching]
    pixels_c = c.pixels[mapping[matching]]
    xyz, eligible, angles = triangulate(a, c, pixels_a, pixels_c)
    pixels_a, pixels_c = pixels_a[eligible], pixels_c[eligible]
    xy_a, z_a = project(a, xyz)
    xy_c, z_c = project(c, xyz)
    xy_b, z_b = project(b, xyz)
    stable = (
        (z_a > 0) & (z_c > 0) & np.isfinite(xyz).all(axis=1)
        & (np.linalg.norm(xy_a - pixels_a, axis=1) <= P90_LIMIT_PX)
        & (np.linalg.norm(xy_c - pixels_c, axis=1) <= P90_LIMIT_PX)
    )
    seen = stable & (z_b > 0) & np.all((xy_b >= 0) & (xy_b < b.size), axis=1)
    counts = [occupied_cells(pixels[seen], view.size) for pixels, view in ((pixels_a, a), (xy_b, b), (pixels_c, c))]
    sigma = np.where(angles[seen] <= PREFERRED_ANGLE_DEG, 1.0, 10.0)
    weights = np.exp(-0.5 * np.square((angles[seen] - PREFERRED_ANGLE_DEG) / sigma))
    total = int(seen.sum())
    diagnostics = {
        "input_matches": len(matching), "above_min_angle": len(angles), "triangulated_anchors": int(stable.sum()),
        "projected_tracks": total, "cells_source_target_support": counts, "shared_cells": min(counts),
        "angle_weighted_tracks": float(weights.sum()),
        "median_angle_deg": float(np.median(angles[seen])) if total else None,
        "has_geometric_support": total >= MIN_SHARED_TRACKS and min(counts) >= MIN_OCCUPIED_CELLS,
    }
    return Anchors(source, support, pixels_a[stable], z_a[stable], diagnostics)


def calibrate_sparse(raw, anchors):
    """Robustly fit positive depth scale and offset in the scene's SfM units."""
    xy = np.rint(anchors.pixels).astype(int)
    width, height = raw.shape[::-1]
    inside = np.all((xy >= 0) & (xy < (width, height)), axis=1)
    xy = xy[inside]
    x, y = xy.T
    d, z = raw[y, x].astype(float), anchors.depth[inside]
    valid = np.isfinite(d) & (d > 0)
    d, z, xy = d[valid], z[valid], xy[valid]
    heldout = (xy[:, 0] // 32 + 2 * (xy[:, 1] // 32)) % 5 == 0
    train = ~heldout
    if train.sum() < MIN_FIT_ANCHORS:
        return None, {"fit_anchors": int(train.sum()), "heldout_anchors": int(heldout.sum()),
                      "reason": "insufficient_spread_calibration_anchors"}
    xd, yd = float(np.median(d[train])), float(np.median(z[train]))
    dp, zp = d[train] / xd, z[train] / yd
    # Narrow depth ranges do not reliably identify an offset.
    spread = lambda values: np.diff(np.percentile(values, (10, 90)))[0]
    use_offset = min(spread(dp), spread(zp)) >= 0.12
    X = np.column_stack((dp, np.ones_like(dp))) if use_offset else dp[:, None]
    coef = np.array([np.median(zp / dp), 0.0] if use_offset else [np.median(zp / dp)])
    for _ in range(8):
        residual = (X @ coef - zp) / zp
        weights = np.sqrt(np.minimum(1.0, 0.10 / np.maximum(np.abs(residual), 1e-8))) / zp
        update, *_ = np.linalg.lstsq(weights[:, None] * X, weights * zp, rcond=None)
        if not np.isfinite(update).all() or update[0] <= 0:
            break
        coef = update
    scale, shift = float(coef[0] * yd / xd), float(coef[1] * yd) if use_offset else 0.0
    error = np.abs(scale * d[heldout] + shift - z[heldout]) / z[heldout]
    metrics = {"fit_anchors": int(train.sum()), "heldout_anchors": len(error), "mode": "scale_shift" if use_offset else "scale",
               "scale": scale, "shift_sfm": shift,
               "heldout_relative_median": float(np.median(error)) if len(error) else None}
    return (scale * raw + shift).astype(np.float32), metrics


def rgb_depth(scene, view, index, model):
    bgr, intrinsic, rectified = scene.load_frame(index, LONG_EDGE, color=True)
    np.testing.assert_allclose(intrinsic, view.intrinsic)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    camera = Camera(CapturedPose(view.frame.center), intrinsic, *view.size, view.extrinsic)
    raw = estimate_one(model, rgb, camera)
    valid_input = rectified > 0 if rectified is not None else np.ones(raw.shape, bool)
    return rgb, camera, np.where(valid_input, raw, np.nan)


def rasterize(source_camera, rgb, depth, target_view, *, return_depth=False):
    """Project source pixels with a z buffer and remove unstable support boundaries."""
    valid = np.isfinite(depth) & (depth > 0)
    safe = np.where(valid, depth, 0)
    kernel = np.ones((3, 3), np.uint8)
    interior = valid & (cv2.erode(safe, kernel) > 0) & (
        (cv2.dilate(safe, kernel) - cv2.erode(safe, kernel)) <= 0.055 * safe)
    rays = source_camera.rays()[interior]
    points = source_camera.pose.center_m + rays * depth[interior, None]
    xy, z = project(target_view, points)
    width, height = target_view.size
    inside = (z > 0) & np.isfinite(xy).all(axis=1) & np.all((xy >= -0.5) & (xy < np.array((width, height)) - 0.5), axis=1)
    rounded = np.floor(xy[inside] + 0.5).astype(int)
    x, y = rounded.T
    order = np.argsort(z[inside], kind="stable")
    cells, first = np.unique((y * width + x)[order], return_index=True)
    visible = np.zeros((height, width), bool)
    visible.flat[cells] = True
    colors = rgb[interior][inside][order[first]]
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas.reshape(-1, 3)[cells] = colors
    if not len(cells):
        return (canvas, visible, np.zeros(visible.shape, np.float32)) if return_depth else (canvas, visible)
    distance, labels = cv2.distanceTransformWithLabels(
        (~visible).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    palette = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    palette[labels[visible]] = canvas[visible]
    keep = cv2.erode((distance <= 1.5).astype(np.uint8),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    canvas[keep] = palette[labels[keep]]
    canvas[~keep] = 0
    if return_depth:
        z_buffer = np.zeros(visible.shape, np.float32)
        z_buffer.flat[cells] = z[inside][order[first]]
        values = np.zeros(int(labels.max()) + 1, np.float32)
        values[labels[visible]] = z_buffer[visible]
        return canvas, keep, np.where(keep, values[labels], 0)
    return canvas, keep


def project_candidate(verifier, target, anchors, model, cache):
    a = anchors.source
    if a not in cache:
        cache[a] = rgb_depth(verifier.scene, verifier.view(a), a, model)
    rgb, camera, raw = cache[a]
    calibrated, fit = calibrate_sparse(raw, anchors)
    record = {
        "frames": [verifier.scene.frames[index].name for index in (a, target, anchors.support)],
        "indices": [a, target, anchors.support],
        "reference_gap": target - a,
        "anchors": anchors.diagnostics, "calibration": fit,
        "preserved_fraction": None, "edited_fraction": None, "mask_in_range": False,
    }
    if calibrated is None:
        return record, None
    guide, keep = rasterize(camera, rgb, calibrated, metadata_view(verifier.scene.frames[target]))
    preserved = float(keep.mean())
    record.update({"preserved_fraction": preserved, "edited_fraction": 1 - preserved,
                   "mask_in_range": MIN_KEEP <= preserved <= 1 - MIN_EDIT})
    return record, (guide, keep)


def select_candidates(verifier, target, frozen, model, cache):
    options = []
    for gap in REFERENCE_GAPS:
        source = target - gap
        if source < 0 or source in frozen:
            continue
        supports = sorted({source + sign * offset for sign in (-1, 1) for offset in SUPPORT_GAPS
                           if 0 <= source + sign * offset < target and source + sign * offset not in frozen})
        if not supports:
            continue
        anchors = max((shared_anchors(verifier, source, target, support) for support in supports), key=lambda p: p.rank)
        record, images = project_candidate(verifier, target, anchors, model, cache)
        record["support_candidates"] = [verifier.scene.frames[index].name for index in supports]
        options.append((record, images))
    if not options:
        raise ValueError("No usable input poses for a fixed target.")
    return options


def candidate_rank(option):
    record, _ = option
    m = record["anchors"]
    reliable = m["has_geometric_support"]
    keep = record["preserved_fraction"] if record["preserved_fraction"] is not None else -1.0
    return (reliable and record["mask_in_range"], reliable, record["mask_in_range"], keep,
            m["shared_cells"], m["angle_weighted_tracks"], -record["reference_gap"])


def save_projection(output, name, row, images):
    if images is None:
        return
    stem = Path(row["frames"][1]).stem
    folder = output / name[:10] / stem / row["arm"]
    folder.mkdir(parents=True, exist_ok=True)
    guide, keep = images
    save_rgb(folder / "projection.png", guide)
    if not cv2.imwrite(str(folder / "keep.png"), keep.astype(np.uint8) * 255):
        raise OSError(folder / "keep.png")
    row["projection"] = str((folder / "projection.png").relative_to(output))
    row["keep_mask"] = str((folder / "keep.png").relative_to(output))


def freeze_scene(scene, old, model, output):
    lookup = {frame.name: i for i, frame in enumerate(scene.frames)}
    fixed = [tuple(lookup[name] for name in item["frames"]) for item in old["links"]]
    frozen = {target for _, target, _ in fixed}
    verifier = LinkVerifier(heldout_inputs(scene, frozen), support_step=24)
    cache, selected = {}, []
    for (a, b, c), historical in zip(fixed, old["links"], strict=True):
        baseline, display = project_candidate(verifier, b, shared_anchors(verifier, a, b, c), model, cache)
        baseline["arm"] = "fixed_original"
        baseline["original_passed"] = historical["passed"]
        baseline["original_shared_tracks"] = historical["shared_tracks"]
        save_projection(output, old["id"], baseline, display)
        options = select_candidates(verifier, b, frozen, model, cache)
        gap24, fixed_images = next(option for option in options if option[0]["reference_gap"] == 24)
        reference = dict(gap24, arm="fixed_input_only")
        save_projection(output, old["id"], reference, fixed_images)
        preferred, adaptive_images = max(options, key=candidate_rank)
        chosen = dict(preferred, arm="adaptive")
        save_projection(output, old["id"], chosen, adaptive_images)
        selected.append({"target": scene.frames[b].name, "arms": [baseline, reference, chosen],
                         "candidates": [record for record, _ in options]})
    print(old["id"][:10], "frozen", old["split"], len(selected), flush=True)
    return {"scene": old["id"], "split": old["split"], "targets": selected}


def assess_scene(scene, frozen, output):
    verifier = LinkVerifier(scene, support_step=24)
    for item in frozen["targets"]:
        for arm in item["arms"]:
            a, b, c = arm["indices"]
            metrics, _ = verifier.triplet(a, b, c)
            if arm["arm"] == "fixed_original" and (
                metrics["passed"] != arm["original_passed"] or metrics["shared_tracks"] != arm["original_shared_tracks"]
            ):
                raise ValueError("The fixed baseline changed from the original DL3DV audit.")
            arm["matches"] = {name: int((verifier.pair(i, j) >= 0).sum()) for name, i, j in
                              (("source_target", a, b), ("source_support", a, c), ("support_target", c, b))}
            arm["metrics"] = metrics
            arm["passes_with_mask"] = metrics["passed"] and arm["mask_in_range"]
        target = item["arms"][0]["indices"][1]
        bgr, _, _ = scene.load_frame(target, LONG_EDGE, color=True)
        path = output / frozen["scene"][:10] / Path(item["target"]).stem / "target.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), bgr):
            raise OSError(path)
        item["target_rgb"] = str(path.relative_to(output))
    print(frozen["scene"][:10], "validated", [(item["target"], item["arms"][-1]["metrics"]["passed"])
                                                for item in frozen["targets"]], flush=True)


def run(root, audit, da3, output):
    import torch
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget

    begin = perf_counter()
    cv2.setNumThreads(2)
    old = json.loads(audit.read_text())
    output.mkdir(parents=True, exist_ok=False)
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("load_da3"):
            model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
        frozen = []
        for entry in old["scenes"]:
            scene = open_dl3dv(root / entry["id"])
            with memory.measure(f"select_{entry['id'][:10]}"):
                frozen.append(freeze_scene(scene, entry, model, output))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    settings = {
        "reference_gaps": REFERENCE_GAPS, "support_gaps": SUPPORT_GAPS, "score_angle_deg": PREFERRED_ANGLE_DEG,
        "preserved_range": [MIN_KEEP, 1 - MIN_EDIT], "min_fit_anchors": MIN_FIT_ANCHORS, "long_edge": LONG_EDGE,
    }
    write_report(output / "frozen-poses.json", {"settings": settings, "scenes": frozen})
    for row in frozen:
        assess_scene(open_dl3dv(root / row["scene"]), row, output)
    write_report(output / "results.json", {"settings": settings, "scenes": frozen,
                                           "vram": memory.report(), "seconds": perf_counter() - begin})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scenes, args.audit, args.da3, args.output)


if __name__ == "__main__":
    main()

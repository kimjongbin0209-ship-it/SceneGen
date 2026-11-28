"""Fit depth-supervised affine residuals to visible, connected Gaussian surfaces."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv
from pose_validation.geometry import LONG_EDGE
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_guide_ablation import (
    ARMS, POINT_DEPTH_WEIGHT, apply_stored_transform, frozen_inputs, measured_frame,
    normalized_reference, read_json, rescale_fit,
)
from .dl3dv_posed_depth import observation
from .geometry import initialize, interior, pixels_at
from .lora import load_inputs, pair_directory, verify_pair
from .lora_dl3dv import SIZE
from .lora_reconstruction import STRIDE, append_layer, raster, read_rgb, stored_camera
from .re10k import estimate_one


SURFACE_Z_GAP = .05
REFERENCE_Z_GAP = .08
NORMAL_COSINE = .85
MIN_MATCHES = (32, 8)
LINEAR_LIMIT = .07
TRANSLATION_LIMIT = .12
VARIANTS = ("scale_only", "global_affine", "surface_affine")


def lattice_pixels(layer, camera):
    uv, _ = camera.project(layer.means)
    pixels, inside = pixels_at(uv, camera)
    if not inside.all() or not (pixels % STRIDE == STRIDE // 2).all():
        raise ValueError("Surface labels require the original Gaussian sampling coordinates.")
    return pixels.T


def visible_in_reference(points, camera, depth, reliable):
    uv, z = camera.project(points)
    px, inside = pixels_at(uv, camera)
    u, v = px.T
    observed = inside & (z > .03) & reliable[v, u]
    reference_z = np.where(observed, depth[v, u], 0.)
    delta = z - reference_z
    foreground = observed & (delta < -REFERENCE_Z_GAP * reference_z)
    occluded = observed & (delta > REFERENCE_Z_GAP * reference_z)
    shared = observed & ~(foreground | occluded)
    return shared, foreground, occluded, reference_z


def label_surfaces(layer, camera, reference_camera, reference_depth, reliable):
    x, y = lattice_pixels(layer, camera)
    tx, ty = x // STRIDE, y // STRIDE
    width, height = camera.width, camera.height
    shape = (len(range(STRIDE // 2, height, STRIDE)), len(range(STRIDE // 2, width, STRIDE)))
    grid = np.full(shape, -1, np.int32)
    grid[ty, tx] = np.arange(len(layer))
    _, z = camera.project(layer.means)
    shared, front, occluded, reference_z = visible_in_reference(layer.means, reference_camera, reference_depth, reliable)
    valid_normal = np.linalg.norm(layer.normals, axis=1) > .5

    def neighbors(first, second):
        both = (first >= 0) & (second >= 0)
        a, b = first[both], second[both]
        similar_z = abs(z[a] - z[b]) <= SURFACE_Z_GAP * np.minimum(z[a], z[b])
        cosine = np.sum(layer.normals[a] * layer.normals[b], axis=1)
        normal_continuity = (~(valid_normal[a] & valid_normal[b])) | (cosine >= NORMAL_COSINE)
        reference_continuity = (~(shared[a] & shared[b])
                                | (abs(reference_z[a]-reference_z[b]) <= REFERENCE_Z_GAP * np.minimum(reference_z[a], reference_z[b])))
        edges = np.zeros_like(both)
        edges[both] = similar_z & normal_continuity & reference_continuity & (front[a] == front[b])
        return edges

    graph = np.zeros((2 * shape[0] - 1, 2 * shape[1] - 1), np.uint8)
    graph[::2, ::2] = grid >= 0
    graph[::2, 1::2] = neighbors(grid[:, :-1], grid[:, 1:])
    graph[1::2, ::2] = neighbors(grid[:-1], grid[1:])
    _, marks = cv2.connectedComponents(graph, connectivity=4)
    return marks[::2, ::2].copy(), shared, occluded, front


def fit_surfaces(anchor_norm, camera_norm, sfm_unit, full, edited, global_report, camera,
                 first_camera, first_depth, first_reliable, reference, edit, renderer):
    from .cuda import fit_affine

    marks, shared, occluded, front = label_surfaces(full, camera, first_camera, first_depth, first_reliable)
    x, y = lattice_pixels(full, camera)
    xe, ye = lattice_pixels(edited, camera)
    full_ids = marks[y // STRIDE, x // STRIDE]
    edit_ids = marks[ye // STRIDE, xe // STRIDE]
    visible = shared & ~edit[y, x] & interior(reference)[y, x]
    if (edit_ids == 0).any():
        raise ValueError("An edited Gaussian has no original surface label.")
    global_full = apply_stored_transform(full, global_report)
    global_edit = apply_stored_transform(edited, global_report)
    zero = np.zeros(3, np.float32)
    normalized = global_full.transform(np.eye(3, dtype=np.float32) / sfm_unit, zero, zero)
    result = replace(global_edit, means=global_edit.means.copy(), normals=global_edit.normals.copy(),
                     covars=global_edit.covars.copy())
    mask = ~edit & interior(reference)
    rows, adopted = [], []
    counts = np.bincount(full_ids[visible], minlength=marks.max()+1)
    for group in np.unique(edit_ids):
        if counts[group] < sum(MIN_MATCHES):
            continue
        source = full_ids == group
        dest = edit_ids == group
        _, report = fit_affine(anchor_norm, normalized.take(source), camera_norm, renderer, fit_mask=mask,
                               source_fit=visible[source], min_matches=MIN_MATCHES, point_depth_weight=POINT_DEPTH_WEIGHT,
                               linear_limit=LINEAR_LIMIT, translation_limit=TRANSLATION_LIMIT)
        rescale_fit(report, sfm_unit)
        rows.append({"label": int(group), "all_points": int(source.sum()), "editable_points": int(dest.sum()),
                     "visible_fit_candidates": int(counts[group]), "transform": report})
        if not report["accepted"]:
            continue
        aligned = apply_stored_transform(global_edit.take(dest), report)
        result.means[dest], result.normals[dest], result.covars[dest] = aligned.means, aligned.normals, aligned.covars
        adopted.append(int(group))
    moved = np.linalg.norm(result.means - global_edit.means, axis=1)
    affected = moved > 1e-7
    stats = {"surface_groups": int(marks.max()), "groups_with_edit": int(len(np.unique(edit_ids))),
             "visible_for_fit": int(visible.sum()), "occluded_in_a": int(occluded.sum()),
             "foreground_conflicts": int(front.sum()), "groups_screened_for_fit": len(rows),
             "groups_optimized": sum(x["transform"]["optimizer_steps"] > 0 for x in rows),
             "groups_adopted": len(adopted), "groups": rows, "candidate_centers": len(edited),
             "shifted_centers": int(affected.sum()),
             "median_shift_sfm": float(np.median(moved[affected])) if affected.any() else 0.}
    return global_edit, result, stats, marks, adopted


def group_image(marks, adopted, shape):
    group_rgb = np.full((int(marks.max()) + 1, 3), 130, np.uint8)
    group_rgb[0] = 26
    rng = np.random.default_rng(2026)
    for label in adopted:
        group_rgb[label] = rng.integers(70, 236, 3)
    return cv2.resize(group_rgb[marks], shape, interpolation=cv2.INTER_NEAREST)


def evaluate(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    args.generated = args.guide_run / "generation"
    generated, cases, source, fixed, generated_path, poses_path, manifest_sha = frozen_inputs(args)
    prior_path = args.guide_run / "reconstruction" / "reconstruction.json"
    prior = read_json(prior_path)
    if (prior["status"] != "completed" or prior["original_manifest_sha256"] != manifest_sha
            or prior["generated_sha256"] != digest(generated_path) or prior["fixed_cameras_sha256"] != digest(poses_path)
            or prior["seeds"] != generated["seeds"] or prior["arms"] != list(ARMS)):
        raise ValueError("The prior affine run must match the same images, masks and cameras.")
    prior_cases = {f["id"]: f for f in prior["frames"]}
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    reports = []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("depth_model"):
            model = DepthAnything3.from_pretrained(args.metric).eval().to("cuda")
        for pair in cases:
            key = pair["id"]
            known = fixed[key]
            name = known["reconstruction_pose"]
            previous_path = args.guide_run / "reconstruction" / key / "rays.npz"
            frozen = prior_cases[key]
            scene = open_dl3dv(args.scenes / pair["scene"])
            a, b, c = pair["indices"]
            if [scene.frames[i].name for i in (a, b, c)] != known["input_frames"] or name in known["input_frames"]:
                raise ValueError("The reconstruction input poses changed.")
            e = next(i for i, f in enumerate(scene.frames) if f.name == name)
            first, exam = observation(scene, a, LONG_EDGE), observation(scene, e, SIZE[0])
            np.testing.assert_allclose(exam.camera.world_to_camera, known["heldout_extrinsic"])
            np.testing.assert_allclose(exam.camera.intrinsic, known["heldout_intrinsic"])
            folder = pair_directory(args.original, pair)
            verify_pair(folder, pair, ("edit.png", "geometry.npz"))
            _, edit = load_inputs(folder)
            target = stored_camera(pair)
            with np.load(folder / "geometry.npz", allow_pickle=False) as data:
                reference = data["reference_depth"].copy()
            with memory.measure("reference/" + key):
                raw = estimate_one(model, first.rgb, first.camera)
                fit = pair["calibration"]
                depth = np.where(first.valid, raw * fit["scale"] + fit["shift_sfm"], np.nan)
                reliable = interior(depth)
                anchor = initialize(first.camera, first.rgb, depth, STRIDE, 1)
                anchor_norm, camera_norm, unit = normalized_reference(anchor, target, reference)
            dest = args.output / key
            dest.mkdir(parents=True)
            save_rgb(dest / "observed-reference.png", exam.rgb)
            arrays = {}
            row = {k: frozen[k] for k in ("id", "condition", "reconstruction_pose", "input_frames",
                                          "new_sparse_points", "sparse_points", "regions")}
            row.update(frozen_rays_sha256=digest(previous_path), trials=[])
            with np.load(previous_path, allow_pickle=False) as rays:
                truth, novel = rays["truth"], rays["novel"]
                if (novel & (truth > .03)).sum() != known["new_sparse_points"]:
                    raise ValueError("The frozen E ray count changed.")
                arrays.update(truth=truth, novel=novel)
                for trial in frozen["trials"]:
                    seed = trial["seed"]
                    records = {}
                    for arm in ARMS:
                        root, sample = source[key, seed, arm]
                        saved = trial["arms"][arm]
                        image_path = root / sample["file"]
                        if digest(image_path) != sample["sha256"] or sample["sha256"] != saved["generated_sha256"]:
                            raise ValueError(f"A generated RGB image changed: {image_path}")
                        rgb = read_rgb(image_path)
                        with memory.measure(f"{name}/{seed}/{arm}"):
                            fit = saved["depth_calibration"]
                            db = (estimate_one(model, rgb, target) * fit["scale"] + fit["shift_m"]).astype(np.float32)
                            db[~(np.isfinite(db) & (db > .03))] = np.nan
                            full = initialize(target, rgb, db, STRIDE, 2)
                            edited = initialize(target, rgb, np.where(edit, db, np.nan), STRIDE, 2)
                            after_global, local, stats, marks, accepted = fit_surfaces(
                                anchor_norm, camera_norm, unit, full, edited, saved["affine_fit"], target,
                                first.camera, depth, reliable, reference, edit, renderer,
                            )
                            frames, fusion = {}, {}
                            for variant, layer in zip(VARIANTS, (edited, after_global, local), strict=True):
                                world, fusion[variant] = append_layer(anchor, first.camera, depth, reliable, layer)
                                frames[variant] = raster(world, exam.camera, renderer)
                        common = np.logical_and.reduce([v[3] for v in frames.values()])
                        replay = {}
                        for variant, old_name in zip(VARIANTS[:2], ("scale_only", "affine"), strict=True):
                            label = f"{arm}-{old_name}-{seed}"
                            old_mask, old_depth = rays[label + "-valid"], rays[label + "-depth"]
                            valid = old_mask & frames[variant][3]
                            replay[variant] = {"mask_delta_px": int((old_mask != frames[variant][3]).sum()),
                                               "max_abs_depth_delta_sfm": float(np.max(abs(old_depth[valid]-frames[variant][2][valid]), initial=0.))}
                        for variant, frame in frames.items():
                            label = f"{arm}-{variant}-{seed}"
                            save_rgb(dest / (label + ".png"), frame[1])
                            arrays[label + "-depth"], arrays[label + "-valid"] = frame[2:]
                        label = f"{arm}-groups-{seed}"
                        save_rgb(dest / (label + ".png"), group_image(marks, accepted, SIZE))
                        records[arm] = {"global_fit": saved["affine_fit"], "surface_fit": stats,
                                        "generated_sha256": sample["sha256"], "baseline_replay": replay} | {
                            v: measured_frame(frame, exam.rgb, truth, novel, common, row["regions"]) | fusion[v]
                            for v, frame in frames.items()
                        }
                    row["trials"].append({"seed": seed, "arms": records})
            np.savez_compressed(dest / "rays.npz", **arrays)
            reports.append(row)
            print(name, "completed", flush=True)
    write_report(args.output / "surface-affine.json", {
        "status": "completed", "prior_run_sha256": digest(prior_path), "generated_sha256": digest(generated_path),
        "frozen_cameras_sha256": digest(poses_path), "pairs_sha256": manifest_sha, "seeds": generated["seeds"],
        "arms": ARMS, "variants": VARIANTS, "gsplat": renderer.version, "size_px": SIZE, "frames": reports,
        "surface": {"neighbor_depth_relative": SURFACE_Z_GAP, "reference_depth_relative": REFERENCE_Z_GAP,
                    "normal_cosine": NORMAL_COSINE, "min_train_validation": MIN_MATCHES,
                    "linear_limit": LINEAR_LIMIT, "normalized_translation_limit": TRANSLATION_LIMIT},
        "vram": memory.report(),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("scenes", "original", "prior", "guide_run", "metric", "output"):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()

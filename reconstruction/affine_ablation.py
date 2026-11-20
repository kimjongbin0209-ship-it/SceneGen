"""Replay E3 with individual saved affine transforms enabled or disabled."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .__main__ import BUDGET
from .bundle import ROOT, digest, load_bundle
from .geometry import Cloud, initialize, map_surfaces, merge, nearest_observations
from .metrics import ALPHA, MAP_MATCH_M, error_statistics


def read_npz(path):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def rebuild(inputs, enabled):
    world, prior, history = None, [], []
    for view, layer, affine in inputs:
        incoming = layer.transform(*affine) if view.id in enabled else layer
        world, counts = merge(world, incoming, view.camera, prior, 3.0)
        prior.append((view.camera, nearest_observations(world, view.camera, 2.5)[1]))
        history.append({"id": view.id, **counts, "world_gaussians": len(world)})
    return world, history


def render(renderer, world, camera, truth, visible):
    output, alpha, stats = renderer.rasterize(world, camera)
    depth = output[..., 3]
    valid = visible & np.isfinite(depth) & (depth > 0) & (alpha >= ALPHA)
    _, point_depth = nearest_observations(world, camera, 4.5)
    tolerance = np.maximum(0.10, 0.035 * truth)
    supported = (point_depth > 0) & (np.abs(point_depth - truth) <= tolerance)
    covered = valid & supported & (np.abs(depth - truth) <= tolerance)
    return {"depth_m": depth, "alpha": alpha, "covered": covered, "valid": valid}, stats


def check_control(baseline, world, frame, name):
    expected_world = read_npz(baseline / f"world-{name}.npz")
    for key, value in vars(world).items():
        np.testing.assert_array_equal(value, expected_world[key], err_msg=f"{name} world {key}")
    original = read_npz(baseline / "inspection" / f"E3-{name}.npz")
    np.testing.assert_array_equal(frame["covered"], original["covered"])
    for key in ("alpha", "depth_m"):
        np.testing.assert_allclose(frame[key], original[key], rtol=2e-6, atol=2e-6)


def undo_in_fused_world(world, source_mask, affine):
    matrix, offset, pivot = affine
    inverse = np.linalg.inv(matrix)
    undone = world.take(source_mask).transform(inverse, -(inverse @ offset), pivot)
    arrays = {key: value.copy() for key, value in vars(world).items()}
    for key in ("means", "normals", "covars"):
        arrays[key][source_mask] = getattr(undone, key)
    return Cloud(**arrays)


def evaluate(frame, reference, truth, denominator):
    covered, original = frame["covered"], reference["covered"]
    shared = frame["valid"] & reference["valid"]
    return {
        "covered_rays": int(covered.sum()),
        "coverage": float(covered.sum() / denominator),
        "newly_covered_vs_reference": int((covered & ~original).sum()),
        "lost_coverage_vs_reference": int((original & ~covered).sum()),
        "candidate_on_paired_rays": error_statistics(np.abs(frame["depth_m"][shared] - truth[shared])),
        "reference_on_paired_rays": error_statistics(np.abs(reference["depth_m"][shared] - truth[shared])),
    }


def run(bundle, baseline, output):
    from .cuda import MemoryBudget, Renderer

    layout, references, inspection, manifest = load_bundle(bundle)
    e3 = next(view for view in inspection if view.id == "E3")
    metrics_path = baseline / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    runtime = json.loads((baseline / "runtime.json").read_text())
    if metrics["status"] != "completed" or metrics["input_manifest_sha256"] != digest(manifest):
        raise ValueError("The original comparison must use this completed, fixed input.")
    for path, checksum in runtime["code_sha256"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Baseline implementation has changed in {path}.")
    stride = metrics["settings"]["gaussian_pixel_stride"]
    inputs, transform_ids = [], []
    for i, (view, row) in enumerate(zip(references, metrics["views"], strict=True)):
        if view.id != row["id"]:
            raise ValueError("The saved acquisitions are in a different order.")
        depth = np.load(baseline / "depth" / f"{view.id}-calibrated.npy", allow_pickle=False)
        layer = initialize(view.camera, view.read_rgb(), depth, stride, 1 << i)
        affine = row["affine"]
        transform = None
        if affine["accepted"]:
            transform_ids.append(view.id)
            transform = tuple(np.asarray(affine[key], dtype=np.float32)
                              for key in ("matrix", "translation_m", "pivot_m"))
        inputs.append((view, layer, transform))
    if not transform_ids:
        raise ValueError("The baseline has no accepted affine transforms to ablate.")

    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    all_transforms = frozenset(transform_ids)
    no_affine, _ = rebuild(inputs, frozenset())
    with_affine, on_history = rebuild(inputs, all_transforms)
    expected_depth, expected = map_surfaces(layout, e3.camera)
    truth = e3.read_inspection_depth()
    visible = expected & (np.abs(expected_depth - truth) <= MAP_MATCH_M)
    denominator = int(expected.sum())
    masks, chosen_frames = {}, {}
    checks, trials = {}, {"remove_one": [], "enable_one": []}
    with MemoryBudget(BUDGET) as memory:
        renderer = Renderer()
        with memory.measure("control_before"):
            before, _ = render(renderer, no_affine, e3.camera, truth, visible)
        with memory.measure("control_after"):
            after, _ = render(renderer, with_affine, e3.camera, truth, visible)
        check_control(baseline, no_affine, before, "before")
        check_control(baseline, with_affine, after, "after")
        checks = {"before_covered_rays": int(before["covered"].sum()),
                  "after_covered_rays": int(after["covered"].sum()), "exact_coverage_masks": True,
                  "exact_gaussian_arrays": True}
        print("Both E3 control masks and world arrays reproduced.", flush=True)
        initially_lost = before["covered"] & ~after["covered"]

        for mode, reference in (("remove_one", after), ("enable_one", before)):
            for role in transform_ids:
                active = all_transforms - {role} if mode == "remove_one" else {role}
                world, hist = rebuild(inputs, active)
                label = f"{mode}_{role}"
                with memory.measure(label):
                    frame, stats = render(renderer, world, e3.camera, truth, visible)
                payload = evaluate(frame, reference, truth, denominator)
                payload["originally_lost_rays_covered"] = int((frame["covered"] & initially_lost).sum())
                trials[mode].append({"id": role, "enabled": [name for name in transform_ids if name in active],
                                     **payload, "fusion": hist, **stats})
                masks[label] = frame["covered"]
                if mode == "remove_one":
                    chosen_frames[role] = frame
                print(f"{label}: {payload['covered_rays']}/{denominator} covered", flush=True)

        best = max(trials["remove_one"], key=lambda row: row["covered_rays"])
        role = best["id"]
        source_index = next(i for i, (view, _, _) in enumerate(inputs) if view.id == role)
        # The earliest source owns the unchanged geometry of each merged representative sample.
        sources = with_affine.sources.astype(np.int32)
        owned = (sources & -sources) == (1 << source_index)
        fixed_membership = undo_in_fused_world(with_affine, owned, inputs[source_index][2])
        with memory.measure("undo_after_fusion"):
            direct, _ = render(renderer, fixed_membership, e3.camera, truth, visible)
        geometry_only = {"id": role, "transformed_gaussians": int(owned.sum()),
                         **evaluate(direct, after, truth, denominator)}
        np.savez_compressed(output / "e3-top-frame.npz", **chosen_frames[role])
        np.savez_compressed(output / "e3-ablation-masks.npz", **masks)

    write_report(output / "e3-replay.json", {
        "status": "completed", "inspection": e3.id, "input_manifest_sha256": digest(manifest),
        "source_metrics_sha256": digest(metrics_path), "denominator": denominator, "controls": checks,
        "method": "reuse saved calibrated depths, transforms and order; rerun fusion per ablation",
        "trials": trials, "best_removal": role, "all_affine_fusion": on_history,
        "undo_after_fusion": geometry_only, "vram": memory.report(),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.bundle, args.baseline, args.output)

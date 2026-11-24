"""Replay coverage stages from saved cafe RGB, depths estimated again, and frozen affines."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET
from .dl3dv_guide_ablation import apply_stored_transform
from .dl3dv_surface_affine import label_surfaces, lattice_pixels
from .geometry import initialize, interior
from .lora import release_cuda
from .lora_reconstruction import STRIDE, read_rgb
from .re10k import estimate_one
from .town import load_world
from .town_geometry import camera_at
from .town_memory import MIN_DEPTH_M, candidate_visibility, depth_layer, holes, observe


STAGES = ("raw", "calibrated", "affine", "in_edit", "accepted")
FAR_M = 20.
RENDER_FAR_M = 30.


def quantiles(array):
    if not len(array):
        return None
    return dict(zip(("p10", "p50", "p90"), map(float, np.percentile(array, [10, 50, 90])), strict=True))


def calibrate(raw, params):
    """Keep the pre-clip values for inspecting range failures as well as the depth sent to splatting."""
    values = (raw * params["scale"] + params["shift_m"]).astype(np.float32)
    return values, depth_layer(values)


def calibration_fit_samples(raw, before):
    target = np.where(before.supported, before.depth, 0.)
    y, x = np.indices(raw.shape)
    holdout = ((x//12 + 2*(y//12)) % 5) == 0
    fit = before.supported & interior(target) & interior(raw) & (x % 6 == 2) & (y % 6 == 2) & ~holdout
    return {"count": int(fit.sum()), "raw_m": quantiles(raw[fit]), "render_m": quantiles(target[fit])}


def apply_affine(layer, full, camera, method, metadata, last):
    if method == "depth_only":
        return layer
    transformed = apply_stored_transform(layer, metadata["global_affine"])
    if method == "global_affine":
        return transformed
    if method != "surface_affine":
        raise ValueError(f"Unrecognized recorded transform {method}")
    _, previous_camera, previous = last
    reliable = previous.supported & interior(np.where(previous.supported, previous.depth, 0.))
    marks, _, _, _ = label_surfaces(full, camera, previous_camera, previous.depth, reliable)
    u, v = lattice_pixels(layer, camera)
    groups = marks[v // STRIDE, u // STRIDE]
    transformed = replace(transformed, means=transformed.means.copy(),
                          normals=transformed.normals.copy(), covars=transformed.covars.copy())
    # Apply each residual to the original group labels used by the saved optimization.
    for row in metadata["surface_affine"]["groups"]:
        report = row["transform"]
        if report["accepted"]:
            selected = groups == row["label"]
            out = apply_stored_transform(transformed.take(selected), report)
            for name in ("means", "normals", "covars"):
                getattr(transformed, name)[selected] = getattr(out, name)
    return transformed


def tally_depth(edit, raw, calibrated, valid):
    finite = np.isfinite(calibrated)
    y, x = np.indices(edit.shape)
    sampled = edit & (x % STRIDE == STRIDE // 2) & (y % STRIDE == STRIDE // 2)
    return {"edit_rays": int(edit.sum()), "raw_in_range_rays": int((edit & np.isfinite(raw) & (raw > MIN_DEPTH_M)
                                                                  & (raw < FAR_M)).sum()),
            "calibrated_valid_rays": int((edit & valid).sum()),
            "at_or_below_near_rays": int((edit & finite & (calibrated <= MIN_DEPTH_M)).sum()),
            "at_or_beyond_far_rays": int((edit & finite & (calibrated >= FAR_M)).sum()),
            "between_init_and_render_far_rays": int((edit & (calibrated >= FAR_M) & (calibrated < RENDER_FAR_M)).sum()),
            "nonfinite_rays": int((edit & ~finite).sum()), "edit_lattice_rays": int(sampled.sum()),
            "raw_quantiles_m": quantiles(raw[edit & np.isfinite(raw)]),
            "calibrated_before_clip_quantiles_m": quantiles(calibrated[edit & finite])}


def compare_clouds(reconstructed, saved):
    if len(reconstructed) != len(saved):
        raise ValueError(f"Saved Gaussian count differs from replay ({len(saved)} versus {len(reconstructed)}).")
    maximum = {}
    for field, fitted in vars(reconstructed).items():
        accepted = getattr(saved, field)
        if not np.allclose(fitted, accepted, rtol=1e-5, atol=2e-5):
            raise ValueError(f"Replayed Gaussian field {field} differs from the accepted saved layer.")
        maximum[field] = float(np.max(np.abs(fitted.astype(np.float64)-accepted), initial=0))
    return maximum


def missing_causes(region, frames):
    remaining = region & ~frames["accepted"].supported
    candidates = (
        ("protect_prior_views", frames["in_edit"].supported),
        ("left_source_edit", frames["affine"].supported),
        ("affine_reprojection", frames["calibrated"].supported),
        ("depth_calibration_or_range", frames["raw"].supported),
        ("subthreshold_footprint", np.logical_or.reduce([frame.alpha > 0 for frame in frames.values()])),
    )
    labels = np.zeros(region.shape, np.uint8)
    counts = {}
    for label, (name, mask) in enumerate(candidates, start=1):
        found = remaining & mask
        labels[found] = label
        counts[name] = int(found.sum())
        remaining &= ~found
    counts["no_projected_footprint"] = int(remaining.sum())
    labels[remaining] = len(candidates) + 1
    return counts, labels


def source_folder(name, runs):
    for root in runs:
        if (root / name / "result.json").is_file():
            return root / name
    raise FileNotFoundError(f"Saved RGB and mask for {name} were not found")


def load_sources(steps, runs):
    sources = []
    for row in steps:
        folder = source_folder(row["name"], runs)
        seed = row["selected_seed"]
        metadata = next(item for item in row["candidates"] if item["seed"] == seed)
        used = folder / f"used-{seed}.png"
        raw = folder / f"sdxl-{seed}.png"
        if digest(used) != metadata["locked_rgb_sha256"] or digest(raw) != metadata["sdxl_rgb_sha256"]:
            raise ValueError(f"RGB provenance mismatch for {row['name']}")
        edit = cv2.imread(str(folder / "edit.png"), cv2.IMREAD_GRAYSCALE)
        if edit is None or int((edit > 0).sum()) != row["edit_rays"]:
            raise ValueError(f"Edit mask does not match the recorded shot {row['name']}")
        sources.append((row, folder, read_rgb(used), edit > 0, metadata))
    return sources


def inspect(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    report_path = args.run / "roundtrip.json"
    report = json.loads(report_path.read_text())
    paths = args.run / "world-initial.npz", args.run / "world.npz"
    if any(digest(path) != report[key] for path, key in zip(paths, ("initial_world_sha256", "world_sha256"), strict=True)):
        raise ValueError("The stored worlds have changed")
    initial, world = [load_world(path)[0] for path in paths]
    if any(fitted.tobytes() != getattr(world, name)[:len(initial)].tobytes()
           for name, fitted in vars(initial).items()):
        raise ValueError("The saved world no longer has the initial Gaussians as an exact prefix")
    steps = [row for row in report["steps"] if row["accepted"]]
    sources = load_sources(steps, [args.run, *args.sources])
    test = next(row for row in report["heldout"] if row["id"] == args.view)
    camera = camera_at(*test["pose"])
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("da3_replay"):
            model = DepthAnything3.from_pretrained(args.da3).eval().to("cuda")
            depths = [estimate_one(model, rgb, camera_at(*row["pose"])) for row, _, rgb, _, _ in sources]
        del model
        release_cuda()
        with memory.measure("gsplat_audit"):
            result = replay(sources, depths, report, initial, world, camera, test, renderer, args)
    write_report(args.output / "diagnosis.json", result | {"vram": memory.report(),
                 "run_report_sha256": digest(report_path), "world_sha256": digest(paths[1])})


def replay(sources, depths, report, initial, world, camera, test, renderer, args):
    first = observe(initial, camera, renderer)
    region = holes(first)
    with np.load(args.run / args.view / "comparison.npz") as original_raster:
        recorded_region = original_raster["new"]
        recorded_alpha, recorded_depth = original_raster["after_alpha"], original_raster["after_depth"]
    if not np.array_equal(region, recorded_region) or int(region.sum()) != test["originally_unobserved"]:
        raise ValueError("The held-out new-area mask did not replay")
    origin = camera_at(*report["roundtrip"]["start"])
    prior = [("A", origin, observe(initial, origin, renderer))]
    combined = dict.fromkeys(STAGES, initial)
    range_control = initial
    receipts = []
    used, old_test = len(initial), first
    for (row, folder, rgb, edit, metadata), raw in zip(sources, depths, strict=True):
        name, method = row["name"], row["selected_method"]
        shot = camera_at(*row["pose"])
        base = world.take(slice(0, used))
        before = observe(base, shot, renderer)
        if not np.array_equal(holes(before), edit):
            raise ValueError(f"The stored edit mask for {name} did not replay")
        preclip, depth = calibrate(raw, metadata["depth_calibration"])
        full = initialize(shot, rgb, depth, STRIDE, 2)
        calibrated = initialize(shot, rgb, np.where(edit, depth, np.nan), STRIDE, 2)
        relaxed_range = np.where(edit & (preclip > MIN_DEPTH_M), preclip, np.nan)
        range_control = range_control.append(initialize(shot, rgb, relaxed_range, STRIDE, 2,
                                                        max_depth_m=RENDER_FAR_M))
        raw_layer = initialize(shot, rgb, np.where(edit & (raw > MIN_DEPTH_M), raw, np.nan), STRIDE, 2)
        affine = apply_affine(calibrated, full, shot, method, metadata, prior[-1])
        inside, blocked = candidate_visibility(affine, shot, edit, [*prior, (name, shot, before)])
        stored = world.take(slice(used, row["world_gaussians"]))
        difference = compare_clouds(affine.take(inside & ~blocked), stored)
        layers = dict(zip(STAGES, (raw_layer, calibrated, affine, affine.take(inside), stored), strict=True))
        masks = {}
        for stage, layer in layers.items():
            combined[stage] = combined[stage].append(layer)
            masks[stage] = edit & observe(base.append(layer), shot, renderer).supported
        after = observe(world.take(slice(0, row["world_gaussians"])), shot, renderer)
        if int(masks["accepted"].sum()) != row["filled_edit_rays"]:
            raise ValueError(f"The stored render at {name} did not replay")
        prior.append((name, shot, after))
        used = row["world_gaussians"]
        found = observe(world.take(slice(0, used)), camera, renderer)
        receipts.append({
            "shot": name, "seed": row["selected_seed"], "method": method,
            "depth": tally_depth(edit, raw, preclip, np.isfinite(depth)),
            "scale_and_offset_fit": calibration_fit_samples(raw, before),
            "scale": metadata["depth_calibration"]["scale"], "offset_m": metadata["depth_calibration"]["shift_m"],
            "centers": {stage: len(layer) for stage, layer in layers.items()},
            "source_mask_support": {stage: int(mask.sum()) for stage, mask in masks.items()},
            "view_rays_covered_after_append": int((region & found.supported).sum()),
            "view_rays_gained_on_append": int((region & found.supported & ~old_test.supported).sum()),
            "view_rays_lost_on_append": int((region & ~found.supported & old_test.supported).sum()),
            "replay_max_abs_array_difference": difference,
        })
        np.savez_compressed(args.output / f"{name}.npz", depth_raw=raw, depth_preclip=preclip, edit=edit, **masks)
        old_test = found
        print(f"{name} {len(calibrated)} candidate centers, {len(stored)} accepted", flush=True)

    frames = {stage: observe(cloud, camera, renderer) for stage, cloud in combined.items()}
    after = frames["accepted"]
    if (not np.array_equal(after.alpha, recorded_alpha)
            or not np.array_equal(after.depth, recorded_depth, equal_nan=True)
            or int((region & after.supported).sum()) != test["newly_supported"]):
        raise ValueError("The final held-out raster does not match the recorded render")
    counts, labels = missing_causes(region, frames)
    first_support = {stage: region & frame.supported for stage, frame in frames.items()}
    shifts = {}
    for a, b in zip(STAGES[:-1], STAGES[1:], strict=True):
        shifts[b] = {"gained": int((first_support[b] & ~first_support[a]).sum()),
                     "lost": int((first_support[a] & ~first_support[b]).sum())}
    range_mask = region & observe(range_control, camera, renderer).supported
    np.savez_compressed(args.output / f"{args.view}.npz", region=region, labels=labels,
                        prior_rgb=first.rgb, final_rgb=after.rgb, alpha=after.alpha, depth=after.depth,
                        calibrated_30m=range_mask, **first_support)
    remaining = region & ~after.supported
    return {"view": test, "stage_support": {stage: int(mask.sum()) for stage, mask in first_support.items()},
            "stage_deltas": shifts, "missing_rays": int(remaining.sum()),
            "range_control_before_affine": {"initialization_far_m": RENDER_FAR_M,
                                            "supported_rays": int(range_mask.sum()),
                                            "additional_vs_20m": int((range_mask & ~first_support["calibrated"]).sum())},
            "final_missing_alpha_zero": int((remaining & (after.alpha == 0)).sum()),
            "final_missing_alpha_nonzero": int((remaining & (after.alpha > 0)).sum()),
            "missing_by_last_supported_stage": counts, "shots": receipts}


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("run", "da3", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="*", default=[])
    parser.add_argument("--view", default="E5")
    inspect(parser.parse_args())


if __name__ == "__main__":
    main()

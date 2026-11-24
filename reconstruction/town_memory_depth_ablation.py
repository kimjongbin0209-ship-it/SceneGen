"""Compare depth calibration on the frozen cafe world with the same D3 and B4 inputs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_guide_ablation import fit_centers, normalized_reference
from .dl3dv_posed_depth import Observation, base_depths, load_base
from .dl3dv_surface_affine import fit_surfaces
from .geometry import depth_fit_masks, fit_depth, initialize, interior, solve_depth_fit
from .lora import release_cuda
from .lora_reconstruction import STRIDE
from .re10k import estimate_one
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import (
    FOREGROUND_TOLERANCE_M, MAX_PRIOR_OCCLUSION, MIN_DEPTH_M, SKY, Projection, depth_layer, holes,
    observe, preserved_metrics, protect_candidates, protected_regions,
)
from .town_memory_diagnose import FAR_M, load_sources, quantiles, tally_depth


MODES = ("scale_offset", "scale_only", "base_pose2")
SHOT_NAMES = ("D3", "B4")


@dataclass(frozen=True)
class Shot:
    row: dict
    observation: Observation
    original_edit: np.ndarray
    edit: np.ndarray
    before: Projection
    previous: tuple
    depth_settings: dict

    @property
    def reference(self):
        return np.where(self.before.supported, self.before.depth, 0.)


def matched_shots(run, report, initial, frozen, renderer, witnesses):
    rows = [row for row in report["steps"] if row["name"] in SHOT_NAMES and row["accepted"]]
    if tuple(row["name"] for row in rows) != SHOT_NAMES:
        raise ValueError("The frozen D3–B4 pair must be present in route order")
    cameras = {name: (camera, projection) for name, camera, projection in witnesses}
    route_rows = [row for row in report["steps"] if row["accepted"]]
    shots = []
    for row, _, rgb, edit, metadata in load_sources(rows, [run]):
        name = row["name"]
        camera, current = cameras[name]
        previous = route_rows[route_rows.index(row) - 1]
        previous_camera = cameras[previous["name"]][0]
        end = previous["world_gaussians"]
        prefix = frozen.take(slice(0, end)) if end > len(initial) else initial
        before = observe(prefix, camera, renderer)
        if not np.array_equal(edit, holes(before)):
            raise ValueError(f"The saved source mask for {name} did not replay")
        previous_observation = (previous_camera, observe(prefix, previous_camera, renderer))
        shots.append(Shot(row, Observation(rgb, camera, np.ones(edit.shape, bool)),
                          edit, edit & ~current.supported, before, previous_observation,
                          metadata["depth_calibration"]))
    return shots


def fit_pair_scale(shots, depths):
    # Both predictions are in the same DA3 model units. Use one shared conversion to world meters.
    samples = [depth_fit_masks(depth, shot.reference, shot.before.supported)
               for shot, depth in zip(shots, depths, strict=True)]
    in_depth = np.concatenate([z[fit] for z, (fit, _) in zip(depths, samples, strict=True)]).astype(np.float64)
    target = np.concatenate([shot.reference[fit] for shot, (fit, _) in zip(shots, samples, strict=True)])
    if len(in_depth) < 40:
        raise ValueError("Too few stable input overlap rays for the joint depth scale")
    scale, shift = solve_depth_fit(in_depth, target, np.ones_like(in_depth),
                                   float(np.median(target / in_depth)), scale_only=True)
    output = []
    for shot, depth, (fit, check) in zip(shots, depths, samples, strict=True):
        scaled = (depth * scale).astype(np.float32)
        valid = check & np.isfinite(scaled) & (scaled > .03)
        output.append((scaled, {"scale": scale, "shift_m": shift, "map_fit_samples": int(fit.sum()),
                                "pooled_fit_samples": len(in_depth), "map_validation_samples": int(valid.sum()),
                                "map_validation_median_abs_m": (
                                    float(np.median(abs(scaled[valid] - shot.reference[valid])))
                                    if valid.any() else None)}))
    return output


def estimate_depths(shots, metric_checkpoint, base_checkpoint, memory):
    from depth_anything_3.api import DepthAnything3

    with memory.measure("metric_mono_D3_B4"):
        metric = DepthAnything3.from_pretrained(metric_checkpoint).eval().to("cuda")
        mono = [estimate_one(metric, shot.observation.rgb, shot.observation.camera) for shot in shots]
    del metric
    release_cuda()
    with memory.measure("base_pose2_D3_B4"):
        model = load_base(base_checkpoint)
        pair = base_depths(model, [shot.observation for shot in shots], pose_conditioned=True)
    del model
    release_cuda()
    arms = {}
    for key in MODES[:2]:
        arms[key] = [fit_depth(raw, shot.reference, shot.before.supported, scale_only=key == "scale_only")
                     for shot, raw in zip(shots, mono, strict=True)]
    for (_, cal), shot in zip(arms["scale_offset"], shots, strict=True):
        for key in ("scale", "shift_m", "map_fit_samples"):
            if not np.isclose(cal[key], shot.depth_settings[key], rtol=1e-7, atol=1e-7):
                raise ValueError(f"The original scale/offset did not replay for {shot.row['name']}: {key}")
    arms["base_pose2"] = fit_pair_scale(shots, pair)
    return {mode: list(zip(raws, depths, strict=True))
            for mode, raws, depths in zip(MODES, (mono, mono, pair), (arms[k] for k in MODES), strict=True)}


def affine_proposals(frozen, source, depth, edited, renderer):
    camera, rgb = source.observation.camera, source.observation.rgb
    reference, edit = source.reference, source.original_edit
    full = initialize(camera, rgb, depth, STRIDE, 2)
    _, global_fit = fit_centers(frozen, full, edited, camera, reference, edit, renderer)
    root, norm_cam, unit = normalized_reference(frozen, camera, reference)
    previous_cam, previous = source.previous
    reliable = previous.supported & interior(np.where(previous.supported, previous.depth, 0.))
    globally, locally, surface_fit, _, _ = fit_surfaces(
        root, norm_cam, unit, full, edited, global_fit, camera, previous_cam, previous.depth,
        reliable, reference, edit, renderer)
    variants = [("surface_affine", locally)] if surface_fit["groups_adopted"] else []
    if global_fit["accepted"]:
        variants.append(("global_affine", globally))
    return variants + [("depth_only", edited)], global_fit, surface_fit


def try_patch(world, frozen, source, raw, calibrated, parameters, witnesses, renderer):
    camera, rgb = source.observation.camera, source.observation.rgb
    depth = depth_layer(calibrated)
    old = observe(world, camera, renderer)
    mask = source.edit
    edit_depth = np.where(mask, depth, np.nan)
    report = {"shot": source.row["name"], "seed": source.row["selected_seed"], "calibration": parameters,
              "original_edit_depth": tally_depth(source.original_edit, raw, calibrated, np.isfinite(depth)),
              "remaining_edit_depth": tally_depth(mask, raw, calibrated, np.isfinite(depth)),
              "accepted": False, "added": 0, "proposals": []}
    m = STRIDE // 2
    if not np.isfinite(edit_depth[m::STRIDE, m::STRIDE]).any():
        return world, old, report | {"reason": "no_valid_new_depth_samples"}

    edited = initialize(camera, rgb, edit_depth, STRIDE, 2)
    proposals, global_fit, surface_fit = affine_proposals(frozen, source, depth, edited, renderer)
    report.update({"global_affine": global_fit, "surface_affine": surface_fit,
                   "calibrated_candidates": len(edited)})
    for method, candidate in proposals:
        _, z = camera.project(candidate.means)
        in_range = (z > MIN_DEPTH_M) & (z < FAR_M)
        proof = [*witnesses, ("current_source", camera, old)]
        kept, notes = protect_candidates(candidate.take(in_range), camera, mask, proof)
        trial = {"method": method, "left_depth_range": int((~in_range).sum()), **notes}
        report["proposals"].append(trial)
        if not len(kept):
            continue
        expanded = world.append(kept)
        updated = observe(expanded, camera, renderer)
        supported_new = int((mask & ~old.supported & updated.supported).sum())
        foreground = {name: preserved_metrics(ref, observe(expanded, cam, renderer), ref.supported)
                      ["new_foreground_fraction"] for name, cam, ref in proof}
        max_foreground = max(foreground.values())
        trial.update({"filled_rays": supported_new, "new_foreground_by_view": foreground,
                      "max_new_foreground_fraction": max_foreground})
        if supported_new and max_foreground <= MAX_PRIOR_OCCLUSION:
            return expanded, updated, report | {"accepted": True, "added": len(kept), "selected_method": method,
                                               "filled_rays": supported_new}
    return world, old, report | {"reason": "no_proposal_passed_the_common_fusion_checks"}


def new_foreground(before, after):
    delta = before.depth - after.depth
    return before.supported & after.supported & (delta > np.maximum(FOREGROUND_TOLERANCE_M, .025 * before.depth))


def verify_saved_projection(projection, path):
    with np.load(path) as saved:
        if (not np.array_equal(projection.alpha, saved["after_alpha"])
                or not np.array_equal(projection.depth, saved["after_depth"], equal_nan=True)):
            raise ValueError(f"The frozen original did not replay at {path.parent.name}")


def save_assessment(output, world, frozen, initial, cameras, anchors, regions, renderer):
    held_cam, return_cam = cameras
    initial_e5, frozen_e5, initial_a, frozen_a = anchors
    result = observe(world, held_cam, renderer)
    returned = observe(world, return_cam, renderer)
    new = ~frozen_e5.supported & result.supported
    original_region = holes(initial_e5)
    return_extra = new_foreground(frozen_a, returned)
    return_total = new_foreground(initial_a, returned)
    np.savez_compressed(output / "renders.npz", e5_alpha=result.alpha, e5_depth=result.depth, new_e5=new,
                        addition_depth_foreground_e5=new_foreground(frozen_e5, result),
                        return_depth=returned.depth, return_alpha=returned.alpha,
                        return_new_foreground=return_extra, return_original_foreground=return_total)
    save_rgb(output / "e5.png", result.rgb)
    save_rgb(output / "return.png", returned.rgb)
    unchanged = all(value.tobytes() == getattr(world, key)[:len(frozen)].tobytes()
                    for key, value in vars(frozen).items())
    if not unchanged:
        raise ValueError("The frozen cafe world was altered")
    return {"frozen_prefix_exact": unchanged, "gaussians": len(world), "appended": len(world)-len(frozen),
            "E5": {"screen_rays": result.supported.size, "supported": int(result.supported.sum()),
                   "coverage": float(result.supported.mean()), "new_from_frozen": int(new.sum()),
                   "remaining_before": int((~frozen_e5.supported).sum()),
                   "new_from_initial": int((original_region & result.supported).sum()),
                   "new_depth_m": quantiles(result.depth[new]), "frozen_surfaces": preserved_metrics(
                       frozen_e5, result, frozen_e5.supported)},
            "return_vs_frozen": protected_regions(frozen, world, return_cam, frozen_a, returned, regions),
            "return_vs_initial": protected_regions(initial, world, return_cam, initial_a, returned, regions)}


def run(args):
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    report_path = args.run / "roundtrip.json"
    report = json.loads(report_path.read_text())
    paths = args.run / "world-initial.npz", args.run / "world.npz"
    fingerprints = [digest(path) for path in paths]
    if fingerprints != [report["initial_world_sha256"], report["world_sha256"]]:
        raise ValueError("Use the original saved cafe worlds")
    initial, frozen = [load_world(path)[0] for path in paths]
    cameras = [camera_at(*next(v["pose"] for v in report["heldout"] if v["id"] == "E5")),
               camera_at(*report["roundtrip"]["start"])]
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    arms = {}
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("frozen_render"):
            held_cam, return_cam = cameras
            anchors = [observe(scene, cam, renderer)
                       for cam in cameras for scene in (initial, frozen)]
            for ref, name in zip(anchors[1::2], ("E5", "return"), strict=True):
                verify_saved_projection(ref, args.run / name / "comparison.npz")
            views = [("A", return_cam)] + [(row["name"], camera_at(*row["pose"]))
                                          for row in report["steps"] if row["accepted"]]
            witnesses = [(name, camera, observe(frozen, camera, renderer)) for name, camera in views]
            shots = matched_shots(args.run, report, initial, frozen, renderer, witnesses)
            baseline = args.output / "frozen"
            baseline.mkdir()
            arms["frozen"] = save_assessment(baseline, frozen, frozen, initial, cameras, anchors,
                                             report["regions"], renderer)
        estimates = estimate_depths(shots, args.da3metric, args.da3base, memory)
        for mode, depths in estimates.items():
            destination = args.output / mode
            destination.mkdir()
            world, protection, rows = frozen, list(witnesses), []
            for shot, (raw, (calibrated, params)) in zip(shots, depths, strict=True):
                name = shot.row["name"]
                metric_raw = calibrated if mode == "base_pose2" else raw
                with memory.measure(f"{mode}/{name}"):
                    world, latest, row = try_patch(world, frozen, shot, metric_raw, calibrated, params, protection, renderer)
                rows.append(row)
                if row["accepted"]:
                    protection.append((f"appended/{name}", shot.observation.camera, latest))
                save_rgb(destination / f"{name}.png", latest.rgb)
                np.savez_compressed(destination / f"{name}.npz", depth_raw=raw, depth_calibrated=calibrated,
                                    original_edit=shot.original_edit, edit=shot.edit, support=latest.supported)
                print(mode, name, row["added"], row.get("selected_method", row.get("reason")), flush=True)
            with memory.measure(f"{mode}/assessment"):
                arms[mode] = save_assessment(destination, world, frozen, initial, cameras, anchors,
                                             report["regions"], renderer) | {"shots": rows}
            save_world(destination / "added.npz", world.take(slice(len(frozen), None)), SKY)
    write_report(args.output / "result.json", {"input_report_sha256": digest(report_path),
                 "frozen_world_sha256": fingerprints[1], "frozen_gaussians": len(frozen),
                 "minimum_depth_m": MIN_DEPTH_M, "maximum_depth_m_exclusive": FAR_M,
                 "prior_view_max_new_foreground_fraction": MAX_PRIOR_OCCLUSION,
                 "sources": [{"name": shot.row["name"], "seed": shot.row["selected_seed"],
                              "pose": shot.row["pose"], "camera": shot.row["camera"],
                              "edit_rays": int(shot.original_edit.sum()), "remaining_edit_rays": int(shot.edit.sum())}
                             for shot in shots], "arms": arms, "vram": memory.report()})


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("run", "da3metric", "da3base", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

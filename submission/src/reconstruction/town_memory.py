"""Extend one cafe Gaussian world from newly visible pixels and replay its route."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path
import json

import cv2
import numpy as np

from pose_selection.maps import yaw_difference
from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, pose_record, save_rgb
from .dl3dv_guide_ablation import fit_centers, normalized_reference
from .dl3dv_surface_affine import fit_surfaces
from .geometry import fit_depth, initialize, interior, pixels_at
from .keyframe_mask import Keyframe, MAX_HISTORY, keyframe_edit
from .lora import masked_rgb, release_cuda
from .lora_reconstruction import STRIDE, read_rgb
from .metrics import ALPHA
from .re10k import estimate_one
from .town import load_world, save_depth_mask, save_world, sky_image
from .town_cafe import region_mask
from .town_depth import render_depths
from .town_geometry import SIZE, camera_at


HOLE_COMPONENT_PIXELS = 160
MIN_SHARED = .14
MIN_DEPTH_M = .30
FOREGROUND_TOLERANCE_M = .05
MAX_PRIOR_OCCLUSION = .006
SKY = (176, 190, 203)


@dataclass(frozen=True)
class Projection:
    rgb: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray
    supported: np.ndarray
    keyframe: Keyframe | None = None

    def as_keyframe(self, name, camera):
        if self.keyframe is not None:
            return self.keyframe
        return Keyframe(name, camera, np.where(self.supported, self.depth, np.nan), self.rgb, self.supported)


def composite(rgb, alpha, camera):
    background = sky_image(camera, SKY) / 255.
    return np.rint(255 * (rgb + (1-alpha[..., None]) * background).clip(0, 1)).astype(np.uint8)


def observe(world, camera, renderer):
    try:
        rgb, alpha, _, depths, _ = render_depths(world, camera, renderer, False)
    except ValueError as error:
        if str(error) != "This town camera has no active Gaussians.":
            raise
        alpha = np.zeros((camera.height, camera.width), np.float32)
        rgb = np.zeros((*alpha.shape, 3), np.float32)
        return Projection(composite(rgb, alpha, camera), alpha.copy(), alpha, alpha.astype(bool))
    front = depths["opacity50"]
    support = (alpha >= ALPHA) & np.isfinite(front) & (front > .03)
    return Projection(composite(rgb, alpha, camera), front, alpha, support)


def holes(projection):
    unknown = ~projection.supported
    count, labels, stats, _ = cv2.connectedComponentsWithStats(unknown.astype(np.uint8), connectivity=8)
    enabled = np.zeros(count, bool)
    enabled[1:] = stats[1:, cv2.CC_STAT_AREA] >= HOLE_COMPONENT_PIXELS
    return enabled[labels]


def guide_image(projection, edit):
    keep = projection.supported & ~edit
    if not keep.any():
        return projection.rgb.copy()
    _, labels = cv2.distanceTransformWithLabels((~keep).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((int(labels.max())+1, 3), np.uint8)
    palette[labels[keep]] = projection.rgb[keep]
    extended = cv2.GaussianBlur(palette[labels], (19, 19), 0)
    return np.where(edit[..., None], extended, projection.rgb)


def depth_layer(depth):
    return np.where(np.isfinite(depth) & (depth > MIN_DEPTH_M) & (depth < 20.), depth, np.nan)


def candidate_visibility(layer, target, edit, prior):
    uv, z = target.project(layer.means)
    pixels, visible = pixels_at(uv, target)
    u, v = pixels.T
    stays_in_edit = visible & (z > MIN_DEPTH_M) & edit[v, u]
    blocked = np.zeros(len(layer), bool)
    for _, camera, original in prior:
        coords, distance = camera.project(layer.means)
        xy, inside = pixels_at(coords, camera)
        x, y = xy.T
        ref = original.depth[y, x]
        protected = inside & (distance > .03) & original.supported[y, x]
        blocked |= protected & (distance <= ref + np.maximum(FOREGROUND_TOLERANCE_M, .025 * ref))
    return stays_in_edit, blocked


def protect_candidates(layer, target, edit, prior):
    stays_in_edit, blocked = candidate_visibility(layer, target, edit, prior)
    keep = stays_in_edit & ~blocked
    return layer.take(keep), {"candidates": len(layer), "added": int(keep.sum()),
                             "left_edit": int((~stays_in_edit).sum()),
                             "protected_front_or_duplicate": int((stays_in_edit & blocked).sum())}


def footprint_inside_edit(layer, camera, edit):
    """Require the projected three-sigma support to fit inside the editable region."""
    xy, z = camera.project(layer.means)
    pixels, inside = pixels_at(xy, camera)
    safe_z = np.maximum(z, MIN_DEPTH_M)
    jac = np.zeros((len(layer), 2, 3), np.float32)
    jac[:, 0, 0], jac[:, 1, 1] = camera.intrinsic[0, 0]/safe_z, camera.intrinsic[1, 1]/safe_z
    jac[:, :, 2] = -(xy - camera.intrinsic[:2, 2]) / safe_z[:, None]
    jac = jac @ camera.world_to_camera[:, :3]
    projected = jac @ layer.covars @ jac.swapaxes(1, 2)
    # gsplat adds 0.3 px² on the diagonal during rasterization.
    radius = 3 * np.sqrt(np.maximum(0., np.linalg.eigvalsh(projected)[:, -1]) + .3)
    distance = cv2.distanceTransform(edit.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    x, y = pixels.T
    return inside & (z > MIN_DEPTH_M) & (distance[y, x] > radius + 1.)


def preserved_metrics(before, after, eligible):
    reference = eligible & before.supported
    both = reference & after.supported
    denom = int(reference.sum())
    shift = after.depth[both] - before.depth[both]
    foreground = shift < -np.maximum(FOREGROUND_TOLERANCE_M, .025 * before.depth[both])
    return {"original_rays": denom, "supported_after": int(both.sum()),
            "new_foreground_rays": int(foreground.sum()), "new_foreground_fraction": float(foreground.sum()/max(1,denom)),
            "median_abs_depth_m": float(np.median(abs(shift))) if len(shift) else None,
            "p90_abs_depth_m": float(np.percentile(abs(shift), 90)) if len(shift) else None,
            "rgb": masked_rgb(after.rgb, before.rgb, both)}


def seed_score(depth, target, kept):
    y, x = np.indices(kept.shape)
    check = kept & (((x//12 + 2*(y//12)) % 5) == 0)
    good = check & np.isfinite(depth) & (depth > MIN_DEPTH_M)
    error = np.ones(kept.shape, dtype=np.float32)
    error[good] = np.minimum(abs(depth[good] - target[good]) / (.25 * target[good]), 1.)
    return float(error[check].mean()) if check.any() else None


def complete_view(world, target, prior, sdxl, da3, seeds, plan, output, renderer, memory, *,
                  placement_rgb=None, calibrate_depth=None, adapter=None, surface_keyframe=False, max_depth_m=20.,
                  mask_checkpoint=None, control_checkpoint=None, geometry_mask=False):

    name = output.name
    with memory.measure(name + "/base_render"):
        before = observe(world, target, renderer)
    if geometry_mask and mask_checkpoint is not None:
        raise ValueError("Select either the geometry mask or a CNN checkpoint")
    locked = before
    if mask_checkpoint is not None:
        from .visibility_cnn import load_model, predict
        with memory.measure(name + "/visibility_cnn"):
            edit = predict(before, load_model(mask_checkpoint))
        mask_info = {"mode": "visibility_cnn"}
    elif geometry_mask:
        edit = holes(before)
        mask_info = {"mode": "geometry"}
    else:
        with memory.measure(name + "/keyframe_mask"):
            history = [p.as_keyframe(label, cam) for label, cam, p in prior[-MAX_HISTORY:]]
            edit, rgb, recovered, mask_info = keyframe_edit(target, before, holes(before), history)
            locked = replace(before, rgb=rgb, supported=before.supported | recovered)
        save_rgb(output / "reprojected.png", locked.rgb)
    overlap = float(before.supported.mean())
    save_rgb(output / "before.png", before.rgb)
    save_depth_mask(output / "edit.png", edit)
    report = {"name": name, "camera": pose_record(target), "old_screen_coverage": overlap,
              "edit_rays": int(edit.sum()), "edit_mask": mask_info, "candidates": [], "accepted": False}
    if mask_checkpoint is not None:
        report["mask_checkpoint_sha256"] = digest(mask_checkpoint)
    if overlap < MIN_SHARED or not edit.any():
        report["reason"] = "insufficient_overlap" if overlap < MIN_SHARED else "no_large_new_region"
        return world, before, report

    reference = np.where(before.supported, before.depth, 0.)
    guidance = guide_image(locked, edit)
    if placement_rgb is not None:
        guidance[edit] = cv2.addWeighted(guidance[edit], .56, placement_rgb[edit], .44, 0.)
    save_rgb(output / "guide.png", guidance)
    generated = []
    control = {}
    if control_checkpoint is not None:
        from .structural_control import condition
        control = dict(control_checkpoint=control_checkpoint, control_image=condition(before))
    for seed in seeds:
        raw, gen = generate(sdxl, guidance, edit, seed, memory, f"{name}/{seed}", prompt=plan["extension_prompt"],
                            negative=plan["negative_prompt"], size=tuple(plan["generation_size_px"]), strength=.72,
                            frozen_offload_mib=plan["frozen_offload_mib"], adapter=adapter, **control)
        raw_file = output / f"sdxl-{seed}.png"
        save_rgb(raw_file, raw)
        image = cv2.resize(raw, SIZE, interpolation=cv2.INTER_AREA)
        image[~edit] = locked.rgb[~edit]
        save_rgb(output / f"used-{seed}.png", image)
        row = {"seed": seed, "sdxl": gen, "sdxl_rgb_sha256": digest(raw_file),
               "locked_rgb_sha256": digest(output / f"used-{seed}.png")}
        report["candidates"].append(row)
        generated.append((image, row))

    from depth_anything_3.api import DepthAnything3

    candidates = []
    with memory.measure(name + "/depth_model"):
        model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
    for image, row in generated:
        with memory.measure(f"{name}/{row['seed']}/depth"):
            if surface_keyframe:
                raw, aux = estimate_one(model, image, target, with_aux=True)
                if "sky" in aux:
                    raw = np.where(aux["sky"] > .5, np.nan, raw)
            else:
                raw, aux = estimate_one(model, image, target), {}
        kept = before.supported & ~edit & interior(reference) & interior(raw)
        try:
            if calibrate_depth is None:
                depth, calibration = fit_depth(raw, reference, kept)
            else:
                depth, calibration = calibrate_depth(target, raw, reference, kept)
        except ValueError as error:
            row["depth_error"] = str(error)
            continue
        score = seed_score(depth, reference, kept)
        row.update(depth_calibration=calibration, input_only_depth_error=score)
        clipped = np.where(np.isfinite(depth) & (depth > MIN_DEPTH_M) & (depth < max_depth_m), depth, np.nan)
        start = STRIDE // 2
        usable = edit & np.isfinite(clipped)
        if score is not None and usable[start::STRIDE, start::STRIDE].any():
            candidates.append((score, row["seed"], image, clipped, row, aux))
    del model
    release_cuda()

    for _, seed, image, depth, row, aux in sorted(candidates, key=lambda entry: entry[:2]):
        with memory.measure(f"{name}/{seed}/fusion"):
            full = initialize(target, image, depth, STRIDE, 2, max_depth_m=max_depth_m)
            edited = initialize(target, image, np.where(edit, depth, np.nan), STRIDE, 2, max_depth_m=max_depth_m)
            # Existing centers and colors are fixed. Align only this incoming layer.
            _, global_fit = fit_centers(world, full, edited, target, reference, edit, renderer)
            root, norm_cam, unit = normalized_reference(world, target, reference)
            _, last_cam, last = prior[-1]
            reliable = last.supported & interior(np.where(last.supported, last.depth, 0.))
            globally_aligned, local, local_fit, _, _ = fit_surfaces(
                root, norm_cam, unit, full, edited, global_fit, target, last_cam, last.depth,
                reliable, reference, edit, renderer,
            )
            row.update(global_affine=global_fit, surface_affine=local_fit, proposals=[])
            options = [("surface_affine", local)] if local_fit["groups_adopted"] else []
            if global_fit["accepted"]:
                options.append(("global_affine", globally_aligned))
            options.append(("depth_only", edited))
            for method, layer in options:
                incoming, additions = protect_candidates(layer, target, edit, [*prior, (name, target, before)])
                if surface_keyframe and len(incoming):
                    inside = footprint_inside_edit(incoming, target, edit)
                    incoming = incoming.take(inside)
                    additions.update(footprints_crossing_boundary=int((~inside).sum()), added=len(incoming))
                proposal = {"method": method, **additions}
                row["proposals"].append(proposal)
                if not len(incoming):
                    continue
                expanded = world.append(incoming)
                result = observe(expanded, target, renderer)
                new_support = result.supported if mask_checkpoint is not None else ~before.supported & result.supported
                filled = int((edit & new_support).sum())
                checks = {label: preserved_metrics(old, observe(expanded, camera, renderer), old.supported)
                          for label, camera, old in prior}
                checks[name] = preserved_metrics(before, result, before.supported)
                proposal.update(filled_edit_rays=filled, protection=checks)
                if filled and all(check["new_foreground_fraction"] <= MAX_PRIOR_OCCLUSION for check in checks.values()):
                    if surface_keyframe:
                        np.savez_compressed(output / "keyframe.npz", aligned_depth_m=depth, edit=edit, **aux,
                                            valid=np.isfinite(depth), K=target.intrinsic, world_to_camera_m=target.world_to_camera)
                        report["keyframe_sha256"] = digest(output / "keyframe.npz")
                    report.update(accepted=True, selected_seed=seed, selected_method=method, added=len(incoming),
                                  new_screen_coverage=float(result.supported.mean()), filled_edit_rays=filled,
                                  filled_edit_fraction=float(filled / edit.sum()))
                    return expanded, result, report
    report["reason"] = "candidates_failed_overlap_or_fusion"
    return world, before, report


def interpolate(a, b, fraction):
    x, z = (1 - fraction) * np.asarray(a[:2]) + fraction * np.asarray(b[:2])
    return float(x), float(z), float(a[2] + fraction * yaw_difference(b[2], a[2]))


def protected_regions(initial, final, camera, before, after, regions):
    index, inside = pixels_at(camera.project(initial.means)[0], camera)
    x, y = index.T
    metrics = {}
    for name, boxes in regions.items():
        region = region_mask(before.supported.shape, boxes)
        points = inside & region[y, x]
        retained = final.means[:len(initial)][points] - initial.means[points]
        shifted, _ = pixels_at(camera.project(final.means[:len(initial)][points])[0], camera)
        edges = [cv2.Canny(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), 60, 120) > 0 for frame in (before, after)]
        flat = [edge & region & before.supported for edge in edges]
        count = cv2.countNonZero(flat[0].astype(np.uint8))
        distances = cv2.distanceTransform((~flat[1]).astype(np.uint8), cv2.DIST_L2, 5)
        metrics[name] = preserved_metrics(before, after, region) | {
            "initial_centers": int(points.sum()), "max_center_movement_m": float(np.linalg.norm(retained, axis=1).max(initial=0.)),
            "max_center_pixel_movement": float(np.linalg.norm(shifted - index[points], axis=1).max(initial=0.)),
            "initial_edges": count, "edges_within_2px": float((distances[flat[0]] <= 2).mean()) if count else None,
        }
    return metrics


def save_check(folder, reference, test, new):
    folder.mkdir(parents=True, exist_ok=True)
    save_rgb(folder / "before.png", reference.rgb)
    save_rgb(folder / "after.png", test.rgb)
    save_depth_mask(folder / "unobserved-before.png", new)
    save_depth_mask(folder / "newly-supported.png", new & test.supported)
    np.savez_compressed(folder / "comparison.npz", before_depth=reference.depth, after_depth=test.depth,
                        before_alpha=reference.alpha, after_alpha=test.alpha, new=new)


def render_route(path, snapshots, renderer, output, fps):
    output.mkdir()
    sequence = [(0, (path[0], 0))]
    for j, (a, b) in enumerate(zip(path[:-1], path[1:], strict=True)):
        count = max(12, int(round(fps * np.linalg.norm(np.asarray(a[:2]) - b[:2]) / 1.1)))
        for s in range(1, count+1):
            sequence.append((j, (interpolate(a, b, s/count), 0)))
        sequence.extend([(j+1, (b, 1))] * 4)
    edge_count = len(sequence)
    for a, b in zip(path[:0:-1], path[-2::-1], strict=True):
        count = max(12, int(round(fps * np.linalg.norm(np.asarray(a[:2]) - b[:2]) / 1.1)))
        for s in range(1, count+1):
            sequence.append((len(snapshots)-1, (interpolate(a, b, s/count), 2)))
    rows = []
    for i, (state, (pose, phase)) in enumerate(sequence):
        camera = camera_at(*pose)
        view, alpha, _ = renderer.rasterize(snapshots[state], camera)
        save_rgb(output / f"{i:04d}.png", composite(view[..., :3], alpha, camera))
        rows.append({"frame": i, "pose": pose, "snapshot": state, "phase": phase})
    return {"fps": fps, "frames": rows, "outbound_frames": edge_count,
            "start": sequence[0][1][0], "return": sequence[-1][1][0]}


def restore_checkpoint(folder, plan_hash, regions_hash, anchors):
    """Recover a frozen route prefix; every earlier world is an array prefix."""
    report_path = folder / "roundtrip.json"
    report = json.loads(report_path.read_text())
    paths = folder / "world-initial.npz", folder / "world.npz"
    keys = "initial_world_sha256", "world_sha256"
    expected_steps = [(row[0], row[1:]) for row in anchors[1:]]
    rows = report["steps"][:len(expected_steps)]
    if (report["status"] != "completed" or report["plan_sha256"] != plan_hash
            or report["regions_sha256"] != regions_hash
            or [(row["name"], row["pose"]) for row in rows] != expected_steps
            or any(digest(path) != report[key] for path, key in zip(paths, keys, strict=True))):
        raise ValueError("The checkpoint does not match the fixed route prefix and initial image.")
    initial, _ = load_world(paths[0])
    final, _ = load_world(paths[1])
    snapshots = [initial] + [final.take(slice(0, row["world_gaussians"])) for row in rows]
    provenance = {"report_sha256": digest(report_path), "world_sha256": report["world_sha256"],
                  "retained_steps": len(rows), "vram_peak_bytes": report["vram"]["device_used_peak_bytes"]}
    return snapshots, rows, provenance


def run(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    plan = json.loads(args.plan.read_text())
    marker_regions = json.loads(args.regions.read_text())
    anchor = json.loads((args.anchor / "anchor.json").read_text())
    image_path = args.anchor / "sdxl.png"
    original_anchors = plan["anchors"]
    heldout_path = [tuple(row[1:]) for row in original_anchors]
    inspection = [(f"E{i}", interpolate(a, b, .5))
                  for i, (a, b) in enumerate(zip(heldout_path[:-1], heldout_path[1:], strict=True), start=1)]
    plan_hash, regions_hash = digest(args.plan), digest(args.regions)
    start_camera = camera_at(*heldout_path[0])
    if (tuple(anchor["pose"]) != heldout_path[0] or anchor["plan_sha256"] != plan_hash
            or anchor["rgb_sha256"] != digest(image_path) or marker_regions["anchor_sha256"] != anchor["rgb_sha256"]
            or tuple(marker_regions["size_px"]) != SIZE):
        raise ValueError("Use the verified anchor reference and the annotated initial landmarks.")
    anchors, seeds = original_anchors, plan["generation_seeds"]
    snapshots, rows, checkpoint = [], [], None
    if args.bridge:
        bridge = json.loads(args.bridge.read_text())
        index = [row[0] for row in original_anchors].index(bridge["insert_before"])
        if index == 0:
            raise ValueError("The initial camera must precede inserted shots.")
        prefix = original_anchors[:index] + bridge.get("reuse_anchors", [])
        snapshots, rows, checkpoint = restore_checkpoint(args.resume, plan_hash, regions_hash, prefix)
        anchors = prefix + bridge["anchors"] + original_anchors[index:]
        seeds = bridge["generation_seeds"] + seeds[index-1:]
        inspection.extend((name, tuple(pose)) for name, *pose in bridge.get("additional_inspection", []))
        checkpoint["bridge_sha256"] = digest(args.bridge)
    path = [tuple(row[1:]) for row in anchors]
    names = [row[0] for row in anchors]
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    with MemoryBudget(BUDGET) as memory:
        initial_key = None
        if not snapshots:
            with memory.measure("initial_depth_and_world"):
                model = DepthAnything3.from_pretrained(args.da3).eval().to("cuda")
                rgb = cv2.resize(read_rgb(image_path), SIZE, interpolation=cv2.INTER_AREA)
                depth = depth_layer(estimate_one(model, rgb, start_camera))
                snapshots = [initialize(start_camera, rgb, depth, STRIDE, 1)]
                initial_key = Keyframe(names[0], start_camera, depth, rgb)
                del model
                release_cuda()
        elif (args.resume / "initial-keyframe.npz").exists():
            with np.load(args.resume / "initial-keyframe.npz") as stored:
                initial_key = Keyframe(names[0], start_camera, stored["depth"], stored["rgb"])
        if initial_key is not None:
            np.savez_compressed(args.output / "initial-keyframe.npz", depth=initial_key.depth, rgb=initial_key.rgb)
        initial, world = snapshots[0], snapshots[-1]
        with memory.measure("restored_projections"):
            first = replace(observe(initial, start_camera, renderer), keyframe=initial_key)
            prior = [(names[0], start_camera, first)]
            for row, snapshot in zip(rows, snapshots[1:], strict=True):
                if row["accepted"]:
                    camera = camera_at(*row["pose"])
                    prior.append((row["name"], camera, observe(snapshot, camera, renderer)))
        save_world(args.output / "world-initial.npz", initial, SKY)
        save_rgb(args.output / "initial-render.png", first.rgb)
        start_index = len(snapshots)
        for name, pose, shot_seeds in zip(names[start_index:], path[start_index:], seeds, strict=True):
            folder = args.output / name
            folder.mkdir()
            camera = camera_at(*pose)
            earlier = world
            world, final, row = complete_view(earlier, camera, prior, args.sdxl, args.da3, shot_seeds, plan,
                                              folder, renderer, memory, geometry_mask=args.geometry_mask)
            if any(not np.array_equal(getattr(earlier, k), getattr(world, k)[:len(earlier)]) for k in vars(earlier)):
                raise RuntimeError("Previously stored Gaussians were changed.")
            snapshots.append(world)
            if row["accepted"]:
                prior.append((name, camera, final))
            save_rgb(folder / "after.png", final.rgb)
            rows.append(row | {"pose": pose, "world_gaussians": len(world)})
            write_report(folder / "result.json", rows[-1])
            print(name, row["accepted"], row.get("filled_edit_fraction"), row.get("reason"), flush=True)

        save_world(args.output / "world.npz", world, SKY)
        with memory.measure("return_view"):
            returned = observe(world, start_camera, renderer)
        landmarks = protected_regions(initial, world, start_camera, first, returned, marker_regions["regions"])
        save_check(args.output / "return", first, returned, ~first.supported)
        heldout = []
        for name, pose in inspection:
            camera = camera_at(*pose)
            with memory.measure(name + "/heldout"):
                before = observe(initial, camera, renderer)
                after = observe(world, camera, renderer)
            new = holes(before)
            save_check(args.output / name, before, after, new)
            heldout.append({"id": name, "pose": pose, "camera": pose_record(camera), "originally_unobserved": int(new.sum()),
                            "newly_supported": int((new & after.supported).sum()),
                            "after_coverage": float(after.supported.mean()), "before_coverage": float(before.supported.mean()),
                            "old_surface": preserved_metrics(before, after, before.supported)})

        with memory.measure("roundtrip"):
            video = render_route(path, snapshots, renderer, args.output / "roundtrip", plan["fps"])
    write_report(args.output / "roundtrip.json", {
        "status": "completed", "anchor": anchor, "plan_sha256": plan_hash, "regions_sha256": regions_hash,
        "initial_gaussians": len(initial), "final_gaussians": len(world), "world_sha256": digest(args.output / "world.npz"),
        "initial_world_sha256": digest(args.output / "world-initial.npz"), "gsplat": renderer.version,
        "checkpoint": checkpoint,
        "anchor_camera": pose_record(start_camera), "roundtrip": video, "landmarks": landmarks, "steps": rows, "heldout": heldout,
        "regions": marker_regions["regions"], "return_surface": preserved_metrics(first, returned, first.supported),
        "guards": {"minimum_overlap": MIN_SHARED, "minimum_hole_component_px": HOLE_COMPONENT_PIXELS,
                   "minimum_added_depth_m": MIN_DEPTH_M, "max_new_foreground_fraction": MAX_PRIOR_OCCLUSION},
        "vram": memory.report(),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("plan", "anchor", "regions", "sdxl", "da3", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--geometry-mask", action="store_true")
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if bool(args.bridge) != bool(args.resume):
        parser.error("--bridge and --resume must be provided together")
    run(args)


if __name__ == "__main__":
    main()

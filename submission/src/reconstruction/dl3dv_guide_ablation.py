"""Compare A/C inpainting guides and fit depth-supervised Gaussian transforms."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv
from pose_validation.geometry import LONG_EDGE
from .bundle import digest
from .completion import BUDGET, CFG, STEPS, STRENGTH, save_rgb
from .dl3dv_lightglue import LightGlueVerifier, load_matcher
from .dl3dv_posed_depth import observation, structure_score
from .geometry import fit_depth, initialize, interior
from .lora import (
    ADAPTER_FILE, NEGATIVE, load_inputs, masked_depth, masked_rgb, pair_directory,
    pairs_from, run_inpaint, verify_pair,
)
from .lora_dl3dv import SIZE, sparse_target
from .lora_reconstruction import STRIDE, append_layer, raster, read_rgb, stored_camera, summarize
from .re10k import CapturedPose, estimate_one


ARMS = ("old_adapter_old_guide", "old_adapter_ac_guide", "ac_adapter_ac_guide")
POINT_DEPTH_WEIGHT = .25


def read_json(path):
    return json.loads(path.read_text())


def check_guides(original, posed):
    frozen, size = pairs_from(original)
    changed, posed_size = pairs_from(posed)
    if size != SIZE or size != posed_size:
        raise ValueError("Use the original SDXL image size.")
    for a, b in zip(frozen, changed, strict=True):
        for key in a:
            if key not in ("keep_fraction", "hashes") and a[key] != b[key]:
                raise ValueError(f"Non-guide pair data changed: {a['id']} {key}")
        for key in a["hashes"]:
            if key not in ("guide.png", "edit.png") and a["hashes"][key] != b["hashes"][key]:
                raise ValueError(f"Frozen image or depth source changed: {a['id']} {key}")
    return [row for row in changed if row["split"] == "test"]


def check_training(original, guides, old, new):
    before = read_json(old / "training.json")
    after = read_json(new / "training.json")
    for report, pairs in ((before, original), (after, guides)):
        if report["status"] != "completed" or report["settings"]["manifest_sha256"] != digest(pairs / "pairs.json"):
            raise ValueError("The final adapters must match their prepared data.")
    settings = before["settings"]
    if (settings["target_profile"], settings["rank"], settings["steps"]) != ("qkv-ffn", 8, 300):
        raise ValueError("Expected the same rank-8 Q/K/V and FFN training protocol.")
    if any(settings[k] != after["settings"][k] for k in settings if k != "manifest_sha256"):
        raise ValueError("A training setting other than the guides changed.")
    if [u["pair"] for u in before["updates"]] != [u["pair"] for u in after["updates"]]:
        raise ValueError("The 300 training samples were visited in a different order.")
    if before["adapted_layers"] != after["adapted_layers"] or before["frozen_offload"] != after["frozen_offload"]:
        raise ValueError("The adapter coverage or host offload changed.")
    for report, path in ((before, old), (after, new)):
        if digest(path / "final-adapter" / ADAPTER_FILE) != report["final_adapter_sha256"]:
            raise ValueError("The final adapter does not match its training record.")
    return before["final_adapter_sha256"], after["final_adapter_sha256"]


def generate(args):
    from .cuda import MemoryBudget

    cv2.setNumThreads(1)
    rows = check_guides(args.original, args.guides)
    old_train = args.prior / "warmup"
    hashes = check_training(args.original, args.guides, old_train, args.training)
    old_eval_path = args.prior / "evaluation" / "evaluation.json"
    old = read_json(old_eval_path)
    if (old["status"] != "completed" or old["adapter_sha256"] != hashes[0]
            or old["manifest_sha256"] != digest(args.original / "pairs.json")
            or old["seeds"] != [378041, 378042]
            or (old["strength"], old["cfg"], old["steps"], old["negative_prompt"]) != (STRENGTH, CFG, STEPS, NEGATIVE)):
        raise ValueError("The previous guide and adapter evaluation is not the fixed baseline.")
    seeds = old["seeds"]
    args.output.mkdir(parents=True, exist_ok=False)
    scores = []
    offload = old["frozen_offload_mib"]
    with MemoryBudget(BUDGET) as memory:
        for arm, checkpoint in zip(ARMS[1:], (old_train, args.training), strict=True):
            scores.extend(run_inpaint(args.guides, rows, args.output, args.sdxl, checkpoint / "final-adapter",
                                     arm, seeds, SIZE, memory, frozen_offload_mib=offload))
    baseline = {(r["id"], r["seed"]): r for r in old["evaluations"] if r["arm"] == "warmup"}
    keys = ("unet_calls", "first_timestep", "scheduler")
    for item in scores:
        match = baseline[item["id"], item["seed"]]
        if any(item[k] != match[k] for k in keys):
            raise ValueError("The denoising schedule differs from the original settings.")
    write_report(args.output / "generated.json", {
        "status": "completed", "original_manifest_sha256": digest(args.original / "pairs.json"),
        "posed_manifest_sha256": digest(args.guides / "pairs.json"), "prior_evaluation_sha256": digest(old_eval_path),
        "adapter_sha256": dict(zip(ARMS[1:], hashes, strict=True)), "size_px": SIZE, "seeds": seeds,
        "evaluations": scores, "vram": memory.report(),
    })


def normalized_reference(anchor, target, reference_depth):
    unit = float(np.median(reference_depth[reference_depth > .03]) / 3.)
    scale = np.eye(3, dtype=np.float32) / unit
    zero = np.zeros(3, dtype=np.float32)
    w2c = target.world_to_camera.copy()
    w2c[:, 3] /= unit
    camera = replace(target, pose=CapturedPose(target.pose.center * CELL_METERS / unit), world_to_camera=w2c)
    return anchor.transform(scale, zero, zero), camera, unit


def rescale_fit(report, unit):
    report["sfm_units_per_normalized_unit"] = unit
    report["translation_sfm"] = (np.asarray(report["translation_m"]) * unit).tolist()
    if "candidate_translation_m" in report:
        report["candidate_translation_sfm"] = (np.asarray(report["candidate_translation_m"]) * unit).tolist()
        report["pivot_sfm"] = (np.asarray(report["pivot_m"]) * unit).tolist()


def apply_stored_transform(layer, report):
    if not report["accepted"]:
        return layer
    return layer.transform(np.asarray(report["matrix"], dtype=np.float32),
                           np.asarray(report["translation_sfm"], dtype=np.float32),
                           np.asarray(report["pivot_sfm"], dtype=np.float32))


def fit_centers(anchor, candidate, edit_layer, target, reference_depth, edit, renderer):
    from .cuda import fit_affine

    ref, camera, unit = normalized_reference(anchor, target, reference_depth)
    zero = np.zeros(3, dtype=np.float32)
    layer = candidate.transform(np.eye(3, dtype=np.float32) / unit, zero, zero)
    shared = ~edit & interior(reference_depth)
    _, report = fit_affine(ref, layer, camera, renderer, fit_mask=shared, point_depth_weight=POINT_DEPTH_WEIGHT)
    rescale_fit(report, unit)
    if not report["accepted"]:
        return edit_layer, report | {"median_center_displacement_sfm": 0.}
    updated = apply_stored_transform(edit_layer, report)
    displacement = np.linalg.norm(updated.means - edit_layer.means, axis=1)
    return updated, report | {
        "median_center_displacement_sfm": float(np.median(displacement)),
        "p90_center_displacement_sfm": float(np.percentile(displacement, 90)),
        "singular_values": np.linalg.svd(np.asarray(report["matrix"], dtype=np.float32), compute_uv=False).tolist(),
    }


def measured_frame(frame, photo, truth, novel, common, regions):
    rgb, _, depth, valid = frame
    return summarize(frame, photo, truth, novel, common) | {
        "existing_rgb_mae_common": masked_rgb(rgb, photo, ~novel & common),
        "existing_sparse_depth_common": masked_depth(depth, truth, ~novel & common, relative=True),
        "structures": {key: structure_score(frame, photo, truth, common, box) for key, box in regions.items()},
    }


def frozen_inputs(args):
    generated_path = args.generated / "generated.json"
    generated = read_json(generated_path)
    old_root = args.prior / "evaluation"
    old_path = old_root / "evaluation.json"
    old = read_json(old_path)
    positions_path = args.prior / "reconstruction" / "reconstruction.json"
    positions = read_json(positions_path)
    manifest_sha = digest(args.original / "pairs.json")
    if (generated["status"] != "completed" or generated["original_manifest_sha256"] != manifest_sha
            or positions["pairs_manifest_sha256"] != manifest_sha
            or generated["prior_evaluation_sha256"] != digest(old_path)
            or generated["seeds"] != old["seeds"]):
        raise ValueError("All reconstructions must use the same frozen poses and seed pairs.")
    test = [row for row in pairs_from(args.original)[0] if row["split"] == "test"]
    source = {(x["id"], x["seed"], x["arm"]): (args.generated, x) for x in generated["evaluations"]}
    source.update({(x["id"], x["seed"], ARMS[0]): (old_root, x) for x in old["evaluations"] if x["arm"] == "warmup"})
    fixed = {x["id"]: x for x in positions["frames"]}
    return generated, test, source, fixed, generated_path, positions_path, manifest_sha


def reconstruct(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    generated, test, source, fixed, generated_path, positions_path, manifest_sha = frozen_inputs(args)
    roi = read_json(args.rois)["frames"]
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    reports = []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("models"):
            model = DepthAnything3.from_pretrained(args.metric).eval().to("cuda")
            matcher = load_matcher(args.implementation, args.weights)
        for pair in test:
            known = fixed[pair["id"]]
            scene = open_dl3dv(args.scenes / pair["scene"])
            a, b, c = pair["indices"]
            if [scene.frames[i].name for i in (a, b, c)] != known["input_frames"]:
                raise ValueError("The input poses changed.")
            name = known["reconstruction_pose"]
            e = next(i for i, frame in enumerate(scene.frames) if frame.name == name)
            if e in {a, b, c}:
                raise ValueError("The evaluation camera cannot be an input.")
            folder = pair_directory(args.original, pair)
            verify_pair(folder, pair, ("edit.png", "geometry.npz", "target.png"))
            _, edit = load_inputs(folder)
            with np.load(folder / "geometry.npz", allow_pickle=False) as data:
                reference = data["reference_depth"].copy()
            target = stored_camera(pair)
            with memory.measure("reference/" + pair["id"]):
                exam = observation(scene, e, SIZE[0])
                np.testing.assert_allclose(exam.camera.world_to_camera, known["heldout_extrinsic"])
                np.testing.assert_allclose(exam.camera.intrinsic, known["heldout_intrinsic"])
                truth, neighbors = sparse_target(LightGlueVerifier(scene, matcher), e, {a, b, c})
                first = observation(scene, a, LONG_EDGE)
                raw = estimate_one(model, first.rgb, first.camera)
                fit = pair["calibration"]
                depth = np.where(first.valid, raw * fit["scale"] + fit["shift_sfm"], np.nan)
                anchor = initialize(first.camera, first.rgb, depth, STRIDE, 1)
                reliable = interior(depth)
                novel = ~raster(anchor, exam.camera, renderer)[3]
            if (neighbors != known["sparse_neighbors"] or (truth > 0).sum() != known["sparse_points"]
                    or (novel & (truth > 0)).sum() != known["new_sparse_points"]):
                raise ValueError("The frozen E depth and new-area samples must match the previous evaluation.")
            regions = roi[f"{pair['condition']}/{name}"]
            dest = args.output / pair["id"]
            dest.mkdir(parents=True)
            save_rgb(dest / "observed-reference.png", exam.rgb)
            true_b = read_rgb(folder / "target.png")
            arrays = {"truth": truth, "novel": novel}
            row = {k: known[k] for k in ("id", "condition", "reconstruction_pose", "input_frames",
                                          "sparse_points", "new_sparse_points", "sparse_neighbors")}
            row.update(regions=regions, trials=[])
            for seed in generated["seeds"]:
                images, fits, layers, before_scores = {}, {}, {}, {}
                for arm in ARMS:
                    root, sample = source[pair["id"], seed, arm]
                    path = root / sample["file"]
                    if digest(path) != sample["sha256"]:
                        raise ValueError(f"Generated reference changed: {path}")
                    rgb = read_rgb(path)
                    with memory.measure(f"{pair['id']}/{seed}/{arm}"):
                        db, calibration = fit_depth(estimate_one(model, rgb, target), reference, ~edit)
                        layer = initialize(target, rgb, np.where(edit, db, np.nan), STRIDE, 2)
                        full = initialize(target, rgb, db, STRIDE, 2)
                        aligned, affine = fit_centers(anchor, full, layer, target, reference, edit, renderer)
                        fits[arm] = {"depth_calibration": calibration, "affine_fit": affine,
                                     "generated_sha256": sample["sha256"]}
                        before_scores[arm] = masked_rgb(rgb, true_b, edit)
                        for variant, points in (("scale_only", layer), ("affine", aligned)):
                            key = (arm, variant)
                            world, layers[key] = append_layer(anchor, first.camera, depth, reliable, points)
                            images[key] = raster(world, exam.camera, renderer)
                common = np.logical_and.reduce([frame[3] for frame in images.values()])
                values = {}
                for arm in ARMS:
                    values[arm] = fits[arm] | {"generated_b_rgb_fixed_edit": before_scores[arm]}
                    before, after = (images[arm, variant][3] for variant in ("scale_only", "affine"))
                    values[arm]["gain_lost_new_pixels"] = [int((novel & after & ~before).sum()),
                                                           int((novel & before & ~after).sum())]
                    for variant in ("scale_only", "affine"):
                        key = (arm, variant)
                        frame = images[key]
                        label = f"{arm}-{variant}-{seed}"
                        save_rgb(dest / (label + ".png"), frame[1])
                        arrays[label + "-depth"], arrays[label + "-valid"] = frame[2:]
                        values[arm][variant] = measured_frame(frame, exam.rgb, truth, novel, common, regions) | layers[key]
                row["trials"].append({"seed": seed, "arms": values})
            np.savez_compressed(dest / "rays.npz", **arrays)
            reports.append(row)
            print(name, "six reconstructions per seed", flush=True)
    write_report(args.output / "reconstruction.json", {
        "status": "completed", "original_manifest_sha256": manifest_sha,
        "generated_sha256": digest(generated_path), "fixed_cameras_sha256": digest(positions_path),
        "rois_sha256": digest(args.rois), "size_px": SIZE, "seeds": generated["seeds"],
        "arms": ARMS, "point_depth_weight": POINT_DEPTH_WEIGHT, "pixel_stride": STRIDE,
        "gsplat": renderer.version, "vram": memory.report(), "frames": reports,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inference = commands.add_parser("generate")
    geometry = commands.add_parser("reconstruct")
    for task in (inference, geometry):
        task.add_argument("original", type=Path)
        task.add_argument("prior", type=Path)
        task.add_argument("--output", required=True, type=Path)
    for flag in ("guides", "training", "sdxl"):
        inference.add_argument("--" + flag, required=True, type=Path)
    for flag in ("scenes", "generated", "rois", "metric", "implementation", "weights"):
        geometry.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        reconstruct(args)


if __name__ == "__main__":
    main()

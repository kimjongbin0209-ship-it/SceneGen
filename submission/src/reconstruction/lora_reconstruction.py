"""Evaluate how inpainted views affect a local reconstruction at a real camera."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_lightglue import LightGlueVerifier, load_matcher
from .dl3dv_pairs import metadata_view, rgb_depth
from .geometry import Camera, fit_depth, initialize, interior, pixels_at
from .lora import load_inputs, masked_depth, masked_rgb, pair_directory, verify_pair
from .lora_dl3dv import SIZE, sparse_target
from .metrics import ALPHA
from .re10k import CapturedPose, estimate_one
from .replica_source import read_photo


STRIDE = 3


def read_rgb(path):
    return cv2.cvtColor(read_photo(path), cv2.COLOR_BGR2RGB)


def stored_camera(row):
    camera = row["target_camera"]
    return Camera(CapturedPose(np.asarray(camera["center_m"])), np.asarray(camera["intrinsic"]),
                  *SIZE, np.asarray(camera["world_to_camera_m"]))


def append_edit(anchor, source_camera, source_depth, reliable, camera, rgb, depth, edit):
    layer = initialize(camera, rgb, np.where(edit, depth, np.nan), STRIDE, 2)
    return append_layer(anchor, source_camera, source_depth, reliable, layer)


def append_layer(anchor, source_camera, source_depth, reliable, layer):
    xy, z = source_camera.project(layer.means)
    pixels, inside = pixels_at(xy, source_camera)
    x, y = pixels.T
    shared = inside & (z > .03) & reliable[y, x]
    prior = source_depth[y, x]
    delta = z - prior
    tolerance = .05 * prior
    front = shared & (delta < -tolerance)
    duplicate = shared & (abs(delta) <= tolerance)
    keep = ~(front | duplicate)
    return anchor.append(layer.take(keep)), {"candidates": len(layer), "added": int(keep.sum()),
                                              "rejected_front": int(front.sum()), "duplicates": int(duplicate.sum())}


def raster(world, camera, renderer):
    from .town_depth import render_depths

    rgb, alpha, _, depths, _ = render_depths(world, camera, renderer, False)
    supported = (alpha >= ALPHA) & (depths["opacity50"] > 0)
    color = np.rint(255 * (rgb / np.maximum(alpha[..., None], .001)).clip(0, 1)).astype(np.uint8)
    display = np.rint(255 * rgb.clip(0, 1)).astype(np.uint8)
    return color, display, depths["opacity50"], supported


def summarize(frame, image, truth, novel, paired):
    rgb, _, depth, valid = frame
    return {
        "screen_coverage": float(valid.mean()),
        "new_screen_coverage": float(valid[novel].mean()) if novel.any() else None,
        "rgb_mae_common": masked_rgb(rgb, image, paired),
        "new_rgb_mae_common": masked_rgb(rgb, image, paired & novel),
        "sparse_depth_common": masked_depth(depth, truth, paired, relative=True),
        "new_sparse_depth": masked_depth(np.where(valid, depth, 0.), truth, novel, relative=True),
        "new_sparse_depth_common": masked_depth(depth, truth, paired & novel, relative=True),
    }


def load_evaluation(folder, manifest, arms):
    evaluation = json.loads((folder / "evaluation.json").read_text())
    if evaluation["status"] != "completed" or evaluation["manifest_sha256"] != digest(manifest):
        raise ValueError("The evaluation and frozen input manifest must match.")
    return evaluation, {(row["id"], row["seed"], row["arm"]): row for row in evaluation["evaluations"]
                        if row["arm"] in arms}


def evaluate(scenes, pairs, evaluation, old, da3, implementation, weights, output):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    manifest = pairs / "pairs.json"
    arms = ("no_warmup", "warmup")
    trials, generated = load_evaluation(evaluation, manifest, arms)
    previous, base = load_evaluation(old, manifest, ("base",))
    if trials["seeds"] != previous["seeds"] or tuple(trials["size_px"]) != SIZE:
        raise ValueError("The old and current generated views must share seeds and resolution.")
    test = [r for r in json.loads(manifest.read_text())["pairs"] if r["split"] == "test"]
    if trials["pairs"] != test or previous["pairs"] != test:
        raise ValueError("The saved evaluation cameras changed.")
    output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    rows = []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("models"):
            model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
            matcher = load_matcher(implementation, weights)
        for pair in test:
            key = pair["id"]
            scene = open_dl3dv(scenes / pair["scene"])
            source, target, support = pair["indices"]
            exclusion = {source, target, support}
            extra = next(i for i in (target + 4, target - 4, target + 8, target - 8)
                         if 0 <= i < len(scene.frames) and i not in exclusion)
            dest_frame = scene.frames[extra]
            bgr, k, _ = scene.load_frame(extra, SIZE[0], color=True)
            photo = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            novel_camera = Camera(CapturedPose(dest_frame.center), k, *SIZE, dest_frame.world_to_camera)
            input_dir = pair_directory(pairs, pair)
            verify_pair(input_dir, pair, ("edit.png", "target.png", "geometry.npz"))
            _, edit = load_inputs(input_dir)
            with np.load(input_dir / "geometry.npz", allow_pickle=False) as data:
                reference_depth = data["reference_depth"].copy()
            target_camera = stored_camera(pair)
            dest = output / key
            dest.mkdir(parents=True)
            row = {"id": key, "condition": pair["condition"], "reconstruction_pose": dest_frame.name,
                   "input_frames": [scene.frames[i].name for i in (source, target, support)], "trials": []}
            with memory.measure("recon/" + key):
                truth, neighbors = sparse_target(LightGlueVerifier(scene, matcher), extra, exclusion)
                rgb, source_camera, raw = rgb_depth(scene, metadata_view(scene.frames[source]), source, model)
                calibration = pair["calibration"]
                source_depth = raw * calibration["scale"] + calibration["shift_sfm"]
                anchor = initialize(source_camera, rgb, source_depth, STRIDE, 1)
                reliable = interior(source_depth)
                anchor_image = raster(anchor, novel_camera, renderer)
                novel = ~anchor_image[3]
                capture = read_rgb(input_dir / "target.png")
                capture_depth, _ = fit_depth(estimate_one(model, capture, target_camera), reference_depth, ~edit)
                capture_cloud, capture_counts = append_edit(
                    anchor, source_camera, source_depth, reliable, target_camera, capture, capture_depth, edit,
                )
                captured = raster(capture_cloud, novel_camera, renderer)
                save_rgb(dest / "observed-reference.png", photo)
                save_rgb(dest / "source-only.png", anchor_image[1])
                save_rgb(dest / "capture-completion.png", captured[1])
                row["new_sparse_points"] = int((novel & (truth > 0)).sum())
                row["sparse_points"] = int((truth > 0).sum())
                row["sparse_neighbors"] = neighbors
                row["heldout_center"] = dest_frame.center.tolist()
                row["heldout_intrinsic"] = k.tolist()
                row["heldout_extrinsic"] = dest_frame.world_to_camera.tolist()
                row["captured_target"] = summarize(captured, photo, truth, novel, captured[3]) | capture_counts
                for seed in trials["seeds"]:
                    rendered, additions = {}, {}
                    for label, table, folder in (("base", base, old), *((a, generated, evaluation) for a in arms)):
                        entry = table[key, seed, label]
                        path = folder / entry["file"]
                        if digest(path) != entry["sha256"]:
                            raise ValueError(f"Changed generated reference: {path}")
                        rgb = read_rgb(path)
                        raw = estimate_one(model, rgb, target_camera)
                        calibration = entry["depth_calibration"]
                        depth = raw * calibration["scale"] + calibration["shift_m"]
                        world, additions[label] = append_edit(
                            anchor, source_camera, source_depth, reliable, target_camera, rgb, depth, edit,
                        )
                        rendered[label] = raster(world, novel_camera, renderer)
                        save_rgb(dest / f"{label}-{seed}.png", rendered[label][1])
                    paired = rendered[arms[0]][3] & rendered[arms[1]][3]
                    common_all = paired & rendered["base"][3]
                    row["trials"].append({"seed": seed, **{
                        name: summarize(frame, photo, truth, novel, common_all) | additions[name]
                        for name, frame in rendered.items()
                    }})
            rows.append(row)
            print(f"{dest_frame.name}: sparse points {row['sparse_points']}, new {row['new_sparse_points']}", flush=True)
    write_report(output / "reconstruction.json", {
        "status": "completed", "pairs_manifest_sha256": digest(manifest),
        "evaluation_sha256": digest(evaluation / "evaluation.json"), "previous_evaluation_sha256": digest(old / "evaluation.json"),
        "size_px": SIZE, "pixel_stride": STRIDE, "foreground_veto_relative": .05, "seeds": trials["seeds"],
        "gsplat": renderer.version, "vram": memory.report(), "frames": rows,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("old_evaluation", type=Path)
    for name in ("da3", "implementation", "weights", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.scenes, args.pairs, args.evaluation, args.old_evaluation, args.da3,
             args.implementation, args.weights, args.output)


if __name__ == "__main__":
    main()

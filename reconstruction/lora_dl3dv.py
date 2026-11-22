"""Prepare the fixed outdoor DL3DV split for the SDXL inpainting LoRA."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv, resize_intrinsic
from pose_validation.geometry import LONG_EDGE, project, triangulate
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_lightglue import LightGlueVerifier, load_matcher
from .dl3dv_pairs import (
    MIN_EDIT, MIN_KEEP, REFERENCE_GAPS, SUPPORT_GAPS, calibrate_sparse,
    heldout_inputs, metadata_view, rasterize, rgb_depth, shared_anchors,
)
from .replica_source import read_photo


SIZE = (512, 288)
TARGET_COUNTS = {"train": 24, "dev": 14}
PROMPT = ("Eye-level photograph of an outdoor pedestrian street. Continue the visible "
          "building facades, corner, pavement, materials and lighting into the newly visible area. "
          "Preserve the same buildings and perspective.")


def source_arrays(verifier, index, model, cache):
    if index not in cache:
        cache[index] = rgb_depth(verifier.scene, verifier.view(index), index, model)
    return cache[index]


def select_training(verifier, target, frozen, model, cache):
    for gap in REFERENCE_GAPS:
        source = target - gap
        if source < 0 or source in frozen:
            continue
        supports = sorted({source + sign * gap for sign in (-1, 1) for gap in SUPPORT_GAPS
                           if 0 <= source + sign * gap < target and source + sign * gap not in frozen})
        if not supports:
            continue
        anchors = max((shared_anchors(verifier, source, target, support) for support in supports),
                      key=lambda item: item.rank)
        if not anchors.diagnostics["has_geometric_support"]:
            continue
        rgb, camera, raw = source_arrays(verifier, source, model, cache)
        depth, fit = calibrate_sparse(raw, anchors)
        if depth is None:
            continue
        view = metadata_view(verifier.scene.frames[target])
        guide, keep = rasterize(camera, rgb, depth, view)
        fraction = float(keep.mean())
        if MIN_KEEP <= fraction <= 1 - MIN_EDIT:
            return {
                "indices": [source, target, anchors.support], "reference_gap": gap,
                "geometric_support": anchors.diagnostics, "calibration": fit,
            }, (guide, keep, rgb)
    return None


def sparse_target(verifier, target, acquisition):
    """Triangulate held-out captured pixels against separate evaluation neighbors."""
    view = verifier.view(target)
    estimates = [[] for _ in view.pixels]
    neighbors = []
    for delta in (-16, -8, -4, 4, 8, 16):
        neighbor = target + delta
        if neighbor in acquisition or not 0 <= neighbor < len(verifier.scene.frames):
            continue
        other = verifier.view(neighbor)
        mapping = verifier.pair(target, neighbor)
        matched = np.flatnonzero(mapping >= 0)
        pixels, pairs = view.pixels[matched], other.pixels[mapping[matched]]
        points, eligible, _ = triangulate(view, other, pixels, pairs)
        xy, z = project(view, points)
        uv, w = project(other, points)
        stable = ((z > .03) & (w > .03) & np.isfinite(points).all(axis=1)
                  & (np.linalg.norm(xy - pixels[eligible], axis=1) <= 1.5)
                  & (np.linalg.norm(uv - pairs[eligible], axis=1) <= 1.5))
        for index, depth in zip(matched[eligible][stable], z[stable], strict=True):
            estimates[index].append(float(depth))
        neighbors.append(other.frame.name)
    size = np.asarray(SIZE)
    pixels = np.rint((view.pixels + .5) * (size / view.size) - .5).astype(int)
    depth = np.zeros(SIZE[::-1], np.float32)
    for (x, y), z in zip(pixels, estimates, strict=True):
        if len(z) < 2 or not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]):
            continue
        median = np.median(z)
        if np.ptp(z) <= .08 * median and (depth[y, x] == 0 or median < depth[y, x]):
            depth[y, x] = median
    return depth, neighbors


def save_pair(output, scene, split, scene_id, record, images, *, test_geometry=None):
    source, target, support = record["indices"]
    frames = [scene.frames[index] for index in (source, target, support)]
    a, b, c = (frame.name for frame in frames)
    pair_id = f"{split}/{scene_id}/{a}-{b}"
    folder = output / pair_id
    folder.mkdir(parents=True)
    guide, keep, rgb = images
    guide = cv2.resize(guide, SIZE, interpolation=cv2.INTER_AREA)
    keep = cv2.resize(keep.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST) > 0
    # Coarse color comes from projected observations. Keep the original edit mask.
    guide[~keep] = np.rint(np.median(guide[keep], axis=0)).astype(np.uint8)
    save_rgb(folder / "guide.png", guide)
    save_rgb(folder / "reference.png", cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA))
    if not cv2.imwrite(str(folder / "edit.png"), (~keep).astype(np.uint8) * 255):
        raise OSError(folder / "edit.png")
    # Read the target only after guide and mask have been frozen on disk.
    target_bgr, _, _ = scene.load_frame(target, LONG_EDGE, color=True)
    save_rgb(folder / "target.png", cv2.cvtColor(cv2.resize(target_bgr, SIZE, interpolation=cv2.INTER_AREA),
                                                cv2.COLOR_BGR2RGB))
    view = metadata_view(frames[1])
    files = ["guide.png", "edit.png", "target.png", "reference.png"]
    extra = {}
    if test_geometry:
        reference_depth, verifier = test_geometry
        reference_depth = cv2.resize(reference_depth, SIZE, interpolation=cv2.INTER_NEAREST)
        truth, neighbors = sparse_target(verifier, target, set(record["indices"]))
        np.savez_compressed(folder / "geometry.npz", reference_depth=reference_depth, target_depth=truth)
        files.append("geometry.npz")
        extra = {"target_depth_kind": "triangulated_sparse", "target_depth_neighbors": neighbors,
                 "edited_depth_samples": int(((truth > 0) & ~keep).sum()),
                 "preserved_depth_samples": int(((truth > 0) & keep).sum())}
    return {
        **record, **extra, "id": pair_id, "scene": scene_id, "split": split, "prompt": PROMPT,
        "reference": a, "target": b, "support": c, "keep_fraction": float(keep.mean()),
        "target_camera": {"center_m": frames[1].center.tolist(),
                          "world_to_camera_m": view.extrinsic.tolist(),
                          "intrinsic": resize_intrinsic(view.intrinsic, view.size, SIZE).tolist()},
        "hashes": {name: digest(folder / name) for name in files},
    }


def test_pairs(scene, row, frozen_geometry, projected, model, matcher, output):
    targets = [next(arm for arm in target["arms"] if arm["arm"] == "adaptive") for target in row["targets"]]
    heldout = {item["indices"][1] for item in targets}
    selector = LightGlueVerifier(heldout_inputs(scene, heldout), matcher)
    evaluator = LightGlueVerifier(scene, matcher)
    cache, saved = {}, []
    for item, fixed in zip(targets, frozen_geometry["targets"], strict=True):
        source, target, support = item["indices"]
        if (item["frames"] != [scene.frames[i].name for i in (source, target, support)]
                or item["indices"] != fixed["indices"] or not item["mask_in_range"]):
            raise ValueError("A previous DL3DV test pose or mask changed.")
        rgb, camera, raw = source_arrays(selector, source, model, cache)
        fit = item["calibration"]
        _, recomputed, depth = rasterize(
            camera, rgb, raw * fit["scale"] + fit["shift_sfm"], metadata_view(scene.frames[target]),
            return_depth=True,
        )
        guide = cv2.cvtColor(read_photo(projected / item["projection"]), cv2.COLOR_BGR2RGB)
        keep = cv2.imread(str(projected / item["keep_mask"]), cv2.IMREAD_GRAYSCALE) > 0
        if abs(float(keep.mean()) - item["preserved_fraction"]) > 1e-6:
            raise ValueError("The earlier held-out preservation mask changed.")
        depth[~(keep & recomputed)] = 0
        record = {"indices": item["indices"], "calibration": fit, "lightglue_geometry": fixed["metrics"],
                  "condition": "geometry_pass" if fixed["passes_with_mask"] else "stress",
                  "frozen_projection_sha256": digest(projected / item["projection"]),
                  "frozen_mask_sha256": digest(projected / item["keep_mask"])}
        saved.append(save_pair(output, scene, "test", row["scene"], record, (guide, keep, rgb),
                               test_geometry=(depth, evaluator)))
    return saved


def prepare(root, split_path, projected, lightglue_report, implementation, weights, da3, output):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget

    cv2.setNumThreads(2)
    begin = perf_counter()
    split = json.loads(split_path.read_text())
    frozen_path = projected / "results.json"
    projection = json.loads(frozen_path.read_text())
    classification = json.loads(lightglue_report.read_text())
    by_scene = {item["scene"]: item for item in projection["scenes"]}
    fixed = {item["scene"]: item for item in classification["scenes"]}
    expected = {item["scene"]: item["split"] for item in split["scenes"]}
    if (expected != {key: row["split"] for key, row in by_scene.items()}
            or expected != {key: row["split"] for key, row in fixed.items()}
            or [list(expected.values()).count(role) for role in ("train", "dev", "test")] != [4, 1, 2]):
        raise ValueError("The outdoor split must remain the same four, one and two scenes.")
    if (digest(frozen_path), digest(implementation), digest(weights)) != (
        classification["pose_results_sha256"], classification["model_code_sha256"], classification["weights_sha256"],
    ):
        raise ValueError("The frozen projection and LightGlue artifacts must match the prior comparison.")
    output.mkdir(parents=True, exist_ok=False)
    rows, summary = [], []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("load_models"):
            model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
            matcher = load_matcher(implementation, weights)
        for name, role in expected.items():
            scene = open_dl3dv(root / name)
            with memory.measure(f"pairs_{name[:10]}"):
                if role == "test":
                    accepted = test_pairs(scene, by_scene[name], fixed[name], projected, model, matcher, output)
                    wanted = [row["target"] for row in accepted]
                else:
                    targets = np.linspace(28, len(scene.frames) - 9, TARGET_COUNTS[role]).round().astype(int).tolist()
                    frozen = set(targets)
                    verifier = LightGlueVerifier(heldout_inputs(scene, frozen), matcher)
                    cache, accepted = {}, []
                    wanted = [scene.frames[target].name for target in targets]
                    for target in targets:
                        sample = select_training(verifier, target, frozen, model, cache)
                        if sample:
                            record, images = sample
                            accepted.append(save_pair(output, scene, role, name, record, images))
                    del verifier, cache
                if not accepted:
                    raise ValueError(f"No pairs passed the input-only gates for {role} scene {name}.")
                rows.extend(accepted)
                summary.append({"scene": name, "split": role, "candidates": wanted, "accepted": len(accepted)})
                print(role, name[:10], len(accepted), "/", len(wanted), flush=True)
    write_report(output / "pairs.json", {
        "size_px": SIZE, "pairs": rows, "scenes": summary, "split_sha256": digest(split_path),
        "frozen_pose_sha256": digest(frozen_path), "classification_sha256": digest(lightglue_report),
        "preparation_seconds": perf_counter() - begin, "vram": memory.report(),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("projected", type=Path)
    parser.add_argument("classification", type=Path)
    parser.add_argument("--implementation", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.scenes, args.split, args.projected, args.classification, args.implementation,
            args.weights, args.da3, args.output)


if __name__ == "__main__":
    main()

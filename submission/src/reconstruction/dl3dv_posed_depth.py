"""Compare single-image and pose-conditioned DA3 on frozen DL3DV cameras."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv
from pose_validation.geometry import LONG_EDGE, project, triangulate
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_lightglue import LightGlueVerifier, load_matcher
from .geometry import Camera, fit_depth, initialize, interior
from .lora import load_inputs, masked_depth, masked_rgb, pair_directory, verify_pair
from .lora_dl3dv import SIZE, sparse_target
from .lora_reconstruction import STRIDE, append_edit, raster, read_rgb, stored_camera, summarize
from .re10k import CapturedPose, estimate_one


MODES = ("metric_mono", "base_mono", "base_pose2", "base_pose3")


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    camera: Camera
    valid: np.ndarray


def observation(scene, index, long_edge):
    bgr, k, rectified = scene.load_frame(index, long_edge, color=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    frame = scene.frames[index]
    camera = Camera(CapturedPose(frame.center), k, rgb.shape[1], rgb.shape[0], frame.world_to_camera)
    valid = np.ones(rgb.shape[:2], bool) if rectified is None else rectified > 0
    return Observation(rgb, camera, valid)


def source_depth_tracks(verifier, index, neighbors, camera):
    """Collect input-only depth anchors with no estimated depth or target E pixels."""
    view = verifier.view(index)
    tracks = np.full((len(neighbors), len(view.pixels)), np.nan)
    for row, neighbor in zip(tracks, neighbors, strict=True):
        other = verifier.view(neighbor)
        match = verifier.pair(index, neighbor)
        selected = np.flatnonzero(match >= 0)
        source_px, other_px = view.pixels[selected], other.pixels[match[selected]]
        xyz, eligible, _ = triangulate(view, other, source_px, other_px)
        pp, z = project(view, xyz)
        qq, w = project(other, xyz)
        stable = ((z > .03) & (w > .03) & np.isfinite(xyz).all(axis=1)
                  & (np.linalg.norm(pp - source_px[eligible], axis=1) <= 1.5)
                  & (np.linalg.norm(qq - other_px[eligible], axis=1) <= 1.5))
        row[selected[eligible][stable]] = z[stable]
    has_match = np.isfinite(tracks)
    z = np.nansum(tracks, axis=0) / np.maximum(has_match.sum(axis=0), 1)
    consistent = np.ones(len(z), dtype=bool)
    if len(neighbors) == 2:
        consistent = ~has_match.all(axis=0) | (abs(tracks[0] - tracks[1]) <= .08 * z)
    scale = np.asarray((camera.width, camera.height)) / view.size
    pixels = np.rint((view.pixels + .5) * scale - .5).astype(int)
    valid = ((z > .03) & consistent & (pixels >= 0).all(axis=1)
             & (pixels < (camera.width, camera.height)).all(axis=1))
    return pixels[valid], z[valid]


def scale_to_tracks(depth, tracks):
    pixels, truth = tracks
    x, y = pixels.T
    depth_samples = depth[y, x]
    valid = np.isfinite(depth_samples) & (depth_samples > 0)
    validation_block = ((x // 32 + 2 * (y // 32)) % 5) == 0
    fit = valid & ~validation_block
    check = valid & validation_block
    if fit.sum() < 12:
        raise ValueError(f"Only {fit.sum()} valid input tracks for depth scale.")
    scale = float(np.median(truth[fit] / depth_samples[fit]))
    error = abs(depth_samples[check] * scale - truth[check]) / truth[check]
    return (depth * scale).astype(np.float32), {
        "scale": scale, "shift_sfm": 0., "fit_tracks": int(fit.sum()), "check_tracks": len(error),
        "check_absrel": float(error.mean()) if len(error) else None,
    }


def base_depths(model, views, *, pose_conditioned):
    import torch

    kwargs = {}
    if pose_conditioned:
        extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None], len(views), axis=0)
        extrinsics[:, :3] = [view.camera.world_to_camera for view in views]
        intrinsics = np.asarray([view.camera.intrinsic for view in views], dtype=np.float32)
        kwargs = {"extrinsics": extrinsics, "intrinsics": intrinsics, "align_to_input_ext_scale": False}
    with torch.inference_mode():
        pred = model.inference(image=[view.rgb for view in views], process_res=504,
                               process_res_method="upper_bound_resize", infer_gs=False,
                               ref_view_strategy="first", **kwargs)
    depths = []
    for view, depth in zip(views, pred.depth, strict=True):
        valid = np.isfinite(depth) & (depth > 0)
        size = (view.camera.width, view.camera.height)
        resized = cv2.resize(np.where(valid, depth, 0), size, interpolation=cv2.INTER_LINEAR)
        weights = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        depths.append(np.where(view.valid & (weights >= .999), resized, np.nan))
    return depths


def load_base(checkpoint):
    from depth_anything_3.api import DepthAnything3

    class DepthInModelUnits(DepthAnything3):
        def _align_to_input_extrinsics_intrinsics(self, extrinsics, intrinsics, prediction,
                                                  align_to_input_ext_scale=True, ransac_view_thresh=10):
            # The input poses have already conditioned the model. Two centers cannot
            # constrain Umeyama alignment. Fit depth units from input tracks afterward.
            return prediction

    return DepthInModelUnits.from_pretrained(checkpoint).eval().to("cuda")


def rgb_edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 120) > 0


def structure_score(frame, photo, truth, common, rectangle):
    x1, y1, x2, y2 = rectangle
    roi = np.s_[y1:y2, x1:x2]
    rgb, _, depth, supported = frame
    stable = cv2.erode(supported.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    target_edge = rgb_edges(photo)[roi]
    estimate_edge = (rgb_edges(rgb) & stable)[roi]
    distances = [cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)
                 for edges in (target_edge, estimate_edge)]
    precision = float((distances[0][estimate_edge] <= 2).mean()) if estimate_edge.any() else 0.
    recall = float((distances[1][target_edge] <= 2).mean()) if target_edge.any() else None
    f1 = (2 * precision * recall / (precision + recall) if precision + recall else 0.) if recall is not None else None
    return {
        "coverage": float(supported[roi].mean()), "edge_f1_2px": f1,
        "reference_edges": int(target_edge.sum()), "rendered_edges": int(estimate_edge.sum()),
        "common_rgb": masked_rgb(rgb[roi], photo[roi], common[roi]),
        "common_depth": masked_depth(depth[roi], truth[roi], common[roi], relative=True),
        "depth_all": masked_depth(np.where(supported[roi], depth[roi], 0), truth[roi],
                                  np.ones_like(supported[roi]), relative=True),
    }


def fuse(views, depths, edit, camera, renderer):
    a, b = views[:2]
    da, db = depths
    anchor = initialize(a.camera, a.rgb, da, STRIDE, 1)
    world, counts = append_edit(anchor, a.camera, da, interior(da), b.camera, b.rgb, db, edit)
    return raster(world, camera, renderer), counts, anchor


def prepare(scene, verifier, pair, fixed, folder, rectangles):
    a, b, c = pair["indices"]
    if [scene.frames[i].name for i in (a, b, c)] != fixed["input_frames"]:
        raise ValueError("The captured input cameras changed.")
    e = next(index for index, frame in enumerate(scene.frames) if frame.name == fixed["reconstruction_pose"])
    if e in (a, b, c):
        raise ValueError("The evaluation camera must be excluded from the input.")
    exam = observation(scene, e, SIZE[0])
    np.testing.assert_allclose(exam.camera.world_to_camera, fixed["heldout_extrinsic"])
    np.testing.assert_allclose(exam.camera.intrinsic, fixed["heldout_intrinsic"])
    verify_pair(folder, pair, ("edit.png", "target.png", "geometry.npz"))
    _, edit = load_inputs(folder)
    views = (observation(scene, a, LONG_EDGE),
             Observation(read_rgb(folder / "target.png"), stored_camera(pair), np.ones(SIZE[::-1], bool)),
             observation(scene, c, LONG_EDGE))
    for key, rect in rectangles.items():
        x1, y1, x2, y2 = rect
        if not (0 <= x1 < x2 <= SIZE[0] and 0 <= y1 < y2 <= SIZE[1]):
            raise ValueError(f"Invalid rectangle for {key}: {rect}")
    with np.load(folder / "geometry.npz", allow_pickle=False) as data:
        reference_depth = data["reference_depth"].copy()
    truth, neighbors = sparse_target(verifier, e, {a, b, c})
    if neighbors != fixed["sparse_neighbors"] or (truth > 0).sum() != fixed["sparse_points"]:
        raise ValueError("The independent evaluation geometry changed.")
    tracks = (source_depth_tracks(verifier, a, (b, c), views[0].camera),
              source_depth_tracks(verifier, b, (a, c), views[1].camera))
    return {"pair": pair, "fixed": fixed, "views": views, "exam": exam, "truth": truth, "edit": edit,
            "reference_depth": reference_depth, "tracks": tracks, "rectangles": rectangles}


def evaluate(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer
    from .lora import release_cuda

    cv2.setNumThreads(1)
    manifest = args.pairs / "pairs.json"
    previous = json.loads(args.previous.read_text())
    roi = json.loads(args.rois.read_text())
    if digest(manifest) != previous["pairs_manifest_sha256"] or tuple(roi["size_px"]) != SIZE:
        raise ValueError("Use the frozen DL3DV group and evaluation resolution.")
    fixed = {row["id"]: row for row in previous["frames"]}
    test = [p for p in json.loads(manifest.read_text())["pairs"] if p["split"] == "test"]
    if {p["id"] for p in test} != fixed.keys() or len(test) != 6:
        raise ValueError("Expected the six previous camera groups.")
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("prepare_inputs_and_eval"):
            matcher = load_matcher(args.implementation, args.weights)
            inputs = []
            for p in test:
                scene = open_dl3dv(args.scenes / p["scene"])
                row = fixed[p["id"]]
                boxes = roi["frames"][f"{p['condition']}/{row['reconstruction_pose']}"]
                inputs.append(prepare(scene, LightGlueVerifier(scene, matcher), p, row,
                                      pair_directory(args.pairs, p), boxes))
            del matcher
            release_cuda()
        with memory.measure("metric_model"):
            model = DepthAnything3.from_pretrained(args.metric).eval().to("cuda")
        for case in inputs:
            with memory.measure("metric/" + case["fixed"]["reconstruction_pose"]):
                a, b, _ = case["views"]
                raw_a = np.where(a.valid, estimate_one(model, a.rgb, a.camera), np.nan)
                calibration = case["pair"]["calibration"]
                da = raw_a * calibration["scale"] + calibration["shift_sfm"]
                db, b_fit = fit_depth(estimate_one(model, b.rgb, b.camera), case["reference_depth"], ~case["edit"])
                exam = case["exam"].camera
                frame, counts, anchor = fuse(case["views"], (da, db), case["edit"], exam, renderer)
                case["result"] = {"metric_mono": (frame, counts, (calibration, b_fit))}
                case["novel"] = ~raster(anchor, exam, renderer)[3]
                if int((case["novel"] & (case["truth"] > 0)).sum()) != case["fixed"]["new_sparse_points"]:
                    raise ValueError("The frozen novel region does not reproduce the previous comparison.")
        del model
        release_cuda()
        with memory.measure("base_model"):
            model = load_base(args.base)
        for case in inputs:
            for arm, n in zip(MODES[1:], (1, 2, 3), strict=True):
                with memory.measure(arm + "/" + case["fixed"]["reconstruction_pose"]):
                    views = case["views"]
                    if n == 1:
                        raw = [base_depths(model, [view], pose_conditioned=False)[0] for view in views[:2]]
                    else:
                        raw = base_depths(model, views[:n], pose_conditioned=True)[:2]
                    depths, calibration = zip(*(scale_to_tracks(d, t) for d, t in zip(raw, case["tracks"], strict=True)))
                    frame, counts, _ = fuse(views, depths, case["edit"], case["exam"].camera, renderer)
                    case["result"][arm] = (frame, counts, calibration)
            print(case["fixed"]["reconstruction_pose"], "all four arms rendered", flush=True)
        del model

    rows = []
    for case in inputs:
        fixed_row = case["fixed"]
        output = args.output / fixed_row["id"]
        output.mkdir(parents=True)
        photo, truth, novel = case["exam"].rgb, case["truth"], case["novel"]
        result = case["result"]
        common = np.logical_and.reduce([result[arm][0][3] for arm in MODES[1:]])
        common_legacy = common & result["metric_mono"][0][3]
        measurements = {}
        arrays = {"truth": truth, "novel": novel}
        save_rgb(output / "observed-reference.png", photo)
        for arm, (frame, counts, fits) in result.items():
            save_rgb(output / (arm + ".png"), frame[1])
            arrays[arm + "_depth"], arrays[arm + "_valid"] = frame[2:]
            measurements[arm] = summarize(frame, photo, truth, novel, common_legacy) | counts | {
                "calibration": fits,
                "depth_all": masked_depth(np.where(frame[3], frame[2], 0), truth, np.ones_like(novel), relative=True),
                "base_common_depth": masked_depth(frame[2], truth, common & frame[3], relative=True),
                "structures": {key: structure_score(frame, photo, truth, common_legacy, box)
                               for key, box in case["rectangles"].items()},
            }
        np.savez_compressed(output / "rays.npz", **arrays)
        rows.append({k: fixed_row[k] for k in ("id", "condition", "reconstruction_pose", "input_frames",
                                                "sparse_neighbors", "sparse_points", "new_sparse_points",
                                                "heldout_intrinsic", "heldout_extrinsic")} | {
            "regions": case["rectangles"], "arms": measurements,
        })
    write_report(args.output / "posed-depth.json", {
        "status": "completed", "size_px": SIZE, "fixed_cameras_sha256": digest(args.previous),
        "pairs_manifest_sha256": digest(manifest), "rois_sha256": digest(args.rois),
        "base_config_sha256": digest(args.base / "config.json"),
        "base_weights_sha256": digest(args.base / "model.safetensors"),
        "depth_modes": MODES, "gsplat": renderer.version, "vram": memory.report(), "frames": rows,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("rois", type=Path)
    for name in ("metric", "base", "implementation", "weights", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()

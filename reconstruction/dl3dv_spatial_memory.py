"""Test input-only candidate selection and a small persistent Gaussian scene."""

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
from .dl3dv_ac_guides import project_guide
from .dl3dv_guide_ablation import ARMS, frozen_inputs, measured_frame, read_json
from .dl3dv_lightglue import LightGlueVerifier, load_matcher
from .dl3dv_pairs import heldout_inputs, metadata_view
from .dl3dv_posed_depth import base_depths, load_base, observation, scale_to_tracks, source_depth_tracks
from .dl3dv_surface_affine import visible_in_reference
from .geometry import initialize, interior
from .lora import load_inputs, masked_depth, masked_rgb, pair_directory, verify_pair
from .lora_dl3dv import SIZE
from .lora_reconstruction import STRIDE, append_layer, raster, read_rgb, stored_camera
from .re10k import CapturedPose, estimate_one


MAX_RANKING_ERROR = .25


def score_candidate(rgb, depth, guide, reference, region):
    valid = region & np.isfinite(depth) & (depth > .03)
    scores = np.ones(region.shape, np.float32)
    scores[valid] = np.minimum(abs(depth[valid] - reference[valid]) / reference[valid] / MAX_RANKING_ERROR, 1.)
    return {"projection_error": float(scores[region].mean()), "ranking_rays": int(region.sum()),
            "valid_rays": int(valid.sum()), "rgb_error": masked_rgb(rgb, guide, region)["mae"]}


def add_generated(memory, candidate, views, depths):
    rejected = np.zeros(len(candidate), dtype=bool)
    for view, depth in zip(views, depths, strict=True):
        same, front, _, _ = visible_in_reference(candidate.means, view.camera, depth, interior(depth))
        rejected |= same | front
    return memory.append(candidate.take(~rejected)), int((~rejected).sum())


def render_roundtrip(before, after, start, end, renderer, folder):
    folder.mkdir()
    a, b = start.world_to_camera[:, :3], end.world_to_camera[:, :3]
    twist, _ = cv2.Rodrigues(b @ a.T)
    steps = np.r_[np.linspace(0., 1., 11), np.linspace(.9, 0., 10)]
    for index, t in enumerate(steps):
        rotation = cv2.Rodrigues(twist * t)[0] @ a
        center = (1 - t) * start.pose.center_m + t * end.pose.center_m
        transition = replace(start, pose=CapturedPose(center), intrinsic=(1-t)*start.intrinsic+t*end.intrinsic,
                             world_to_camera=np.column_stack((rotation, -rotation @ center)))
        compare = np.hstack([raster(cloud, transition, renderer)[1] for cloud in (before, after)])
        save_rgb(folder / f"{index:03d}.png", compare)


def evaluate(args):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    args.generated = args.guide_run / "generation"
    generated, cases, source, fixed, generated_path, _, manifest_sha = frozen_inputs(args)
    surface_path = args.surface / "surface-affine.json"
    prior_path = args.guide_run / "reconstruction" / "reconstruction.json"
    surface, prior = read_json(surface_path), read_json(prior_path)
    if (surface["status"] != "completed" or surface["generated_sha256"] != digest(generated_path)
            or surface["prior_run_sha256"] != digest(prior_path)):
        raise ValueError("Projection ranking must use the same generated candidates and frozen geometry.")
    saved = {f["id"]: f for f in surface["frames"]}
    geometry = {f["id"]: {t["seed"]: t["arms"] for t in f["trials"]} for f in prior["frames"]}
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    reports = []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("models"):
            posed_model = load_base(args.base)
            mono = DepthAnything3.from_pretrained(args.metric).eval().to("cuda")
            matcher = load_matcher(args.implementation, args.weights)
        for pair in cases:
            key = pair["id"]
            a, b, c = pair["indices"]
            scene = open_dl3dv(args.scenes / pair["scene"])
            exam_name = fixed[key]["reconstruction_pose"]
            e = next(i for i, f in enumerate(scene.frames) if f.name == exam_name)
            restricted = heldout_inputs(scene, {b, e})
            folder = pair_directory(args.original, pair)
            verify_pair(folder, pair, ("edit.png",))
            _, edit = load_inputs(folder)
            target = stored_camera(pair)
            target_view = replace(metadata_view(scene.frames[b]), intrinsic=target.intrinsic, size=SIZE)
            with memory.measure("input-only/" + exam_name):
                views = [observation(restricted, i, LONG_EDGE) for i in (a, c)]
                verifier = LightGlueVerifier(restricted, matcher)
                tracks = [source_depth_tracks(verifier, i, (j,), view.camera)
                          for (i, j), view in zip(((a, c), (c, a)), views, strict=True)]
                raw = base_depths(posed_model, views, pose_conditioned=True)
                depths = [scale_to_tracks(depth, track)[0] for depth, track in zip(raw, tracks, strict=True)]
                guide, supported, _, expected = project_guide(views, depths, target, target_view, return_depth=True)
                region = supported & edit
                if not region.any():
                    raise ValueError(f"No observed depth in the edited B region for {key}.")
                candidates, rankings = {}, {}
                for arm in ARMS:
                    rankings[arm] = []
                    for seed in generated["seeds"]:
                        root, item = source[key, seed, arm]
                        path = root / item["file"]
                        if digest(path) != item["sha256"]:
                            raise ValueError(f"An RGB candidate changed: {path}")
                        rgb = read_rgb(path)
                        calibration = geometry[key][seed][arm]["depth_calibration"]
                        depth = estimate_one(mono, rgb, target) * calibration["scale"] + calibration["shift_m"]
                        candidates[arm, seed] = (rgb, depth)
                        rankings[arm].append({"seed": seed, "generated_sha256": item["sha256"]}
                                             | score_candidate(rgb, depth, guide, expected, region))
                choice = {arm: min(scores, key=lambda s: (s["projection_error"], s["rgb_error"], s["seed"]))["seed"]
                          for arm, scores in rankings.items()}
                first, support = views
                da, dc = depths
                anchor = initialize(first.camera, first.rgb, da, STRIDE, 1)
                cloud_c = initialize(support.camera, support.rgb, dc, STRIDE, 4)
                observed, support_counts = append_layer(anchor, first.camera, da, interior(da), cloud_c)
                rgb, depth_b = candidates[ARMS[-1], choice[ARMS[-1]]]
                cloud_b = initialize(target, rgb, np.where(edit, depth_b, np.nan), STRIDE, 2)
                complete, added = add_generated(observed, cloud_b, views, depths)
            dest = args.output / key
            dest.mkdir(parents=True)
            exam = observation(scene, e, SIZE[0])
            np.testing.assert_allclose(exam.camera.world_to_camera, fixed[key]["heldout_extrinsic"])
            np.testing.assert_allclose(exam.camera.intrinsic, fixed[key]["heldout_intrinsic"])
            with memory.measure("held-out/" + exam_name):
                rendered = {"observed_ac": raster(observed, exam.camera, renderer),
                            "observed_ac_and_b": raster(complete, exam.camera, renderer)}
                if exam_name == "frame_00311.png" and pair["condition"] == "stress":
                    render_roundtrip(observed, complete, target, exam.camera, renderer, args.output / "roundtrip")
            with np.load(args.surface / key / "rays.npz", allow_pickle=False) as data:
                truth, novel = data["truth"], data["novel"]
            novel_memory = ~rendered["observed_ac"][3]
            common = rendered["observed_ac"][3] & rendered["observed_ac_and_b"][3]
            evaluations = {}
            for label, frame in rendered.items():
                save_rgb(dest / (label + ".png"), frame[1])
                measured = measured_frame(frame, exam.rgb, truth, novel, common, saved[key]["regions"])
                if novel_memory.any():
                    measured["new_beyond_observations_coverage"] = float(frame[3][novel_memory].mean())
                    measured["new_beyond_observations_depth"] = masked_depth(
                        np.where(frame[3], frame[2], 0.), truth, novel_memory, relative=True,
                    )
                evaluations[label] = measured
            reports.append({"id": key, "exam": exam_name, "condition": pair["condition"], "rankings": rankings,
                            "selected_seed": choice, "memory": evaluations, "observed_c_fusion": support_counts,
                            "generated_b_added": added, "generated_b_candidates": len(cloud_b)})
            print(exam_name, choice[ARMS[-1]], "completed", flush=True)
    write_report(args.output / "spatial-memory.json", {
        "status": "completed", "surface_report_sha256": digest(surface_path), "pairs_sha256": manifest_sha,
        "generated_sha256": digest(generated_path), "ranking_clip_relative": MAX_RANKING_ERROR,
        "primary_arm": ARMS[-1], "frames": reports, "vram": memory.report(),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("scenes", "original", "prior", "guide_run", "surface", "metric", "base", "implementation",
                   "weights", "output"):
        parser.add_argument("--" + option.replace("_", "-"), type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()

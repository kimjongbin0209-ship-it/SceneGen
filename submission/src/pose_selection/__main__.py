"""Run experiment 1 using only team-authored maps and renders."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.geometry import (
    GRID_COLUMNS, GRID_ROWS, LONG_EDGE, MEDIAN_LIMIT_PX, MIN_OCCUPIED_CELLS,
    MIN_POSITIVE_DEPTH_FRACTION, MIN_SHARED_TRACKS, MIN_TRIANGULATION_ANGLE, P90_LIMIT_PX,
    LinkVerifier,
)

from .labels import label_layout
from .maps import CELL_METERS, HORIZONTAL_FOV, Pose, load_layouts
from .model import GAIN_WEIGHT, SMOOTH_L1_BETA, PoseModel, probabilities, train_model
from .planner import build_graph, features_for, geometric_scores, plan_contexts, select_plan
from .rendering import AuthoredScene, HEIGHT, INTRINSIC, SurfaceCoverage, WIDTH


METHODS = ("geometry", "learned")


def freeze_plans(layout, model, beam_width, seeds):
    graph = build_graph(layout)
    plans = {name: select_plan(graph, scorer, beam_width) for name, scorer in
             (("geometry", geometric_scores), ("learned", model.scores))}
    cameras = sorted(set().union(*(plan.poses for plan in plans.values() if plan is not None)))
    methods = {}
    for name, plan in plans.items():
        if plan is None:
            methods[name] = None
            continue
        if len(plan.main) != layout.main_budget or len(plan.poses) != layout.total_budget:
            raise ValueError(f"Mismatched {name} budget in {layout.id}.")
        links = [{"source": edge.source, "target": edge.target, "support": edge.support}
                 for edge in plan.links]
        if name == "learned":
            x = np.asarray([features_for(graph, link, selected, step)
                            for step, link, selected in plan_contexts(plan)])
            for link, (passed, gain) in zip(links, probabilities(model.forward(x)[0])):
                link["predicted_pass"] = float(passed)
                link["predicted_coverage_gain"] = float(gain)
        methods[name] = {"main": list(plan.main), "poses": sorted(plan.poses), "links": links}
    return {
        "id": layout.id,
        "kind": layout.kind,
        "variant_seeds": seeds,
        "main_budget": layout.main_budget,
        "total_budget": layout.total_budget,
        "walkable_cells": sorted(layout.floor),
        "opening_cells": sorted(layout.openings),
        "required_anchor_cells": [layout.cell(pose.position) for pose in layout.anchors],
        "main_candidates_per_anchor": [len(layer) for layer in graph.layers],
        "candidate_triplets_per_link": [sum(map(len, edges.values())) for edges in graph.outgoing],
        "cameras": [{"id": index, "x_cells": graph.poses[index].x, "z_cells": graph.poses[index].z,
                     "yaw_deg": graph.poses[index].yaw,
                     "world_to_camera_m": graph.poses[index].world_to_camera.tolist()} for index in cameras],
        "methods": methods,
    }


def apply_frozen_plans(layout, frozen):
    poses = [Pose(camera["x_cells"], camera["z_cells"], camera["yaw_deg"]) for camera in frozen["cameras"]]
    indices = {camera["id"]: index for index, camera in enumerate(frozen["cameras"])}
    for pose, camera in zip(poses, frozen["cameras"]):
        if not np.array_equal(pose.world_to_camera, camera["world_to_camera_m"]):
            raise ValueError(f"Frozen camera calibration differs in {layout.id}.")
    for seed in frozen["variant_seeds"]:
        scene = AuthoredScene(layout, poses, seed)
        verifier = LinkVerifier(scene, support_step=2)
        coverage = SurfaceCoverage(scene)
        metrics = {}
        for name, plan in frozen["methods"].items():
            if plan is None:
                metrics[name] = {"planned": False, "route_passed": False, "links": [],
                                 "coverage": 0.0, "validated_coverage": 0.0}
                continue
            links = []
            validated = set()
            for link in plan["links"]:
                camera_indices = tuple(indices[link[key]] for key in ("source", "target", "support"))
                result, _ = verifier.triplet(*camera_indices)
                links.append({**link, **result})
                if result["passed"]:
                    validated.update(camera_indices)
            selected = {indices[pose_id] for pose_id in plan["poses"]}
            metrics[name] = {"planned": True, "route_passed": all(link["passed"] for link in links),
                             "links": links, "coverage": coverage.fraction(selected),
                             "validated_coverage": coverage.fraction(validated)}
        yield {"seed": seed, "surface_samples": len(coverage.points), "methods": metrics}


def summarize(cases, method):
    observations = [variant["methods"][method] for case in cases for variant in case["variants"]]
    links = [link for result in observations for link in result["links"]]
    p90 = [link["p90_px"] for link in links if link["p90_px"] is not None]
    return {
        "routes_passed": sum(result["route_passed"] for result in observations),
        "routes_total": len(observations),
        "planning_failures": sum(not result["planned"] for result in observations),
        "links_passed": sum(link["passed"] for link in links),
        "links_total": sum((case["main_budget"] - 1) * len(case["variants"]) for case in cases),
        "links_without_p90": len(links) - len(p90),
        "worst_p90_px": max(p90, default=None),
        "median_verified_tracks": float(np.median([link["shared_tracks"] for link in links])) if links else None,
        "median_occupied_cells": float(np.median([min(link["source_cells"], link["target_cells"])
                                                  for link in links])) if links else None,
        "mean_surface_coverage": float(np.mean([result["coverage"] for result in observations])),
        "mean_validated_surface_coverage": float(np.mean([result["validated_coverage"] for result in observations])),
    }


def write_map_preview(path, frozen, results):
    """Draw the fixed main path and auxiliary centers on the same authored grid."""
    unit, padding, title = 27, 14, 48
    columns = max(x for x, _ in frozen["walkable_cells"]) + 2
    rows = max(z for _, z in frozen["walkable_cells"]) + 2
    panel_width = columns * unit + padding * 2
    height = rows * unit + title + padding
    canvas = np.full((height, panel_width * 2 + 1, 3), 247, dtype=np.uint8)
    cameras = {camera["id"]: camera for camera in frozen["cameras"]}
    font = cv2.FONT_HERSHEY_DUPLEX
    main_color, support_color = (130, 95, 21), (39, 108, 193)
    for column, method in enumerate(METHODS):
        offset = column * (panel_width + 1) + padding
        for x, z in frozen["walkable_cells"]:
            cv2.rectangle(canvas, (offset + x * unit, title + z * unit),
                          (offset + (x + 1) * unit - 1, title + (z + 1) * unit - 1),
                          (226, 232, 234), -1)
        for x, z in frozen["opening_cells"]:
            cv2.rectangle(canvas, (offset + x * unit, title + z * unit),
                          (offset + (x + 1) * unit - 1, title + (z + 1) * unit - 1),
                          (196, 219, 201), -1)

        def xy(pose_id):
            pose = cameras[pose_id]
            return (round(offset + unit * pose["x_cells"]), round(title + unit * pose["z_cells"]))

        plan = frozen["methods"][method]
        if plan is not None:
            for link in plan["links"]:
                a, b, c = (xy(link[key]) for key in ("source", "target", "support"))
                cv2.line(canvas, a, b, (167, 161, 144), 1, cv2.LINE_AA)
                cv2.line(canvas, a, c, support_color, 1, cv2.LINE_AA)
            for pose_id in plan["poses"]:
                color = main_color if pose_id in plan["main"] else support_color
                center = xy(pose_id)
                forward, _ = Pose(0, 0, cameras[pose_id]["yaw_deg"]).basis
                end = tuple(np.rint(np.asarray(center) + 0.48 * unit * forward).astype(int))
                cv2.arrowedLine(canvas, center, end, color, 1, cv2.LINE_AA, tipLength=0.45)
                cv2.circle(canvas, center, 4, color, -1, cv2.LINE_AA)
        summary = results[method]
        heading = "Map rules" if method == "geometry" else "Learned selection"
        cv2.putText(canvas, heading, (offset, 21), font, 0.62, (27, 28, 30), 1, cv2.LINE_AA)
        caption = f"{frozen['total_budget']} views   |   {summary['links_passed']}/{summary['links_total']} passing links"
        cv2.putText(canvas, caption, (offset, 40), font, 0.42, (65, 67, 71), 1, cv2.LINE_AA)
    cv2.line(canvas, (panel_width, 0), (panel_width, height - 1), (219, 220, 221), 1)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write {path}.")


def run(args):
    started = perf_counter()
    layouts = load_layouts(args.layouts)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.layouts, args.output / "layouts.json")
    cv2.setNumThreads(1)
    seeds = {layout.id: np.random.SeedSequence([args.seed, index]).generate_state(args.variants + 1).tolist()
             for index, layout in enumerate(layouts)}
    training = [layout for layout in layouts if layout.split != "test"]

    def annotate(layout):
        sampling_seed, *variants = seeds[layout.id]
        data = label_layout(layout, variants, args.rollouts, sampling_seed, args.beam_width)
        print(f"{layout.split} {layout.id}: {len(data['targets'])} contexts with "
              f"{data['passes'].mean():.1%} passing variant labels", flush=True)
        return layout.split, data

    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        labeled = list(workers.map(annotate, training))
    split_data = {
        split: {key: np.concatenate([data[key] for name, data in labeled if name == split])
                for key in labeled[0][1]}
        for split in ("train", "validation")
    }
    np.savez_compressed(args.output / "labels.npz", **{
        f"{split}_{key}": value for split, data in split_data.items() for key, value in data.items()
    })
    model, training_metrics = train_model(
        *((split_data[split]["features"], split_data[split]["targets"]) for split in ("train", "validation")),
        seed=args.seed, epochs=args.epochs,
    )
    model.save(args.output / "model.npz")
    model = PoseModel.load(args.output / "model.npz")
    print(f"Trained MLP, best validation epoch {training_metrics['best_epoch']}", flush=True)

    test_layouts = [layout for layout in layouts if layout.split == "test"]
    frozen_file = args.output / "frozen-plans.json"
    write_report(frozen_file, {
        "cell_size_m": CELL_METERS, "image_size_px": [WIDTH, HEIGHT],
        "horizontal_fov_deg": HORIZONTAL_FOV, "intrinsic": INTRINSIC.tolist(),
        "world_to_camera_convention": "OpenCV, y-up world coordinates in meters",
        "layouts": [freeze_plans(layout, model, args.beam_width, seeds[layout.id][1:]) for layout in test_layouts],
    })
    print("Saved both methods' test poses. Starting evaluation on authored renders.", flush=True)
    frozen = json.loads(frozen_file.read_text())["layouts"]
    cases = []
    for layout, fixed in zip(test_layouts, frozen):
        cases.append({"id": layout.id, "kind": layout.kind, "main_budget": layout.main_budget,
                      "total_budget": layout.total_budget, "variants": list(apply_frozen_plans(layout, fixed))})
        case = cases[-1]
        case["summary"] = {method: summarize([case], method) for method in METHODS}
        print(layout.id + ": " + ", ".join(
            f"{method} {stats['links_passed']}/{stats['links_total']} links"
            for method, stats in case["summary"].items()), flush=True)
    report = {
        "data_source": "authored_grid_layouts_and_procedural_renders",
        "runtime": {"numpy": np.__version__, "opencv": cv2.__version__},
        "settings": {"seed": args.seed, "variants_per_layout": args.variants, "rollouts_per_layout": args.rollouts,
                     "epochs": args.epochs, "beam_width": args.beam_width, "coverage_score_weight": GAIN_WEIGHT,
                     "smooth_l1_beta": SMOOTH_L1_BETA},
        "thresholds": {"long_edge_px": LONG_EDGE, "median_px_max": MEDIAN_LIMIT_PX, "p90_px_max": P90_LIMIT_PX,
                       "triangulation_angle_deg_min": MIN_TRIANGULATION_ANGLE,
                       "positive_depth_fraction_min": MIN_POSITIVE_DEPTH_FRACTION,
                       "verified_tracks_min": MIN_SHARED_TRACKS, "overlap_grid": [GRID_COLUMNS, GRID_ROWS],
                       "occupied_cells_per_endpoint_min": MIN_OCCUPIED_CELLS},
        "splits": {split: [layout.id for layout in layouts if layout.split == split]
                   for split in ("train", "validation", "test")},
        "label_counts": {split: len(data["targets"]) for split, data in split_data.items()},
        "training": training_metrics,
        "summary": {method: summarize(cases, method) for method in METHODS},
        "cases": cases,
        "elapsed_seconds": perf_counter() - started,
    }
    write_report(args.output / "metrics.json", report)
    for case, fixed in zip(cases, frozen):
        if fixed["kind"] == "doorway_and_corner":
            write_map_preview(args.output / f"{case['id']}.png", fixed, case["summary"])
    print(f"Report written to {args.output / 'metrics.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory for labels, the model and fixed-pose results")
    parser.add_argument("--layouts", type=Path, default=Path(__file__).with_name("layouts.json"))
    parser.add_argument("--seed", type=int, default=378)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--rollouts", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--beam-width", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.seed < 0 or min(args.variants, args.rollouts, args.epochs, args.beam_width, args.jobs) < 1:
        parser.error("Use a nonnegative seed and positive experiment counts.")
    try:
        run(args)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Experiment 1 could not finish: {error}\n")


if __name__ == "__main__":
    main()

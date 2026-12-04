"""Replay the selected compact sampler and the 12-step reference on the submission scenes."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import time_ns

from compare_steps import read, write_tour
from evaluate_error_roi import BASE, LABELS, SHORT, options
from evaluate_six_steps import render_metrics
from probe_schedules import PAIRED_INPUTS, check_grid
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.geometry import camera_path
from reconstruction.scene_io import checksum, write_record
from roi_policy import CONTEXT, CORE, CROP
from roi_stage import GRID
from run import run_scene

SCENES = ("ghibli-tea-valley", "anime-indigo-lane", "meadow")
REFERENCE = "karras12"


def selected(args):
    selection = read(args.batch / "selection.json")
    evidence = args.batch / "evidence" / "summary.json"
    summary = read(evidence)
    winner = selection["compact_demo_candidate"]
    if (winner not in SHORT or checksum(evidence) != selection["development_summary_sha256"]
            or summary["selection"] != {k: v for k, v in selection.items() if k != "development_summary_sha256"}):
        raise ValueError("The development decision must be sealed before opening the demo inputs.")
    adapter = args.six / "train" / "mse-rgb" / "adapter.safetensors"
    weights = args.batch / "policy" / "error-predictor.safetensors"
    if (checksum(adapter) != summary["hashes"]["adapters"][winner]
            or checksum(weights) != summary["hashes"]["policy"]):
        raise ValueError("The development-selected weights changed.")
    if checksum(args.source / "synchronized_scene.py") != summary["hashes"]["source"]:
        raise ValueError("The synchronized submission generator changed since development.")
    return winner, selection, adapter, weights


def core_path(root, case, scene):
    return root / "worlds" / case / scene / ("12" if case == REFERENCE else "6")


def run_world(args, cfg, root, scene, case, adapter, weights):
    run = core_path(root, case, scene)
    if ((run / "timing.json").is_file() and (run / scene / "report.json").is_file()
            and read(run / "timing.json")["exit_code"] == 0):
        return
    if run.exists():
        retry = root / "retries" / f"{scene}-{case}-{time_ns()}"
        retry.parent.mkdir(exist_ok=True)
        run.rename(retry)
    opts = options(args, cfg, adapter, weights, case, root / "worlds" / case)
    if case == REFERENCE:
        opts.adapter = None
        opts.teacher_indices = None
        opts.masked_restart = False
        opts.roi_mode = None
    if not run_scene(opts, scene, 12 if case == REFERENCE else 6):
        raise RuntimeError(f"{case}/{scene} failed. See {run / 'pipeline.log'}.")


def render_forward(args, cfg, scene, world, folder):
    if (folder / "forward-tour.json").is_file() and (folder / "tour.mp4").is_file():
        return
    command = [sys.executable, "-u", str(args.cuda_bootstrap), str(args.source / "render_candidate_tour.py"),
               "--input", str(cfg), "--scene", scene, "--world", str(world), "--output", str(folder)]
    subprocess.run(command, check=True)


def candidate_checks(args, original, archived12, teacher, paths, scene, winner, weights):
    build = read(args.source / "inputs" / "unified-scene.json")["build"]
    route = camera_path(build["route"], build["fps"])
    submitted, archived, teacher_report = (read(path / "report.json") for path in (original, archived12, teacher))
    source = checksum(args.source / "synchronized_scene.py")
    settings = checksum(args.source / "inputs" / "unified-scene.json")
    sigma = read(teacher / "schedule.json")
    baseline = read(archived12 / "schedule.json")
    reports = {}
    for case, directory in paths.items():
        record = read(directory / "report.json")
        timing = read(directory.parent / "timing.json")
        schedule = read(directory / "schedule.json")
        if (record["route"] != route or len(route) != 97 or len(record["frames"]) != len(route)
                or record["settings_sha256"] != settings or record["source_code_sha256"] != source
                or record["anchor_sha256"] != submitted["anchor_sha256"]
                or record["anchor_sha256"] != checksum(directory / "anchor.png")
                or record["depth"] != teacher_report["depth"] or timing["exit_code"] != 0
                or any(schedule[k] != sigma[k] for k in PAIRED_INPUTS)):
            raise ValueError(f"The replay changed the original settings, depth or 97 poses for {scene}/{case}.")
        if case == REFERENCE:
            if (schedule["active_sigmas"] != baseline["active_sigmas"] or schedule["total_unet_calls"] != 57
                    or record["world_sha256"] != archived["world_sha256"]
                    or checksum(directory / "panorama.png") != checksum(archived12 / "panorama.png")):
                raise ValueError(f"The 12-step replay did not reproduce the archived {scene}.")
        else:
            check_grid(schedule, sigma, GRID)
            roi = schedule["roi_terminal"]
            if (roi["mode"] != winner or not roi["latent_outside_equal"] or roi["updated_cells"] != 2 * CORE**2
                    or roi["unet_input_shapes"] != [[2, 4, CONTEXT, CONTEXT]] * 2
                    or schedule["total_unet_calls"] != 45
                    or roi["weights_sha256"] != (checksum(weights) if winner == CROP else None)):
                raise ValueError(f"The actual compact U-Net calls or mask changed for {scene}.")
        coverage = [row["alpha_after"] for row in record["frames"]]
        reports[case] = {"timing": timing, "schedule": schedule, "world_sha256": record["world_sha256"],
                         "path_min_coverage": min(coverage), "anchor_sha256": record["anchor_sha256"]}
    if submitted["route"] != route or submitted["synchronization"]["steps"] != 25:
        raise ValueError("The original 25-step world must have matching camera poses.")
    return reports


def score_scene(args, root, scene, winner, inputs, paths, meters):
    original, teacher, archived12, demo_cases = inputs
    notes, renderer, meter = meters
    settings = read(args.source / "inputs" / "unified-scene.json")
    forward_cfg = args.source / "inputs" / "candidate-tour.json"
    refs = {"teacher": teacher, REFERENCE: paths[REFERENCE], winner: paths[winner]}
    out = root / "evidence" / scene
    out.mkdir(parents=True, exist_ok=True)
    poses, metrics = render_metrics(original / "anchor.png", settings, refs, LABELS, renderer, meter,
                                    out, detail_regions=())
    original_forward = args.reference.parent / "forward" / scene
    forward_paths = {case: root / "forward" / case / scene for case in (REFERENCE, winner)}
    original_tour = read(original_forward / "forward-tour.json")
    if original_tour["world_sha256"] != checksum(original / "world.npz"):
        raise ValueError("The archived 289-frame tour used a different submitted world.")
    forward = {}
    for case, path in forward_paths.items():
        report = read(path / "forward-tour.json")
        if (report["world_sha256"] != demo_cases[case]["world_sha256"]
                or report["route"] != original_tour["route"] or report["frame_count"] != 289
                or report["fps"] != 24 or report["route_config_sha256"] != checksum(forward_cfg)):
            raise ValueError(f"The 289-frame showcase used different camera keyframes for {scene}/{case}.")
        forward[case] = {key: report[key] for key in
                         ("world_sha256", "frame_count", "fps", "min_support", "mean_support", "route_config_sha256")}
        forward[case]["render_seconds"] = report["memory"]["stages"]["forward_tour"]["seconds"]
    shutil.copyfile(forward_paths[winner] / "tour.mp4", out / "selected-forward.mp4")
    shutil.copyfile(forward_paths[REFERENCE] / "tour.mp4", out / "karras12-forward.mp4")
    shutil.copyfile(forward_paths[winner] / "tour-views.jpg", out / "selected-forward-views.jpg")
    write_tour((original, paths[REFERENCE], paths[winner]), out / "matched-97.mp4")
    write_tour((original_forward, forward_paths[REFERENCE], forward_paths[winner]), out / "matched-forward.mp4")
    report = {"scene": scene, "winner": winner, "poses": poses, "metrics": metrics, "benchmark": demo_cases,
              "forward_tour": forward, "original_forward_min_support": original_tour["min_support"],
              "original_25_world_sha256": original_tour["world_sha256"], "original_12": str(archived12)}
    write_record(out / "measurements.json", report)
    notes.append(report)
    print(f"Saved matched 97 and 289 frame replays for {scene}", flush=True)


def replay(args, renderer=None, meter=None):
    winner, selection, adapter, weights = selected(args)
    root = args.batch / "demo"
    cfg = args.source / "inputs" / "unified-scene.json"
    forward_cfg = args.source / "inputs" / "candidate-tour.json"
    rows = []
    for index, scene in enumerate(SCENES):
        original = args.reference / scene
        teacher = args.distill / "teacher-replay" / scene / "19" / scene
        archived12 = args.distill / "inference" / REFERENCE / scene / "12" / scene
        cases = (winner, REFERENCE) if index % 2 == 0 else (REFERENCE, winner)
        paths = {case: core_path(root, case, scene) / scene for case in cases}
        if not args.score:
            for case in cases:
                run_world(args, cfg, root, scene, case, adapter, weights)
        measurements = candidate_checks(args, original, archived12, teacher, paths, scene, winner, weights)
        if not args.score:
            for case in cases:
                render_forward(args, forward_cfg, scene, paths[case] / "world.npz", root / "forward" / case / scene)
        else:
            score_scene(args, root, scene, winner, (original, teacher, archived12, measurements), paths,
                        (rows, renderer, meter))
    if args.score:
        write_record(root / "evidence" / "summary.json", {"selection": selection, "scenes": rows,
                     "video_column_order": ["submitted 25", REFERENCE, winner],
                     "original_source_sha256": checksum(args.source / "synchronized_scene.py"),
                     "build_settings_sha256": checksum(cfg), "forward_settings_sha256": checksum(forward_cfg)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "depth", "batch", "reference", "six", "distill", "cuda-bootstrap"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        with MemoryBudget(BUDGET_BYTES) as meter:
            replay(args, Renderer(160), meter)
    else:
        replay(args)


if __name__ == "__main__":
    main()

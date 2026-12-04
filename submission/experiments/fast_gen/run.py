"""Compare sampling budgets in the submitted synchronized scene generator."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter


def run_scene(args, scene, steps):
    directory = args.output / scene / str(steps)
    directory.mkdir(parents=True)
    env = os.environ.copy()
    path = [str(Path(__file__).resolve().parent), str(args.source), str(args.source / "src")]
    if env.get("PYTHONPATH"):
        path.append(env["PYTHONPATH"])
    env.update(PYTHONPATH=os.pathsep.join(path), CREATIVEGEN_SYNC_STEPS=str(steps),
               CREATIVEGEN_DEPTH_BACKEND=args.depth_backend, CREATIVEGEN_SYNC_SOLVER=args.solver,
               CREATIVEGEN_SYNC_TEACHER_INDICES=json.dumps(args.teacher_indices),
               CREATIVEGEN_SYNC_ADAPTER=str(args.adapter) if args.adapter else "",
               CREATIVEGEN_SYNC_PREFIX_ADAPTER=str(args.prefix_adapter) if args.prefix_adapter else "",
               CREATIVEGEN_SYNC_CAPTURE_INDEX=str(args.capture_index) if args.capture_index is not None else "",
               CREATIVEGEN_LCM_RENOISE_BANK=str(args.renoise_bank),
               CREATIVEGEN_SYNC_TRACE_LATENTS="1" if getattr(args, "record_latents", False) else "",
               CREATIVEGEN_SYNC_MASKED_RESTART="1" if getattr(args, "masked_restart", False) else "")
    stage_entry = Path(__file__).with_name("stage.py")
    residual_case = getattr(args, "residual_case", None)
    if residual_case is not None:
        stage_entry = Path(__file__).with_name("residual_stage.py")
        env["CREATIVEGEN_RESIDUAL_CASE"] = residual_case
        env["CREATIVEGEN_RESIDUAL_HEAD"] = str(args.residual_head) if args.residual_head else ""
    roi_mode = getattr(args, "roi_mode", None)
    if roi_mode:
        if residual_case is not None:
            raise ValueError("Choose one terminal update policy.")
        stage_entry = Path(__file__).with_name("roi_stage.py")
        env.update(CREATIVEGEN_ROI_MODE=roi_mode,
                   CREATIVEGEN_ROI_WEIGHTS=str(args.roi_weights) if args.roi_weights else "")
    if args.cuda_bootstrap:
        env["CREATIVEGEN_CUDA_BOOTSTRAP"] = str(args.cuda_bootstrap)
    command = [sys.executable, "-u", str(args.source / "run_unified_scene.py"), "--mode", "synchronized",
               "--input", str(args.input or args.source / "inputs" / "unified-scene.json"), "--scene", scene,
               "--sdxl", str(args.sdxl), "--depth", str(args.depth), "--output", str(directory),
               "--python-bootstrap", str(stage_entry)]
    canvas = getattr(args, "canvas", None)
    if canvas is not None:
        command.extend(("--canvas", str(canvas)))
    print(f"{scene} · {steps} shared updates · {directory}", flush=True)
    with (directory / "pipeline.log").open("w", encoding="utf-8") as log:
        started = perf_counter()
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = perf_counter() - started
    report = {"scene": scene, "steps": steps, "depth_backend": args.depth_backend, "solver": args.solver,
              "wall_seconds": elapsed, "exit_code": result.returncode}
    (directory / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdxl", "depth", "output", "cuda-bootstrap", "input", "canvas"):
        parser.add_argument("--" + name, required=name not in {"cuda-bootstrap", "input", "canvas"},
                            type=lambda value: Path(value).resolve())
    parser.add_argument("--scene", action="append")
    parser.add_argument("--steps", action="append", type=int, choices=(2, 3, 4, 6, 8, 12, 19, 25, 40))
    parser.add_argument("--depth-backend", choices=("da2", "da3"), default="da2")
    parser.add_argument("--teacher-indices", type=int, nargs="+")
    parser.add_argument("--solver", choices=("euler", "dpmpp-2m", "lcm-matched", "lcm-distilled", "lcm-wider"),
                        default="euler")
    parser.add_argument("--renoise-bank", type=int, choices=range(3), default=0)
    parser.add_argument("--adapter", type=lambda value: Path(value).resolve())
    parser.add_argument("--prefix-adapter", type=lambda value: Path(value).resolve())
    parser.add_argument("--capture-index", type=int)
    parser.add_argument("--record-latents", action="store_true")
    parser.add_argument("--masked-restart", action="store_true")
    parser.add_argument("--roi-mode", choices=("geometry-crop", "learned-crop", "learned-full"))
    parser.add_argument("--roi-weights", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    if args.canvas is not None and not args.canvas.is_file():
        parser.error("Pass an existing --canvas JSON file.")
    if args.canvas and args.depth_backend != "da2":
        parser.error("Canvas overrides use the DA2 depth path.")
    if args.adapter is not None and not args.adapter.is_file():
        parser.error("The team-trained adapter file does not exist.")
    if args.prefix_adapter is not None and (args.adapter is None or not args.prefix_adapter.is_file()
                                            or args.solver != "euler"):
        parser.error("The first-step adapter requires Euler, an existing prefix checkpoint, and a suffix adapter.")
    if args.capture_index is not None and (args.solver != "euler" or args.capture_index not in (args.teacher_indices or ())):
        parser.error("The captured state must be an active Euler teacher index.")
    if args.teacher_indices is not None and args.steps != [len(args.teacher_indices)]:
        parser.error("Pass one --steps count matching the number of teacher indices.")
    if args.masked_restart and (args.steps != [6] or args.solver != "euler"
                                or args.teacher_indices != [0, 2, 6, 8, 12, 17]):
        parser.error("The masked restart requires the six-step Euler teacher grid 0 2 6 8 12 17.")
    if args.roi_mode is not None and (not args.masked_restart or args.adapter is None
                                     or args.capture_index is not None or args.prefix_adapter is not None):
        parser.error("ROI sampling uses the six-step masked restart with one trained adapter.")
    learned_roi = args.roi_mode in ("learned-crop", "learned-full")
    if learned_roi != (args.roi_weights is not None) or (learned_roi and not args.roi_weights.is_file()):
        parser.error("Pass an existing --roi-weights file for learned ROI sampling.")
    if args.solver not in {"euler", "lcm-wider"} and args.teacher_indices is None:
        parser.error("Pass --teacher-indices to compare solvers on an identical noise grid.")
    if args.solver == "lcm-wider" and (args.steps != [6] or args.adapter is None or args.canvas is None
                                       or args.teacher_indices is not None):
        parser.error("Wider LCM requires a canvas, six steps, and a team adapter on its LCM grid.")
    if args.solver in {"lcm-matched", "lcm-distilled"} and (args.steps != [4] or args.adapter is None):
        parser.error("The flat LCM comparisons use four steps and a team-trained adapter.")
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg must be on PATH for the native scene exports.")
    success = True
    for index, scene in enumerate(args.scene or ["anime-indigo-lane", "ghibli-tea-valley"]):
        order = [19, 40] if index % 2 == 0 else [40, 19]
        for steps in args.steps or order:
            success = run_scene(args, scene, steps) and success
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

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
               CREATIVEGEN_LCM_RENOISE_BANK=str(args.renoise_bank))
    if args.cuda_bootstrap:
        env["CREATIVEGEN_CUDA_BOOTSTRAP"] = str(args.cuda_bootstrap)
    command = [sys.executable, "-u", str(args.source / "run_unified_scene.py"), "--mode", "synchronized",
               "--input", str(args.input or args.source / "inputs" / "unified-scene.json"), "--scene", scene,
               "--sdxl", str(args.sdxl), "--depth", str(args.depth), "--output", str(directory),
               "--python-bootstrap", str(Path(__file__).with_name("stage.py"))]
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
    for name in ("source", "sdxl", "depth", "output", "cuda-bootstrap", "input"):
        parser.add_argument("--" + name, required=name not in {"cuda-bootstrap", "input"},
                            type=lambda value: Path(value).resolve())
    parser.add_argument("--scene", action="append")
    parser.add_argument("--steps", action="append", type=int, choices=(2, 3, 4, 8, 12, 19, 25, 40))
    parser.add_argument("--depth-backend", choices=("da2", "da3"), default="da2")
    parser.add_argument("--teacher-indices", type=int, nargs="+")
    parser.add_argument("--solver", choices=("euler", "dpmpp-2m", "lcm-matched", "lcm-distilled"), default="euler")
    parser.add_argument("--renoise-bank", type=int, choices=range(3), default=0)
    parser.add_argument("--adapter", type=lambda value: Path(value).resolve())
    parser.add_argument("--prefix-adapter", type=lambda value: Path(value).resolve())
    parser.add_argument("--capture-index", type=int)
    args = parser.parse_args()
    if args.adapter is not None and not args.adapter.is_file():
        parser.error("The team-trained adapter file does not exist.")
    if args.prefix_adapter is not None and (args.adapter is None or not args.prefix_adapter.is_file()
                                            or args.solver != "euler"):
        parser.error("The first-step adapter requires Euler, an existing prefix checkpoint, and a suffix adapter.")
    if args.capture_index is not None and (args.solver != "euler" or args.capture_index not in (args.teacher_indices or ())):
        parser.error("The captured state must be an active Euler teacher index.")
    if args.teacher_indices is not None and args.steps != [len(args.teacher_indices)]:
        parser.error("Pass one --steps count matching the number of teacher indices.")
    if args.solver != "euler" and args.teacher_indices is None:
        parser.error("Pass --teacher-indices to compare solvers on an identical noise grid.")
    if args.solver.startswith("lcm-") and (args.steps != [4] or args.adapter is None):
        parser.error("The LCM comparisons use four steps and a team-trained adapter.")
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

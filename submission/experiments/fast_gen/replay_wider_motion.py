"""Rebuild the wider-motion tours and compare full and six-update panorama sampling."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

CANVASES = {
    "ghibli-tea-valley": "cyl-3x1-tall-s1-vista-shape.json",
    "anime-indigo-lane": "cyl-3x1-tall-s1-shape.json",
    "meadow": "cyl-3x1-tall-s1-shape.json",
}
CASES = ("native", "karras6", "masked6", "distilled6")
LCM_CASE = "lcm6"
BASE_POSES = [(0, 2, 0), (0, -2, 0), (0, 4, 0), (0, -4, 0),
              (-3, 1.2, 25), (-3, -1.2, -25), (-4, 0, 0), (2, 1, 15), (2, -1, -15)]
FORWARD_POSES = [(4, 0, 0), (6, 0, 0), (8, 0, 0), (10, 0, 0), (5, .8, 15), (5, -.8, -15)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pose_arguments(scene, wide_tour):
    turns = [pose for pose in wide_tour["paths"][scene] if abs(pose[2]) == 35]
    near_tea = [(2, 0, 0)] if scene == "ghibli-tea-valley" else []
    return ["--pose=" + ",".join(f"{v:g}" for v in pose)
            for pose in BASE_POSES + turns + near_tea + FORWARD_POSES]


def invoke(command, env, log):
    print(f"{log.parent} / {log.stem}", flush=True)
    started = perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return perf_counter() - started


def replay(args, scene, case, env, tour):
    source = args.source
    study = source / "experiments" / "fast_gen"
    run = args.output / scene / case
    run.mkdir(parents=True, exist_ok=True)
    config = source / "inputs" / "unified-scene.json"
    canvas = source / "inputs" / "canvas" / CANVASES[scene]
    common = ["--input", str(config), "--scene", scene, "--sdxl", str(args.sdxl), "--depth", str(args.depth)]
    launcher = [sys.executable, "-u"]
    cuda = [*launcher, str(args.cuda_bootstrap)] if args.cuda_bootstrap else launcher
    build = run / "build"
    if case == "native":
        command = [*launcher, str(source / "run_unified_scene.py"), *common, "--canvas", str(canvas),
                   "--output", str(build)]
        if args.cuda_bootstrap:
            command.extend(("--python-bootstrap", str(args.cuda_bootstrap)))
        generated = build / scene
    else:
        command = [*launcher, str(study / "run.py"), "--source", str(source), *common, "--canvas", str(canvas),
                   "--steps", "6", "--output", str(build)]
        if case == LCM_CASE:
            adapter = args.lcm_adapter or study / "weights" / "wider-lcm-six.safetensors"
            command.extend(("--solver", "lcm-wider", "--adapter", str(adapter)))
        else:
            command.append("--record-latents")
        if args.cuda_bootstrap:
            command.extend(("--cuda-bootstrap", str(args.cuda_bootstrap)))
        if case == "masked6":
            command.extend(("--teacher-indices", "0", "2", "6", "8", "12", "17", "--masked-restart",
                            "--adapter", str(study / "weights" / "six-step-mse-rgb.safetensors")))
        if case == "distilled6":
            adapter = args.distilled_adapter or study / "weights" / "wider-30-to-6-mse-rgb.safetensors"
            command.extend(("--adapter", str(adapter)))
        generated = build / scene / "6" / scene
    elapsed = {"generation": invoke(command, env, run / "generation.log")}

    fill = run / "fill"
    lift = read_json(canvas)["lift"]
    elapsed["fill"] = invoke(
        [*cuda, str(source / "fill_disocclusion.py"), *common, "--world", str(generated / "world.npz"),
         "--output", str(fill), "--lift", json.dumps(lift), *pose_arguments(scene, tour)],
        env, run / "fill.log",
    )
    for name in ("wide", "forward"):
        elapsed[name + "_tour"] = invoke(
            [*cuda, str(source / "render_candidate_tour.py"),
             "--input", str(source / "inputs" / f"{name}-tour.json"), "--scene", scene,
             "--world", str(fill / "world.npz"), "--output", str(run / name)],
            env, run / f"{name}.log",
        )
    elapsed["envelope"] = invoke(
        [*cuda, str(source / "motion_envelope.py"), "--world", f"{scene}={fill / 'world.npz'}",
         "--output", str(run / "envelope")],
        env, run / "envelope.log",
    )
    record = {"scene": scene, "case": case, "canvas": canvas.name, "seconds": elapsed,
              "build_report": str((generated / "report.json").relative_to(run))}
    (run / "replay.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sdxl", "depth", "output", "cuda-bootstrap"):
        parser.add_argument("--" + name, required=name != "cuda-bootstrap", type=lambda path: Path(path).resolve())
    parser.add_argument("--distilled-adapter", type=lambda path: Path(path).resolve())
    parser.add_argument("--lcm-adapter", type=lambda path: Path(path).resolve())
    parser.add_argument("--source", type=lambda path: Path(path).resolve(), default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scene", choices=tuple(CANVASES), action="append")
    parser.add_argument("--case", choices=(*CASES, LCM_CASE), action="append")
    args = parser.parse_args()
    env = os.environ.copy()
    paths = [str(args.source), str(args.source / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    tour = read_json(args.source / "inputs" / "wide-tour.json")
    for scene in args.scene or CANVASES:
        for case in args.case or CASES:
            replay(args, scene, case, env, tour)


if __name__ == "__main__":
    main()

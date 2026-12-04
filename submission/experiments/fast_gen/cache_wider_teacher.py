"""Cache native 30-update wider-motion SDXL targets from the team prompt split."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from cache_teacher import observe_inputs
from compare import read
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import nearest, smoothstep
from reconstruction.scene_io import checksum, write_record
from stage import fixed_start_scheduler, instrument
import synchronized_scene as native


TEACHER_UPDATES = 30
STUDENT_UPDATES = 6


def student_schedule(pipe, settings):
    schedule = {}
    scheduler = fixed_start_scheduler(native.EulerDiscreteScheduler, settings["steps"], 1., schedule, None, "euler")
    scheduler = scheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    scheduler.set_timesteps(STUDENT_UPDATES, device="cuda")
    scheduler.set_begin_index(0)
    return schedule


def cache_sample(pipe, row, data, settings, schedule, anchor_dtype, folder, *, check_native):
    start = perf_counter()
    scene = data["build"] | row
    cfg = settings | {"seed": row["outpaint_seed"]}
    pipe.vae.disable_tiling()
    pipe.vae.to(dtype=anchor_dtype)
    anchor = native.sample(pipe, scene, row["seed"])
    anchor_seconds = perf_counter() - start
    width, height = cfg["size_px"]
    camera = native.panorama_camera((0, 0, 0), cfg | {"reference_size_px": scene["size_px"]})
    guide, exact, distance, _ = native.panorama_input(anchor, width, height, cfg["context_rim_px"],
                                                     camera.intrinsic[0, 0])
    outside = nearest(distance > 0)[0]
    scale = pipe.vae_scale_factor
    edit = F.max_pool2d(torch.from_numpy((~exact).astype("f4"))[None, None], scale, scale) > 0
    first = native.start_steps(cfg | {"steps": STUDENT_UPDATES}, exact, outside, scale, "cpu")
    if int(first[edit].min()) != 0:
        raise ValueError("The wider-motion canvas must start at full strength in its far region.")
    tensors = {}

    def trace(index, state, _epsilon, previous):
        if index == 0:
            tensors["initial"] = state.cpu()
        if index == TEACHER_UPDATES - 1:
            tensors["terminal"] = previous.cpu()

    folder.mkdir(parents=True, exist_ok=True)
    with observe_inputs(pipe, tensors), instrument(native, TEACHER_UPDATES, folder, trace_step=trace):
        raw, native_stats = native.outpaint(pipe, scene, cfg, guide, exact, outside)
    teacher = read(folder / "schedule.json")
    if (teacher["unet_calls"] != 3 * TEACHER_UPDATES
            or schedule["start_sigma"] != teacher["start_sigma"]
            or schedule["last_denoise_sigma"] != teacher["last_denoise_sigma"]):
        raise ValueError("Student and teacher did not use the expected 30/6 schedules and endpoint sigmas.")
    if check_native:
        pixels, stats = native.outpaint(pipe, scene, cfg, guide, exact, outside)
        if stats != native_stats or not np.array_equal(pixels, raw):
            raise ValueError("The cache changed the native 30-step output.")
    noise = torch.randn(tensors["guide"].shape, generator=torch.Generator("cpu").manual_seed(cfg["seed"]),
                        dtype=torch.float32)
    if not torch.equal(tensors["initial"], tensors["guide"] + teacher["start_sigma"] * noise):
        raise ValueError("The teacher start differed from the saved guide and noise.")
    tensors["terminal"] = torch.where(edit, tensors["terminal"], tensors["guide"])
    tensors.update(noise=noise, edit=edit, first_active=first)
    retain = smoothstep((distance - cfg["context_rim_px"] + 18.) / 23.)
    panorama = np.rint(retain[..., None] * guide + (1. - retain[..., None]) * raw).astype("u1")
    for name, image in (("anchor", anchor), ("panorama", panorama)):
        Image.fromarray(image).save(folder / f"{name}.png")
    cache = folder / "teacher.safetensors"
    scratch = cache.with_suffix(".tmp")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(scratch))
    scratch.replace(cache)
    return {
        "id": row["id"], "split": row["split"], "family": row["family"],
        "anchor_seed": row["seed"], "outpaint_seed": cfg["seed"], "anchor_seconds": anchor_seconds,
        "focal": float(camera.intrinsic[0, 0]), "vae_scale": scale, "teacher_schedule": teacher,
        "cache_sha256": checksum(cache), "anchor_sha256": checksum(folder / "anchor.png"),
        "panorama_sha256": checksum(folder / "panorama.png"), "native_30_parity_checked": check_native,
        "rollout_seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "settings", "canvas", "sdxl", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Cache only these first examples for the parity check.")
    args = parser.parse_args()
    started = perf_counter()
    manifest = read(args.manifest)
    rows = manifest["examples"]
    training = [row for row in rows if row["split"] == "train"]
    development = [row for row in rows if row["split"] == "dev"]
    if (len(training) != 32 or len(development) != 8 or len({r["id"] for r in rows}) != 40
            or set(manifest["locked_test"]) & {r["id"] for r in rows}
            or {r["family"] for r in training} & {r["family"] for r in development}):
        raise ValueError("Expected the team 32/8 split and separate locked demo scenes.")
    data = read(args.settings)
    cfg = data["synchronization"] | read(args.canvas)
    if (cfg["steps"] != TEACHER_UPDATES or cfg["projection"] != "cylinder"
            or cfg["tiles"] != [3, 1] or cfg["far_strength"] != 1.):
        raise ValueError("The teacher uses the released 30-step, full-strength, three-tile cylinder.")
    provenance = {
        "manifest_sha256": checksum(args.manifest), "recipe_sha256": checksum(args.settings),
        "canvas_sha256": checksum(args.canvas), "generator_sha256": checksum(Path(native.__file__)),
        "locked_test": manifest["locked_test"], "canvas_settings": cfg,
    }
    records = []
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output / "inputs.json"
    if meta.exists() and read(meta) != provenance:
        raise ValueError("This folder contains targets from another experiment.")
    write_record(meta, provenance)
    with torch.inference_mode(), MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_teacher"):
            pipe = native.load_pipeline(args.sdxl, "cuda")
            anchor_dtype = pipe.vae.dtype
            schedule = student_schedule(pipe, cfg)
        for index, row in enumerate(rows[:args.limit]):
            folder = args.output / row["id"]
            record_path = folder / "record.json"
            if record_path.exists():
                record = read(record_path)
                if checksum(folder / "teacher.safetensors") != record["cache_sha256"]:
                    raise ValueError(f"Changed cached state for {row['id']}.")
            else:
                with meter.measure(row["id"]):
                    record = cache_sample(pipe, row, data, cfg, schedule, anchor_dtype, folder, check_native=index == 0)
                write_record(record_path, record)
                print(f"{index + 1}/{len(rows)} teacher {row['id']} {record['rollout_seconds']:.2f}s", flush=True)
            records.append(record)
    write_record(args.output / "cache-report.json", provenance | {
        "records": records, "student_schedule": schedule, "elapsed_seconds": perf_counter() - started,
        "cache_generation_seconds": sum(r["rollout_seconds"] for r in records), "memory": meter.report(),
    })


if __name__ == "__main__":
    main()

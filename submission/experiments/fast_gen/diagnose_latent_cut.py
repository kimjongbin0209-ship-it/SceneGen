"""Replace one cached teacher state in the native four-step Euler panorama."""

import argparse
import gc
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from cache_teacher import POSITIONS
from compare_steps import gradient_error, psnr, read, rgb, view_metrics
from distill_lora import load_for_inference
from evaluate_lcm_dev import record_views
from probe_schedules import check_grid, masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.masks import smoothstep
from reconstruction.rendering import sheet, stable
from reconstruction.scene_io import checksum, write_record
from stage import digest, instrument
import synchronized_scene as native
from train_distillation import load_examples


GRID = POSITIONS[:-1]
CASES = {"euler4": None, **{f"replace-{index}": index for index in GRID[1:]}}
LABELS = {"teacher": "19 reference", "euler4": "4 Euler",
          **{name: f"Reset at {index}" for name, index in CASES.items() if index is not None}}
POSES = ("left", "right", "return")


def trace_latents(teacher, sigmas, edit, states, cut):
    def capture(index, latent):
        error = (latent - teacher[index]).masked_select(edit)
        states[str(index)] = {
            "sha256": digest(latent.cpu().numpy()),
            "editable_rmse_vp": float(error.square().mean().sqrt()) / sqrt(1 + sigmas[index] ** 2),
        }

    def trace(step, sample, _model_output, previous):
        index, following = POSITIONS[step:step + 2]
        capture(index, sample)
        if following == cut:
            previous.copy_(teacher[following])
        if following == POSITIONS[-1]:
            capture(following, torch.where(edit, previous, teacher[following]))

    return trace


def generate(args, rows, examples, settings, adapter_sha):
    pipe = native.load_pipeline(args.sdxl, "cuda")
    load_for_inference(pipe.unet, args.adapter)
    cfg = settings["synchronization"]
    for record, tensors in rows:
        key = record["id"]
        example = examples[key]
        if (example["seed"], example["outpaint_seed"]) != (record["anchor_seed"], record["outpaint_seed"]):
            raise ValueError(f"Cache seed changed for {key}.")
        cached = args.cache / key
        if checksum(cached / "panorama.png") != record["panorama_sha256"]:
            raise ValueError(f"Cached teacher image changed for {key}.")
        anchor = rgb(cached / "anchor.png")
        guide, exact, distance, _, _, _ = masks(anchor, cfg)
        rim = cfg["context_rim_px"]
        retain = smoothstep((distance - rim + 18.) / 23.)[..., None]
        scene = settings["build"] | example
        run_cfg = cfg | {"seed": example["outpaint_seed"]}
        reference = {i: tensors[f"state_{i}"].to("cuda") for i in POSITIONS}
        reference_hashes = {str(i): digest(tensors[f"state_{i}"].numpy()) for i in POSITIONS}
        sigmas = record["schedule"]["active_sigmas"]
        edit = tensors["edit"].to("cuda")
        normal = None
        for case, cut in CASES.items():
            output = args.output / key / case
            output.mkdir(parents=True, exist_ok=True)
            states = {}
            trace = trace_latents(reference, sigmas, edit, states, cut)
            with instrument(native, len(GRID), output, teacher_indices=list(GRID), trace_step=trace):
                raw, _ = native.outpaint(pipe, scene, run_cfg, guide, exact)
            schedule = read(output / "schedule.json") | {"adapter_sha256": adapter_sha}
            check_grid(schedule, record["schedule"], GRID)
            if set(states) != set(reference_hashes) or states["0"]["sha256"] != reference_hashes["0"]:
                raise ValueError(f"{key} {case} did not trace the shared start and all four updates.")
            if cut is None:
                normal = states
            elif (states[str(cut)]["sha256"] != reference_hashes[str(cut)]
                  or any(states[str(i)]["sha256"] != normal[str(i)]["sha256"] for i in GRID if i < cut)):
                raise ValueError(f"{key} {case} failed to isolate the teacher-state replacement.")
            canvas = np.rint(retain * guide + (1 - retain) * raw).astype("u1")
            protected = distance >= rim + 5
            if not np.array_equal(canvas[protected], guide[protected]):
                raise ValueError(f"{key} {case} changed the protected RGB core.")
            Image.fromarray(canvas).save(output / "panorama.png")
            write_record(output / "schedule.json", schedule)
            write_record(output / "sample.json", {
                "replace_teacher_index": cut, "latent_path": states, "teacher_latent_sha256": reference_hashes,
                "schedule": schedule,
            })
        print(f"Validated and sampled {key} in all {len(CASES)} conditions", flush=True)


def evaluate(args, rows, settings, cases=CASES, labels=LABELS):
    renderer = Renderer(160)
    depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
    cfg = settings["synchronization"]
    evidence = {}
    for record, _ in rows:
        key = record["id"]
        cached, output = args.cache / key, args.output / key
        teacher = rgb(cached / "panorama.png")
        anchor = rgb(cached / "anchor.png")
        _, exact, _, placement, outside, band = masks(anchor, cfg)
        anchor_z, _ = depth.estimate(anchor)
        images = {"teacher": teacher, **{case: rgb(output / case / "panorama.png") for case in cases}}
        renders = {case: record_views(renderer, depth, image, settings, anchor_z, exact, placement)
                   for case, image in images.items()}
        reference = renders["teacher"][1]
        valid = {pose: stable(reference[pose]) for pose in POSES}
        shared = {pose: np.logical_and.reduce([stable(views[pose]) for _, views in renders.values()])
                  for pose in POSES}
        if any(not mask.any() for mask in shared.values()):
            raise ValueError(f"{key} lacks common stable depth in a comparison camera.")
        quality = {}
        for case, (gain, views) in renders.items():
            poses = {}
            for pose in POSES:
                mask = shared[pose]
                error = abs(views[pose].depth[mask] / reference[pose].depth[mask] - 1)
                poses[pose] = view_metrics(views[pose], reference[pose], valid[pose]) | {
                    "fixed_support_depth_absrel": float(error.mean()),
                    "fixed_support_fraction": float(mask.mean()),
                }
            details = read(output / case / "sample.json") if case != "teacher" else {}
            quality[case] = details | {
                "depth_scale": gain, "views": poses,
                "editable_psnr_db": psnr(images[case], teacher, ~exact),
                "outside_psnr_db": psnr(images[case], teacher, outside),
                "blend_gradient_mae_8bit": gradient_error(images[case], teacher, band),
            }
        sheet([(f"{pose.title()} | {labels[case]}", views[pose].rgb)
               for pose in POSES for case, (_, views) in renders.items()],
              output / "matched-views.jpg", columns=len(images), cell=(560, 315))
        _, left = placement
        mid = teacher.shape[0] // 2
        edges = {"Left": left + cfg["context_rim_px"], "Right": left + anchor.shape[1] - cfg["context_rim_px"]}
        sheet([(f"{side} | {labels[case]}", image[mid-180:mid+180, edge-180:edge+180])
               for side, edge in edges.items() for case, image in images.items()],
              output / "blend-details.jpg", columns=len(images), cell=(360, 360))
        evidence[key] = {"scene": key, "family": record["family"], "anchor_seed": record["anchor_seed"],
                         "outpaint_seed": record["outpaint_seed"], "teacher_cache_sha256": record["cache_sha256"],
                         "anchor_sha256": checksum(cached / "anchor.png"), "conditions": quality}
        write_record(output / "measurements.json", evidence[key])
        print(f"Evaluated {key} with identical left, right and return cameras", flush=True)
    return evidence, depth.info


def summarize(evidence):
    scores = {}
    normal = [record["conditions"]["euler4"]["views"]["return"]["depth_absrel"]
              for record in evidence.values()]
    for case in CASES:
        rows = [record["conditions"][case] for record in evidence.values()]
        errors = [row["views"]["return"]["depth_absrel"] for row in rows]
        if any(error is None or not isfinite(error) for error in errors):
            raise ValueError(f"{case} lacked stable shared return depth.")
        average_psnr = mean(float(row["editable_psnr_db"]) for row in rows)
        scores[case] = {
            "count": len(rows), "replace_teacher_index": CASES[case],
            "mean_editable_psnr_db": average_psnr if isfinite(average_psnr) else "inf",
            "mean_blend_gradient_mae_8bit": mean(row["blend_gradient_mae_8bit"] for row in rows),
            "mean_depth_absrel": {pose: mean(row["views"][pose]["depth_absrel"] for row in rows) for pose in POSES},
            "mean_fixed_support_absrel": {
                pose: mean(row["views"][pose]["fixed_support_depth_absrel"] for row in rows) for pose in POSES
            },
            "median_return_depth_absrel": median(errors), "worst_return_depth_absrel": max(errors),
            "return_sample_wins": sum(error < base for error, base in zip(errors, normal, strict=True)),
            "min_coverage": min(row["views"][pose]["coverage"] for row in rows for pose in POSES),
            "mean_final_latent_rmse": mean(row["latent_path"]["19"]["editable_rmse_vp"] for row in rows),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sdxl", "depth", "cache", "manifest", "adapter", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(4)
    input_path = args.source / "inputs" / "unified-scene.json"
    settings = read(input_path)
    rows, manifest_sha = load_examples(args.cache, "dev")
    examples = {row["id"]: row for row in read(args.manifest)["examples"] if row["split"] == "dev"}
    adapter_sha = checksum(args.adapter)
    trained = read(args.adapter.parent / "training.json")
    if (len(rows) != 8 or {record["id"] for record, _ in rows} != examples.keys()
            or manifest_sha != checksum(args.manifest) or trained["settings"]["manifest_sha256"] != manifest_sha
            or trained["settings"]["objective"] != "endpoint" or trained["settings"]["updates"] != 500
            or trained["status"] != "completed" or adapter_sha != trained["adapter_sha256"]):
        raise ValueError("Expected the existing eight development inputs and 500-update endpoint adapter.")
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        with meter.measure("four_step_sampling"):
            generate(args, rows, examples, settings, adapter_sha)
        gc.collect()
        torch.cuda.empty_cache()
        with meter.measure("depth_and_cameras"):
            evidence, depth = evaluate(args, rows, settings)
    write_record(args.output / "summary.json", {
        "teacher_indices": POSITIONS, "scene_order": list(evidence), "conditions": summarize(evidence),
        "return_depth_absrel_by_scene": {
            key: {case: quality["views"]["return"]["depth_absrel"] for case, quality in row["conditions"].items()}
            for key, row in evidence.items()
        },
        "view_ids": POSES, "camera_route": settings["build"]["route"],
        "manifest_sha256": manifest_sha, "adapter_sha256": adapter_sha, "depth": depth,
        "native_code_sha256": checksum(native.__file__), "scene_settings_sha256": checksum(input_path),
        "wall_seconds": perf_counter() - start, "vram": meter.report(),
    })


if __name__ == "__main__":
    main()

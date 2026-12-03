"""Compare same-area teacher replacements at the verified three-step handoff."""

import argparse
import gc
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from compare_steps import read, rgb
from diagnose_latent_cut import evaluate
from distill_lora import load_for_inference
from lcm_sampling import decode_panorama
from probe_schedules import check_grid, masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import smoothstep
from reconstruction.rendering import sheet
from reconstruction.scene_io import checksum, write_record
from stage import digest
import synchronized_scene as native
from train_distillation import SharedPrediction, load_examples
from train_rollout import END, GRID, HANDOFF, LATE, suffix


SCENES = ("paris-boulevard-photo-0", "times-square-photo-0")
CASES = ("control", "seam", "far", "full")
LABELS = {"teacher": "19-step reference", "control": "C0 | intact",
          "seam": "23px seam", "far": "Same area outward", "full": "Full edit"}
OUTWARD_PIXELS = 128
SEAM_RECOVERY_MIN = 0.5


def pool_mask(pixels, scale):
    height, width = pixels.shape
    return pixels.reshape(height // scale, scale, width // scale, scale).any(axis=(1, 3))


def select_masks(band, placement, anchor, edit, scale):
    top, left = placement
    height, width = anchor.shape[:2]
    y, x = np.ogrid[:band.shape[0], :band.shape[1]]
    left_distance = x - left
    right_distance = left + width - 1 - x
    vertical_distance = np.minimum(y - top, top + height - 1 - y)
    # Use the parts of the blend band nearest the two vertical anchor sides.
    proposed = (
        band & (left_distance < right_distance) & (left_distance < vertical_distance),
        band & (right_distance < left_distance) & (right_distance < vertical_distance),
    )
    if OUTWARD_PIXELS % scale != 0:
        raise ValueError("The outward RGB distance must be an integer number of latent cells.")
    step = OUTWARD_PIXELS // scale
    seam, far = np.zeros_like(edit), np.zeros_like(edit)
    sides = {}
    for side, sign, pixels in zip(("left", "right"), (-1, 1), proposed, strict=True):
        rows, columns = np.nonzero(pool_mask(pixels, scale) & edit)
        targets = columns + sign * step
        valid = (targets >= 0) & (targets < edit.shape[1])
        rows, columns, targets = rows[valid], columns[valid], targets[valid]
        paired = edit[rows, targets]
        rows, columns, targets = rows[paired], columns[paired], targets[paired]
        if not rows.size:
            raise ValueError(f"The {side} band has no paired editable cells.")
        seam[rows, columns] = True
        far[rows, targets] = True
        sides[side] = int(rows.size)
    if seam.sum() != far.sum() or seam.sum() != sum(sides.values()) or (seam & far).any():
        raise ValueError("The two translated masks must have equal area and no overlap.")
    return {"control": np.zeros_like(edit), "seam": seam, "far": far, "full": edit}, sides


def sample_scene(args, pipe, row, tensors, settings, index):
    key = row["id"]
    source_scene = args.cache / key
    prior = next(pair for pair in index["pairs"] if pair["scene"] == key and pair["repeat"] == 1)
    archived = args.rollout / "inference" / "repeat-1" / "c0" / key / str(len(GRID)) / key
    schedule = read(archived / "schedule.json")
    previous_report = read(archived / "report.json")
    check_grid(schedule, row["schedule"], GRID)
    if (schedule["captured_index"] != HANDOFF or schedule["adapter_sha256"] != index["hashes"]["endpoint"]
            or schedule["prefix_adapter_sha256"] != index["prefix_hashes"]["c0"]
            or previous_report["settings_sha256"] != prior["settings_sha256"]
            or previous_report["source_code_sha256"] != index["hashes"]["source"]
            or checksum(source_scene / "anchor.png") != previous_report["anchor_sha256"]
            or checksum(source_scene / "panorama.png") != row["panorama_sha256"]):
        raise ValueError(f"{key} does not match the archived C0 and 19-step inputs.")
    anchor = rgb(source_scene / "anchor.png")
    control_image = rgb(archived / "panorama.png")
    whole_image = rgb(args.full_reset / key / "replace-12" / "panorama.png")
    cfg = settings["synchronization"]
    guide, exact, distance, placement, _, band = masks(anchor, cfg)
    state_array = np.load(archived / "captured-latent.npy", allow_pickle=False)
    if (schedule["guide_sha256"] != digest(guide) or schedule["protected_mask_sha256"] != digest(exact)
            or schedule["initial_noise_sha256"] != digest(tensors["noise"].numpy())
            or schedule["captured_latent_sha256"] != digest(state_array)):
        raise ValueError(f"{key} changed the guide, noise, mask or cached handoff.")
    scale = row["vae_scale"]
    edit = tensors["edit"].numpy()[0, 0]
    if not np.array_equal(pool_mask(~exact, scale), edit):
        raise ValueError("The cached editable mask differs from native max pooling.")
    region_masks, sides = select_masks(band, placement, anchor, edit, scale)

    data = args.output / key
    data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data / "replacement-masks.npz", **region_masks)
    overlays = []
    for case, color in (("seam", (0, 212, 255)), ("far", (255, 163, 39))):
        region = region_masks[case].repeat(scale, axis=0).repeat(scale, axis=1)
        image = control_image.copy()
        image[region] = np.rint(.25 * image[region] + .75 * np.array(color)).astype("u1")
        overlays.append((f"{LABELS[case]} | {region_masks[case].sum()} cells", image))
    sheet(overlays, data / "replacement-masks.jpg", columns=2, cell=(896, 384))

    state = torch.from_numpy(state_array).to("cuda")
    model = SharedPrediction(pipe.unet, row, tensors, "joint")
    target = model.state(HANDOFF)
    fixed_mask = ~model.tensors["edit"]
    if (state.shape != target.shape or state.dtype != target.dtype
            or not torch.equal(state.masked_select(fixed_mask), target.masked_select(fixed_mask))):
        raise ValueError(f"{key} changed its protected latent cells.")
    residual = (target - state).square()
    energy = float(residual.masked_select(model.tensors["edit"]).sum())
    rim = cfg["context_rim_px"]
    retain = smoothstep((distance - rim + 18.) / 23.)[..., None]
    core = distance >= rim + 5
    for case in CASES:
        region = torch.from_numpy(region_masks[case]).to("cuda")[None, None]
        replaced = torch.where(region, target, state)
        if not torch.equal(replaced.masked_select(~region), state.masked_select(~region)):
            raise ValueError("A non-selected latent cell changed.")
        start = perf_counter()
        before = model.calls["ema_target"]
        middle, final = suffix(model, replaced)
        calls = model.calls["ema_target"] - before
        if calls != 4:
            raise ValueError("Expected two frozen updates over two crops each.")
        raw = np.asarray(pipe.image_processor.postprocess(decode_panorama(pipe.vae, final), output_type="pil")[0])
        canvas = np.rint(retain * guide + (1 - retain) * raw).astype("u1")
        if not np.array_equal(canvas[core], guide[core]):
            raise ValueError("The protected RGB core changed.")
        if case in ("control", "full"):
            archived_image = control_image if case == "control" else whole_image
            if not np.array_equal(canvas, archived_image):
                count = np.count_nonzero(np.any(canvas != archived_image, axis=-1))
                raise ValueError(f"{key} {case} differs from the archived panorama at {count} pixels.")
        dest = data / case
        dest.mkdir(exist_ok=True)
        Image.fromarray(canvas).save(dest / "panorama.png")
        outputs = {str(i): {"sha256": digest(z.cpu().numpy()),
                            "editable_rmse_vp": sqrt(float(model.mse(z, model.state(i))) / (1 + model.sigmas[i] ** 2))}
                   for i, z in ((HANDOFF, replaced), (LATE, middle), (END, final))}
        cells = int(region_masks[case].sum())
        selected_energy = float(residual.masked_select(region).sum())
        write_record(dest / "sample.json", {
            "input_handoff_sha256": schedule["captured_latent_sha256"],
            "region_sha256": digest(region_masks[case]), "region_cells": cells,
            "region_fraction_editable": cells / int(edit.sum()),
            "latent_rmse_in_replacement_before": sqrt(selected_energy / (state.shape[1] * cells)) if cells else None,
            "original_error_energy_fraction": selected_energy / energy,
            "latent_path": outputs, "suffix_unet_calls": calls, "protected_rgb_verified": True,
            "archived_panorama_exact": case in ("control", "full"), "seconds": perf_counter() - start,
        })
        print(f"{key} | {case} | {cells} selected cells | {calls} U-Net calls", flush=True)
    return {"per_side_cells_each_partial": sides, "editable_cells": int(edit.sum()),
            "base_handoff_sha256": schedule["captured_latent_sha256"],
            "teacher_handoff_sha256": digest(tensors[f"state_{HANDOFF}"].numpy())}


def recovery(quality):
    errors = {case: quality[case]["views"]["return"]["fixed_support_depth_absrel"] for case in CASES}
    full_gain = errors["control"] - errors["full"]
    fractions = {case: (errors["control"] - errors[case]) / full_gain if full_gain > 0 else None
                 for case in ("seam", "far")}
    seam, far = fractions["seam"], fractions["far"]
    return {"common_return_depth_absrel": errors, "full_gain": full_gain, "fraction_of_full_gain": fractions,
            "seam_meets_gate": seam is not None and seam > far and seam >= SEAM_RECOVERY_MIN}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sdxl", "depth", "cache", "adapter", "rollout", "full-reset", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(4)
    config_path = args.source / "inputs" / "unified-scene.json"
    settings = read(config_path)
    cache_rows, manifest_sha = load_examples(args.cache, "dev")
    selected = {row["id"]: (row, tensors) for row, tensors in cache_rows if row["id"] in SCENES}
    if selected.keys() != set(SCENES):
        raise ValueError("Expected the two preselected development scenes.")
    rows = [selected[key] for key in SCENES]
    index = read(args.rollout / "inference" / "index.json")
    if (index["hashes"]["manifest"] != manifest_sha or index["hashes"]["endpoint"] != checksum(args.adapter)
            or index["hashes"]["source"] != checksum(args.source / "synchronized_scene.py")):
        raise ValueError("The archived run uses different model weights, inputs or generator code.")
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        with meter.measure("cached_suffix_sampling"):
            pipe = native.load_pipeline(args.sdxl, "cuda")
            load_for_inference(pipe.unet, args.adapter)
            pipe.vae.enable_tiling()
            pipe.vae.to(torch.float32)
            masks_report = {row["id"]: sample_scene(args, pipe, row, tensors, settings, index)
                            for row, tensors in rows}
            del pipe
        gc.collect()
        torch.cuda.empty_cache()
        with meter.measure("depth_and_cameras"):
            evidence, depth = evaluate(args, rows, settings, cases=CASES, labels=LABELS)
    gains = {key: recovery(entry["conditions"]) for key, entry in evidence.items()}
    write_record(args.output / "summary.json", {
        "scenes": list(SCENES), "suffix": [HANDOFF, LATE, END], "outward_px": OUTWARD_PIXELS,
        "masks": masks_report, "recovery": gains, "seam_recovery_minimum_fraction": SEAM_RECOVERY_MIN,
        "seam_meets_gate_on_both": all(row["seam_meets_gate"] for row in gains.values()),
        "fixed_support_return_fraction": {key: entry["conditions"]["control"]["views"]["return"]["fixed_support_fraction"]
                                          for key, entry in evidence.items()},
        "source_sha256": index["hashes"]["source"], "settings_sha256": checksum(config_path),
        "manifest_sha256": manifest_sha, "suffix_adapter_sha256": checksum(args.adapter),
        "prefix_adapter_sha256": index["prefix_hashes"]["c0"],
        "rollout_input": str(args.rollout), "full_reset_input": str(args.full_reset),
        "depth": depth, "wall_seconds": perf_counter() - started, "vram": meter.report(),
    })


if __name__ == "__main__":
    main()

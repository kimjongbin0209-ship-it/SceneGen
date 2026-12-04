"""Audit matched ROI ablations and choose one compact condition before replaying demos."""

import argparse
from pathlib import Path
import shutil
from statistics import mean, median
from time import time_ns

import numpy as np
from PIL import Image, ImageDraw
from safetensors.numpy import load_file
import torch

from compare_steps import read, rgb
from evaluate_masked_detail import DETAIL_REGIONS
from evaluate_six_steps import audit, config_path, inputs as six_inputs, render_metrics, run_paths, summarize, timing_pairs
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.rendering import sheet
from reconstruction.scene_io import checksum, write_record
from roi_policy import CONTEXT, CONTROL, CORE, CROP, FULL
from roi_stage import GRID
from run import run_scene

BASE = "masked-rgb6"
PROPOSAL = "prefix-only"
ARCHIVED = ("teacher", "karras12", PROPOSAL)
ARMS = (CROP, CONTROL, FULL, BASE)
SHORT = (CROP, CONTROL)
LABELS = {
    "teacher": "19 teacher", "karras12": "12 Karras", PROPOSAL: "5 proposal", BASE: "6 masked",
    CONTROL: "Geometry crop", CROP: "Learned crop", FULL: "Learned / full input",
}
REVERSE = ("times-square-photo-0", "paris-boulevard-photo-1")


def studies(args):
    prior = argparse.Namespace(**(vars(args) | {"batch": args.prior}))
    reference = argparse.Namespace(**(vars(args) | {"batch": args.masked}))
    proposal = argparse.Namespace(**(vars(args) | {"batch": args.residual}))
    _, records, settings, saved, hashes = six_inputs(prior)
    archived = read(reference.batch / "inference" / "index.json")
    earlier = read(proposal.batch / "inference" / "index.json")
    weights = args.batch / "policy" / "error-predictor.safetensors"
    policy_path = weights.with_name("training.json")
    policy = read(policy_path)
    adapter = saved["mse-rgb"]
    adapter_sha = checksum(adapter)
    if (policy["weights_sha256"] != checksum(weights)
            or policy["source"]["prefix_adapter_sha256"] != adapter_sha
            or policy["prefix_cache_sha256"] != checksum(args.residual / "prefix-cache" / "index.json")
            or policy["source"]["source_sha256"] != hashes["source"]
            or archived["hashes"]["manifest"] != earlier["hashes"]["manifest"]
            or earlier["hashes"]["manifest"] != hashes["manifest"]
            or archived["hashes"]["adapters"][BASE] != adapter_sha
            or earlier["hashes"]["adapters"][PROPOSAL] != adapter_sha):
        raise ValueError("The prior student, learned masks and archived controls do not match.")
    configs = {row["scene"]: row["config_sha256"] for row in archived["pairs"] if row["repeat"] == 1}
    if configs.keys() != records.keys() or set(records).intersection(policy["trained_ids"]):
        raise ValueError("Expected the original eight development scenes, disjoint from predictor training.")
    hashes["adapters"].update(dict.fromkeys(ARMS + (PROPOSAL,), adapter_sha))
    hashes.update(policy=checksum(weights), training=checksum(policy_path),
                  reference_index=checksum(reference.batch / "inference" / "index.json"),
                  proposal_index=checksum(proposal.batch / "inference" / "index.json"),
                  evaluator=checksum(Path(__file__)), stage=checksum(Path(__file__).with_name("roi_stage.py")))
    return prior, reference, proposal, records, settings, configs, adapter, weights, hashes


def options(args, cfg, adapter, weights, arm, output):
    return argparse.Namespace(
        source=args.source, input=cfg, sdxl=args.sdxl, depth=args.depth, cuda_bootstrap=args.cuda_bootstrap,
        depth_backend="da2", solver="euler", adapter=adapter, prefix_adapter=None, capture_index=None,
        renoise_bank=0, teacher_indices=GRID, record_latents=True, masked_restart=True,
        roi_mode=None if arm == BASE else arm, roi_weights=weights if arm in (CROP, FULL) else None,
        output=output,
    )


def generate_one(args, cfg, adapter, weights, arm, scene, repeat):
    run, result = run_paths(args.batch, repeat, arm, scene, steps=6)
    if ((run / "timing.json").is_file() and (result / "report.json").is_file()
            and read(run / "timing.json")["exit_code"] == 0):
        return
    if run.exists():
        retry = args.batch / "retries" / f"{scene}-{arm}-{repeat}-{time_ns()}"
        retry.parent.mkdir(exist_ok=True)
        run.rename(retry)
    destination = args.batch / "inference" / f"repeat-{repeat}" / arm
    if not run_scene(options(args, cfg, adapter, weights, arm, destination), scene, 6):
        raise RuntimeError(f"Generation failed. See {run / 'pipeline.log'}.")


def validate_one(item, trace, mode, base, proposal_hash, weights_sha, shape):
    schedule = item["schedule"]
    details = schedule["roi_terminal"]
    expected = [2, 4, CONTEXT, CONTEXT] if mode != FULL else [2, 4, shape[0], shape[1]]
    if (schedule["shared_input_latents_sha256"] != base["schedule"]["shared_input_latents_sha256"]
            or schedule["masked_restart"] != base["schedule"]["masked_restart"]
            or schedule["first_crop_unet_inputs_sha256"] != base["schedule"]["first_crop_unet_inputs_sha256"]
            or item["depth"] != base["depth"] or details["mode"] != mode
            or details["weights_sha256"] != (weights_sha if mode in (FULL, CROP) else None)
            or details["proposal_sha256"] != proposal_hash or not details["latent_outside_equal"]
            or details["updated_cells"] != 2 * CORE**2 or details["core_side_latent"] != CORE
            or details["unet_input_shapes"] != [expected, expected] or details["trace_sha256"] != checksum(trace)):
        raise ValueError(f"{mode} changed the frozen input, geometry, mask budget or true U-Net shapes.")


def check_group(items, paths, original, proposal, record, hashes):
    base = items[BASE]
    for field in ("world_sha256", "panorama_sha256", "path_coverage"):
        if base[field] != original[field]:
            raise ValueError(f"The fresh native six-step control changed its {field}.")
    shape = (record["resolution_px"][1] // record["vae_scale"], record["tile_px"] // record["vae_scale"])
    proposal_hash = proposal["schedule"]["residual_terminal"]["proposal_sha256"]
    for mode in ARMS[:-1]:
        validate_one(items[mode], paths[mode] / "roi-trace.npz", mode, base, proposal_hash, hashes["policy"], shape)
    full, crop, control = (items[mode]["schedule"]["roi_terminal"] for mode in (FULL, CROP, CONTROL))
    if (full["mask_sha256"] != crop["mask_sha256"] or full["core_yx_latent"] != crop["core_yx_latent"]
            or control["alpha_weight_sum"] != crop["alpha_weight_sum"]):
        raise ValueError("The shape and selection comparisons must use matching update weights and area.")


def draw_regions(image, details, score=None):
    panel = Image.fromarray(image)
    if score is not None:
        low, high = np.quantile(score, (.05, .95))
        norm = (score - low) / max(high - low, 1e-8)
        heat = Image.fromarray(np.uint8(np.clip(norm, 0, 1) * 160)).resize(panel.size, Image.Resampling.BILINEAR)
        panel.paste(Image.new("RGB", panel.size, (255, 50, 40)), mask=heat)
    draw = ImageDraw.Draw(panel)
    scale = details["vae_scale"]
    for (y, x), shape in zip(details["unet_crop_yx_latent"], details["unet_input_shapes"], strict=True):
        draw.rectangle((x * scale, y * scale, (x + shape[3]) * scale - 1, (y + shape[2]) * scale - 1),
                       outline="#30d8f0", width=5)
    for y, x in details["core_yx_latent"]:
        draw.rectangle((x * scale, y * scale, (x + CORE) * scale - 1, (y + CORE) * scale - 1),
                       outline="#ffc84f", width=5)
    return np.asarray(panel)


def spatial_scores(args, scene, record, paths, timing, directory):
    source = args.cache / scene / "teacher.safetensors"
    if checksum(source) != record["cache_sha256"]:
        raise ValueError("The evaluation-only target changed.")
    frozen = load_file(str(source))
    original = rgb(paths[PROPOSAL] / "panorama.png")
    localization = {}
    panels = [("Five-update proposal", original)]
    for name in (CONTROL, CROP, FULL):
        with np.load(paths[name] / "roi-trace.npz", allow_pickle=False) as trace:
            alpha = trace["alpha"].squeeze()
            estimated = trace["error_score"].squeeze() if "error_score" in trace else None
            observed = ((trace["proposal"] - frozen["state_19"])**2).mean(axis=1).squeeze()
        valid = frozen["edit"].squeeze().astype(bool)
        active = alpha > 0
        if np.any(active & ~valid) or not (observed[valid].sum() > 0):
            raise ValueError("The ROI must stay in the editable latent support.")
        scale = timing[name]["schedule"]["roi_terminal"]["vae_scale"]
        pixel_mask = np.repeat(np.repeat(active, scale, axis=0), scale, axis=1)
        changed = np.abs(rgb(paths[name] / "panorama.png").astype("f4") - original)
        z = timing[name]["schedule"]["roi_terminal"]
        localization[name] = {
            "selected_true_error_fraction": float(observed[active].sum() / observed[valid].sum()),
            "editable_latent_fraction": float(active.sum() / valid.sum()),
            "outside_mask_rgb_mae_8bit": float(changed[~pixel_mask].mean()),
            "outside_mask_rgb_changed_fraction": float(np.any(changed[~pixel_mask] != 0, axis=-1).mean()),
        }
        if name != FULL:
            panels.append((f"{LABELS[name]} | core / context", draw_regions(original, z, estimated)))
    sheet(panels, directory / "region-selection.jpg", cell=(768, 329), columns=1)
    return localization


def run_development(args, renderer=None, meter=None):
    prior, archived, proposal, records, settings, configs, adapter, weights, hashes = studies(args)
    (args.batch / "inputs").mkdir(exist_ok=True)
    evidence = args.batch / "evidence"
    if args.score:
        evidence.mkdir(exist_ok=True)
    groups, reports = [], []
    order = [REVERSE[0], *(name for name in records if name != REVERSE[0])]
    for offset, scene in enumerate(order):
        row = records[scene]
        cfg = config_path(args.batch, scene)
        original_cfg = config_path(archived.batch, scene)
        if checksum(original_cfg) != configs[scene]:
            raise ValueError(f"The archived camera or input for {scene} changed.")
        if not cfg.exists() and not args.score:
            shutil.copyfile(original_cfg, cfg)
        if checksum(cfg) != configs[scene]:
            raise ValueError(f"The camera or input changed for {scene}.")
        base = audit(archived, cfg, row, 1, BASE, hashes, steps=6)
        initial = audit(proposal, cfg, row, 1, PROPOSAL, hashes, steps=5, teacher_indices=GRID[:-1])
        rotation = offset % len(ARMS)
        forward = ARMS[rotation:] + ARMS[:rotation]
        orders = (forward, forward[::-1]) if scene in REVERSE else (forward,)
        timings, paths = {}, {}
        for repeat, cases in enumerate(orders, 1):
            items = {}
            dirs = {}
            for case in cases:
                if not args.score:
                    generate_one(args, cfg, adapter, weights, case, scene, repeat)
                items[case] = audit(args, cfg, row, repeat, case, hashes, steps=6)
                dirs[case] = run_paths(args.batch, repeat, case, scene, steps=6)[1]
            check_group(items, dirs, base, initial, row, hashes)
            timings[repeat] = {"order": list(cases), "conditions": items}
            if repeat == 1:
                paths.update(dirs)
            groups.append({"scene": scene, "repeat": repeat, "order": list(cases), "config_sha256": configs[scene]})
            if not args.score:
                write_record(args.batch / "inference" / "index.json", {"hashes": hashes, "pairs": groups})
                print(f"Validated {scene} pair group {repeat}", flush=True)
        if args.score:
            if 2 in timings:
                for case in ARMS:
                    one, two = [timings[r]["conditions"][case] for r in (1, 2)]
                    if any(one[k] != two[k] for k in ("panorama_sha256", "world_sha256", "path_coverage")):
                        raise ValueError(f"The reversed execution changed {scene}/{case}.")
            development_case(args, prior, proposal, scene, row, cfg, initial, paths, timings, settings, hashes,
                             renderer, meter, evidence, reports)
    if args.score:
        if read(args.batch / "inference" / "index.json") != {"hashes": hashes, "pairs": groups}:
            raise ValueError("The recorded pair index differs from the development comparison.")
        save_summary(args.batch, reports, hashes)


def development_case(args, prior, proposal, scene, row, cfg, initial, paths, timings, settings, hashes,
                     renderer, meter, evidence, reports):
    past = {case: audit(prior, cfg, row, 1, case, hashes) for case in ARCHIVED[:2]} | {PROPOSAL: initial}
    refs = {case: run_paths(prior.batch, 1, case, scene)[1] for case in ARCHIVED[:2]}
    refs[PROPOSAL] = run_paths(proposal.batch, 1, PROPOSAL, scene, steps=5)[1]
    current = timings[1]["conditions"]
    current.update(past)
    paths = refs | {case: paths[case] for case in (BASE, CONTROL, CROP, FULL)}
    out = evidence / scene
    out.mkdir(exist_ok=True)
    poses, metrics = render_metrics(args.cache / scene / "anchor.png", settings, paths, LABELS, renderer, meter,
                                    out, detail_regions=DETAIL_REGIONS.get(scene, ()))
    spatial = spatial_scores(args, scene, row, paths, current, out)
    result = {"scene": scene, "poses": poses, "metrics": metrics, "localization": spatial, "timing_repeats": timings}
    write_record(out / "measurements.json", result)
    reports.append(result)
    print(f"Scored {scene}", flush=True)


def save_summary(batch, rows, hashes):
    cases = ARCHIVED + ARMS
    compares = dict.fromkeys(cases, ()) | {FULL: (BASE,), CONTROL: (BASE,), CROP: (BASE, CONTROL, FULL)}
    conditions = summarize(rows, cases, timing_references=compares)
    for case in cases:
        condition = conditions[case]
        metrics = [row["metrics"][case] for row in rows]
        condition["mean_editable_gradient_mae_8bit"] = mean(row["editable_gradient_mae_8bit"] for row in metrics)
        if case in (CONTROL, CROP, FULL):
            selections = [row["timing_repeats"][1]["conditions"][case]["schedule"]["roi_terminal"] for row in rows]
            for key in ("selection_cuda_seconds", "terminal_unet_cuda_seconds"):
                condition[f"median_{key}"] = median(row[key] for row in selections)
            condition["spatial_mean"] = {key: mean(row["localization"][case][key] for row in rows)
                                         for key in rows[0]["localization"][case]}
        for reference, pair in condition["paired_timing"].items():
            values = timing_pairs(rows, case, reference, "outpaint_cuda_seconds", 1)
            pair["outpaint_delta_seconds"] = values
            pair["median_outpaint_delta_seconds"] = median(values)

    def rank(case):
        row = conditions[case]
        return (len(row["coverage_failures_vs_12"]), -row["return_at_or_below_5_percent"],
                row["worst_return_depth_absrel"], -row["editable_psnr_db"], row["blend_gradient_mae_8bit"])

    winner = min(SHORT, key=rank)
    baseline, candidate = conditions["karras12"], conditions[winner]
    gate = (not candidate["coverage_failures_vs_12"]
            and candidate["return_at_or_below_5_percent"] >= baseline["return_at_or_below_5_percent"]
            and candidate["worst_return_depth_absrel"] <= baseline["worst_return_depth_absrel"])
    selection = {
        "compact_demo_candidate": winner, "quality_gate_vs_12_passed": gate,
        "baseline_choice": winner if gate else "karras12",
        "rank_order": ["coverage failures below -1 pp", "most scenes at or below 5% return AbsRel",
                       "lowest worst return AbsRel", "highest editable PSNR", "lowest seam gradient MAE"],
        "rank": {case: rank(case) for case in SHORT},
    }
    write_record(batch / "evidence" / "summary.json", {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "hashes": hashes,
        "scenes": [row["scene"] for row in rows], "primary_runs": len(rows) * len(ARMS), "reverse_scenes": list(REVERSE),
        "conditions": conditions, "selection": selection,
    })
    write_record(batch / "selection.json", selection | {"development_summary_sha256": checksum(batch / "evidence" / "summary.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "depth", "cache", "manifest", "batch", "prior", "masked", "residual", "cuda-bootstrap"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        with MemoryBudget(BUDGET_BYTES) as meter:
            run_development(args, Renderer(160), meter)
    else:
        run_development(args)


if __name__ == "__main__":
    main()

"""Render and score five-step terminal heads with a fresh six-step masked control."""

import argparse
from pathlib import Path
import shutil
from statistics import mean, median
from time import time_ns

import torch

from compare_steps import read
from evaluate_masked_detail import DETAIL_REGIONS, REVERSE
from evaluate_six_steps import (REFINED, audit, config_path, inputs as six_inputs, render_metrics,
                                run_paths, summarize, timing_pairs)
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.scene_io import checksum, write_record
from residual_head import CASES as PREFIX_CASES, CONFIGS
from residual_stage import PREFIX
from run import run_scene
from train_residual_head import UPDATES

REFERENCES = ("teacher", "karras12")
CONTROL = "masked-rgb6"
CASES = (CONTROL, *PREFIX_CASES)
LABELS = dict(zip(REFERENCES + CASES, ("19 teacher", "12 Karras", "6 masked / full",
    "5 / proposal", "5 / 1 pass", "5 / matched 1 pass", "5 / 2 passes"), strict=True))


def study(args):
    prior = argparse.Namespace(**(vars(args) | {"batch": args.prior}))
    masked = argparse.Namespace(**(vars(args) | {"batch": args.masked}))
    _, records, settings, adapters, hashes = six_inputs(prior)
    index_path = masked.batch / "inference" / "index.json"
    archived = read(index_path)
    anchor_hash = checksum(adapters["mse-rgb"])
    if (archived["hashes"]["adapters"][CONTROL] != anchor_hash
            or archived["hashes"]["source"] != hashes["source"]
            or archived["hashes"]["manifest"] != hashes["manifest"]):
        raise ValueError("The archived masked control used different weights, inputs or source.")
    configs = {row["scene"]: row["config_sha256"] for row in archived["pairs"] if row["repeat"] == 1}
    if configs.keys() != records.keys():
        raise ValueError("Missing archived development configuration.")
    hashes["adapters"].update(dict.fromkeys(CASES, anchor_hash))
    heads, head_hashes, training = dict.fromkeys(PREFIX_CASES), dict.fromkeys(PREFIX_CASES), {}
    prefix_cache = checksum(args.batch / "prefix-cache" / "index.json")
    for case in CONFIGS:
        folder = args.batch / "train" / case
        path = folder / "head.safetensors"
        report = read(folder / "training.json")
        variant_sha = checksum(path)
        if (report["case"] != case or report["config"] != list(CONFIGS[case])
                or report["head_sha256"] != variant_sha or report["prefix_adapter_sha256"] != anchor_hash
                or report["prefix_cache_sha256"] != prefix_cache or len(report["updates"]) != UPDATES):
            raise ValueError(f"Invalid residual training provenance for {case}.")
        heads[case], head_hashes[case], training[case] = path, variant_sha, report
    orders = [[[step["examples"] for step in report["updates"]], report["seed"]] for report in training.values()]
    if not all(order == orders[0] for order in orders):
        raise ValueError("Residual variants must see the same training batches.")
    if abs(training["head-matched"]["conv_macs"] / training["head-two"]["conv_macs"] - 1) > .03:
        raise ValueError("The matched one-pass model exceeds the convolution budget tolerance.")
    hashes.update(heads=head_hashes, archived_index=checksum(index_path), prefix_cache=prefix_cache,
                  evaluator=checksum(Path(__file__)), residual_stage=checksum(Path(__file__).with_name("residual_stage.py")))
    return prior, masked, records, settings, adapters["mse-rgb"], heads, hashes, configs, training


def validate(items, archive, head_hashes):
    baseline = items[CONTROL]
    for key in ("panorama_sha256", "world_sha256", "path_coverage"):
        if baseline[key] != archive[key]:
            raise ValueError(f"Fresh 6-step control changed its {key}.")
    schedule = baseline["schedule"]
    expected_prefix = schedule["shared_input_latents_sha256"][:5]
    expected_context = schedule["masked_restart"]["post_restart_sha256"]
    proposals = set()
    for case in PREFIX_CASES:
        run = items[case]
        observed = run["schedule"]
        head = observed["residual_terminal"]
        proposals.add(head["proposal_sha256"])
        passes = CONFIGS[case][-1] if case in CONFIGS else 0
        if (observed["shared_input_latents_sha256"] != expected_prefix
                or observed["first_crop_unet_inputs_sha256"] != schedule["first_crop_unet_inputs_sha256"]
                or head["sigma_17"] != schedule["masked_restart"]["sigma"]
                or head["context_sha256"] != expected_context or not head["protected_latent_equal"]
                or head["passes"] != passes or head["head_sha256"] != head_hashes[case]
                or head["case"] != case or run["depth"] != baseline["depth"]):
            raise ValueError(f"The prefix, frozen context, head or DA2 changed for {case}.")
    empty = items["prefix-only"]["schedule"]["residual_terminal"]
    if len(proposals) != 1 or empty["terminal_sha256"] != empty["proposal_sha256"]:
        raise ValueError("The ablation did not preserve the common initial proposal.")


def evaluate(args, renderer=None, meter=None):
    prior, masked, records, settings, adapter, heads, hashes, configs, training = study(args)
    (args.batch / "inputs").mkdir(exist_ok=True)
    output = args.batch / "evidence"
    if args.score:
        output.mkdir(exist_ok=True)
    pairs, measurements = [], []
    for number, (scene, row) in enumerate(records.items()):
        cfg = config_path(args.batch, scene)
        archived = config_path(masked.batch, scene)
        if checksum(archived) != configs[scene]:
            raise ValueError(f"The original settings changed for {scene}.")
        if not cfg.exists() and not args.score:
            shutil.copyfile(archived, cfg)
        if checksum(cfg) != configs[scene]:
            raise ValueError(f"The development settings changed for {scene}.")
        control = audit(masked, cfg, row, 1, CONTROL, hashes, steps=6)
        offset = number % len(CASES)
        order = CASES[offset:] + CASES[:offset]
        orders = (order, order[::-1]) if scene in REVERSE else (order,)
        timings, paths = {}, {}
        for repeat, order in enumerate(orders, 1):
            items = {}
            for case in order:
                is_prefix = case in PREFIX_CASES
                grid = PREFIX if is_prefix else REFINED
                run, result = run_paths(args.batch, repeat, case, scene, steps=len(grid))
                ready = ((run / "timing.json").is_file() and (result / "report.json").is_file()
                         and read(run / "timing.json")["exit_code"] == 0)
                if not ready and not args.score:
                    if run.exists():
                        retry = args.batch / "retries" / f"{scene}-{case}-{repeat}-{time_ns()}"
                        retry.parent.mkdir(exist_ok=True)
                        run.rename(retry)
                    options = argparse.Namespace(
                        source=args.source, input=cfg, sdxl=args.sdxl, depth=args.depth,
                        cuda_bootstrap=args.cuda_bootstrap, depth_backend="da2", solver="euler",
                        adapter=adapter, prefix_adapter=None, capture_index=None, renoise_bank=0,
                        teacher_indices=grid, record_latents=True, masked_restart=not is_prefix,
                        residual_case=case if is_prefix else None, residual_head=heads.get(case),
                        output=args.batch / "inference" / f"repeat-{repeat}" / case,
                    )
                    if not run_scene(options, scene, len(grid)):
                        raise RuntimeError(f"{scene}/{repeat}/{case} failed; see {run / 'pipeline.log'}")
                items[case] = audit(args, cfg, row, repeat, case, hashes, steps=len(grid), teacher_indices=grid)
                if repeat == 1:
                    paths[case] = result
            validate(items, control, hashes["heads"])
            timings[repeat] = {"order": list(order), "conditions": items}
            pairs.append({"scene": scene, "repeat": repeat, "order": list(order), "config_sha256": checksum(cfg)})
            if not args.score:
                write_record(args.batch / "inference" / "index.json", {"hashes": hashes, "pairs": pairs})
                print(f"validated {scene} repeat {repeat}", flush=True)
        if args.score:
            if 2 in timings:
                for case in CASES:
                    one, two = (timings[k]["conditions"][case] for k in (1, 2))
                    if any(one[k] != two[k] for k in ("panorama_sha256", "world_sha256", "path_coverage")):
                        raise ValueError(f"Repeating in reverse order changed the output of {scene}/{case}.")
            past = {case: audit(prior, cfg, row, 1, case, hashes) for case in REFERENCES}
            timings[1]["conditions"].update(past)
            scene_paths = {case: run_paths(prior.batch, 1, case, scene)[1] for case in REFERENCES} | {
                case: paths[case] for case in CASES}
            directory = output / scene
            directory.mkdir(exist_ok=True)
            poses, metrics = render_metrics(args.cache / scene / "anchor.png", settings, scene_paths, LABELS,
                                            renderer, meter, directory, detail_regions=DETAIL_REGIONS.get(scene, ()))
            measured = {"scene": scene, "poses": poses, "metrics": metrics, "timing_repeats": timings}
            write_record(directory / "measurements.json", measured)
            measurements.append(measured)
            print(f"saved scores and views for {scene}", flush=True)
    if args.score:
        if read(args.batch / "inference" / "index.json") != {"hashes": hashes, "pairs": pairs}:
            raise ValueError("Generation and evaluation evidence do not match.")
        write_summary(output, measurements, hashes, training)


def write_summary(output, rows, hashes, training):
    comparisons = dict.fromkeys(REFERENCES + CASES, ()) | {
        "prefix-only": (CONTROL,), "head-one": (CONTROL, "prefix-only"),
        "head-matched": (CONTROL, "prefix-only"), "head-two": (CONTROL, "head-matched", "head-one"),
    }
    summary = summarize(rows, REFERENCES + CASES, timing_references=comparisons)
    for case, condition in summary.items():
        condition["editable_gradient_mae_8bit"] = mean(row["metrics"][case]["editable_gradient_mae_8bit"]
                                                       for row in rows)
        if case in PREFIX_CASES:
            latency = [row["timing_repeats"][1]["conditions"][case]["schedule"]["residual_terminal"][
                "head_cuda_seconds"] for row in rows]
            condition["median_head_cuda_seconds"] = median(latency)
        if case in training:
            report = training[case]
            condition["training"] = {key: report[key] for key in ("parameters", "conv_macs", "optimizer_seconds")}
        for reference, pair in condition["paired_timing"].items():
            deltas = timing_pairs(rows, case, reference, "outpaint_cuda_seconds", 1)
            pair["outpaint_delta_seconds"] = deltas
            pair["median_outpaint_delta_seconds"] = median(deltas)
    write_record(output / "summary.json", {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "hashes": hashes,
        "scenes": [row["scene"] for row in rows], "archived_quality_references": list(REFERENCES),
        "fresh_runs": len(rows) * len(CASES), "reverse_scenes": sorted(REVERSE), "conditions": summary,
        "detail_regions": {row["scene"]: {case: record["detail_regions"] for case, record in row["metrics"].items()}
                           for row in rows if row["scene"] in DETAIL_REGIONS},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "cache", "manifest", "batch", "prior", "masked", "depth", "cuda-bootstrap"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        with MemoryBudget(BUDGET_BYTES) as meter:
            evaluate(args, Renderer(160), meter)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

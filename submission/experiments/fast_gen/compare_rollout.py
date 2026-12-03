"""Compare the 19-step reference and three 3-step developments on the same cameras."""

import argparse
from math import sqrt
from pathlib import Path
from statistics import mean, median

import torch

from compare_prefix import POSES, benchmark, measure, summarize_cases
from compare_steps import read
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.scene_io import write_record
from run_rollout_development import CASES, GRIDS
from train_distillation import load_examples
from verify_prefix import HANDOFF


LABELS = {"teacher": "19 Euler | reference", "c0": "C0 | endpoint",
          "c1": "C1 | error propagation", "c2": "C2 | terminal correction"}


def timing_deltas(records, baseline):
    pairs = [repeat["conditions"] for row in records for repeat in row["timing_repeats"].values()]
    result = {}
    for case in CASES:
        if case != baseline:
            wall = [pair[case]["wall_seconds"] - pair[baseline]["wall_seconds"] for pair in pairs]
            panorama = [pair[case]["outpaint_cuda_seconds"] - pair[baseline]["outpaint_cuda_seconds"] for pair in pairs]
            result[case] = {"wall_seconds": wall, "mean_wall_seconds": mean(wall),
                            "median_wall_seconds": median(wall), "faster_runs": sum(value < 0 for value in wall),
                            "mean_panorama_cuda_seconds": mean(panorama)}
    return result


def diagnostics(records, case):
    views = [record["conditions"][case]["views"] for record in records]
    return {
        "mean_fixed_support_fraction": {pose: mean(view[pose]["fixed_support_fraction"] for view in views)
                                        for pose in POSES},
        "mean_view_coverage": {pose: mean(view[pose]["coverage"] for view in views) for pose in POSES},
        "mean_view_rgb_psnr": {pose: mean(float(view[pose]["rgb_psnr_db"]) for view in views) for pose in POSES},
        "mean_by_family": {
            family: mean(record["conditions"][case]["views"]["return"]["depth_absrel"]
                         for record in records if record["family"] == family)
            for family in sorted({record["family"] for record in records})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "depth", "cache", "batch", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = read(args.batch / "inference" / "index.json")
    pairs = index["pairs"]
    rows, manifest = load_examples(args.cache, "dev")
    if (len(rows) != 8 or len(pairs) != 16 or index["hashes"]["manifest"] != manifest
            or {(pair["scene"], pair["repeat"]) for pair in pairs} != {(row["id"], i) for row, _ in rows for i in (1, 2)}
            or any(set(pair["order"]) != set(CASES) or len(pair["order"]) != len(CASES) for pair in pairs)):
        raise ValueError("Expected all three arms on two repeats of each fixed development pair.")
    training = {case: read(args.batch / "train" / case / "training.json") for case in CASES}
    expected_handoff = {case: {row["id"]: row["handoff_mse"]
                               for row in training[case]["evaluations"]["50"]["dev"]["examples"]}
                        for case in CASES}
    settings = read(args.source / "inputs" / "unified-scene.json")
    args.output.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(160)
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        with meter.measure("3dgs_evidence"):
            depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            records, max_gap = [], 0.
            for row, tensors in rows:
                times = benchmark(args, row, [pair for pair in pairs if pair["scene"] == row["id"]],
                                  index["hashes"], GRIDS, index["prefix_hashes"])
                record = measure(args, row, tensors, settings, times, renderer, depth, GRIDS, LABELS)
                records.append(record)
                sigma = row["schedule"]["active_sigmas"][HANDOFF]
                for case in CASES:
                    expected = sqrt(expected_handoff[case][row["id"]] / (1 + sigma**2))
                    observed = record["conditions"][case]["editable_latent_12_rmse_vp"]
                    max_gap = max(max_gap, abs(observed - expected))
                if max_gap > 2e-5:
                    raise ValueError("The trained handoff latent error disagrees with native inference.")
    totals = summarize_cases(records, CASES)
    for case in CASES:
        totals[case].update(diagnostics(records, case))
        totals[case]["train_and_development_latent_evaluations"] = {
            step: {split: {k: v for k, v in metrics.items() if k != "examples"} for split, metrics in entry.items()}
            for step, entry in training[case]["evaluations"].items()
        }
    selected = min(CASES, key=lambda case: (totals[case]["worst_return_depth_absrel"],
                                            totals[case]["mean_view_depth_absrel"]["return"],
                                            totals[case]["mean_blend_gradient_mae_8bit"]))
    write_record(args.output / "summary.json", {
        "scene_order": [record["scene"] for record in records], "hashes": index["hashes"],
        "prefix_hashes": index["prefix_hashes"], "training": index["training"], "conditions": totals,
        "selection": {"case": selected, "rule": "worst return AbsRel, then mean return AbsRel, then blend gradient MAE"},
        "paired_timing_relative_to_c0": timing_deltas(records, "c0"), "depth": depth.info,
        "max_train_native_handoff_rmse_difference": max_gap, "vram": meter.report(),
    })


if __name__ == "__main__":
    main()

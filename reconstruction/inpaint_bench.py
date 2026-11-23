"""Compare named inpainting arms on prepared Replica view pairs with held-out target frames.

Every arm sees the same guide, mask, prompt, seed and (optional) team adapter; only the
``reconstruction.inpaint`` option under test changes.  Tune on ``--split dev`` and report
``--split test`` once, with the arms fixed beforehand.

    python -m reconstruction.inpaint_bench runs/experiment-04/replica-lora/pairs \
        --split dev --sdxl "$SDXL_DIR" --arms base hard poisson dilate8-poisson \
        --output runs/inpainting/dev-sweep
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET
from .inpaint import ARMS
from .lora import (
    ADAPTER_FILE, load_inpaint_pipeline, load_inputs, masked_depth, masked_rgb, pair_directory, pairs_from,
    release_cuda, run_inpaint, verify_pair,
)
from .replica_source import read_photo


SEAM_PX = 8
EDGE_PX = 2


def bands(edit):
    """Inner seam band (as in the LoRA report) and a ring straddling the mask boundary."""
    inner = cv2.distanceTransform(edit.astype(np.uint8), cv2.DIST_L2, 5)
    outer = cv2.distanceTransform((~edit).astype(np.uint8), cv2.DIST_L2, 5)
    seam = (inner > 0) & (inner <= SEAM_PX)
    ring = ((inner > 0) & (inner <= EDGE_PX)) | ((outer > 0) & (outer <= EDGE_PX))
    return seam, ring


def gradient(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))


def edge_error(candidate, target, ring):
    """Mean |gradient(candidate) - gradient(target)| across the mask boundary: visible seams."""
    if not ring.any():
        return None
    return float(np.abs(gradient(candidate) - gradient(target))[ring].mean())


def score_rgb(root, output, rows, scores):
    lookup = {row["id"]: row for row in rows}
    for score in scores:
        row = lookup[score["id"]]
        folder = pair_directory(root, row)
        verify_pair(folder, row, ("target.png",))
        guide, edit = load_inputs(folder)
        target = cv2.cvtColor(read_photo(folder / "target.png"), cv2.COLOR_BGR2RGB)
        candidate = cv2.cvtColor(read_photo(output / score["file"]), cv2.COLOR_BGR2RGB)
        seam, ring = bands(edit)
        score["rgb"] = {name: masked_rgb(candidate, target, mask) for name, mask in
                        (("edited", edit), ("seam", seam), ("preserved", ~edit))}
        score["edge_gradient_error"] = edge_error(candidate, target, ring)
        score["preserved_guide_rgb"] = masked_rgb(candidate, guide, ~edit)


def score_depth(root, output, rows, scores, da3, memory):
    """DA3 depth of each result, calibrated on preserved pixels, against target depth where it exists."""
    from depth_anything_3.api import DepthAnything3

    from .geometry import Camera, fit_depth, interior
    from .re10k import CapturedPose, estimate_one

    lookup = {row["id"]: row for row in rows}
    with_truth = [s for s in scores if (pair_directory(root, lookup[s["id"]]) / "geometry.npz").exists()]
    if not with_truth:
        return
    with memory.measure("da3_load"):
        model = DepthAnything3.from_pretrained(str(da3)).eval().to("cuda")
    for score in with_truth:
        row = lookup[score["id"]]
        folder = pair_directory(root, row)
        _, edit = load_inputs(folder)
        candidate = cv2.cvtColor(read_photo(output / score["file"]), cv2.COLOR_BGR2RGB)
        record = row["target_camera"]
        camera = Camera(CapturedPose(np.array(record["center_m"])), np.array(record["intrinsic"]),
                        candidate.shape[1], candidate.shape[0], np.array(record["world_to_camera_m"]))
        with memory.measure(f"da3/{score['arm']}/{row['id']}/{score['seed']}"):
            raw = estimate_one(model, candidate, camera)
        with np.load(folder / "geometry.npz", allow_pickle=False) as arrays:
            reference, truth = arrays["reference_depth"], arrays["target_depth"]
        try:
            depth, score["depth_calibration"] = fit_depth(raw, reference, ~edit)
        except ValueError as error:
            score["depth_calibration_error"] = str(error)
            continue
        seam, _ = bands(edit)
        score["depth"] = {name: masked_depth(depth, truth, mask) for name, mask in
                          (("edited", edit), ("seam", seam & interior(truth)))}
    del model
    release_cuda()


METRICS = {
    "edited_rgb_mae": lambda s: s["rgb"]["edited"]["mae"],
    "edited_psnr_db": lambda s: s["rgb"]["edited"]["psnr_db"],
    "seam_rgb_mae": lambda s: s["rgb"]["seam"]["mae"],
    "edge_gradient_error": lambda s: s["edge_gradient_error"],
    "preserved_rgb_mae": lambda s: s["rgb"]["preserved"]["mae"],
    "edited_depth_mae_m": lambda s: s["depth"]["edited"]["mae_m"],
    "seam_depth_mae_m": lambda s: s["depth"]["seam"]["mae_m"],
}
HIGHER_IS_BETTER = {"edited_psnr_db"}


def value(score, metric):
    try:
        result = METRICS[metric](score)
    except (KeyError, TypeError):
        return None
    return None if result is None else float(result)


def summarize(scores, arms):
    """Per-arm means and paired wins against the first arm on identical (pair, seed) keys."""
    by_arm = {arm: {(s["id"], s["seed"]): s for s in scores if s["arm"] == arm} for arm in arms}
    reference = by_arm[arms[0]]
    summary = {}
    for arm in arms:
        entry = {"samples": len(by_arm[arm]),
                 "seconds_mean": float(np.mean([s["seconds"] for s in by_arm[arm].values()])),
                 "unet_calls": sorted({s["unet_calls"] for s in by_arm[arm].values()})}
        for metric in METRICS:
            pairs = [(value(s, metric), value(reference[k], metric)) for k, s in by_arm[arm].items()]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            ours = np.array([a for a, _ in pairs])
            base = np.array([b for _, b in pairs])
            better = ours > base if metric in HIGHER_IS_BETTER else ours < base
            entry[metric] = {"mean": float(ours.mean()), "wins_vs_first": f"{int(better.sum())}/{len(pairs)}"}
        summary[arm] = entry
    return summary


def table(summary):
    columns = [m for m in METRICS if any(m in entry for entry in summary.values())]
    lines = ["| arm | " + " | ".join(columns) + " | s/img |", "|---" * (len(columns) + 2) + "|"]
    for arm, entry in summary.items():
        cells = [f"{entry[m]['mean']:.4f} ({entry[m]['wins_vs_first']})" if m in entry else "-" for m in columns]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {entry['seconds_mean']:.2f} |")
    return "\n".join(lines)


def run(args):
    from .cuda import MemoryBudget

    unknown = [arm for arm in args.arms if arm not in ARMS]
    if unknown or len(set(args.arms)) != len(args.arms):
        raise ValueError(f"Unknown or repeated arms: {unknown or args.arms}")
    rows, size = pairs_from(args.pairs, required=(args.split,))
    rows = [row for row in rows if row["split"] == args.split][: args.limit or None]
    args.output.mkdir(parents=True, exist_ok=False)
    scores = []
    with MemoryBudget(BUDGET) as memory:
        pipe = load_inpaint_pipeline(str(args.sdxl), args.adapter, memory, "sdxl")
        for arm in args.arms:
            scores += run_inpaint(args.pairs, rows, args.output, None, None, arm, args.seeds, size, memory,
                                  config=ARMS[arm], pipe=pipe)
            write_report(args.output / "inference.json", scores)
        del pipe
        release_cuda()
        score_rgb(args.pairs, args.output, rows, scores)
        if args.da3:
            score_depth(args.pairs, args.output, rows, scores, args.da3, memory)
    summary = summarize(scores, args.arms)
    write_report(args.output / "evaluation.json", {
        "status": "completed", "split": args.split, "size_px": size, "seeds": args.seeds, "arms": args.arms,
        "configs": {arm: ARMS[arm].__dict__ for arm in args.arms},
        "adapter_sha256": digest(args.adapter / ADAPTER_FILE) if args.adapter else None,
        "manifest_sha256": digest(args.pairs / "pairs.json"), "pairs": [row["id"] for row in rows],
        "summary": summary, "evaluations": scores, "vram": memory.report(),
    })
    (args.output / "summary.md").write_text(table(summary) + "\n")
    print(table(summary), flush=True)


def main():
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--sdxl", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--da3", type=Path)
    parser.add_argument("--arms", nargs="+", default=["base", "hard", "poisson"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[378041])
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N pairs (smoke runs).")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

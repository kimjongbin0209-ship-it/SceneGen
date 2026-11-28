"""Run the confirmed bedroom Experiment 2 on a single CUDA GPU."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest, load_bundle
from .geometry import fit_depth, initialize, map_surfaces, merge, nearest_observations
from .metrics import ALPHA, MAP_MATCH_M, evaluate_pair, pooled


BUDGET = 20_000_000_000
STRIDE = 3


def run(bundle, output, model):
    layout, references, inspection, manifest_path = load_bundle(bundle)
    from .cuda import MODEL_ID, MemoryBudget, Renderer, estimate_all, fit_affine
    import torch

    cv2.setNumThreads(1)
    torch.manual_seed(378)
    output.mkdir(parents=True, exist_ok=False)
    copyfile(manifest_path, output / "input-manifest.json")
    depth_dir = output / "depth"
    depth_dir.mkdir()
    renders_dir = output / "inspection"
    renders_dir.mkdir()
    report = {
        "status": "running", "input_manifest_sha256": digest(manifest_path), "layout_id": layout.id,
        "reference_ids": [view.id for view in references], "inspection_ids": [view.id for view in inspection],
        "renderer": "gsplat packed RGB+ED", "comparison": "shared DA3 and map calibration, affine only in after",
        "settings": {"gaussian_pixel_stride": STRIDE, "inspection_alpha_min": ALPHA,
                     "map_visibility_tolerance_m": MAP_MATCH_M, "coverage_depth_tolerance": "max(0.10m, 0.035 * depth_m)"},
        "views": [], "inspection": [],
    }
    memory = None
    try:
        with MemoryBudget(BUDGET) as memory:
            report["depth_model"] = estimate_all(references, model or MODEL_ID, depth_dir, memory)
            renderer = Renderer()
            report["gsplat_version"] = renderer.version
            before = after = None
            prior_before, prior_after = [], []
            for i, view in enumerate(references):
                camera = view.camera
                depth = np.load(depth_dir / f"{view.id}.npy", allow_pickle=False)
                wall_floor, map_mask = map_surfaces(layout, camera)
                prior_depth = None if before is None else nearest_observations(before, camera, 3.0)[1]
                depth, coefficients = fit_depth(depth, wall_floor, map_mask, prior_depth)
                np.save(depth_dir / f"{view.id}-calibrated.npy", depth, allow_pickle=False)
                layer = initialize(camera, view.read_rgb(), depth, STRIDE, 1 << i)
                with memory.measure(f"fusion_{view.id}"):
                    if after is None:
                        fitted, alignment = layer, {
                            "accepted": False, "reason": "base_view", "matrix": np.eye(3).tolist(),
                            "translation_m": [0, 0, 0],
                        }
                    else:
                        fitted, alignment = fit_affine(after, layer, camera, renderer)
                    before, pre = merge(before, layer, camera, prior_before, 3.0)
                    after, post = merge(after, fitted, camera, prior_after, 3.0)
                prior_before.append((camera, nearest_observations(before, camera, 2.5)[1]))
                prior_after.append((camera, nearest_observations(after, camera, 2.5)[1]))
                report["views"].append({"id": view.id, "calibration": coefficients, "affine": alignment,
                                        "before_fusion": pre, "after_fusion": post,
                                        "before_gaussians": len(before), "after_gaussians": len(after)})
                print(f"Fusion {view.id}: {len(before)} / {len(after)} gaussians, affine accepted={alignment['accepted']}", flush=True)
            for name, cloud in (("before", before), ("after", after)):
                np.savez_compressed(output / f"world-{name}.npz", **vars(cloud))
            errors = {"before": [], "after": []}
            for view in inspection:
                with memory.measure(f"inspect_{view.id}"):
                    metrics, pair, images = evaluate_pair(view, layout, before, after, renderer)
                report["inspection"].append({"id": view.id, **metrics})
                for name, image in images.items():
                    errors[name].append(pair[name])
                    path = renders_dir / f"{view.id}-{name}"
                    np.savez_compressed(path.with_suffix(".npz"), **image)
                    bgr = cv2.cvtColor(np.rint(image["rgb"].clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    if not cv2.imwrite(str(path.with_suffix(".png")), bgr):
                        raise OSError(path)
                print(f"Inspection {view.id}: {metrics['shared_valid_rays']} common depth rays", flush=True)
            report["pooled"] = pooled(report["inspection"], errors)
        report["status"] = "completed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if memory is not None:
            report["vram"] = memory.report()
        write_report(output / "metrics.json", report)
    print(json.dumps(report["pooled"], indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", help="DA3METRIC-LARGE directory from the official model snapshot")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        layout, refs, test, manifest = load_bundle(args.bundle)
        print(f"{layout.id}: {len(refs)} fixed references and {len(test)} inspection views, {digest(manifest)}")
        return
    if args.output is None:
        parser.error("--output is required for reconstruction")
    run(args.bundle, args.output, args.model)


if __name__ == "__main__":
    main()

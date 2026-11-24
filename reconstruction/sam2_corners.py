"""Evaluate source-view SAM contours on the two frozen harbor corner masks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pose_validation.__main__ import write_report

from .bundle import digest
from .completion import save_rgb
from .harbor_s00 import HarborGuide
from .hypersim_visibility import SIZE
from .surface_projection import raster_surface
from .town_geometry import camera_at
from .town_memory import Projection, holes

PAIRS = (("B2", "B4"), ("B4", "B6"))
RADIUS = 4
CHECKPOINT_SHA = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"


def segment(args):
    plan = json.loads(args.plan.read_text())
    guide = HarborGuide(plan)
    poses = {name: pose for name, *pose in plan["anchors"]}
    sources = ((src, guide.cast(camera_at(*poses[src], size=SIZE), shade=True)[2]) for src, _ in PAIRS)
    segment_sources(args, sources, {"plan_sha256": digest(args.plan)})


def segment_sources(args, sources, provenance):
    import torch

    settings = {
        "points_per_side": 16,
        "points_per_batch": 16,
        "crop_n_layers": 0,
        "pred_iou_thresh": 0.8,
        "stability_score_thresh": 0.95,
        "min_mask_region_area": 0,
    }
    report = {}
    with torch.inference_mode():
        if args.model == "sam3":
            from .sam3_grid import load_grid_generator

            generate, model_info = load_grid_generator(args.checkpoint, args.device, settings)
        else:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2

            if digest(args.checkpoint) != CHECKPOINT_SHA:
                raise ValueError("Use the official SAM 2.1 Hiera Small checkpoint.")
            model = build_sam2(
                MODEL_CONFIG, str(args.checkpoint), device=args.device, apply_postprocessing=False
            )
            generate = SAM2AutomaticMaskGenerator(model, **settings).generate
            model_info = {"checkpoint_sha256": CHECKPOINT_SHA, "config": MODEL_CONFIG}
        args.output.mkdir(parents=True, exist_ok=False)
        for src, rgb in sources:
            save_rgb(args.output / (src + ".png"), rgb)
            masks = generate(rgb)
            labels = np.zeros(rgb.shape[:2], np.uint16)
            masks = sorted((m for m in masks if m["area"] >= 64), key=lambda m: -m["area"])
            for label, m in enumerate(masks, 1):
                labels[m["segmentation"]] = label
            label_file = args.output / (src + "-labels.png")
            if not cv2.imwrite(str(label_file), labels):
                raise OSError(label_file)
            report[src] = {
                "masks": len(masks),
                "covered": int((labels > 0).sum()),
                "label_sha256": digest(label_file),
                "rgb_sha256": digest(args.output / (src + ".png")),
            }
    write_report(
        args.output / "segmentation.json",
        {
            **model_info,
            **provenance,
            "min_area": 64,
            "generator": settings,
            "sources": report,
            "device": args.device,
            "precision": "float32",
            "torch_version": str(torch.__version__),
        },
    )


def raster_labels(depth, labels, ref, target):
    return raster_surface(depth, labels, ref, target)[0]


def near_edge(edge):
    if not edge.any():
        return np.zeros_like(edge)
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= RADIUS


def edit_band(mask):
    def distance(x):
        return cv2.distanceTransform(x.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    return np.where(mask, distance(mask), distance(~mask)) <= RADIUS


def snap(base, band, projected):
    # -1 means uncovered; 0 means a projected surface without a SAM label.
    # Only a contour touching an actual source label can move the old boundary.
    edge = np.zeros_like(base)
    for ax in (0, 1):
        x, y = (np.s_[1:, :], np.s_[:-1, :]) if ax == 0 else (np.s_[:, 1:], np.s_[:, :-1])
        boundary = (projected[x] != projected[y]) & ((projected[x] > 0) | (projected[y] > 0))
        edge[x] |= boundary
        edge[y] |= boundary
    return np.where(band & near_edge(edge), projected < 0, base)


def metrics(fp, fn, tp, tn):
    return {
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": tn,
        "fp_rate": fp / max(1, fp + tn),
        "fn_rate": fn / max(1, tp + fn),
        "iou": tp / max(1, tp + fp + fn),
    }


def compare(args):
    plan = json.loads(args.plan.read_text())
    guide = HarborGuide(plan)
    poses = {name: pose for name, *pose in plan["anchors"]}
    source_info = json.loads((args.labels / "segmentation.json").read_text())
    model_name = source_info.get("model", "sam2")
    if model_name not in ("sam2", "sam3"):
        raise ValueError("Unsupported segmentation model.")
    if source_info["plan_sha256"] != digest(args.plan):
        raise ValueError("Source and evaluation plans differ.")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for src, dst in PAIRS:
        pair = f"corner-{src}-{dst}"
        folder = args.output / pair
        folder.mkdir()
        ref, cam = (camera_at(*poses[k], size=SIZE) for k in (src, dst))
        depth, _, rgb = guide.cast(ref, shade=True)
        if not np.array_equal(cv2.imread(str(args.labels / (src + ".png")))[:, :, ::-1], rgb):
            raise ValueError("SAM input and source camera RGB differ.")
        label_file = args.labels / (src + "-labels.png")
        if digest(label_file) != source_info["sources"][src]["label_sha256"]:
            raise ValueError("Changed SAM label file.")
        labels = cv2.imread(str(label_file), cv2.IMREAD_UNCHANGED)
        with np.load(args.corners / (pair + ".npz")) as data:
            base = holes(Projection(data["rgb"], data["render_z"], data["alpha"], data["supported"]))
            frozen = cv2.imread(str(args.corners / pair / "geometry-mask.png"), cv2.IMREAD_GRAYSCALE)
            if not np.array_equal(base, frozen > 0):
                raise ValueError("Geometric baseline does not reproduce the frozen mask.")
            band = edit_band(base)
            arms = {"baseline": base}
            for name, regions in (("reproject_only", np.ones_like(labels)), (model_name, labels)):
                projection = raster_labels(depth, regions, ref, cam)
                arms[name] = snap(base, band, projection)
            # All candidate masks are now fixed. Target annotations are read only for scoring.
            valid, truth = data["valid"], data["edit"]
            rows[pair] = {
                "valid": int(valid.sum()),
                "valid_band": int((valid & band).sum()),
                "arms": {},
                "reference_sha256": digest(args.corners / (pair + ".npz")),
            }
            for name, mask in arms.items():
                if np.any((mask != base) & ~band):
                    raise RuntimeError("A correction escaped the geometric mask band.")
                mask_file = folder / (name + ".png")
                if not cv2.imwrite(str(mask_file), mask.astype(np.uint8) * 255):
                    raise OSError(mask_file)
                rows[pair]["arms"][name] = metrics(
                    fp=int((mask & ~truth & valid).sum()),
                    fn=int((~mask & truth & valid).sum()),
                    tp=int((mask & truth & valid).sum()),
                    tn=int((~mask & ~truth & valid).sum()),
                ) | {
                    "changed": int((mask != base).sum()),
                    "changed_valid": int(((mask != base) & valid).sum()),
                    "changed_outside_band": 0,
                }
    pooled = {
        arm: metrics(
            **{
                key: sum(scene["arms"][arm][key] for scene in rows.values())
                for key in ("fp", "fn", "tp", "tn")
            }
        )
        for arm in ("baseline", "reproject_only", model_name)
    }
    write_report(
        args.output / "comparison.json",
        {
            "size_px": SIZE,
            "band_px": RADIUS,
            "scenes": rows,
            "pooled": pooled,
            "segmentation_sha256": digest(args.labels / "segmentation.json"),
            "plan_sha256": digest(args.plan),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    for mode, paths in (("segment", ("checkpoint",)), ("compare", ("labels", "corners"))):
        sub = subs.add_parser(mode)
        for key in ("plan", "output", *paths):
            sub.add_argument("--" + key, type=Path, required=True)
        if mode == "segment":
            sub.add_argument("--model", choices=("sam2", "sam3"), default="sam2")
            sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    {"segment": segment, "compare": compare}[args.mode](args)

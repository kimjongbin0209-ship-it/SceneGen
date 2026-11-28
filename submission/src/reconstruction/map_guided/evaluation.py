"""Score saved renders against independent image, depth and landmark measurements."""

import json

import numpy as np

from .data import rgb_from
from .layout import CLASSES, Grounding, identifier, load_plan


def box_iou(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    return float(intersection / union)


def evaluate(args):
    references = json.loads(args.reference.read_text())["views"]
    root = args.reference.parent
    plan = load_plan(args.plan, args.size)
    cameras = dict(plan.route + plan.inspections)
    rows = {}
    for name, reference in references.items():
        identifier(name)
        camera = cameras[name]
        projected = plan.layout.project(camera)
        with np.load(args.renders / f"{name}.npz", allow_pickle=False) as data:
            estimate, rgb, valid = data["depth"], data["rgb"], data["visibility"]
        if estimate.shape != (camera.height, camera.width):
            raise ValueError(f"Render {name} does not match the camera dimensions.")
        valid &= np.isfinite(estimate) & (estimate > 0)
        row = {"coverage": float(valid.mean())}
        if "rgb" in reference:
            target = rgb_from(root / reference["rgb"], camera) / 255
            row["visible_rgb_mae"] = float(np.abs(rgb[valid] - target[valid]).mean()) if valid.any() else None
        if "depth" in reference:
            target = np.load(root / reference["depth"], allow_pickle=False)
            if target.shape != valid.shape:
                raise ValueError(f"Reference depth does not match the camera dimensions for {name}.")
            available = np.isfinite(target) & (target > 0)
            shared = available & valid
            error = estimate[shared] - target[shared]
            row.update(depth_rays=int(shared.sum()), depth_coverage=float(shared.sum() / max(1, available.sum())),
                       depth_absrel=float(np.mean(np.abs(error) / target[shared])) if error.size else None,
                       depth_rmse=float(np.sqrt(np.mean(error**2))) if error.size else None)
        if "observed_landmarks" in reference:
            measurements = reference["observed_landmarks"]
            observed = {item["id"]: Grounding(item["id"], tuple(item["box"])) for item in measurements}
            if len(observed) != len(measurements):
                raise ValueError(f"Repeated observed landmark for {name}.")
            scores = {item.id: box_iou(item.box, observed[item.id].box) if item.id in observed else 0.0
                      for item in projected.grounding}
            row["grounding_iou"] = scores
            row["landmark_recall_iou50"] = sum(value >= .5 for value in scores.values()) / len(scores) if scores else None
            map_centers = {item.id: (np.asarray(item.lower)[[0, 2]] + np.asarray(item.upper)[[0, 2]]) / 2
                           for item in plan.layout.landmarks}
            row["position_error_m"] = {item["id"]: float(np.linalg.norm(map_centers[item["id"]] - item["center_xz_m"]))
                                       for item in measurements if "center_xz_m" in item and item["id"] in map_centers}
        if "observed_semantics" in reference:
            observed = np.load(root / reference["observed_semantics"], allow_pickle=False)
            if observed.shape != valid.shape or not np.isin(observed, np.arange(len(CLASSES))).all():
                raise ValueError(f"Invalid observed semantic labels for {name}.")
            scores = {}
            for label, semantic in enumerate(CLASSES[1:], start=1):
                intended = projected.valid & (projected.semantic == label)
                detected = valid & (observed == label)
                union = (intended | detected).sum()
                if union:
                    scores[semantic] = float((intended & detected).sum() / union)
            row["projected_semantic_iou"] = scores
        rows[name] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"views": rows}, stream, indent=2, allow_nan=False)
        stream.write("\n")

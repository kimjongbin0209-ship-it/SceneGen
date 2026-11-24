"""Score fixed four-pixel SAM boundary corrections on held-out Hypersim pairs."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from pose_validation.__main__ import write_report

from .bundle import digest
from .hypersim_visibility import view, view_camera
from .sam2_corners import RADIUS, edit_band, raster_labels, segment_sources, snap
from .town_memory import holes


def test_rows(frames, manifest):
    rows = [r for r in json.loads(manifest.read_text())["rows"] if r["id"].startswith("test/")]
    with (frames / "split.csv").open() as f:
        released = {
            (r["scene_name"], int(r["frame_id"]))
            for r in csv.DictReader(f)
            if r["camera_name"] == "cam_00"
            and r["included_in_public_release"] == "True"
            and r["split_partition_name"] == "test"
        }
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate test pairs")
    for r in rows:
        if any((r["scene"], int(r[k])) not in released for k in ("source_frame", "target_frame")):
            raise ValueError(f"Pair outside the official public test split: {r['id']}")
    return rows


def sources(args, rows):
    for scene, frame_id in sorted({(r["scene"], r["source_frame"]) for r in rows}):
        with np.load(args.frames / scene / (frame_id + ".npz")) as frame:
            source = {k: frame[k] for k in ("rgb", "K", "c2w")}
        cam, rgb, _ = view(source, 0, rgb_only=True)
        yield f"{scene}-{frame_id}", cam, rgb, source["rgb"].shape[1]


def segment(args, rows):
    segment_sources(
        args,
        ((name, rgb) for name, _, rgb, _ in sources(args, rows)),
        {"manifest_sha256": digest(args.manifest)},
    )


def estimate_depth(args, rows):
    from depth_anything_3.api import DepthAnything3

    from .completion import BUDGET
    from .cuda import MemoryBudget
    from .re10k import estimate_one

    args.output.mkdir(parents=True, exist_ok=False)
    with MemoryBudget(BUDGET) as budget, budget.measure("source_depth"):
        model = DepthAnything3.from_pretrained(args.checkpoint).eval().to("cuda")
        for name, cam, rgb, _ in sources(args, rows):
            np.savez_compressed(
                args.output / (name + ".npz"),
                depth=estimate_one(model, rgb, cam),
                rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
            )
    write_report(
        args.output / "depth.json",
        {
            "checkpoint": args.checkpoint.name,
            "manifest_sha256": digest(args.manifest),
            "vram": budget.report(),
        },
    )


def rotation_frustum(ref, cam):
    """For a fixed optical center, visibility within the source frustum is independent of depth."""
    if np.linalg.norm(ref.pose.center_m - cam.pose.center_m) > 1e-8:
        raise ValueError("The frustum-only correction requires coincident camera centers")
    ray = cam.rays() @ ref.world_to_camera[:, :3].T @ ref.intrinsic.T
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = (ray[..., :2] / ray[..., 2:]).transpose(2, 0, 1)
    return ~((ray[..., 2] > 0) & (u >= -0.5) & (u < ref.width - 0.5) & (v >= -0.5) & (v < ref.height - 0.5))


def compare(args, rows):
    from .visibility_cnn import counts, metrics, projection

    manifest_hash = digest(args.manifest)
    label_dirs = {"sam2": args.sam2, "sam3": args.sam3}
    metadata = {name: json.loads((d / "segmentation.json").read_text()) for name, d in label_dirs.items()}
    depth_info = json.loads((args.depth / "depth.json").read_text())
    for record in [depth_info, *metadata.values()]:
        if record["manifest_sha256"] != manifest_hash:
            raise ValueError("Inputs do not use the same frozen pair manifest")
    for name, src_info in metadata.items():
        if src_info.get("model", "sam2") != name:
            raise ValueError(f"Wrong segmenter for {name}")

    args.output.mkdir(parents=True, exist_ok=False)
    totals, pairs = {}, {}
    for source, ref, rgb, native_width in sources(args, rows):
        with np.load(args.depth / (source + ".npz")) as data:
            if data["rgb_sha256"].item() != sha256(rgb.tobytes()).hexdigest():
                raise ValueError("DA3 and SAM source images differ")
            depth = data["depth"]
        labels = {"reproject_only": np.ones(depth.shape, np.uint16)}
        for name, folder in label_dirs.items():
            file = folder / (source + "-labels.png")
            if digest(file) != metadata[name]["sources"][source]["label_sha256"]:
                raise ValueError(f"Changed label map {file}")
            if not np.array_equal(cv2.imread(str(folder / (source + ".png")))[:, :, ::-1], rgb):
                raise ValueError("SAM input does not match the frozen source view")
            labels[name] = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        for r in rows:
            if source != f"{r['scene']}-{r['source_frame']}":
                continue
            with np.load(args.frames / r["scene"] / (r["target_frame"] + ".npz")) as frame:
                cam, _ = view_camera(frame, r["yaw_deg"], native_width)
            with np.load(args.frozen / (r["id"] + ".npz")) as data:
                base = holes(projection(data))
                band = edit_band(base)
                masks = {"geometry": base}
                for name, regions in labels.items():
                    masks[name] = snap(base, band, raster_labels(depth, regions, ref, cam))
                if r["route"] == "yaw":
                    masks["rotation_frustum"] = np.where(band, rotation_frustum(ref, cam), base)
                dest = args.output / (r["id"] + ".npz")
                dest.parent.mkdir(exist_ok=True, parents=True)
                np.savez_compressed(dest, **masks)
                # Only score once the candidates have been fixed.
                valid, edit, hidden = data["valid"], data["edit"], data["hidden"]
                if int(valid.sum()) != r["valid"] or int(hidden.sum()) != r["true_hidden"]:
                    raise ValueError(f"Frozen annotations disagree with the manifest for {r['id']}")
                arms = {}
                for name, mask in masks.items():
                    change = mask != base
                    if np.any(change & ~band):
                        raise ValueError(f"{name} changed pixels outside the fixed band")
                    v = counts(mask, edit, valid, hidden)
                    arms[name] = metrics(v) | {
                        "changed_valid": int((change & valid).sum()),
                        "changed_outside_band": 0,
                    }
                    for group in ("all", r["route"], r["scene"] + "/" + r["route"]):
                        if group == "all" and name == "rotation_frustum":
                            continue
                        bucket = totals.setdefault(group, {})
                        bucket[name] = bucket.get(name, np.zeros_like(v)) + v
            pairs[r["id"]] = {
                "scene": r["scene"],
                "route": r["route"],
                "valid": r["valid"],
                "arms": arms,
                "baseline_fp_outside_band": int((valid & base & ~edit & ~band).sum()),
                "baseline_fn_outside_band": int((valid & ~base & edit & ~band).sum()),
            }
    write_report(
        args.output / "comparison.json",
        {
            "manifest_sha256": manifest_hash,
            "band_px": RADIUS,
            "depth": depth_info["checkpoint"],
            "models": {name: value["checkpoint_sha256"] for name, value in metadata.items()},
            "pairs": pairs,
            "groups": {
                group: {name: metrics(v) for name, v in arms.items()} for group, arms in totals.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    for mode, extra in (
        ("segment", ("checkpoint",)),
        ("depth", ("checkpoint",)),
        ("compare", ("frozen", "depth", "sam2", "sam3")),
    ):
        sub = subs.add_parser(mode)
        for key in ("frames", "manifest", "output", *extra):
            sub.add_argument("--" + key, type=Path, required=True)
        if mode == "segment":
            sub.add_argument("--model", choices=("sam2", "sam3"), required=True)
            sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    {"segment": segment, "depth": estimate_depth, "compare": compare}[args.mode](
        args, test_rows(args.frames, args.manifest)
    )

"""Prepare common RGB-only inputs and score both masks on chronological Hypersim val pairs."""

import argparse
import csv
import json
from collections import Counter
from functools import reduce
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .geometry import Cloud, initialize
from .hypersim_visibility import view, view_camera, visibility
from .keyframe_mask import Keyframe, MAX_HISTORY, legacy_edit
from .town_memory import Projection, holes, observe


def chronological_pairs(frames, manifest, *, partition):
    with (frames / "split.csv").open() as f:
        released = {(row["scene_name"], int(row["frame_id"])) for row in csv.DictReader(f)
                    if row["camera_name"] == "cam_00" and row["included_in_public_release"] == "True"
                    and row["split_partition_name"] == partition}
    rows = [r for r in json.loads(manifest.read_text())["rows"] if r["id"].startswith(partition + "/")]
    kept = []
    for row in rows:
        scene = row["scene"]
        src, dst = row["source_frame"], row["target_frame"]
        if src > dst:
            continue
        if (row["route"] == "yaw") != (src == dst):
            raise ValueError(f"Unexpected chronology: {row['id']}")
        available = sorted(f.stem for f in (frames / scene).glob("[0-9][0-9][0-9][0-9].npz")
                           if f.stem <= src and (scene, int(f.stem)) in released)
        if not available or available[-1] != src or (scene, int(dst)) not in released:
            raise ValueError(f"Missing released frame for {row['id']}")
        kept.append((row, available[-MAX_HISTORY:]))
    if not kept or len(set(r["id"] for r, _ in kept)) != len(kept):
        raise ValueError("Empty or duplicated chronological set")
    return kept, len(rows) - len(kept)


def validation_pairs(frames, manifest):
    return chronological_pairs(frames, manifest, partition="val")


def prepare(args, pairs):
    from depth_anything_3.api import DepthAnything3
    from .completion import BUDGET
    from .cuda import MemoryBudget, Renderer
    from .re10k import estimate_one

    args.prepared.mkdir(parents=True, exist_ok=False)
    renderer = Renderer(far_plane=200.)
    with MemoryBudget(BUDGET) as budget, budget.measure("prepare"):
        model = DepthAnything3.from_pretrained(args.da3).eval().to("cuda")
        for scene in sorted({r["scene"] for r, _ in pairs}):
            dest = args.prepared / scene
            dest.mkdir()
            clouds = {}
            for row, history in [(r, h) for r, h in pairs if r["scene"] == scene]:
                for frame_id in history:
                    if frame_id not in clouds:
                        with np.load(args.frames / scene / (frame_id + ".npz")) as f:
                            width = f["rgb"].shape[1]
                            cam, rgb, _ = view(f, 0, rgb_only=True)
                        depth = estimate_one(model, rgb, cam)
                        clouds[frame_id] = initialize(cam, rgb, depth, 2, 1, max_depth_m=200.)
                        np.savez_compressed(dest / f"depth-{frame_id}.npz", depth=depth,
                                            rgb_sha256=sha256(rgb.tobytes()).hexdigest())
                with np.load(args.frames / scene / (row["target_frame"] + ".npz")) as f:
                    target, _ = view_camera(f, row["yaw_deg"], width)
                render = observe(reduce(Cloud.append, [clouds[i] for i in history]), target, renderer)
                np.savez_compressed(dest / Path(row["id"]).name, history=history, **{
                    k: getattr(render, k) for k in ("rgb", "depth", "alpha", "supported")})
    write_report(args.prepared / "prepare.json", dict(da3=args.da3.name, pairs_sha256=digest(args.manifest),
                 max_history=MAX_HISTORY, rows=len(pairs), vram=budget.report()))


def union_visibility(keys, target, target_z):
    seen, definitely_new = np.zeros(target_z.shape, bool), np.ones(target_z.shape, bool)
    hidden_any = np.zeros_like(seen)
    for source, source_z in keys:
        valid, new, hidden = visibility(source, source_z, target, target_z)
        seen |= valid & ~new
        definitely_new &= valid & new
        hidden_any |= hidden
    return seen | definitely_new, definitely_new, definitely_new & hidden_any


def counts(mask, valid, truth, hidden):
    return dict(fp=int((valid & ~truth & mask).sum()), fn=int((valid & truth & ~mask).sum()),
                tp=int((valid & truth & mask).sum()), tn=int((valid & ~truth & ~mask).sum()),
                hidden_tp=int((mask & hidden).sum()), hidden=int(hidden.sum()))


def aggregate(rows):
    output = {"pairs": len(rows)}
    for name in ("geometry", "keyframes", "latest_only"):
        c = Counter()
        for row in rows:
            c.update(row[name])
        fp, fn, tp, tn = [c[k] for k in ("fp", "fn", "tp", "tn")]
        output[name] = dict(c, hidden_recall=c["hidden_tp"] / c["hidden"] if c["hidden"] else None,
                            fpr=fp / max(1, tn + fp), fnr=fn / max(1, tp + fn), iou=tp / max(1, fp + tp + fn))
    a, b = output["geometry"], output["keyframes"]
    output.update(delta_fp=b["fp"] - a["fp"], delta_fn=b["fn"] - a["fn"],
                  passes=b["fp"] <= a["fp"] and b["fn"] < a["fn"],
                  passing_pairs=sum(r["keyframes"]["fp"] <= r["geometry"]["fp"]
                                    and r["keyframes"]["fn"] < r["geometry"]["fn"] for r in rows))
    return output


def evaluate(args, pairs, excluded):
    prep = json.loads((args.prepared / "prepare.json").read_text())
    if (prep["pairs_sha256"], prep["rows"], prep["max_history"]) != (digest(args.manifest), len(pairs), MAX_HISTORY):
        raise ValueError("Prepared render provenance differs from evaluation manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, sources = [], {}
    for row, history in pairs:
        scene = row["scene"]
        prepared, frames = args.prepared / scene, args.frames / scene
        keys, source_truth = [], []
        for i in history:
            if (scene, i) not in sources:
                with np.load(frames / (i + ".npz")) as f, np.load(prepared / f"depth-{i}.npz") as d:
                    source, rgb, z = view(f, 0)
                    if sha256(rgb.tobytes()).hexdigest() != d["rgb_sha256"].item():
                        raise ValueError(f"DA3 source pixels differ for {scene}/{i}")
                    sources[scene, i] = Keyframe(i, source, d["depth"], rgb), z
            key, z = sources[scene, i]
            keys.append(key)
            source_truth.append((key.camera, z))
        with np.load(frames / (row["target_frame"] + ".npz")) as f:
            target, _, target_z = view(f, row["yaw_deg"])
        with np.load(prepared / (Path(row["id"]).name + ".npz")) as data:
            if data["history"].tolist() != history:
                raise ValueError(f"Different source frames in common render: {row['id']}")
            render = Projection(*(data[k] for k in ("rgb", "depth", "alpha", "supported")))
        baseline = holes(render)
        edit, _, _, info = legacy_edit(target, render, baseline, keys)
        if info["mode"] != {"yaw": "rotation", "translation": "translation"}[row["route"]]:
            raise ValueError(f"Pose disagrees with route label: {row['id']}")
        latest = legacy_edit(target, render, baseline, keys[-1:])[0] if len(keys) > 1 else edit
        valid, truth, hidden = union_visibility(source_truth, target, target_z)
        rows.append(dict(id=row["id"], scene=scene, route=row["route"], history=history, baseline_m=row["baseline_m"],
                         geometry=counts(baseline, valid, truth, hidden), keyframes=counts(edit, valid, truth, hidden),
                         latest_only=counts(latest, valid, truth, hidden), mask=info))
        file = args.output / (row["id"] + ".npz")
        file.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(file, geometry=baseline, keyframes=edit, latest_only=latest, valid=valid, truth=truth, hidden=hidden)
        print(row["id"], flush=True)
    groups = {"all": rows}
    for route in ("yaw", "translation"):
        subset = [r for r in rows if r["route"] == route]
        groups[route] = subset
        for scene in sorted({r["scene"] for r in subset}):
            groups[f"{route}/{scene}"] = [r for r in subset if r["scene"] == scene]
        for label, multi in (("multi", True), ("single", False)):
            group = [r for r in subset if (len(r["history"]) > 1) == multi]
            if group:
                groups[f"{route}/{label}"] = group
    write_report(args.output / "metrics.json", dict(preparation=prep, excluded_backward_pairs=excluded,
                 official_split_sha256=digest(args.frames / "split.csv"), unique_sources=len(sources),
                 groups={k: aggregate(v) for k, v in groups.items()}, rows=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "score"):
        sub = stages.add_parser(stage)
        sub.add_argument("--partition", choices=("train", "val"), default="val")
        for name in ("frames", "manifest", "prepared", "da3" if stage == "prepare" else "output"):
            sub.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    pairs, excluded = chronological_pairs(args.frames, args.manifest, partition=args.partition)
    if args.stage == "prepare":
        prepare(args, pairs)
    else:
        evaluate(args, pairs, excluded)


if __name__ == "__main__":
    main()

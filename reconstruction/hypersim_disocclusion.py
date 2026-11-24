"""Audit and compare translated-view depth policies on identical chronological RGB-D cases."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from .bundle import digest
from .hypersim_keyframes import chronological_pairs, counts, union_visibility
from .hypersim_visibility import view
from .keyframe_mask import Keyframe, keyframe_edit, legacy_edit
from .town_memory import Projection, holes


def diagnosis(base, old, hidden, trace, gt_z):
    lost = hidden & base & ~old
    missed = hidden & ~old
    near = trace["nearest"]
    tol = np.maximum(0.04, 0.055 * gt_z)
    return {
        k: int(mask.sum())
        for k, mask in (
            ("hidden_lost", lost),
            ("hidden_gained", hidden & ~base & old),
            ("lost_smooth_veto", lost & trace["protected"]),
            ("lost_depth_in_front", lost & (near < gt_z - tol)),
            ("lost_depth_behind", lost & np.isfinite(near) & (near > gt_z + tol)),
            ("missed_hidden", missed),
            ("missed_with_projected_hit", missed & trace["hit"]),
            ("missed_no_hit", missed & ~trace["hit"]),
        )
    }


def meets(row):
    a, b = row["geometry"], row["revised"]
    return b["fp"] <= a["fp"] and b["hidden_tp"] > a["hidden_tp"]


def summarize(rows):
    result = {"pairs": len(rows), "passing_pairs": sum(meets(r) for r in rows)}
    for name in ("geometry", "legacy", "revised", "diagnosis"):
        c = Counter()
        for row in rows:
            c.update(row[name])
        result[name] = dict(c)
        if name != "diagnosis":
            result[name].update(
                fpr=c["fp"] / (c["tn"] + c["fp"]),
                hidden_recall=c["hidden_tp"] / c["hidden"] if c["hidden"] else None,
            )
    result["meets_scene_gate"] = meets(result)
    return result


def run(args):
    cv2.setNumThreads(1)
    pairs, _ = chronological_pairs(args.frames, args.manifest, partition=args.partition)
    prep = json.loads((args.prepared / "prepare.json").read_text())
    if (prep["pairs_sha256"], prep["max_history"], prep["rows"]) != (
        digest(args.manifest),
        3,
        len(pairs),
    ):
        raise ValueError("Prepared inputs do not match this split and manifest")
    if args.partition == "val" and args.frozen is None:
        raise ValueError(
            "Supply the original validation masks to verify paired comparisons"
        )
    args.output.mkdir(exist_ok=False, parents=True)
    rows = []
    ablations = {}
    for row, history in pairs:
        if row["route"] != "translation":
            continue
        scene = row["scene"]
        folder = args.prepared / scene
        keys, truth_sources = [], []
        for i in history:
            with (
                np.load(args.frames / scene / (i + ".npz")) as f,
                np.load(folder / f"depth-{i}.npz") as d,
            ):
                cam, rgb, z = view(f, 0)
                if sha256(rgb.tobytes()).hexdigest() != d["rgb_sha256"].item():
                    raise ValueError("Source depth and RGB differ")
                keys.append(Keyframe(i, cam, d["depth"], rgb))
                truth_sources.append((cam, z))
        with np.load(args.frames / scene / (row["target_frame"] + ".npz")) as f:
            target, _, z = view(f, 0)
        with np.load(folder / (Path(row["id"]).name + ".npz")) as data:
            if data["history"].tolist() != history:
                raise ValueError("Prepared history differs from chronological history")
            render = Projection(
                *(data[k] for k in ("rgb", "depth", "alpha", "supported"))
            )
        base = holes(render)
        trace = {}
        old = legacy_edit(target, render, base, keys, trace=trace)[0]
        new, _, _, info = keyframe_edit(target, render, base, keys)
        valid, truth, hidden = union_visibility(truth_sources, target, z)
        file = Path(row["id"] + ".npz")
        if args.frozen:
            with np.load(args.frozen / file) as archive:
                for k, computed in (
                    ("geometry", base),
                    ("keyframes", old),
                    ("valid", valid),
                    ("truth", truth),
                    ("hidden", hidden),
                ):
                    if not np.array_equal(archive[k], computed):
                        raise ValueError(f"Frozen {k} differs for {file}")
        masks = {"geometry": base, "legacy": old, "revised": new}
        if args.ablate:
            totals = ablations.setdefault(
                scene,
                {k: Counter() for k in ("full", "no_rgb_scale", "no_stretch_filter")},
            )
            totals["full"].update(counts(new, valid, truth, hidden))
            for name, options in (
                ("no_rgb_scale", {"calibrate": False}),
                ("no_stretch_filter", {"max_stretch": None}),
            ):
                variant = keyframe_edit(target, render, base, keys, **options)[0]
                totals[name].update(counts(variant, valid, truth, hidden))
        rows.append(
            dict(
                id=row["id"],
                scene=scene,
                history=history,
                info=info,
                diagnosis=diagnosis(base, old, hidden, trace, z),
                **{k: counts(v, valid, truth, hidden) for k, v in masks.items()},
            )
        )
        (args.output / file.parent).mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            args.output / file, **masks, valid=valid, truth=truth, hidden=hidden
        )
    if args.ablate:
        write_report(args.output / "ablation.json", ablations)
    groups = {
        scene: summarize([r for r in rows if r["scene"] == scene])
        for scene in sorted({r["scene"] for r in rows})
    }
    write_report(
        args.output / "metrics.json",
        {
            "partition": args.partition,
            "preparation": prep,
            "groups": groups,
            "all": summarize(rows),
            "rows": rows,
            "split_sha256": digest(args.frames / "split.csv"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--partition", choices=("train", "val"), required=True)
    for name in ("frames", "manifest", "prepared", "output", "frozen"):
        p.add_argument("--" + name, type=Path, required=name != "frozen")
    run(p.parse_args())

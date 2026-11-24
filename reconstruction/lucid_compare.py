"""Evaluate fixed poses, frozen RGB-D replay arms and approximate footprint placement."""

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_world as world
from .gaussian_cpu import render
from .geometry import interior
from .harbor_preview_fusion import compare
from .keyframe_mask import optical_center
from .town import load_world

OUT = world.OUT


def replay(rows, final):
    half = len(rows) // 2
    early = final.take(final.sources < half)
    all_rays = early
    novel = early
    scaled = early
    history = []
    for i, r in enumerate(rows):
        cam = patrol.camera(r["pose"])
        folder = OUT / "frames" / r["id"]
        with (
            np.load(folder / "frame.npz") as f,
            np.load(folder / "registration.npz") as d,
        ):
            if i >= half:
                full = world.new_layer(
                    cam, f["rgb"], d["z"], np.ones_like(d["supported"]), i
                )
                all_rays = all_rays.append(full)
                add = world.new_layer(cam, f["rgb"], d["z"], ~d["supported"], i)
                novel = novel.append(add)
                scaled_depth = np.where(np.isfinite(d["z"]), d["scaled"], np.nan)
                add = world.new_layer(cam, f["rgb"], scaled_depth, ~d["supported"], i)
                scaled = scaled.append(world.protect(add, history))
            dz = np.where(f["known"], d["source_depth"], d["z"])
            history.append((cam, np.where(interior(dz) & ~f["sky"], dz, np.nan)))
    return early, {
        "repeat_all": all_rays,
        "new_rays": novel,
        "scale_only_protected": scaled,
        "seam_protected": final,
    }


def placement(scene, cam, rect):
    obs = render(scene, cam)
    return placement_rays(obs, cam, rect)


def placement_rays(obs, cam, rect):
    a, b, c, d = rect
    h, w = obs.depth.shape
    # Central strip looks toward the mapped building; measure world XZ distance to its rough footprint.
    yy, xx = np.indices((h, w))
    core = (abs(xx - (w - 1) / 2) <= w * 0.16) & (abs(yy - (h - 1) / 2) <= h * 0.15)
    xyz = optical_center(cam) + cam.rays() * obs.depth[..., None]
    gap = np.hypot(
        np.maximum(np.maximum(a - xyz[..., 0], xyz[..., 0] - c), 0),
        np.maximum(np.maximum(b - xyz[..., 2], xyz[..., 2] - d), 0),
    )
    use = core & obs.supported & (xyz[..., 1] > 0.4)
    return np.array([core.sum(), use.sum(), (use & (gap <= 0.75)).sum()], int)


def overlap_depth(rows):
    records = []
    for row in rows:
        folder = OUT / "frames" / row["id"]
        with (
            np.load(folder / "frame.npz") as f,
            np.load(folder / "registration.npz") as reg,
        ):
            mask = (
                f["known"]
                & ~f["sky"]
                & np.isfinite(reg["scaled"])
                & (reg["source_depth"] > 0.1)
            )
            if not mask.any():
                continue
            old = reg["source_depth"][mask]
            raw = f["raw"][mask]
            scaled = reg["scaled"][mask]
            records.append(
                {
                    "id": row["id"],
                    "pixels": int(mask.sum()),
                    "scale": row["scale"],
                    "previous_p10_median_p90_m": np.percentile(
                        old, [10, 50, 90]
                    ).tolist(),
                    "raw_p10_median_p90_m": np.percentile(raw, [10, 50, 90]).tolist(),
                    "scaled_p10_median_p90_m": np.percentile(
                        scaled, [10, 50, 90]
                    ).tolist(),
                    "raw_absrel_to_previous": float(np.mean(abs(raw - old) / old)),
                    "scaled_absrel_to_previous": float(
                        np.mean(abs(scaled - old) / old)
                    ),
                }
            )
    return records


def run():
    rows = patrol.read(OUT / "generation.json")["frames"]
    initial = load_world(OUT / "shared-initial.npz")[0]
    early, arms = replay(rows, initial)
    final = load_world(OUT / "world.npz")[0]
    arms["baked"] = final
    prior = load_world(patrol.OUT / "fusion-geometry-control/world.npz")[0]
    old_map = load_world(patrol.OUT / "landmark-references/map-draft.npz")[0]
    pose_rows = patrol.read(patrol.OUT / "plan.json")["inspection"]
    evals = {k: [] for k in arms}
    base_comparison = []
    shared_with_train = 0
    for name, p in pose_rows:
        cam = patrol.camera(p)
        before = render(early, cam)
        shared_with_train += int(any(np.allclose(p, r["pose"]) for r in rows))
        for k, scene in arms.items():
            rr = render(scene, cam)
            evals[k].append({"pose": name, **compare(before, rr)})
        base_comparison.append(
            {
                "pose": name,
                "previous_patrol": int(render(prior, cam).supported.sum()),
                "previous_footprint_replacement": int(
                    render(old_map, cam).supported.sum()
                ),
                "new": int(rr.supported.sum()),
            }
        )
    names = list(evals["baked"][0])[1:]
    numbers = {
        k: {n: sum(r[n] for r in records) for n in names}
        for k, records in evals.items()
    }
    numbers_old = {
        k: sum(r[k] for r in base_comparison) for k in list(base_comparison[0])[1:]
    }
    rects = {
        b["id"]: b["footprint_m"]
        for b in patrol.read(world.design.PLAN)["map"]["buildings"]
    }
    footprint = {}
    for r in rows:
        cam = patrol.camera(r["pose"])
        if not r["target"]:
            continue
        n = r["target"]
        # Only the front/translated camera is looking at the center; omit its pan.
        if "pan" in r["view"]:
            continue
        entry = footprint.setdefault(n, {"previous": [0, 0, 0], "new": [0, 0, 0]})
        for k, c in [("previous", old_map), ("new", final)]:
            entry[k] = (np.array(entry[k]) + placement(c, cam, rects[n])).tolist()
    write_report(
        OUT / "comparison.json",
        {
            "prefix_length": len(rows) // 2,
            "inspection": len(pose_rows),
            "training_pose_matches": shared_with_train,
            "totals": numbers,
            "by_pose": evals,
            "coverage": numbers_old,
            "coverage_by_pose": base_comparison,
            "placement": footprint,
            "gaussians": {k: len(v) for k, v in arms.items()},
            "per_keyframe_depth": overlap_depth(rows),
            "denominator": len(pose_rows) * 384 * 216,
        },
    )
    print(numbers, numbers_old, flush=True)


if __name__ == "__main__":
    run()

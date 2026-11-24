"""Recover learned fusion candidates subject to joint rendering on independent survey cameras."""

import argparse

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_pose_cycle as cycle
from .gaussian_cpu import fragments, render
from .gaussian_wall_evidence import WallEvidence
from .harbor_learned_preview import read
from .harbor_wall_audit import OUT, parent
from .hypersim_splat_acceptance import scores
from .town import save_world


def witnesses():
    survey = read(cycle.ROOT / "global-guard.json")["survey"]
    manifest = read(cycle.ROOT / "plan.json")
    poses = [v["pose"] for v in survey]
    # Separate spatial probes around the original stations, covering all headings.
    layout = cycle.outline.outline(read(cycle.PLAN))
    for _, p in manifest["stations"]:
        for side in (-1, 1):
            direction = np.deg2rad(p[2] + 90)
            loc = np.array(p[:2]) + side * 0.75 * np.array([np.cos(direction), np.sin(direction)])
            if cycle.walking.segment(layout, p[:2], loc):
                poses.extend([[*loc, (p[2] + 30 + turn) % 360] for turn in range(0, 360, 60)])
    seen = {tuple(np.round(p, 5)) for p in poses}
    if seen & {tuple(np.round(p, 5)) for _, p in manifest["inspection"]}:
        raise ValueError("Inspection camera leakage")
    return poses, len(survey)


def filter_joint(base, layer, ids, safe):
    """Conservative supplementary views, then actual combined-splat depth change on every survey ray."""
    previous = base.append(layer.take(safe))
    poses, original = witnesses()
    selected = ids.copy()
    extra_veto = 0
    group_veto = 0
    # Remove ambiguous boundary footprints under small changes in viewing position.
    for p in poses[original:]:
        if not len(selected):
            break
        cam = cycle.patrol.camera(p)
        obs = render(previous, cam)
        px, idx, z, _ = fragments(layer.take(selected), cam)
        floor = np.where(obs.supported, obs.depth - np.maximum(0.05, 0.025 * obs.depth), 0).astype("f4")
        limit = cv2.dilate(floor, np.ones((3, 3), np.uint8))
        bad = np.unique(idx[z < limit.ravel()[px]])
        keep = np.ones(len(selected), bool)
        keep[bad] = False
        selected = selected[keep]
        extra_veto += len(bad)
    # Filtering a set can change the renderer's mean/median branch, so recheck
    # the final set until an entire pass leaves it unchanged.
    while len(selected):
        bad = set()
        for p in poses:
            cam = cycle.patrol.camera(p)
            before = render(previous, cam)
            after = render(previous.append(layer.take(selected)), cam)
            conflict = (
                before.supported
                & after.supported
                & (after.depth < before.depth - np.maximum(0.05, 0.025 * before.depth))
            )
            if not conflict.any():
                continue
            px, idx, _, _ = fragments(layer.take(selected), cam)
            bad.update(idx[conflict.ravel()[px]].tolist())
        if not bad:
            break
        take = np.ones(len(selected), bool)
        take[list(bad)] = False
        group_veto += len(bad)
        selected = selected[take]
    return selected, {
        "nearby_views": len(poses) - original,
        "joint_views": len(poses),
        "nearby_veto": extra_veto,
        "joint_veto": group_veto,
    }


def run():
    base, layer = parent()
    cached = np.load(OUT / "harbor-evidence.npz")
    safe = cached["first"] < 0
    with np.load(OUT / "fusion-policy.npz") as ck:
        pred = scores(cached["x"], ck)
        cut = float(ck["threshold"])
    passed = pred >= cut
    extra = np.flatnonzero(~safe & passed & ~cached["single"])
    retained, checks = filter_joint(base, layer, extra, safe)
    masks = {"fusion-ml": safe | passed, "fusion-ml-protected": safe.copy()}
    masks["fusion-ml-protected"][retained] = True
    manifest = read(cycle.ROOT / "plan.json")
    atlas = cycle.panorama()
    results = {}
    pictures = {}
    for arm, mask in masks.items():
        dest = cycle.ROOT / arm
        dest.mkdir(exist_ok=True)
        save_world(dest / "world.npz", base.append(layer.take(mask)), cycle.SKY)
        results[arm], pictures[arm] = cycle.compare_tour(arm, manifest, atlas)
    old = read(cycle.ROOT / "global-guard.json")["inspection"]["learned"]
    protected = results["fusion-ml-protected"]
    deltas = []
    for a, b in zip(old["poses"], protected["poses"], strict=True):
        if a["name"] != b["name"]:
            raise ValueError("Mismatched inspection")
        deltas.append((b["new_support"] - a["new_support"], b["name"]))
    chosen = [v[1] for v in sorted(deltas, reverse=True)[:3]]
    rows = []
    for name in chosen:
        _, rgb, overlay = pictures["fusion-ml-protected"][name]
        pose = dict(manifest["inspection"])[name]
        cam = cycle.patrol.camera(pose)
        old_rgb, _ = cycle.observe(base.append(layer.take(safe)), cam, atlas)
        rows.append(np.hstack([cv2.resize(im, (280, 158)) for im in (old_rgb.rgb, rgb, overlay)]))
        cv2.putText(rows[-1], name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (28, 18, 13), 2)
        cv2.putText(rows[-1], name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (252, 244, 240), 1)
    cycle.save_rgb(OUT / "comparison.png", np.vstack(rows))
    np.savez_compressed(OUT / "decision.npz", scores=pred, previous=safe, learned=passed, recovered=retained)
    write_report(
        OUT / "harbor.json",
        dict(
            previous=int(safe.sum()),
            learned_additions=int((passed & ~safe).sum()),
            no_single_risk=len(extra),
            released=len(retained),
            **checks,
            previous_totals=old["totals"],
            arms=results,
        ),
    )
    cycle.viewer(manifest, False, guarded=True)
    print([(k, v["totals"]) for k, v in results.items()], checks, flush=True)


def verify():
    # Independent confirmation on real renders, stratified by the archived diagnosis.
    base, layer = parent()
    d = np.load(OUT / "harbor-evidence.npz")
    pose_list = read(cycle.ROOT / "global-guard.json")["survey"]
    rng = np.random.default_rng(378712)
    rows = []
    for i in (61, 90, 91):
        cam = cycle.patrol.camera(pose_list[i]["pose"])
        ids = np.flatnonzero(d["first"] == i)
        ids = rng.choice(ids, min(12, len(ids)), replace=False)
        ev = WallEvidence(layer.take(ids))
        before = ev.measure(base, cam)
        for local, j in enumerate(ids):
            after = render(base.append(layer.take([j])), cam)
            actual = cycle.compare(before, after)["new_foreground"] > 0
            if bool(ev.single[local]) != actual:
                raise ValueError(f"Single-splat counterfactual mismatch {i} {j}")
            rows.append({"view": i, "candidate": int(j), "occludes": actual})
    write_report(OUT / "single-render-check.json", rows)


def geometry_control():
    base, layer = parent()
    with np.load(OUT / "harbor-evidence.npz") as d:
        safe = d["first"] < 0
        extra = np.flatnonzero(~safe & ~d["single"])
    keep, checks = filter_joint(base, layer, extra, safe)
    mask = safe.copy()
    mask[keep] = True
    arm = "fusion-geometry-control"
    folder = cycle.ROOT / arm
    folder.mkdir(exist_ok=True)
    save_world(folder / "world.npz", base.append(layer.take(mask)), cycle.SKY)
    result, _ = cycle.compare_tour(arm, read(cycle.ROOT / "plan.json"), cycle.panorama())
    write_report(OUT / "geometry-control.json", dict(recovered=len(keep), **checks, inspection=result))
    print("geometry control", len(keep), result["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["run", "verify", "control"])
    a = p.parse_args()
    if a.stage == "verify":
        verify()
    elif a.stage == "control":
        geometry_control()
    else:
        run()

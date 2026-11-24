"""Trace every previous global-guard decision against real splat footprints and the renderer."""

from dataclasses import replace

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_pose_cycle as cycle
from . import harbor_wall_stereo as stereo
from .bundle import digest
from .gaussian_wall_evidence import WallEvidence, pair_evidence
from .harbor_learned_preview import read
from .lora_reconstruction import read_rgb
from .town import load_world

OUT = cycle.ROOT / "fusion-relearn"


def parent():
    base = load_world(cycle.BASE / "world.npz")[0]
    world = load_world(cycle.ROOT / "learned/world.npz")[0]
    return base, world.take(slice(len(base), None))


def run():
    from types import SimpleNamespace

    from .harbor_third_view import PLAN

    OUT.mkdir(exist_ok=True)
    base, layer = parent()
    archive = read(cycle.ROOT / "global-guard.json")
    ev = WallEvidence(layer)
    first = np.full(len(layer), -1, int)
    trace = []
    for i, w in enumerate(archive["survey"]):
        cam = cycle.patrol.camera(w["pose"])
        obs = ev.measure(base, cam)
        live = np.flatnonzero(first < 0)
        tagged = replace(layer.take(live), sources=live)
        kept = cycle.conservative_guard(tagged, [(cam, obs)]).sources
        rejected = np.setdiff1d(live, kept)
        first[rejected] = i
        if len(kept) != w["remaining"]["learned"]:
            raise ValueError("Archived guard mismatch")
        trace.append({"index": i, "name": w["name"], "pose": w["pose"], "first_rejected": len(rejected)})
    assert (first < 0).sum() == 68
    info = read(cycle.ROOT / "learned/repairs.json")
    features = []
    start = 0
    for rec in info["records"]:
        n = rec["added"]
        folder = cycle.ROOT / "learned" / rec["name"]
        if n:
            _, views = stereo.read_views(SimpleNamespace(inputs=folder / "inputs", plan=PLAN))
            sources = []
            for j, (cam, *_) in enumerate(views):
                with np.load(folder / f"joint/depth-{j}.npz") as d:
                    z = np.where(d["sky"] < 0.5, d["raw"] * rec["depth_scales"][j][0], np.nan)
                sources.append((cam, z, read_rgb(folder / f"joint/used-{j}.png")))
            features.append(pair_evidence(layer.take(slice(start, start + n)), sources))
        start += n
    x = ev.features(np.concatenate(features))
    reject = first >= 0
    categories = {
        "single_splat_moves_existing_depth": ev.single,
        "in_front_but_no_single_depth_change": ~ev.single & ev.intersects_front,
        "depth_margin_only": ~ev.single & ~ev.intersects_front & ev.intersects_margin,
        "box_without_conflicting_ellipse": ~ev.single & ~ev.intersects_front & ~ev.intersects_margin,
    }
    reasons = {k: int((v & reject).sum()) for k, v in categories.items()}
    if sum(reasons.values()) != int(reject.sum()):
        raise ValueError("Nonexclusive reasons")
    np.savez_compressed(OUT / "harbor-evidence.npz", x=x, first=first, single=ev.single, **categories)
    write_report(
        OUT / "audit.json",
        {
            "world_sha256": digest(cycle.ROOT / "learned/world.npz"),
            "total": len(layer),
            "survey": len(trace),
            "reasons": reasons,
            "retained_single_risks": int((ev.single & ~reject).sum()),
            "trace": trace,
        },
    )
    print(reasons, flush=True)


def inspection():
    from .harbor_pose_cycle import patrol

    base, layer = parent()
    old = np.load(OUT / "harbor-evidence.npz")
    d = np.load(OUT / "decision.npz")
    ev = WallEvidence(layer)
    for _, pose in read(cycle.ROOT / "plan.json")["inspection"]:
        ev.measure(base, patrol.camera(pose))
    reasons = {}
    for name in (
        "single_splat_moves_existing_depth",
        "in_front_but_no_single_depth_change",
        "depth_margin_only",
        "box_without_conflicting_ellipse",
    ):
        ids = old[name] & (old["first"] >= 0)
        reasons[name] = {"total": int(ids.sum()), "individual_occlusion_on_49": int((ids & ev.single).sum())}
    write_report(
        OUT / "inspection-audit.json",
        {
            "archive_rejections": reasons,
            "newly_accepted_individual_occlusions": int(ev.single[d["recovered"]].sum()),
        },
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", default="survey", nargs="?", choices=["survey", "inspection"])
    if p.parse_args().stage == "inspection":
        inspection()
    else:
        run()

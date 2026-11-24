"""Score frozen fusion decisions on independently measured wall interventions across captured views."""

from dataclasses import replace

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from . import hypersim_splat_acceptance as fit
from .gaussian_cpu import render
from .gaussian_wall_evidence import WallEvidence
from .geometry import initialize
from .harbor_pose_cycle import conservative_guard
from .harbor_wall_audit import OUT
from .hypersim_visibility import view
from .lora_reconstruction import read_rgb


def run():
    ck = dict(np.load(OUT / "fusion-policy.npz"))
    out = {}
    for group in ("validation", "test"):
        results = {}
        for _, scene, frame, folder in bench.rows(group):
            source, rgb, target_file, cams = bench.cameras(scene, frame)
            z = bench.old_depth(group, scene, frame, rgb)
            base = initialize(source, rgb, z, 2, 1, max_depth_m=200)
            with np.load(fit.DATA / group / f"{scene}-{frame:04}.npz") as rec:
                take = np.linspace(
                    0, len(rec["row"]) - 1, min(3000, len(rec["row"])), dtype=int
                )
                if not len(take):
                    continue
                selected = fit.scores(rec["x"][take], ck) >= ck["threshold"]
                correct = (
                    abs(rec["z"][take] - rec["truth"][take])
                    <= 0.10 * rec["truth"][take]
                )
                side = int(rec["side"])
                indices = rec["row"][take]
            with np.load(folder / "features.npz") as d:
                depth, ok = fit.propose(d, side)
                field = np.full((cams[0].height, cams[0].width), np.nan, "f4")
                field[d["y"][ok], d["x"][ok]] = depth[ok]
            world = initialize(
                cams[0], read_rgb(folder / "used-0.png"), field, 1, 1, max_depth_m=200
            )
            layer = world.take(np.searchsorted(np.flatnonzero(ok), indices))
            layer = replace(
                layer, covars=layer.covars * 4, sources=np.arange(len(layer))
            )
            live = layer
            witnesses = [source, cams[0], cams[side]]
            for c, deg in [(source, -36), (source, 36), (cams[0], -54), (cams[0], 54)]:
                angle = np.deg2rad(deg)
                r = np.array(
                    [
                        [np.cos(angle), 0, -np.sin(angle)],
                        [0, 1, 0],
                        [np.sin(angle), 0, np.cos(angle)],
                    ]
                )
                witnesses.append(replace(c, world_to_camera=r @ c.world_to_camera))
            for c in witnesses:
                live = conservative_guard(live, [(c, render(base, c))])
            rejected = np.ones(len(layer), bool)
            rejected[live.sources] = False
            e = WallEvidence(layer)
            files = sorted((bench.FRAMES / scene).glob("????.npz"))
            k = files.index(target_file)
            for f in dict.fromkeys(
                [
                    bench.FRAMES / scene / f"{frame:04}.npz",
                    target_file,
                    files[min(k + 1, len(files) - 1)],
                    files[min(k + 3, len(files) - 1)],
                ]
            ):
                with np.load(f) as raw:
                    c, _, truth = view(raw, 0)
                    e.measure(base, c, truth=truth, measure=False)
            safe = rejected & e.gt_observed & ~e.gt_wall & correct
            risk = rejected & e.gt_wall
            stats = {
                "sampled": len(layer),
                "box_rejected": int(rejected.sum()),
                "safe_correct": int(safe.sum()),
                "safe_correct_accepted": int((safe & selected).sum()),
                "wall": int(risk.sum()),
                "wall_accepted": int((risk & selected).sum()),
            }
            totals = results.setdefault(scene, dict.fromkeys(stats, 0))
            for name, val in stats.items():
                totals[name] += val
        out[group] = results
    write_report(OUT / "heldout-wall-labels.json", out)
    print(out, flush=True)


def validation_proposals():
    totals = {}
    for group, scene, frame, folder in bench.rows("validation"):
        with (
            np.load(fit.DATA / group / f"{scene}-{frame:04}.npz") as cached,
            np.load(folder / "features.npz") as d,
        ):
            hidden = d["hidden"]
            truth = d["truth"][:, None]
            correct = hidden[:, None] & (
                abs(d["prior"][:, None] * bench.SCALES - truth) <= 0.10 * truth
            )
            score = fit.hypothesis_costs(d, int(cached["side"]))
            best = score.argmin(1)
            eligible = correct & np.isfinite(score)
            stats = {
                "all_hidden": int(d["total_hidden"]),
                "inside_candidate_rows": int(hidden.sum()),
                "correct_among_11": int(correct.any(1).sum()),
                "after_source_guard": int((correct & d["allowed"]).any(1).sum()),
                "after_pair_checks": int(eligible.any(1).sum()),
                "top1_before_acceptance": int(
                    eligible[np.arange(len(best)), best].sum()
                ),
            }
            summary = totals.setdefault(scene, dict.fromkeys(stats, 0))
            for name, n in stats.items():
                summary[name] += n
    write_report(OUT / "validation-candidate-stages.json", totals)
    print(totals)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-stages", action="store_true")
    if parser.parse_args().candidate_stages:
        validation_proposals()
    else:
        run()

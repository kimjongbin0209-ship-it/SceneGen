"""Fit the two-stage selector on training scenes; freeze validation choices before evaluation."""

import argparse
import json
from collections import Counter

import numpy as np
import torch

from pose_validation.__main__ import write_report

from . import hypersim_commit_learning as learning
from . import hypersim_fusion as bench
from . import hypersim_layered_fusion as previous
from .bundle import digest
from .hypersim_commit_routes import OUT, extra_rows, heldout_rows
from .hypersim_commit_trace import frozen
from .hypersim_layered_views import rows


def train(output=OUT, anchored=False):
    routes = list(rows("train")) + [r for r in extra_rows() if r[0] == "train"]
    rank, commit, cohorts = learning.fit(routes, anchored)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "anchored": anchored,
            "rank": rank.state_dict(),
            "commit": commit.state_dict(),
            "gate": digest(bench.GATE),
            "old_model": digest(previous.OUT / "ranker.pt"),
        },
        output / "fit.pt",
    )
    write_report(
        output / "training.json",
        {
            "scenes": cohorts,
            "routes": [[s, i] for _, s, i, _ in routes],
            "rank_seed": 440,
            "commit_seed": 441,
            "out_of_fold_by_scene": True,
        },
    )
    print("fitted", flush=True)


def gather(routes, weights):
    old, _ = frozen()
    net = learning.module(learning.N_INPUT, 1).eval()
    net.load_state_dict(weights["rank"])
    commit = learning.module(learning.N_INPUT + 7, 2).eval()
    commit.load_state_dict(weights["commit"])
    preds = {}
    labels = {}
    eligible = {}
    for sp, s, i, p in routes:
        with np.load(p / "ranking.npz") as src:
            d = {k: src[k] for k in src}
        extra = learning.extras(sp, s, i)
        for name, choices in learning.predict(
            d, extra, old, net, commit, weights.get("anchored", False)
        ).items():
            preds.setdefault(name, {})[s, i] = choices
        # Truth enters only after inference, to measure candidate availability and errors.
        reachable = np.zeros(len(d["truth"]), bool)
        for j in range(0, len(reachable), 768):
            sl = slice(j, j + 768)
            mask = previous.eligible(d["features"][sl].astype(np.float32), d["allowed"][sl], "surface")
            reachable[sl] = (
                (abs(d["depth"][sl] / np.maximum(0.001, d["truth"][sl, None]) - 1) <= 0.10) & mask
            ).any(1)
        eligible[s, i] = reachable
        labels[s, i] = {
            k: d[k] for k in ("truth", "hidden", "seen", "total_hidden", "total_seen", "fixed", "y", "x")
        }
    return labels, preds, eligible


def measured(data, pred, threshold, limit):
    return previous.controlled(data, pred, threshold, limit)


def calibrate(data, pred, base, anchored=False):
    best = None
    bounds = (
        np.r_[np.arange(-0.75, -0.049, 0.025), 0.0, 0.1, 1.0] if anchored else np.arange(0.05, 1.0, 0.025)
    )
    for lower in bounds:
        for upper in (0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.75, 1.0):
            m = measured(data, pred, lower, upper)
            _passed, utility = bench.decision(m, base)
            safe = all(v["foreground"] <= base["fixed2"][s]["foreground"] for s, v in m.items())
            obj = (safe, *utility)
            if best is None or obj > best[0]:
                best = (obj, float(lower), float(upper))
    return list(best[1:])


def ablations(data, preds, cutoffs, base):
    return {
        name: {
            "metrics": (
                m := measured(data, p, *(cutoffs["new"] if name.endswith("_new") else cutoffs["old"]))
            ),
            "passed": bench.decision(m, base)[0],
        }
        for name, p in preds.items()
    }


def cohorts(data, preds, eligible, cutoffs):
    out = {}
    for key, d in data.items():
        s = key[0]
        counts = out.setdefault(s, {})
        hidden = d["hidden"]
        pool = hidden & eligible[key]
        old_z = preds["old_old"][key][0]
        old_correct = pool & (abs(old_z / np.maximum(d["truth"], 0.001) - 1) <= 0.1)
        counts["hidden_in_pool"] = counts.get("hidden_in_pool", 0) + int(pool.sum())
        for name, m in preds.items():
            z, q, risk, _, valid = m[key]
            threshold, limit = cutoffs[name.split("_")[-1]]
            accepted = valid & (q >= threshold) & (risk <= limit)
            good = pool & valid & (abs(z / np.maximum(d["truth"], 0.001) - 1) <= 0.1)
            rec = counts.setdefault(
                name,
                {
                    "correct_top": 0,
                    "correct_accepted": 0,
                    "kept_correct_on_old_top": 0,
                    "corrected_old_wrong_top": 0,
                    "lost_old_correct_top": 0,
                },
            )
            for stat, v in [
                ("correct_top", good),
                ("correct_accepted", good & accepted),
                ("kept_correct_on_old_top", old_correct & good & accepted),
                ("corrected_old_wrong_top", ~old_correct & good),
                ("lost_old_correct_top", old_correct & ~good),
            ]:
                rec[stat] += int(v.sum())
    return out


def validate(output=OUT):
    weights = torch.load(output / "fit.pt", weights_only=True)
    if weights["gate"] != digest(bench.GATE) or weights["old_model"] != digest(previous.OUT / "ranker.pt"):
        raise ValueError("Training reference or evaluation gate changed")
    data, preds, eligible = gather(rows("validation"), weights)
    base = json.loads((bench.OUT / "validation.json").read_text())["baselines"]
    _, state = frozen()
    cutoffs = {
        "old": [state["cutoff"], state["risk"]],
        "new": calibrate(data, preds["new_new"], base, weights.get("anchored", False)),
    }
    ab = ablations(data, preds, cutoffs, base)
    weights["cutoffs"] = cutoffs
    torch.save(weights, output / "ranker.pt")
    write_report(
        output / "validation.json",
        {
            "checkpoint_sha256": digest(output / "ranker.pt"),
            "cutoffs": cutoffs,
            "metrics": ab["new_new"]["metrics"],
            "passed": ab["new_new"]["passed"],
            "ablations": ab,
            "cohorts": cohorts(data, preds, eligible, cutoffs),
            "frozen_baselines": base,
            "matched_fixed": previous.evaluate_fixed(data),
        },
    )


def test(audit=False, heldout=False, output=OUT):
    ck = output / "ranker.pt"
    val = json.loads((output / "validation.json").read_text())
    weights = torch.load(ck, weights_only=True)
    if (
        digest(ck) != val["checkpoint_sha256"]
        or weights["gate"] != digest(bench.GATE)
        or weights["old_model"] != digest(previous.OUT / "ranker.pt")
    ):
        raise ValueError("Frozen configuration changed")
    routes = [r for r in extra_rows() if r[0] == "test"] if audit else rows("test")
    if heldout:
        routes = heldout_rows()
    data, preds, eligible = gather(routes, weights)
    matched = previous.evaluate_fixed(data)
    base = matched if (audit or heldout) else json.loads((bench.OUT / "test.json").read_text())["baselines"]
    cutoffs = weights["cutoffs"]
    ab = ablations(data, preds, cutoffs, base)
    passed = ab["new_new"]["passed"]
    result = {
        "checkpoint_sha256": digest(ck),
        "metrics": ab["new_new"]["metrics"],
        "passed": passed,
        "ablations": ab,
        "cohorts": cohorts(data, preds, eligible, cutoffs),
        "baselines": base,
        "matched_fixed": matched,
        "routes": [[s, i] for s, i in data],
    }
    if not (audit or heldout):
        result["deploy"] = all(val["passed"].values()) and all(passed.values())
        for (s, i), (z, q, risk, _, valid) in preds["new_new"].items():
            keep = valid & (q >= cutoffs["new"][0]) & (risk <= cutoffs["new"][1])
            d = data[s, i]
            folder = output / "test" / s / f"{i:04}"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "selection.npz", y=d["y"][keep], x=d["x"][keep], z=z[keep])
    write_report(output / ("heldout.json" if heldout else "audit.json" if audit else "test.json"), result)


def coverage(routes):
    scenes = {}
    for _, scene, _, folder in routes:
        with np.load(folder / "ranking.npz") as d:
            truth, hidden, f = d["truth"], d["hidden"], d["features"].astype(np.float32)
            good = abs(d["depth"] / np.maximum(truth[:, None], 0.001) - 1) <= 0.1
            counts = {
                "hidden": int(d["total_hidden"]),
                "inside_edit": int(hidden.sum()),
                "depth_in_range": int((hidden & good.any(1)).sum()),
            }
            current = good & d["allowed"]
            counts["after_geometry_guard"] = int((hidden & current.any(1)).sum())
            for name, mask in (
                ("source_supported", f[..., 9] > 0.5),
                ("behind_occluder", f[..., 8] > 0.035),
                ("near_plane_depth", f[..., 2] < 0.11),
                ("near_plane_support", f[..., 3] < 1.2),
            ):
                current &= mask
                counts[name] = int((hidden & current.any(1)).sum())
            counts["after_surface_guard"] = counts["near_plane_support"]
            scenes.setdefault(scene, Counter()).update(counts)
    return scenes


def evidence():
    def read(name):
        return json.loads((OUT / name).read_text())

    gates = json.loads(bench.GATE.read_text())
    stages = {
        "official_test": coverage(rows("test")),
        "audit": coverage(r for r in extra_rows() if r[0] == "test"),
        "heldout": coverage(heldout_rows()),
    }
    results = {
        "gate_sha256": digest(bench.GATE),
        "gate": gates,
        "previous": read("previous-trace.json"),
        "training": read("anchored/training.json"),
        "coverage": stages,
        "unconstrained": {k: read(k + ".json") for k in ("validation", "test", "audit")},
        "anchored": {
            k: read("anchored/" + k + ".json")
            for k in ("validation", "test", "audit", "heldout", "render-test")
        },
    }
    write_report(bench.PROJECT / "docs/experiment-04/evidence/hypersim-commit-rank.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "validation", "test", "audit", "heldout", "evidence"))
    p.add_argument("--anchored", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    output = OUT / "anchored" if args.anchored else OUT
    if args.stage == "evidence":
        evidence()
    elif args.stage == "train":
        train(output, args.anchored)
    elif args.stage == "validation":
        validate(output)
    else:
        test(audit=args.stage == "audit", heldout=args.stage == "heldout", output=output)

"""Select thresholds on the original validation scenes and replay fixed routes without their target depths."""

import argparse
import json

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_alignment_eval as previous
from . import hypersim_fusion as bench
from . import hypersim_shared_learning as learn
from . import hypersim_wall_envelope as envelope
from .bundle import digest
from .hypersim_side_alignment import OUT as PRIOR
from .hypersim_side_alignment import dist, triplet
from .hypersim_wall_guard import FROZEN, OUT, old_prediction
from .keyframe_mask import optical_center


def vis_path(context):
    return OUT / ("v-context.npz" if context else "v.npz")


def output(context):
    return OUT / "context" if context else OUT


def weights(context):
    paths = [vis_path(context), OUT / "w.npz", FROZEN, bench.GATE]
    if context:
        paths.extend([OUT / "risk-calibration.json", OUT / "wall-envelope.npz"])
    return {p.name: digest(p) for p in paths}


def predict(group, context):
    with (
        np.load(vis_path(context)) as vis,
        np.load(OUT / "w.npz") as wall,
        np.load(PRIOR / "models/anchor-all.npz") as anchor,
    ):
        for g, sp, s, i, p, r in rig.routes("ranked"):
            if g != group:
                continue
            dest = OUT / g / s / f"{i:04}"
            t = triplet(sp, s, i, p, r)
            with np.load(dest / "local.npz") as local:
                features = local["features"].astype(np.float32)
                candidate = local["local"]
            if context:
                with np.load(dest / "context.npz") as c:
                    features = np.concatenate([features, c["features"]], axis=2)
                    candidate = c["local"]
            probability = learn.probability(features, vis)
            cloud, guards, _ = previous.projected_geometry(t, p, r)
            layer = previous.guarded(t, candidate, np.isfinite(candidate), cloud, guards)
            _, pix, _, ok = rig.point_lookup(t["a"], layer.means)
            use = np.zeros(candidate.shape, bool)
            use[pix[ok, 1], pix[ok, 0]] = True
            wall_input = learn.wall_inputs(t)
            # Source-only upper uncertainty learned on training scenes. Require
            # nonnegative clearance, including competing depths along the ray.
            upper = t["sz"] * np.exp(anchor["weights"][0, 0] + max(0, anchor["upper"][0]))
            maps = {"supper": upper, "a_rays": wall_input[-1]}
            arrays = {"visible": probability}
            for name, z in (("parent", old_prediction(g, s, i)), ("local", np.where(use, candidate, np.nan))):
                ids = np.flatnonzero(np.isfinite(z))
                danger = np.ones(z.shape, np.float32)
                for chunk in np.array_split(ids, max(1, (len(ids) + 4095) // 4096)):
                    danger.ravel()[chunk] = learn.probability(
                        learn.wall_features(t, wall_input, chunk, z.ravel()[chunk]), wall
                    )
                arrays[name] = z
                arrays[name + "_risk"] = danger
                arrays[name + "_clear"] = previous.known_competitor(t, maps, z)
                if context:
                    with np.load(OUT / "wall-envelope.npz") as fit:
                        arrays[name + "_envelope"] = envelope.clearances(t, z, fit["table"])
            dest = output(context) / g / s / f"{i:04}"
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / "prediction.npz", **arrays)
            print("prediction", g, s, i, flush=True)


def wall_pass(d, k, params):
    risk = d[k + "_risk"]
    clear = d[k + "_clear"] if "envelope" not in params else d[k + "_envelope"][..., params["envelope"]]
    return (risk <= params["risk"]) & ((clear >= 0) | (risk < params.get("bypass", 0)))


def blend(d, params, mode):
    vis = d["visible"] >= params["shared"]
    wall = {k: wall_pass(d, k, params) for k in ("parent", "local")}
    a, dz = d["parent"], d["local"]
    if mode == "parent":
        return a
    if mode == "wall_only":
        return np.where(wall["parent"], a, np.nan)
    if mode == "visibility_local":
        return np.where(vis, np.where(np.isfinite(dz), dz, a), np.nan)
    parent = np.where(vis & wall["parent"], a, np.nan)
    local = np.where(vis & wall["local"], dz, np.nan)
    first, second = (local, parent) if params["local_first"] else (parent, local)
    return np.where(np.isfinite(first), first, second)


def commit_visible(t, d, local_depths, params):
    """Online replay: classify rays, check the two independent metric depths, then apply the wall gate."""
    shared = d["visible"] >= params["shared"]
    edit = shared & t["A"][1] & ~t["A"][0].supported
    z, _, _ = old.fuse(
        t["a"],
        local_depths["A"],
        t["ca"],
        t["d"],
        local_depths["D"],
        t["cd"],
        t["D"][1],
        edit,
        t["s"],
        t["sz"],
    )
    z = np.where(np.isfinite(d["local"]), z, np.nan)
    return blend({**d, "local": z}, params, "final"), shared


def load_group(group, context):
    data = {}
    pred = {}
    witness = {}
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != group:
            continue
        dest = output(context) / g / s / f"{i:04}"
        with np.load(dest / "prediction.npz") as f:
            pred[s, i] = {k: f[k] for k in f}
        t = triplet(sp, s, i, p, r)
        truth, seen, hidden = old.lookup_truth(sp, s, i)
        data[s, i] = {
            "truth": truth,
            "seen": seen,
            "hidden": hidden,
            "total_seen": seen.sum(),
            "total_hidden": hidden.sum(),
        }
        witness[s, i] = learn.labels(t, s, truth)
    return data, pred, witness


def summarize(data, pred, params, mode):
    scores = {}
    for k, d in pred.items():
        z = blend(d, params, mode)
        scores[k] = z, np.where(np.isfinite(z), 1.0, -np.inf)
    return bench.summarize(data, scores, 0)


def visibility_scores(data, pred, labels):
    # Balance sensitivity and specificity among confirmed in-frustum shared /
    # occluded hidden rays. Scenes contribute equally regardless of pixel count.
    results = []
    for cut in np.arange(0.15, 0.91, 0.05):
        counts = {}
        for (s, i), d in pred.items():
            h = data[s, i]["hidden"]
            l = labels[s, i]
            yes = d["visible"] >= cut
            c = counts.setdefault(s, np.zeros(4))
            c += [
                np.sum(h & (l == 2) & yes),
                np.sum(h & (l == 2)),
                np.sum(h & (l == 1) & ~yes),
                np.sum(h & (l == 1)),
            ]
        rates = [(v[0] / v[1] + v[2] / v[3]) / 2 for v in counts.values() if min(v[1], v[3]) > 0]
        results.append((float(np.mean(rates)), float(cut)))
    return results


def validate(context):
    data, pred, labels = load_group("validation", context)
    base = json.loads((PRIOR / "anchor/validation.json").read_text())["baselines"]
    rates = visibility_scores(data, pred, labels)
    best = None
    bypass = json.loads((OUT / "risk-calibration.json").read_text())["max_bypass"] if context else 0
    from itertools import product

    vis_grid = [max(rates)] if not context else [v for j, v in enumerate(rates) if j % 3 == 0]
    env_grid = (0, 1, 2) if context else (None,)
    risk_grid = (0.04, 0.15, 0.35, 0.65) if context else (0.015, 0.04, 0.08, 0.15, 0.30, 0.55, 0.80, 1.0)
    for (balanced, shared), q, risk, local_first in product(vis_grid, env_grid, risk_grid, (False, True)):
        params = {"risk": risk, "shared": shared, "local_first": local_first, "bypass": bypass}
        if q is not None:
            params["envelope"] = q
        scores = summarize(data, pred, params, "final")
        _passed, objective = bench.decision(scores, base)
        safe = all(v["foreground"] <= base["fixed2"][s]["foreground"] for s, v in scores.items())
        key = (safe, *objective, balanced, -sum(v["foreground"] for v in scores.values()), -risk)
        if best is None or key > best[0]:
            best = key, params, balanced
    write_report(
        output(context) / "frozen.json",
        {
            "weights": weights(context),
            "params": best[1],
            "balanced_accuracy": best[2],
            "selected_on": "validation",
            "max_cycle_px": old.RULE["max_roundtrip_px"],
            "validation_objective": list(best[0]),
        },
    )


def audit(group, context):
    root = output(context)
    frozen = json.loads((root / "frozen.json").read_text())
    if frozen["weights"] != weights(context):
        raise ValueError("Frozen model or gate changed")
    params = frozen["params"]
    data, pred, labels = load_group(group, context)
    prior = json.loads((PRIOR / "anchor" / f"{group}.json").read_text())
    base = prior["baselines"]
    arms = {a: summarize(data, pred, params, a) for a in ("parent", "wall_only", "visibility_local", "final")}
    if arms["parent"] != prior["methods"]["joint"]:
        raise ValueError("Previous selector does not replay")
    passes = {k: bench.decision(v, base)[0] for k, v in arms.items()}
    routes = {}
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != group:
            continue
        dest = OUT / g / s / f"{i:04}"
        key = (s, i)
        d = pred[key]
        ref = data[key]
        truth = ref["truth"]
        hidden = ref["hidden"]
        seen = ref["seen"]
        t = triplet(sp, s, i, p, r)
        y = labels[key]
        visible = d["visible"] >= params["shared"]
        with np.load(dest / ("context.npz" if context else "local.npz")) as local_depths:
            z, visible = commit_visible(t, d, local_depths, params)
        np.testing.assert_allclose(z, blend(d, params, "final"), rtol=0, atol=1e-5, equal_nan=True)
        np.savez_compressed(root / g / s / f"{i:04}" / "result.npz", z=z, shared=visible)
        tol = np.maximum(0.05, 0.025 * truth)
        orig = seen & (truth - d["parent"] > tol)
        wrong = seen & (truth - z > tol)
        wall = wall_pass(d, "parent", params)
        selected_clear = (
            d["parent_envelope"][..., params["envelope"]] if "envelope" in params else d["parent_clear"]
        )
        trace = {
            "previous": int(orig.sum()),
            "negative_clearance": int((orig & (selected_clear < 0)).sum()),
            "negative_global_clearance": int((orig & (d["parent_clear"] < 0)).sum()),
            "risk_veto": int((orig & (d["parent_risk"] > params["risk"])).sum()),
            "would_survive_wall": int((orig & wall).sum()),
            "still_foreground": int((orig & wrong).sum()),
            "new_elsewhere": int((~orig & wrong).sum()),
        }
        was_correct = hidden & (abs(d["parent"] / truth - 1) <= 0.1)
        correct = hidden & (abs(z / truth - 1) <= 0.1)
        trace["old_correct"] = int(was_correct.sum())
        trace["old_correct_pass_wall"] = int((was_correct & wall).sum())
        trace["old_correct_pass_both"] = int((was_correct & wall & visible).sum())
        trace["old_correct_still_correct"] = int((was_correct & correct).sum())
        trace["new_correct"] = int((~was_correct & correct).sum())
        with (
            np.load(dest / "local.npz") as raw,
            np.load(dest / ("context.npz" if context else "local.npz")) as aligned,
        ):
            diag = {}
            for name, mask in (
                ("shared", y == 2),
                ("occluded", y == 1),
                ("unconfirmed", y < 0),
                ("outside", y == 0),
            ):
                m = hidden & mask
                diag[name] = {
                    "n": int(m.sum()),
                    "predicted_shared": int((m & visible).sum()),
                    "shared_score": dist(d["visible"][m]),
                }
                for arm in ("raw", "local"):
                    f = raw if arm == "raw" else aligned
                    cyc = f[arm + "_cycle"]
                    zz = f[arm]
                    diag[name][arm] = {
                        "cycle_before_gate": int((m & cyc).sum()),
                        "cycle_after_gate": int((m & visible & cyc).sum()),
                        "correct_depth_and_cycle": int(
                            (
                                m
                                & visible
                                & cyc
                                & (abs((f["A"] if arm == "local" else t["za"]) / truth - 1) <= 0.10)
                            ).sum()
                        ),
                        "fused_after_gate": int((m & visible & np.isfinite(zz)).sum()),
                        "fused_correct_after_gate": int((m & visible & (abs(zz / truth - 1) <= 0.10)).sum()),
                        "fused_over_truth": dist((zz / truth)[m & visible & np.isfinite(zz)]),
                    }
            m = hidden & (y == 2)
            pts = optical_center(t["a"]) + t["a"].rays()[m] * truth[m, None]
            _, px, dz_true, _ = rig.point_lookup(t["d"], pts)
            if len(px):
                u, v = px.T
                diag["shared_scales"] = {
                    "A": dist(aligned["scaleA"][m]),
                    "D": dist(aligned["scaleD"][v, u]),
                    "direct_stereo_A": int(raw["strongA"][m].sum()),
                    "direct_stereo_D": int(raw["strongD"][v, u].sum()),
                    "A_corrected_over_truth": dist(aligned["A"][m] / truth[m]),
                    "D_corrected_over_truth": dist(aligned["D"][v, u] / dz_true),
                }
                if context:
                    diag["shared_scales"].update(
                        context_A=int(aligned["anchorsA"][m].sum()),
                        context_D=int(aligned["anchorsD"][v, u].sum()),
                    )
        routes[f"{s}/{i}"] = {"wall": trace, "visibility": diag}
    write_report(
        root / f"{group}.json",
        {
            "methods": arms,
            "passes": passes,
            "baselines": base,
            "routes": routes,
            "frozen": digest(root / "frozen.json"),
        },
    )


def select():
    candidates = {}
    for tag, root in (("stereo", OUT), ("context", OUT / "context")):
        frozen = json.loads((root / "frozen.json").read_text())
        candidates[tag] = frozen["validation_objective"]
    selected = max(candidates, key=candidates.get)
    write_report(
        OUT / "selection.json",
        {
            "selected": selected,
            "objectives": candidates,
            "hashes": {k: digest(output(k == "context") / "frozen.json") for k in candidates},
        },
    )


def evidence():
    selection = json.loads((OUT / "selection.json").read_text())
    root = output(selection["selected"] == "context")
    report = {
        k: json.loads((OUT / f"{k}.json").read_text()) for k in ("diagnosis", "training", "risk-calibration")
    }
    report["selection"] = selection
    report["validation_candidates"] = {
        k: json.loads((output(k == "context") / "validation.json").read_text()) for k in selection["hashes"]
    }
    if any(digest(output(k == "context") / "frozen.json") != v for k, v in selection["hashes"].items()):
        raise ValueError("Selection changed")
    for k in ("frozen", "validation", "test", "reserve"):
        report[k] = json.loads((root / f"{k}.json").read_text())
    for g in ("validation", "test", "reserve"):
        if report[g]["frozen"] != digest(root / "frozen.json"):
            raise ValueError("Result provenance differs")
    report["deploy"] = all(
        all(report[g]["passes"]["final"].values()) for g in ("validation", "test", "reserve")
    )
    write_report(bench.PROJECT / "docs/experiment-04/evidence/hypersim-shared-surface.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "freeze", "score", "select", "evidence"))
    p.add_argument("--context", action="store_true")
    p.add_argument("--group", choices=("validation", "test", "reserve"), default="validation")
    args = p.parse_args()
    if args.stage == "predict":
        predict(args.group, args.context)
    elif args.stage == "freeze":
        validate(args.context)
    elif args.stage == "score":
        audit(args.group, args.context)
    elif args.stage == "select":
        select()
    else:
        evidence()

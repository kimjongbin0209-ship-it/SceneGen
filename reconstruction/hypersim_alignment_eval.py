"""Freeze validation cutoffs before replaying the original and reserve camera routes."""

import argparse
import json

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_alignment_fusion as learned
from . import hypersim_fusion as bench
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import guard_old_views
from .hypersim_side_alignment import OUT, depth_witness, dist, triplet
from .keyframe_mask import optical_center
from .town import save_world


def model_files(anchored):
    return (
        ["anchor-all", "fusion-raw-aug", "fusion-anchor"]
        if anchored
        else ["depth-all", "fusion-raw", "fusion-joint"]
    )


def frozen(anchored):
    files = model_files(anchored)
    return {**{k: digest(OUT / "models" / f"{k}.npz") for k in files}, "gate": digest(bench.GATE)}


def projected_geometry(t, p, r):
    # Source-only geometry and the original history used by both experiments.
    cloud = initialize(t["s"], t["src_rgb"], t["sz"], 2, 1, max_depth_m=200)
    _, _, _, cams = bench.cameras(r.parent.name, int(r.name))
    guards = [
        ("source", t["s"], render(cloud, t["s"])),
        ("A", t["a"], t["A"][0]),
        ("B", cams[1], bench.read_condition(p, 1)[0]),
        ("C", cams[2], bench.read_condition(p, 2)[0]),
    ]
    parent, _ = rig.ranked_parent(r, cloud, t["a"], t["ca"], guards, t["za"].shape)
    return cloud, guards, parent


def known_competitor(t, m, z):
    # Is the proposed occlusion stable to source depth uncertainty and
    # to a farther point on the original A ray? Only measured source pixels vote.
    y, x = np.nonzero(np.isfinite(z))
    ray = m["a_rays"][y, x]
    origin = optical_center(t["a"])
    margin = np.full(len(y), np.inf)
    for scale in (1.0, 1.1, 1.22, 1.42):
        _, pix, ax, ok = rig.point_lookup(t["s"], origin + ray * (z[y, x] * scale)[:, None])
        ref = m["supper"][pix[:, 1], pix[:, 0]]
        margin = np.minimum(
            margin,
            np.where(ok & np.isfinite(ref), np.log(np.maximum(ax, 0.03) / np.maximum(ref, 0.03)), np.inf),
        )
    result = np.full(z.shape, -np.inf, np.float32)
    result[y, x] = np.minimum(margin, 3)
    return result


def side_colors(t, z):
    color = t["ca"].copy()
    y, x = np.nonzero(np.isfinite(z))
    pts = optical_center(t["a"]) + t["a"].rays()[y, x] * z[y, x, None]
    _, xy, _, ok = rig.point_lookup(t["d"], pts)
    xx, yy = xy[ok].T
    color[y[ok], x[ok]] = np.rint(0.70 * t["cd"][yy, xx] + 0.30 * color[y[ok], x[ok]]).astype(np.uint8)
    return color


def guarded(t, z, new, cloud, guards):
    zz = np.where(new, z, np.nan)
    layer = cloud.take(slice(0, 0))
    if np.isfinite(zz).any():
        layer = guard_old_views(
            initialize(t["a"], side_colors(t, zz), zz, 1, 8, max_depth_m=200),
            [*guards, ("D", t["d"], t["D"][0])],
        )
    return layer


def infer(group, out, anchored):
    depth_name, raw_name, joint_name = model_files(anchored)
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != group:
            continue
        dest = out / "predictions" / g / s / f"{i:04}"
        dest.mkdir(parents=True, exist_ok=True)
        t = triplet(sp, s, i, p, r)
        cloud, guards, parent = projected_geometry(t, p, r)
        before = render(parent, t["a"])
        with np.load(OUT / "models" / f"{depth_name}.npz") as weights:
            for arm in ("raw", "joint"):
                m = learned.prepare_maps(
                    t, p, r, "anchor" if anchored and arm == "joint" else arm == "joint", weights
                )
                with np.load(OUT / "models" / ((raw_name if arm == "raw" else joint_name) + ".npz")) as net:
                    z, q, risk, inherited = learned.choices(t, m, net)
                margin = known_competitor(t, m, z)
                layer = guarded(t, z, ~inherited, cloud, guards)
                _, pix, _, ok = rig.point_lookup(t["a"], layer.means)
                ids = pix[ok, 1] * z.shape[1] + pix[ok, 0]
                accepted = inherited.copy()
                accepted.ravel()[ids] = True
                z[~accepted] = np.nan
                q[~accepted] = -np.inf
                np.savez_compressed(dest / f"{arm}-layer.npz", **vars(layer), indices=ids)
                np.savez_compressed(
                    dest / f"{arm}.npz", z=z, q=q, risk=risk, margin=margin, inherited=inherited
                )
            z, colors, _ = old.fuse(
                t["a"],
                m["za"],
                t["ca"],
                t["d"],
                m["zd"],
                t["cd"],
                t["D"][1],
                ~before.supported & ~np.isfinite(t["parent"]),
                t["s"],
                m["sz"],
            )
            _, added = old.fill_layer(
                t["a"], z, colors, parent, [*guards, ("parent", t["a"], before), ("side", t["d"], t["D"][0])]
            )
            np.savez_compressed(
                dest / "alignment-only.npz", z=np.where(np.isfinite(t["parent"]), t["parent"], added)
            )
        print("inferred", g, s, i, flush=True)


def keep(pred, policy):
    q, risk, margin = policy
    return (pred["q"] >= q) & (pred["risk"] <= risk) & (pred["margin"] >= margin) & np.isfinite(pred["z"])


def inputs(group, out):
    data = {}
    pred = {k: {} for k in ("old", "alignment-only", "raw", "joint")}
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != group:
            continue
        dest = out / "predictions" / g / s / f"{i:04}"
        truth, seen, hidden = old.lookup_truth(sp, s, i)
        data[s, i] = {
            "truth": truth,
            "seen": seen,
            "hidden": hidden,
            "total_seen": seen.sum(),
            "total_hidden": hidden.sum(),
        }
        with np.load(r / "selection.npz") as f:
            z = np.full(truth.shape, np.nan, np.float32)
            z[f["y"], f["x"]] = f["z"]
        with np.load(r / "result" / "fusion.npz") as f:
            pred["old"][s, i] = np.where(np.isfinite(z), z, f["added_z"])
        for k in ("alignment-only", "raw", "joint"):
            with np.load(dest / f"{k}.npz") as f:
                pred[k][s, i] = f["z"] if k == "alignment-only" else {n: f[n] for n in f}
    return data, pred


def metrics(data, values, policy=None):
    proposals = {}
    for key, p in values.items():
        z = p if policy is None else p["z"]
        use = np.isfinite(z) if policy is None else keep(p, policy)
        proposals[key] = (z, np.where(use, 1.0, -np.inf))
    return bench.summarize(data, proposals, 0)


def calibrate(data, preds, base):
    # Sweep thresholds on eligible rays only. Totals always include all GT disocclusions.
    sparse = {}
    sub = {}
    for key, p in preds.items():
        ok = np.isfinite(p["z"])
        sparse[key] = {k: v[ok] for k, v in p.items()}
        sub[key] = {k: (v[ok] if k in ("hidden", "seen", "truth") else v) for k, v in data[key].items()}
    best = None
    for guard in (-100.0, -0.15, 0.0, 0.08):
        for danger in (0.005, 0.015, 0.04, 0.08, 0.15, 0.25, 0.4, 0.65, 1.0):
            for confidence in (0.25, 0.40, 0.55, 0.65, 0.72, 0.78, 0.83, 0.88, 0.92, 0.96, 0.985):
                policy = [confidence, danger, guard]
                m = metrics(sub, sparse, policy)
                _passed, utility = bench.decision(m, base)
                safe = all(r["foreground"] <= base["fixed2"][s]["foreground"] for s, r in m.items())
                score = (safe, *utility)
                if best is None or score > best[0]:
                    best = score, policy
    return best[1]


def validate(out, anchored):
    infer("validation", out, anchored)
    data, pred = inputs("validation", out)
    base = json.loads((bench.OUT / "validation.json").read_text())["baselines"]
    policies = {k: calibrate(data, pred[k], base) for k in ("raw", "joint")}
    write_report(
        out / "frozen.json",
        {"hashes": frozen(anchored), "thresholds": policies, "primary": "joint", "selected_on": "validation"},
    )
    evaluate("validation", out, anchored, data, pred)


def evaluate(group, out, anchored, data=None, pred=None):
    policy = json.loads((out / "frozen.json").read_text())
    if policy["hashes"] != frozen(anchored):
        raise ValueError("Weights or gate changed since validation selection")
    if data is None:
        infer(group, out, anchored)
        data, pred = inputs(group, out)
    prev = json.loads((rig.OUT / "ranked-comparison.json").read_text())["groups"][group]
    base = prev["baselines"]
    scores = {k: metrics(data, v, policy["thresholds"].get(k)) for k, v in pred.items()}
    if scores["old"] != prev["methods"]["active"]:
        raise ValueError("Old method did not replay")
    passed = {k: bench.decision(m, base)[0] for k, m in scores.items()}
    rows = []
    from .geometry import Cloud

    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != group:
            continue
        dest = out / "predictions" / g / s / f"{i:04}"
        t = triplet(sp, s, i, p, r)
        cloud, guards, parent = projected_geometry(t, p, r)
        d = pred["joint"][s, i]
        used = keep(d, policy["thresholds"]["joint"])
        retained = np.where(used & d["inherited"], d["z"], np.nan)
        merged = cloud
        if np.isfinite(retained).any():
            merged = merged.append(
                guard_old_views(initialize(t["a"], t["ca"], retained, 1, 4, max_depth_m=200), guards)
            )
        with np.load(dest / "joint-layer.npz") as f:
            layer = Cloud(*(f[k] for k in vars(cloud))).take(used.ravel()[f["indices"]])
        merged = merged.append(layer)
        before = render(parent, t["a"])
        after = render(merged, t["a"])
        ref = data[s, i]
        truth, seen, hidden = [ref[k] for k in ("truth", "seen", "hidden")]
        row = {"scene": s, "frame": i, "render": old.delta_render(before, after, truth, seen, hidden)}
        if g == "reserve":
            save_world(dest / "world.npz", merged, (176, 190, 203))
            save_rgb(dest / "render.png", after.rgb)
            tol = np.maximum(0.05, 0.025 * truth)
            priorbad = seen & (truth - pred["old"][s, i] > tol)
            still = used & seen & (truth - d["z"] > tol)
            row["foreground_trace"] = {
                k: {
                    "total": int(v.sum()),
                    "rejected": int((v & ~used).sum()),
                    "retained_in_front": int((v & still).sum()),
                    "accepted_no_longer_in_front": int((v & used & ~still).sum()),
                }
                for k, v in [
                    ("parent", priorbad & np.isfinite(t["parent"])),
                    ("previous_additions", priorbad & ~np.isfinite(t["parent"])),
                ]
            }
            row["new_foreground_elsewhere"] = int((still & ~priorbad).sum())
            if s == "ai_003_007" and i == 36:
                with np.load(OUT / "models" / (model_files(anchored)[0] + ".npz")) as w:
                    m = learned.prepare_maps(t, p, r, "anchor" if anchored else True, w)
                _, _, stages = old.fuse(
                    t["a"], m["za"], t["ca"], t["d"], m["zd"], t["cd"], t["D"][1], hidden, t["s"], m["sz"]
                )
                y, x = np.nonzero(hidden)
                pts = optical_center(t["a"]) + t["a"].rays()[y, x] * truth[y, x, None]
                _, pix, dz, ok = rig.point_lookup(t["d"], pts)
                u, v = pix.T
                dw = depth_witness(s, t["d"])[v, u]
                shared = ok & np.isfinite(dw) & (abs(dw / dz - 1) <= 0.05)
                row["alignment_on_169"] = {
                    "old_gate_after_alignment": {k: int(v.sum()) for k, v in stages.items()},
                    "shared_A_ratio": dist((m["za"][y, x] / truth[y, x])[shared]),
                    "shared_D_ratio": dist((m["zd"][v, u] / dz)[shared]),
                    "final_accepted": int((used & hidden).sum()),
                    "final_correct": int((used & hidden & (abs(d["z"] / truth - 1) <= 0.1)).sum()),
                }
        rows.append(row)
    write_report(
        out / f"{group}.json",
        {
            "hashes": policy["hashes"],
            "thresholds": policy["thresholds"],
            "methods": scores,
            "passed": passed,
            "baselines": base,
            "routes": rows,
        },
    )


def select_family():
    # Apply exactly the validation utility used for threshold choice.
    ranked = []
    for name, out in [("mlp", OUT), ("anchor", OUT / "anchor")]:
        v = json.loads((out / "validation.json").read_text())
        m = v["methods"]["joint"]
        base = v["baselines"]
        _, utility = bench.decision(m, base)
        safe = all(d["foreground"] <= base["fixed2"][s]["foreground"] for s, d in m.items())
        ranked.append((safe, *utility, name))
    winner = max(ranked)[-1]
    write_report(
        OUT / "selection.json",
        {
            "selected": winner,
            "validation_objectives": ranked,
            "frozen_hashes": {
                k: digest(d / "frozen.json") for k, d in [("mlp", OUT), ("anchor", OUT / "anchor")]
            },
        },
    )


def evidence():
    def read(path):
        return json.loads(path.read_text())

    decision = read(OUT / "selection.json")
    groups = ("validation", "test", "reserve")
    versions = {}
    for tag, root in [("mlp", OUT), ("anchor", OUT / "anchor")]:
        if decision["frozen_hashes"][tag] != digest(root / "frozen.json"):
            raise ValueError("Model selection artifact changed")
        versions[tag] = {g: read(root / f"{g}.json") for g in groups}
        if any(v["hashes"] != frozen(tag == "anchor") for v in versions[tag].values()):
            raise ValueError("Model provenance differs")
    result = versions[decision["selected"]]
    decision["deploy"] = all(all(result[g]["passed"]["joint"].values()) for g in groups)
    train = read(OUT / "training-audit.json")
    aug = []
    candidate_examples = 0
    routes = []
    for _, _, s, i, _, folder in rig.routes("training"):
        with np.load(folder / "fusion-anchor.npz") as f:
            aug.append(f["augmentation"])
            candidate_examples += len(f["y"])
        routes.append([s, i])
    train["augmentation_total_foreground_correct_hidden"] = np.sum(aug, axis=0).tolist()
    train["anchor_training_candidates"] = candidate_examples
    train["routes"] = routes
    train["anchor_oof"] = read(OUT / "anchor-oof.json")
    # Count the candidate bottlenecks on exactly the original 169 labelled rays.
    from .hypersim_anchor_alignment import matches

    for g, sp, s, i, p, r in rig.routes("ranked"):
        if (g, s, i) != ("reserve", "ai_003_007", 36):
            continue
        t = triplet(sp, s, i, p, r)
        truth, _, hidden = old.lookup_truth(sp, s, i)
        ids = np.flatnonzero(hidden)
        anchored = decision["selected"] == "anchor"
        with np.load(OUT / "models" / (model_files(anchored)[0] + ".npz")) as w:
            m = learned.prepare_maps(t, p, r, "anchor" if anchored else True, w)
        stages = {}
        _, z, allowed = learned.features(t, m, ids, trace=stages)
        correct = abs(z / truth.ravel()[ids, None] - 1) <= 0.10
        np.testing.assert_array_equal(stages["side_depth"], allowed)
        ta, _ = matches(t)
        pool = {
            "model": decision["selected"],
            "all": len(ids),
            "any_correct_depth": int(correct.any(1).sum()),
            "any_admissible_correct_depth": int((correct & allowed).any(1).sum()),
            "correct_candidates_remaining_by_ray": {
                name: int((correct & mask).any(1).sum()) for name, mask in stages.items()
            },
            "triangulated_points_A": int(np.isfinite(ta).sum()),
            "triangulated_points_on_169": int(np.isfinite(ta[hidden]).sum()),
        }
        break
    else:
        raise FileNotFoundError("Missing reserve route ai_003_007/36")
    write_report(
        bench.PROJECT / "docs/experiment-04/evidence/hypersim-side-alignment.json",
        {
            "diagnosis": read(OUT / "diagnosis.json"),
            "training": train,
            "selection": decision,
            "reserve_candidate_trace": pool,
            "models": versions,
        },
    )
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["validation", "test", "reserve", "select", "evidence"])
    p.add_argument("--anchored", action="store_true")
    args = p.parse_args()
    out = OUT / "anchor" if args.anchored else OUT
    if args.group == "evidence":
        evidence()
    elif args.group == "select":
        select_family()
    elif args.group == "validation":
        validate(out, args.anchored)
    else:
        evaluate(args.group, out, args.anchored)

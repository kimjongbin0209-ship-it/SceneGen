"""Calibrate on held-out validation scenes; report locked per-ray and per-scene outcomes."""

import argparse
import json
from itertools import product

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as active
from . import hypersim_alignment_model as nnutil
from . import hypersim_fusion as bench
from . import hypersim_shared_eval as previous
from . import hypersim_shared_learning as shared
from .bundle import digest
from .hypersim_contrast_diagnosis import auc, dist
from .hypersim_contrast_inputs import NAMES, OUT, previous_params
from .hypersim_contrast_train import VARIANTS
from .hypersim_side_alignment import triplet
from .hypersim_wall_guard import OUT as CACHE

WALL_MODELS = (*VARIANTS, "augmented")


def read(p):
    return json.loads(p.read_text())


def logits(x, w):
    # Use the same input clipping as training.
    x = np.clip(x, w["mean"] - 6 * w["std"], w["mean"] + 6 * w["std"])
    return 1 / (1 + np.exp(-nnutil.forward(x, w).clip(-24, 24)))


def hashes():
    files = [OUT / v / f"{h}.npz" for v in VARIANTS for h in ("v", "w")] + [OUT / "augmented/w.npz"]
    return {
        **{str(p.relative_to(OUT)): digest(p) for p in files},
        "previous": digest(CACHE / "context/frozen.json"),
        "gate": digest(bench.GATE),
    }


def input_digests(folder):
    return {key: digest(folder / f"{key}.npz") for key in ("view", *NAMES)}


def predict(group):
    # No target colors, depths, or visibility labels are opened by this stage.
    for path in sorted((OUT / group).glob("*/*/view.npz")):
        folder = path.parent
        with np.load(path) as f:
            x = f["x"].astype(np.float32)
        for variant in WALL_MODELS:
            maps = {}
            if variant in VARIANTS:
                with np.load(OUT / variant / "v.npz") as net:
                    maps["visibility"] = logits(x, net)[..., 0]
            with np.load(OUT / variant / "w.npz") as net:
                for k in NAMES:
                    with np.load(folder / f"{k}.npz") as f:
                        maps[k] = logits(f["x"].astype(np.float32), net)
            np.savez_compressed(folder / f"score-{variant}.npz", **maps)
        write_report(
            folder / "inference.json",
            {
                "model": hashes(),
                "inputs": input_digests(folder),
                "scores": {k: digest(folder / f"score-{k}.npz") for k in WALL_MODELS},
            },
        )


def inputs(group):
    data = {}
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != group:
            continue
        d = {}
        dest = OUT / g / s / f"{i:04}"
        log = read(dest / "inference.json")
        if (
            log["model"] != hashes()
            or log["inputs"] != input_digests(dest)
            or any(digest(dest / f"score-{k}.npz") != v for k, v in log["scores"].items())
        ):
            raise ValueError("Cached candidate inputs, model, or predictions changed")
        cached = CACHE / "context" / g / s / f"{i:04}"
        truth, seen, hidden = active.lookup_truth(sp, s, i)
        y = shared.labels(triplet(sp, s, i, p, r), s, truth)
        with np.load(cached / "result.npz") as f:
            base = f["z"]
        with np.load(cached / "prediction.npz") as f:
            parent = f["parent"]
            oldwall = previous.wall_pass(f, "parent", previous_params())
            previous_vis = f["visible"]
        for variant in WALL_MODELS:
            with np.load(dest / f"score-{variant}.npz") as f:
                d[variant] = {k: f[k] for k in f}
        banks = []
        for name in NAMES:
            with np.load(dest / f"{name}.npz") as f:
                banks.append({k: f[k] for k in ("ids", "z", "clear")})
        d.update(
            truth=truth,
            seen=seen,
            hidden=hidden,
            total_hidden=hidden.sum(),
            total_seen=seen.sum(),
            y=y,
            base=base,
            parent=parent,
            oldwall=oldwall,
            prev_v=previous_vis,
            banks=banks,
        )
        data[s, i] = d
    return data


def eligibility(d, params):
    visibility = d[params["vis_model"]]["visibility"]
    return visibility >= params["visible"]


def output(d, params, *, arm="full"):
    if arm == "previous":
        return d["base"]
    visible = eligibility(d, params)
    confirmed = visible.copy()
    if params.get("retain_parent", False):
        # This point had been committed before the current A-D update. New
        # proposals and side-only additions must pass the new visibility head.
        confirmed |= np.isfinite(d["parent"]) & (d["base"] == d["parent"])
    z = np.where(confirmed, d["base"], np.nan)
    if arm == "visibility_only":
        return z
    if arm == "wall_only":
        visible = d["prev_v"] >= previous_params()["shared"]
        z = d["base"].copy()
    score = np.full(z.size, -np.inf, np.float32)
    out = z.copy().ravel()
    # Preserve points already committed at this camera. Fill additional eligible
    # rays with the best safe candidate, without applying a second threshold to previous points.
    for name, bank in zip(NAMES, d["banks"], strict=True):
        if arm == "same_pool" and name not in ("parent", "local"):
            continue
        ids = bank["ids"]
        q, risk = d[params["wall_model"]][name].T
        val = q - 0.8 * risk
        clearance = 0 if params.get("retain_parent", False) and name == "parent" else params["clear"]
        ok = (
            visible.ravel()[ids]
            & ~np.isfinite(z.ravel()[ids])
            & (bank["clear"] >= clearance)
            & (q >= params["quality"])
            & (risk <= params["risk"])
            & (val > score[ids])
        )
        use = ids[ok]
        out[use] = bank["z"][ok]
        score[use] = val[ok]
    return out.reshape(z.shape)


def summarize(data, params, arm="full"):
    preds = {}
    for k, d in data.items():
        z = output(d, params, arm=arm)
        preds[k] = z, np.where(np.isfinite(z), 1.0, -np.inf)
    return bench.summarize(data, preds, 0)


def visibility_stats(data, variant, cut):
    rows = {}
    for (s, i), d in data.items():
        vis = d["prev_v"] if variant == "previous" else d[variant]["visibility"]
        sh = d["hidden"] & (d["y"] == 2)
        oc = d["hidden"] & (d["y"] == 1)
        rows[f"{s}/{i}"] = {
            "shared": int(sh.sum()),
            "occluded": int(oc.sum()),
            "tp": int((sh & (vis >= cut)).sum()),
            "tn": int((oc & (vis < cut)).sum()),
            "auc": auc(vis[sh], vis[oc]),
        }
    return rows


def vis_grid(data):
    choices = []
    for variant, cut in product(VARIANTS, np.arange(0.1, 1, 0.1)):
        stats = visibility_stats(data, variant, cut)
        rates = []
        areas = []
        for s in {s for s, i in data}:
            rows = [v for key, v in stats.items() if key.startswith(s + "/")]
            p = sum(v["shared"] for v in rows)
            n = sum(v["occluded"] for v in rows)
            if p and n:
                rates.append((sum(v["tp"] for v in rows) / p + sum(v["tn"] for v in rows) / n) / 2)
                areas.extend(v["auc"] for v in rows if v["auc"] is not None)
        choices.append((float(np.mean(rates)), float(np.mean(areas)), variant, float(cut)))
    # Choose the head by held-out ranking and allow two operating points: best
    # balanced accuracy, or the most sensitive threshold within 3 points of it.
    winner = max(choices, key=lambda a: (a[1], a[0]))[2]
    rows = [v for v in choices if v[2] == winner]
    top = max(rows)
    options = [top, min((v for v in rows if v[0] >= top[0] - 0.03), key=lambda a: a[3])]
    return list(dict.fromkeys(options)), choices


def validate():
    data = inputs("validation")
    baseline = read(CACHE / "context/validation.json")["baselines"]
    vis, grid = vis_grid(data)
    best = None
    by_model = {}
    for v, w, retain in product(vis, WALL_MODELS, (False, True)):
        ba, area, vm, cut = v
        for quality, risk, clear in product(
            (0.50, 0.72, 0.88, 0.96), (0.008, 0.035, 0.13, 0.35), (0.0, 0.04, 0.10)
        ):
            params = {
                "vis_model": vm,
                "visible": cut,
                "wall_model": w,
                "quality": quality,
                "risk": risk,
                "clear": clear,
                "retain_parent": retain,
            }
            rows = summarize(data, params)
            _, objective = bench.decision(rows, baseline)
            safe = all(vr["foreground"] <= baseline["fixed2"][s]["foreground"] for s, vr in rows.items())
            # Prefer fewer foreground errors after satisfying the scene gates.
            key = (
                safe,
                objective[0],
                -sum(vr["foreground"] for vr in rows.values()),
                *objective[1:],
                ba,
                area,
            )
            if w not in by_model or key > by_model[w][0]:
                by_model[w] = key, params, rows
            if best is None or key > best[0]:
                best = key, params, rows
    write_report(
        OUT / "frozen.json",
        {
            "hashes": hashes(),
            "params": best[1],
            "validation_grid_visibility": grid,
            "validation_choices": {
                w: {"utility": v[0], "params": v[1], "metrics": v[2]} for w, v in by_model.items()
            },
        },
    )


def audit(group):
    frozen = read(OUT / "frozen.json")
    if frozen["hashes"] != hashes():
        raise ValueError("Changed weights or benchmark gate")
    params = frozen["params"]
    data = inputs(group)
    ref = read(CACHE / "context" / f"{group}.json")
    base = ref["baselines"]
    arms = {
        name: summarize(data, params, name)
        for name in ("previous", "visibility_only", "wall_only", "same_pool", "full")
    }
    if arms["previous"] != ref["methods"]["final"]:
        raise ValueError("Previous results differ")
    details = {}
    for (s, i), d in data.items():
        z = output(d, params)
        truth = d["truth"]
        h = d["hidden"]
        seen = d["seen"]

        correct = h & (abs(z / truth - 1) <= 0.1)
        was_correct = h & (abs(d["base"] / truth - 1) <= 0.1)
        tolerance = np.maximum(0.05, 0.025 * truth)
        wrong = seen & (truth - z > tolerance)
        was_wrong = seen & (truth - d["base"] > tolerance)
        dropped = h & (abs(d["parent"] / truth - 1) <= 0.1) & ~d["oldwall"]
        fp = seen & (truth - d["parent"] > tolerance) & ~d["oldwall"]
        used = np.isfinite(z)
        total = np.zeros_like(h)
        bank_ceil = {}
        for k, bank in zip(NAMES, d["banks"], strict=True):
            candidate = np.full(truth.shape, np.nan)
            candidate.ravel()[bank["ids"]] = bank["z"]
            valid = h & (abs(candidate / truth - 1) <= 0.1)
            total |= valid
            bank_ceil[k] = int(valid.sum())
        bank = d["banks"][0]
        ids = bank["ids"]
        mg = dropped.ravel()[ids]
        mf = fp.ravel()[ids]
        wall = d[params["wall_model"]]["parent"]
        risk = wall[:, 1]
        q = wall[:, 0]
        vs = d[params["vis_model"]]["visibility"]
        eligible = eligibility(d, params)
        sh = h & (d["y"] == 2)
        oc = h & (d["y"] == 1)
        trace = {}
        for label, mask in (("rejected_correct", mg), ("rejected_foreground", mf)):
            allowed = (
                mask
                & eligible.ravel()[ids]
                & (bank["clear"] >= (0 if params.get("retain_parent", False) else params["clear"]))
            )
            lowrisk = allowed & (risk <= params["risk"])
            quality = lowrisk & (q >= params["quality"])
            trace[label] = {
                "n": int(mask.sum()),
                "passes_vis": int((mask & eligible.ravel()[ids]).sum()),
                "passes_clear": int(allowed.sum()),
                "passes_risk": int(lowrisk.sum()),
                "passes_quality": int(quality.sum()),
                "risk": dist(risk[mask]),
                "quality": dist(q[mask]),
            }
        details[f"{s}/{i}"] = {
            "trace": trace,
            "wall_auc": auc(risk[mf], risk[mg]),
            "good_rescued": int((dropped & correct).sum()),
            "fg_reintroduced": int((fp & wrong).sum()),
            "fg_new_elsewhere": int((~fp & wrong & ~was_wrong).sum()),
            "correct_retained": int((correct & was_correct).sum()),
            "correct_added": int((correct & ~was_correct).sum()),
            "correct_candidates": bank_ceil,
            "union_ceiling": int(total.sum()),
            "visible_ceiling": int((total & eligible).sum()),
            "shared_score": dist(vs[sh]),
            "occluded_score": dist(vs[oc]),
            "shared_correct": int((sh & correct).sum()),
            "occluded_accepted": int((oc & used).sum()),
        }
        np.savez_compressed(OUT / group / s / f"{i:04}" / "result.npz", z=z, visible=eligible)
    report = {
        "hashes": frozen["hashes"],
        "frozen": digest(OUT / "frozen.json"),
        "baselines": base,
        "methods": arms,
        "passes": {k: bench.decision(v, base)[0] for k, v in arms.items()},
        "routes": details,
        "visibility": visibility_stats(data, params["vis_model"], params["visible"]),
    }
    write_report(OUT / f"{group}.json", report)


def evidence():
    result = {
        k: read(OUT / f"{k}.json")
        for k in (
            "diagnosis",
            "mining",
            "augmentation",
            "training-crossfit",
            "frozen",
            "validation",
            "test",
            "reserve",
        )
    }
    if any(result[g]["frozen"] != digest(OUT / "frozen.json") for g in ("validation", "test", "reserve")):
        raise ValueError("Mismatched run")
    result["deploy"] = all(
        all(result[g]["passes"]["full"].values()) for g in ("validation", "test", "reserve")
    )
    write_report(bench.PROJECT / "docs/experiment-04/evidence/hypersim-boundary-contrast.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "freeze", "score", "evidence"))
    p.add_argument("--group", choices=("validation", "test", "reserve"), default="validation")
    a = p.parse_args()
    if a.stage == "predict":
        predict(a.group)
    elif a.stage == "freeze":
        validate()
    elif a.stage == "score":
        audit(a.group)
    else:
        evidence()

"""Rank background-depth alternatives and learn when evidence supports a 3D update."""

import argparse
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as legacy
from .bundle import digest
from .harbor_wall_stereo import projections
from .hypersim_layered_views import OUT, rows
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb

# The first eleven alternatives retain the previous monocular range.
SCALES = np.r_[legacy.SCALES, [0.35, 0.43, 0.51, 0.58, 1.75, 2.0, 2.30, 2.65, 3.20]].astype(np.float32)
EPS = 0.001


def near_surface(obs):
    keep = obs.supported & np.isfinite(obs.depth) & (obs.depth > 0.3)
    if not keep.any():
        return np.zeros_like(obs.depth), np.full(obs.depth.shape, 300, np.float32)
    dist, labels = cv2.distanceTransformWithLabels(
        (~keep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    palette = np.zeros(int(labels.max()) + 1, np.float32)
    palette[labels[keep]] = obs.depth[keep]
    return palette[labels], dist


def feature_block(
    y, x, cameras, source_depth, views, rgb, smooth, priors, layers, distances, near, dist, oldmask
):
    source, a, b, c = cameras
    obs = views[0][0]
    za = priors[0][y, x]
    plane = layers[y, x]
    plane_dist = distances[y, x].astype(np.float32)
    supported_plane = plane > 0.3
    nd = near[y, x]
    prior = np.where(np.isfinite(za) & (za > 0.3), za, np.nan)
    fallback = plane[np.arange(len(y)), plane_dist.argmin(1)]
    context = np.where(
        np.isfinite(prior), prior, np.where(nd > 0.3, nd, np.where(fallback > 0.3, fallback, 1.0))
    )
    depth = np.concatenate([np.nan_to_num(prior)[:, None] * SCALES, plane, nd[:, None]], axis=1)
    n, k = depth.shape
    # Relative depths and source/target coordinates have different meanings at the two camera poses.
    points = optical_center(a) + a.rays()[y, x, None, :] * depth[..., None]
    _, px, zold, ins = projections(source, points.reshape(-1, 3))
    measured = source_depth[px[:, 1], px[:, 0]].reshape(n, k)
    zold = zold.reshape(n, k)
    ins = ins.reshape(n, k) & np.isfinite(measured) & (measured > 0.3)
    source_gap = np.where(ins, np.log(np.maximum(zold, EPS) / np.maximum(measured, EPS)), 0)
    front = obs.depth[y, x, None]
    safe = (~ins | (zold > measured + np.maximum(0.05, 0.025 * measured))) & (
        ~obs.supported[y, x, None] | (depth >= front - np.maximum(0.05, 0.025 * front))
    )
    err_planes = abs(np.log(np.maximum(depth[:, :, None], EPS) / np.maximum(plane[:, None, :], EPS)))
    cost = np.where(supported_plane[:, None, :], err_planes + plane_dist[:, None, :] / 300, 5)
    plane_id = cost.argmin(2)
    best_plane = np.take_along_axis(err_planes, plane_id[:, :, None], axis=2)[:, :, 0]
    nearest_plane_distance = plane_dist[np.arange(n)[:, None], plane_id]
    best_plane = np.where(nearest_plane_distance < 299, best_plane, 2)
    relative = np.log(np.maximum(depth, EPS) / context[:, None])
    near_gap = np.where(nd[:, None] > 0.3, np.log(np.maximum(depth, EPS) / np.maximum(nd[:, None], EPS)), 2)
    features = [
        relative,
        abs(relative),
        best_plane,
        nearest_plane_distance / 50,
        cost.min(2),
        near_gap,
        np.broadcast_to(dist[y, x, None] / 40, (n, k)),
        np.broadcast_to(obs.alpha[y, x, None], (n, k)),
        source_gap,
        ins.astype(float),
        np.broadcast_to(oldmask[y, x, None], (n, k)),
    ]
    support = []
    fixed = []
    for i, cam in enumerate((b, c), 1):
        _, p, bz, ok = projections(cam, points.reshape(-1, 3))
        u, v = p.T
        mz = priors[i][v, u]
        good = ok & np.isfinite(mz) & (mz > 0.3)
        ratio = np.where(good, np.log(np.maximum(bz, EPS) / np.maximum(mz, EPS)), 2).reshape(n, k)
        u = u.reshape(n, k)
        v = v.reshape(n, k)
        color = abs(rgb[0][y, x, None, :] - rgb[i][v, u]).mean(2)
        patch = abs(smooth[0][y, x, None, :] - smooth[i][v, u]).mean(2)
        # B/C are rectified translates of A. The cycle error in x is f * baseline * |1/z - 1/z'|.
        baseline = np.linalg.norm(optical_center(cam) - optical_center(a))
        cycle = (
            cam.intrinsic[0, 0]
            * baseline
            * abs(1 / np.maximum(bz, EPS) - 1 / np.maximum(np.nan_to_num(mz), EPS))
        ).reshape(n, k)
        good = good.reshape(n, k)
        support.append(
            np.stack(
                [
                    np.where(good, abs(ratio), 2),
                    np.where(good, color, 1),
                    np.where(good, patch, 1),
                    np.where(good, cycle / 10, 2),
                    good.astype(float),
                ],
                2,
            )
        )
        ok_fixed = good & (abs(np.expm1(ratio)) <= 0.03) & (color <= 20 / 255) & (cycle <= 1) & safe
        fixed.append(np.where(ok_fixed, -patch - 0.035 * (abs(relative) + abs(ratio)), -np.inf))
    both = np.stack(support, 2)
    # View order is immaterial. Keep both the best and the worst evidence.
    features.extend([*both.min(2).transpose(2, 0, 1), *both.max(2).transpose(2, 0, 1)])
    feat = np.clip(np.stack(features, 2), -5, 5).astype(np.float16)
    ok_view = both[:, :, :, 4].max(2) > 0
    allowed = (
        (depth > 0.30)
        & (depth < 200)
        & safe
        & (ok_view | ((best_plane < 0.05) & (nearest_plane_distance < 32)))
    )
    fixed_z = []
    for cost in (fixed[0], np.maximum(*fixed)):
        cost = np.where(allowed, cost, -np.inf)
        fixed_z.append(np.where(np.isfinite(cost.max(1)), depth[np.arange(n), cost.argmax(1)], np.nan))
    return feat, depth, allowed, np.stack(fixed_z, 1)


def features(split, scene, frame, folder, *, sample_train=True):
    old, r, _, cams = legacy.cameras(scene, frame)
    source_z = legacy.old_depth(split, scene, frame, r)
    views = [legacy.read_condition(folder, i) for i in range(3)]
    rgb = [read_rgb(folder / f"used-{i}.png").astype(np.float32) / 255 for i in range(3)]
    smooth = [cv2.blur(im, (3, 3)) for im in rgb]
    priors = []
    for i in range(3):
        with np.load(folder / f"depth-{i}.npz") as f:
            if f["rgb_sha256"].item() != digest(folder / f"used-{i}.png"):
                raise ValueError("Mismatched RGB and depth")
            priors.append(f["z"])
    with np.load(folder / "view-0.npz") as f:
        layers, distances, oldmask = f["layer_z"], f["layer_distance"], f["old_edit"]
    near, dist = near_surface(views[0][0])
    y, x = np.nonzero(views[0][1])
    truth, seen, hidden, total_seen, total_hidden = legacy.labels(scene, frame, y, x)
    if split == "train" and sample_train:
        # Reserve supervised rays from both classes, without subsampling evaluation.
        rng = np.random.default_rng(frame + 970)
        samples = []
        for mask in (hidden, seen):
            eligible = np.flatnonzero(mask)
            samples.extend(rng.choice(eligible, min(3500, len(eligible)), replace=False))
        ids = np.sort(samples).astype(int)
        y, x, truth, seen, hidden = [v[ids] for v in (y, x, truth, seen, hidden)]
    chunks = []
    for sl in np.array_split(np.arange(len(y)), max(1, (len(y) + 1499) // 1500)):
        chunks.append(
            feature_block(
                y[sl],
                x[sl],
                [old, *cams],
                source_z,
                views,
                rgb,
                smooth,
                priors,
                layers,
                distances,
                near,
                dist,
                oldmask,
            )
        )
    feat, z, mask, fixed = [np.concatenate(a) for a in zip(*chunks, strict=True)]
    destination = folder / "ranking.npz"
    tmp = folder / "ranking.partial.npz"
    np.savez_compressed(
        tmp,
        features=feat,
        depth=z,
        allowed=mask,
        fixed=fixed,
        old_edit=oldmask[y, x],
        y=y,
        x=x,
        truth=truth,
        seen=seen,
        hidden=hidden,
        total_hidden=total_hidden,
        total_seen=total_seen,
    )
    tmp.replace(destination)
    print("features", scene, frame, len(y), flush=True)


def extract(group=None):
    for split, scene, frame, folder in rows(group):
        if (folder / "ranking.npz").exists() or not (folder / "depth-2.npz").exists():
            continue
        features(split, scene, frame, folder)


def prior_cost(f, mode):
    # Geometric plane continuity and independent DA3 predictions anchor depth ranking.
    # Clipping texture disagreement prevents speculative image texture from dominating geometry.
    mono = 0.6 * f[..., 1]
    plane = 1.3 * f[..., 2] + 0.0035 * (50 * f[..., 3])
    support = 0.65 * f[..., 11] + 0.22 * f[..., 16] + 0.2 * f[..., 13]
    if mode == "surface":
        return 2.5 * f[..., 2] + 0.65 * f[..., 3] + 0.12 * mono + 0.15 * support
    return 0.55 * mono + 0.45 * plane.clip(max=1.4) + support


def network():
    from torch import nn

    # Learn depth ranking, foreground risk, and correctness conditional on disocclusion.
    return nn.Sequential(
        nn.Linear(21, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3)
    )


def outputs(model, f, mode):
    import torch

    h = model(f)
    strength = 0.85 if mode != "flexible" else 2.0
    score = -5 * prior_cost(f, mode) + strength * torch.tanh(h[..., 0])
    risk = h[..., 1]
    return score, risk, h[..., 2]


def eligible(f, allowed, mode):
    if mode != "surface":
        return allowed
    # This arm only commits a background layer that projects behind actual source support.
    return allowed & (f[..., 9] > 0.5) & (f[..., 8] > 0.035) & (f[..., 2] < 0.11) & (f[..., 3] < 1.2)


def fit(train, mode):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(7105)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    arrays = []
    for data in train.values():
        keep = np.flatnonzero(data["allowed"].any(1) & (data["hidden"] | data["seen"]))
        if len(keep) > 4200:
            keep = np.random.default_rng(7105).choice(keep, 4200, replace=False)
        arrays.append([data[k][keep] for k in ("features", "depth", "allowed", "truth", "seen", "hidden")])
    f, z, allowed, gt, seen, hidden = [torch.from_numpy(np.concatenate(a)) for a in zip(*arrays, strict=True)]
    allowed = eligible(f, allowed, mode)
    valid_rays = allowed.any(1)
    f, z, allowed, gt, seen, hidden = (a[valid_rays] for a in (f, z, allowed, gt, seen, hidden))
    correct = abs(z / gt[:, None] - 1) <= 0.1
    positive = correct & hidden[:, None] & allowed
    foreground = seen[:, None] & (gt[:, None] - z > torch.maximum(0.025 * gt[:, None], torch.tensor(0.05)))
    history = []
    for _ in range(12):
        total = 0.0
        for ix in torch.randperm(len(f)).split(384):
            valid = allowed[ix]
            scores, risk, confidence = outputs(net, f[ix].float(), mode)
            logp = scores.masked_fill(~valid, -1e3).log_softmax(1)
            right = positive[ix]
            has = right.any(1)
            # Marginalize over all depth hypotheses that satisfy the original 10% metric.
            rank = (
                -torch.logsumexp(logp.masked_fill(~right, -1e3)[has], dim=1).mean()
                if has.any()
                else scores.sum() * 0
            )
            risk_loss = F.binary_cross_entropy_with_logits(
                risk[valid], foreground[ix][valid].float(), pos_weight=torch.tensor(5.0)
            )
            hidden_candidates = hidden[ix, None] & valid
            confidence_loss = (
                F.binary_cross_entropy_with_logits(
                    confidence[hidden_candidates], correct[ix][hidden_candidates].float()
                )
                if hidden_candidates.any()
                else confidence.sum() * 0
            )
            loss = rank + 0.55 * risk_loss + 0.3 * confidence_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ix)
        history.append(total / len(f))
    return net.eval(), {"rays": len(f), "oracle_rays": int(positive.any(1).sum()), "epoch_loss": history}


def predict(d, net, mode):
    import torch

    if not len(d["features"]):
        return (np.empty(0), np.empty(0), np.empty(0), np.empty(0, dtype=int))
    result = [[], [], [], []]
    with torch.inference_mode():
        for start in range(0, len(d["features"]), 768):
            sl = slice(start, start + 768)
            f = torch.from_numpy(d["features"][sl]).float()
            score, risk, confidence = outputs(net, f, mode)
            valid = eligible(f, torch.from_numpy(d["allowed"][sl]), mode)
            score = score.masked_fill(~valid, -1e3)
            idx = score.argmax(1)
            row = torch.arange(len(idx))
            quality = -prior_cost(f, mode)[row, idx]
            rel = abs(
                torch.from_numpy(d["depth"][sl])
                / torch.from_numpy(d["depth"][sl])[row, idx, None].clamp_min(0.001)
                - 1
            )
            local_mass = (torch.softmax(score * 2, 1) * (rel < 0.12)).sum(1)
            # Combine explicit geometric confidence, depth ambiguity and estimated foreground risk.
            reliability = (
                quality
                - 0.25 * (1 - torch.sigmoid(confidence[row, idx]))
                + 0.22 * torch.log(local_mass.clamp_min(0.001))
                - 0.35 * torch.sigmoid(risk[row, idx])
            )
            reliability[~valid.any(1)] = -torch.inf
            picked = d["depth"][sl][np.arange(len(idx)), idx.numpy()]
            for out, arr in zip(
                result,
                (picked, reliability.numpy(), torch.sigmoid(risk[row, idx]).numpy(), idx.numpy()),
                strict=True,
            ):
                out.append(arr)
    return tuple(np.concatenate(a) for a in result)


def load_rows(group):
    result = {}
    for _, s, i, folder in rows(group):
        with np.load(folder / "ranking.npz") as f:
            result[s, i] = {k: f[k] for k in f}
    return result


def controlled(data, preds, cutoff, risk):
    choices = {k: (v[0], np.where(v[2] <= risk, v[1], -np.inf)) for k, v in preds.items()}
    return legacy.summarize(data, choices, cutoff)


def choose(data, preds, base):
    best = None
    for threshold in np.r_[-4.0, np.arange(-1.5, -0.059, 0.025), -0.02, 1.0]:
        for risk in (0.05, 0.12, 0.25, 0.50, 1.0):
            metrics = controlled(data, preds, threshold, risk)
            passed, utility = legacy.decision(metrics, base)
            safe = all(row["foreground"] <= base["fixed2"][s]["foreground"] for s, row in metrics.items())
            objective = (safe, sum(passed.values()), *utility[1:])
            if best is None or objective > best[0]:
                best = (objective, float(threshold), risk, metrics, passed)
    return best


def ceilings(data):
    result = {}
    for (s, _), d in data.items():
        r = result.setdefault(s, {})
        ok = (abs(d["depth"] / np.maximum(d["truth"][:, None], 0.001) - 1) <= 0.1) & d["allowed"]
        for key, use in (("old_mask", d["old_edit"]), ("new_mask", np.ones_like(d["old_edit"]))):
            hidden = d["hidden"] & use
            for stage, pixels in (
                ("in_mask", hidden),
                ("old_range", hidden & ok[:, :11].any(1)),
                ("wide_range", hidden & ok[:, : len(SCALES)].any(1)),
                ("plus_geometry", hidden & ok.any(1)),
            ):
                label = key + "_" + stage
                r[label] = r.get(label, 0) + int(pixels.sum())
    return result


def evaluate_fixed(data):
    return {
        k: legacy.summarize(
            data,
            {
                name: (d["fixed"][:, i], np.where(np.isfinite(d["fixed"][:, i]), 1.0, -np.inf))
                for name, d in data.items()
            },
            0,
        )
        for i, k in enumerate(("fixed2", "fixed3"))
    }


def train_model():
    import torch

    torch.set_num_threads(3)
    train = load_rows("train")
    val = load_rows("validation")
    base = json.loads((legacy.OUT / "validation.json").read_text())["baselines"]
    history = []
    selected = None
    for mode in ("anchored", "surface", "flexible"):
        net, log = fit(train, mode)
        preds = {k: predict(d, net, mode) for k, d in val.items()}
        objective, cutoff, risk, metrics, passed = choose(val, preds, base)
        history.append(
            {
                "mode": mode,
                "training": log,
                "cutoff": cutoff,
                "risk": risk,
                "metrics": metrics,
                "passed": passed,
            }
        )
        print("fitted", mode, passed, flush=True)
        if selected is None or objective > selected[0]:
            selected = (objective, mode)
            torch.save(
                {
                    "weights": net.state_dict(),
                    "mode": mode,
                    "cutoff": cutoff,
                    "risk": risk,
                    "gate_sha256": digest(legacy.GATE),
                },
                OUT / "ranker.pt",
            )
    # Freeze model and decision thresholds for the factorial ablation. RGB and DA3 are held constant.
    state = torch.load(OUT / "ranker.pt", map_location="cpu", weights_only=True)
    net = network().eval()
    net.load_state_dict(state["weights"])
    ablation = {}
    for mask in ("old", "new"):
        for group, n in (("old_range", 11), ("wide_range", len(SCALES)), ("all", None)):
            predictions = {}
            for k, d in val.items():
                valid = d["allowed"].copy()
                if mask == "old":
                    valid &= d["old_edit"][:, None]
                if n is not None:
                    valid[:, n:] = False
                predictions[k] = predict({**d, "allowed": valid}, net, state["mode"])
            ablation[mask + "_" + group] = controlled(val, predictions, state["cutoff"], state["risk"])
    write_report(
        OUT / "validation.json",
        {
            "models": history,
            "frozen_decision_ablation": ablation,
            "selected": selected[1],
            "ceilings": ceilings(val),
            "frozen_baselines": base,
            "matched_fixed": evaluate_fixed(val),
            "checkpoint_sha256": digest(OUT / "ranker.pt"),
        },
    )
    print("validation", selected[1], flush=True)


def test_model():
    import torch

    torch.set_num_threads(3)
    val = json.loads((OUT / "validation.json").read_text())
    ck = OUT / "ranker.pt"
    if digest(ck) != val["checkpoint_sha256"]:
        raise ValueError("Selected weights differ")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    if state["gate_sha256"] != digest(legacy.GATE):
        raise ValueError("Evaluation gate changed")
    net = network().eval()
    net.load_state_dict(state["weights"])
    data = load_rows("test")
    base = json.loads((legacy.OUT / "test.json").read_text())["baselines"]
    preds = {k: predict(d, net, state["mode"]) for k, d in data.items()}
    result = controlled(data, preds, state["cutoff"], state["risk"])
    passed, _ = legacy.decision(result, base)
    vpass = next(r["passed"] for r in val["models"] if r["mode"] == state["mode"])
    for (s, i), pred in preds.items():
        d = data[s, i]
        accepted = (pred[1] >= state["cutoff"]) & (pred[2] <= state["risk"])
        np.savez_compressed(
            OUT / "test" / s / f"{i:04}" / "selection.npz",
            y=d["y"][accepted],
            x=d["x"][accepted],
            z=pred[0][accepted],
        )
    write_report(
        OUT / "test.json",
        {
            "checkpoint_sha256": digest(ck),
            "metrics": result,
            "passed": passed,
            "deploy": all(vpass.values()) and all(passed.values()),
            "frozen_baselines": base,
            "matched_fixed": evaluate_fixed(data),
            "ceilings": ceilings(data),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["features", "train", "test"])
    p.add_argument("--split", choices=["train", "validation", "test"])
    args = p.parse_args()
    if args.stage == "features":
        extract(args.split)
    elif args.stage == "train":
        train_model()
    else:
        test_model()

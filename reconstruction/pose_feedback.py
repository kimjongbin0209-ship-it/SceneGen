"""Train a next-camera ranker from scene-disjoint, posed Hypersim RGB-D captures."""

import argparse
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_map_patrol import OUT
from .hypersim_active_camera import point_lookup
from .hypersim_active_fusion import RULE
from .hypersim_visibility import view, visibility
from .keyframe_mask import optical_center

DATA = OUT / "hypersim"
FACTORS = (0.70, 1.0, 1.55, 2.4)
FEATURES = [
    "translation/depth",
    "lateral/depth",
    "vertical/depth",
    "forward/depth",
    "angle",
    "target_support",
    "candidate_support",
    "candidate_alpha",
    "target_edge_fraction",
    "in_frustum",
    "joint_empty",
    "parallax_usable",
    "old_surface_blocks",
    "old_surface_matches",
    "near_boundary_shared",
    "far_from_boundary_shared",
    "angular_span",
    "depth_band_stability",
]


def small(cam):
    return cam.resized(round(cam.width / cam.height * 72), 72)


def query(cloud, target):
    cam = small(target)
    obs = render(cloud, cam)
    edit = ~obs.supported
    ids = np.flatnonzero(edit)
    if len(ids) > 2200:
        ids = ids[np.linspace(0, len(ids) - 1, 2200, dtype=int)]
    if obs.supported.any():
        distance, labels = cv2.distanceTransformWithLabels(
            edit.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        lut = np.zeros(labels.max() + 1)
        lut[labels[obs.supported]] = obs.depth[obs.supported]
        hint = lut[labels].ravel()[ids].clip(0.31, 150)
        median = float(np.median(obs.depth[obs.supported]))
    else:
        distance = np.full(edit.shape, 100)
        hint = np.full(len(ids), 5.0)
        median = 5.0
    return {
        "cam": cam,
        "obs": obs,
        "ids": ids,
        "rays": cam.rays().reshape(-1, 3)[ids],
        "eye": optical_center(cam),
        "hint": hint,
        "distance": distance.ravel()[ids],
        "median": median,
    }


def features(q, side, obs):
    a = q["cam"]
    rays = q["rays"]
    hint = q["hint"]
    offset = (optical_center(side) - q["eye"]) @ a.world_to_camera[:, :3].T
    travel = np.linalg.norm(offset) / max(q["median"], 0.3)
    angle = float(np.arccos(np.clip(a.world_to_camera[2, :3] @ side.world_to_camera[2, :3], -1, 1)) / np.pi)
    norm = offset / max(q["median"], 0.3)
    edge = q["distance"] < 4
    base = [
        min(travel, 3),
        *norm.clip(-3, 3),
        angle,
        q["obs"].supported.mean(),
        obs.supported.mean(),
        obs.alpha.mean(),
        edge.mean() if len(edge) else 0,
    ]
    if not len(hint):
        return np.array(base + [0] * 9, np.float32)
    f = []
    usable = []
    for scale in FACTORS:
        xyz = q["eye"] + rays * (scale * hint[:, None])
        _, xy, z, inside = point_lookup(side, xyz)
        u, v = xy.T
        known = inside & obs.supported[v, u]
        dz = obs.depth[v, u]
        clear = inside & ~known
        left = xyz - q["eye"]
        right = xyz - optical_center(side)
        sine = np.linalg.norm(np.cross(left, right), axis=1) / np.maximum(
            1e-6, np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        )
        par = clear & (sine >= RULE["min_parallax_sine"]) & (sine < 0.35)
        usable.append(par)
        f.append(
            [
                inside.mean(),
                clear.mean(),
                par.mean(),
                (known & (z > dz * 1.025 + 0.05)).mean(),
                (known & (abs(z - dz) <= np.maximum(0.05, 0.025 * dz))).mean(),
                (par & edge).mean(),
                (par & ~edge).mean(),
                np.mean(np.where(clear, sine, 0)),
            ]
        )
    return np.asarray(base + list(np.mean(f, axis=0)) + [np.all(usable, axis=0).mean()], np.float32)


def motion(x):
    return 0.01 * np.minimum(x[..., 0], 1) + 0.005 * x[..., 4]


def nearest_fixed(q, candidates):
    a = q["cam"]
    nominal = q["eye"] + 0.28 * a.world_to_camera[0, :3]
    return int(
        np.argmin(
            [
                np.linalg.norm(optical_center(c) - nominal) / max(0.3, q["median"])
                + np.arccos(np.clip(a.world_to_camera[2, :3] @ c.world_to_camera[2, :3], -1, 1))
                for c in candidates
            ]
        )
    )


def supervision(q, side, sobs, side_gt, gt, known, novel, hidden, source, source_gt):
    """Propose from an observed auxiliary depth; target truth only scores the resulting proposal."""
    ids = q["ids"]
    cam = q["cam"]
    n = len(ids)
    zt = gt.ravel()[ids]
    visible_old = known.ravel()[ids] & ~novel.ravel()[ids]
    hidden = hidden.ravel()[ids]
    novel = novel.ravel()[ids]
    good = known.ravel()[ids] & np.isfinite(zt) & (zt > 0.3)
    best = np.full(n, np.inf)
    picked = np.full(n, np.nan)
    side_rays = side.rays()
    center = optical_center(side)
    yy, xx = np.unravel_index(ids, gt.shape)
    for scale in FACTORS:
        z = q["hint"] * scale
        pts = q["eye"] + q["rays"] * z[:, None]
        _, xy, _, inside = point_lookup(side, pts)
        u, v = xy.T
        sample = side_gt[v, u]
        actual = center + side_rays[v, u] * np.nan_to_num(sample)[:, None]
        uv, _, back, ok = point_lookup(cam, actual)
        error = np.linalg.norm(uv - np.column_stack([xx, yy]), axis=1)
        l = actual - q["eye"]
        r = actual - center
        par = np.linalg.norm(np.cross(l, r), axis=1) / np.maximum(
            1e-6, np.linalg.norm(l, axis=1) * np.linalg.norm(r, axis=1)
        )
        accepted = (
            inside
            & ~sobs.supported[v, u]
            & (sample > 0.3)
            & np.isfinite(sample)
            & ok
            & (error <= RULE["max_roundtrip_px"])
            & (par >= RULE["min_parallax_sine"])
            & (par < 0.35)
        )
        cost = error + 0.15 * abs(np.log(np.maximum(back, 0.03) / z))
        keep = accepted & (cost < best)
        best[keep] = cost[keep]
        picked[keep] = back[keep]
    has = np.isfinite(picked) & good
    correct = has & novel & (abs(picked - zt) <= 0.10 * zt)
    fg = has & visible_old & (picked < zt - np.maximum(0.05, 0.025 * zt))
    xyz = q["eye"] + q["rays"] * np.nan_to_num(picked)[:, None]
    _, pix, z, in_source = point_lookup(source, xyz)
    expected = source_gt[pix[:, 1], pix[:, 0]]
    cross = has & in_source & np.isfinite(expected) & (z < expected - np.maximum(0.05, 0.025 * expected))
    return [
        int(good.sum()),
        int(correct.sum()),
        int((fg | cross).sum()),
        int(fg.sum()),
        int((correct & hidden).sum()),
        int(hidden.sum()),
    ]


def resized_depth(z, cam):
    return cv2.resize(z, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST_EXACT)


def extract():
    DATA.mkdir(parents=True, exist_ok=True)
    gate = json.loads(bench.GATE.read_text())
    for group, scenes in gate["split"].items():
        for scene in scenes:
            dst = DATA / f"{group}-{scene}.npz"
            if dst.exists():
                with np.load(dst) as cache:
                    if (
                        "depth_sampling" in cache
                        and cache["depth_sampling"].item() == "pixel-centers-fusion-parallax-v3"
                    ):
                        continue
            files = sorted((bench.FRAMES / scene).glob("????.npz"))
            ids = [int(p.stem) for p in files]
            views = {}
            for i, p in enumerate(files):
                with np.load(p) as d:
                    for yaw in (-15, 0, 15):
                        c, rgb, z = view(d, yaw)
                        views[i, yaw] = (c, rgb, resized_depth(z, small(c)))
            rows = []
            labels = []
            metadata = []
            keys = []
            fixed = []
            for i, frame in enumerate(ids[:-1]):
                source, rgb, source_gt = views[i, 0]
                try:
                    estimated = bench.old_depth(group, scene, frame, rgb)
                except FileNotFoundError:
                    continue
                cloud = initialize(source, rgb, estimated, 3, 1, max_depth_m=200)
                source = small(source)
                observations = {}
                # Vary orientation and translation while retaining the original next-frame route.
                for step, yaw in ((1, 0), (1, 15), (2, -15)):
                    j = i + step
                    if j >= len(files):
                        continue
                    a, _, truth = views[j, yaw]
                    q = query(cloud, a)
                    if len(q["ids"]) < 12:
                        continue
                    known, novel, hidden = visibility(source, source_gt, q["cam"], truth)
                    candidates = [
                        (k, direction)
                        for k in range(max(0, j - 3), min(j + 4, len(files)))
                        if k not in (i, j)
                        for direction in (-15, 0, 15)
                    ]
                    candidates = [
                        k for k in candidates if np.linalg.norm(optical_center(views[k][0]) - q["eye"]) > 0.02
                    ]
                    if len(candidates) < 2:
                        continue
                    first = len(rows)
                    cams = []
                    for k in candidates:
                        c, _, z = views[k]
                        c = small(c)
                        if k not in observations:
                            observations[k] = render(cloud, c)
                        obs = observations[k]
                        rows.append(features(q, c, obs))
                        labels.append(
                            supervision(q, c, obs, z, truth, known, novel, hidden, source, source_gt)
                        )
                        metadata.append([frame, ids[j], yaw, ids[k[0]], k[1]])
                        cams.append(c)
                    keys.append([first, len(rows)])
                    fixed.append(nearest_fixed(q, cams))
            np.savez_compressed(
                dst,
                x=np.asarray(rows, np.float32),
                counts=labels,
                meta=metadata,
                groups=keys,
                fixed=fixed,
                depth_sampling="pixel-centers-fusion-parallax-v3",
            )
            print(group, scene, len(keys), "routes", len(rows), "poses", flush=True)


def rates(data):
    return data["counts"][:, 1:3] / np.maximum(1, data["counts"][:, 0:1])


def read_split(name):
    result = []
    for p in sorted(DATA.glob(name + "-*.npz")):
        with np.load(p) as cache:
            if cache["depth_sampling"].item() != "pixel-centers-fusion-parallax-v3":
                raise ValueError("Re-extract stale benchmark labels: " + p.name)
            result.append((p.stem.split("-", 1)[1], dict(cache)))
    return result


def utility(y, x):
    return y[..., 0] - 4 * y[..., 1] - motion(x)


def scores(x, ck):
    h = np.tanh(((x - ck["mean"]) / ck["std"]).clip(-5, 5) @ ck["w0"].T + ck["b0"])
    val = h @ ck["w1"].T + ck["b1"]
    return utility(1 / (1 + np.exp(-val.clip(-30, 30))), x)


def evaluate(data, ck, *, canonical=False):
    out = {}
    per_query = []
    for s, d in data:
        x = d["x"]
        y = rates(d)
        val = utility(y, x)
        pred = scores(x, ck)
        sums = {k: [] for k in ("fixed", "learned", "oracle")}
        for j, (lo, hi) in enumerate(d["groups"]):
            frame, t, yaw = d["meta"][lo, :3]
            if canonical and (frame not in (0, 48) or yaw != 0):
                continue
            picks = [d["fixed"][j], pred[lo:hi].argmax(), val[lo:hi].argmax()]
            for name, pick in zip(sums, picks, strict=True):
                idx = lo + pick
                sums[name].append([val[idx], *d["counts"][idx]])
            per_query.append(
                {
                    "scene": s,
                    "source": int(frame),
                    "target": int(t),
                    "yaw": int(yaw),
                    "fixed_aux": d["meta"][lo + picks[0], 3:].tolist(),
                    "learned_aux": d["meta"][lo + picks[1], 3:].tolist(),
                }
            )
        out[s] = {}
        for name, arr in sums.items():
            if not arr:
                continue
            a = np.array(arr)
            total = a[:, 1:].sum(0).astype(int)
            out[s][name] = {
                "routes": len(a),
                "utility": float(a[:, 0].mean()),
                "target_rays": int(total[0]),
                "correct_novel": int(total[1]),
                "foreground_conflict": int(total[2]),
                "old_visible_foreground": int(total[3]),
                "correct_hidden": int(total[4]),
                "hidden_rays": int(total[5]),
            }
    return out, per_query


def survey_weights(train, x):
    """Match baseline tour difficulty using only geometry visible before completion."""
    survey_file = OUT / "walk" / "selection.json"
    survey = np.array([r["feedback"] for r in json.loads(survey_file.read_text())["survey"]])
    queries = np.concatenate([d["x"][d["groups"][:, 0]][:, [5, 8]] for _, d in train])

    def bins(v):
        return np.digitize(v[:, 0], [1 / 3, 2 / 3]) * 3 + np.digitize(v[:, 1], [1 / 3, 2 / 3])

    def freq(v):
        counts = np.bincount(bins(v), minlength=9) + 1
        return counts / counts.sum()

    ratio = (freq(survey) / freq(queries)).clip(0.5, 2)
    weights = ratio[bins(x[:, [5, 8]])].astype(np.float32)
    return weights, {
        "survey_sha256": digest(survey_file),
        "observed_queries": len(survey),
        "cell_weights": ratio.reshape(3, 3).tolist(),
        "features": ["target_support", "target_edge_fraction"],
        "bin_edges": [1 / 3, 2 / 3],
    }


def train():
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(2)
    train = read_split("train")
    val = read_split("validation")
    groups = json.loads(bench.GATE.read_text())["split"]
    for ds, name in ((train, "train"), (val, "validation")):
        if {s for s, _ in ds} != set(groups[name]):
            raise ValueError("Incomplete benchmark split")
    x = np.concatenate([d["x"] for _, d in train])
    y = np.concatenate([rates(d) for _, d in train])
    weight, survey = survey_weights(train, x)
    weight = torch.tensor(weight)
    mean = x.mean(0)
    std = np.maximum(0.02, x.std(0))
    pairs = []
    start = 0
    for _, d in train:
        for lo, hi in d["groups"]:
            i, j = np.triu_indices(hi - lo, 1)
            pairs.extend(zip(i + lo + start, j + lo + start))
        start += len(d["x"])
    t = torch.tensor(((x - mean) / std).clip(-5, 5))
    targets = torch.tensor(y, dtype=torch.float32)
    u = torch.tensor(utility(y, x), dtype=torch.float32)
    cost = torch.tensor(motion(x))
    ii, jj = torch.tensor(pairs).T
    diff = u[ii] - u[jj]
    valid = abs(diff) > 0.002
    ii, jj, diff = ii[valid], jj[valid], diff[valid]
    runs = []
    best = None
    ablation = None
    # After freezing the model size and epoch, refit a matched uniform-weight control.
    for trial in (12, 28, None):
        uniform = trial is None
        width = best[2]["width"] if uniform else trial
        loss_weight = torch.ones_like(weight) if uniform else weight
        last_epoch = best[2]["epoch"] if uniform else 160
        torch.manual_seed(378501)
        model = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], width), torch.nn.Tanh(), torch.nn.Linear(width, 2)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.015)
        for epoch in range(1, last_epoch + 1):
            logits = model(t)
            yh = logits.sigmoid()
            rank = yh[:, 0] - 4 * yh[:, 1] - cost
            pair_loss = (
                loss_weight[ii]
                / loss_weight[ii].mean()
                * torch.minimum(abs(diff) / 0.1, torch.ones_like(diff))
                * F.softplus(-diff.sign() * (rank[ii] - rank[jj]) / 0.08)
            ).mean()
            calibration = (
                loss_weight * F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(1)
            ).sum() / loss_weight.sum()
            loss = pair_loss + calibration
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch not in (20, 40, 80, 160):
                continue
            ck = {
                "mean": mean,
                "std": std,
                "w0": model[0].weight.detach().numpy().copy(),
                "b0": model[0].bias.detach().numpy().copy(),
                "w1": model[2].weight.detach().numpy().copy(),
                "b1": model[2].bias.detach().numpy().copy(),
            }
            if uniform:
                if epoch == last_epoch:
                    ablation = evaluate(val, ck)[0]
                continue
            perf, _ = evaluate(val, ck)
            util = float(np.mean([v["learned"]["utility"] for v in perf.values()]))
            excess = max(
                max(0, v["learned"]["foreground_conflict"] - v["fixed"]["foreground_conflict"])
                / max(1, v["fixed"]["target_rays"])
                for v in perf.values()
            )
            selection = (-excess, util)
            runs.append(
                {
                    "width": width,
                    "epoch": epoch,
                    "validation_utility": util,
                    "worst_extra_foreground_rate": excess,
                    "loss": float(loss.detach()),
                }
            )
            if best is None or selection > best[0]:
                best = (selection, ck, runs[-1])
    np.savez_compressed(DATA / "pose-policy.npz", **best[1])
    output = {
        "features": FEATURES,
        "harbor_training_weights": survey,
        "uniform_weight_validation": ablation,
        "split": groups,
        "train_queries": sum(len(d["groups"]) for _, d in train),
        "train_candidates": len(x),
        "train_pairs": len(ii),
        "validation_selection": runs,
        "selected": best[2],
        "model_sha256": digest(DATA / "pose-policy.npz"),
        "source_gate_sha256": digest(bench.GATE),
    }
    for group in ("train", "validation", "test"):
        ds = read_split(group)
        if {s for s, _ in ds} != set(groups[group]):
            raise ValueError("Incomplete benchmark split")
        output[group], routes = evaluate(ds, best[1])
        output[group + "_original_routes"], _ = evaluate(ds, best[1], canonical=True)
        write_report(DATA / (group + "-choices.json"), routes)
    write_report(DATA / "evaluation.json", output)
    print("frozen", best[2], output["test"], flush=True)


def original_benchmark():
    """Run the archived SDXL/DA3 fusion gate with the frozen policy choosing B or C."""
    weights = dict(np.load(DATA / "pose-policy.npz"))
    summary = {"policy_sha256": digest(DATA / "pose-policy.npz"), "gate_sha256": digest(bench.GATE)}
    for group in ("validation", "test"):
        choices = {}
        for _, scene, frame, folder in bench.rows(group):
            source, rgb, _, cams = bench.cameras(scene, frame)
            z = bench.old_depth(group, scene, frame, rgb)
            cloud = initialize(source, rgb, z, 2, 1, max_depth_m=200)
            q = query(cloud, cams[0])
            sides = [small(c) for c in cams[1:]]
            feats = np.stack([features(q, c, render(cloud, c)) for c in sides])
            choices[scene, frame] = 1 + int(scores(feats, weights).argmax())
        # Only after selecting both cameras per scene, open archived outcomes and GT.
        data = bench.load_split(group)
        baseline = bench.baselines(data)
        predictions = {}
        for key, d in data.items():
            side = choices[key]
            if side == 2:
                # Fixed2 reads the five slots of the first auxiliary view.
                f = d["features"]
                d = {**d, "features": np.concatenate([f[..., :5], f[..., 10:15], f[..., 5:10]], axis=-1)}
            predictions[key] = bench.proposals(d, "fixed2")
        selected = bench.summarize(data, predictions, -np.inf)
        passed, _ = bench.decision(selected, baseline)
        if group == "test" and baseline != json.loads((bench.OUT / "test.json").read_text())["baselines"]:
            raise ValueError("Archived two/three-view control did not reproduce")
        summary[group] = {
            "selected": selected,
            "baselines": baseline,
            "passed": passed,
            "sides": [
                {"scene": s, "old_frame": f, "side": "B" if choice == 1 else "C"}
                for (s, f), choice in choices.items()
            ],
        }
    write_report(DATA / "original-fusion-gate.json", summary)
    print("archived SDXL test", summary["test"]["selected"], summary["test"]["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "train", "original"])
    stage = p.parse_args().stage
    if stage == "original":
        original_benchmark()
    elif stage == "extract":
        extract()
    else:
        train()

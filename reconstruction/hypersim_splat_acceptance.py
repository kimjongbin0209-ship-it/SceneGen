"""Learn Gaussian fusion from the consequences of a candidate in multiple posed Hypersim RGB-D views."""

import argparse
from dataclasses import replace

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from . import pose_feedback as policy
from .bundle import digest
from .gaussian_cpu import fragments, render
from .gaussian_wall_evidence import NAMES, WallEvidence, pair_evidence
from .geometry import initialize
from .harbor_wall_audit import OUT
from .hypersim_visibility import view
from .lora_reconstruction import read_rgb

DATA = OUT / "hypersim"


def hypothesis_costs(d, side):
    f = d["features"]
    start = 5 * side
    rel = abs(np.expm1(f[:, :, start].astype("f4")))
    color = f[:, :, start + 1]
    patch = f[:, :, start + 2]
    back = f[:, :, start + 3]
    possible = (
        d["allowed"]
        & (f[:, :, start + 4] > 0.5)
        & (rel <= 0.12)
        & (color <= 0.24)
        & (back <= 0.35)
    )
    strict = (rel <= 0.03) & (color <= 20 / 255) & (back <= 0.1)
    cost = (
        patch.astype("f4")
        + 0.035 * (abs(f[:, :, 1]) + abs(f[:, :, start]))
        + np.where(strict, 0.0, 2.0)
    )
    return np.where(possible, cost, np.inf)


def propose(d, side):
    score = hypothesis_costs(d, side)
    idx = score.argmin(1)
    ok = np.isfinite(score).any(1)
    return d["prior"] * bench.SCALES[idx], ok


def chunk_sources(cam, base):
    samples = fragments(base, cam)
    return samples, render(base, cam, samples=samples)


def candidate_evidence(base, layer, witnesses, truth_views, colors):
    result = []
    damage = []
    observable = []
    chunks = [
        WallEvidence(layer.take(slice(i, i + 1600))) for i in range(0, len(layer), 1600)
    ]
    for cam, gt, features in [(c, None, True) for c in witnesses] + [
        (c, z, False) for c, z in truth_views
    ]:
        reference = chunk_sources(cam, base)
        for block in chunks:
            block.measure(base, cam, truth=gt, measure=features, baseline=reference)
    for block in chunks:
        result.append(block.features(pair_evidence(block.cloud, colors)))
        damage.append(block.gt_wall)
        observable.append(block.gt_observed)
    return np.vstack(result), np.concatenate(damage), np.concatenate(observable)


def extract(group, scene, frame, folder):
    path = DATA / group / f"{scene}-{frame:04}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    source, rgb, target_file, cams = bench.cameras(scene, frame)
    predicted = bench.old_depth(group, scene, frame, rgb)
    base = initialize(source, rgb, predicted, 2, 1, max_depth_m=200)
    q = policy.query(base, cams[0])
    sides = [policy.small(c) for c in cams[1:]]
    pose_x = np.stack([policy.features(q, c, render(base, c)) for c in sides])
    with np.load(policy.DATA / "pose-policy.npz") as weights:
        side = 1 + int(policy.scores(pose_x, weights).argmax())
    with np.load(folder / "features.npz") as d:
        z, ok = propose(d, side)
        y = d["y"]
        x = d["x"]
        data = {
            k: d[k] for k in ("truth", "hidden", "seen", "total_hidden", "total_seen")
        }
    raw = np.flatnonzero(ok)
    if group == "train" and len(raw) > 6000:
        raw = raw[np.linspace(0, len(raw) - 1, 6000, dtype=int)]
    a = cams[0]
    colors = []
    for j in (0, side):
        with np.load(folder / f"depth-{j}.npz") as f:
            if f["rgb_sha256"].item() != digest(folder / f"used-{j}.png"):
                raise ValueError("Mismatched generated RGB-D")
            colors.append((cams[j], f["z"], read_rgb(folder / f"used-{j}.png")))
    full = np.full((a.height, a.width), np.nan, "f4")
    full[y[ok], x[ok]] = z[ok]
    all_ids = np.flatnonzero(ok)
    if not len(raw):
        np.savez_compressed(
            path,
            x=np.empty((0, len(NAMES)), np.float32),
            row=raw,
            z=z[raw],
            truth_wall=[],
            gt_observed=[],
            side=side,
            **{k: (v[raw] if v.ndim else v) for k, v in data.items()},
        )
        print(group, scene, frame, "no eligible depths", flush=True)
        return
    full_cloud = initialize(a, colors[0][2], full, 1, 1, max_depth_m=200)
    if len(full_cloud) != len(all_ids):
        raise ValueError("Candidate ordering differs")
    layer = full_cloud.take(np.searchsorted(all_ids, raw))
    layer = replace(layer, covars=layer.covars * 4)
    witnesses = [source, a, cams[side]]
    for c, deg in [(source, -36), (source, 36), (a, -54), (a, 54)]:
        angle = np.deg2rad(deg)
        rotation = np.array(
            [
                [np.cos(angle), 0, -np.sin(angle)],
                [0, 1, 0],
                [np.sin(angle), 0, np.cos(angle)],
            ]
        )
        witnesses.append(replace(c, world_to_camera=rotation @ c.world_to_camera))
    # Restrict input features to the predicted partial world and camera poses.
    # Additional captured depths may supervise damage only on the training split.
    truth_views = []
    if group == "train":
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
            with np.load(f) as record:
                c, _, gt = view(record, 0)
                truth_views.append((c, gt))
    features, wall, observed = candidate_evidence(
        base, layer, witnesses, truth_views, colors
    )
    np.savez_compressed(
        path,
        x=features,
        row=raw,
        z=z[raw],
        truth_wall=wall,
        gt_observed=observed,
        side=side,
        **{k: (v[raw] if v.ndim else v) for k, v in data.items()},
    )
    print(
        group,
        scene,
        frame,
        len(layer),
        "candidates",
        f"{int(wall.sum())} other-view GT violations"
        if truth_views
        else "without other-view GT",
        flush=True,
    )


def load(stage):
    result = {}
    for _, s, i, _ in bench.rows(stage):
        with np.load(DATA / stage / f"{s}-{i:04}.npz") as d:
            result[s, i] = {k: d[k] for k in d.files}
    return result


def scores(x, ck):
    t = np.clip((x - ck["mean"]) / ck["scale"], -6, 6)
    for w, b in [("w0", "b0"), ("w1", "b1")]:
        t = np.tanh(t @ ck[w].T + ck[b])
    out = 1 / (1 + np.exp(-(t @ ck["w2"].T + ck["b2"]).clip(-25, 25)))
    return (out[:, 0] * (1 - out[:, 1]) ** 2).astype("f4")


def evaluation(ds, weights, threshold):
    pred = {
        key: (d["z"], np.where(scores(d["x"], weights) >= threshold, 1.0, -np.inf))
        for key, d in ds.items()
    }
    return bench.summarize(ds, pred, 0)


def fit():
    import torch
    from torch import nn
    from torch.nn import functional

    torch.set_num_threads(3)
    torch.manual_seed(378711)
    train = load("train")
    val = load("validation")
    base = bench.baselines(bench.load_split("validation"))
    x = np.concatenate([d["x"] for d in train.values()])
    truth = np.concatenate([d["truth"] for d in train.values()])
    z = np.concatenate([d["z"] for d in train.values()])
    correct = np.isfinite(truth) & (abs(z - truth) <= 0.10 * truth)
    seen = np.concatenate([d["seen"] for d in train.values()])
    gt = np.concatenate([d["truth_wall"] for d in train.values()]).astype(bool)
    observed = np.concatenate([d["gt_observed"] for d in train.values()]).astype(bool)
    damage = gt | (seen & (z < truth - np.maximum(0.05, 0.025 * truth)))
    labels = np.stack([correct, damage], axis=1).astype("f4")
    obs = np.column_stack([np.isfinite(truth) & (truth > 0.3), observed | seen | gt])
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.035)
    features = torch.tensor(np.clip((x - mean) / scale, -6, 6))
    y = torch.from_numpy(labels)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 24),
        nn.Tanh(),
        nn.Linear(24, 12),
        nn.Tanh(),
        nn.Linear(12, 2),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.015)
    choose = None
    trials = []
    rng = np.random.default_rng(378711)
    sample = np.ones(len(x), "f4")
    for ep in range(1, 61):
        if ep == 31:
            # Mine training cases which a survey-based model rejects despite correct depth,
            # and cases it over-accepts despite measurable GT wall displacement.
            with torch.no_grad():
                v = model(features).sigmoid().numpy()
            hard = (correct & ~damage & (v[:, 0] * (1 - v[:, 1]) ** 2 < 0.4)) | (
                damage & (v[:, 1] < 0.5)
            )
            sample[hard] = 2.0
        for idx in np.array_split(rng.permutation(len(x)), max(1, len(x) // 1024)):
            logits = model(features[idx])
            losses = functional.binary_cross_entropy_with_logits(
                logits, y[idx], reduction="none"
            )
            w = (
                obs[idx]
                * sample[idx, None]
                * np.where(labels[idx, 1:] > 0, [1.0, 3.0], [1.0, 1.0])
            )
            wt = torch.tensor(w, dtype=torch.float32)
            loss = (wt * losses).sum() / wt.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep not in (10, 30, 45, 60):
            continue
        ck = {"mean": mean, "scale": scale}
        for j, m in enumerate((model[0], model[2], model[4])):
            ck[f"w{j}"] = m.weight.detach().numpy().copy()
            ck[f"b{j}"] = m.bias.detach().numpy().copy()
        for threshold in (0.025, 0.05, 0.10, 0.20, 0.35, 0.5, 0.65, 0.8):
            result = evaluation(val, ck, threshold)
            passed, margin = bench.decision(result, base)
            trials.append(
                {
                    "epoch": ep,
                    "threshold": threshold,
                    "passed": passed,
                    "margin": margin,
                }
            )
            if choose is None or margin > choose[0]:
                choose = margin, ck, threshold, ep, result
    _, ck, cut, ep, val_result = choose
    np.savez_compressed(OUT / "fusion-policy.npz", **ck, threshold=cut)
    stats = {
        "features": NAMES,
        "training_splats": len(x),
        "correct": int(correct.sum()),
        "observable": int(observed.sum()),
        "truth_wall": int(gt.sum()),
        "target_or_other_wall": int(damage.sum()),
        "epoch": ep,
        "threshold": cut,
        "gate_sha256": digest(bench.GATE),
        "trials": trials,
        "policy_sha256": digest(OUT / "fusion-policy.npz"),
    }
    for split in ("validation", "test"):
        ds = load(split)
        reference = bench.baselines(bench.load_split(split))
        final = val_result if split == "validation" else evaluation(ds, ck, cut)
        passed, _ = bench.decision(final, reference)
        ceiling = {}
        for (s, _i), d in ds.items():
            v = ceiling.setdefault(s, [0, 0])
            v[0] += int(
                (d["hidden"] & (abs(d["z"] - d["truth"]) <= 0.1 * d["truth"])).sum()
            )
            v[1] += int(d["total_hidden"])
        stats[split] = {
            "selected": final,
            "baselines": reference,
            "passed": passed,
            "correct_depth_ceiling": ceiling,
        }
    write_report(OUT / "benchmark.json", stats)
    print(ep, cut, stats["test"]["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "fit"])
    a = p.parse_args()
    if a.stage == "fit":
        fit()
    else:
        for row in bench.rows():
            extract(*row)

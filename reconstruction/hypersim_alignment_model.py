"""Supervised log-depth alignment from observed anchors and conservative fusion scores."""

import argparse

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as fusion
from . import hypersim_fusion as bench
from .hypersim_side_alignment import OUT, depth_witness, triplet
from .hypersim_visibility import view
from .keyframe_mask import optical_center


def rng_for(scene, i):
    return np.random.default_rng(8019 + i + int(scene[-3:]))


def choose_ids(mask, n, rng):
    ids = np.flatnonzero(mask)
    return rng.choice(ids, min(n, len(ids)), replace=False)


def maps(z, rgb, condition, cam, source, sz, scale, kind):
    h, w = z.shape
    y, x = np.indices((h, w), dtype=np.float32)
    good = np.isfinite(z) & (z > 0.3)
    lz = np.where(good, np.log(np.maximum(np.nan_to_num(z), 0.1)), 0).astype(np.float32)
    lock = np.zeros_like(good)
    delta = np.zeros_like(lz)
    if condition is not None:
        obs, edit, _ = condition
        lock = obs.supported & ~edit & good & (obs.depth > 0.3)
        delta[lock] = np.log(obs.depth[lock] / z[lock]).clip(-2, 2)
    mean = cv2.blur(delta, (41, 41)) / np.maximum(cv2.blur(lock.astype(np.float32), (41, 41)), 1e-5)
    local = np.zeros_like(lz)
    dist = np.full_like(lz, 2)
    if lock.any():
        dist, idx = cv2.distanceTransformWithLabels(
            (~lock).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        lut = np.zeros(idx.max() + 1, np.float32)
        lut[idx[lock]] = delta[lock]
        local = lut[idx]
        dist = np.minimum(dist / 64, 3)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    grad = lambda im: np.minimum(2, abs(cv2.Sobel(im, -1, 1, 0)) / 4 + abs(cv2.Sobel(im, -1, 0, 1)) / 4)
    zmed = np.median(lz[good]) if good.any() else 0
    ss = sz[np.isfinite(sz) & (sz > 0.3)]
    src = np.log(np.quantile(ss, [0.1, 0.5, 0.9])) if len(ss) else np.zeros(3)
    residual = np.quantile(delta[lock], [0.1, 0.5, 0.9]) if lock.any() else np.zeros(3)
    rel = cam.world_to_camera[:, :3] @ (optical_center(source) - optical_center(cam))
    constants = [
        float(lock.mean()),
        float(np.log(scale)) if scale > 0 else 0.0,
        float(zmed),
        *src,
        *residual,
        *rel,
        cam.world_to_camera[2, :3] @ source.world_to_camera[2, :3],
        float(kind == 0),
        float(kind == 1),
        float(kind == 2),
    ]
    channels = [
        lz,
        lz - zmed,
        gray,
        grad(gray),
        grad(lz),
        x / w - 0.5,
        y / h - 0.5,
        lock,
        dist,
        local,
        mean,
        *[np.full_like(lz, v) for v in constants],
    ]
    return np.stack(channels, axis=-1).astype(np.float32)


def all_maps(t, prior, root):
    d = rig.chosen_folder(root)

    def scale(folder):
        with np.load(folder / "depth-0.npz") as f:
            return float(f["scale"])

    return [
        maps(t["sz"], t["src_rgb"], None, t["s"], t["s"], t["sz"], 1.0, 0),
        maps(t["za"], t["ca"], t["A"], t["a"], t["s"], t["sz"], scale(prior), 1),
        maps(t["zd"], t["cd"], t["D"], t["d"], t["s"], t["sz"], scale(d), 2),
    ]


def sample_align():
    for _, sp, s, i, p, r in rig.routes("training"):
        dest = r / "alignment-samples.npz"
        if dest.exists():
            continue
        rig.wait_for(rig.chosen_folder(r) / "depth-0.npz", True)
        if not np.isfinite(rig.load_z(p, 0)).any():
            rig.wait_for(rig.chosen_folder(r) / "A-metric.npz", True)
        t = triplet(sp, s, i, p, r)
        m = all_maps(t, p, r)
        rng = rng_for(s, i)
        with np.load(bench.FRAMES / s / f"{i:04}.npz") as f:
            _, _, source = view(f, 0)
        target, _, hidden = fusion.lookup_truth(sp, s, i)
        witness = depth_witness(s, t["d"])
        xx = []
        yy = []
        for z, gt, input_map, priority in zip(
            (t["sz"], t["za"], t["zd"]),
            (source, target, witness),
            m,
            (np.zeros_like(hidden), hidden, t["D"][1]),
            strict=True,
        ):
            ok = np.isfinite(gt) & np.isfinite(z) & (gt > 0.3) & (z > 0.3)
            ids = np.unique(np.r_[choose_ids(ok, 2600, rng), choose_ids(ok & priority, 2600, rng)])
            xx.append(input_map.reshape(-1, input_map.shape[-1])[ids])
            yy.append(np.log(gt.ravel()[ids] / z.ravel()[ids]).astype(np.float32))
        np.savez_compressed(dest, x=np.concatenate(xx), y=np.concatenate(yy))
        print("samples", s, i, flush=True)


def fit(x, y, path, loss, seed, epochs=15):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(3)
    mu = x.mean(0)
    std = x.std(0).clip(0.04)
    xt = torch.from_numpy(np.clip((x - mu) / std, -7, 7).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.float32))
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016)
    for _ in range(epochs):
        for ids in torch.randperm(len(yt)).split(1024):
            h = net(xt[ids])
            objective = loss(h, yt[ids])
            opt.zero_grad()
            objective.backward()
            opt.step()
    params = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=mu, std=std, **params)


def forward(x, net):
    def silu(z):
        return z / (1 + np.exp(-z.clip(-50, 50)))

    h = ((x - net["mean"]) / net["std"]).clip(-7, 7)
    h = silu(h @ net["0.weight"].T + net["0.bias"])
    h = silu(h @ net["2.weight"].T + net["2.bias"])
    return h @ net["4.weight"].T + net["4.bias"]


def align_loss(h, y):
    import torch

    upper = y - h[:, 1]
    return (
        torch.nn.functional.smooth_l1_loss(h[:, 0], y, beta=0.12)
        + 0.6 * torch.maximum(0.9 * upper, -0.1 * upper).mean()
    )


def train_alignment():
    data = {}
    for _, _, s, i, _, r in rig.routes("training"):
        with np.load(r / "alignment-samples.npz") as f:
            data.setdefault(s, []).append((f["x"], f["y"]))
    for held in [*data, None]:
        batch = [b for s, items in data.items() if s != held for b in items]
        x, y = [np.concatenate(v) for v in zip(*batch, strict=True)]
        fit(x, y.clip(-1.6, 1.6), OUT / "models" / f"depth-{held or 'all'}.npz", align_loss, 3784)


def corrections(t, p, r, weights):
    m = all_maps(t, p, r)
    result = []
    for depth, x in zip((t["sz"], t["za"], t["zd"]), m, strict=True):
        h = forward(x, weights)
        result.append(
            (
                depth * np.exp(h[..., 0].clip(-1.2, 1.2)),
                depth * np.exp(np.maximum(h[..., 0], h[..., 1]).clip(-1.2, 1.4)),
            )
        )
    return result


def audit():
    from collections import Counter

    from pose_validation.__main__ import write_report

    from .gaussian_cpu import render
    from .geometry import initialize

    sums = {}
    bias = {}
    cohorts = Counter()
    for _, sp, s, i, p, r in rig.routes("training"):
        t = triplet(sp, s, i, p, r)
        truth, seen, hidden = fusion.lookup_truth(sp, s, i)
        cloud = initialize(t["s"], t["src_rgb"], t["sz"], 2, 1, max_depth_m=200)
        cams = bench.cameras(s, i)[3]
        guards = [
            ("source", t["s"], render(cloud, t["s"])),
            *[(str(j), cam, bench.read_condition(p, j)[0]) for j, cam in enumerate(cams)],
        ]
        parent, _ = rig.ranked_parent(r, cloud, t["a"], t["ca"], guards, truth.shape)
        before = render(parent, t["a"])
        z, c, funnel = fusion.fuse(
            t["a"],
            t["za"],
            t["ca"],
            t["d"],
            t["zd"],
            t["cd"],
            t["D"][1],
            ~before.supported & ~np.isfinite(t["parent"]),
            t["s"],
            t["sz"],
        )
        _, z = fusion.fill_layer(
            t["a"], z, c, parent, [*guards, ("parent", t["a"], before), ("side", t["d"], t["D"][0])]
        )
        cohorts.update(
            overlap_no_depth=int((hidden & funnel["side_overlap"] & ~funnel["depth_agreement"]).sum()),
            added_foreground=int((seen & (truth - z > np.maximum(0.05, 0.025 * truth))).sum()),
        )
        with np.load(r / "alignment-samples.npz") as f, np.load(OUT / "models" / f"depth-{s}.npz") as weights:
            x, y = f["x"], f["y"]
            h = forward(x, weights)[:, 0].clip(-1.2, 1.2)
            for j, kind in enumerate(("source", "A", "D")):
                mask = x[:, j - 3] > 0.5
                raw, fit = y[mask], (y - h)[mask]
                sums.setdefault(kind, Counter()).update(
                    n=len(raw),
                    abs_log_raw=float(abs(raw).sum()),
                    abs_log_oof=float(abs(fit).sum()),
                    raw_correct=int((abs(np.exp(-raw) - 1) <= 0.10).sum()),
                    oof_correct=int((abs(np.exp(-fit) - 1) <= 0.10).sum()),
                )
                bias.setdefault(s, {}).setdefault(kind, []).extend(raw.tolist())
    summary = {
        s: {k: float(np.median(x)) if x else None for k, x in vals.items()} for s, vals in bias.items()
    }
    write_report(
        OUT / "training-audit.json",
        {"samples": sums, "previous_failures": cohorts, "median_log_gt_over_raw": summary},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["samples", "train", "audit"])
    stage = parser.parse_args().stage
    if stage == "samples":
        sample_align()
    elif stage == "train":
        train_alignment()
    else:
        audit()

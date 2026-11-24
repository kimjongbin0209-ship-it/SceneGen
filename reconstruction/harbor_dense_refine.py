"""Fit the new Gaussian centers to rendered metric depth with optional Pearson and optical zoom."""

import argparse
import json
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from .gaussian_cpu import fragments
from .geometry import pixels_at
from .harbor_dense_capture import EVIDENCE, OUT, PARENT, write_json
from .harbor_dense_fusion import Bank, guard_setup, score_world
from .harbor_metric_depth import ARMS, ROOT, pearson_loss
from .town import load_world, save_world
from .warehouse_budget import protect


def zoom_target(bank, i, zoom, *, with_rgb=False):
    camera = bank.cameras[i].resized(112, 63)
    k = camera.intrinsic.copy()
    k[:2, :2] *= zoom
    camera = replace(camera, intrinsic=k)
    # Inverse ray warp into recorded views at exactly the same optical center.
    # Neighboring yaws supply a real side margin for zoom-out; uncovered vertical rays stay invalid.
    rays = camera.rays()
    target = np.full((camera.height, camera.width), np.nan, "f4")
    color = np.zeros((*target.shape, 3), "u1") if with_rgb else None
    best = np.full(target.shape, -1.0, "f4")
    base = (i // 8) * 8
    for offset in (-1, 1, 0):
        j = base + (i % 8 + offset) % 8
        old = bank.cameras[j]
        local = rays @ old.world_to_camera[:, :3].T
        proj = local @ old.intrinsic.T
        uv = proj[..., :2] / np.maximum(proj[..., 2:], 1.0e-5)
        px, inside = pixels_at(uv.reshape(-1, 2), old)
        x, y = px.T
        margin = np.minimum.reduce(
            (
                uv[..., 0],
                old.width - 1 - uv[..., 0],
                uv[..., 1],
                old.height - 1 - uv[..., 1],
            )
        )
        # The native yaw wins its own pixels to keep the measured target identical under zoom.
        priority = margin + (1000 if offset == 0 else 0)
        valid = (
            inside.reshape(target.shape)
            & (local[..., 2] > 0.1)
            & (margin >= 1)
            & (priority > best)
        )
        measured = (
            bank.metric[j][y, x].reshape(target.shape).astype("f4")
            * bank.scales[j]
            / np.maximum(local[..., 2], 0.1)
        )
        valid &= (measured > 0.5) & (measured < 32)
        best[valid] = priority[valid]
        target[valid] = measured[valid]
        if with_rgb:
            color[valid] = bank.color[j][y, x].reshape(color.shape)[valid]
    return (camera, target, color) if with_rgb else (camera, target)


def rays_for_fit(world, first, bank, index, zoom, rng, *, with_rgb=False):
    cam, target, *colors = zoom_target(bank, index, zoom, with_rgb=with_rgb)
    px, ids, z, a = fragments(world, cam)
    if not len(px):
        return None
    order = np.lexsort((ids, z, px))
    px, ids, z, a = px[order], ids[order], z[order], a[order].astype("f8")
    starts = np.r_[0, np.flatnonzero(np.diff(px)) + 1]
    counts = np.diff(np.r_[starts, len(px)])
    prefix = np.r_[0.0, np.cumsum(np.log1p(-a))]
    trans = np.exp(prefix[:-1] - np.repeat(prefix[starts], counts))
    weight = a * trans
    weight[trans * (1 - a) <= 1.0e-4] = 0
    alpha = np.add.reduceat(weight, starts)
    denom = np.maximum(alpha, 1.0e-8)
    expected = np.add.reduceat(weight * z, starts) / denom
    new_fraction = np.add.reduceat(weight * (ids >= first), starts) / denom
    gt = target.ravel()[px[starts]]
    valid = np.flatnonzero(
        (alpha > 0.65)
        & (new_fraction > 0.075)
        & np.isfinite(gt)
        & (abs(expected - gt) < np.maximum(0.3, 0.25 * gt))
    )
    if len(valid) < 20:
        return None
    selected = np.sort(rng.choice(valid, min(384, len(valid)), replace=False))
    lookup = np.full(len(starts), -1, "i4")
    lookup[selected] = np.arange(len(selected))
    local = np.repeat(lookup, counts)
    take = (local >= 0) & (ids >= first) & (weight > 0.001)
    weights = weight[take] / np.repeat(denom, counts)[take]
    tensors = tuple(
        torch.from_numpy(np.asarray(v))
        for v in (
            expected[selected].astype("f4"),
            gt[selected].astype("f4"),
            ids[take].astype("i8") - first,
            local[take].astype("i8"),
            weights.astype("f4"),
            cam.world_to_camera[2, :3].astype("f4"),
        )
    )
    if not with_rgb:
        return tensors
    base_rgb = (
        np.add.reduceat(weight[:, None] * world.rgb[ids], starts, axis=0)[selected]
        / denom[selected, None]
    )
    target_rgb = colors[0].reshape(-1, 3)[px[starts[selected]]] / 255
    return (
        *tensors,
        torch.from_numpy(base_rgb.astype("f4")),
        torch.from_numpy(target_rgb.astype("f4")),
    )


def train(n):
    torch.set_num_threads(2)
    choice = json.loads((ROOT / "selection.json").read_text())["chosen"]
    bank = Bank(n, choice)
    source = OUT / (f"world-{n:04}" + ("" if choice == "raw" else "-" + choice))
    ref = json.loads((source / "results.json").read_text())
    scene, sky = load_world(source / "world.npz")
    original = load_world(PARENT)[0]
    count = ref["fusion"]["inserted"]
    first = len(scene) - count
    if count <= 0:
        raise ValueError("No fused primitives to refine")
    with np.load(EVIDENCE / "anchor.npz") as f:
        anchor = dict(f)
    guards, all_guards, _ = guard_setup(original, anchor)
    # Equal station/pose examples in all arms. Holdout C40 never enters Bank.
    cache = {}
    cache_aug = {}
    rng = np.random.default_rng(37822)
    permutation = rng.permutation(n)
    for t, i in enumerate(permutation):
        z = float((0.78, 1.0, 1.28)[t % 3])
        fixed = rays_for_fit(
            scene, first, bank, i, 1.0, np.random.default_rng(int(i) + 174)
        )
        aug = (
            fixed
            if z == 1
            else rays_for_fit(
                scene, first, bank, i, z, np.random.default_rng(int(i) + 174)
            )
        )
        if fixed is not None and aug is not None:
            cache[i] = fixed
            cache_aug[i] = aug
    if not cache:
        raise ValueError("No metric observations of the candidate Gaussians")
    limits = (
        torch.from_numpy(
            np.sqrt(np.trace(scene.covars[first:], axis1=1, axis2=2)).astype("f4")
        ).clamp(0.012, 0.16)
        * 0.5
    )
    for arm in ARMS:
        data = cache_aug if arm == "pearson_zoom" else cache
        offsets = torch.nn.Parameter(torch.zeros(count, 3))
        opt = torch.optim.Adam([offsets], lr=0.025)
        loss_history = []
        for epoch in range(3):
            meter = []
            for key in np.random.default_rng(37822 + epoch).permutation(list(data)):
                base, target, idx, pixel, weight, direction = data[key]
                shift = limits[idx, None] * offsets[idx].tanh()
                pred = base.index_add(0, pixel, weight * (shift * direction).sum(1))
                metric = F.smooth_l1_loss(pred, target, beta=0.15)
                p = pred.view(1, 1, 1, -1)
                g = target.view(1, 1, 1, -1)
                corr = pearson_loss(p, g, torch.ones_like(g, dtype=torch.bool))
                loss = (
                    metric
                    + (0.35 * corr if arm != "metric" else 0)
                    + 0.005 * shift.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                meter.append(float(loss.detach()))
            loss_history.append(float(np.mean(meter)))
        shifts = (limits[:, None] * offsets.tanh()).detach().numpy()
        proposal = scene.take(np.arange(first, len(scene)))
        proposal.means = proposal.means + shifts
        safe = protect(proposal, all_guards, False)
        means = scene.means.copy()
        means[first:][safe] = proposal.means[safe]
        world = replace(scene, means=means)
        out = OUT / (f"world-{n:04}-fit-" + arm)
        out.mkdir(exist_ok=True)
        save_world(out / "world.npz", world, sky)
        scores, wall, route = score_world(world, original, guards, anchor, out)
        write_json(
            out / "results.json",
            {
                "frames": n,
                "depth_arm": choice,
                "fit_arm": arm,
                "source": source.name,
                "common_training_poses": len(data),
                "zoom_factors": list(
                    (0.78, 1.0, 1.28) if arm == "pearson_zoom" else (1.0,)
                ),
                "training_loss": loss_history,
                "fitting": "fixed native visibility and transmittance per sampled lens; small center updates; full Gaussian re-render for evaluation",
                "rays_per_epoch": sum(len(a[0]) for a in data.values()),
                "moved": int((safe & (np.linalg.norm(shifts, axis=1) > 1.0e-6)).sum()),
                "restored_by_guard": int((~safe).sum()),
                "mean_shift_m": float(np.linalg.norm(shifts[safe], axis=1).mean())
                if safe.any()
                else 0.0,
                "gaussians": len(world),
                "scores": scores,
                "guards": wall,
                "route": route,
            },
        )
        print(arm, scores["result"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("views", type=int)
    train(p.parse_args().views)

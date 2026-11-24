"""Matched renderer supervision with exactly the same color fit and XYZ gradients on or off."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from .harbor_dense_capture import EVIDENCE, PARENT
from .harbor_dense_fusion import BUDGET, Bank, guard_setup
from .harbor_dense_refine import rays_for_fit
from .harbor_metric_depth import pearson_loss
from .harbor_surface_audit import ROOT, evaluate_world
from .harbor_surface_fusion import apply_patches, stat
from .harbor_surface_tracks import bounds
from .town import load_world
from .warehouse_budget import protect


def thickness(before, after):
    # Local PCA normal is frozen on pre-fit centers. Compare robust thickness on the same spatial neighbors.
    if len(before) < 9:
        return {"groups": 0, "ratios": []}
    tree = cKDTree(before)
    ratios = []
    for p in before:
        d, idx = tree.query(p, k=9)
        if d[-1] > 1.5:
            continue
        group = before[idx].astype("f8")
        _, s, v = np.linalg.svd(group - group.mean(0), full_matrices=False)
        if s[1] < 0.04:
            continue
        initial = np.ptp(np.percentile(group @ v[-1], [10, 90]))
        if initial > 0.01:
            ratios.append(np.ptp(np.percentile(after[idx] @ v[-1], [10, 90])) / initial)
    return {"groups": len(ratios), "p10_median_p90": stat(ratios)}


def run():
    torch.set_num_threads(2)
    world, sky = load_world(ROOT / "full-local-depth" / "world.npz")
    parent = load_world(PARENT)[0]
    bank = Bank(1024, "pearson_zoom")
    with np.load(ROOT / "fit-tracks.npz") as f:
        apply_patches(
            bank, {"views": f["views"], "uv": f["uv"], "factors": f["local_scales"]}
        )
    with np.load(EVIDENCE / "anchor.npz") as f:
        anchor = dict(f)
    guards, all_guards, _ = guard_setup(parent, anchor)
    first = len(world) - BUDGET
    colors = torch.from_numpy(world.rgb[first:].astype("f4"))
    centers = world.means[first:].copy()
    lim = (
        torch.from_numpy(
            np.sqrt(np.trace(world.covars[first:], axis1=1, axis2=2)).astype("f4")
        ).clamp(0.012, 0.16)
        * 0.5
    )
    data = []
    for t, i in enumerate(np.random.default_rng(37822).permutation(len(bank.rows))):
        zoom = (0.78, 1.0, 1.28)[t % 3]
        row = rays_for_fit(
            world,
            first,
            bank,
            i,
            zoom,
            np.random.default_rng(174 + int(i)),
            with_rgb=True,
        )
        if row is not None:
            data.append(row)
        if (t + 1) % 256 == 0:
            print("views", t + 1, len(data), flush=True)
    if not data:
        raise RuntimeError("No rendering observations")
    labels = []
    fitted = []
    for freeze in [False, True]:
        delta = torch.zeros((BUDGET, 3), requires_grad=not freeze)
        shade = torch.nn.Parameter(torch.zeros_like(colors))
        opt = torch.optim.Adam([shade] if freeze else [shade, delta], lr=0.025)
        curve = []
        for epoch in range(3):
            losses = []
            for index in np.random.default_rng(37822 + epoch).permutation(len(data)):
                base, target, ids, px, weight, forward, base_color, ref_color = data[
                    index
                ]
                shift = lim[ids, None] * delta[ids].tanh()
                pred = base.index_add(0, px, weight * (shift * forward).sum(1))
                clr = (colors[ids] + 0.10 * shade[ids].tanh()).clamp(0, 1) - colors[ids]
                out = base_color.index_add(0, px, weight[:, None] * clr)
                p = pred.reshape(1, 1, 1, -1)
                g = target.reshape_as(p)
                geom = F.smooth_l1_loss(pred, target, beta=0.15) + 0.35 * pearson_loss(
                    p, g, torch.ones_like(g, dtype=torch.bool)
                )
                photo = F.smooth_l1_loss(out, ref_color, beta=0.07)
                loss = (
                    geom + photo + 0.005 * (shift.square().mean() + clr.square().mean())
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            curve.append(float(np.mean(losses)))
        if freeze and delta.grad is not None:
            raise AssertionError("Unexpected XYZ gradient")
        move = (lim[:, None] * delta.tanh()).detach().numpy()
        proposal = world.take(np.arange(first, len(world)))
        proposal.means += move
        safe = protect(proposal, all_guards, False)
        new = world.take(np.arange(len(world)))
        xyz = new.means[first:]
        xyz[safe] = proposal.means[safe]
        new.rgb[first:] = (colors + 0.10 * shade.tanh()).clamp(0, 1).detach().numpy()
        if freeze and not np.array_equal(new.means, world.means):
            raise AssertionError("Point centers changed")
        lo, hi = bounds()
        roi = ((centers >= lo) & (centers <= hi)).all(1)
        label = "full-xyz-stop" if freeze else "full-xyz-on"
        labels.append(label)
        fitted.append(
            (
                new,
                {
                    "center_gradient": not freeze,
                    "color_gradient": True,
                    "training_poses": len(data),
                    "rays_per_epoch": sum(len(x[0]) for x in data),
                    "epochs": 3,
                    "training_loss": curve,
                    "moved": int((np.linalg.norm(xyz - centers, axis=1) > 1e-6).sum()),
                    "max_shift_m": float(np.linalg.norm(xyz - centers, axis=1).max()),
                    "color_changed": int(
                        (abs(new.rgb[first:] - colors.numpy()).max(1) > 1e-6).sum()
                    ),
                    "guard_restore": int((~safe).sum()),
                    "covariance_unchanged": bool(
                        np.array_equal(world.covars, new.covars)
                    ),
                    "thickness": thickness(centers, xyz),
                    "warehouse_thickness": thickness(centers[roi], xyz[roi]),
                },
            )
        )
    if not np.array_equal(fitted[0][0].rgb, fitted[1][0].rgb):
        raise AssertionError("Appearance differs between XYZ ablations")
    for label, (scene, meta) in zip(labels, fitted, strict=True):
        evaluate_world(label, scene, sky, parent, guards, anchor, meta)


if __name__ == "__main__":
    run()

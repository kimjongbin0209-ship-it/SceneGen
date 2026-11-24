"""Train a pre-alignment co-visibility classifier and protect observed walls along candidate rays."""

import argparse

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_alignment_model as nn
from .hypersim_side_alignment import depth_witness, triplet
from .hypersim_wall_guard import OUT
from .keyframe_mask import optical_center


def labels(t, s, truth):
    valid = np.isfinite(truth) & (truth > 0.3)
    ids = np.flatnonzero(valid)
    points = optical_center(t["a"]) + t["a"].rays()[valid] * truth[valid, None]
    _, pix, z, inside = rig.point_lookup(t["d"], points)
    witness = depth_witness(s, t["d"])[pix[:, 1], pix[:, 0]]
    shared = inside & np.isfinite(witness) & (abs(witness / np.maximum(0.05, z) - 1) <= 0.05)
    occluded = inside & np.isfinite(witness) & (witness < 0.95 * z)
    result = np.full(truth.shape, -1, np.int8)
    result.ravel()[ids[~inside]] = 0
    result.ravel()[ids[occluded]] = 1
    result.ravel()[ids[shared]] = 2
    return result


def wall_inputs(t):
    z = t["sz"].astype(np.float32)
    valid = np.isfinite(z) & (z > 0.3)
    clean = np.where(valid, z, 0)
    depth = [clean]
    for radius in (2, 5, 9):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        depth.extend([cv2.erode(np.where(valid, z, 200).astype(np.float32), ker), cv2.dilate(clean, ker)])
    return (
        depth,
        cv2.blur(t["src_rgb"].astype(np.float32) / 255, (5, 5)),
        cv2.blur(t["ca"].astype(np.float32) / 255, (5, 5)),
        t["a"].rays(),
    )


def wall_features(t, context, ids, z):
    depths, src_rgb, gen_rgb, rays = context
    ys, xs = np.unravel_index(ids, t["za"].shape)
    ray = rays[ys, xs] * z[:, None]
    origin = optical_center(t["a"])
    offsets = (1, 1.02, 1.04, 1.08, 1.12, 1.20, 1.36, 1.55)
    # Densely test competing source walls just behind the proposal; trace the
    # changing projected source pixel instead of checking a fixed neighbourhood alone.
    rows = []
    discrepancies = []
    signed = []
    risks = []

    def ratio(projected, surface, observed):
        return np.where(
            observed & (surface > 0.3), np.log(np.maximum(projected, 0.03) / np.maximum(surface, 0.03)), 2
        )

    for f in offsets:
        _, px, sz, ok = rig.point_lookup(t["s"], origin + ray * f)
        x, y = px.T
        ref = depths[0][y, x]
        observed = ok & (ref > 0.3)

        gap = ratio(sz, ref, observed)
        color = abs(src_rgb[y, x] - gen_rgb[ys, xs]).mean(1)
        signed.append(gap)
        discrepancies.append(np.where(observed, color, 1))
        radii = [ratio(sz, d[y, x], observed) for d in depths[1:]]
        risks.append(radii[3])
        if f in (1, 1.04, 1.12, 1.36):
            rows.extend([observed, gap, *radii, color])
    gaps = np.array(signed)
    colors = np.array(discrepancies)
    best = np.abs(gaps[1:]).argmin(0) + 1
    j = np.arange(len(ids))
    source_valid = gaps != 2
    # A signed clearance below zero indicates a competing source surface farther away.
    rows.extend(
        [
            np.log(np.maximum(z, 0.03)),
            gaps.min(0),
            abs(gaps[1:]).min(0),
            np.min(risks, axis=0),
            gaps[best, j],
            colors[best, j],
            np.array(offsets)[best],
            source_valid.mean(0),
            np.where(abs(gaps) < 0.12, colors, 1).min(0),
        ]
    )
    return np.nan_to_num(np.stack(rows, 1), nan=2, posinf=2, neginf=-2).clip(-5, 5).astype(np.float32)


def samples():
    census = []
    for _, sp, s, i, p, r in rig.routes("training"):
        dest = OUT / "train" / s / f"{i:04}"
        t = triplet(sp, s, i, p, r)
        truth, seen, hidden = old.lookup_truth(sp, s, i)
        visibility = labels(t, s, truth)
        rng = nn.rng_for(s, i)
        with np.load(dest / "parent.npz") as f:
            parent = f["z"]
        with np.load(dest / "local.npz") as f:
            local = f["local"]
            vfeatures = f["features"]
        # Sample both occluded and shared surfaces inside the side frustum. Out of
        # field negatives are capped to avoid masking failures on true overlap.
        scope = t["A"][1] & np.isfinite(t["za"])
        ids = np.unique(
            np.concatenate(
                [
                    nn.choose_ids(scope & region & (visibility == k), cap, rng)
                    for region in (hidden, ~hidden)
                    for k, cap in ((0, 600), (1, 1700), (2, 2200))
                ]
            )
        )
        xv = vfeatures.reshape(-1, vfeatures.shape[-1])[ids]
        yv = np.stack([visibility.ravel()[ids] == 2, hidden.ravel()[ids]], 1)
        context = wall_inputs(t)
        examples = []
        targets = []
        tol = np.maximum(0.05, 0.025 * truth)
        prior_fp = seen & (truth - parent > tol)
        prior_correct = hidden & (abs(parent / truth - 1) <= 0.10)
        stats = {
            "scene": s,
            "frame": i,
            "parent_foreground": int(prior_fp.sum()),
            "parent_correct": int(prior_correct.sum()),
            "matched_perturbations": 0,
            "real_near_misses": 0,
        }
        # Include every natural hard negative up to the cap, plus examples that
        # mimic a slightly-too-near prediction passing the original wall test.
        for name, z in (
            ("parent", parent),
            ("local", local),
            ("near", truth * rng.uniform(0.94, 0.98, truth.shape)),
            ("safe", truth * rng.uniform(0.99, 1.06, truth.shape)),
        ):
            front = seen & (truth - z > tol)
            correct = hidden & (abs(z / truth - 1) <= 0.10)
            mask = (seen | hidden) & np.isfinite(z) & scope
            if name == "near":
                ys, xs = np.nonzero(mask & front)
                pts = optical_center(t["a"]) + context[-1][ys, xs] * z[ys, xs, None]
                _, pix, zs, inside = rig.point_lookup(t["s"], pts)
                zz = t["sz"][pix[:, 1], pix[:, 0]]
                gate = inside & np.isfinite(zz) & (zs >= zz + np.maximum(0.05, 0.025 * zz))
                mask[:] = False
                mask[ys[gate], xs[gate]] = True
                stats["matched_perturbations"] = int(mask.sum())
            if name == "parent":
                stats["real_near_misses"] = int((mask & front & (z / truth > 0.94)).sum())
            ids = np.unique(
                np.concatenate(
                    [
                        nn.choose_ids(mask & region, cap, rng)
                        for region, cap in ((front, 2600), (correct, 2300), (~front & ~correct, 1500))
                    ]
                )
            )
            if len(ids):
                examples.append(wall_features(t, context, ids, z.ravel()[ids]))
                targets.append(np.stack([front.ravel()[ids], correct.ravel()[ids]], 1))
        if examples:
            xw, yw = np.concatenate(examples), np.concatenate(targets)
        else:
            xw = wall_features(t, context, np.empty(0, int), np.empty(0, np.float32))
            yw = np.empty((0, 2), bool)
        np.savez_compressed(dest / "training.npz", xv=xv, yv=yv, xw=xw, yw=yw)
        census.append(stats)
        print("training labels", s, i, stats["parent_foreground"], flush=True)
    write_report(OUT / "training.json", census)


def loss_vis(h, y):
    from torch.nn import functional as F

    shared, hidden = y.T
    return (
        F.binary_cross_entropy_with_logits(h[:, 0], shared, reduction="none") * (1 + hidden)
    ).mean() + 0.2 * F.binary_cross_entropy_with_logits(h[:, 1], hidden)


def loss_wall(h, y):
    from torch.nn import functional as F

    return F.binary_cross_entropy_with_logits(
        h[:, 0], y[:, 0], pos_weight=h.new_tensor(2.5)
    ) + 0.35 * F.binary_cross_entropy_with_logits(h[:, 1], y[:, 1])


def train():
    files = sorted((OUT / "train").glob("*/*/training.npz"))
    if len(files) != sum(1 for _ in rig.routes("training")):
        raise ValueError("Incomplete training routes")
    for arm, loss in (("v", loss_vis), ("w", loss_wall)):
        xs = []
        ys = []
        for path in files:
            with np.load(path) as f:
                xs.append(f["x" + arm].astype(np.float32))
                ys.append(f["y" + arm])
        nn.fit(np.concatenate(xs), np.concatenate(ys), OUT / f"{arm}.npz", loss, 7800 + ord(arm), epochs=18)


def probability(x, weights):
    return 1 / (1 + np.exp(-nn.forward(x, weights)[..., 0].clip(-24, 24)))


def context_samples():
    for _, sp, s, i, p, r in rig.routes("training"):
        dest = OUT / "train" / s / f"{i:04}"
        t = triplet(sp, s, i, p, r)
        truth, seen, hidden = old.lookup_truth(sp, s, i)
        vis = labels(t, s, truth)
        rng = nn.rng_for(s, i)
        scope = t["A"][1] & np.isfinite(t["za"])
        ids = np.unique(
            np.concatenate(
                [
                    nn.choose_ids(scope & region & (vis == k), cap, rng)
                    for region in (hidden, ~hidden)
                    for k, cap in ((0, 260), (1, 2300), (2, 2300))
                ]
            )
        )
        with np.load(dest / "local.npz") as f, np.load(dest / "context.npz") as b:
            x = np.concatenate(
                [im.reshape(-1, im.shape[2])[ids] for im in (f["features"], b["features"])], axis=1
            )
        with np.load(dest / "parent.npz") as f:
            z = f["z"]
        fail = seen & (truth - z > np.maximum(0.05, 0.025 * truth))
        j = np.flatnonzero(fail)
        wall = wall_features(t, wall_inputs(t), j, z.ravel()[j])
        np.savez_compressed(
            dest / "context-train.npz",
            x=x,
            y=np.stack([vis.ravel()[ids] == 2, hidden.ravel()[ids]], 1),
            natural=wall,
            mild=(z.ravel()[j] / truth.ravel()[j] > 0.94),
        )


def context_fit():
    files = sorted((OUT / "train").glob("*/*/context-train.npz"))
    if len(files) != sum(1 for _ in rig.routes("training")):
        raise ValueError("Missing context training data")
    xs = []
    ys = []
    for path in files:
        with np.load(path) as f:
            xs.append(f["x"].astype(np.float32))
            ys.append(f["y"])
    nn.fit(np.concatenate(xs), np.concatenate(ys), OUT / "v-context.npz", loss_vis, 7802, epochs=15)
    # Bound the learned exception to the upper-wall clearance using out-of-scene
    # risks on natural, slightly-too-near foreground errors of the original selector.
    cross = []
    all_scores = []
    for scene in sorted({p.parent.parent.name for p in files}):
        xs = []
        ys = []
        evals = []
        for path in files:
            if path.parent.parent.name == scene:
                with np.load(path) as f:
                    evals.append((f["natural"], f["mild"]))
            else:
                with np.load(path.parent / "training.npz") as f:
                    xs.append(f["xw"])
                    ys.append(f["yw"])
        w = OUT / "crossfit" / f"wall-{scene}.npz"
        nn.fit(np.concatenate(xs), np.concatenate(ys), w, loss_wall, 7800 + ord("w"), epochs=18)
        with np.load(w) as net:
            for x, mild in evals:
                score = probability(x, net)
                cross.extend(score[mild].tolist())
                all_scores.extend(score.tolist())
    if not cross:
        raise ValueError("No natural near-surface errors for cross-fitting")
    # Only the least risky tail can bypass a negative upper clearance.
    write_report(
        OUT / "risk-calibration.json",
        {
            "mild": len(cross),
            "total": len(all_scores),
            "max_bypass": float(min(0.30, np.quantile(cross, 0.10), np.quantile(all_scores, 0.10))),
            "risk_median": float(np.median(cross)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("samples", "fit", "context-samples", "context-fit"))
    args = p.parse_args()
    {"samples": samples, "fit": train, "context-samples": context_samples, "context-fit": context_fit}[
        args.stage
    ]()

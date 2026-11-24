"""Matched training perturbations on opposite sides of observed occlusion boundaries."""

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_alignment_model as nnutil
from . import hypersim_shared_learning as shared
from . import hypersim_wall_envelope as envelope
from .hypersim_contrast_inputs import CACHE, OUT, previous_params, wall_evidence
from .hypersim_contrast_train import append_batch, boundary_pairs, cut_rows, train_head
from .hypersim_side_alignment import triplet


def augment():
    census = []
    with np.load(CACHE / "wall-envelope.npz") as env, np.load(CACHE / "w.npz") as oldnet:
        for _, sp, s, i, p, r in rig.routes("training"):
            folder = OUT / "train" / s / f"{i:04}"
            t = triplet(sp, s, i, p, r)
            with np.load(folder / "labels.npz") as f:
                gt, seen, h = f["truth"], f["seen"], f["hidden"]
            with np.load(CACHE / "train" / s / f"{i:04}" / "context.npz") as f:
                ctx = {k: f[k] for k in ("A", "D", "anchorsA", "anchorsD")}
            core = shared.wall_inputs(t)
            rng = nnutil.rng_for(s, i)
            all_data = [[], [], [], 0]
            stats = {"scene": s, "frame": i, "positive": 0, "foreground": 0, "both_rejected_pairs": 0}
            for rep in range(3):
                noise = rng.uniform(-0.02, 0.03, gt.shape)
                z = np.where(h, gt * (1 + noise), gt * rng.uniform(0.935, 0.972, gt.shape)).astype(np.float32)
                domain = t["A"][1] & (seen | h) & np.isfinite(z)
                ids = np.flatnonzero(domain)
                cap = nnutil.choose_ids(domain, 20000, rng)
                # Keep hidden positives from both sides of rare, thin occlusion boundaries.
                ids = np.unique(np.r_[cap, nnutil.choose_ids(domain & h, 3800, rng)])
                clear = envelope.clearances(t, np.where(domain, z, np.nan), env["table"])[
                    ..., previous_params()["envelope"]
                ].ravel()[ids]
                parts = []
                scores = []
                for chunk in np.array_split(np.arange(len(ids)), max(1, (len(ids) + 3999) // 4000)):
                    sel = ids[chunk]
                    depth = z.ravel()[sel]
                    base = shared.wall_features(t, core, sel, depth)
                    prev = shared.probability(base, oldnet)
                    parts.append(wall_evidence(t, core, sel, depth, ctx, prev, clear[chunk], base))
                    scores.append(prev)
                x = np.concatenate(parts)
                risk = np.concatenate(scores)
                good = h.ravel()[ids]
                front = seen.ravel()[ids] & (
                    (gt - z).ravel()[ids] > np.maximum(0.05, 0.025 * gt.ravel()[ids])
                )
                # Same original decision and plausible source line of sight for both classes.
                rejected = (risk > previous_params()["risk"]) & (clear >= 0) & (x[:, 0] > 0.5) & (x[:, 1] > 0)
                pos = good & rejected
                neg = front & rejected
                pairs = boundary_pairs(ids, pos, neg, risk, gt.shape, 450, rng)
                stats["positive"] += int(pos.sum())
                stats["foreground"] += int(neg.sum())
                stats["both_rejected_pairs"] += len(pairs)
                batch = cut_rows(x, np.column_stack([good, front, good]), pairs, [pos, neg], 320, rng)
                append_batch(all_data, batch)
            np.savez_compressed(
                folder / "augmented.npz",
                x=np.concatenate(all_data[0]).astype(np.float16),
                y=np.concatenate(all_data[1]),
                pairs=np.concatenate(all_data[2]),
            )
            census.append(stats)
    write_report(OUT / "augmentation.json", census)


def fit_augmented(held_scene=None):
    data = [[], [], [], 0]
    for f in sorted((OUT / "train").glob("*/*/mined.npz")):
        if f.parent.parent.name == held_scene:
            continue
        with np.load(f) as b:
            append_batch(data, tuple(b[k] for k in ("wx", "wy", "wp")))
        with np.load(f.parent / "augmented.npz") as b:
            append_batch(data, tuple(b[k] for k in ("x", "y", "pairs")))
    path = OUT / "crossfit" / f"{held_scene}.npz" if held_scene else OUT / "augmented/w.npz"
    train_head(tuple(np.concatenate(x) for x in data[:3]), path, "w", True)
    return path


def audit_training():
    from .hypersim_contrast_diagnosis import auc
    from .hypersim_contrast_eval import logits

    results = {}
    for scene in sorted((OUT / "train").iterdir()):
        path = fit_augmented(scene.name)
        positive = []
        negative = []
        with np.load(path) as net:
            for route in sorted(scene.iterdir()):
                with np.load(route / "parent.npz") as bank, np.load(route / "labels.npz") as labels:
                    ids = bank["ids"]
                    z = bank["z"]
                    gt = labels["truth"].ravel()[ids]
                    reject = (bank["risk"] > previous_params()["risk"]) | (
                        (bank["clear"] < 0) & (bank["risk"] >= previous_params()["bypass"])
                    )
                    good = reject & labels["hidden"].ravel()[ids] & (abs(z / gt - 1) <= 0.1)
                    fg = reject & labels["seen"].ravel()[ids] & (gt - z > np.maximum(0.05, 0.025 * gt))
                    scores = logits(bank["x"].astype(np.float32), net)[:, 1]
                    positive.extend(scores[good].tolist())
                    negative.extend(scores[fg].tolist())
        results[scene.name] = {
            "correct_rejected": len(positive),
            "foreground_rejected": len(negative),
            "risk_auc": auc(np.array(negative), np.array(positive)),
        }
    write_report(OUT / "training-crossfit.json", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mine", "fit", "audit"))
    {"mine": augment, "fit": fit_augmented, "audit": audit_training}[parser.parse_args().stage]()

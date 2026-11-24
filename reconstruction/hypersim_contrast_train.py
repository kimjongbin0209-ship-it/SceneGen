"""Mine neighboring discordant rays inside training scenes and train visibility and wall comparators."""

import argparse

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_alignment_model as nnutil
from .hypersim_contrast_inputs import NAMES, OUT, previous_params

VARIANTS = ("pointwise", "paired")


def boundary_pairs(ids, positive, negative, oldscore, shape, cap, rng):
    """Within a frame, pair nearby different labels of similar previous confidence. Prefer true local contrasts."""
    pairs = []
    # Matching on the old score forces the head to find a signal beyond its predecessor.
    for lo, hi in ((0, 0.35), (0.35, 0.65), (0.65, 0.9), (0.9, 1.001)):
        bucket = (oldscore >= lo) & (oldscore < hi)
        a = np.flatnonzero(positive & bucket)
        b = np.flatnonzero(negative & bucket)
        if not len(a) or not len(b):
            continue
        grid = np.zeros(shape, np.uint8)
        grid.ravel()[ids[b]] = 1
        distance, label = cv2.distanceTransformWithLabels(
            1 - grid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        lut = np.full(int(label.max()) + 1, -1, int)
        lut[label.ravel()[ids[b]]] = b
        a = a[distance.ravel()[ids[a]] <= 48]
        if len(a):
            near = lut[label.ravel()[ids[a]]]
            pairs.append(np.column_stack([a, near]))
    if not pairs:
        return np.empty((0, 2), np.int32)
    pairs = np.concatenate(pairs)
    return pairs[rng.choice(len(pairs), min(len(pairs), cap), replace=False)].astype(np.int32)


def cut_rows(x, y, pairs, masks, cap, rng):
    groups = [pairs.ravel()]
    for mask in masks:
        ids = np.flatnonzero(mask)
        groups.append(rng.choice(ids, min(cap, len(ids)), replace=False))
    selected = np.unique(np.concatenate(groups))
    return x[selected].astype(np.float32), y[selected].astype(np.float32), np.searchsorted(selected, pairs)


def append_batch(store, batch):
    x, y, pairs = batch
    store[2].append(pairs + store[3])
    store[3] += len(x)
    store[0].append(x)
    store[1].append(y)


def make_samples():
    census = []
    for loc in sorted((OUT / "train").glob("*/*/labels.npz")):
        dest = loc.parent
        s = dest.parent.name
        i = int(dest.name)
        rng = nnutil.rng_for(s, i)
        with np.load(loc) as f:
            truth, hidden, seen, vis = (f[k] for k in ("truth", "hidden", "seen", "visibility"))
        shape = truth.shape
        with np.load(dest / "view.npz") as f:
            ids = np.flatnonzero((vis == 1) | (vis == 2))
            x = f["x"].reshape(-1, f["x"].shape[-1])[ids]
            y = vis.ravel()[ids] == 2
            vh = hidden.ravel()[ids]
            oldv = f["previous"].ravel()[ids]
        pairs = boundary_pairs(ids, y & vh, ~y & vh, oldv, shape, 1800, rng)
        # Additional signed pairs at actual occlusion boundaries can have strongly inverted old scores.
        spatial = boundary_pairs(ids, y & vh, ~y & vh, np.zeros(len(y)), shape, 1800, rng)
        reversed_pairs = spatial[oldv[spatial[:, 0]] <= oldv[spatial[:, 1]]]
        pairs = np.unique(np.concatenate([pairs, reversed_pairs]), axis=0)
        vx, vy, vpair = cut_rows(
            x, np.column_stack([y, vh]), pairs, [vh & y, vh & ~y, ~vh & y, ~vh & ~y], 1700, rng
        )
        record = {
            "scene": s,
            "frame": i,
            "visibility_pairs": len(vpair),
            "old_inverted_pairs": int((oldv[pairs[:, 0]] <= oldv[pairs[:, 1]]).sum()),
        }
        wall = [[], [], [], 0]
        by_arm = {}
        for name in NAMES:
            with np.load(dest / f"{name}.npz") as f:
                ids, z, x, risk, clear = (f[k] for k in ("ids", "z", "x", "risk", "clear"))
            gt = truth.ravel()[ids]
            h = hidden.ravel()[ids]
            front = seen.ravel()[ids] & (gt - z > np.maximum(0.05, 0.025 * gt))
            good = h & (abs(z / gt - 1) <= 0.1)
            bad = h & ~good
            valid = h | seen.ravel()[ids]
            rejected = (risk > previous_params()["risk"]) | (
                (clear < 0) & (risk >= previous_params()["bypass"])
            )
            hard = boundary_pairs(ids, good & rejected, front & rejected, risk, shape, 1800, rng)
            natural = boundary_pairs(ids, good, front, risk, shape, 1600, rng)
            pp = np.unique(np.concatenate([hard, natural]), axis=0)
            # Keep almost-colliding negatives even on routes without positive neighbors.
            batch = cut_rows(
                x,
                np.stack([good, front, h], 1),
                pp,
                [good & rejected, front & rejected, good, front, bad, valid & ~front & ~h],
                1300,
                rng,
            )
            append_batch(wall, batch)
            by_arm[name] = {
                "rejected_correct": int((good & rejected).sum()),
                "rejected_foreground": int((front & rejected).sum()),
                "matched_hard_pairs": len(hard),
                "all_pairs": len(pp),
            }
        record["wall"] = by_arm
        census.append(record)
        np.savez_compressed(
            dest / "mined.npz",
            vx=vx.astype(np.float16),
            vy=vy,
            vp=vpair,
            wx=np.concatenate(wall[0]).astype(np.float16),
            wy=np.concatenate(wall[1]),
            wp=np.concatenate(wall[2]),
        )
    write_report(OUT / "mining.json", census)


def read_training(files, head):
    data = [[], [], [], 0]
    for file in files:
        with np.load(file) as f:
            append_batch(data, tuple(f[head + k] for k in ("x", "y", "p")))
    return tuple(np.concatenate(arr) for arr in data[:3])


def train_head(data, path, head, paired):
    import torch
    from torch import nn
    from torch.nn import functional as F

    x, y, pair = data
    x = x.astype(np.float32)
    # Never use the old wall probability itself as a predictor. Matching on it
    # is a training intervention. At deployment use geometry and measured contrasts.
    if head == "w":
        x[:, 53] = 0
    mu = x.mean(0)
    sd = x.std(0).clip(0.04)
    xt = torch.from_numpy(np.clip((x - mu) / sd, -6, 6))
    yt = torch.from_numpy(y.astype(np.float32))
    pairs = torch.from_numpy(pair.astype(np.int64))
    torch.set_num_threads(3)
    torch.manual_seed(8173)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.012)
    for epoch in range(15):
        for rows in torch.randperm(len(xt)).split(768):
            out = model(xt[rows])
            target = yt[rows]
            if head == "v":
                vis, hidden = target.T
                loss = (
                    F.binary_cross_entropy_with_logits(out[:, 0], vis, reduction="none") * (1 + hidden)
                ).mean()
                loss += 0.10 * F.binary_cross_entropy_with_logits(out[:, 1], hidden)
            else:
                good, front, hidden = target.T
                loss = (
                    F.binary_cross_entropy_with_logits(out[:, 0], good, reduction="none") * hidden
                ).sum() / hidden.sum().clamp_min(1)
                loss += F.binary_cross_entropy_with_logits(out[:, 1], front, pos_weight=out.new_tensor(3.0))
            if paired and len(pairs):
                choice = pairs[torch.randint(len(pairs), (256,))]
                a, b = model(xt[choice[:, 0]]), model(xt[choice[:, 1]])
                if head == "v":
                    loss += 0.8 * F.softplus(0.45 + b[:, 0] - a[:, 0]).mean()
                else:
                    loss += (
                        0.9 * F.softplus(0.45 + a[:, 1] - b[:, 1]).mean()
                        + 0.30 * F.softplus(0.3 + b[:, 0] - a[:, 0]).mean()
                    )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    params = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    # Fold the ignored old-risk column into the serialized first layer.
    if head == "w":
        params["0.weight"][:, 53] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=mu, std=sd, **params)


def fit():
    files = sorted((OUT / "train").glob("*/*/mined.npz"))
    if len(files) != 20:
        raise ValueError("Missing training routes")
    for head in ("v", "w"):
        data = read_training(files, head)
        for variant in VARIANTS:
            train_head(data, OUT / variant / f"{head}.npz", head, variant == "paired")
            print(head, variant, len(data[0]), len(data[2]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mine", "fit"))
    if parser.parse_args().stage == "mine":
        make_samples()
    else:
        fit()

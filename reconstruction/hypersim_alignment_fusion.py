"""Learn which depth can be fused after checking the source along alternative depths on the same ray."""

import argparse

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_alignment_model as align
from .hypersim_side_alignment import OUT, triplet
from .keyframe_mask import optical_center


def logratio(a, b):
    return np.log(np.maximum(a, 0.03) / np.maximum(b, 0.03)).clip(-3, 3)


def prepare_maps(t, p, r, aligned, depth_model=None):
    if aligned == "anchor":
        from .hypersim_anchor_alignment import corrections

        (sz, supper), (za, aup), (zd, dup) = corrections(t, depth_model)
    elif aligned:
        (sz, supper), (za, aup), (zd, dup) = align.corrections(t, p, r, depth_model)
    else:
        sz, supper = t["sz"], t["sz"]
        za, aup = t["za"], t["za"]
        zd, dup = t["zd"], t["zd"]
    with np.load(p / "view-0.npz") as f:
        planes = f["layer_z"]

    def appearance(rgb):
        im = rgb.astype(np.float32) / 255
        smooth = cv2.blur(im, (5, 5))
        texture = np.sqrt(np.maximum(cv2.blur(im**2, (7, 7)) - cv2.blur(im, (7, 7)) ** 2, 0)).mean(2)
        return smooth, texture

    return {
        "sz": sz,
        "supper": supper,
        "za": za,
        "aup": aup,
        "zd": zd,
        "dup": dup,
        "planes": planes,
        "aRGB": appearance(t["ca"]),
        "dRGB": appearance(t["cd"]),
        "sourceRGB": appearance(t["src_rgb"]),
        "a_rays": t["a"].rays(),
        "d_rays": t["d"].rays(),
        "distance": cv2.distanceTransform((~t["A"][0].supported).astype(np.uint8), cv2.DIST_L2, 5),
    }


def features(t, m, ids, *, trace=None):
    a, d, s = t["a"], t["d"], t["s"]
    y, x = np.unravel_index(ids, t["za"].shape)
    ra = m["a_rays"][y, x]
    ori = optical_center(a)
    eye = optical_center(d)
    raw = t["za"][y, x]
    za = m["za"][y, x]
    parent = t["parent"][y, x]
    # Independent D prediction and an inverse-depth midpoint with A, without the old plane veto.
    _, px, _, _ = rig.point_lookup(d, ori + ra * np.nan_to_num(za)[:, None])
    u, v = px.T
    sur = eye + m["d_rays"][v, u] * np.nan_to_num(m["zd"][v, u])[:, None]
    _, _, dz, valid = rig.point_lookup(a, sur)
    dz = np.where(valid, dz, np.nan)
    depths = np.column_stack(
        [
            parent,
            raw,
            za,
            za * 0.85,
            za * 1.15,
            za * 1.35,
            za * 1.65,
            za * 2.05,
            dz,
            2 / (1 / np.maximum(0.1, za) + 1 / np.maximum(0.1, dz)),
            m["planes"][y, x],
        ]
    )
    n, k = depths.shape
    z = np.nan_to_num(depths, nan=0).clip(0, 200)
    z1 = z.ravel()
    pts = (ori + ra[:, None, :] * z[..., None]).reshape(-1, 3)
    _, px, projd, inside = rig.point_lookup(d, pts)
    u, v = px.T
    _, pxs, projs, ins = rig.point_lookup(s, pts)
    us, vs = pxs.T
    dmap = m["zd"][v, u]
    smap = m["sz"][vs, us]
    sraw = t["sz"][vs, us]
    xrep = np.repeat(x, k)
    yrep = np.repeat(y, k)
    realD = inside & t["D"][1][v, u] & np.isfinite(dmap)
    realS = ins & np.isfinite(sraw)
    est = eye + m["d_rays"][v, u] * np.nan_to_num(dmap)[:, None]
    back, _, _, back_inside = rig.point_lookup(a, est)
    cycle = np.where(realD & back_inside, np.hypot(back[:, 0] - xrep, back[:, 1] - yrep), 100.0)
    appA = m["aRGB"][0][yrep, xrep]
    appD = m["dRGB"][0][v, u]
    diff = abs(appA - appD).mean(1)
    # Competing old surfaces along the target ray. A wrong foreground depth can
    # project to a different source pixel and pass a single-depth occlusion check.
    alternatives = []
    has = []
    for factor in (0.84, 1.10, 1.22, 1.42):
        _, pq, ax, ok = rig.point_lookup(s, ori + (pts - ori) * factor)
        xx, yy = pq.T
        ref = m["sz"][yy, xx]
        known = ok & np.isfinite(ref)
        alternatives.append(np.where(known, logratio(ax, ref), 3.0))
        has.append(known)
    alt = np.stack(alternatives, 1)
    col = np.tile(np.arange(k), n)
    gap = logratio(projs, smap)
    features = [
        np.log(np.maximum(z1, 0.1)),
        logratio(z1, raw.repeat(k)),
        logratio(z1, za.repeat(k)),
        logratio(za, raw).repeat(k),
        logratio(m["aup"][y, x], za).repeat(k),
        logratio(projd, dmap),
        logratio(projd, t["zd"][v, u]),
        logratio(m["dup"][v, u], dmap),
        cycle.clip(0, 40) / 10,
        diff,
        m["aRGB"][1][yrep, xrep],
        m["dRGB"][1][v, u],
        realD,
        realS,
        gap,
        logratio(projs, sraw),
        logratio(projs, m["supper"][vs, us]),
        np.where(realS, abs(appA - m["sourceRGB"][0][vs, us]).mean(1), 1),
        *alt.T,
        abs(alt[:, 1:]).min(1),
        np.sum(has, axis=0) / 4,
        np.minimum(m["distance"][yrep, xrep] / 50, 3),
        np.minimum(a.width - 1 - xrep, xrep) / a.width,
        np.minimum.reduce([us, s.width - 1 - us, vs, s.height - 1 - vs]) / 100.0,
        np.linalg.norm(eye - ori) / np.maximum(z1, 0.3),
        (col == 0),
        (col >= 10),
        (col == 8) | (col == 9),
        np.isfinite(parent).repeat(k),
        logratio(z1, np.nan_to_num(parent, nan=0.03).repeat(k)),
    ]
    f = (
        np.nan_to_num(np.stack(features, 1), nan=0, posinf=3, neginf=-3)
        .clip(-6, 6)
        .reshape(n, k, len(features))
    )
    source_safe = ~realS | (projs >= sraw + np.maximum(0.05, 0.025 * sraw))
    depth_support = (abs(logratio(projd, dmap)) < 0.42) | (abs(logratio(projd, t["zd"][v, u])) < 0.42)
    valid_depth = (z1 > 0.3) & (z1 < 200)
    consistent = realD & source_safe & (cycle < 32.0) & depth_support
    allowed = valid_depth & ((col == 0) | consistent)
    if trace is not None:
        remaining = valid_depth.copy()
        for name, check in (
            ("side_edit", realD),
            ("source_guard", source_safe),
            ("reciprocal_projection", cycle < 32.0),
            ("side_depth", depth_support),
        ):
            remaining = remaining & ((col == 0) | check)
            trace[name] = remaining.reshape(n, k)
    return f.astype(np.float32), depths.astype(np.float32), allowed.reshape(n, k)


def augment(t, m, truth, seen, hidden, ids, rng):
    # Training-only intervention. A and D see the same perturbed surface, including
    # too-near and correct alternatives. Inference never receives a truth depth.
    from .hypersim_side_alignment import raster

    xs = []
    ys = []
    counts = []
    for lo, hi in ((0.72, 0.95), (0.97, 1.04), (1.08, 1.35)):
        field = cv2.resize(
            rng.uniform(lo, hi, (6, 8)).astype(np.float32), truth.shape[::-1], interpolation=cv2.INTER_LINEAR
        )
        z = truth * field
        ok = np.isfinite(z) & (z > 0.3)
        points = optical_center(t["a"]) + m["a_rays"][ok] * z[ok, None]
        dmap = raster(t["d"], points)
        has = np.isfinite(dmap) & np.isfinite(t["zd"]) & t["D"][1]
        dz = np.where(has, dmap * rng.uniform(0.985, 1.015), t["zd"])
        za = np.where(ok & ~t["A"][0].supported, z, t["za"])
        tt = {**t, "za": za, "zd": dz}
        mm = {**m, "za": za, "zd": dz, "aup": za * 1.18, "dup": dz * 1.18}
        for chunk in np.array_split(ids, max(1, (len(ids) + 599) // 600)):
            f, zz, valid = features(tt, mm, chunk)
            # One geometrically coherent sample per ray; avoid duplicate scales.
            q = zz[:, 2]
            gt = truth.ravel()[chunk]
            h = hidden.ravel()[chunk]
            front = seen.ravel()[chunk] & (gt - q > np.maximum(0.05, 0.025 * gt))
            retain = valid[:, 2] & (f[:, 2, 8] < 0.20) & (abs(f[:, 2, 5]) < 0.04)
            v = np.flatnonzero(retain)
            v = rng.choice(v, min(160, len(v)), replace=False)
            xs.append(f[v, 2].astype(np.float16))
            ys.append(np.stack([abs(q[v] / gt[v] - 1) <= 0.1, front[v], h[v]], 1))
            counts.append([len(v), int(front[v].sum()), int((h[v] & (abs(q[v] / gt[v] - 1) <= 0.1)).sum())])
    return xs, ys, np.sum(counts, axis=0)


def samples(anchored=False):
    for _, sp, s, i, p, r in rig.routes("training"):
        t = triplet(sp, s, i, p, r)
        truth, seen, hidden = old.lookup_truth(sp, s, i)
        rng = align.rng_for(s, i)
        empty = ~t["A"][0].supported
        parent = np.isfinite(t["parent"])
        # Equal visibility sampling, plus previous accepts and actual errors to
        # avoid training a risk estimate dominated by easy, unobserved pixels.
        hard = seen & parent & (truth - t["parent"] > np.maximum(0.05, 0.025 * truth))
        ids = np.unique(
            np.r_[
                align.choose_ids(hidden & empty, 2400, rng),
                align.choose_ids(seen & empty, 2400, rng),
                align.choose_ids(parent & (seen | hidden), 2200, rng),
                align.choose_ids(hard, 1200, rng),
            ]
        )
        for arm in ("raw-aug", "anchor") if anchored else ("raw", "joint"):
            path = r / f"fusion-{arm}.npz"
            if path.exists():
                continue
            prefix = "anchor" if anchored else "depth"
            model_path = OUT / "models" / f"{prefix}-{s}.npz"
            rig.wait_for(model_path, True)
            with np.load(model_path) as weights:
                m = prepare_maps(t, p, r, "anchor" if arm == "anchor" else arm == "joint", weights)
            xx = []
            yy = []
            for chunk in np.array_split(ids, max(1, (len(ids) + 599) // 600)):
                f, z, valid = features(t, m, chunk)
                gt = truth.ravel()[chunk, None]
                correct = abs(z / gt - 1) <= 0.1
                front = seen.ravel()[chunk, None] & (gt - z > np.maximum(0.05, 0.025 * gt))
                h = np.broadcast_to(hidden.ravel()[chunk, None], z.shape)
                # All inherited decisions and a balanced sample of the remaining hypotheses.
                v = valid & ((rng.random(z.shape) < 0.55) | (np.arange(z.shape[1]) == 0) | front)
                xx.append(f[v].astype(np.float16))
                yy.append(np.stack([correct[v], front[v], h[v]], 1))
            counts = np.zeros(3, int)
            if anchored:
                ax, ay, counts = augment(t, m, truth, seen, hidden, ids, rng)
                xx += ax
                yy += ay
            np.savez_compressed(path, x=np.concatenate(xx), y=np.concatenate(yy), augmentation=counts)
        print("fusion samples", s, i, flush=True)


def decision_loss(h, y):
    from torch.nn import functional as F

    good, front, hidden = y.T
    w = hidden * (1 + 0.8 * good)
    return (
        F.binary_cross_entropy_with_logits(h[:, 0], good, reduction="none") * w
    ).sum() / w.sum().clamp_min(1) + F.binary_cross_entropy_with_logits(
        h[:, 1], front, pos_weight=h.new_tensor(7.0)
    )


def fit(anchored=False):
    for arm in ("raw-aug", "anchor") if anchored else ("raw", "joint"):
        xs = []
        ys = []
        for _, _, s, i, _, r in rig.routes("training"):
            with np.load(r / f"fusion-{arm}.npz") as f:
                xs.append(f["x"].astype(np.float32))
                ys.append(f["y"])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        align.fit(x, y, OUT / "models" / f"fusion-{arm}.npz", decision_loss, 3785, epochs=12)
        print(arm, len(x), y.sum(0).tolist(), flush=True)


def choices(t, m, weights):
    mask = ~t["A"][0].supported | np.isfinite(t["parent"])
    shape = mask.shape
    ids = np.flatnonzero(mask)
    estimated = np.full(shape, np.nan, np.float32)
    q = np.full(shape, -np.inf, np.float32)
    risk = np.ones(shape, np.float32)
    inherited = np.zeros(shape, bool)
    for chunk in np.array_split(ids, max(1, (len(ids) + 1023) // 1024)):
        f, z, valid = features(t, m, chunk)
        h = align.forward(f, weights)
        quality, fg = (1 / (1 + np.exp(-h.clip(-20, 20)))).transpose(2, 0, 1)
        # Rank by confidence and the model's estimated risk, then threshold both.
        score = quality - 0.7 * fg
        best = np.where(valid, score, -10).argmax(1)
        row = np.arange(len(chunk))
        ok = valid.any(1)
        dest = chunk[ok]
        idx = best[ok]
        estimated.ravel()[dest] = z[row[ok], idx]
        q.ravel()[dest] = quality[row[ok], idx]
        risk.ravel()[dest] = fg[row[ok], idx]
        inherited.ravel()[dest] = idx == 0
    return estimated, q, risk, inherited


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["samples", "fit"])
    p.add_argument("--anchored", action="store_true")
    args = p.parse_args()
    if args.stage == "samples":
        samples(args.anchored)
    else:
        fit(args.anchored)

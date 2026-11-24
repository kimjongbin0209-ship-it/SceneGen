"""Learn how far observed and triangulated depth anchors transfer into an edit."""

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_alignment_model as learned
from . import hypersim_fusion as bench
from .hypersim_side_alignment import OUT, depth_witness, triplet
from .hypersim_visibility import view
from .keyframe_mask import optical_center


def matches(t):
    shape = t["za"].shape
    outputs = [np.full(shape, np.nan, np.float32) for _ in range(2)]
    sift = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.012)
    k1, x1 = sift.detectAndCompute(cv2.cvtColor(t["ca"], cv2.COLOR_RGB2GRAY), None)
    k2, x2 = sift.detectAndCompute(cv2.cvtColor(t["cd"], cv2.COLOR_RGB2GRAY), None)
    if x1 is None or x2 is None or min(len(x1), len(x2)) < 2:
        return outputs
    bf = cv2.BFMatcher()

    def mutual(x, y):
        return {a.queryIdx: a.trainIdx for a, b in bf.knnMatch(x, y, k=2) if a.distance < 0.72 * b.distance}

    fw, bw = mutual(x1, x2), mutual(x2, x1)
    pairs = [(i, j) for i, j in fw.items() if bw.get(j) == i]
    if not pairs:
        return outputs
    p, q = np.array([[k1[i].pt, k2[j].pt] for i, j in pairs], np.float64).transpose(1, 0, 2)
    a, d = t["a"], t["d"]
    h = cv2.triangulatePoints(a.intrinsic @ a.world_to_camera, d.intrinsic @ d.world_to_camera, p.T, q.T).T
    xyz = h[:, :3] / np.where(abs(h[:, 3:]) > 1e-9, h[:, 3:], np.nan)
    xy, ia, za, ok = rig.point_lookup(a, xyz)
    uv, id_, zd, inside = rig.point_lookup(d, xyz)
    v1 = xyz - optical_center(a)
    v2 = xyz - optical_center(d)
    angle = np.linalg.norm(np.cross(v1, v2), axis=1) / np.maximum(
        1e-7, np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    )
    keep = (
        ok
        & inside
        & (np.linalg.norm(xy - p, axis=1) < 1.0)
        & (np.linalg.norm(uv - q, axis=1) < 1.0)
        & (angle > 0.05)
    )
    for out, ij, z in zip(outputs, [ia, id_], [za, zd], strict=True):
        x, y = ij[keep].T
        out[y, x] = z[keep]
    return outputs


def basis(z, condition, tri):
    f = np.zeros((*z.shape, 6), np.float32)
    f[..., 0] = 1
    good = np.isfinite(z) & (z > 0.3)
    lz = np.log(np.maximum(np.nan_to_num(z), 0.03))
    if condition is None:
        return f
    obs, edit, _ = condition
    for j, (ok, target) in enumerate([(obs.supported & ~edit, obs.depth), (np.isfinite(tri), tri)]):
        ok = ok & good & np.isfinite(target) & (target > 0.3)
        if ok.sum() < (64 if j == 0 else 3):
            continue
        v = np.log(target[ok] / z[ok]).clip(-1.2, 1.2)
        med = np.median(v)
        mad = np.median(abs(v - med))
        if j and mad > 0.30:
            continue
        dist, idx = cv2.distanceTransformWithLabels(
            (~ok).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        lut = np.zeros(idx.max() + 1, np.float32)
        lut[idx[ok]] = v
        near = np.exp(-dist / (45 if j else 55))
        f[..., 1 + 2 * j] = med
        f[..., 2 + 2 * j] = (lut[idx] - med).clip(-0.6, 0.6) * near
        if not j:
            x = lz[ok]
            dev = x - np.median(x)
            slope = (dev * (v - med)).sum() / (np.square(dev).sum() + len(v) * 0.04)
            f[..., 5] = slope.clip(-0.6, 0.6) * (lz - np.median(x)).clip(-0.7, 0.7)
    return f


def arrays(t):
    ta, td = matches(t)
    return [basis(t["sz"], None, None), basis(t["za"], t["A"], ta), basis(t["zd"], t["D"], td)]


def robust_fit(x, y):
    penalty = np.array([0.10, 0.012, 0.012, 0.012, 0.012, 0.012])
    w = np.ones(len(y))
    b = np.zeros(x.shape[1])
    for _ in range(8):
        b = np.linalg.solve((x.T * w) @ x + np.diag(len(y) * penalty), (x.T * w) @ y)
        w = np.minimum(1.0, 0.13 / np.maximum(0.001, abs(y - x @ b)))
    b[0] = np.clip(b[0], -0.10, 0.10)
    return b


def train():
    examples = {}
    scores = {}
    for _, sp, s, i, p, r in rig.routes("training"):
        t = triplet(sp, s, i, p, r)
        inputs = arrays(t)
        rng = learned.rng_for(s, i)
        with np.load(bench.FRAMES / s / f"{i:04}.npz") as f:
            _, _, source = view(f, 0)
        target, _, hidden = old.lookup_truth(sp, s, i)
        other = depth_witness(s, t["d"])
        for j, (z, truth, x, priority) in enumerate(
            zip(
                [t["sz"], t["za"], t["zd"]],
                [source, target, other],
                inputs,
                [np.zeros_like(hidden), hidden, t["D"][1]],
                strict=True,
            )
        ):
            ok = np.isfinite(z) & np.isfinite(truth) & (z > 0.3) & (truth > 0.3)
            ids = np.unique(
                np.r_[learned.choose_ids(ok, 2600, rng), learned.choose_ids(ok & priority, 2600, rng)]
            )
            b = x.reshape(-1, 6)[ids]
            yy = np.log(truth.ravel()[ids] / z.ravel()[ids])
            examples.setdefault((s, j), []).append((b, yy))
    scenes = sorted({s for s, j in examples})
    for held in [*scenes, None]:
        weights = []
        upper = []
        for j in range(3):
            batches = [b for (s, k), vals in examples.items() if k == j and s != held for b in vals]
            x, y = map(np.concatenate, zip(*batches, strict=True))
            w = robust_fit(x, y)
            weights.append(w)
            upper.append(np.quantile(y - x @ w, 0.90))
            if held:
                b, c = map(np.concatenate, zip(*examples[held, j], strict=True))
                scores[held, j] = [len(c), float(abs(c).sum()), float(abs(c - b @ w).sum())]
        np.savez(OUT / "models" / f"anchor-{held or 'all'}.npz", weights=weights, upper=upper)
    from pose_validation.__main__ import write_report

    write_report(
        OUT / "anchor-oof.json",
        {s: {k: scores[s, j] for j, k in enumerate(("source", "A", "D"))} for s in scenes},
    )


def corrections(t, weights):
    result = []
    for j, (z, x) in enumerate(zip((t["sz"], t["za"], t["zd"]), arrays(t), strict=True)):
        offset = (x @ weights["weights"][j]).clip(-0.85, 0.85)
        result.append((z * np.exp(offset), z * np.exp(offset + max(0, weights["upper"][j]))))
    return result


if __name__ == "__main__":
    train()

"""Measure counterfactual wall displacement by compositing each proposed splat individually."""

import numpy as np

from .gaussian_cpu import fragments, render
from .geometry import pixels_at

NAMES = (
    "support_fraction",
    "foreground_fraction",
    "coplanar_fraction",
    "empty_fraction",
    "peak_front_alpha",
    "peak_front_gap",
    "mean_front_gap",
    "mean_color_disagreement",
    "single_wall",
    "peak_radius",
    "visible_fraction",
    "pair_depth_residual",
    "pair_color_residual",
    "pair_observations",
)
TOL = 0.025


class WallEvidence:
    def __init__(self, cloud):
        self.cloud = cloud
        self.sums = np.zeros((len(cloud), 9), np.float64)
        self.peak = np.zeros((len(cloud), 3))
        self.single = np.zeros(len(cloud), bool)
        self.gt_wall = np.zeros(len(cloud), bool)
        self.gt_observed = np.zeros(len(cloud), bool)
        self.intersects_front = np.zeros(len(cloud), bool)
        self.intersects_margin = np.zeros(len(cloud), bool)
        self.views = 0

    def measure(self, base, cam, *, truth=None, measure=True, baseline=None):
        candidate = self.cloud
        if baseline is None:
            old = fragments(base, cam)
            obs = render(base, cam, samples=old)
        else:
            old, obs = baseline
        if measure:
            self.views += 1
        px, ids, z, alpha = fragments(candidate, cam)
        if not len(px):
            return obs
        if measure:
            n = len(candidate)
            seen = np.unique(ids)
            self.sums[seen, 8] += 1
            self.sums[:, 0] += np.bincount(ids, minlength=n)
        hit = obs.supported.ravel()[px]
        if not hit.any():
            return obs
        px, ids, z, a = px[hit], ids[hit], z[hit], alpha[hit].astype(float)
        oldz = obs.depth.ravel()[px]
        tol = np.maximum(0.05, TOL * oldz)
        rawgap = (oldz - z) / tol
        gap = np.clip(rawgap, 0, 20) / 20
        if measure:
            fg = rawgap > 1
            for col, val in [
                (1, None),
                (2, fg),
                (3, abs(rawgap) <= 1),
                (4, gap),
                (5, np.mean(abs(obs.rgb.reshape(-1, 3)[px] / 255 - candidate.rgb[ids]), axis=1)),
            ]:
                self.sums[:, col] += np.bincount(ids, weights=val, minlength=n)
            self.intersects_front[ids[fg]] = True
            self.intersects_margin[ids[z <= oldz + tol]] = True
            np.maximum.at(self.peak[:, 0], ids, a * fg)
            np.maximum.at(self.peak[:, 1], ids, gap)
            count = np.bincount(ids, minlength=n)
            self.peak[:, 2] = np.maximum(self.peak[:, 2], np.log1p(count) / 12)
        # Evaluate two possible depth outputs of the CPU renderer: its opacity median,
        # or its weighted mean when total opacity is below one half.
        old_px, old_id, old_z, old_a = old
        use = np.zeros(cam.width * cam.height, bool)
        use[px] = True
        use = use[old_px]
        op, oi, oz, oa = old_px[use], old_id[use], old_z[use], old_a[use].astype(float)
        order = np.lexsort((oi, oz, op))
        op, oz, oa = op[order], oz[order], oa[order]
        keys = op.astype(np.float64) * 256 + oz
        logt = np.r_[0.0, np.cumsum(np.log1p(-oa))]
        starts = np.empty(cam.width * cam.height, np.int64)
        heads = np.r_[0, np.flatnonzero(np.diff(op)) + 1]
        starts[op[heads]] = heads
        w = oa * np.exp(logt[:-1] - logt[starts[op]])
        summed = np.r_[0.0, np.cumsum(w * oz)]

        def prefix(d):
            loc = np.searchsorted(keys, px.astype(float) * 256 + d, side="left")
            t = np.exp(logt[loc] - logt[starts[px]])
            return 1 - t, summed[loc] - summed[starts[px]]

        old_alpha = obs.alpha.ravel()[px]
        new_alpha = old_alpha + a * (1 - old_alpha)
        near, near_m = prefix(z)
        # Only evaluated on the mean branch, where oldz is the old weighted mean.
        new_mean = (near_m + (1 - near) * a * z + (1 - a) * (old_alpha * oldz - near_m)) / np.maximum(
            new_alpha, 1e-12
        )

        def crosses(threshold):
            before, _ = prefix(threshold)
            cdf = before + np.where(z < threshold, a * (1 - before), 0.0)
            return np.where(new_alpha >= 0.5, cdf >= 0.5, new_mean < threshold)

        if measure:
            self.single[ids[crosses(oldz - tol)]] = True
        if truth is not None:
            gt = truth.ravel()[px]
            limit = gt - np.maximum(0.05, TOL * gt)
            valid = np.isfinite(gt) & (gt > 0.3) & (oldz >= limit)
            self.gt_observed[ids[valid]] = True
            self.gt_wall[ids[valid & crosses(np.where(valid, limit, 0))]] = True
        return obs

    def features(self, pair):
        s = self.sums
        hits = np.maximum(s[:, 1], 1)
        all_px = np.maximum(s[:, 0], 1)
        return np.column_stack(
            [
                s[:, 1] / all_px,
                s[:, 2] / hits,
                s[:, 3] / hits,
                (s[:, 0] - s[:, 1]) / all_px,
                self.peak[:, 0],
                self.peak[:, 1],
                s[:, 4] / hits,
                s[:, 5] / hits,
                self.single,
                self.peak[:, 2],
                s[:, 8] / max(1, self.views),
                pair,
            ]
        ).astype(np.float32)


def pair_evidence(cloud, views):
    errors = np.zeros((len(cloud), 3))
    for cam, depth, rgb in views:
        uv, z = cam.project(cloud.means)
        xy, inside = pixels_at(uv, cam)
        x, y = xy.T
        observed = depth[y, x]
        valid = inside & (z > 0.3) & np.isfinite(observed) & (observed > 0.3)
        errors[valid, 0] += np.minimum(1, abs(np.log(z[valid] / observed[valid])))
        errors[valid, 1] += np.mean(abs(cloud.rgb[valid] - rgb[y[valid], x[valid]] / 255), axis=1)
        errors[valid, 2] += 1
    errors[:, :2] /= np.maximum(1, errors[:, 2:])
    errors[:, 2] /= len(views)
    return errors

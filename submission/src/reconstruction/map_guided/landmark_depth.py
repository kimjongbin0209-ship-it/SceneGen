"""Register a verified ride's DA3 surfaces to the coarse map volume."""

import numpy as np

from .layout import FAR, NEAR, camera_center, volume_bounds
from ..geometry import depth_fit_masks


def volume_interval(camera, landmark, window):
    origin = camera_center(camera)
    rays = camera.rays()[window]
    start, end, missed = volume_bounds(origin, rays, landmark.lower, landmark.upper)
    start, end = start.clip(NEAR, FAR), end.clip(NEAR, FAR)
    return start, end, ~missed & (end - start >= .35)


def fit_landmark_depth(depth, confidence, ground, camera, landmarks, verification, *, comparison_depth=None):
    aligned = np.zeros(depth.shape, np.float32)
    support = np.zeros(depth.shape, bool)
    reports = {}
    for landmark in landmarks:
        check = verification["landmarks"].get(landmark.id, {})
        if check.get("status") != "passed" or not check.get("required"):
            continue
        h, w = depth.shape
        left, top, right, bottom = np.asarray(check["detected_box"]) * [w, h, w, h]
        window = np.s_[max(0, int(top)):min(h, int(np.ceil(bottom))),
                       max(0, int(left)):min(w, int(np.ceil(right)))]
        near, far, intersects = volume_interval(camera, landmark, window)
        raw = depth[window]
        eligible = intersects & (ground[window] < .50) & (confidence[window] >= .35)
        middle = np.where(intersects, (near + far) / 2, 0.)
        fit, heldout = depth_fit_masks(raw, middle, eligible)
        result = {"fit_rays": int(fit.sum()), "heldout_rays": int(heldout.sum()), "status": "insufficient_volume_rays"}
        reports[landmark.id] = result
        if fit.sum() < 100 or heldout.sum() < 30:
            continue
        if comparison_depth is not None:
            existing = comparison_depth[window]
            in_volume = (near <= existing) & (existing <= far)
            fraction = float(in_volume[heldout].mean())
            result["global_heldout_in_volume"] = fraction
            if fraction >= .65:
                result["status"] = "global_depth_supported"
                continue
        # Fit one scale to a range of possible depths. Keep metric DA3 when the ranges allow it.
        scales = np.exp(np.linspace(np.log(.3), np.log(4.), 192))
        scales = np.sort(np.append(scales, 1.))
        distances = scales[:, None] * raw[fit]
        within = ((near[fit] <= distances) & (distances <= far[fit])).mean(axis=1)
        permitted = within >= within.max() - .02
        best = int(np.argmin(np.where(permitted, abs(np.log(scales)), np.inf)))
        scale = float(scales[best])
        estimate = raw * scale
        inside = (near <= estimate) & (estimate <= far)
        fraction = float(inside[heldout].mean())
        add = eligible & inside
        tiles = int(np.unique(np.argwhere(heldout & inside) // 48, axis=0).shape[0])
        result.update(scale=scale, fit_fraction=float(within[best]), heldout_in_volume=fraction,
                      heldout_tiles=tiles, supported_pixels=int(add.sum()))
        if within[best] < .65 or fraction < .65 or tiles < 3:
            result["status"] = "volume_alignment_rejected"
            continue
        target, selected = aligned[window], support[window]
        front = add & (~selected | (estimate < target))
        target[front] = estimate[front]
        selected |= add
        result["status"] = "aligned"
    report = {"reference": "verified_landmark_volume", "landmarks": reports,
              "status": "aligned" if support.any() else "volume_alignment_rejected"}
    return (aligned if support.any() else None), support, report

"""Pick one of several inpainting samples by how well its depth agrees with the locked geometry.

Each candidate is run through a monocular depth model (DA3 in this repo) and calibrated to the
known depth on preserved pixels, exactly as the world pipeline does before lifting.  The sample
whose calibrated depth disagrees least with the known depth on those pixels is kept: content
that implies a wrong surface distorts the whole depth map, which shows up on the locked part.

In a world the known depth would be the rendered 3DGS depth.  Dev result (docs/inpainting):
selecting against the *ground-truth* target depth on preserved pixels lowered seam/generated
depth error by 0.5-0.7 pp, but selecting against the inference-time analogue (the reference depth
reprojected into the target) gave no gain over a single seed.  Not recommended until a better
selection signal is found.
"""

import numpy as np

from .geometry import fit_depth, interior


def agreement(raw_depth, known_depth, keep, band_px=None):
    """Relative MAE between calibrated ``raw_depth`` and ``known_depth`` on stable kept pixels.

    With ``band_px`` the error is measured only on kept pixels within that distance of the
    unknown region (the calibration still uses every kept pixel).
    """
    import cv2

    calibrated, _ = fit_depth(raw_depth, known_depth, keep)
    mask = keep & interior(known_depth) & np.isfinite(calibrated) & (calibrated > .03)
    if band_px:
        distance = cv2.distanceTransform(keep.astype(np.uint8), cv2.DIST_L2, 5)
        mask &= distance <= band_px
    if not mask.any():
        raise ValueError("No kept pixels with valid depth to compare.")
    return float(np.mean(np.abs(calibrated[mask] - known_depth[mask]) / known_depth[mask]))


def select(raw_depths, known_depth, keep):
    """Return ``(index, scores)``; a candidate whose depth cannot be calibrated scores ``inf``."""
    scores = []
    for raw in raw_depths:
        try:
            scores.append(agreement(raw, known_depth, keep))
        except ValueError:
            scores.append(float("inf"))
    if not np.isfinite(scores).any():
        raise ValueError("No candidate depth could be calibrated to the known depth.")
    return int(np.argmin(scores)), scores

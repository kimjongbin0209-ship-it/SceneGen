"""Locate and sample visible seams in the comparison worlds."""

import numpy as np
from scipy.ndimage import median_filter


def side_strips(inner, outer, pad):
    """Find the gap between nested source footprints on either side."""
    height, width = inner.shape
    y = np.arange(height)
    xx = np.arange(width)[None, :]
    good = (y >= .14*height) & (y <= .88*height)
    shared = np.any(inner, axis=1) & np.any(outer, axis=1)
    strips = []
    for side in (-1, 1):
        ix = np.argmax(inner[:, ::-side], axis=1)
        ox = np.argmax(outer[:, ::-side], axis=1)
        if side == 1:
            ix, ox = width-1-ix, width-1-ox
        distance = (ox-ix) * side
        stable_y = shared & good & (distance >= 13) & (distance <= .22*width)
        stable_y &= (ix > 26) & (ix < width-27)
        if stable_y.sum() < .30*height:
            continue
        ix = np.interp(y, y[stable_y], ix[stable_y])
        ox = np.interp(y, y[stable_y], ox[stable_y])
        ix = median_filter(ix, size=13)
        ox = median_filter(ox, size=13)
        l, r = np.minimum(ix, ox), np.maximum(ix, ox)
        coverage = ((xx >= (l-pad)[:, None]) & (xx <= (r+pad)[:, None])
                    & ((y >= 5) & (y < height-5))[:, None])
        strips.append((coverage, l, r))
    return tuple(strips)


def strip_pairs(view, strips):
    """Sample fixed jumps at both source edges across compatible depth."""
    h, w = view.alpha.shape
    y = np.arange(h)
    pairs = []
    rgb = view.rgb.astype("f4")
    for _, left, right in strips:
        for boundary in (left, right):
            x = np.rint(boundary).astype("i4")
            a, b = (x-5).clip(0, w-1), (x+5).clip(0, w-1)
            za, zb = view.depth[y, a], view.depth[y, b]
            same = abs(za-zb) <= np.maximum(.23, .085*np.minimum(za, zb))
            jump = abs(rgb[y, a]-rgb[y, b]).mean(axis=1)
            good = (view.supported[y, a] & view.supported[y, b] & same
                    & (jump >= 8) & (y >= .08*h) & (y <= .91*h))
            pairs.append((y[good]*w+a[good], y[good]*w+b[good]))
    return tuple(np.concatenate(parts) for parts in zip(*pairs, strict=True)) if pairs else None

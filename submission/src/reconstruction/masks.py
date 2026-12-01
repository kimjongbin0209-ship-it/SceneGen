"""Masks, boundary distances, and reflected image context."""

import cv2
import numpy as np


def smoothstep(values):
    t = np.clip(values, 0., 1.)
    return t * t * (3. - 2. * t)


def largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    if count <= 1:
        return mask
    return labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def expand(mask, radius):
    return cv2.dilate(mask.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (2 * radius + 1, 2 * radius + 1))).astype(bool)


def shrink(mask, radius):
    return ~expand(~mask, radius)


def seed_mask(image, permitted, certain):
    if int(certain.sum()) < 18 or not (permitted & ~certain).any():
        return certain
    mask = np.where(permitted, cv2.GC_PR_FGD, cv2.GC_BGD).astype("u1")
    mask[certain] = cv2.GC_FGD
    bg, fg = (np.zeros((1, 65), "f8") for _ in range(2))
    cv2.grabCut(image, mask, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    return largest((mask % 2 == 1) & permitted)


def rect_mask(shape, coordinates):
    x, y, w, h = coordinates
    mask = np.zeros(shape, bool)
    mask[y:y+h, x:x+w] = True
    return mask


def nearest(mask):
    distance, labels = cv2.distanceTransformWithLabels(
        (~mask).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    positions = np.zeros(labels.max() + 1, dtype=np.int32)
    positions[labels[mask]] = np.flatnonzero(mask)
    return distance, positions[labels]


def outline(front):
    supported = cv2.morphologyEx((front.alpha >= .5).astype("u1"), cv2.MORPH_CLOSE,
                                np.ones((5, 5), "u1"))
    contours, _ = cv2.findContours(supported, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(supported)
    cv2.drawContours(core, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    edge = cv2.morphologyEx(core, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1"))
    return core.astype(bool), edge.astype(bool)


HOLE_ALPHA = 0.35


def hole_mask(alpha):
    mask = (alpha < HOLE_ALPHA).astype(np.uint8)
    # Keep coherent disocclusions while excluding isolated low-opacity splat samples.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    large = stats[:, cv2.CC_STAT_AREA] >= max(32, alpha.size // 2500)
    large[0] = False
    return large[labels] & (alpha < 0.65)


def reflect_boundary(image, reliable, edit):
    distance, labels = cv2.distanceTransformWithLabels(
        (~reliable).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    yy, xx = np.indices(edit.shape, dtype="f4")
    coords = np.zeros((labels.max() + 1, 2), "f4")
    coords[labels[reliable]] = np.column_stack((xx[reliable], yy[reliable]))
    nearest = coords[labels]
    offset = nearest - np.stack((xx, yy), axis=-1)
    uv = nearest + offset * np.minimum(1., 72. / np.maximum(distance, 1.))[..., None]
    reflected = cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    use_reflection = cv2.remap(reliable.astype("f4"), uv, None, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REPLICATE) > 0
    nx, ny = nearest.astype(int).transpose(2, 0, 1)
    extended = np.where(use_reflection[..., None], reflected, image[ny, nx])
    return np.where(edit[..., None], extended, image), distance

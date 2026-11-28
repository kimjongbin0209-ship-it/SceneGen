"""The RGB-D and map channels shared by training and generation."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .layout import CLASSES, FAR, NEAR, MapView, camera_center
from ..geometry import interior, nearest_observations


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    visibility: np.ndarray
    confidence: np.ndarray
    alpha: np.ndarray

    @property
    def known(self):
        return self.visibility & (self.confidence >= 0.42)

    @classmethod
    def empty(cls, shape):
        depth = np.zeros(shape, np.float32)
        return cls(np.zeros((*shape, 3), np.float32), depth, np.zeros(shape, bool), depth.copy(), depth.copy())


@dataclass(frozen=True)
class Condition:
    observation: Observation
    layout: MapView
    sky_rgba: np.ndarray | None = None
    edit_mask: np.ndarray | None = None

    def arrays(self):
        obs, layout = self.observation, self.layout
        data = {"rgb": obs.rgb, "depth": obs.depth, "visibility": obs.visibility, "confidence": obs.confidence,
                "semantic": layout.semantic, "coarse_depth": layout.depth, "coarse_validity": layout.valid}
        if self.sky_rgba is not None:
            data["sky_rgba"] = self.sky_rgba
        if self.edit_mask is not None:
            data["edit_mask"] = self.edit_mask
        return data

    @classmethod
    def from_arrays(cls, arrays, grounding=()):
        depth = np.asarray(arrays["depth"], dtype=np.float32)
        rgb = np.asarray(arrays["rgb"], dtype=np.float32)
        confidence = np.asarray(arrays["confidence"], dtype=np.float32)
        visibility = np.asarray(arrays["visibility"], dtype=bool)
        coarse = np.asarray(arrays["coarse_depth"], dtype=np.float32)
        valid = np.asarray(arrays["coarse_validity"], dtype=bool)
        semantic = np.asarray(arrays["semantic"])
        if (depth.ndim != 2 or rgb.shape != (*depth.shape, 3)
                or any(value.shape != depth.shape for value in (confidence, visibility, coarse, valid, semantic))):
            raise ValueError("Incompatible RGB-D and map condition shapes.")
        if (not np.issubdtype(semantic.dtype, np.integer) or semantic.min() < 0 or semantic.max() >= len(CLASSES)
                or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1
                or not np.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1):
            raise ValueError("Expected RGB and confidence in [0, 1] and integer semantic IDs.")
        if not np.all(np.isfinite(depth[visibility]) & (depth[visibility] > 0)) or not np.all(
            np.isfinite(coarse[valid]) & (coarse[valid] > 0)
        ):
            raise ValueError("Visible rays need finite, positive axial depth.")
        obs = Observation(rgb, depth, visibility, confidence, visibility.astype(np.float32))
        sky = np.asarray(arrays["sky_rgba"]) if "sky_rgba" in arrays else None
        if sky is not None and (sky.shape != (*depth.shape, 4) or sky.dtype != np.uint8):
            raise ValueError("Directional sky needs a matching RGBA image.")
        edit = np.asarray(arrays["edit_mask"], dtype=bool) if "edit_mask" in arrays else None
        if edit is not None and edit.shape != depth.shape:
            raise ValueError("The edit mask needs the image dimensions.")
        return cls(obs, MapView(semantic.astype(np.uint8), coarse, valid, tuple(grounding)), sky, edit)

    def channels(self):
        """Eight scalar/image channels and one ID plane for the learned 8-channel embedding."""
        obs, layout = self.observation, self.layout

        def depth_feature(depth, valid):
            return np.log1p(np.where(valid, depth, 0).clip(0, FAR)) / np.log1p(FAR)

        visible = obs.visibility
        physical = np.stack((depth_feature(obs.depth, visible), visible, np.where(visible, obs.confidence, 0),
                             depth_feature(layout.depth, layout.valid), layout.valid), axis=-1)
        dense = np.concatenate((np.where(visible[..., None], obs.rgb, 0), physical), axis=-1)
        return np.moveaxis(dense.astype(np.float32), -1, 0), np.where(layout.valid, layout.semantic, 0)


def coherent_known(mask, latent_stride=8):
    """Keep only interior latent cells with almost complete RGB-D observations."""
    height, width = mask.shape
    cells = cv2.resize(mask.astype(np.float32), (width // latent_stride, height // latent_stride),
                       interpolation=cv2.INTER_AREA) >= .90
    cells = cv2.erode(cells.astype(np.uint8), np.ones((3, 3), np.uint8))
    return mask & cv2.resize(cells, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def reproject(rgb, depth, source, target, confidence=None):
    """Warp observed RGB-D into a new camera using an occlusion-aware point z-buffer."""
    from types import SimpleNamespace

    valid = interior(depth) & (depth < FAR) & (depth > NEAR)
    if not valid.any():
        return Observation.empty((target.height, target.width))
    locations = camera_center(source) + source.rays()[valid] * depth[valid, None]
    index, z = nearest_observations(SimpleNamespace(means=locations), target, 1.5)
    visible = index >= 0
    color = np.where(visible[..., None], rgb[valid][index.clip(0)] / 255, 0).astype(np.float32)
    support = np.ones(len(locations), np.float32) if confidence is None else confidence[valid]
    q = np.where(visible, support[index.clip(0)] * np.where(interior(z), 1, 0.45), 0).astype(np.float32)
    return Observation(color, z, visible, q, visible.astype(np.float32))


def corrupt_history(observation, rng):
    """Approximate accumulated pose/depth failures while retaining a clean validation set."""
    visible = observation.visibility.copy()
    depth = observation.depth * np.float32(rng.uniform(0.9, 1.1))
    confidence = observation.confidence.copy()
    edge = visible & ~interior(observation.depth)
    if rng.random() < 0.5:
        boundary = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        noisy = visible & boundary & (rng.random(visible.shape) < 0.45)
        depth[noisy] *= rng.uniform(0.85, 1.18, size=int(noisy.sum()))
        confidence[noisy] *= 0.3
    if rng.random() < 0.5:
        h, w = visible.shape
        y, x = rng.integers(h), rng.integers(w)
        visible[max(0, y - h // 12):y + h // 12, max(0, x - w // 12):x + w // 12] = False
    return replace(observation, depth=depth, visibility=visible, confidence=confidence)

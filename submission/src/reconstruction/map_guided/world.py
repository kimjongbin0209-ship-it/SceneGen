"""Calibrate new depth and append only supported surfaces to the Gaussian world."""

from dataclasses import dataclass, replace
import json
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .conditions import Observation
from .ground import MAP_GROUND, fit_ground_depth
from .landmark_depth import fit_landmark_depth
from .layout import FAR, NEAR, camera_from_record, camera_record
from ..completion_geometry import GATE, deltas, depth_tolerance
from ..geometry import Cloud, depth_fit_masks, initialize, nearest_observations, pixels_at, solve_depth_fit
from ..harbor_disocclusion import project_sky
from ..metrics import ALPHA


STRIDE = 3


@dataclass(frozen=True)
class Keyframe:
    camera: object
    observation: Observation


@dataclass(frozen=True)
class DirectionalSky:
    camera: object
    rgb: np.ndarray
    mask: np.ndarray

    def project(self, camera):
        return project_sky(camera, [(self.camera, self.rgb, self.mask)])

    def extend(self, camera, rgb, mask):
        projected = project_sky(self.camera, [(camera, rgb, mask)])
        new = (projected[..., 3] > 0) & ~self.mask
        return replace(self, rgb=np.where(new[..., None], projected[..., :3], self.rgb), mask=self.mask | new)


@dataclass(frozen=True)
class World:
    cloud: Cloud | None = None
    confidence: np.ndarray | None = None
    history: tuple = ()
    sky: DirectionalSky | None = None

    def render(self, camera, renderer):
        if self.cloud is None:
            return Observation.empty((camera.height, camera.width))
        rgba_depth, alpha, _ = renderer.rasterize(self.cloud, camera)
        depth = rgba_depth[..., 3]
        rgb = (rgba_depth[..., :3] / np.maximum(alpha[..., None], 1e-6)).clip(0, 1)
        index, points = nearest_observations(self.cloud, camera, STRIDE * 1.25)
        visible = (alpha >= ALPHA) & np.isfinite(depth) & (depth > NEAR)
        agreement = np.exp(-np.abs(depth - points) / depth_tolerance(depth))
        support = self.confidence[index.clip(0)] * np.minimum(alpha / 0.65, 1) * agreement
        confidence = np.where(visible & (index >= 0), support, 0).astype(np.float32)
        return Observation(rgb, depth, visible, confidence, alpha)

    def display_rgb(self, camera, observation):
        if self.sky is None:
            return observation.rgb
        rgba = self.sky.project(camera)
        weight = ((rgba[..., 3] > 0) * (1 - observation.alpha.clip(0, 1)))[..., None]
        return observation.rgb * (1 - weight) + rgba[..., :3] * (weight / 255)

    def save(self, path, *, map_sha256):
        if self.cloud is None:
            raise ValueError("An empty world cannot be saved.")
        metadata = {"schema": 1, "map_sha256": map_sha256,
                    "history": [camera_record(key.camera) for key in self.history]}
        arrays = {"confidence": self.confidence, **vars(self.cloud)}
        if self.sky is not None:
            metadata["sky_camera"] = camera_record(self.sky.camera)
            arrays.update(sky_rgb=self.sky.rgb, sky_mask=self.sky.mask)
        arrays["metadata"] = json.dumps(metadata)
        for i, key in enumerate(self.history):
            arrays.update({f"key_{i}_{field}": array for field, array in vars(key.observation).items()})
        with NamedTemporaryFile(dir=path.parent, prefix=".world-", suffix=".npz", delete=False) as stream:
            temporary = path.parent / stream.name
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, map_sha256):
        with np.load(path, allow_pickle=False) as arrays:
            metadata = json.loads(arrays["metadata"].item())
            if metadata["schema"] != 1 or metadata["map_sha256"] != map_sha256:
                raise ValueError("The saved world has a different map or state format.")
            cloud = Cloud(**{name: arrays[name] for name in Cloud.__dataclass_fields__})
            history = []
            for i, record in enumerate(metadata["history"]):
                obs = Observation(**{field: arrays[f"key_{i}_{field}"] for field in Observation.__dataclass_fields__})
                history.append(Keyframe(camera_from_record(record), obs))
            sky = None
            if "sky_camera" in metadata:
                sky = DirectionalSky(camera_from_record(metadata["sky_camera"]), arrays["sky_rgb"], arrays["sky_mask"])
            return cls(cloud, arrays["confidence"], tuple(history), sky)


def confidence_from_depth(depth, aux):
    good = np.isfinite(depth) & (depth > NEAR) & (depth < FAR)
    q = np.ones(depth.shape, np.float32)
    if "conf" in aux:
        raw = np.where(np.isfinite(aux["conf"]), np.maximum(aux["conf"], 0), 0)
        scale = max(1.0, float(np.quantile(raw[good], .90))) if good.any() else 1.0
        q = (raw / scale).clip(0, 1).astype(np.float32)
    if "sky" in aux:
        good &= ~(aux["sky"] > 0.5)
    return np.where(good, q, 0)


def align_depth(depth, confidence, obs, layout, *, initial, preserve=None):
    if initial:
        reference = layout.depth
        eligible = layout.valid & (confidence >= 0.4)
        weights = confidence
    else:
        reference = obs.depth
        eligible = (obs.known if preserve is None else preserve) & (confidence >= 0.25)
        weights = confidence * obs.confidence
    fit, holdout = depth_fit_masks(depth, reference, eligible)
    trace = {"reference": "map" if initial else "overlap", "fit_rays": int(fit.sum()),
             "heldout_rays": int(holdout.sum())}
    if fit.sum() < 24 or holdout.sum() < 6:
        if initial:
            return depth, trace | {"status": "da3_metric_gauge", "scale": 1.0, "shift": 0.0}
        return None, trace | {"status": "insufficient_overlap"}
    x, y = depth[fit].astype(np.float64), reference[fit].astype(np.float64)
    scale = float(np.median(y / x))
    quantiles = np.quantile(np.stack((x, y)), [.1, .5, .9], axis=1)
    narrow = (quantiles[2, 1] - quantiles[0, 1]) < max(.15, .12 * quantiles[1, 1])
    trace |= {"source_depth_quantiles_m": quantiles[:, 0].tolist(), "reference_depth_quantiles_m": quantiles[:, 1].tolist()}
    if preserve is not None and not narrow and quantiles[2, 0] - quantiles[0, 0] < .06 * quantiles[1, 0]:
        return None, trace | {"status": "degenerate_overlap"}
    scale, shift = solve_depth_fit(x, y, weights[fit], scale, scale_only=initial or narrow)
    aligned = (depth * scale + shift).astype(np.float32)
    prediction = aligned[holdout]
    truth = reference[holdout]
    error = np.where((prediction > NEAR) & (prediction < FAR), np.abs(prediction - truth) / truth, np.inf)
    median = float(np.median(error))
    trace |= {"scale": scale, "shift": shift, "heldout_absrel": median if np.isfinite(median) else None}
    # An affine slope depends on the spread of the raw predictions. Validate the
    # aligned depths in world units on the held-out rays.
    valid_scale = 0.15 <= scale <= 6.0 if initial else np.isfinite(scale) and scale > 0
    if not (valid_scale and median <= (0.35 if initial else 0.12)):
        if initial:
            return depth, trace | {"status": "da3_metric_gauge", "scale": 1.0, "shift": 0.0}
        return None, trace | {"status": "overlap_alignment_rejected"}
    if not initial:
        low, high = np.quantile(x, [0.025, 0.975])
        margin = 0.5 * (high - low)
        trace["overlap_depth_interval"] = [float(low - margin), float(high + margin)]
    return aligned, trace | {"status": "aligned"}


def map_check_allows_fusion(check, *, ground_only=False):
    if check is None or check["status"] == "passed":
        return True
    if not ground_only:
        return False
    if check["status"] == "not_applicable":
        return True
    return bool(check["failures"]) and all(check["landmarks"][name]["status"] == "missing" for name in check["failures"])


def fuse(world, renderer, camera, rgb, depth, confidence, obs, layout, *, persistent=True, guard_margin_px=0,
         map_verification=None, ground=None, preserve=None, landmarks=(), ground_only=False, update_mask=None):
    """Keep old observations fixed and test the proposed addition from earlier cameras."""
    if not map_check_allows_fusion(map_verification, ground_only=ground_only):
        return world, None, {"status": "map_held", "added": 0, "map_verification": map_verification}
    if ground_only and ground is None:
        raise ValueError("A ground-only view needs independent ground evidence.")
    initial = world.cloud is None
    supported = None
    refined = None
    if ground is None or (not ground_only and not layout.valid.any()):
        aligned, calibration = align_depth(depth, confidence, obs, layout, initial=initial, preserve=preserve)
    else:
        aligned, calibration = (None, None) if initial or ground_only else align_depth(
            depth, confidence, obs, layout, initial=False, preserve=preserve,
        )
        if aligned is None:
            overlap = calibration
            aligned, calibration = fit_ground_depth(depth, confidence, layout, ground)
            calibration["overlap"] = overlap
            if aligned is None and landmarks and map_verification is not None and not ground_only:
                plane = calibration
                aligned, supported, calibration = fit_landmark_depth(
                    depth, confidence, ground, camera, landmarks, map_verification,
                )
                calibration["ground"] = plane
        if aligned is not None and supported is None and landmarks and map_verification is not None and not ground_only:
            local_depth, local_support, details = fit_landmark_depth(
                depth, confidence, ground, camera, landmarks, map_verification, comparison_depth=aligned,
            )
            if local_depth is not None:
                aligned = np.where(local_support, local_depth, aligned)
                refined = local_support
                calibration["landmark_refinement"] = details
    report = {"calibration": calibration, "added": 0}
    if map_verification is not None:
        report["map_verification"] = map_verification
    if aligned is None:
        return world, None, report | {"status": "depth_held"}

    # The proxy is coarse. Give observed surfaces priority and use broad depth bounds at map rays.
    tolerance = np.maximum(1.5, .40 * layout.depth)
    if calibration["reference"] == "observed_ground":
        tolerance = np.where(ground >= .50, np.maximum(.5, .18 * layout.depth), tolerance)
    agrees = supported if supported is not None else (~layout.valid | (np.abs(aligned - layout.depth) <= tolerance))
    if refined is not None:
        agrees |= refined
    if ground_only:
        agrees &= layout.valid & np.isin(layout.semantic, MAP_GROUND) & (ground >= .55)
        report["ground_only"] = True
    new = ~obs.known & agrees & (confidence >= .30)
    if update_mask is not None:
        new &= update_mask
    usable = new & np.isfinite(aligned) & (aligned > NEAR) & (aligned < FAR)
    report["held_proxy_rays"] = int((~obs.known & ~agrees & (confidence >= .30)).sum())
    if not initial and "overlap_depth_interval" in calibration:
        low, high = calibration["overlap_depth_interval"]
        outside = (depth < low) | (depth > high)
        close_to_proxy = layout.valid & (np.abs(aligned - layout.depth) <= np.maximum(.5, .15 * layout.depth))
        hold = outside & ~close_to_proxy
        if refined is not None:
            hold &= ~refined
        report["held_extrapolated_rays"] = int((usable & hold).sum())
        usable &= ~hold
    if not usable[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE].any():
        return world, aligned, report | {"status": "no_supported_new_surface"}

    selected = usable
    source_depth = aligned
    source_conf = confidence
    if not persistent:
        # Use only this RGB-D frame as the next input in the no-accumulation ablation.
        selected = usable | obs.known
        source_depth = np.where(obs.known, obs.depth, aligned)
        source_conf = np.where(obs.known, obs.confidence, confidence)
    layer = initialize(camera, rgb, np.where(selected, source_depth, 0), STRIDE, 0, max_depth_m=FAR)
    index = len(world.history) if persistent else 0
    layer = replace(layer, sources=np.full(len(layer), index, dtype=np.uint32))
    quality = source_conf[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE][selected[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE]]

    blocked = np.zeros(len(layer), bool)
    if persistent:
        for key in world.history:
            uv, z = key.camera.project(layer.means)
            xy, inside = pixels_at(uv, key.camera)
            x, y = xy.T
            protected = key.observation.known
            reference = key.observation.depth
            if guard_margin_px:
                # Protect neighboring rays that a new Gaussian's footprint can cover.
                size = 2 * guard_margin_px + 1
                reference = cv2.dilate(np.where(protected, reference, 0), np.ones((size, size), np.uint8))
                protected = reference > 0
                limit = np.array([key.camera.width - 1, key.camera.height - 1])
                inside = (np.isfinite(uv).all(axis=1) & (uv >= -guard_margin_px).all(axis=1)
                          & (uv <= limit + guard_margin_px).all(axis=1))
                x, y = np.rint(np.clip(np.where(inside[:, None], uv, 0), 0, limit)).astype(int).T
            old = reference[y, x]
            overlaps = inside & protected[y, x] & (z > NEAR)
            if ground is not None and guard_margin_px:
                # A rear splat can change a partially opaque protected pixel through compositing.
                blocked |= overlaps
            else:
                blocked |= overlaps & (z < old - depth_tolerance(old))
    layer, quality = layer.take(~blocked), quality[~blocked]
    report["occluding_centers_held"] = int(blocked.sum())
    if not len(layer):
        return world, aligned, report | {"status": "prior_visibility_held"}

    if initial or not persistent:
        proposal = World(layer, quality, sky=world.sky)
    else:
        proposal = replace(world, cloud=world.cloud.append(layer), confidence=np.concatenate((world.confidence, quality)))
    guard = []
    for key in proposal.history:
        view = proposal.render(key.camera, renderer)
        row = deltas(key.observation, view, key.observation.known)
        guard.append(row)
        if ((row["mean_rgb_drift"] or 0) > GATE["rgb_drift"]
                or (row["mean_depth_drift_m"] or 0) > GATE["depth_drift_m"]
                or row["new_occlusion_fraction"] > GATE["new_occlusion_fraction"]):
            return world, aligned, report | {"status": "prior_render_held", "revisit_guard": guard}

    reference = proposal.render(camera, renderer)
    updated = replace(proposal, history=proposal.history + (Keyframe(camera, reference),))
    return updated, aligned, report | {"status": "accepted", "revisit_guard": guard, "added": len(layer)}

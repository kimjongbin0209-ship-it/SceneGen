"""Choose SDXL edit pixels from the accepted cameras and their observed depths."""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Camera, interior, pixels_at
from .keyframe_depth import calibrated_history
from .surface_projection import raster_surface

MAX_HISTORY = 3
NEAR = 0.03


@dataclass(frozen=True)
class Keyframe:
    name: str
    camera: Camera
    depth: np.ndarray
    rgb: np.ndarray
    rgb_valid: np.ndarray | None = None


def optical_center(camera):
    rotation = camera.world_to_camera[:, :3]
    return -rotation.T @ camera.world_to_camera[:, 3]


def same_center(left, right):
    return np.linalg.norm(optical_center(left) - optical_center(right)) <= 1e-7


def lookup(key, world):
    uv, z = key.camera.project(world.reshape(-1, 3))
    xy, inside = pixels_at(uv, key.camera)
    x, y = xy.reshape(*world.shape[:2], 2).transpose(2, 0, 1)
    axial = z.reshape(world.shape[:2])
    return x, y, axial, inside.reshape(axial.shape) & (axial > NEAR)


def possible_frustum(origin, rays, camera):
    """Clip each positive target ray against all five source-frustum half-spaces."""
    rot, t = camera.world_to_camera[:, :3], camera.world_to_camera[:, 3]
    offset = camera.intrinsic @ (rot @ origin + t)
    step = rays @ rot.T @ camera.intrinsic.T
    w, h = camera.width - 0.5, camera.height - 0.5
    lower = np.full(rays.shape[:2], NEAR)
    upper = np.full_like(lower, np.inf)
    possible = np.ones_like(lower, dtype=bool)
    for normal, bias in (
        ([0, 0, 1], -NEAR),
        ([1, 0, 0.5], 0),
        ([-1, 0, w], 0),
        ([0, 1, 0.5], 0),
        ([0, -1, h], 0),
    ):
        base, slope = offset @ normal + bias, step @ normal
        crossing = np.divide(
            -base, slope, out=np.zeros_like(slope), where=np.abs(slope) > 1e-12
        )
        lower = np.where(slope > 1e-12, np.maximum(lower, crossing), lower)
        upper = np.where(slope < -1e-12, np.minimum(upper, crossing), upper)
        possible &= (np.abs(slope) > 1e-12) | (base >= -1e-10)
    return possible & (upper >= lower)


def legacy_edit(target, render, baseline, history, *, trace=None):
    """Return edit mask, historical RGB for recovered holes, and provenance."""
    keys = history[-MAX_HISTORY:]
    if not keys:
        raise ValueError("At least one accepted keyframe is required")
    origin, rays = optical_center(target), target.rays()
    front_valid = np.isfinite(render.depth) & (render.depth > NEAR)
    front = origin + rays * np.where(front_valid, render.depth, 0)[..., None]
    possible = np.zeros_like(baseline)
    hit = np.zeros_like(baseline)
    disproved = np.ones_like(baseline)
    nearest = np.full(baseline.shape, np.inf)
    color = render.rgb.copy()
    # Prefer the exact directional RGB observation when multiple cameras cover a ray.
    rotated = np.zeros_like(baseline)
    for key in keys:
        if same_center(key.camera, target):
            x, y, _, inside = lookup(key, origin + rays)
            seen = inside if key.rgb_valid is None else inside & key.rgb_valid[y, x]
            color[seen] = key.rgb[y[seen], x[seen]]
            rotated |= seen
            possible |= inside
            hit |= seen
            disproved &= ~inside
            continue

        possible |= possible_frustum(origin, rays, key.camera)
        x, y, projected, inside = lookup(key, front)
        source_z = key.depth[y, x]
        confident = interior(key.depth)[y, x]
        disproved &= ~inside | (
            confident & (projected > source_z + np.maximum(0.04, 0.055 * source_z))
        )

        _, z = raster_surface(key.depth, None, key.camera, target)
        visible = np.isfinite(z)
        hit |= visible
        x, y, _, inside = lookup(
            key, origin + rays * np.where(visible, z, 0)[..., None]
        )
        closer = visible & inside & (z < nearest) & ~rotated
        color[closer] = key.rgb[y[closer], x[closer]]
        nearest[closer] = z[closer]
    # Inside a continuous projected surface we can recover a source color even
    # when alpha splats leave a gap. At occlusion edges retain the old decision.
    protected = rotated | interior(nearest)
    edit = (baseline & ~protected) | ~possible | (front_valid & ~hit & disproved)
    if trace is not None:
        trace.update(
            front_valid=front_valid,
            hit=hit,
            disproved=disproved,
            possible=possible,
            protected=protected,
            nearest=nearest,
        )
    recovered = ~edit & ~render.supported & protected
    rgb = render.rgb.copy()
    rgb[recovered] = color[recovered]
    # Exact same-center observation avoids filtering the historical view through splats.
    rgb[rotated] = color[rotated]
    return (
        edit,
        rgb,
        recovered,
        {
            "mode": "rotation"
            if same_center(keys[-1].camera, target)
            else "translation",
            "keyframes": [key.name for key in keys],
            "added_edit_pixels": int((edit & ~baseline).sum()),
            "removed_edit_pixels": int((~edit & baseline).sum()),
            "recovered_rgb_pixels": int(recovered.sum()),
        },
    )


def translation_evidence(target, render, keys, *, calibrate, max_stretch):
    """Reproject calibrated front surfaces and test a local background depth at gaps."""
    keys, track_counts = (
        calibrated_history(keys) if calibrate else (keys, [0] * len(keys))
    )
    origin, rays = optical_center(target), target.rays()
    nearest = np.full(render.depth.shape, np.inf, np.float32)
    rgb = render.rgb.copy()
    possible = np.zeros_like(render.supported)
    for key in keys:
        possible |= possible_frustum(origin, rays, key.camera)
        _, z = raster_surface(
            key.depth, None, key.camera, target, max_stretch=max_stretch
        )
        surface = z.astype(np.float32)
        hit = np.isfinite(surface)
        x, y, _, inside = lookup(
            key, origin + rays * np.where(hit, surface, 0)[..., None]
        )
        take = inside & hit & (surface < nearest)
        rgb[take] = key.rgb[y[take], x[take]]
        nearest[take] = surface[take]
    hit = np.isfinite(nearest)
    stable = interior(nearest)
    dist = cv2.distanceTransform(
        (~hit).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    # Depth of a nearby background surface is a hypothesis, never an observed sample.
    # Dilation takes the far side of the observed depth neighborhood.
    depths = np.where(hit, nearest, 0.0)
    background = cv2.dilate(
        depths, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    valid_front = np.isfinite(render.depth) & (render.depth > NEAR)
    far_neighbor = background
    background = np.maximum(background, np.where(valid_front, render.depth, 0.0))
    world = origin + rays * background[..., None]
    occluded = np.zeros_like(hit)
    unexplained = np.ones_like(hit)
    direct_world = origin + rays * np.where(valid_front, render.depth, 0.0)[..., None]
    direct_new = np.ones_like(hit)
    for key in keys:
        x, y, projected, inside = lookup(key, world)
        src = key.depth[y, x]
        source_interior = interior(key.depth)
        reliable = source_interior[y, x]
        behind = inside & reliable & (projected > src + np.maximum(0.04, 0.055 * src))
        occluded |= behind
        unexplained &= ~inside | behind
        x, y, direct_z, inside = lookup(key, direct_world)
        src = key.depth[y, x]
        direct_new &= ~inside | (
            source_interior[y, x] & (direct_z > src + np.maximum(0.04, 0.055 * src))
        )
    # A continuous render plane can supply the depth directly when it reaches
    # the measured far-side layer. This also handles supported splat tails.
    direct = (
        ~hit
        & direct_new
        & valid_front
        & interior(render.depth)
        & (far_neighbor > NEAR)
        & (
            np.abs(render.depth - far_neighbor)
            <= np.maximum(0.04, 0.015 * far_neighbor)
        )
    )
    front = np.where(valid_front, render.depth, 0.0).astype(np.float32)
    kernel = np.ones((7, 7), np.uint8)
    flat = cv2.dilate(front, kernel) - cv2.erode(front, kernel) < 0.005 * front
    return {
        "stable": stable,
        "distance": dist,
        "rgb": rgb,
        "possible": possible,
        "direct": direct & flat,
        "behind": occluded & unexplained & (background > NEAR),
        "track_counts": track_counts,
    }


def keyframe_edit(
    target, render, baseline, history, *, calibrate=True, max_stretch=2.0
):
    """Keep directional revisits exact; use calibrated depth for translated views."""
    keys = history[-MAX_HISTORY:]
    if not keys or any(same_center(k.camera, target) for k in keys):
        return legacy_edit(target, render, baseline, keys)
    ev = translation_evidence(
        target, render, keys, calibrate=calibrate, max_stretch=max_stretch
    )
    # Require a gap wider than splat/triangle sampling noise and weak alpha for
    # a background-depth hypothesis. A verified continuous plane is independent.
    revealed = (ev["distance"] >= 5) & ev["behind"] & (render.alpha < 0.50)
    edit = (baseline & ~ev["stable"]) | ~ev["possible"] | ev["direct"] | revealed
    recovered = ~edit & ~render.supported & ev["stable"]
    rgb = render.rgb.copy()
    rgb[recovered] = ev["rgb"][recovered]
    return (
        edit,
        rgb,
        recovered,
        {
            "mode": "translation",
            "depth_policy": "calibrated_disocclusion",
            "keyframes": [k.name for k in keys],
            "triangulated_tracks": ev["track_counts"],
            "added_edit_pixels": int((edit & ~baseline).sum()),
            "removed_edit_pixels": int((~edit & baseline).sum()),
            "recovered_rgb_pixels": int(recovered.sum()),
        },
    )

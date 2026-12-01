"""Calibrate depth and interpolate boundary corrections for the independent comparison."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial import cKDTree

from .geometry import Camera, interior, optical_center, pixels_at
from .masks import nearest, smoothstep
from .rendering import Projection, stable


UPSTREAM = (
    "https://github.com/luciddreamer-cvlab/LucidDreamer/blob/"
    "4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484"
)


@dataclass(frozen=True)
class View:
    camera: Camera
    reference: Projection
    reliable: np.ndarray
    edit: np.ndarray
    rgb: np.ndarray
    raw: np.ndarray


def lift_mask(camera, depth, mask):
    return optical_center(camera) + camera.rays()[mask] * depth[mask, None]


def rays_at(camera, xy):
    homog = np.column_stack((xy, np.ones(len(xy))))
    return homog @ np.linalg.inv(camera.intrinsic).T @ camera.world_to_camera[:, :3]


def at(image, xy):
    return ndimage.map_coordinates(image, (xy[:, 1], xy[:, 0]), order=1, mode="nearest")


def fit_affines(raw, z, rays, centers, *, joint):
    """Fit two camera-z affine maps to the same 3D points with Huber weights."""
    system = np.zeros((len(z), 2, 4), "f8")
    system[:, 0, :2] = np.column_stack((raw[:, 0], np.ones(len(raw))))
    system[:, 1, 2:] = np.column_stack((raw[:, 1], np.ones(len(raw))))
    design = (system / z[..., None]).reshape(-1, 4)
    targets = np.ones(len(design))
    if joint:
        left = rays[:, 0, :, None] * system[:, 0, None, :]
        right = rays[:, 1, :, None] * system[:, 1, None, :]
        normalize = 1.5 / np.mean(z, axis=1)
        design = np.vstack((design, ((left - right) * normalize[:, None, None]).reshape(-1, 4)))
        targets = np.r_[targets, (normalize[:, None] * (centers[1] - centers[0])).ravel()]
    weights = np.ones_like(targets)
    for _ in range(7):
        fit = lsq_linear(design * weights[:, None], targets * weights,
                         bounds=([.18, -25., .18, -25.], [5., 55., 5., 55.])).x
        error = np.abs(design @ fit - targets)
        weights = np.sqrt(np.minimum(1., .045 / np.maximum(error, 1e-8)))
    return fit.reshape(2, 2)


def lucid_ray_residual(camera, uv, estimates, observed, query, depth_guide):
    """Camera-ray projection and linear/nearest interpolation from LucidDreamer.

    Adapted from Chung et al., LucidDreamer, luciddreamer.py lines 451–484
    at the revision linked in UPSTREAM (CC BY-NC-SA 4.0). Uses paired
    background anchors, camera-z depths, and a bounded local correction.
    """
    origin = optical_center(camera)
    draft = rays_at(camera, uv) * estimates[:, None]
    reference = observed - origin
    # Project each reference point onto the ray of its generated pixel.
    coefficient = np.sum(reference * draft, axis=1) / np.sum(draft * draft, axis=1)
    local = ((coefficient - 1)[:, None] * draft) @ camera.world_to_camera[2, :3]
    local = np.clip(local, -.36 * estimates, .36 * estimates)
    w, h = camera.width - 1, camera.height - 1
    locations = np.vstack((uv, [[0, 0], [0, h], [w, 0], [w, h]]))
    displacements = np.r_[local, np.zeros(4)]
    yy, xx = np.nonzero(query)
    target = np.column_stack((xx, yy))
    linear = griddata(locations, displacements, target, method="linear")
    missing = ~np.isfinite(linear)
    if missing.any():
        linear[missing] = griddata(locations, displacements, target[missing], method="nearest")
    # At a true depth discontinuity, supplement the original interpolation
    # with nearby landmarks from the same surface. Using depth only for the
    # distance lets the corrections remain relative to the generated rays.
    ref_z = observed @ camera.world_to_camera[2, :3] + camera.world_to_camera[2, 3]
    depth_scale = 82.
    landmarks = np.column_stack((uv, depth_scale * np.log(ref_z)))
    surface_target = np.column_stack((target, depth_scale * np.log(np.maximum(depth_guide[query], .15))))
    distance, keys = cKDTree(landmarks).query(surface_target, k=5, workers=4)
    weights = 1 / (distance**2 + 4)
    average = np.sum(local[keys] * weights, axis=1) / np.sum(weights, axis=1)
    trust = .72 * smoothstep(1 - distance[:, 0] / 42)
    correction = np.zeros(query.shape, "f4")
    correction[query] = linear * (1 - trust) + average * trust
    return correction


def measure_alignment(predicted, z, rays, centers):
    recon = centers[None, :, :] + rays * predicted[..., None]
    gap = np.linalg.norm(recon[:, 0] - recon[:, 1], axis=1)
    relative = np.abs(predicted / z - 1)
    return {
        "median_world_gap_m": float(np.median(gap)), "p90_world_gap_m": float(np.quantile(gap, .9)),
        "median_absrel": np.median(relative, axis=0).tolist(),
    }


def fit_depth(raw, target, consistent):
    """Scale/offset calibration with fixed, disjoint fit, selection and audit image tiles."""
    yy, xx = np.indices(raw.shape)
    tiles = ((xx // 12) + 2 * (yy // 12)) % 5
    ok = consistent & interior(raw) & interior(target) & (raw > 0.1) & (target > 0.1)
    train = ok & (tiles >= 2) & (xx % 2 == 0) & (yy % 2 == 0)
    select = ok & (tiles == 1)
    test = ok & (tiles == 0)
    coeff = np.array([1.0, 0.0])
    info = {
        "train": int(train.sum()),
        "selection": int(select.sum()),
        "audit": int(test.sum()),
        "method": "input_gauge",
    }
    if train.sum() >= 96 and select.sum() >= 48:
        x, y = raw[train].astype(float), target[train].astype(float)
        s = float(np.clip(np.median(y / x), 0.05, 20))
        variants = {"input_gauge": coeff, "scale": np.array([s, 0.0])}
        if np.ptp(np.percentile(x, [10, 90])) > 0.15 * np.median(x):
            bmax = 0.35 * np.median(y)
            sol = least_squares(
                lambda ab: (ab[0] * x + ab[1] - y) / y,
                [s, 0.0],
                bounds=([0.05, -bmax], [20, bmax]),
                loss="soft_l1",
                f_scale=0.035,
            )
            if (sol.x[0] * np.nanpercentile(raw, 1) + sol.x[1]) > 0.15:
                variants["scale_shift"] = sol.x

        def error(ab, mask):
            return float(
                np.median(np.abs((ab[0] * raw[mask] + ab[1]) / target[mask] - 1))
            )

        choice = min(variants, key=lambda k: error(variants[k], select))
        coeff = variants[choice]
        info["method"] = choice
        if test.any():
            info["audit_absrel"] = {k: error(ab, test) for k, ab in variants.items()}
            info["selected_audit"] = info["audit_absrel"][choice]
    z = (coeff[0] * raw + coeff[1]).astype("f4")
    z[(z <= 0.15) | (z >= 160)] = np.nan
    return z, {**info, "scale": float(coeff[0]), "shift_m": float(coeff[1])}


def pixels_features(mask, depth):
    y, x = np.nonzero(mask)
    return np.column_stack((x, y, 72. * np.log(depth[mask])))


def neighbors(known, target, z_known, z_target, values, radius):
    """Smooth same-surface evidence in image space with relative depth as a range term."""
    tree = cKDTree(pixels_features(known, z_known))
    feats = pixels_features(target, z_target)
    values = values[known]
    result = np.empty((len(feats), *values.shape[1:]), dtype=np.float32)
    confidence = np.empty(len(feats), dtype=np.float32)
    for start in range(0, len(feats), 8192):
        sl = slice(start, start + 8192)
        q = feats[sl]
        d, i = tree.query(q, k=list(range(1, min(12, len(values)) + 1)), workers=4)
        disparity = (q[:, None, 2] - tree.data[i, 2]) / 10.
        w = np.exp(-.5 * disparity ** 2) / (d ** 2 + 9.)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        result[sl] = np.einsum("ij,ij...->i...", w, values[i])
        confidence[sl] = np.maximum(0., 1. - (d[:, 0] / radius) ** 2) ** 2
    return result, confidence


def ray_depth(raw, front, seam_distance, *, max_global_error=.18):
    """Calibrate depth, then interpolate same-ray boundary residuals as in LucidDreamer."""
    reliable = (front.alpha >= .82) & interior(front.depth) & interior(raw)
    near = reliable & (seam_distance <= 112)
    calibrated, fit = fit_depth(raw, front.depth, near)
    if fit.get("selected_audit", 1.) > max_global_error:
        calibrated, fit = fit_depth(raw, front.depth, reliable)
    if fit.get("selected_audit", 1.) > max_global_error:
        raise ValueError(f"Insufficient depth matches: {fit}")

    y, x = np.indices(raw.shape)
    tiles = ((x // 12) + 2 * (y // 12)) % 5
    near &= np.isfinite(calibrated)
    train = near & (tiles >= 2) & (x % 2 == 0) & (y % 2 == 0)
    audit = near & (tiles == 0) & (seam_distance <= 64)
    if min(train.sum(), audit.sum()) < 96:
        raise ValueError("Too few separated boundary depth matches.")
    query = np.isfinite(calibrated) & (seam_distance <= 176)
    delta = np.clip(front.depth - calibrated, -.38 * calibrated, .38 * calibrated)
    correction, trust = neighbors(train, query, calibrated, calibrated, delta, radius=116.)
    aligned = calibrated.copy()
    aligned[query] += correction * trust
    error = {
        name: float(np.median(np.abs(depth[audit] / front.depth[audit] - 1)))
        for name, depth in (("raw", raw), ("global", calibrated), ("ray", aligned))
    }
    ray_p90 = float(np.quantile(np.abs(aligned[audit] / front.depth[audit] - 1), .9))
    return aligned, {"fit": fit, "boundary_matches": int(train.sum()),
                     "heldout_pixels": int(audit.sum()), "heldout_median_absrel": error,
                     "heldout_ray_p90_absrel": ray_p90}


def landmarks(world, camera, reference, raw, mask):
    """Match actual, visible saved Gaussian centers to the new monocular image."""
    old_points = np.concatenate([part.means for part in world])
    uv, z = camera.project(old_points)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    rendered_z = reference.depth[y, x]
    known = stable(reference) & interior(raw) & ~mask
    visible = (inside & (z > .18) & known[y, x]
               & (np.abs(z-rendered_z) <= np.maximum(.10, .032*rendered_z)))
    dist, _ = nearest(mask)
    take = np.flatnonzero(visible & (dist[y, x] <= 142))
    # The depth-buffer surface owns each correspondence when several splats
    # project to the same pixel.
    packed = y[take] * camera.width + x[take]
    order = np.lexsort((np.abs(z[take] - rendered_z[take]), packed))
    _, unique = np.unique(packed[order], return_index=True)
    take = take[order[unique]]
    x, y = xy[take].T
    tile = (x // 19 + 2*(y // 19)) % 5
    uv = uv[take]
    raw_z = at(raw, uv)
    draft = rays_at(camera, uv) * raw_z[:, None]
    actual = old_points[take] - optical_center(camera)
    return uv, z[take], draft, actual, dist[y, x], tile


def single_scale(draft, observed, z):
    """Minimize the paired world-space distance using one camera-depth scale."""
    products = np.sum(draft*observed, axis=1)
    lengths = np.sum(draft*draft, axis=1)
    base = 1 / np.maximum(z, 1.)**2
    weights = base.copy()
    for _ in range(7):
        scale = float(np.clip(np.sum(weights*products) / np.sum(weights*lengths), .20, 4.))
        error = np.linalg.norm(draft*scale-observed, axis=1) / np.maximum(z, .4)
        weights = base * np.minimum(1., .075 / np.maximum(error, 1e-8))
    return scale


def ray_interpolation(camera, uv, draft, old, query):
    """Adapted from LucidDreamer lines 451–484 under CC BY-NC-SA 4.0.

    Project each old boundary point onto the generated camera ray, then
    interpolate the residual in the mask. Pin the four image corners to zero.
    """
    factor = np.sum(old*draft, axis=1) / np.sum(draft*draft, axis=1)
    axis = camera.world_to_camera[2, :3]
    residual = ((factor-1)[:, None] * draft) @ axis
    limit = .52 * (draft @ axis)
    clipped = np.clip(residual, -limit, limit)
    w, h = camera.width-1, camera.height-1
    coordinates = np.vstack((uv, [[0, 0], [w, 0], [0, h], [w, h]]))
    values = np.r_[clipped, np.zeros(4)]
    z = griddata(coordinates, values, query, method="linear")
    missing = ~np.isfinite(z)
    if missing.any():
        z[missing] = griddata(coordinates, values, query[missing], method="nearest")
    return z


def align(world, camera, old, raw, mask):
    uv, z, draft, actual, distance, tile = landmarks(world, camera, old, raw, mask)
    training = (tile >= 2) & (np.arange(len(z)) % 3 == 0)
    boundary = (distance <= 12) & (np.arange(len(z)) % 2 == 0)
    validation = (tile == 0) & boundary
    btrain = (tile != 0) & boundary
    if min(training.sum(), btrain.sum(), validation.sum()) < 35:
        raise ValueError("Too few visible cloud correspondences at the seam.")
    gain = single_scale(draft[training], actual[training], z[training])
    scaled = draft * gain
    # Report interpolated boundary error on a separate spatial set.
    test = ray_interpolation(camera, uv[btrain], scaled[btrain], actual[btrain], uv[validation])
    before_test = scaled[validation] @ camera.world_to_camera[2, :3]
    target = z[validation]
    depth = (raw * gain).astype("f4")
    ys, xs = np.nonzero(mask)
    correction = ray_interpolation(camera, uv[boundary], scaled[boundary], actual[boundary],
                                  np.column_stack((xs, ys)))
    depth[mask] = np.clip(depth[mask]+correction, .34, 112.)
    return depth, {
        "source": UPSTREAM, "scale": gain, "world_matches": len(uv), "fit_points": int(training.sum()),
        "boundary_points": int(boundary.sum()), "heldout_boundary_points": int(validation.sum()),
        "heldout_scale_absrel": float(np.median(np.abs(before_test/target-1))),
        "heldout_ray_absrel": float(np.median(np.abs((before_test+test)/target-1))),
        "median_abs_mask_correction_m": float(np.median(np.abs(correction))),
    }

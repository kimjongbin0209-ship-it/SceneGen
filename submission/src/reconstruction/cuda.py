"""CUDA depth inference, Gaussian rendering, and fixed-camera affine fitting."""

from contextlib import contextmanager
from importlib.metadata import version
from threading import Event, Lock, Thread
from time import perf_counter
import gc
import subprocess

import cv2
import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from .geometry import correspondences, nearest_observations, pixels_at


MODEL_ID = "depth-anything/DA3METRIC-LARGE"
ALIGN_SCALE = 0.15
ALIGN_TRANSLATION_M = 0.18


class MemoryBudget:
    def __init__(self, requested_bytes, *, reserve_bytes=512 * 2**20):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Experiment 2 needs exactly one visible CUDA device.")
        torch.cuda.set_device(0)
        torch.cuda.init()
        free, total = torch.cuda.mem_get_info(0)
        self.total = total
        self.cap = min(total, requested_bytes)
        self.start_used = total - free
        # Reserve room for the context and non-PyTorch allocations.
        allowance = self.cap - self.start_used - reserve_bytes
        if allowance <= 0:
            raise RuntimeError("The visible device has insufficient memory within the requested budget.")
        torch.cuda.set_per_process_memory_fraction(allowance / total, 0)
        self.allowance = allowance
        self.peak = self.start_used
        self.stages = {}
        self.active = None
        self.stop = Event()
        self.lock = Lock()
        self.error = None
        self.sample_count = 0
        self.thread = Thread(target=self.monitor, daemon=True)
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, check=True, text=True, timeout=3,
            )
            self.nvidia_smi = output.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            self.nvidia_smi = None

    def sample(self):
        free, total = torch.cuda.mem_get_info(0)
        used = total - free
        with self.lock:
            self.sample_count += 1
            self.peak = max(self.peak, used)
            if self.active is not None:
                current = self.stages[self.active]
                current["sampled_device_peak_bytes"] = max(used, current["sampled_device_peak_bytes"])

    def monitor(self):
        try:
            while not self.stop.wait(0.075):
                self.sample()
        except RuntimeError as error:
            self.error = str(error)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=3)

    @contextmanager
    def measure(self, label):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with self.lock:
            self.active = label
            self.stages[label] = {"sampled_device_peak_bytes": 0}
        begin = perf_counter()
        self.sample()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            self.sample()
            with self.lock:
                self.stages[label].update(
                    allocated_peak_bytes=int(torch.cuda.max_memory_allocated()),
                    reserved_peak_bytes=int(torch.cuda.max_memory_reserved()),
                    seconds=perf_counter() - begin,
                )
                self.active = None
        if self.error is not None:
            raise RuntimeError(f"Memory measurement failed: {self.error}")
        if self.peak > self.cap:
            raise RuntimeError(f"Measured GPU use exceeded the budget ({self.peak} > {self.cap} bytes).")

    def report(self):
        return {
            "gpu": torch.cuda.get_device_name(0), "visible_devices": torch.cuda.device_count(),
            "nvidia_smi_start": self.nvidia_smi, "device_total_bytes": self.total,
            "budget_bytes": self.cap, "allocator_limit_bytes": self.allowance,
            "device_used_at_start_bytes": self.start_used, "device_used_peak_bytes": self.peak,
            "sample_count": self.sample_count, "sample_interval_s": 0.075,
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "stages": self.stages, "measurement_error": self.error,
        }


def estimate_all(views, model_path, output, memory):
    from depth_anything_3.api import DepthAnything3

    with memory.measure("da3_model"):
        model = DepthAnything3.from_pretrained(model_path).eval().to("cuda")
    try:
        for view in views:
            with memory.measure(f"da3_{view.id}"), torch.inference_mode():
                prediction = model.inference(image=[view.read_rgb()], process_res=504,
                                             process_res_method="upper_bound_resize", infer_gs=False)
                canonical = np.asarray(prediction.depth[0], dtype=np.float32)
                if canonical.shape != (378, 504):
                    raise ValueError(f"Unexpected DA3 processing grid {canonical.shape} for the fixed input.")
                focal = view.camera.resized(canonical.shape[1], canonical.shape[0]).focal
                metric = canonical * (focal / 300.0)
                valid = np.isfinite(metric) & (metric > 0)
                size = view.camera.width, view.camera.height
                metric = cv2.resize(np.where(valid, metric, 0), size, interpolation=cv2.INTER_LINEAR)
                weight = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
                metric[weight < 0.999] = np.nan
                np.save(output / f"{view.id}.npy", metric, allow_pickle=False)
                del prediction
            print(f"DA3 {view.id}", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return {"checkpoint": model_path, "architecture": MODEL_ID, "processing_grid_px": [504, 378],
            "focal_conversion": "f_proc / 300 applied once"}


def to_gpu(value):
    return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device="cuda")


class Renderer:
    def __init__(self, far_plane=30.0):
        from gsplat import rasterization
        self.rasterization = rasterization
        self.version = version("gsplat")
        self.far_plane = far_plane

    def camera(self, camera):
        extrinsic = np.eye(4)
        extrinsic[:3] = camera.world_to_camera
        return to_gpu(extrinsic)[None], to_gpu(camera.intrinsic)[None], camera.width, camera.height

    def raster(self, means, covars, opacity, rgb, view):
        return self.rasterization(means, None, None, opacity, rgb, *view, covars=covars,
                                  packed=True, render_mode="RGB+ED", near_plane=0.03, far_plane=self.far_plane)

    def active_cloud(self, cloud, camera):
        xy, z = camera.project(cloud.means)
        radius_m = 3 * np.sqrt(np.trace(cloud.covars, axis1=1, axis2=2))
        offset = np.abs(xy - camera.intrinsic[:2, 2]).max(axis=1)
        border = radius_m * (camera.focal + offset) / np.maximum(z - radius_m, 0.03) + 3
        mask = ((z > 0.03) & (xy[:, 0] >= -border) & (xy[:, 0] < camera.width + border)
                & (xy[:, 1] >= -border) & (xy[:, 1] < camera.height + border))
        return cloud.take(mask)

    def rasterize(self, cloud, camera):
        active = self.active_cloud(cloud, camera)
        if not len(active):
            image = np.zeros((camera.height, camera.width, 4), np.float32)
            return image, image[..., 3].copy(), {"uploaded_gaussians": 0, "visible_gaussians": 0, "tile_intersections": 0}
        with torch.no_grad():
            out, alpha, meta = self.raster(to_gpu(active.means), to_gpu(active.covars),
                                           to_gpu(active.opacity), to_gpu(active.rgb), self.camera(camera))
            return out[0].cpu().numpy(), alpha[0, :, :, 0].cpu().numpy(), {
                "uploaded_gaussians": len(active), "visible_gaussians": int(meta["gaussian_ids"].numel()),
                "tile_intersections": int(meta["isect_ids"].numel()),
            }


def fit_affine(old, layer, camera, renderer, *, fit_mask=None, point_depth_weight=0., source_fit=None,
               min_matches=(80, 25), linear_limit=ALIGN_SCALE, translation_limit=ALIGN_TRANSLATION_M):
    screen, _ = nearest_observations(old, camera, 4.5)
    src, dst, _ = correspondences(old, layer, camera, screen)
    uv, _ = camera.project(layer.means)
    pixels, _ = pixels_at(uv, camera)
    eligible = (fit_mask[pixels[:, 1], pixels[:, 0]] if fit_mask is not None else
                np.ones(len(layer), dtype=bool))
    if source_fit is not None:
        eligible &= source_fit
    keep = eligible[src]
    src, dst = src[keep], dst[keep]
    check_points = ((pixels[:, 0] // 12 + 2 * (pixels[:, 1] // 12)) % 5) == 0
    vs, vd = src[check_points[src]], dst[check_points[src]]
    train = ~check_points[src]
    identity = np.eye(3, dtype=np.float32)
    zero = np.zeros(3, np.float32)
    status = {"accepted": False, "matrix": identity.tolist(), "translation_m": zero.tolist(),
              "training_matches": int(train.sum()), "validation_matches": len(vs),
              "optimizer_steps": 0, "render_depth_steps": 0}
    if train.sum() < min_matches[0] or len(vs) < min_matches[1]:
        return layer, status | {"reason": "insufficient_overlap"}
    a, b = src[train], dst[train]
    pivot = np.median(layer.means[a], axis=0)
    n = old.normals[b]
    jacobian = np.column_stack(((n[:, :, None] * (layer.means[a] - pivot)[:, None, :]).reshape(-1, 9) * linear_limit,
                                n * translation_limit))
    _, spectrum, directions = np.linalg.svd(jacobian, full_matrices=False)
    basis = directions[spectrum >= spectrum[0] * 0.025]
    projector = to_gpu(basis.T @ basis)
    parameters = torch.zeros(12, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([parameters], lr=0.065)
    cam = camera.resized(224, 168)
    view = renderer.camera(cam)
    reference, reference_alpha, _ = renderer.rasterize(old, cam)
    ref = to_gpu(reference)
    ref_alpha = to_gpu(reference_alpha)
    means, covars = to_gpu(layer.means), to_gpu(layer.covars)
    opacity, rgb = to_gpu(layer.opacity), to_gpu(layer.rgb)
    origin = to_gpu(pivot)
    eye = to_gpu(identity)

    def transform():
        delta = projector @ parameters
        delta = delta / (1 + torch.linalg.vector_norm(delta))
        matrix = eye + delta[:9].reshape(3, 3) * linear_limit
        offset = delta[9:] * translation_limit
        positions = origin + (means - origin) @ matrix.T + offset
        return matrix, offset, positions

    for _ in range(3):
        with torch.no_grad():
            mat, move, _ = transform()
            candidate = layer.transform(mat.cpu().numpy(), move.cpu().numpy(), pivot)
        src, dst, proposed_pixels = correspondences(old, candidate, camera, screen)
        keep = eligible[src]
        if fit_mask is not None:
            keep &= fit_mask[proposed_pixels[:, 1], proposed_pixels[:, 0]]
        src, dst = src[keep], dst[keep]
        a, b = src[~check_points[src]], dst[~check_points[src]]
        if len(a) < min_matches[0]:
            break
        offset_xy, _ = cam.project(layer.means[a])
        p, inside = pixels_at(offset_xy, cam)
        x, y = p[inside].T
        mask = np.zeros((cam.height, cam.width), np.uint8)
        mask[y, x] = 1
        # Use fixed matched input neighborhoods and remove spatially held-out blocks.
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(bool)
        coarse_y, coarse_x = np.mgrid[:cam.height, :cam.width]
        native_x = ((coarse_x + 0.5) * camera.width / cam.width - 0.5).round().astype(int)
        native_y = ((coarse_y + 0.5) * camera.height / cam.height - 0.5).round().astype(int)
        stable = mask & (reference_alpha > 0.35) & (((native_x // 12 + 2 * (native_y // 12)) % 5) != 0)
        if fit_mask is not None:
            stable &= fit_mask[native_y, native_x]
        anchor_normals = to_gpu(old.normals[b])
        anchor_points = to_gpu(old.means[b])
        original = to_gpu(uv[a])
        indices = torch.as_tensor(a, device="cuda")
        r = to_gpu(camera.world_to_camera)
        k = to_gpu(camera.intrinsic)
        anchor_depth = (anchor_points @ r[2, :3] + r[2, 3]).clamp(min=0.03)
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            mat, move, positions = transform()
            xyz = positions[indices]
            residual = ((xyz - anchor_points) * anchor_normals).sum(dim=-1)
            plane_loss = smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.035)
            proj = (xyz @ r[:, :3].T + r[:, 3]) @ k.T
            reprojection = smooth_l1_loss(proj[:, :2] / proj[:, 2:3].clamp(min=0.03), original, beta=4.0)
            loss = plane_loss + 0.0015 * reprojection + 0.024 * ((mat - eye).square().sum() + move.square().sum())
            if point_depth_weight:
                relative_depth = (xyz @ r[2, :3] + r[2, 3]) / anchor_depth
                loss = loss + point_depth_weight * smooth_l1_loss(relative_depth, torch.ones_like(relative_depth), beta=.05)
            if stable.any():
                rendered, coverage, _ = renderer.raster(positions, mat @ covars @ mat.T, opacity, rgb, view)
                estimate = rendered[0][stable]
                alpha = coverage[0, :, :, 0][stable].clamp(min=0.04)
                target = ref[stable]
                target_alpha = ref_alpha[stable]
                depth_loss = smooth_l1_loss(estimate[:, 3], target[:, 3], beta=0.10)
                rgb_loss = smooth_l1_loss(estimate[:, :3] / alpha[:, None], target[:, :3] / target_alpha[:, None],
                                          beta=0.1)
                loss = loss + 0.19 * depth_loss + 0.045 * rgb_loss + 0.02 * (1 - alpha).mean()
                status["render_depth_steps"] += 1
            loss.backward()
            if not status["optimizer_steps"]:
                status["first_gradient_l2"] = float(torch.linalg.vector_norm(parameters.grad))
            optimizer.step()
            status["optimizer_steps"] += 1

    with torch.no_grad():
        mat, move, _ = transform()
        matrix, offset = mat.cpu().numpy(), move.cpu().numpy()
    updated = layer.transform(matrix, offset, pivot)
    error = np.abs(((layer.means[vs] - old.means[vd]) * old.normals[vd]).sum(axis=1))
    aligned = np.abs(((updated.means[vs] - old.means[vd]) * old.normals[vd]).sum(axis=1))
    finite = np.isfinite(aligned).all()
    before = float(np.median(error))
    after = float(np.median(aligned)) if finite else None
    p90_before = float(np.percentile(error, 90))
    p90_after = float(np.percentile(aligned, 90)) if finite else None
    ok = finite and np.linalg.det(matrix) > 0 and after < before - 1e-4 and p90_after <= p90_before + 0.01
    reason = "held_out_overlap_did_not_improve"
    if point_depth_weight:
        _, anchor_z = camera.project(old.means[vd])
        _, before_z = camera.project(layer.means[vs])
        _, after_z = camera.project(updated.means[vs])
        before_rel = np.abs(before_z - anchor_z) / anchor_z
        after_rel = np.abs(after_z - anchor_z) / anchor_z
        before_median, before_p90 = np.percentile(before_rel, (50, 90)).tolist()
        after_median, after_p90 = np.percentile(after_rel, (50, 90)).tolist()
        depth_ok = np.all(after_z > .03) and after_median <= before_median and after_p90 <= before_p90 + .01
        if ok and not depth_ok:
            reason = "held_out_depth_did_not_improve"
        ok = ok and depth_ok
        status.update(validation_depth_relative_median=[before_median, after_median],
                      validation_depth_relative_p90=[before_p90, after_p90])
    status.update(accepted=bool(ok), pivot_m=pivot.tolist(), identifiable_rank=len(basis),
                  candidate_matrix=matrix.tolist(), candidate_translation_m=offset.tolist(),
                  validation_before_m=before, validation_candidate_m=after,
                  validation_p90_before_m=p90_before, validation_p90_candidate_m=p90_after)
    if ok:
        return updated, status | {"matrix": matrix.tolist(), "translation_m": offset.tolist()}
    return layer, status | {"reason": reason}

"""Single-GPU memory tracking and Gaussian rasterization."""

import subprocess
from contextlib import contextmanager
from importlib.metadata import version
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np
import torch


BUDGET_BYTES = 20_000_000_000


class MemoryBudget:
    def __init__(self, requested_bytes):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Experiment 2 needs exactly one visible CUDA device.")
        torch.cuda.set_device(0)
        torch.cuda.init()
        free, total = torch.cuda.mem_get_info(0)
        self.total = total
        self.cap = min(total, requested_bytes)
        self.start_used = total - free
        # Reserve room for the context and non-PyTorch allocations.
        allowance = self.cap - self.start_used - 512 * 2**20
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

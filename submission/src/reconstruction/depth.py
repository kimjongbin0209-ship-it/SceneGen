"""Load and run the frozen metric Depth Anything V2 checkpoint."""

from pathlib import Path

import numpy as np

from .scene_io import checksum


class MetricDepth:
    def __init__(self, domain, device, folder, *, size="Small"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device
        self.name = f"Depth-Anything-V2-Metric-{domain}-{size}-hf"
        folder = Path(folder)
        self.processor = AutoImageProcessor.from_pretrained(
            folder, local_files_only=True, use_fast=False
        )
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(folder, local_files_only=True)
            .eval()
            .to(device)
        )
        if self.model.config.depth_estimation_type != "metric":
            raise ValueError("Expected metric model")
        torch.set_num_threads(4)
        self.hash = checksum(folder / "model.safetensors")
        meta = folder / ".cache/huggingface/download/model.safetensors.metadata"
        self.info = {
            "model": "depth-anything/" + self.name,
            "weights_sha256": self.hash,
            "revision": meta.read_text().splitlines()[0] if meta.is_file() else None,
            "processor_sha256": checksum(folder / "preprocessor_config.json"),
            "max_depth_m": self.model.config.max_depth,
            "device": device,
            "precision": "float32",
        }
        print(self.info, flush=True)

    def estimate(self, rgb):
        import torch
        import torch.nn.functional as F

        batch = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            pred = self.model(**batch).predicted_depth[:, None].float().cpu()
            z = F.interpolate(
                pred, size=rgb.shape[:2], mode="bicubic", align_corners=False
            )[0, 0].numpy()
        if not np.isfinite(z).all() or not np.any(z > 0):
            raise ValueError("Invalid DA2 raw metric depth")
        return np.maximum(z, 0), list(batch.pixel_values.shape[-2:])

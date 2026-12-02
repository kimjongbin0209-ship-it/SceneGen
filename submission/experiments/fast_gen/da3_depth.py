"""Depth Anything 3 adapter for the existing single-panorama lift."""

import json
from pathlib import Path

import numpy as np

from reconstruction.scene_io import checksum


class CameraConditionedDA3:
    def __init__(self, folder, device, cameras):
        from depth_anything_3.api import DepthAnything3

        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config.get("model_name") != "da3nested-giant-large":
            raise ValueError("Use the nested DA3 model with a camera encoder and metric depth.")
        self.model = DepthAnything3.from_pretrained(str(folder), local_files_only=True).eval().to(device)
        self.device = device
        self.intrinsics = {(camera.width, camera.height): camera.intrinsic.astype("f4") for camera in cameras}
        metadata = folder / "checkpoint-revision.json"
        revision = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        self.info = {
            "model": revision.get("repo", "depth-anything/DA3NESTED-GIANT-LARGE"),
            "revision": revision.get("revision"),
            "weights_sha256": checksum(folder / "model.safetensors"),
            "processor_sha256": checksum(folder / "config.json"),
            "max_depth_m": 200,
            "device": device,
            "process_res": 504,
            "camera_inputs": {},
            "infer_gs": False,
        }

    def estimate(self, rgb):
        import torch
        import torch.nn.functional as F

        height, width = rgb.shape[:2]
        k = self.intrinsics[width, height]
        # Each depth call works in the local coordinate frame of one camera.
        # The caller still lifts the result with its original world camera.
        extrinsics = np.eye(4, dtype="f4")[None]
        processed, resized_e, resized_k = self.model.input_processor(
            [rgb], extrinsics=extrinsics, intrinsics=k[None],
            process_res=self.info["process_res"], process_res_method="upper_bound_resize",
        )
        images = processed[None].to(self.device).float()
        local_pose = resized_e[None].to(self.device).float()
        camera_k = resized_k[None].to(self.device).float()
        condition_seen = False

        def check_camera(_module, args):
            nonlocal condition_seen
            if not torch.equal(args[1], camera_k):
                raise ValueError("The DA3 camera encoder received a different K.")
            condition_seen = True

        handle = self.model.model.da3.cam_enc.register_forward_pre_hook(check_camera)
        try:
            with torch.inference_mode():
                prediction = self.model(
                    images, extrinsics=local_pose, intrinsics=camera_k,
                    export_feat_layers=[], infer_gs=False,
                )
        finally:
            handle.remove()

        if not condition_seen or not prediction.get("is_metric") or prediction.get("gaussians") is not None:
            raise ValueError("Expected metric DA3 depth conditioned on the input camera.")
        depth = prediction["depth"][0, 0].detach().float().cpu()
        if depth.ndim != 2 or not torch.isfinite(depth).all() or not (depth > 0).any():
            raise ValueError("Invalid camera-conditioned DA3 depth.")
        self.info["camera_inputs"][f"{width}x{height}"] = {
            "input_intrinsic": k.tolist(),
            "resized_intrinsic": resized_k[0].tolist(),
            "processed_height_width": list(depth.shape),
            "camera_encoder_verified": condition_seen,
        }
        resized = F.interpolate(depth[None, None], size=(height, width), mode="bicubic", align_corners=False)
        return resized[0, 0].clamp_min(0).numpy(), list(depth.shape)

"""SDXL inpainting and depth-only DA3 for map-guided rollout."""

import numpy as np

from .conditions import coherent_known
from .world import confidence_from_depth
from ..re10k import estimate_one


class DepthEstimator:
    def __init__(self, checkpoint, *, offload=True, device="cuda"):
        self.checkpoint = checkpoint
        self.offload = offload
        self.device = device
        self.model = None

    def __call__(self, rgb, camera):
        import torch
        from depth_anything_3.api import DepthAnything3

        if self.model is None:
            self.model = DepthAnything3.from_pretrained(str(self.checkpoint)).eval().to(self.device)
        try:
            if self.offload and self.device != "cpu":
                self.model.to(self.device)
            depth, aux = estimate_one(self.model, rgb, camera, with_aux=True)
            return depth, confidence_from_depth(depth, aux)
        finally:
            if self.offload and self.device != "cpu":
                self.model.to("cpu")
                torch.cuda.empty_cache()


class Diffusion:
    def __init__(self, checkpoint, weights, *, base_sha256, steps, cfg, group_offload=False, offload_type="block_level",
                 coherent_mask=False, grounding_strength=1.0):
        self.checkpoint = checkpoint
        self.base_sha256 = base_sha256
        self.weights = weights
        self.steps = steps
        self.cfg = cfg
        self.group_offload = group_offload
        self.offload_type = offload_type
        self.coherent_mask = coherent_mask
        self.grounding_strength = grounding_strength
        self.pipe = self.adapters = None
        self.landmarks = {}

    def load(self):
        from diffusers import StableDiffusionXLInpaintPipeline
        import torch

        from .model import Adapters

        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            self.checkpoint, variant="fp16", torch_dtype=torch.float16, local_files_only=True,
            add_watermarker=False, use_safetensors=True,
        )
        if pipe.unet.config.in_channels != 4:
            raise ValueError("Expected the four-channel SDXL Base.")
        adapters = Adapters(pipe.unet, self.weights)
        for group, path in self.weights.items():
            adapters.load(group, path, self.base_sha256)
        adapters.train_groups(())
        if "geometry" in self.weights:
            adapters.geometry_projection.enabled = True
        adapters.to(torch.float16)
        if self.group_offload:
            blocks_per_group = 1 if self.offload_type == "block_level" else None
            pipe.enable_group_offload(onload_device=torch.device("cuda"), offload_type=self.offload_type,
                                      num_blocks_per_group=blocks_per_group)
        else:
            pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.adapters = pipe, adapters

    def encode_landmarks(self, entries):
        import torch

        missing = sorted({entry.phrase for entry in entries} - self.landmarks.keys())
        if not missing:
            return
        tokenizer, encoder = self.pipe.tokenizer_2, self.pipe.text_encoder_2
        tokens = tokenizer(missing, padding="max_length", truncation=True, max_length=tokenizer.model_max_length,
                           return_tensors="pt").input_ids
        with torch.no_grad():
            embeddings = encoder(tokens.to("cuda")).text_embeds.cpu()
        self.landmarks.update(zip(missing, embeddings, strict=True))

    def preserve(self, condition):
        if condition.edit_mask is None:
            known = condition.observation.known
            known = coherent_known(known) if self.coherent_mask else known
        else:
            known = ~condition.edit_mask
        return known if condition.sky_rgba is None else known | (condition.sky_rgba[..., 3] > 0)

    def __call__(self, prompt, negative, condition, seed):
        from PIL import Image
        import torch

        from .model import geometry_tensors, grounding_kwargs

        if self.pipe is None:
            self.load()
        obs = condition.observation
        known = self.preserve(condition)
        height, width = known.shape
        if self.group_offload and self.offload_type == "leaf_level":
            vae = self.pipe.vae
            if max(width, height) >= 1024:
                vae.tile_sample_min_size = 512
                vae.tile_latent_min_size = 512 // self.pipe.vae_scale_factor
                vae.enable_tiling()
            else:
                vae.disable_tiling()
        guide = np.rint(obs.rgb.clip(0, 1) * 255).astype(np.uint8)
        if condition.sky_rgba is not None:
            sky = condition.sky_rgba[..., 3] > 0
            guide[sky] = condition.sky_rgba[sky, :3]
        if self.coherent_mask or condition.edit_mask is not None:
            guide[~known] = 0
        entries = condition.layout.grounding if "grounding" in self.weights else ()
        dense = geometry_tensors(condition) if "geometry" in self.weights else None
        try:
            self.encode_landmarks(entries)
            grounding = grounding_kwargs([entries], self.landmarks, cfg=self.cfg > 1, strength=self.grounding_strength)
            with self.adapters.geometry(dense):
                result = self.pipe(prompt=prompt, negative_prompt=negative, image=Image.fromarray(guide),
                                   mask_image=Image.fromarray((~known).astype(np.uint8) * 255), strength=1.0,
                                   width=width, height=height, num_inference_steps=self.steps, guidance_scale=self.cfg,
                                   cross_attention_kwargs=grounding, generator=torch.Generator("cpu").manual_seed(seed))
        finally:
            self.pipe.maybe_free_model_hooks()
        rgb = np.asarray(result.images[0]).copy()
        rgb[known] = guide[known]
        return rgb

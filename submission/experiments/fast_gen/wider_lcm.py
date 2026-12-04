"""Shared-canvas LCM predictions using the submitted panorama's tile layout."""

import numpy as np
import torch

from lcm_sampling import consistency_prediction, hash_tensor, renoise_tensor, sigma_from_alpha, training_times
from synchronized_scene import overlap_disagreement, start_steps, tile_grid


STEPS = 6


def distilled_grid(alphas, start_t, start_sigma):
    descending = list(reversed(training_times(start_t, len(alphas))[:-1]))
    indices = np.floor(np.linspace(0, len(descending), STEPS, endpoint=False)).astype(int)
    times = [start_t, *(descending[index] for index in indices[1:])]
    sigmas = [start_sigma, *(float(sigma_from_alpha(alphas[t])) for t in times[1:])]
    return times, sigmas


def vp_state(state, sigma):
    sigma = torch.as_tensor(sigma, dtype=torch.float32, device="cpu")
    return state / (sigma.square() + 1).sqrt()


class WideLCMPrediction:
    def __init__(self, unet, settings, tensors, scale):
        self.unet = unet
        self.device = unet.device
        self.guide = tensors["guide"].to(self.device)
        self.noise = tensors["noise"].to(self.device)
        self.edit = tensors["edit"].to(self.device)
        self.first = tensors["first_active"].to(self.device)
        self.embedding = tensors["embedding"].to(self.device)
        self.pooled = tensors["pooled"].to(self.device)
        self.grid, self.tile_size = tile_grid(settings, self.guide.shape, scale, self.device)
        width, height = settings["size_px"]
        tile_w, tile_h = self.tile_size
        self.time_ids = [torch.tensor([[height, width, top, left, tile_h, tile_w]],
                                      device=self.device, dtype=self.embedding.dtype)
                         for _, _, top, left, _ in self.grid]

    def active(self, step):
        return self.edit & (self.first <= step)

    def project(self, state, sigma, step):
        return torch.where(self.active(step), state, self.guide + sigma * self.noise)

    def tile_clean(self, state, normalized, sigma, time, tile, guidance):
        rows, cols = self.grid[tile][:2]
        local = normalized[..., rows, cols]
        batch = 1 if guidance is None else 2
        model_input = local.expand(batch, -1, -1, -1).contiguous().to(self.unet.dtype)
        epsilon = self.unet(
            model_input, time, encoder_hidden_states=self.embedding[-batch:],
            added_cond_kwargs={"text_embeds": self.pooled[-batch:], "time_ids": self.time_ids[tile].repeat(batch, 1)},
            return_dict=False,
        )[0].float()
        if guidance is not None:
            negative, positive = epsilon.chunk(2)
            epsilon = negative + guidance * (positive - negative)
        return state[..., rows, cols] - sigma * epsilon

    @torch.no_grad()
    def fused_clean(self, state, normalized, sigma, time, guidance=None, *, inspect=False):
        result = torch.zeros_like(state)
        estimates = []
        for tile, (rows, cols, _, _, gain) in enumerate(self.grid):
            local = self.tile_clean(state, normalized, sigma, time, tile, guidance)
            result[..., rows, cols].add_(gain * local)
            estimates.append(local)
        overlap = float(overlap_disagreement(self.grid, estimates)) if inspect else None
        return result, overlap


@torch.no_grad()
def sample(model, times, sigmas, seed, bank, *, inspect=False):
    state = model.guide + sigmas[0] * model.noise
    overlaps, hashes = [], []
    for step, (time, sigma) in enumerate(zip(times, sigmas, strict=True)):
        normalized = vp_state(state, sigma)
        model_time = torch.as_tensor(time, device=model.device, dtype=torch.float32)
        clean, overlap = model.fused_clean(state, normalized, sigma, model_time, inspect=inspect)
        denoised = consistency_prediction(normalized, time, clean)
        following = sigmas[step + 1] if step + 1 < len(sigmas) else 0.
        if following:
            fresh = renoise_tensor(model.noise, seed, bank, step)
            if inspect:
                hashes.append(hash_tensor(fresh))
            denoised = denoised + following * fresh.to(model.device)
        state = model.project(denoised, following, step + 1)
        overlaps.append(overlap)
    return state, overlaps, hashes


@torch.inference_mode()
def outpaint(pipe, scene, settings, guide, exact, outside, scheduler_type, stats, noise, bank):
    device = pipe.unet.device
    scale = pipe.vae_scale_factor
    pipe.vae.enable_tiling()
    pipe.vae.to(torch.float32)
    image = torch.from_numpy(guide).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1.
    guide_latent = pipe.vae.encode(image).latent_dist.mode() * pipe.vae.config.scaling_factor
    edit = torch.from_numpy((~exact).astype("f4")).to(device)[None, None]
    edit = torch.nn.functional.max_pool2d(edit, scale, scale) > 0
    first = start_steps(settings | {"steps": STEPS}, exact, outside, scale, device)
    if int(first[edit].min()) != 0:
        raise ValueError("Wider LCM expects a full-strength far region.")
    positive, _, pooled, _ = pipe.encode_prompt(
        prompt=scene["outpaint_prompt"], prompt_2=scene["outpaint_prompt_2"],
        device=device, do_classifier_free_guidance=False,
    )
    scheduler = scheduler_type.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    # Keep the submitted 30-step schedule's initial sigma and use six LCM update times.
    scheduler.set_timesteps(settings["steps"], device=device)
    times, sigmas = distilled_grid(scheduler.alphas_cumprod, float(scheduler.timesteps[0]), float(scheduler.sigmas[0]))
    model = WideLCMPrediction(pipe.unet, settings, {
        "guide": guide_latent, "noise": noise, "edit": edit, "first_active": first,
        "embedding": positive, "pooled": pooled,
    }, scale)
    latent, overlap, hashes = sample(model, times, sigmas, settings["seed"], bank, inspect=True)
    stats.update(
        start_sigma=sigmas[0], start_timestep=times[0], terminal_sigma=0.,
        last_denoise_sigma=sigmas[-1], active_sigmas=sigmas + [0.], active_timesteps=times,
        guidance=1., renoise_bank=bank, renoise_sha256=hashes, lcm_updates=len(overlap),
        protected_latent_equal=torch.equal(torch.where(edit, guide_latent, latent), guide_latent),
    )
    pixels = pipe.vae.decode(latent.float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
    rgb = np.array(pipe.image_processor.postprocess(pixels, output_type="pil")[0])
    return rgb, {"steps": len(overlap), "first_overlap_x0_difference": overlap[0],
                 "last_overlap_x0_difference": overlap[-1],
                 "tile_overlap_px": (model.grid[0][1].stop - model.grid[1][1].start) * scale,
                 "tiles": list(settings["tiles"]), "tile_px": list(model.tile_size)}

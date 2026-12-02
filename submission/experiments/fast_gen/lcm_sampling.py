"""LCM sampling in the shared panorama, using Euler coordinates for the mask."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from synchronized_scene import window_weights


MATCHED_INDICES = (0, 6, 12, 17)


def matched_grid(schedule):
    return ([schedule["active_timesteps"][i] for i in MATCHED_INDICES],
            [schedule["active_sigmas"][i] for i in MATCHED_INDICES])


def sigma_from_alpha(alpha_bar):
    return ((1 - alpha_bar) / alpha_bar).sqrt()


def training_times(start, train_steps):
    stride = train_steps // 50
    return list(range(stride - 1, int(start) + 1, stride)) + [start]


def distilled_grid(alphas, start_t, start_sigma):
    descending = list(reversed(training_times(start_t, len(alphas))[:-1]))
    indices = np.floor(np.linspace(0, len(descending), 4, endpoint=False)).astype(int)
    times = [start_t, *(descending[index] for index in indices[1:])]
    sigmas = [start_sigma, *(float(sigma_from_alpha(alphas[t])) for t in times[1:])]
    return times, sigmas


def consistency_prediction(vp_state, time, clean):
    scaled = 10.0 * time
    denominator = scaled**2 + 0.25
    return (0.25 / denominator) * vp_state + (scaled / denominator**0.5) * clean


def hash_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class PanoramaPrediction:
    """Run the same overlapping SDXL crops with a two-branch or one-branch batch."""

    def __init__(self, unet, image_size, tile_px, scale, embedding, pooled):
        width, height = image_size
        self.unet = unet
        self.tile = tile_px // scale
        self.offset = (width - tile_px) // scale
        self.embedding, self.pooled = embedding, pooled
        self.weights = window_weights(self.tile, self.tile - self.offset, embedding.device)
        self.time_ids = [
            torch.tensor([[height, width, 0, x, height, tile_px]], device=embedding.device, dtype=embedding.dtype)
            for x in (0, width - tile_px)
        ]

    def __call__(self, state, sigma, timestep, guidance, *, inspect_overlap=False):
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device="cpu")
        normalized = state / (sigma.square() + 1).sqrt()
        time = torch.as_tensor(timestep, dtype=torch.float32, device=state.device)
        batch = 1 if guidance is None else 2
        if self.embedding.shape[0] < batch:
            raise ValueError("External CFG requires both negative and positive text embeddings.")
        clean, fused = [], []
        for index, weight in enumerate(self.weights):
            start = index * self.offset
            crop = slice(start, start + self.tile)
            local = normalized[..., crop]
            model_input = (torch.cat((local, local)) if batch == 2 else local).to(self.unet.dtype)
            prediction = self.unet(
                model_input, time, encoder_hidden_states=self.embedding[-batch:],
                added_cond_kwargs={"text_embeds": self.pooled[-batch:],
                                   "time_ids": self.time_ids[index].repeat(batch, 1)},
                return_dict=False,
            )[0].float()
            if batch == 2:
                negative, positive = prediction.chunk(2)
                prediction = negative + guidance * (positive - negative)
            local_clean = state[..., crop] - sigma * prediction
            clean.append(local_clean)
            fused.append(F.pad(local_clean * weight, (start, (1 - index) * self.offset)))
        disagreement = None
        if inspect_overlap:
            overlap = self.tile - self.offset
            disagreement = float((clean[0][..., -overlap:] - clean[1][..., :overlap]).abs().mean())
        return fused[0] + fused[1], normalized, disagreement


def renoise_tensor(initial_noise, seed, bank, step):
    key = f"creativegen/lcm/{seed}/{bank}/{step}".encode()
    noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], byteorder="little")
    generator = torch.Generator("cpu").manual_seed(noise_seed)
    return torch.randn(initial_noise.shape, generator=generator, dtype=torch.float32)


@torch.inference_mode()
def sample_panorama(predict, guide, edit, noise, times, sigmas, guidance, seed, bank):
    """A null bank replays Euler for the cached development control."""
    state = guide + sigmas[0] * noise
    overlaps, renoise_hashes = [], []
    for index, (time, sigma) in enumerate(zip(times, sigmas, strict=True)):
        clean, normalized, disagreement = predict(state, sigma, time, guidance, inspect_overlap=True)
        overlaps.append(disagreement)
        following = sigmas[index + 1] if index + 1 < len(sigmas) else 0.0
        if bank is None:
            epsilon = (state - clean) / sigma
            original = state - sigma * epsilon
            previous = state + ((state - original) / sigma) * (following - sigma)
        else:
            previous = consistency_prediction(normalized, time, clean)
            if following:
                fresh = renoise_tensor(noise, seed, bank, index)
                renoise_hashes.append(hash_tensor(fresh))
                previous = previous + following * fresh.to(guide.device)
        state = torch.where(edit, previous, guide + following * noise)
    return state, overlaps, renoise_hashes


def decode_panorama(vae, latent):
    return vae.decode(latent.float() / vae.config.scaling_factor, return_dict=False)[0]


@torch.inference_mode()
def outpaint(pipe, scene, settings, guide, exact, scheduler_type, stats, noise, bank, distilled):
    """Apply the LCM update while retaining the native panorama mask and VAE."""
    device = torch.device("cuda")
    width, height = settings["size_px"]
    pipe.vae.enable_tiling()
    pipe.vae.to(torch.float32)
    image = torch.from_numpy(guide).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1.0
    guide_latent = pipe.vae.encode(image).latent_dist.mode() * pipe.vae.config.scaling_factor
    scale = pipe.vae_scale_factor
    edit = F.max_pool2d(torch.from_numpy((~exact).astype("f4")).to(device)[None, None], scale, scale) > 0
    positive, negative, pooled, negative_pooled = pipe.encode_prompt(
        prompt=scene["outpaint_prompt"], prompt_2=scene["outpaint_prompt_2"],
        negative_prompt=scene["negative_prompt"], negative_prompt_2=scene["negative_prompt_2"],
        device=device, do_classifier_free_guidance=not distilled,
    )
    embedding = positive if distilled else torch.cat((negative, positive))
    text = pooled if distilled else torch.cat((negative_pooled, pooled))
    scheduler = scheduler_type.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    scheduler.set_timesteps(settings["steps"], device=device)
    begin = settings["steps"] - round(settings["steps"] * settings["strength"])
    times = scheduler.timesteps[begin:].tolist()
    sigmas = scheduler.sigmas[begin:-1].tolist()
    if distilled:
        times, sigmas = distilled_grid(scheduler.alphas_cumprod, times[0], sigmas[0])
    predict = PanoramaPrediction(pipe.unet, (width, height), settings["tile_px"], scale, embedding, text)
    guidance = None if distilled else settings["guidance"]
    latent, overlap, hashes = sample_panorama(
        predict, guide_latent, edit, noise.to(device), times, sigmas, guidance, settings["seed"], bank,
    )
    stats.update(
        start_sigma=sigmas[0], start_timestep=times[0], terminal_sigma=0.0,
        last_denoise_sigma=sigmas[-1], active_sigmas=sigmas + [0.0], active_timesteps=times,
        guidance=1.0 if distilled else settings["guidance"], renoise_bank=bank, renoise_sha256=hashes,
        lcm_updates=len(overlap), teacher_indices=None if distilled else stats["teacher_indices"],
    )
    pixels = decode_panorama(pipe.vae, latent)
    rgb = pipe.image_processor.postprocess(pixels, output_type="pil")[0]
    return np.array(rgb), {
        "steps": len(overlap), "first_overlap_x0_difference": overlap[0],
        "last_overlap_x0_difference": overlap[-1], "tile_overlap_px": (predict.tile - predict.offset) * scale,
    }

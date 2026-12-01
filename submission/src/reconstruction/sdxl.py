"""Load the official SDXL Base model and sample it with the supplied prompts."""

import numpy as np
import torch
from PIL import Image


def load_pipeline(model, device):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model, variant="fp16", torch_dtype=torch.float16, local_files_only=True, add_watermarker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True,
    )
    pipe.to(device)
    return pipe


def sample(pipe, cfg, seed, *, repair=None, strength=0.74):
    width, height = cfg["size_px"]
    repair_args = {}
    if repair is not None:
        guide, edit = repair
        repair_args = {"image": Image.fromarray(guide), "mask_image": Image.fromarray(edit.astype("u1") * 255),
                       "strength": strength}
    first, second = ("prompt", "prompt_2") if repair is None else ("repair_prompt", "repair_prompt_2")
    prompts = {"prompt": cfg[first], "prompt_2": cfg[second], "negative_prompt": cfg["negative_prompt"],
               "negative_prompt_2": cfg["negative_prompt_2"]}
    for key, tokenizer in (("prompt", pipe.tokenizer), ("prompt_2", pipe.tokenizer_2),
                           ("negative_prompt", pipe.tokenizer), ("negative_prompt_2", pipe.tokenizer_2)):
        tokens = len(tokenizer(prompts[key]).input_ids)
        if tokens > tokenizer.model_max_length:
            raise ValueError(f"{key} has {tokens} tokens, limit {tokenizer.model_max_length}")
    with torch.inference_mode():
        image = pipe(**prompts, **repair_args, width=width, height=height, original_size=(height, width),
                     target_size=(height, width), num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                     generator=torch.Generator("cpu").manual_seed(seed)).images[0]
    rgb = np.array(image)
    if rgb.std(axis=(0, 1)).max() < 5:
        raise ValueError("Invalid flat RGB proposal")
    if repair is not None:
        rgb[~edit] = guide[~edit]
    return rgb

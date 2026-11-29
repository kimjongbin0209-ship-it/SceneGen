"""Native SDXL references for the small two-cow meadow, generated on one CUDA device."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .cuda import MemoryBudget
from .harbor_pose_sampling import (
    BUDGET_BYTES,
    EMB_KEYS,
    checksum,
    sample_pose,
    write_record,
)

SIZE = (1536, 864)
PROMPT = (
    "Pastoral landscape photograph of two cows grazing in a peaceful meadow. "
    "On the left a black and white Holstein, head down eating grass. "
    "In the middle a reddish brown Jersey cow grazing head down, both full bodies visible and spaced apart. "
    "On the right a single little timber cabin. Rolling green hills, soft late afternoon sunshine, eye level."
)
NEGATIVE = "herd, many cows, calves, people, extra buildings, repeated animals, distorted legs, collage, painting, letters, watermark"
WORDS = {"left": ["Holstein"], "center": ["Jersey"], "right": ["timber cabin"]}
CFG = {
    "width": SIZE[0],
    "height": SIZE[1],
    "steps": 30,
    "guidance": 6.0,
    "regional_strength": 3.0,
    "regional_steps": 12,
}
SEEDS = (241107, 241108, 241109)


def bands():
    x = (np.arange(192) + 0.5) / 192
    return {
        k: np.tile(np.exp(-0.5 * ((x - c) / 0.17) ** 2), (108, 1)).astype("f4")
        for k, c in zip(WORDS, (0.24, 0.55, 0.83), strict=True)
    }


def pipeline(model, *, inpaint=False):
    from diffusers import (
        DPMSolverMultistepScheduler,
        StableDiffusionXLInpaintPipeline,
        StableDiffusionXLPipeline,
    )

    cls = StableDiffusionXLInpaintPipeline if inpaint else StableDiffusionXLPipeline
    p = cls.from_pretrained(
        str(model),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    p.scheduler = DPMSolverMultistepScheduler.from_config(
        p.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
    p.enable_vae_tiling()
    p.vae.tile_sample_min_size = 384
    p.vae.tile_latent_min_size = 384 // p.vae_scale_factor
    p.enable_model_cpu_offload(device="cuda")
    p.set_progress_bar_config(disable=True)
    with torch.inference_mode():
        emb = dict(
            zip(
                EMB_KEYS,
                p.encode_prompt(prompt=PROMPT, negative_prompt=NEGATIVE, device="cuda"),
                strict=True,
            )
        )
    return p, emb


def anchors(model, out, seeds):
    out.mkdir(exist_ok=True, parents=True)
    params = {
        "model_files": {
            str(p.relative_to(model)): checksum(p)
            for p in sorted(model.glob("*/*.fp16.safetensors"))
        },
        "prompt": PROMPT,
        "negative": NEGATIVE,
        "seeds": list(seeds),
        "settings": CFG,
        "words": WORDS,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "method": checksum(Path(__file__)),
    }
    if not params["model_files"]:
        raise ValueError("Missing native SDXL fp16 weights")
    manifest = out / "sampling.json"
    if manifest.exists() and json.loads(manifest.read_text()) != params:
        raise ValueError("Incompatible anchor bank")
    write_record(manifest, params)
    meter = MemoryBudget(BUDGET_BYTES)
    with meter:
        pipe, emb = pipeline(model)
        for seed in seeds:
            png = out / f"{seed}.png"
            meta = png.with_suffix(".json")
            if (
                meta.exists()
                and checksum(png) == json.loads(meta.read_text())["sha256"]
            ):
                continue
            with meter.measure(f"sample_{seed}"):
                image, calls = sample_pose(pipe, emb, PROMPT, seed, bands(), WORDS, CFG)
            image.save(png)
            image.resize((768, 432), Image.Resampling.LANCZOS).save(
                out / f"{seed}-preview.jpg", quality=88
            )
            write_record(
                meta, {"seed": seed, "sha256": checksum(png), "attention_calls": calls}
            )
            print(seed, flush=True)
        write_record(out / "memory.json", meter.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    anchors(args.model, args.output, args.seeds)

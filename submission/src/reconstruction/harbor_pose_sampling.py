"""Run the same native SDXL camera sampler on a prepared pose bank on Metal or CUDA."""

import argparse
import fcntl
import hashlib
import json
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .harbor_layout_attention import LayoutBias
from .lora import ADAPTER_FILE, activate_adapter

EMB_KEYS = (
    "prompt_embeds",
    "negative_prompt_embeds",
    "pooled_prompt_embeds",
    "negative_pooled_prompt_embeds",
)
BUDGET_BYTES = 20_000_000_000


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_record(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sample_pose(pipe, embedding, prompt, seed, masks, words, settings, *, inpaint=None):
    original = dict(pipe.unet.attn_processors)
    bias = LayoutBias(
        pipe, prompt, [masks], strength=settings["regional_strength"], words=words
    )

    def end_step(_pipe, index, _t, tensors):
        bias.active = index + 1 < settings["regional_steps"]
        return tensors

    width, height = settings["width"], settings["height"]
    try:
        with torch.inference_mode():
            image = pipe(
                **embedding,
                **(inpaint or {}),
                width=width,
                height=height,
                original_size=(height, width),
                target_size=(height, width),
                num_inference_steps=settings["steps"],
                guidance_scale=settings["guidance"],
                generator=torch.Generator(device="cpu").manual_seed(seed),
                callback_on_step_end=end_step,
            ).images[0]
    finally:
        pipe.unet.set_attn_processor(original)
    if (
        image.size != (width, height)
        or not bias.calls
        or np.asarray(image).std((0, 1)).max() < 5
    ):
        raise ValueError("Invalid native image or inactive layout conditioning")
    return image, bias.calls


def generate_prepared(
    inputs, output, model, adapter, device, limit, offload, vae_tile=None
):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    from .cuda import MemoryBudget

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal device unavailable")
    if device != "cuda" and offload != "none":
        raise ValueError("CPU offload option requires CUDA")
    settings = json.loads((inputs / "poses.json").read_text())
    signature = checksum(inputs / "poses.json")
    conditions = json.loads((inputs / "conditions.json").read_text())
    if (
        signature != conditions["manifest_sha256"]
        or checksum(adapter / ADAPTER_FILE) != settings["adapter_sha256"]
    ):
        raise ValueError("Condition or adapter fingerprint mismatch")
    for name, expected in conditions["base_files"].items():
        if checksum(model / name) != expected:
            raise ValueError("SDXL checkpoint mismatch " + name)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "generation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    names = [r["id"] for r in settings["poses"]]
    if len(set(names)) != len(names) or not 1 <= limit <= len(names):
        raise ValueError("Invalid pose range")
    provenance = {
        "manifest_sha256": signature,
        "conditions_sha256": checksum(inputs / "conditions.json"),
        "device": device,
        "offload": offload,
        "vae_decode_tile_px": vae_tile,
        "torch": str(torch.__version__),
        "diffusers": version("diffusers"),
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "Metal",
        "cuda": torch.version.cuda,
    }
    config = output / "backend.json"
    if config.exists() and json.loads(config.read_text()) != provenance:
        raise ValueError("Incompatible output backend")
    write_record(config, provenance)
    clock = time.perf_counter()
    monitor = MemoryBudget(BUDGET_BYTES) if device == "cuda" else None

    def stage(label):
        return monitor.measure(label) if monitor else nullcontext()

    with monitor if monitor else nullcontext():
        try:
            with stage("load_sdxl"):
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    str(model),
                    variant="fp16",
                    torch_dtype=torch.float16,
                    local_files_only=True,
                    add_watermarker=False,
                )
                activate_adapter(pipe, adapter)
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                )
                pipe.enable_vae_tiling()
                if vae_tile is not None:
                    scale = pipe.vae_scale_factor
                    if vae_tile < 128 or vae_tile % (4 * scale):
                        raise ValueError(
                            "VAE tile must be at least 128 and evenly cover the overlap in latent pixels"
                        )
                    pipe.vae.tile_sample_min_size = vae_tile
                    pipe.vae.tile_latent_min_size = vae_tile // scale
                pipe.set_progress_bar_config(disable=True)
                if offload == "sequential":
                    pipe.enable_sequential_cpu_offload(device="cuda")
                elif offload == "model":
                    pipe.enable_model_cpu_offload(device="cuda")
                else:
                    pipe.to(device)
            cache = {}
            for i, row in enumerate(settings["poses"][:limit]):
                name = row["id"]
                record = output / (name + ".json")
                dest = output / (name + ".png")
                if record.is_file():
                    previous = json.loads(record.read_text())
                    if previous["manifest_sha256"] != signature or previous[
                        "sha256"
                    ] != checksum(dest):
                        raise ValueError("Cached reference mismatch " + name)
                    continue
                spec = conditions["poses"][name]
                maskfile = inputs / "regions" / (name + ".npz")
                if checksum(maskfile) != spec["sha256"]:
                    raise ValueError("Mask mismatch " + name)
                with np.load(maskfile) as data:
                    masks = {k: data[k] for k in data.files}
                prompt = row["prompt"]
                with stage("prompt_" + name), torch.inference_mode():
                    if prompt not in cache:
                        forms = pipe.encode_prompt(
                            prompt=prompt,
                            negative_prompt=settings["negative"],
                            device=device,
                        )
                        cache[prompt] = tuple(t.detach().to("cpu") for t in forms)
                        del forms
                    emb = dict(
                        zip(
                            EMB_KEYS, (t.to(device) for t in cache[prompt]), strict=True
                        )
                    )
                started = time.perf_counter()
                with stage("sample_" + name):
                    image, calls = sample_pose(
                        pipe, emb, prompt, row["seed"], masks, spec["words"], settings
                    )
                elapsed = time.perf_counter() - started
                assert image.size == (settings["width"], settings["height"])
                tmp = dest.with_suffix(".partial.png")
                image.save(tmp)
                tmp.replace(dest)
                write_record(
                    record,
                    {
                        **row,
                        **provenance,
                        "model": model.name,
                        "adapter_sha256": settings["adapter_sha256"],
                        "negative": settings["negative"],
                        "steps": settings["steps"],
                        "cfg": settings["guidance"],
                        "size": list(image.size),
                        "source_rgb_used": False,
                        "postprocessing": False,
                        "initial_latent": "random noise",
                        "region_tokens": spec["words"],
                        "active_attention_calls": calls,
                        "sha256": checksum(dest),
                        "sample_seconds": elapsed,
                        "wall_seconds_since_start": time.perf_counter() - clock,
                    },
                )
                print(f"{i + 1}/{limit} {name} {image.size} {elapsed:.2f}s", flush=True)
                # Persist sampled device usage during long runs, including the first pose.
                if monitor and (i == 0 or (i + 1) % 32 == 0):
                    write_record(output / "memory.json", monitor.report())
            if limit == len(names):
                write_record(
                    output / "complete.json",
                    {
                        "count": len(names),
                        "manifest_sha256": signature,
                        "device": device,
                    },
                )
        finally:
            if monitor:
                write_record(output / "memory.json", monitor.report())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "output", "model", "adapter"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "mps"), required=True)
    p.add_argument("--limit", type=int, default=1024)
    p.add_argument("--offload", choices=("none", "model", "sequential"), default="none")
    p.add_argument(
        "--vae-tile",
        type=int,
        help="Decode the full native latent grid using smaller overlapping VAE tiles (pixels).",
    )
    a = p.parse_args()
    generate_prepared(
        a.inputs, a.output, a.model, a.adapter, a.device, a.limit, a.offload, a.vae_tile
    )

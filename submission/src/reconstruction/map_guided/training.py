"""Run grounding (A), geometry (B), and joint (C) SDXL adapter fine-tuning."""

from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from .conditions import Condition, Observation, corrupt_history
from .data import groundings, read_manifest, rgb_from
from .layout import Grounding, MapView
from ..bundle import digest
from ..lora import encode_text, release_cuda
from pose_validation.__main__ import write_report


STAGES = {"A": ("grounding",), "B": ("geometry",), "C": ("grounding", "geometry")}


def select_samples(manifest, stage, seed, limits):
    rows = read_manifest(manifest)
    parts = {"train": [], "dev": []}
    rng = np.random.default_rng(seed)
    for row in rows:
        entries = groundings(row)
        if row["split"] not in parts or (stage in "AC" and not entries) or (stage in "BC" and not row.get("geometry")):
            continue
        parts[row["split"]].append(row)
    selected = {}
    for split, limit in zip(parts, limits, strict=True):
        rows = parts[split]
        selected[split] = [rows[i] for i in rng.permutation(len(rows))[:limit]]
        if not selected[split]:
            raise ValueError(f"Stage {stage} needs {split} examples with the appropriate conditions.")
    return selected


def image_latents(root, parts, model, size, dtype):
    from diffusers import AutoencoderKL
    import torch

    vae = AutoencoderKL.from_pretrained(model, subfolder="vae", variant="fp16", torch_dtype=torch.float32,
                                        local_files_only=True, use_safetensors=True).eval().to("cuda")
    cache = {}
    try:
        with torch.no_grad():
            for rows in parts.values():
                for row in rows:
                    rgb = cv2.resize(rgb_from(root / row["target_rgb"]), size, interpolation=cv2.INTER_AREA)
                    pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None].to("cuda", torch.float32) / 127.5 - 1
                    mode = vae.encode(pixels).latent_dist.mode()
                    cache[row["id"]] = (mode * vae.config.scaling_factor).to("cpu", dtype)
    finally:
        del vae
        release_cuda()
    return cache


def perturb_boxes(entries, rng):
    adjusted = []
    for entry in entries:
        box = np.asarray(entry.box)
        size = np.tile(box[2:] - box[:2], 2)
        candidate = np.clip(box + rng.normal(0, 0.12, 4) * size, 0, 1)
        if np.all(candidate[2:] > candidate[:2]):
            entry = Grounding(entry.phrase, tuple(candidate), entry.id)
        adjusted.append(entry)
    return tuple(adjusted)


def load_example(root, row, stage, *, rng=None):
    entries = groundings(row) if stage in "AC" else ()
    geometry = None
    if stage in "BC":
        paths = row["geometry"]
        use_da3 = "da3" in paths and ("gt" not in paths or (rng is not None and rng.random() < .5))
        with np.load(root / paths["da3" if use_da3 else "gt"], allow_pickle=False) as arrays:
            geometry = Condition.from_arrays(arrays)
        if rng is not None:
            observation = geometry.observation
            if rng.random() < .10 and geometry.layout.valid.any():
                observation = Observation.empty(observation.depth.shape)
            elif rng.random() < .8:
                observation = corrupt_history(observation, rng)
            layout = geometry.layout
            if rng.random() < .10 and observation.visibility.any():
                layout = MapView.empty(layout.valid.shape)
            geometry = replace(geometry, observation=observation, layout=layout)
    if rng is not None and entries:
        entries = () if stage == "C" and rng.random() < .10 else perturb_boxes(entries, rng)
    return entries, geometry


def save_selected(adapters, groups, output, base, step):
    folder = output / "checkpoints" / f"step-{step:06d}"
    folder.mkdir(parents=True, exist_ok=False)
    for group in groups:
        adapters.save(group, folder / f"{group}.safetensors", base)
    link = output / ".best"
    link.symlink_to(folder.relative_to(output), target_is_directory=True)
    link.replace(output / "best")


def train(args):
    from diffusers import DDPMScheduler, UNet2DConditionModel
    import torch
    from torch.nn import functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("SDXL adapter training needs a CUDA device.")

    from .model import Adapters, base_hash, geometry_tensors, grounding_kwargs
    from ..cuda import MemoryBudget

    stage = args.stage
    groups = STAGES[stage]
    rows = select_samples(args.manifest, stage, args.seed, (args.train_samples, args.dev_samples))
    root = args.manifest.parent
    base = base_hash(args.sdxl)
    output = args.output
    width, height = args.size
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report = {"status": "running", "stage": stage, "seed": args.seed, "size_px": [width, height],
              "learning_rate": args.lr, "steps": args.steps, "precision": str(dtype),
              "manifest_sha256": digest(args.manifest), "base_unet_sha256": base,
              "initial_adapters": {group: digest(getattr(args, group)) for group in groups if getattr(args, group)},
              "samples": {split: [row["id"] for row in values] for split, values in rows.items()}, "development": []}
    memory = MemoryBudget(torch.cuda.get_device_properties(0).total_memory)
    start_time = perf_counter()
    try:
        with memory:
            flattened = rows["train"] + rows["dev"]
            phrases = {item.phrase for row in flattened for item in groundings(row)} if stage in "AC" else set()
            prompts = {row["prompt"] for row in flattened}
            with memory.measure("text_embeddings"):
                text = encode_text(args.sdxl, sorted(prompts | phrases))
                phrase_embeddings = {phrase: text[phrase][1] for phrase in phrases}
                text = {prompt: text[prompt] for prompt in prompts}
            with memory.measure("image_latents"):
                latents = image_latents(root, rows, args.sdxl, args.size, dtype)
            scheduler = DDPMScheduler.from_pretrained(args.sdxl, subfolder="scheduler", local_files_only=True)
            if scheduler.config.prediction_type not in {"epsilon", "v_prediction"}:
                raise ValueError(f"Unsupported diffusion target {scheduler.config.prediction_type!r}.")
            with memory.measure("adapter_initialization"):
                unet = UNet2DConditionModel.from_pretrained(args.sdxl, subfolder="unet", variant="fp16",
                                                           torch_dtype=dtype, local_files_only=True, use_safetensors=True)
                adapters = Adapters(unet, groups)
                for group in groups:
                    checkpoint = getattr(args, group)
                    if checkpoint is not None:
                        adapters.load(group, checkpoint, base)
                parameters = adapters.train_groups(groups)
                unet.enable_gradient_checkpointing()
                unet.to("cuda")
                optimizer = torch.optim.AdamW(parameters, lr=args.lr)
                scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
                time_ids = torch.tensor([[height, width, 0, 0, height, width]], device="cuda", dtype=dtype)
                report["trainable_parameters"] = sum(param.numel() for param in parameters)

            def loss(row, generator, rng=None):
                entries, condition = load_example(root, row, stage, rng=rng)
                z = latents[row["id"]].to("cuda", torch.float32)
                context, pooled = (value.to("cuda", dtype) for value in text[row["prompt"]])
                t = torch.randint(scheduler.config.num_train_timesteps, (1,), device="cuda", generator=generator)
                noise = torch.randn(z.shape, device="cuda", generator=generator)
                noisy = scheduler.add_noise(z, noise, t).to(dtype)
                expected = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(z, noise, t)
                grounding = grounding_kwargs([entries], phrase_embeddings)
                dense = geometry_tensors(condition) if condition is not None else None
                with torch.autocast("cuda", dtype=dtype), adapters.geometry(dense):
                    prediction = unet(noisy, t, context, added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                                      cross_attention_kwargs=grounding, return_dict=False)[0]
                error = (prediction.float() - expected).square()
                if condition is None:
                    return error.mean()
                known = torch.from_numpy(condition.observation.known).to("cuda", torch.float32)[None, None]
                weights = 1 - .5 * F.interpolate(known, size=z.shape[-2:], mode="area")
                return (error * weights).sum() / (weights.sum() * z.shape[1])

            @torch.no_grad()
            def validate(step, recent):
                unet.eval()
                with memory.measure(f"development_{step}"):
                    generator = torch.Generator(device="cuda").manual_seed(args.seed + 1)
                    score = float(np.mean([float(loss(row, generator)) for row in rows["dev"]]))
                if not np.isfinite(score):
                    raise RuntimeError("Non-finite development loss.")
                report["development"].append({"step": step, "noise_mse": score, "training_noise_mse": recent})
                unet.train()
                return score

            validate(0, None)
            best = float("inf")
            generator = torch.Generator(device="cuda").manual_seed(args.seed)
            rng = np.random.default_rng(args.seed)
            order = iter(())
            first = 1
            for end in (*range(args.interval, args.steps, args.interval), args.steps):
                recent = []
                with memory.measure(f"fit_{first}_{end}"):
                    for step in range(first, end + 1):
                        index = next(order, None)
                        if index is None:
                            order = iter(rng.permutation(len(rows["train"])))
                            index = next(order)
                        error = loss(rows["train"][index], generator, rng)
                        scaler.scale(error).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=dtype == torch.bfloat16)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        recent.append(float(error.detach()))
                score = validate(end, float(np.mean(recent)))
                if score < best:
                    best = score
                    save_selected(adapters, groups, output, base, end)
                    report["selected_step"] = end
                write_report(output / "training.json", report)
                print(f"Stage {stage}, step {end}: dev noise MSE {score:.5f}", flush=True)
                first = end + 1
        report["status"] = "completed"
        report["adapter_sha256"] = {group: digest(output / "best" / f"{group}.safetensors") for group in groups}
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report.update(vram=memory.report(), seconds=perf_counter() - start_time)
        write_report(output / "training.json", report)

"""Train and compare the four-channel SDXL inpainting LoRA on prepared view pairs."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import gc
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, CFG, STEPS, STRENGTH, save_rgb
from .completion_geometry import depth_tolerance
from .geometry import Camera, fit_depth, interior
from .re10k import CapturedPose, estimate_one
from .replica_source import read_photo


SEED = 378040
RANK = 8
LR = 1e-4
NEGATIVE = "people, text, watermark, warped perspective, distorted walls, fisheye"
ATTENTION = ("to_q", "to_k", "to_v", "to_out.0")
TARGET_PROFILES = {
    "attention": ATTENTION,
    "qkv-ffn": ("to_q", "to_k", "to_v", "ff.net.0.proj", "ff.net.2"),
}
ADAPTER_FILE = "pytorch_lora_weights.safetensors"


def pairs_from(root):
    manifest = json.loads((root / "pairs.json").read_text())
    rows = [row for row in manifest["pairs"] if "id" in row]
    if {row["split"] for row in rows} != {"train", "dev", "test"}:
        raise ValueError("Expected nonempty train, development and test pairs.")
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Duplicate pair IDs.")
    scenes = {split: {row["scene"] for row in rows if row["split"] == split} for split in ("train", "dev", "test")}
    if len(set.union(*scenes.values())) != sum(map(len, scenes.values())):
        raise ValueError("Train, development and test must be scene-disjoint.")
    return rows, tuple(manifest["size_px"])


def pair_directory(root, row):
    path = (root / row["id"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid pair directory for {row['id']}.")
    return path


def verify_pair(folder, row, names):
    for name in names:
        if digest(folder / name) != row["hashes"][name]:
            raise ValueError(f"Changed pair file: {folder / name}")


def load_inputs(folder):
    guide = cv2.cvtColor(read_photo(folder / "guide.png"), cv2.COLOR_BGR2RGB)
    edit = cv2.imread(str(folder / "edit.png"), cv2.IMREAD_GRAYSCALE)
    if edit is None or edit.shape != guide.shape[:2] or not np.isin(edit, (0, 255)).all():
        raise ValueError(f"Invalid binary edit mask: {folder}")
    return guide, edit > 0


def release_cuda():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def encode_text(model, prompts):
    import torch
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    results = [dict(), dict()]
    pooled = {}
    for i, encoder_type in enumerate((CLIPTextModel, CLIPTextModelWithProjection)):
        suffix = "_2" if i else ""
        tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer" + suffix, local_files_only=True)
        encoder = encoder_type.from_pretrained(model, subfolder="text_encoder" + suffix, variant="fp16",
                                               torch_dtype=torch.float16, local_files_only=True).eval().to("cuda")
        with torch.no_grad():
            for prompt in prompts:
                ids = tokenizer(prompt, padding="max_length", truncation=True,
                                max_length=tokenizer.model_max_length, return_tensors="pt").input_ids
                output = encoder(ids.to("cuda"), output_hidden_states=True)
                results[i][prompt] = output.hidden_states[-2].cpu()
                if i:
                    pooled[prompt] = output.text_embeds.cpu()
        del encoder
        release_cuda()
    return {key: (torch.cat((results[0][key], results[1][key]), dim=-1), pooled[key]) for key in prompts}


def cache_latents(root, rows, model, memory):
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL

    with memory.measure("encode_prompts"):
        text = encode_text(model, sorted({row["prompt"] for row in rows}))
    cached = {"train": [], "dev": []}
    with memory.measure("encode_pixels"):
        vae = AutoencoderKL.from_pretrained(model, subfolder="vae", variant="fp16", torch_dtype=torch.float32,
                                            local_files_only=True).eval().to("cuda")
        with torch.no_grad():
            for row in rows:
                folder = pair_directory(root, row)
                verify_pair(folder, row, ("guide.png", "edit.png", "target.png"))
                guide, edit = load_inputs(folder)
                target = cv2.cvtColor(read_photo(folder / "target.png"), cv2.COLOR_BGR2RGB)
                images = torch.from_numpy(np.stack((target, guide))).permute(0, 3, 1, 2)
                z = vae.encode(images.to("cuda", dtype=torch.float32) / 127.5 - 1).latent_dist.mode()
                z = (z * vae.config.scaling_factor).to("cpu", dtype=torch.float16)
                mask = torch.from_numpy(edit.astype(np.float32))[None, None]
                # Match the four-channel inference pipeline's latent mask.
                mask = F.interpolate(mask, size=z.shape[-2:], mode="nearest")
                if not 0 < mask.sum() < mask.numel():
                    raise ValueError(f"Pair has no preserved or editable latent cells: {row['id']}")
                inside_seam = mask * F.max_pool2d(1 - mask, kernel_size=3, stride=1, padding=1)
                cached[row["split"]].append((z, mask, mask * (1 + .5 * inside_seam), text[row["prompt"]]))
        del vae
        release_cuda()
    return cached


def noise_loss(unet, scheduler, example, time_ids, generator, timestep=None):
    import torch

    z, mask, weights, conditioning = example
    z = z.to("cuda", dtype=torch.float32)
    mask, weights = mask.to("cuda"), weights.to("cuda")
    prompt, pooled = (tensor.to("cuda", dtype=unet.dtype) for tensor in conditioning)
    if timestep is None:
        t = torch.randint(scheduler.config.num_train_timesteps, (1,), device="cuda", generator=generator)
    else:
        t = torch.tensor([timestep], device="cuda", dtype=torch.long)
    noise = torch.randn(z[:1].shape, dtype=z.dtype, device="cuda", generator=generator)
    target_noisy, guide_noisy = scheduler.add_noise(z, noise.expand_as(z), t).chunk(2)
    model_input = (target_noisy * mask + guide_noisy * (1 - mask)).to(unet.dtype)
    predicted = unet(model_input, t, prompt, added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                     return_dict=False)[0]
    return ((predicted.float() - noise).square() * weights).sum() / (weights.sum() * z.shape[1])


def development_loss(unet, scheduler, examples, time_ids):
    import torch

    unet.eval()
    scores = []
    with torch.no_grad():
        for index, item in enumerate(examples):
            rng = torch.Generator(device="cuda").manual_seed(SEED + index)
            t = (200, 400, 599)[index % 3]
            scores.append(float(noise_loss(unet, scheduler, item, time_ids, rng, t)))
    unet.train()
    return float(np.mean(scores))


def save_adapter(unet, folder):
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionXLPipeline.save_lora_weights(folder, unet_lora_layers=state, safe_serialization=True)


def learning_rate_at(step, warmup_steps):
    return LR * min(1.0, step / warmup_steps) if warmup_steps else LR


def train(root, model, output, steps, interval, *, warmup_steps=0, probe_steps=(), save_final=False,
          target_profile="attention", frozen_offload_mib=0):
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig
    from .cuda import MemoryBudget

    if not 0 < interval <= steps:
        raise ValueError("Expected a positive training and development interval.")
    if not 0 <= warmup_steps < steps:
        raise ValueError("Warmup must be nonnegative and shorter than training.")
    if any(not 0 < step <= steps for step in probe_steps):
        raise ValueError("Development probe steps must be inside the training run.")
    target_modules = TARGET_PROFILES[target_profile]
    checkpoints = sorted({*range(interval, steps, interval), *probe_steps, steps})
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    rows, (width, height) = pairs_from(root)
    train_rows = [row for row in rows if row["split"] != "test"]
    output.mkdir(parents=True, exist_ok=False)
    progress, updates = [], []
    settings = {"seed": SEED, "rank": RANK, "learning_rate": LR, "warmup_steps": warmup_steps,
                "learning_rate_schedule": "linear_warmup_then_constant" if warmup_steps else "constant",
                "size_px": [width, height],
                "steps": steps, "development_interval": interval, "effective_batch_size": 1,
                "development_checkpoints": checkpoints,
                "target_profile": target_profile, "target_modules": target_modules, "training_unet_dtype": "bfloat16",
                "frozen_offload_mib": frozen_offload_mib,
                "latent_posterior": "mode", "seam_weight": 1.5, "manifest_sha256": digest(root / "pairs.json"),
                "train_pairs": sum(row["split"] == "train" for row in train_rows),
                "development_pairs": sum(row["split"] == "dev" for row in train_rows)}
    model_name = model.name
    report = {"status": "running", "model": model_name, "settings": settings,
              "development": progress, "updates": updates}
    write_report(output / "training.json", report)
    begin = perf_counter()
    with MemoryBudget(BUDGET) as memory:
        cached = cache_latents(root, train_rows, model, memory)
        scheduler = DDPMScheduler.from_pretrained(model, subfolder="scheduler", local_files_only=True)
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError("This LoRA protocol expects epsilon prediction.")
        with memory.measure("load_unet_lora"):
            unet = UNet2DConditionModel.from_pretrained(
                model, subfolder="unet", variant="fp16", torch_dtype=torch.bfloat16, local_files_only=True)
            if unet.config.in_channels != 4:
                raise ValueError("Expected the four-channel SDXL Base U-Net.")
            expected = {
                name for name, layer in unet.named_modules()
                if isinstance(layer, torch.nn.Linear) and any(name.endswith("." + suffix) for suffix in target_modules)
            }
            unet.requires_grad_(False)
            unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=list(target_modules),
                                       init_lora_weights="gaussian"))
            adapted = {name: layer for name, layer in unet.named_modules() if hasattr(layer, "lora_A")}
            counts = {suffix: sum(name.endswith("." + suffix) for name in adapted) for suffix in target_modules}
            if (set(adapted) != expected or not all(counts.values())
                    or any(layer.lora_A["default"].out_features != RANK
                           or layer.lora_B["default"].in_features != RANK for layer in adapted.values())):
                raise ValueError("LoRA injection did not cover the requested linear layers at the fixed rank.")
            report["adapted_layers"] = counts
            if frozen_offload_mib:
                from .frozen_linear import offload_frozen_linears

                report["frozen_offload"] = offload_frozen_linears(unet, frozen_offload_mib)
            unet.enable_gradient_checkpointing()
            unet.to("cuda")
            trainable = {name: weight for name, weight in unet.named_parameters() if weight.requires_grad}
            if not trainable or any("lora_" not in name for name in trainable):
                raise ValueError("Expected only LoRA weights to be trainable.")
            for weight in trainable.values():
                weight.data = weight.data.float()
            weights = list(trainable.values())
            count = sum(weight.numel() for weight in weights)
            report["trainable_parameters"] = count
            report["total_unet_parameters"] = sum(weight.numel() for weight in unet.parameters())
            time_ids = torch.tensor([[height, width, 0, 0, height, width]], dtype=unet.dtype, device="cuda")
            optimizer = torch.optim.AdamW(weights, lr=LR, weight_decay=0.01, fused=True)
        with memory.measure("initial_development"):
            score = development_loss(unet, scheduler, cached["dev"], time_ids)
            if not np.isfinite(score):
                raise RuntimeError("Non-finite development loss.")
            progress.append({"step": 0, "development_noise_mse": score})
            print(f"step=0 dev_noise_mse={score:.6f} trainable={count}", flush=True)
        rng = np.random.default_rng(SEED)
        torch_rng = torch.Generator(device="cuda").manual_seed(SEED)
        indices = iter(())
        best = float("inf")
        training_ids = [row["id"] for row in train_rows if row["split"] == "train"]
        for start, last in zip([0, *checkpoints[:-1]], checkpoints, strict=True):
            with memory.measure(f"steps_{start+1}_{last}"):
                for step in range(start + 1, last + 1):
                    index = next(indices, None)
                    if index is None:
                        indices = iter(rng.permutation(len(cached["train"])))
                        index = next(indices)
                    loss = noise_loss(unet, scheduler, cached["train"][index], time_ids, torch_rng)
                    loss.backward()
                    norm = float(torch.nn.utils.clip_grad_norm_(weights, max_norm=1.0, error_if_nonfinite=True))
                    if step == 1:
                        report["first_gradient_l2"] = norm
                        if norm == 0.0:
                            raise RuntimeError("The first training batch produced zero adapter gradient.")
                    rate = learning_rate_at(step, warmup_steps)
                    optimizer.param_groups[0]["lr"] = rate
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    updates.append({"step": step, "pair": training_ids[index], "learning_rate": rate,
                                    "noise_mse": float(loss.detach()), "gradient_l2": norm})
                    if step % 25 == 0 or step in (1, warmup_steps):
                        recent = np.mean([row["noise_mse"] for row in updates[-25:]])
                        print(f"step={step} lr={rate:.8f} train_noise_mse={recent:.6f} grad_l2={norm:.6f}", flush=True)
            with memory.measure(f"development_{last}"):
                score = development_loss(unet, scheduler, cached["dev"], time_ids)
                if not np.isfinite(score):
                    raise RuntimeError("Non-finite development loss.")
                progress.append({"step": last, "development_noise_mse": score,
                                 "training_noise_mse": float(np.mean([row["noise_mse"] for row in updates[start:last]]))})
                if score < best:
                    best = score
                    save_adapter(unet, output / "adapter")
                    report["selected_step"] = last
                print(f"step={last} dev_noise_mse={score:.6f} selected={report['selected_step']}", flush=True)
            report["vram"] = memory.report()
            write_report(output / "training.json", report)
        if save_final:
            save_adapter(unet, output / "final-adapter")
            report["final_adapter_sha256"] = digest(output / "final-adapter" / ADAPTER_FILE)
        del optimizer, unet, trainable, weights
        release_cuda()
    report.update({"status": "completed", "vram": memory.report(), "seconds": perf_counter() - begin,
                   "adapter_sha256": digest(output / "adapter" / ADAPTER_FILE)})
    write_report(output / "training.json", report)


def activate_adapter(pipe, adapter):
    pipe.load_lora_weights(str(adapter), weight_name=ADAPTER_FILE, local_files_only=True, adapter_name="worldgen")
    pipe.set_adapters("worldgen", adapter_weights=1.0)
    if pipe.get_active_adapters() != ["worldgen"]:
        raise RuntimeError("The saved LoRA is not active.")


def run_inpaint(root, rows, output, model, adapter, arm, seeds, size, memory, *, frozen_offload_mib=0):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image

    with memory.measure(f"{arm}_load"):
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            model, variant="fp16", torch_dtype=torch.float16, local_files_only=True, add_watermarker=False)
        if pipe.unet.config.in_channels != 4:
            raise ValueError("Expected four-channel SDXL Base inference.")
        if adapter:
            activate_adapter(pipe, adapter)
        if frozen_offload_mib:
            from .frozen_linear import offload_frozen_linears

            offload_frozen_linears(pipe.unet.requires_grad_(False), frozen_offload_mib)
        pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
    scores = []
    for row in rows:
        folder = pair_directory(root, row)
        verify_pair(folder, row, ("guide.png", "edit.png"))
        guide, edit = load_inputs(folder)
        for seed in seeds:
            calls = 0
            first_timestep = None

            def count_step(_pipe, _index, timestep, values):
                nonlocal calls, first_timestep
                if calls == 0:
                    first_timestep = float(timestep)
                calls += 1
                return values

            key = f"{arm}/{row['scene']}/{row['target']}/{seed}"
            with memory.measure(key):
                result = pipe(prompt=row["prompt"], negative_prompt=NEGATIVE, image=Image.fromarray(guide),
                              mask_image=Image.fromarray(edit.astype(np.uint8)*255), width=size[0], height=size[1],
                              strength=STRENGTH, guidance_scale=CFG, num_inference_steps=STEPS,
                              generator=torch.Generator(device="cpu").manual_seed(seed),
                              callback_on_step_end=count_step)
                rgb = np.asarray(result.images[0]).copy()
            path = output / row["id"] / f"{arm}-{seed}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_rgb(path, rgb)
            scores.append({"id": row["id"], "scene": row["scene"], "arm": arm, "seed": seed,
                           "file": str(path.relative_to(output)), "unet_calls": calls,
                           "first_timestep": first_timestep, "scheduler": type(pipe.scheduler).__name__,
                           "seconds": memory.stages[key]["seconds"], "sha256": digest(path)})
            print(f"{key} {calls} steps {scores[-1]['seconds']:.2f}s", flush=True)
    del pipe
    release_cuda()
    return scores


def masked_rgb(image, target, mask):
    if not mask.any():
        return None
    residual = (image[mask].astype(np.float32) - target[mask].astype(np.float32)) / 255
    return {"rays": int(mask.sum()), "mae": float(np.abs(residual).mean()),
            "psnr_db": float(-10 * np.log10(max(1e-12, np.square(residual).mean())))}


def masked_depth(estimate, target, mask, *, relative=False):
    valid_target = mask & (target > .03) & np.isfinite(target)
    valid = valid_target & (estimate > .03) & np.isfinite(estimate)
    error = np.abs(estimate[valid] - target[valid])
    if relative:
        ratio = error / target[valid]
        return {"target_rays": int(valid_target.sum()), "valid_rays": int(valid.sum()),
                "relative_mae": float(ratio.mean()) if valid.any() else None,
                "relative_median": float(np.median(ratio)) if valid.any() else None,
                "within_10_percent": float((ratio <= .10).sum() / valid_target.sum()) if valid_target.any() else None}
    return {"target_rays": int(valid_target.sum()), "valid_rays": int(valid.sum()),
            "mae_m": float(error.mean()) if valid.any() else None,
            "depth_within_tolerance": float((error <= depth_tolerance(target[valid])).sum() / valid_target.sum())
            if valid_target.any() else None}


def assess(root, output, rows, scores, da3, memory):
    from depth_anything_3.api import DepthAnything3

    lookup = {row["id"]: row for row in rows}
    with memory.measure("evaluation_da3_load"):
        model = DepthAnything3.from_pretrained(da3).eval().to("cuda")
    for score in scores:
        row = lookup[score["id"]]
        folder = pair_directory(root, row)
        verify_pair(folder, row, ("target.png",))
        guide, edit = load_inputs(folder)
        actual = cv2.cvtColor(read_photo(folder / "target.png"), cv2.COLOR_BGR2RGB)
        candidate = cv2.cvtColor(read_photo(output / score["file"]), cv2.COLOR_BGR2RGB)
        inner = cv2.distanceTransform(edit.astype(np.uint8), cv2.DIST_L2, 5)
        band = (inner > 0) & (inner <= 8)
        score["rgb"] = {name: masked_rgb(candidate, actual, mask) for name, mask in
                        (("edited", edit), ("seam", band), ("preserved", ~edit))}
        score["preserved_guide_rgb"] = masked_rgb(candidate, guide, ~edit)
        record = row["target_camera"]
        camera = Camera(CapturedPose(np.array(record["center_m"])), np.array(record["intrinsic"]),
                        candidate.shape[1], candidate.shape[0], np.array(record["world_to_camera_m"]))
        with memory.measure(f"da3/{score['arm']}/{row['scene']}/{row['target']}/{score['seed']}"):
            raw = estimate_one(model, candidate, camera)
        if "geometry.npz" in row["hashes"]:
            verify_pair(folder, row, ("geometry.npz",))
        with np.load(folder / "geometry.npz", allow_pickle=False) as arrays:
            reference, truth = arrays["reference_depth"], arrays["target_depth"]
        try:
            depth, calibration = fit_depth(raw, reference, ~edit)
        except ValueError as error:
            score["depth_calibration_error"] = str(error)
            continue
        score["depth_calibration"] = calibration
        sparse = row.get("target_depth_kind") == "triangulated_sparse"
        seam = band if sparse else band & interior(truth)
        score["depth"] = {name: masked_depth(depth, truth, mask, relative=sparse) for name, mask in
                          (("edited", edit), ("seam", seam), ("preserved", ~edit))}
    del model
    release_cuda()


def evaluate(root, model, da3, adapter, output, seeds, *, baseline_adapter=None, frozen_offload_mib=0):
    from .cuda import MemoryBudget

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct paired evaluation seeds.")
    cv2.setNumThreads(1)
    adapter_digest = digest(adapter / ADAPTER_FILE)
    control, treatment = ("no_warmup", "warmup") if baseline_adapter else ("base", "lora")
    rows, size = pairs_from(root)
    rows = [row for row in rows if row["split"] == "test"]
    output.mkdir(parents=True, exist_ok=False)
    with MemoryBudget(BUDGET) as memory:
        reference_scores = run_inpaint(root, rows, output, model, baseline_adapter, control, seeds, size, memory,
                                      frozen_offload_mib=frozen_offload_mib)
        write_report(output / f"{control}-inference.json", reference_scores)
        treatment_scores = run_inpaint(root, rows, output, model, adapter, treatment, seeds, size, memory,
                                      frozen_offload_mib=frozen_offload_mib)
        write_report(output / f"{treatment}-inference.json", treatment_scores)
        scores = reference_scores + treatment_scores
        base = {(row["id"], row["seed"]): row for row in reference_scores}
        changed = sum(row["sha256"] != base[row["id"], row["seed"]]["sha256"] for row in treatment_scores)
        if not baseline_adapter and not changed:
            raise RuntimeError("Reloaded LoRA had no effect on any paired image.")
        sampling = ("unet_calls", "first_timestep", "scheduler")
        if any(row[key] != base[row["id"], row["seed"]][key] for row in scores for key in sampling):
            raise RuntimeError("Evaluation arms used different denoising budgets.")
        assess(root, output, rows, scores, da3, memory)
    report = {"status": "completed", "size_px": size, "seeds": seeds, "strength": STRENGTH, "steps": STEPS,
              "cfg": CFG, "negative_prompt": NEGATIVE, "frozen_offload_mib": frozen_offload_mib,
              "manifest_sha256": digest(root / "pairs.json"),
              "adapter_sha256": adapter_digest,
              "pairs": rows, "evaluations": scores, "vram": memory.report()}
    if baseline_adapter:
        report.update(baseline_adapter_sha256=digest(baseline_adapter / ADAPTER_FILE), changed_images=changed)
    write_report(output / "evaluation.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("pairs", type=Path)
        command.add_argument("--sdxl", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--frozen-offload-mib", type=int, default=0)
        if name == "train":
            command.add_argument("--steps", type=int, default=300)
            command.add_argument("--development-interval", type=int, default=100)
            command.add_argument("--warmup-steps", type=int, default=0)
            command.add_argument("--development-probes", nargs="*", type=int, default=())
            command.add_argument("--save-final", action="store_true")
            command.add_argument("--target-profile", choices=TARGET_PROFILES, default="attention")
        else:
            command.add_argument("--da3", type=Path, required=True)
            command.add_argument("--adapter", type=Path, required=True)
            command.add_argument("--baseline-adapter", type=Path)
            command.add_argument("--seeds", nargs="+", type=int, default=(378041, 378042))
    args = parser.parse_args()
    if args.command == "train":
        train(args.pairs, args.sdxl, args.output, args.steps, args.development_interval,
              warmup_steps=args.warmup_steps, probe_steps=args.development_probes, save_final=args.save_final,
              target_profile=args.target_profile, frozen_offload_mib=args.frozen_offload_mib)
    else:
        evaluate(args.pairs, args.sdxl, args.da3, args.adapter, args.output, args.seeds,
                 baseline_adapter=args.baseline_adapter, frozen_offload_mib=args.frozen_offload_mib)


if __name__ == "__main__":
    main()

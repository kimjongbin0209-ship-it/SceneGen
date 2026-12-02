"""Train the team LCM-LoRA on protected, guided SDXL latent pairs."""

import argparse
from pathlib import Path
import random
from time import perf_counter

from diffusers import DDPMScheduler, UNet2DConditionModel
import torch

import distill_lora as lora
from lcm_sampling import PanoramaPrediction, consistency_prediction, sigma_from_alpha, training_times
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
from compare import read
from train_distillation import SEED, checkpoint, load_examples


ACCUMULATION = 4
GUIDANCE = 5.45


@torch.no_grad()
def teacher_pair(unet, adapters, record, tensors, alphas, time, noise_seed):
    schedule = record["schedule"]
    original_time = schedule["start_timestep"]
    earlier = 799 if time == original_time else max(0, int(time) - 20)
    sigma = schedule["start_sigma"] if time == original_time else float(sigma_from_alpha(alphas[int(time)]))
    previous_sigma = float(sigma_from_alpha(alphas[earlier]))
    guide, mask, original_noise, terminal, embedding, pooled = (
        tensors[key].to("cuda") for key in ("guide", "edit", "noise", "state_19", "embedding", "pooled")
    )
    predict = PanoramaPrediction(unet, record["resolution_px"], record["tile_px"],
                                 record["vae_scale"], embedding, pooled)
    noise = torch.randn(terminal.shape, generator=torch.Generator("cpu").manual_seed(noise_seed),
                        dtype=torch.float32).to("cuda")
    state = torch.where(mask, terminal + sigma * noise, guide + sigma * original_noise)
    with lora.use(adapters, "base"):
        clean, _, _ = predict(state, sigma, time, GUIDANCE)
    teacher_epsilon = (state - clean) / sigma
    previous = torch.where(mask, clean + previous_sigma * teacher_epsilon,
                           guide + previous_sigma * original_noise)
    if earlier == 0:
        target = previous / (1 + previous_sigma**2)**0.5
    else:
        clean, vp, _ = predict(previous, previous_sigma, earlier, None)
        target = consistency_prediction(vp, earlier, clean)
    return predict, state, sigma, target, mask, earlier


def residual(predict, state, sigma, time, target):
    clean, vp, _ = predict(state, sigma, time, None)
    return consistency_prediction(vp, time, clean).float() - target.float()


def masked_loss(error, mask, delta):
    squared = error.square()
    if delta is not None:
        # Algebraically equal to 2*delta^2*(sqrt(1+(error/delta)^2)-1).
        squared = 2 * squared / ((1 + squared / delta**2).sqrt() + 1)
    return (squared * mask).sum() / (error.shape[1] * mask.sum())


@torch.no_grad()
def calibrate(unet, adapters, rows, alphas, times):
    by_family = {}
    for record, tensors in rows:
        by_family.setdefault(record["family"], (record, tensors))
    magnitudes = []
    for family, (record, tensors) in enumerate(by_family.values()):
        for level in range(4):
            time = times[int((level + 0.5) * len(times) / 4)]
            pair = teacher_pair(unet, adapters, record, tensors, alphas, time, SEED + 1000 + family * 4 + level)
            predict, state, sigma, target, mask, _ = pair
            error = residual(predict, state, sigma, time, target)
            magnitudes.append(error.abs().masked_select(mask).cpu())
    return max(1e-3, float(torch.quantile(torch.cat(magnitudes), 0.75)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sdxl", "output", "fork"):
        parser.add_argument("--" + key, required=key != "fork", type=Path)
    parser.add_argument("--loss", choices=("mse", "huber"), required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--save-fork", type=int)
    args = parser.parse_args()
    if (args.loss == "huber") != (args.fork is not None):
        parser.error("The Pseudo-Huber control starts from the common MSE checkpoint.")
    if args.save_fork is not None and not 0 < args.save_fork < args.updates:
        parser.error("The shared fork must precede the final update.")
    started = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, manifest = load_examples(args.cache, "train")
    if len(rows) != 32:
        raise ValueError("This study needs the complete, approved 32-example training split.")
    scheduler = DDPMScheduler.from_pretrained(args.sdxl, subfolder="scheduler", local_files_only=True)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("The LCM training target expects the SDXL Base epsilon checkpoint.")
    alphas = scheduler.alphas_cumprod
    times = training_times(rows[0][0]["schedule"]["start_timestep"], len(alphas))
    settings = {
        "objective": "lcm-" + args.loss, "updates": args.updates, "rank": lora.RANK,
        "seed": SEED, "accumulation": ACCUMULATION, "teacher_guidance": GUIDANCE,
        "learning_rate": 1e-4, "manifest_sha256": manifest,
        "phase_start_sha256": checksum(args.fork) if args.fork else None,
        "training_timesteps": times,
    }
    record_path = args.output / "training.json"
    state_path = args.output / "checkpoint.pt"
    report = {"status": "running", "settings": settings, "updates": []}
    if record_path.exists():
        report = read(record_path)
        if report["settings"] != settings:
            raise ValueError("Cannot resume LCM with changed settings.")
        if report["status"] == "completed":
            if checksum(args.output / "adapter.safetensors") != report["adapter_sha256"]:
                raise ValueError("The stored adapter changed.")
            return
    write_record(record_path, report)
    delta = report.get("huber_delta")
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_frozen_unet"):
            unet = UNet2DConditionModel.from_pretrained(
                args.sdxl, subfolder="unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
            ).to("cuda")
            adapters = lora.install(unet)
            parameters = lora.parameters(adapters)
            unet.enable_gradient_checkpointing()
            unet.train()
            optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=.01, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
            initial = 0
            source = state_path if state_path.exists() else args.fork
            if source:
                saved = torch.load(source, map_location="cpu", weights_only=True)
                if saved["provenance"]["manifest_sha256"] != manifest:
                    raise ValueError("LCM checkpoint uses a different training split.")
                if source == args.fork and saved["provenance"]["objective"] != "lcm-mse":
                    raise ValueError("The fork must come from the paired LCM MSE run.")
                initial = saved["step"]
                lora.restore(adapters, saved["weights"])
                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
            report.setdefault("start_step", initial)
            report["trainable_parameters"] = sum(parameter.numel() for parameter in parameters)
            report["updates"] = [row for row in report["updates"] if row["step"] <= initial]

        if args.loss == "huber" and delta is None:
            with meter.measure("huber_calibration"):
                delta = calibrate(unet, adapters, rows, alphas, times)
            report["huber_delta"] = delta
            write_record(record_path, report)

        with meter.measure("training"):
            for step in range(initial + 1, args.updates + 1):
                start = perf_counter()
                rng = random.Random(SEED + step)
                optimizer.zero_grad(set_to_none=True)
                losses, pairs, teacher_calls, target_calls = [], [], 0, 0
                for _ in range(ACCUMULATION):
                    record, tensors = rows[rng.randrange(len(rows))]
                    time = times[rng.randrange(len(times))]
                    predict, state, sigma, target, mask, earlier = teacher_pair(
                        unet, adapters, record, tensors, alphas, time, rng.getrandbits(63),
                    )
                    error = residual(predict, state, sigma, time, target)
                    loss = masked_loss(error, mask, delta)
                    scaler.scale(loss / ACCUMULATION).backward()
                    losses.append(float(loss.detach()))
                    pairs.append([time, earlier])
                    teacher_calls += 2
                    target_calls += 2 if earlier else 0
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
                if (step == initial + 1 and norm <= 0) or not all(torch.isfinite(torch.tensor(losses))):
                    raise RuntimeError("LCM update did not give a finite loss and nonzero initial gradient.")
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize()
                row = {"step": step, "loss": sum(losses) / ACCUMULATION, "gradient_l2": norm,
                       "seconds": perf_counter() - start, "time_pairs": pairs,
                       "unet_calls": {"student": 2 * ACCUMULATION, "base_teacher": teacher_calls,
                                      "stop_gradient_target": target_calls}}
                report["updates"].append(row)
                if step in {initial + 1, args.updates} or step % 10 == 0:
                    report["vram"] = meter.report()
                    write_record(record_path, report)
                    print(f"LCM {args.loss} {step}/{args.updates} loss={row['loss']:.6f} "
                          f"grad={norm:.6f} sec/update={row['seconds']:.2f}", flush=True)
                if step % 50 == 0 or step in (args.save_fork, args.updates):
                    checkpoint(state_path, adapters, optimizer, scaler, step, False, settings)
                    if step == args.save_fork:
                        checkpoint(args.output / "fork.pt", adapters, optimizer, scaler, step, False, settings)
        lora.save(adapters, args.output / "adapter.safetensors")
    report.update(
        status="completed", seconds=perf_counter() - started, vram=meter.report(),
        optimizer_seconds=sum(row["seconds"] for row in report["updates"]),
        adapter_sha256=checksum(args.output / "adapter.safetensors"),
    )
    write_record(record_path, report)


if __name__ == "__main__":
    main()

"""Train the SDXL Base team LCM-LoRA on its cached 30-step cylindrical panoramas."""

import argparse
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from diffusers import DDPMScheduler
import torch

import distill_lora as lora
from compare import read
from lcm_sampling import consistency_prediction, sigma_from_alpha, training_times
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
import synchronized_scene as native
from train_distillation import SEED, checkpoint, load_examples
from train_lcm import masked_loss
from train_six_steps import load_unet
from wider_lcm import STEPS, WideLCMPrediction, distilled_grid, sample, vp_state


ACCUMULATION = 4
LEARNING_RATE = 1e-4
BANK = 0


@torch.no_grad()
def teacher_pair(model, adapters, target, alphas, inference_times, time, sigma, noise_seed, guidance):
    previous_time = max(0, int(time) - len(alphas) // 50)
    previous_sigma = float(sigma_from_alpha(alphas[previous_time]))
    current_step = sum(t > time for t in inference_times)
    next_step = sum(t > previous_time for t in inference_times)
    noise = torch.randn(target.shape, generator=torch.Generator("cpu").manual_seed(noise_seed)).to(model.device)
    state = model.project(target + sigma * noise, sigma, current_step)
    normalized = vp_state(state, sigma)
    model_time = torch.tensor(time, device=model.device, dtype=torch.float32)
    with lora.use(adapters, "base"):
        clean, _ = model.fused_clean(state, normalized, sigma, model_time, guidance)
    epsilon = (state - clean) / sigma
    previous = model.project(clean + previous_sigma * epsilon, previous_sigma, next_step)
    previous_vp = vp_state(previous, previous_sigma)
    if previous_time == 0:
        target = previous_vp
    else:
        earlier = torch.tensor(previous_time, device=model.device, dtype=torch.float32)
        previous_clean, _ = model.fused_clean(previous, previous_vp, previous_sigma, earlier)
        target = consistency_prediction(previous_vp, previous_time, previous_clean)
    return state, normalized, model_time, target, model.active(next_step), previous_time


def accumulate(model, adapters, row, cfg, alphas, inference_times, time, sigma, noise_seed, scaler, delta):
    record, tensors = row
    model = WideLCMPrediction(model, cfg, tensors, record["vae_scale"])
    state, normalized, model_time, target, mask, previous_time = teacher_pair(
        model, adapters, tensors["terminal"].to(model.device),
        alphas, inference_times, time, sigma, noise_seed, cfg["guidance"],
    )
    clean, _ = model.fused_clean(state, normalized, sigma, model_time)
    clean.requires_grad_()
    error = consistency_prediction(normalized, time, clean) - target
    loss = masked_loss(error, mask, delta)
    direction, = torch.autograd.grad(scaler.scale(loss / ACCUMULATION), clean)
    # Replay the independent SDXL tiles so only one set of U-Net activations is live.
    for tile, (rows, cols, _, _, gain) in enumerate(model.grid):
        local = model.tile_clean(state, normalized, sigma, model_time, tile, None)
        local.backward(direction[..., rows, cols] * gain)
    return float(loss.detach()), previous_time


@torch.no_grad()
def evaluate(unet, rows, cfg, times, sigmas):
    scores = []
    for record, tensors in rows:
        model = WideLCMPrediction(unet, cfg, tensors, record["vae_scale"])
        terminal, _, _ = sample(model, times, sigmas, record["outpaint_seed"], BANK)
        target = tensors["terminal"].to(model.device)
        error = float(masked_loss(terminal - target, model.edit, None))
        scores.append({"id": record["id"], "terminal_mse": error})
    return {"mean_terminal_mse": mean(row["terminal_mse"] for row in scores), "examples": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "manifest", "settings", "sdxl", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--stop-after", type=int, required=True)
    parser.add_argument("--huber-delta", type=float, help="Optional Pseudo-Huber scale for a separate training run.")
    args = parser.parse_args()
    if args.stop_after < 1 or (args.huber_delta is not None and args.huber_delta <= 0):
        parser.error("Expected a positive optimizer horizon and, when supplied, Pseudo-Huber scale.")
    started = perf_counter()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    cache_report = args.cache / "cache-report.json"
    metadata = read(cache_report)
    train, train_hash = load_examples(args.cache, "train")
    dev, dev_hash = load_examples(args.cache, "dev")
    if (len(train) != 32 or len(dev) != 8 or train_hash != dev_hash or train_hash != checksum(args.manifest)
            or checksum(args.settings) != metadata["recipe_sha256"]
            or metadata["generator_sha256"] != checksum(Path(native.__file__))):
        raise ValueError("Expected the team 32/8 wider-motion cache.")
    cfg = metadata["canvas_settings"]
    if cfg["tiles"] != [3, 1] or cfg["far_strength"] != 1.:
        raise ValueError("Expected the three-tile wider-motion canvas.")

    scheduler = DDPMScheduler.from_pretrained(args.sdxl, subfolder="scheduler", local_files_only=True)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("SDXL Base's epsilon prediction is required.")
    alphas = scheduler.alphas_cumprod
    author_start = metadata["student_schedule"]
    start_t, start_sigma = author_start["start_timestep"], author_start["start_sigma"]
    times, sigmas = distilled_grid(alphas, start_t, start_sigma)
    pool = sorted(set(training_times(start_t, len(alphas))))
    training_sigmas = {time: start_sigma if time == start_t else float(sigma_from_alpha(alphas[int(time)]))
                       for time in pool}
    config = {
        "objective": "LCM-LoRA: DDIM teacher pair, stop-gradient online target, distilled CFG",
        "huber_delta": args.huber_delta, "seed": SEED, "rank": lora.RANK, "accumulation": ACCUMULATION,
        "learning_rate": LEARNING_RATE, "teacher_guidance": cfg["guidance"], "teacher_grid_stride": len(alphas) // 50,
        "training_times": pool, "timesteps": times, "sigmas": sigmas, "updates_per_panorama": STEPS,
        "tiles_per_update": 3, "renoise_bank": BANK, "manifest_sha256": train_hash,
        "teacher_cache_sha256": checksum(cache_report),
    }
    report_path = args.output / "training.json"
    state_path = args.output / "checkpoint.pt"
    adapter_path = args.output / "adapter.safetensors"
    report = read(report_path) if report_path.exists() else {"config": config, "updates": [], "development": {}}
    if report["config"] != config:
        raise ValueError("The saved LCM protocol differs from the requested one.")

    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_training_model"):
            unet, adapters = load_unet(args)
            params = lora.parameters(adapters)
            optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=.01, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
            initial = 0
            if state_path.exists():
                saved = torch.load(state_path, map_location="cpu", weights_only=True)
                initial = saved["step"]
                if saved["provenance"] != config:
                    raise ValueError("The optimizer checkpoint differs from the requested LCM protocol.")
                lora.restore(adapters, saved["weights"])
                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
                if initial > args.stop_after:
                    raise ValueError("The saved optimizer has already passed the requested horizon.")
            report["updates"] = [row for row in report["updates"] if row["step"] <= initial]

        if "0" not in report["development"]:
            with meter.measure("untrained_lcm_control"):
                report["development"]["0"] = evaluate(unet, dev, cfg, times, sigmas)
            write_record(report_path, report)

        with meter.measure("training"):
            for step in range(initial + 1, args.stop_after + 1):
                start = perf_counter()
                rng = random.Random(SEED + step)
                optimizer.zero_grad(set_to_none=True)
                losses, pairs, examples = [], [], []
                for _ in range(ACCUMULATION):
                    row = train[rng.randrange(len(train))]
                    time = pool[rng.randrange(len(pool))]
                    loss, earlier = accumulate(
                        unet, adapters, row, cfg, alphas, times, time, training_sigmas[time],
                        rng.getrandbits(63), scaler, args.huber_delta,
                    )
                    losses.append(loss)
                    pairs.append([time, earlier])
                    examples.append(row[0]["id"])
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
                if norm <= 0 or not torch.isfinite(torch.tensor(losses)).all():
                    raise RuntimeError("The LCM update requires finite loss and nonzero LoRA gradients.")
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize()
                item = {"step": step, "loss": mean(losses), "gradient_l2": norm, "time_pairs": pairs,
                        "examples": examples, "seconds": perf_counter() - start,
                        "unet_calls": {"teacher": 3 * ACCUMULATION,
                                       "target": 3 * sum(earlier > 0 for _, earlier in pairs),
                                       "student_value_and_backward_replay": 6 * ACCUMULATION}}
                report["updates"].append(item)
                if step in (1, 10, args.stop_after) or step % 10 == 0:
                    report["memory"] = meter.report()
                    write_record(report_path, report)
                    print(f"LCM {step}/{args.stop_after} loss={item['loss']:.6f} grad={norm:.6f} "
                          f"seconds={item['seconds']:.1f}", flush=True)
                if step == args.stop_after or step % 10 == 0:
                    checkpoint(state_path, adapters, optimizer, scaler, step, False, config)

        optimizer.zero_grad(set_to_none=True)
        with meter.measure("development"):
            report["development"][str(args.stop_after)] = evaluate(unet, dev, cfg, times, sigmas)
        lora.save(adapters, adapter_path)
    report.update(status="completed", completed_updates=args.stop_after, memory=meter.report(),
                  optimizer_seconds=sum(row["seconds"] for row in report["updates"]),
                  elapsed_seconds=perf_counter() - started, adapter_sha256=checksum(adapter_path))
    write_record(report_path, report)


if __name__ == "__main__":
    main()

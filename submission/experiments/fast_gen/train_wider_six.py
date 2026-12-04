"""Distill six-step Karras Euler on the same three-tile canvas as the native 30-step teacher."""

import argparse
from contextlib import contextmanager
import gc
from math import isfinite
from pathlib import Path
import random
from statistics import mean, median

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from cache_wider_teacher import STUDENT_UPDATES
from compare import read, rgb
import distill_lora as lora
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import nearest
from reconstruction.scene_io import checksum, write_record
from stage import instrument
import synchronized_scene as native
from train_distillation import SEED, load_examples
from train_rollout import calibrators, dot, norm
from train_six_steps import (
    ACCUMULATION, BLOCKS, CHECKS, LEARNING_RATE, RGB_RATIO, UPDATES, Canvas, decode_pixels,
    blend_decoder_tiles, decode_vae_tile, load_unet, load_vae, rgb_target, save_checkpoint, vae_tile_regions,
)


class WidePrediction:
    def __init__(self, unet, tensors, cfg, schedule, scale):
        self.unet = unet
        self.data = {key: tensor.to("cuda") for key, tensor in tensors.items()}
        self.sigmas = torch.tensor(schedule["active_sigmas"], dtype=torch.float32)
        self.device_sigmas = self.sigmas.to("cuda")
        self.timesteps = torch.tensor(schedule["active_timesteps"], device="cuda", dtype=torch.float32)
        self.guidance = cfg["guidance"]
        self.grid, (tile_w, tile_h) = native.tile_grid(cfg, self.data["guide"].shape, scale, "cuda")
        width, height = cfg["size_px"]
        self.time_ids = [torch.tensor([[height, width, top, left, tile_h, tile_w]], device="cuda",
                                      dtype=unet.dtype).repeat(2, 1) for _, _, top, left, _ in self.grid]

    def mse(self, first, second):
        mask = self.data["edit"]
        return ((first - second).square() * mask).sum() / (mask.sum() * first.shape[1])

    def predict_tile(self, state, step, tile):
        rows, cols, _, _, _ = self.grid[tile]
        normalized = state[..., rows, cols] / (self.sigmas[step] ** 2 + 1) ** 0.5
        latent = torch.cat((normalized, normalized)).to(self.unet.dtype)
        return self.unet(latent, self.timesteps[step], encoder_hidden_states=self.data["embedding"],
                         added_cond_kwargs={"text_embeds": self.data["pooled"], "time_ids": self.time_ids[tile]},
                         return_dict=False)[0].float()

    def project(self, state, step):
        reference = self.data["guide"] + self.device_sigmas[step] * self.data["noise"]
        return torch.where(self.data["edit"] & (self.data["first_active"] <= step), state, reference)

    def transition(self, state, step, tiles):
        sigma = self.sigmas[step]
        device_sigma = self.device_sigmas[step]
        height, width = state.shape[-2:]
        fusion = torch.zeros_like(state)
        for (rows, cols, _, _, gain), raw in zip(self.grid, tiles, strict=True):
            negative, positive = raw.chunk(2)
            epsilon = negative + self.guidance * (positive - negative)
            clean = state[..., rows, cols] - device_sigma * epsilon
            fusion = fusion + F.pad(gain * clean, (cols.start, width - cols.stop, rows.start, height - rows.stop))
        # Native crop fusion divides by a CUDA tensor before Diffusers Euler uses CPU scalars.
        epsilon = (state - fusion) / device_sigma
        clean = state - sigma * epsilon
        derivative = (state - clean) / sigma
        previous = state + derivative * (self.sigmas[step + 1] - sigma)
        return self.project(previous, step + 1)


@torch.no_grad()
def rollout(model):
    states = [model.data["initial"]]
    predictions = []
    for step in range(STUDENT_UPDATES):
        raw = [model.predict_tile(states[-1], step, tile) for tile in range(len(model.grid))]
        predictions.append(raw)
        states.append(model.transition(states[-1], step, raw))
    return states, predictions


def backward_rollout(model, states, predictions, params, incoming):
    """Propagate the endpoint VJP through Euler and replay one SDXL tile at a time."""
    gradients = [[torch.zeros_like(p) for p in params] for _ in incoming]
    for step in reversed(range(STUDENT_UPDATES)):
        state = states[step].detach().requires_grad_()
        outputs = [raw.detach().requires_grad_() for raw in predictions[step]]
        terminal = model.transition(state, step, outputs)
        vectors = [torch.autograd.grad(terminal, (state, *outputs), direction,
                                       retain_graph=i + 1 < len(incoming))
                   for i, direction in enumerate(incoming)]
        incoming = [vector[0] for vector in vectors]
        for tile in range(len(outputs)):
            raw = model.predict_tile(state, step, tile)
            for i, (vector, total) in enumerate(zip(vectors, gradients, strict=True)):
                state_grad, *updates = torch.autograd.grad(
                    raw, (state, *params), vector[tile + 1], retain_graph=i + 1 < len(vectors),
                )
                incoming[i].add_(state_grad)
                for gradient, update in zip(total, updates, strict=True):
                    gradient.add_(update)
    return gradients


def rgb_vjp(vae, terminal, canvas, target, scale_loss):
    """Differentiate the native blend, then replay one checkpointed VAE tile at a time."""
    scale = vae.config.scaling_factor
    z = terminal.detach() / scale
    regions = vae_tile_regions(vae, z.shape)
    with torch.no_grad():
        decoded = [[decode_vae_tile(vae, z[..., y, x]).requires_grad_() for y, x in row] for row in regions]
    pixels = (blend_decoder_tiles(vae, decoded) / 2 + 0.5).clamp(0, 1)
    loss = canvas.rgb_loss(pixels, target)
    directions = iter(torch.autograd.grad(scale_loss(loss), [tile for row in decoded for tile in row]))
    gradient = torch.zeros_like(z)
    for row in regions:
        for y, x in row:
            latent = z[..., y, x].detach().requires_grad_()
            tile = decode_vae_tile(vae, latent)
            direction, = torch.autograd.grad(tile, latent, next(directions))
            gradient[..., y, x].add_(direction)
    return float(loss.detach()), gradient / scale


@contextmanager
def decoder_only(unet):
    """Free SDXL U-Net device memory during VAE backpropagation."""
    unet.to("cpu")
    torch.cuda.empty_cache()
    try:
        yield
    finally:
        torch.cuda.empty_cache()
        unet.to("cuda")


def supervised_rollouts(unet, rows, metadata):
    rollouts = []
    for row in rows:
        model = make_prediction(unet, row, metadata)
        states, predictions = rollout(model)
        rollouts.append((model, states, predictions))
    return rollouts


def endpoint_vjps(model, terminal, vae, canvas, target, scale_loss, alpha, diagnose):
    final = terminal.detach().requires_grad_()
    mse = model.mse(final, model.data["terminal"])
    latent, = torch.autograd.grad(scale_loss(mse), final)
    rgb, image_gradient = rgb_vjp(vae, terminal, canvas, target,
                                  scale_loss if diagnose else lambda value: scale_loss(alpha * value))
    gradients = [latent, image_gradient] if diagnose else [latent + image_gradient]
    return float(mse.detach()), rgb, gradients


def make_prediction(unet, row, metadata):
    record, tensors = row
    return WidePrediction(unet, tensors, metadata["canvas_settings"], metadata["student_schedule"],
                          record["vae_scale"])


@torch.no_grad()
def evaluate(unet, vae, canvas, rows, bank, metadata):
    scores = []
    for row in rows:
        model = make_prediction(unet, row, metadata)
        states, _ = rollout(model)
        terminal = states[-1]
        scores.append({"id": row[0]["id"], "terminal_mse": float(model.mse(terminal, model.data["terminal"])),
                       "rgb_loss": float(canvas.rgb_loss(decode_pixels(vae, terminal), rgb_target(bank, row[0]["id"])))})
    return {"mean_terminal_mse": mean(row["terminal_mse"] for row in scores),
            "mean_rgb_loss": mean(row["rgb_loss"] for row in scores), "examples": scores}


def prepare(args, meter, output, unet, vae, canvas, params, train, dev, metadata):
    targets_path = output / "rgb-targets.safetensors"
    with meter.measure("rgb_targets"), torch.no_grad():
        bank = {}
        for record, tensors in train + dev:
            folder = args.cache / record["id"]
            if (checksum(folder / "panorama.png") != record["panorama_sha256"]
                    or checksum(folder / "anchor.png") != record["anchor_sha256"]
                    or record["focal"] != train[0][0]["focal"]
                    or not torch.equal(tensors["edit"], train[0][1]["edit"])
                    or not torch.equal(tensors["first_active"], train[0][1]["first_active"])):
                raise ValueError(f"The cache input or mask for {record['id']} changed.")
            pixels = decode_pixels(vae, tensors["terminal"].to("cuda"))
            for side, target in zip(BLOCKS, canvas.pool(pixels), strict=True):
                bank[f"{record['id']}.{side}"] = target.cpu().contiguous()
        sample, tensors = train[0]
        vae_parity = canvas.renderer_parity(vae, tensors["terminal"].to("cuda"),
                                            args.cache / sample["id"] / "panorama.png")
        save_file(bank, str(targets_path))
    gradients = []
    with meter.measure("gradient_calibration"):
        calibration_rows = calibrators(train)
        rollouts = supervised_rollouts(unet, calibration_rows, metadata)
        with decoder_only(unet):
            losses = [endpoint_vjps(model, states[-1], vae, canvas, rgb_target(bank, row[0]["id"]),
                                    lambda loss: loss * 64, 0., True)
                      for row, (model, states, raw) in zip(calibration_rows, rollouts, strict=True)]
        for row, (model, states, raw), (mse, rgb, incoming) in zip(calibration_rows, rollouts, losses, strict=True):
            first, second = backward_rollout(model, states, raw, params, incoming)
            norms = norm(first) / 64, norm(second) / 64
            if any(not isfinite(n) or n <= 0 for n in norms):
                raise ValueError("A calibration gradient is zero or nonfinite.")
            gradients.append({"id": row[0]["id"], "terminal_mse": mse, "rgb_loss": rgb,
                              "mse_norm": norms[0], "rgb_norm": norms[1]})
            print(f"Calibrated {row[0]['id']}: {norms[0]:.5f}, {norms[1]:.5f}", flush=True)
    weight = RGB_RATIO * median(row["mse_norm"] for row in gradients) / median(row["rgb_norm"] for row in gradients)
    with meter.measure("development_00"):
        development = evaluate(unet, vae, canvas, dev, bank, metadata)
    memory = meter.report()
    memory["torch_version"] = str(memory["torch_version"])
    return {"rgb_weight": weight, "rgb_targets_sha256": checksum(targets_path), "calibration_rows": gradients,
            "vae_parity": vae_parity, "initial_dev": development, "preparation_memory": memory}


def update(unet, vae, canvas, params, optimizer, scaler, batch, bank, alpha, step, metadata):
    optimizer.zero_grad(set_to_none=True)
    diagnose = step in CHECKS
    before = [p.detach().clone() for p in params] if step == 1 else None
    initial_scale = scaler.get_scale()

    def scale_loss(value):
        return scaler.scale(value / ACCUMULATION)

    mse_values, rgb_values = [], []
    totals = [[torch.zeros_like(p) for p in params] for _ in range(2 if diagnose else 1)]
    rollouts = supervised_rollouts(unet, batch, metadata)
    with decoder_only(unet):
        losses = [endpoint_vjps(model, states[-1], vae, canvas, rgb_target(bank, row[0]["id"]),
                                scale_loss, alpha, diagnose)
                  for row, (model, states, raw) in zip(batch, rollouts, strict=True)]
    for (model, states, raw), (mse, rgb, incoming) in zip(rollouts, losses, strict=True):
        effects = backward_rollout(model, states, raw, params, incoming)
        for total, effect in zip(totals, effects, strict=True):
            for grad, increment in zip(total, effect, strict=True):
                grad.add_(increment)
        mse_values.append(mse)
        rgb_values.append(rgb)
    if not all(isfinite(value) for value in mse_values + rgb_values):
        raise ValueError("The training loss is nonfinite.")
    metrics = {"terminal_mse": mean(mse_values), "rgb_loss": mean(rgb_values)}
    metrics["weighted_loss"] = metrics["terminal_mse"] + alpha * metrics["rgb_loss"]
    gradients = totals[0]
    if diagnose:
        auxiliary = totals[1]
        a, b = norm(gradients), norm(auxiliary)
        if any(not isfinite(n) or n <= 0 for n in (a, b)):
            raise ValueError("A loss gradient is zero or nonfinite.")
        metrics["loss_gradients"] = {"terminal_norm": a / initial_scale, "rgb_norm": b / initial_scale,
                                     "weighted_rgb_norm": alpha * b / initial_scale,
                                     "cosine": max(-1., min(1., dot(gradients, auxiliary) / (a * b)))}
        for grad, rgb_grad in zip(gradients, auxiliary, strict=True):
            grad.add_(rgb_grad, alpha=alpha)
    for parameter, gradient in zip(params, gradients, strict=True):
        parameter.grad = gradient
    scaler.unscale_(optimizer)
    size = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    if size <= 0:
        raise ValueError("The total gradient is zero.")
    scaler.step(optimizer)
    scaler.update()
    metrics.update(preclip_gradient_norm=size, loss_scale=initial_scale)
    if before is not None:
        size = norm([p.detach() - old for p, old in zip(params, before, strict=True)])
        if not isfinite(size) or size <= 0:
            raise ValueError("The first update must change the LoRA.")
        metrics["first_parameter_change_norm"] = size
    return metrics


def verify_deployment(args, sample, canvas, cfg, expected, output, adapter, schedule):
    record, tensors = sample
    scene = read(args.settings)["build"] | next(r for r in read(args.manifest)["examples"] if r["id"] == record["id"])
    settings = cfg | {"seed": record["outpaint_seed"]}
    anchor = rgb(args.cache / record["id"] / "anchor.png")
    _, _, distance, _ = native.panorama_input(
        anchor, *cfg["size_px"], cfg["context_rim_px"], record["focal"],
    )
    outside = nearest(distance > 0)[0]
    guide, noise, edit, first = (tensors[key].to("cuda") for key in ("guide", "noise", "edit", "first_active"))
    observed = []

    def trace(step, state, _epsilon, previous):
        if step == 0:
            observed.append(state.cpu())
        sigma = schedule["active_sigmas"][step + 1]
        observed.append(torch.where(edit & (first <= step + 1), previous, guide + sigma * noise).cpu())

    output.mkdir(parents=True, exist_ok=True)
    pipe = native.load_pipeline(args.sdxl, "cuda")
    with instrument(native, STUDENT_UPDATES, output, adapter=adapter, trace_step=trace):
        native.outpaint(pipe, scene, settings, canvas.guide, canvas.exact, outside)
    recorded = read(output / "schedule.json")
    if any(recorded[k] != schedule[k] for k in ("active_sigmas", "active_timesteps")):
        raise ValueError("Deployment used a different six-step schedule.")
    differences = []
    for value, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(value, reference, atol=2e-5, rtol=0)
        differences.append(float((value - reference).abs().max()))
    return {"id": record["id"], "trajectory_max_abs": differences, "schedule": recorded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("sdxl", "cache", "manifest", "settings", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--stop-after", type=int, choices=(1, 10, UPDATES), default=UPDATES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.__future__.set_swap_module_params_on_conversion(True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cache_report = args.cache / "cache-report.json"
    metadata = read(cache_report)
    train, train_hash = load_examples(args.cache, "train")
    dev, dev_hash = load_examples(args.cache, "dev")
    if (len(train) != 32 or len(dev) != 8 or train_hash != dev_hash or train_hash != checksum(args.manifest)
            or checksum(args.settings) != metadata["recipe_sha256"]
            or metadata["generator_sha256"] != checksum(Path(native.__file__))):
        raise ValueError("Expected the complete pinned wider-motion 32/8 cache.")
    config = {"teacher_cache_report_sha256": checksum(cache_report), "manifest_sha256": train_hash,
              "student_schedule": metadata["student_schedule"], "rank": lora.RANK, "seed": SEED,
              "teacher_updates": 30, "student_updates": STUDENT_UPDATES, "tiles_per_update": 3,
              "updates": UPDATES, "accumulation": ACCUMULATION, "learning_rate": LEARNING_RATE,
              "rgb_gradient_ratio": RGB_RATIO, "rgb_pooling": BLOCKS,
              "rgb_backward": "checkpointed native VAE tiles with alternate model residency"}
    report_path, checkpoint = output / "training.json", output / "checkpoint.pt"
    random_order = random.Random(SEED)
    order = []
    while len(order) < UPDATES * ACCUMULATION:
        order.extend(random_order.sample(range(len(train)), len(train)))

    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_training_models"):
            unet, adapters = load_unet(args)
            vae = load_vae(args)
            params = tuple(lora.parameters(adapters))
            optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=.01, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
            cfg = metadata["canvas_settings"]
            focal = train[0][0]["focal"]
            canvas = Canvas(args.cache, train[0][0], cfg, focal=focal)
        if checkpoint.exists():
            # Earlier checkpoints stored torch.__version__ as its str subclass.
            with torch.serialization.safe_globals([type(torch.__version__)]):
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            report = saved["report"]
            memory = report["calibration"]["preparation_memory"]
            memory["torch_version"] = str(memory["torch_version"])
            if report["config"] != config:
                raise ValueError("This training checkpoint uses a different cache or protocol.")
            lora.restore(adapters, saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            del saved
        else:
            report = {"config": config, "updates": [], "dev": {},
                      "calibration": prepare(args, meter, output, unet, vae, canvas, params, train, dev, metadata)}
        targets = output / "rgb-targets.safetensors"
        if checksum(targets) != report["calibration"]["rgb_targets_sha256"]:
            raise ValueError("The cached RGB targets changed.")
        bank = load_file(str(targets))
        alpha = report["calibration"]["rgb_weight"]
        completed = len(report["updates"])
        if completed > args.stop_after:
            raise ValueError("The checkpoint is past the requested update.")
        for step in range(completed + 1, args.stop_after + 1):
            start = (step - 1) * ACCUMULATION
            batch = [train[i] for i in order[start:start + ACCUMULATION]]
            name = f"update_{step:02d}"
            with meter.measure(name):
                metrics = update(unet, vae, canvas, params, optimizer, scaler, batch, bank, alpha, step, metadata)
            measured = meter.report()["stages"][name]
            report["updates"].append(metrics | {"step": step, "examples": [r["id"] for r, _ in batch],
                                                "seconds": measured["seconds"], "vram": measured})
            if step in (10, UPDATES):
                with meter.measure(f"development_{step:02d}"):
                    report["dev"][str(step)] = evaluate(unet, vae, canvas, dev, bank, metadata)
            save_checkpoint(checkpoint, adapters, optimizer, scaler, report)
            write_record(report_path, report | {"status": "running"})
            print(f"30-to-6 {step}/{UPDATES}: MSE {metrics['terminal_mse']:.6f}, "
                  f"RGB {metrics['rgb_loss']:.6f}, {measured['seconds']:.2f}s", flush=True)
        if args.stop_after in (1, UPDATES):
            final = args.stop_after == UPDATES
            adapter = output / ("adapter.safetensors" if final else "adapter-at-1.safetensors")
            temp = adapter.with_suffix(".tmp")
            lora.save(adapters, temp)
            temp.replace(adapter)
            preferred = dev[0]
            states, _ = rollout(make_prediction(unet, preferred, metadata))
            expected = [state.cpu() for state in states]
            del states, _, unet, vae, optimizer, params, adapters
            gc.collect()
            torch.cuda.empty_cache()
            with meter.measure("verify_deployment"):
                verification_canvas = Canvas(args.cache, preferred[0], cfg, focal=preferred[0]["focal"])
                parity = verify_deployment(args, preferred, verification_canvas, cfg, expected,
                                           output / ("native" if final else "native-at-1"),
                                           adapter, metadata["student_schedule"])
            report["native_parity"] = parity
            report["adapter_sha256"] = checksum(adapter)
    report.update(status="completed" if args.stop_after == UPDATES else "pilot_passed", memory=meter.report(),
                  optimizer_seconds=sum(step["seconds"] for step in report["updates"]))
    write_record(report_path, report)


if __name__ == "__main__":
    main()

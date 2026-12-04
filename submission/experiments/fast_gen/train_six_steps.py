"""Distill the submitted six-update shared Euler rollout against its 19-update cache."""

import argparse
import gc
from math import isfinite
from pathlib import Path
import random
from statistics import mean, median

from diffusers import AutoencoderKL, UNet2DConditionModel
import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import distill_lora as lora
from compare_steps import read, rgb
from probe_schedules import check_grid, masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import smoothstep
from reconstruction.scene_io import checksum, write_record
from stage import instrument
import synchronized_scene as native
from train_distillation import SEED, SharedPrediction, load_examples
from train_rollout import advance, calibrators, dot, norm


GRID = (0, 2, 6, 8, 12, 17, 19)
HOPS = tuple(zip(GRID[:-1], GRID[1:], strict=True))
REFINED = GRID[:-1]
UPDATES = 25
ACCUMULATION = 4
CHECKS = (1, 10)
CASES = ("mse", "mse-rgb")
RGB_RATIO = 0.25
BLOCKS = (4, 16)
EPSILON = 1 / 255
LEARNING_RATE = 1e-4


def load_unet(args):
    torch.manual_seed(SEED)
    unet = UNet2DConditionModel.from_pretrained(
        args.sdxl, subfolder="unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
    ).to("cuda")
    adapters = lora.install(unet)
    unet.enable_gradient_checkpointing()
    unet.train()
    return unet, adapters


def load_vae(args):
    vae = AutoencoderKL.from_pretrained(
        args.sdxl, subfolder="vae", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
    ).to(device="cuda", dtype=torch.float32).eval().requires_grad_(False)
    vae.enable_tiling()
    vae.enable_gradient_checkpointing()
    return vae


def blend_tile(previous, tile, extent, axis):
    extent = min(previous.shape[axis], tile.shape[axis], extent)
    if extent == 0:
        return tile
    shape = [1] * tile.ndim
    shape[axis] = extent
    fraction = [i / extent for i in range(extent)]
    first = tile.new_tensor([1 - value for value in fraction]).reshape(shape)
    second = tile.new_tensor(fraction).reshape(shape)
    overlap = previous.narrow(axis, previous.shape[axis] - extent, extent) * first
    overlap = overlap + tile.narrow(axis, 0, extent) * second
    return torch.cat((overlap, tile.narrow(axis, extent, tile.shape[axis] - extent)), dim=axis)


def decode_vae_tile(vae, tile):
    if vae.config.use_post_quant_conv:
        tile = vae.post_quant_conv(tile)
    return vae.decoder(tile)


def vae_tile_regions(vae, shape):
    side = vae.tile_latent_min_size
    stride = int(side * (1 - vae.tile_overlap_factor))
    h, w = shape[-2:]
    if h <= side and w <= side:
        return [[(slice(0, h), slice(0, w))]]
    return [[(slice(y, y + side), slice(x, x + side)) for x in range(0, w, stride)]
            for y in range(0, h, stride)]


def blend_decoder_tiles(vae, decoded):
    if len(decoded) == len(decoded[0]) == 1:
        return decoded[0][0]
    blend = int(vae.tile_sample_min_size * vae.tile_overlap_factor)
    limit = vae.tile_sample_min_size - blend
    rows = [list(row) for row in decoded]
    rendered = []
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            if y:
                tile = blend_tile(rows[y - 1][x], tile, blend, 2)
            if x:
                tile = blend_tile(row[x - 1], tile, blend, 3)
            row[x] = tile
        rendered.append(torch.cat([tile[:, :, :limit, :limit] for tile in row], dim=3))
    return torch.cat(rendered, dim=2)


def decode_pixels(vae, latent):
    """Use the native tile sizes and overlap order with out-of-place blending for autograd."""
    z = latent / vae.config.scaling_factor
    grid = vae_tile_regions(vae, z.shape)

    def decode_tile(tile):
        return decode_vae_tile(vae, tile)

    if len(grid) == len(grid[0]) == 1:
        pixels = decode_tile(z)
    else:
        rows = []
        for regions in grid:
            row = []
            for y, x in regions:
                tile = z[..., y, x]
                row.append(checkpoint(decode_tile, tile, use_reentrant=False)
                           if torch.is_grad_enabled() else decode_tile(tile))
            rows.append(row)
        pixels = blend_decoder_tiles(vae, rows)
    return (pixels / 2 + 0.5).clamp(0, 1)

class Canvas:
    def __init__(self, cache, record, cfg, *, focal=None):
        anchor = rgb(cache / record["id"] / "anchor.png")
        if focal is None:
            self.guide, self.exact, distance, _, _, _ = masks(anchor, cfg)
        else:
            self.guide, self.exact, distance, _ = native.panorama_input(
                anchor, *cfg["size_px"], cfg["context_rim_px"], focal,
            )
        rim = cfg["context_rim_px"]
        self.retain = smoothstep((distance - rim + 18.) / 23.)
        self.core = self.retain == 1
        self.generated = torch.from_numpy((1 - self.retain).astype("f4"))[None, None].to("cuda")
        edit = (self.generated > 0).float()
        self.counts = tuple(F.avg_pool2d(edit, side) for side in BLOCKS)
        self.active = tuple(count > 0 for count in self.counts)

    def pool(self, pixels):
        # The guide term cancels in a paired difference with the same retain map.
        changed = pixels * self.generated
        return tuple((F.avg_pool2d(changed, side) / count.clamp_min(1 / side**2))[active.expand(-1, pixels.shape[1], -1, -1)] for side, count, active in zip(BLOCKS, self.counts, self.active, strict=True))

    def rgb_loss(self, pixels, target):
        residuals = [part - desired for part, desired in zip(self.pool(pixels), target, strict=True)]
        return torch.stack([(torch.sqrt(error.square() + EPSILON**2) - EPSILON).mean()
                            for error in residuals]).mean()

    @torch.no_grad()
    def renderer_parity(self, vae, terminal, expected_path):
        pixels = decode_pixels(vae, terminal)
        original = vae.decode(terminal / vae.config.scaling_factor, return_dict=False)[0]
        original = (original / 2 + 0.5).clamp(0, 1)
        torch.testing.assert_close(pixels, original, atol=2e-6, rtol=0)
        values = pixels[0].permute(1, 2, 0).cpu().numpy() * 255
        keep = self.retain[..., None]
        float_canvas = keep * self.guide + (1 - keep) * values
        quantized = np.rint(keep * self.guide + (1 - keep) * np.rint(values)).astype("u1")
        expected = rgb(expected_path)
        difference = abs(quantized.astype("i2") - expected)
        if difference.max() > 1 or not np.array_equal(quantized[self.core], self.guide[self.core]):
            raise ValueError("The training VAE/composite path diverged from the cached teacher output.")
        return {
            "tiled_float_max_abs": float((pixels - original).abs().max()),
            "teacher_uint8_max_abs": int(difference.max()),
            "teacher_uint8_differing_pixels": int(np.any(difference, axis=2).sum()),
            "teacher_float_to_native_uint8_max_abs": float(abs(float_canvas - expected).max()),
            "protected_core_equal": True,
        }


@torch.no_grad()
def rollout(model, *, transition=advance):
    states = {GRID[0]: model.state(GRID[0])}
    for start, end in HOPS:
        states[end] = transition(model, states[start], start, end, "student")
    return states


def rollout_gradients(model, states, params, incoming, check, *, transition=advance):
    totals = [[torch.zeros_like(p) for p in params] for _ in incoming]
    per_hop = {}
    for start, end in reversed(HOPS):
        start_state = states[start].detach().requires_grad_()
        end_state = transition(model, start_state, start, end, "replay")
        if check:
            torch.testing.assert_close(end_state.detach(), states[end], atol=2e-5, rtol=0)
        hops = []
        for index, direction in enumerate(incoming):
            incoming[index], *increment = torch.autograd.grad(
                end_state, (start_state, *params), direction, retain_graph=index + 1 < len(incoming),
            )
            for total, update in zip(totals[index], increment, strict=True):
                total.add_(update)
            if check:
                hops.append(norm(increment))
        if check:
            per_hop[f"{start}:{end}"] = hops
    return totals, per_hop


def loss_vjps(model, states, vae, canvas, target, scale_loss, alpha, diagnose):
    final = states[GRID[-1]].detach().requires_grad_()
    mse = model.mse(final, model.state(GRID[-1]))
    terminals = [torch.autograd.grad(scale_loss(mse), final)[0]]
    image_loss = None
    if alpha or diagnose:
        image_loss = canvas.rgb_loss(decode_pixels(vae, final), target)
        if diagnose:
            terminals.append(torch.autograd.grad(scale_loss(image_loss), final)[0])
        else:
            rgb_gradient, = torch.autograd.grad(scale_loss(alpha * image_loss), final)
            terminals[0].add_(rgb_gradient)
    return float(mse.detach()), None if image_loss is None else float(image_loss.detach()), terminals


def verify_native(args, meter, record, tensors, expected, output, adapter=None, *, masked_restart=False):
    entry = next(row for row in read(args.manifest)["examples"] if row["id"] == record["id"])
    settings = read(args.source / "inputs" / "unified-scene.json")
    cfg = settings["synchronization"] | {"seed": record["outpaint_seed"]}
    canvas = Canvas(args.cache, record, cfg)
    protected = tensors["guide"].to("cuda")
    noise = tensors["noise"].to("cuda")
    edit = tensors["edit"].to("cuda")
    observed = {}

    def trace(step, state, _epsilon, previous):
        start, end = HOPS[step]
        if step == 0 or (masked_restart and start == GRID[-2]):
            observed[start] = state.cpu()
        keep = protected + record["schedule"]["active_sigmas"][end] * noise
        observed[end] = torch.where(edit, previous, keep).cpu()

    output.mkdir(parents=True, exist_ok=True)
    with meter.measure("native_parity"):
        pipe = native.load_pipeline(args.sdxl, "cuda")
        with instrument(native, len(REFINED), output, teacher_indices=list(REFINED), adapter=adapter,
                        trace_step=trace, masked_restart=masked_restart):
            image, _ = native.outpaint(pipe, settings["build"] | entry, cfg, canvas.guide, canvas.exact)
    for index, state in expected.items():
        torch.testing.assert_close(observed[index], state, atol=2e-5, rtol=0)
    schedule = read(output / "schedule.json")
    check_grid(schedule, record["schedule"], REFINED)
    keep = canvas.retain[..., None]
    panorama = np.rint(keep * canvas.guide + (1 - keep) * image).astype("u1")
    if not np.array_equal(panorama[canvas.core], canvas.guide[canvas.core]):
        raise ValueError("Protected RGB changed during native rollout.")
    report = {"id": record["id"], "protected_core_equal": True, "schedule": schedule,
              "max_abs": {str(index): float((state - observed[index]).abs().max())
                          for index, state in expected.items()}}
    write_record(output / "comparison.json", report)
    return report


def rgb_target(bank, sample):
    return tuple(bank[f"{sample}.{side}"].to("cuda") for side in BLOCKS)


@torch.no_grad()
def evaluate_latents(unet, vae, canvas, rows, bank):
    examples = []
    for record, tensors in rows:
        model = SharedPrediction(unet, record, tensors, "joint")
        terminal = rollout(model)[GRID[-1]]
        image_error = canvas.rgb_loss(decode_pixels(vae, terminal), rgb_target(bank, record["id"]))
        examples.append({"id": record["id"], "terminal_mse": float(model.mse(terminal, model.state(GRID[-1]))),
                         "rgb_loss": float(image_error)})
    return {"mean_terminal_mse": mean(row["terminal_mse"] for row in examples),
            "mean_rgb_loss": mean(row["rgb_loss"] for row in examples), "examples": examples}


def prepare(args, train, dev, inputs):
    output = args.output / "preparation"
    output.mkdir(parents=True, exist_ok=True)
    cfg = read(args.source / "inputs" / "unified-scene.json")["synchronization"]
    sample = calibrators(train)[0]
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_models"):
            unet, adapters = load_unet(args)
            vae = load_vae(args)
            params = tuple(lora.parameters(adapters))
            initial = output / "initial.safetensors"
            lora.save(adapters, initial)
        with meter.measure("rgb_targets"):
            canvas = Canvas(args.cache, sample[0], cfg)
            bank = {}
            with torch.no_grad():
                for record, tensors in train + dev:
                    anchor_path = args.cache / record["id"] / "anchor.png"
                    target_path = anchor_path.with_name("panorama.png")
                    if checksum(target_path) != record["panorama_sha256"]:
                        raise ValueError(f"Changed 19-step RGB reference for {record['id']}.")
                    if not np.array_equal(Canvas(args.cache, record, cfg).retain, canvas.retain):
                        raise ValueError("The training inputs changed the canvas retention map.")
                    terminal = tensors[f"state_{GRID[-1]}"].to("cuda")
                    pooled = canvas.pool(decode_pixels(vae, terminal))
                    for side, target in zip(BLOCKS, pooled, strict=True):
                        bank[f"{record['id']}.{side}"] = target.cpu().contiguous()
                parity = canvas.renderer_parity(vae, sample[1][f"state_{GRID[-1]}"].to("cuda"),
                                                args.cache / sample[0]["id"] / "panorama.png")
            targets = output / "rgb-targets.safetensors"
            save_file(bank, str(targets))
        observations = []
        with meter.measure("gradient_calibration"):
            for record, tensors in calibrators(train):
                model = SharedPrediction(unet, record, tensors, "joint")
                states = rollout(model)
                mse, image, incoming = loss_vjps(model, states, vae, canvas, rgb_target(bank, record["id"]),
                                                  lambda loss: 64. * loss, 0., True)
                (main, auxiliary), _ = rollout_gradients(model, states, params, incoming, False)
                main_norm, rgb_norm = norm(main) / 64., norm(auxiliary) / 64.
                if any(not isfinite(value) or value <= 0 for value in (main_norm, rgb_norm)):
                    raise ValueError("A calibration gradient is zero or nonfinite.")
                observations.append({"id": record["id"], "terminal_mse": mse, "rgb_loss": image,
                                     "mse_norm": main_norm, "rgb_norm": rgb_norm,
                                     "cosine": dot(main, auxiliary) / (64.**2 * main_norm * rgb_norm)})
                print(f"Calibrated {record['id']} mse={main_norm:.6f} rgb={rgb_norm:.6f}", flush=True)
        alpha = RGB_RATIO * median(row["mse_norm"] for row in observations) / median(
            row["rgb_norm"] for row in observations)
        with meter.measure("initial_evaluation"):
            initial_dev = evaluate_latents(unet, vae, canvas, dev, bank)
            expected = {index: state.cpu() for index, state in rollout(SharedPrediction(
                unet, *sample, "joint")).items()}
        del unet, adapters, params, vae
        # The last gradient-calibration sample still owns a SharedPrediction.
        del model, states, main, auxiliary
        gc.collect()
        torch.cuda.empty_cache()
        native_parity = verify_native(args, meter, *sample, expected, output / "native", initial)
    write_record(output / "calibration.json", {
        "inputs": inputs, "rgb_weight": alpha, "target_initial_rgb_gradient_ratio": RGB_RATIO,
        "train_examples": observations, "float_vae_parity": parity, "native_parity": native_parity,
        "initial_adapter_sha256": checksum(initial), "rgb_targets_sha256": checksum(targets),
        "initial_dev": initial_dev, "vram": meter.report(),
    })
    print(f"Fixed RGB weight {alpha:.8f}", flush=True)


def update(unet, vae, canvas, params, optimizer, scaler, batch, bank, alpha, step):
    optimizer.zero_grad(set_to_none=True)
    diagnose = step in CHECKS
    before = [p.detach().clone() for p in params] if step == 1 else None
    initial_scale = scaler.get_scale()

    def scale_loss(loss):
        return scaler.scale(loss / ACCUMULATION)

    mse_values, rgb_values = [], []
    gradients, rgb_gradients, per_hop = None, None, []
    for record, tensors in batch:
        model = SharedPrediction(unet, record, tensors, "joint")
        states = rollout(model)
        need_rgb = bool(alpha or diagnose)
        target = rgb_target(bank, record["id"]) if need_rgb else None
        mse, image, incoming = loss_vjps(model, states, vae, canvas, target, scale_loss,
                                         alpha, diagnose)
        effects, hops = rollout_gradients(model, states, params, incoming, diagnose)
        mse_values.append(mse)
        if image is not None:
            rgb_values.append(image)
        if gradients is None:
            gradients = effects[0]
            if diagnose:
                rgb_gradients = effects[1]
        else:
            for total, delta in zip(gradients, effects[0], strict=True):
                total.add_(delta)
            if diagnose:
                for total, delta in zip(rgb_gradients, effects[1], strict=True):
                    total.add_(delta)
        if diagnose:
            per_hop.append({"id": record["id"], "hops": {
                key: [value / initial_scale * ACCUMULATION for value in values] for key, values in hops.items()
            }})
    report = {"terminal_mse": mean(mse_values), "shared_updates_per_example": len(REFINED),
              "student_unet_calls_per_example": 2 * len(REFINED), "replay_unet_calls_per_example": 2 * len(REFINED)}
    if rgb_values:
        report["rgb_loss"] = mean(rgb_values)
    report["weighted_loss"] = report["terminal_mse"] + alpha * report.get("rgb_loss", 0.)
    if not all(isfinite(value) for value in mse_values + rgb_values):
        raise ValueError("Nonfinite terminal or RGB loss.")
    if diagnose:
        first, second = norm(gradients), norm(rgb_gradients)
        if not all(isfinite(value) and value > 0 for value in (first, second)):
            raise ValueError("Invalid diagnostic loss gradient.")
        report["loss_gradients"] = {
            "terminal_mse_norm": first / initial_scale, "rgb_norm": second / initial_scale,
            "weighted_rgb_norm": alpha * second / initial_scale,
            "cosine": max(-1., min(1., dot(gradients, rgb_gradients) / (first * second))),
            "example_hop_parameter_norms": per_hop,
        }
        if alpha:
            for total, auxiliary in zip(gradients, rgb_gradients, strict=True):
                total.add_(auxiliary, alpha=alpha)
    for parameter, gradient in zip(params, gradients, strict=True):
        parameter.grad = gradient
    scaler.unscale_(optimizer)
    preclip = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    if preclip <= 0:
        raise ValueError("Zero total parameter gradient.")
    scaler.step(optimizer)
    scaler.update()
    report["preclip_gradient_norm"] = preclip
    report["loss_scale"] = initial_scale
    if before is not None:
        changed = norm([parameter.detach() - previous for parameter, previous in zip(params, before, strict=True)])
        if not isfinite(changed) or changed <= 0:
            raise RuntimeError("The first update did not change the LoRA.")
        report["first_parameter_change_norm"] = changed
    return report


def save_checkpoint(path, adapters, optimizer, scaler, report):
    scratch = path.with_suffix(".tmp")
    torch.save({"weights": lora.state(adapters), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "report": report}, scratch)
    scratch.replace(path)


def train_case(args, train, dev, inputs):
    prep = args.output / "preparation"
    calibration = read(prep / "calibration.json")
    initial = prep / "initial.safetensors"
    target_path = prep / "rgb-targets.safetensors"
    if (inputs != calibration["inputs"] or checksum(initial) != calibration["initial_adapter_sha256"]
            or checksum(target_path) != calibration["rgb_targets_sha256"]):
        raise ValueError("The shared initialization or calibrated targets changed.")
    alpha = calibration["rgb_weight"] if args.case == "mse-rgb" else 0.
    config = inputs | {"case": args.case, "rgb_weight": alpha, "calibration_sha256": checksum(
        prep / "calibration.json")}
    output = args.output / "train" / args.case
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path, report_path = output / "checkpoint.pt", output / "training.json"
    rng = random.Random(SEED)
    order = []
    while len(order) < UPDATES * ACCUMULATION:
        order.extend(rng.sample(range(len(train)), len(train)))
    cfg = read(args.source / "inputs" / "unified-scene.json")["synchronization"]
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_models"):
            unet, adapters = load_unet(args)
            vae = load_vae(args)
            canvas = Canvas(args.cache, dev[0][0], cfg)
            bank = load_file(str(target_path))
            params = tuple(lora.parameters(adapters))
            optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=.01, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
            lora.restore(adapters, load_file(str(initial)))
            report = {"config": config, "updates": [], "dev": {}, "invocations": []}
            if checkpoint_path.exists():
                saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                report = saved["report"]
                if report["config"] != config:
                    raise ValueError("Training checkpoint comes from a different experiment.")
                lora.restore(adapters, saved["weights"])
                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
            if report_path.exists():
                previous = read(report_path)
                if previous["config"] != config:
                    raise ValueError("Training log comes from a different experiment.")
                report["invocations"] = previous["invocations"]
        begin = len(report["updates"])
        if begin > args.stop_after:
            raise ValueError("The checkpoint is already past the requested update count.")
        report["status"] = "running"
        write_record(report_path, report)
        for step in range(begin + 1, args.stop_after + 1):
            offset = (step - 1) * ACCUMULATION
            batch = [train[index] for index in order[offset:offset + ACCUMULATION]]
            name = f"update_{step:02d}"
            with meter.measure(name):
                metrics = update(unet, vae, canvas, params, optimizer, scaler, batch, bank, alpha, step)
            measured = meter.report()["stages"][name]
            report["updates"].append(metrics | {"step": step, "examples": [row["id"] for row, _ in batch],
                                                "seconds": measured["seconds"], "vram": measured})
            if step in (10, UPDATES):
                with meter.measure(f"evaluate_{step:02d}"):
                    report["dev"][str(step)] = evaluate_latents(unet, vae, canvas, dev, bank)
            if step in (*CHECKS, UPDATES):
                save_checkpoint(checkpoint_path, adapters, optimizer, scaler, report)
            write_record(report_path, report)
            print(f"{args.case} {step:02d}/{UPDATES}: mse={metrics['terminal_mse']:.6f} "
                  f"weighted={metrics['weighted_loss']:.6f}, {measured['seconds']:.2f}s", flush=True)
        if args.stop_after == UPDATES:
            adapter = output / "adapter.safetensors"
            temporary = adapter.with_suffix(".tmp")
            lora.save(adapters, temporary)
            temporary.replace(adapter)
            report["adapter_sha256"] = checksum(adapter)
            record, tensors = dev[0]
            expected = {index: state.cpu() for index, state in rollout(
                SharedPrediction(unet, record, tensors, "joint")).items()}
            del unet, adapters, vae, params, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            report["native_parity"] = verify_native(args, meter, record, tensors, expected, output / "native", adapter)
    report["status"] = "completed" if args.stop_after == UPDATES else "pilot_passed"
    if begin < args.stop_after:
        report["invocations"].append({"start": begin, "end": args.stop_after, "vram": meter.report()})
    report["optimizer_seconds"] = sum(row["seconds"] for row in report["updates"])
    write_record(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "sdxl", "cache", "manifest", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--stop-after", type=int, choices=(10, UPDATES), default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, manifest = load_examples(args.cache, "train")
    dev, dev_manifest = load_examples(args.cache, "dev")
    if manifest != checksum(args.manifest) or manifest != dev_manifest or len(train) != 32 or len(dev) != 8:
        raise ValueError("Expected the original team 32/8 teacher cache.")
    holdout = args.output / "rollout_holdout.json"
    holdout_sha = "6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2"
    if checksum(holdout) != holdout_sha:
        raise ValueError("The locked evaluation manifest changed.")
    inputs = {"manifest_sha256": manifest, "holdout_sha256": holdout_sha,
              "source_sha256": checksum(args.source / "synchronized_scene.py"),
              "grid": list(GRID), "seed": SEED, "rank": lora.RANK, "accumulation": ACCUMULATION,
              "updates": UPDATES, "learning_rate": LEARNING_RATE, "blocks": list(BLOCKS),
              "sdxl_unet_sha256": checksum(args.sdxl / "unet" / "diffusion_pytorch_model.fp16.safetensors"),
              "sdxl_vae_sha256": checksum(args.sdxl / "vae" / "diffusion_pytorch_model.fp16.safetensors")}
    if args.case is None:
        prepare(args, train, dev, inputs)
    else:
        train_case(args, train, dev, inputs)


if __name__ == "__main__":
    main()

"""Continue the six-step masked Euler student with paired RGB detail supervision."""

import argparse
import gc
from math import isfinite
from pathlib import Path
import random
from statistics import mean, median

from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from compare_steps import read
import distill_lora as lora
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
from train_distillation import SEED, SharedPrediction, load_examples
from train_rollout import advance, calibrators, dot, norm
from train_six_steps import (ACCUMULATION, EPSILON, GRID, LEARNING_RATE, UPDATES as PRIOR_UPDATES,
                             Canvas, decode_pixels, load_unet, load_vae, rgb_target,
                             rollout, rollout_gradients, save_checkpoint, verify_native)

CASES = ("continue-loss", "detail")
CHECKS = (1, 10)
DETAIL_RATIO = .15
HOLDOUT_SHA = "6caa9a6ddb05322e3b3b9d085bfc37bb7e3aa2275b2873355fa463b62dff13c2"
RESTART_SOURCE, RESTART_INDEX = GRID[-3:-1]


def masked_advance(model, state, start, end, role):
    if (start, end) != (RESTART_SOURCE, RESTART_INDEX):
        return advance(model, state, start, end, role)
    sigma = torch.tensor(model.sigmas[start], device=state.device, dtype=torch.float32)
    clean = model.predict_clean(state, start, role)
    joint_epsilon = (state - clean) / sigma
    proposal = state - sigma * joint_epsilon
    return model.project(proposal + model.sigmas[end] * model.tensors["noise"], end)


class DetailCanvas(Canvas):
    def __init__(self, cache, record, cfg):
        super().__init__(cache, record, cfg)
        edit = self.generated > 0
        half_edit = F.avg_pool2d(edit.float(), 2) == 1
        self.detail_masks = [
            ((mask[..., :, 1:] & mask[..., :, :-1]).expand(-1, 3, -1, -1),
             (mask[..., 1:, :] & mask[..., :-1, :]).expand(-1, 3, -1, -1))
            for mask in (edit, half_edit)
        ]
        self.detail_counts = tuple(int(x.sum() + y.sum()) for x, y in self.detail_masks)
        if min(self.detail_counts) == 0:
            raise ValueError("The editable region has no valid RGB detail pairs.")

    def detail_loss(self, pixels, teacher):
        # The shared guide cancels from the signed difference of the two composites.
        residual = self.generated * (pixels - teacher)
        scales = (residual, F.avg_pool2d(residual, 2))
        losses = []
        for image, (valid_x, valid_y), count in zip(scales, self.detail_masks, self.detail_counts, strict=True):
            dx = (image[..., :, 1:] - image[..., :, :-1])[valid_x]
            dy = (image[..., 1:, :] - image[..., :-1, :])[valid_y]
            losses.append(sum((torch.sqrt(values.square() + EPSILON**2) - EPSILON).sum()
                              for values in (dx, dy)) / count)
        return sum(losses) / len(losses)


def directions(model, states, vae, canvas, target, alpha, beta, mode, scale):
    final = states[GRID[-1]].detach().requires_grad_()
    teacher = model.state(GRID[-1])
    latent = model.mse(final, teacher)
    with torch.no_grad():
        teacher_pixels = decode_pixels(vae, teacher) if beta or mode else None
    pixels = decode_pixels(vae, final)
    image = canvas.rgb_loss(pixels, target)
    detail = canvas.detail_loss(pixels, teacher_pixels) if teacher_pixels is not None else None
    old = latent + alpha * image
    if mode == "calibrate":
        losses = (old, detail)
    elif mode == "diagnose":
        losses = (latent, image, detail)
    else:
        losses = (old + beta * detail if beta else old,)
    incoming = [torch.autograd.grad(scale(loss), final, retain_graph=index + 1 < len(losses))[0]
                for index, loss in enumerate(losses)]
    return (float(latent.detach()), float(image.detach()), float(detail.detach()) if detail is not None else None), incoming


def ordered_batches(train, prior):
    rng = random.Random(SEED)
    order = []
    while len(order) < (PRIOR_UPDATES + CHECKS[-1]) * ACCUMULATION:
        order.extend(rng.sample(range(len(train)), len(train)))
    batches = [[train[i] for i in order[start:start + ACCUMULATION]]
               for start in range(0, (PRIOR_UPDATES + CHECKS[-1]) * ACCUMULATION, ACCUMULATION)]
    names = [[record["id"] for record, _ in batch] for batch in batches[:PRIOR_UPDATES]]
    if names != [row["examples"] for row in prior["updates"]]:
        raise ValueError("The resumed sample stream must match the first 25 recorded updates.")
    return batches[PRIOR_UPDATES:]


def configuration(args, train_sha, dev_sha, holdout_sha):
    folder = args.prior / "train" / "mse-rgb"
    checkpoint = folder / "checkpoint.pt"
    report = read(folder / "training.json")
    calibration_path = args.prior / "preparation" / "calibration.json"
    calibration = read(calibration_path)
    bank_path = args.prior / "preparation" / "rgb-targets.safetensors"
    config = calibration["inputs"]
    adapter = folder / "adapter.safetensors"
    if (train_sha != dev_sha or train_sha != checksum(args.manifest)
            or train_sha != config["manifest_sha256"]
            or holdout_sha != config["holdout_sha256"] or holdout_sha != HOLDOUT_SHA
            or checksum(args.source / "synchronized_scene.py") != config["source_sha256"]
            or checksum(args.sdxl / "unet" / "diffusion_pytorch_model.fp16.safetensors") != config["sdxl_unet_sha256"]
            or checksum(args.sdxl / "vae" / "diffusion_pytorch_model.fp16.safetensors") != config["sdxl_vae_sha256"]
            or checksum(bank_path) != calibration["rgb_targets_sha256"]
            or checksum(calibration_path) != report["config"]["calibration_sha256"]
            or checksum(adapter) != report["adapter_sha256"]
            or report["status"] != "completed" or len(report["updates"]) != PRIOR_UPDATES
            or config["grid"] != list(GRID) or config["accumulation"] != ACCUMULATION
            or config["seed"] != SEED or config["rank"] != lora.RANK
            or config["learning_rate"] != LEARNING_RATE):
        raise ValueError("Inconsistent checkpoint, runtime, training data or locked evaluation manifest.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["report"]["config"] != report["config"] or saved["report"]["updates"] != report["updates"]
            or not same_weights(saved["weights"], load_file(str(adapter)))):
        raise ValueError("The checkpoint must be the exact 25-update inference adapter and optimizer.")
    inputs = config | {
        "initial_checkpoint_sha256": checksum(checkpoint), "initial_adapter_sha256": checksum(adapter),
        "old_rgb_targets_sha256": checksum(bank_path), "old_rgb_weight": calibration["rgb_weight"],
        "additional_updates": CHECKS[-1], "restart_from": RESTART_SOURCE, "restart_at": RESTART_INDEX,
        "target_detail_gradient_ratio": DETAIL_RATIO,
        "code_sha256": {name: checksum(Path(__file__).with_name(name)) for name in
                        ("train_masked_detail.py", "train_six_steps.py", "stage.py", "train_rollout.py")
                        if Path(__file__).with_name(name).is_file()},
    }
    return saved, load_file(str(bank_path)), inputs


def same_weights(first, second):
    return first.keys() == second.keys() and all(torch.equal(value, second[key]) for key, value in first.items())


def shared_canvas(args, rows):
    cfg = read(args.source / "inputs" / "unified-scene.json")["synchronization"]
    canvas = DetailCanvas(args.cache, rows[0][0], cfg)
    for record, _ in rows:
        current = Canvas(args.cache, record, cfg)
        if not torch.equal(current.generated, canvas.generated):
            raise ValueError(f"RGB support changed on {record['id']}.")
    return canvas


def calibrate(args, train, saved, bank, config, canvas, meter):
    output = args.output / "preparation"
    output.mkdir(exist_ok=True)
    with meter.measure("load_models"):
        unet, adapters = load_unet(args)
        vae = load_vae(args)
        lora.restore(adapters, saved["weights"])
        params = tuple(lora.parameters(adapters))
    observations = []
    alpha = config["old_rgb_weight"]
    scale = saved["scaler"]["scale"]
    chosen = calibrators(train)
    with meter.measure("calibrate"):
        for record, tensors in chosen:
            model = SharedPrediction(unet, record, tensors, "joint")
            states = rollout(model, transition=masked_advance)
            losses, incoming = directions(model, states, vae, canvas, rgb_target(bank, record["id"]),
                                           alpha, 0., "calibrate", lambda loss: scale * loss)
            (old, detail), _ = rollout_gradients(model, states, params, incoming, False,
                                                 transition=masked_advance)
            old_norm, detail_norm = norm(old) / scale, norm(detail) / scale
            if not all(isfinite(value) and value > 0 for value in (old_norm, detail_norm, *losses)):
                raise ValueError("Invalid train-only calibration.")
            observations.append({"id": record["id"], "losses": dict(zip(
                ("terminal_mse", "pooled_rgb", "detail"), losses, strict=True)),
                "old_norm": old_norm, "detail_norm": detail_norm,
                "old_detail_cosine": dot(old, detail) / (scale**2 * old_norm * detail_norm)})
            print(f"calibration {record['id']} old={old_norm:.6f} detail={detail_norm:.6f}", flush=True)
            del model, states, incoming, old, detail
    beta = DETAIL_RATIO * median(row["old_norm"] for row in observations) / median(
        row["detail_norm"] for row in observations)
    with meter.measure("initial_masked_states"):
        expected = {index: tensor.cpu() for index, tensor in rollout(
            SharedPrediction(unet, *chosen[0], "joint"), transition=masked_advance).items()}
    del unet, vae, adapters, params
    gc.collect()
    torch.cuda.empty_cache()
    parity = verify_native(args, meter, *chosen[0], expected, output / "native",
                           args.prior / "train" / "mse-rgb" / "adapter.safetensors", masked_restart=True)
    write_record(output / "calibration.json", {"config": config, "detail_weight": beta,
                 "train_examples": observations, "native_parity": parity, "vram": meter.report()})
    print(f"fixed detail weight {beta:.8f}", flush=True)


def update(unet, vae, canvas, params, optimizer, scaler, batch, bank, alpha, beta, step):
    optimizer.zero_grad(set_to_none=True)
    diagnose = step in CHECKS
    previous = [p.detach().clone() for p in params] if diagnose else ()
    initial_scale = scaler.get_scale()
    metrics, per_hop = [], []
    totals = [[torch.zeros_like(p) for p in params] for _ in range(3 if diagnose else 1)]

    def scale(loss):
        return scaler.scale(loss / ACCUMULATION)

    for record, tensors in batch:
        model = SharedPrediction(unet, record, tensors, "joint")
        states = rollout(model, transition=masked_advance)
        values, incoming = directions(model, states, vae, canvas, rgb_target(bank, record["id"]), alpha, beta,
                                       "diagnose" if diagnose else None, scale)
        effects, hops = rollout_gradients(model, states, params, incoming, diagnose, transition=masked_advance)
        for total, effect in zip(totals, effects, strict=True):
            for gradient, correction in zip(total, effect, strict=True):
                gradient.add_(correction)
        metrics.append(values)
        if diagnose:
            per_hop.append({"id": record["id"], "hops": {key: [n * ACCUMULATION / initial_scale for n in v]
                                                        for key, v in hops.items()}})
        del model, states, incoming, effects
    keys = ("terminal_mse", "pooled_rgb", "detail")
    values = {key: mean(part) for key, part in zip(keys, zip(*metrics, strict=True), strict=True)
              if part[0] is not None}
    if any(not isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite loss.")
    report = values | {"objective": values["terminal_mse"] + alpha * values["pooled_rgb"]
                       + beta * values.get("detail", 0.)}
    gradient = totals[0]
    if diagnose:
        raw = [norm(vector) / initial_scale for vector in totals]
        if not all(isfinite(value) and value > 0 for value in raw):
            raise ValueError("Nonfinite or zero loss gradient.")
        for total, rgb_gradient in zip(gradient, totals[1], strict=True):
            total.add_(rgb_gradient, alpha=alpha)
        old_norm = norm(gradient) / initial_scale
        if not isfinite(old_norm) or old_norm <= 0:
            raise ValueError("Nonfinite or zero original objective gradient.")
        cosine = dot(gradient, totals[2]) / (initial_scale**2 * old_norm * raw[2])
        report["loss_gradients"] = {
            "raw_norms": dict(zip(keys, raw, strict=True)), "old_norm": old_norm,
            "weighted_pooled_rgb_norm": alpha * raw[1], "weighted_detail_norm": beta * raw[2],
            "old_detail_cosine": max(-1., min(1., cosine)), "per_hop": per_hop,
        }
        if beta:
            for total, detail_gradient in zip(gradient, totals[2], strict=True):
                total.add_(detail_gradient, alpha=beta)
    for param, total in zip(params, gradient, strict=True):
        param.grad = total
    scaler.unscale_(optimizer)
    preclip = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    if not isfinite(preclip) or preclip <= 0:
        raise ValueError("Nonfinite or zero total gradient.")
    scaler.step(optimizer)
    scaler.update()
    report.update(preclip_norm=preclip, loss_scale=initial_scale)
    if diagnose:
        changed = norm([param.detach() - old for param, old in zip(params, previous, strict=True)])
        if not isfinite(changed) or changed <= 0:
            raise ValueError("The paired optimizer update did not change the LoRA.")
        report["parameter_change_norm"] = changed
    return report


def train_case(args, saved, bank, inputs, batches, canvas, meter):
    calibration_path = args.output / "preparation" / "calibration.json"
    calibration = read(calibration_path)
    if calibration["config"] != inputs:
        raise ValueError("The paired experiment must use the fixed common calibration.")
    alpha = inputs["old_rgb_weight"]
    beta = calibration["detail_weight"] if args.case == "detail" else 0.
    config = inputs | {"case": args.case, "detail_weight": beta, "calibration_sha256": checksum(calibration_path)}
    output = args.output / "train" / args.case
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        report = saved["report"]
        if report["config"] != config:
            raise ValueError("The resumed checkpoint used different code, data or losses.")
    else:
        report = {"config": config, "updates": [], "invocations": []}
    begin = len(report["updates"])
    if begin > args.stop_after:
        raise ValueError("The paired checkpoint is past the requested update count.")
    with meter.measure("load_models"):
        unet, adapters = load_unet(args)
        vae = load_vae(args)
        lora.restore(adapters, saved["weights"])
        params = tuple(lora.parameters(adapters))
        optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=.01, fused=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler = torch.amp.GradScaler("cuda")
        scaler.load_state_dict(saved["scaler"])
    if {int(value["step"]) for value in optimizer.state.values()} != {PRIOR_UPDATES + begin}:
        raise ValueError("The optimizer state did not continue from the paired checkpoint.")
    for step in range(begin + 1, args.stop_after + 1):
        batch = batches[step - 1]
        label = f"update_{step:02d}"
        with meter.measure(label):
            values = update(unet, vae, canvas, params, optimizer, scaler, batch, bank, alpha, beta, step)
        measured = meter.report()["stages"][label]
        report["updates"].append(values | {"step": step, "optimizer_step": PRIOR_UPDATES + step,
                                 "examples": [record["id"] for record, _ in batch],
                                 "seconds": measured["seconds"], "vram": measured})
        if step in CHECKS:
            save_checkpoint(checkpoint, adapters, optimizer, scaler, report)
        write_record(output / "training.json", report)
        print(f"{args.case} {step:02d}/{CHECKS[-1]} old+detail={values['objective']:.7f} "
              f"{measured['seconds']:.2f}s peak={measured['sampled_device_peak_bytes'] / 2**30:.2f} GiB", flush=True)
    if args.stop_after == CHECKS[-1]:
        adapter = output / "adapter.safetensors"
        scratch = adapter.with_suffix(".tmp")
        lora.save(adapters, scratch)
        scratch.replace(adapter)
        report["adapter_sha256"] = checksum(adapter)
        sample = batches[0][0]
        with meter.measure("terminal_masked_states"):
            expected = {index: tensor.cpu() for index, tensor in rollout(
                SharedPrediction(unet, *sample, "joint"), transition=masked_advance).items()}
        del unet, vae, adapters, params, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        report["native_parity"] = verify_native(args, meter, *sample, expected, output / "native", adapter,
                                                masked_restart=True)
    report["status"] = "complete" if args.stop_after == CHECKS[-1] else "pilot_passed"
    report["optimizer_seconds"] = sum(row["seconds"] for row in report["updates"])
    report["invocations"].append({"start": begin, "end": args.stop_after, "vram": meter.report()})
    save_path = output / "training.json"
    write_record(save_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdxl", "cache", "manifest", "output", "prior"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--stop-after", type=int, choices=CHECKS, default=CHECKS[0])
    args = parser.parse_args()
    torch.set_num_threads(4)
    train, train_sha = load_examples(args.cache, "train")
    manifest = read(args.cache / "cache-report.json")
    dev_count = sum(row["split"] == "dev" for row in manifest["records"])
    if len(train) != 32 or dev_count != 8:
        raise ValueError("Use the 32 training and eight development examples.")
    saved, bank, config = configuration(args, train_sha, manifest["manifest_sha256"],
                                        checksum(args.prior / "rollout_holdout.json"))
    batches = ordered_batches(train, saved["report"])
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("canvas"):
            canvas = shared_canvas(args, train)
        if args.case:
            train_case(args, saved, bank, config, batches, canvas, meter)
        else:
            calibrate(args, train, saved, bank, config, canvas, meter)


if __name__ == "__main__":
    main()

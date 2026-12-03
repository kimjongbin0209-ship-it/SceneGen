"""Distill the actual three-step rollout with a shared terminal objective on KCLOUD."""

import argparse
import gc
import json
from math import isfinite
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

from diffusers import UNet2DConditionModel
from safetensors.torch import load_file, save_file
import torch

import distill_lora as lora
from compare_steps import read
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
from train_distillation import SEED, SharedPrediction, load_examples
from train_rollout import (ACCUMULATION, CHECKS, END, GRID, HANDOFF, LATE, RATIO,
                           calibrators, dot, norm, prefix, suffix, verify_native)


CASES = ("terminal", "terminal-mid")
UPDATES = 50
BANK_FILES = {"prefix": "prefix/adapter.safetensors", "suffix": "suffix/adapter.safetensors"}


def load_banks(args):
    unet = UNet2DConditionModel.from_pretrained(
        args.sdxl, subfolder="unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
    ).to("cuda")
    adapters = lora.install(unet)
    lora.restore(adapters, load_file(str(args.suffix)))
    prefix_start = load_file(str(args.prefix))
    banks = {"prefix": {}, "suffix": {}}
    for name, layer in adapters.items():
        for side in ("down", "up"):
            key = f"{name}.{side}"
            suffix_parameter = getattr(layer, side)
            value = prefix_start[key].to(suffix_parameter)
            if value.shape != suffix_parameter.shape:
                raise ValueError(f"Wrong prefix rank or shape for {key}.")
            learnable = torch.nn.Parameter(value)
            layer.register_parameter(f"prefix_{side}", learnable)
            banks["prefix"][key] = learnable
            banks["suffix"][key] = suffix_parameter
    if prefix_start.keys() != banks["prefix"].keys():
        raise ValueError("Unexpected prefix LoRA projections.")
    unet.enable_gradient_checkpointing()
    unet.train()
    return unet, adapters, banks


def prefix_forward(model, adapters):
    with lora.use(adapters, "prefix"):
        return prefix(model)


def suffix_forward(model, adapters, state):
    with lora.use(adapters, "online"):
        return suffix(model, state)


def accumulate(total, new):
    if total is None:
        return list(new)
    for first, second in zip(total, new, strict=True):
        first.add_(second)
    return total


def backward_sample(model, adapters, prefix_params, scaler, alpha, mode, diagnostic=False):
    if mode == "replay":
        with torch.no_grad():
            handoff = prefix_forward(model, adapters)
    else:
        handoff = prefix_forward(model, adapters)
    leaf = handoff.detach().requires_grad_()
    # Complete each backward pass with the adapter bank used for its forward pass.
    with lora.use(adapters, "online"):
        _, final = suffix(model, leaf)
        terminal = model.mse(final, model.state(END))
        scaler.scale(terminal / ACCUMULATION).backward()
    incoming = leaf.grad.detach()
    if mode == "replay":
        replay = prefix_forward(model, adapters)
        if diagnostic:
            torch.testing.assert_close(replay.detach(), handoff, rtol=0, atol=2e-5)
        handoff = replay
    mid = model.mse(handoff, model.state(HANDOFF))
    pieces = None
    with lora.use(adapters, "prefix"):
        if diagnostic:
            endpoint_grad = torch.autograd.grad(handoff, prefix_params, incoming, retain_graph=True)
            mid_grad = torch.autograd.grad(scaler.scale(mid / ACCUMULATION), prefix_params)
            pieces = endpoint_grad, mid_grad
        elif alpha:
            torch.autograd.backward((handoff, scaler.scale(alpha * mid / ACCUMULATION)), (incoming, None))
        else:
            handoff.backward(incoming)
    return float(terminal.detach()), float(mid.detach()), pieces


@torch.no_grad()
def measure_latents(unet, adapters, rows):
    reports = []
    for record, tensors in rows:
        model = SharedPrediction(unet, record, tensors, "joint")
        first = prefix_forward(model, adapters)
        _, last = suffix_forward(model, adapters, first)
        reports.append({"id": record["id"], "family": record["family"],
                        "handoff_mse": float(model.mse(first, model.state(HANDOFF))),
                        "terminal_mse": float(model.mse(last, model.state(END)))})
    return {"handoff_mean_mse": mean(row["handoff_mse"] for row in reports),
            "terminal_mean_mse": mean(row["terminal_mse"] for row in reports), "examples": reports}


@torch.no_grad()
def trajectory(unet, adapters, record, tensors):
    model = SharedPrediction(unet, record, tensors, "joint")
    first = prefix_forward(model, adapters)
    middle, last = suffix_forward(model, adapters, first)
    return {index: state.cpu() for index, state in ((HANDOFF, first), (LATE, middle), (END, last))}


def parity(args, record, tensors, expected, meter, output, front, late):
    # verify_native accepts the existing prefix checkpoint layout (adapter.safetensors).
    flags = argparse.Namespace(**(vars(args) | {"start_checkpoint": front, "suffix": late}))
    return verify_native(flags, record, tensors, expected, meter, output)


def fresh_scaler():
    return torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)


def prepare(args, train, dev, common):
    began = perf_counter()
    destination = args.output / "preparation"
    destination.mkdir(parents=True, exist_ok=True)
    sample = calibrators(train)[0]
    scaler = fresh_scaler()
    observations = []
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_models"):
            unet, adapters, banks = load_banks(args)
            params = tuple(banks["prefix"].values())
        with meter.measure("calibration"):
            for record, tensors in calibrators(train):
                model = SharedPrediction(unet, record, tensors, "joint")
                terminal, mid, (end_grad, mid_grad) = backward_sample(
                    model, adapters, params, scaler, 0., args.memory, diagnostic=True,
                )
                scale = scaler.get_scale()
                first_norm, aux_norm = norm(end_grad), norm(mid_grad)
                last_norm = norm([p.grad for p in banks["suffix"].values()])
                if any(not isfinite(v) or v <= 0 for v in (first_norm, aux_norm, last_norm)):
                    raise ValueError("A calibration gradient is zero or nonfinite.")
                observations.append({
                    "id": record["id"], "terminal_mse": terminal, "handoff_mse": mid,
                    "terminal_prefix_norm": first_norm * ACCUMULATION / scale,
                    "terminal_suffix_norm": last_norm * ACCUMULATION / scale,
                    "handoff_prefix_norm": aux_norm * ACCUMULATION / scale,
                    "cosine": dot(end_grad, mid_grad) / (first_norm * aux_norm),
                })
                for parameter in banks["suffix"].values():
                    parameter.grad = None
                del model, end_grad, mid_grad
                print(f"Calibrated {record['id']}", flush=True)
        weight = RATIO * median(row["terminal_prefix_norm"] for row in observations) / median(
            row["handoff_prefix_norm"] for row in observations)
        with meter.measure("baseline_evaluation"):
            initial = {"train": measure_latents(unet, adapters, train), "dev": measure_latents(unet, adapters, dev)}
            expected = trajectory(unet, adapters, *sample)
        del unet, adapters, banks, params
        gc.collect()
        torch.cuda.empty_cache()
        native = parity(args, *sample, expected, meter, destination, args.prefix, args.suffix)
    write_record(destination / "initial-evaluation.json", initial)
    write_record(destination / "calibration.json", {
        "inputs": common, "handoff_weight": weight, "target_initial_prefix_gradient_ratio": RATIO,
        "train_examples": observations, "native_parity": native, "vram": meter.report(),
        "seconds": perf_counter() - began,
    })
    print(f"Locked auxiliary handoff weight {weight:.8g}", flush=True)


def train_step(args, unet, adapters, params, optimizer, scaler, examples, alpha, diagnose, first):
    optimizer.zero_grad(set_to_none=True)
    before = {name: [p.detach().clone() for p in bank] for name, bank in params.items()} if first else None
    end_losses, mid_losses, calls = [], [], {"prefix": 0, "suffix": 0}
    end_grads, mid_grads = None, None
    for record, tensors in examples:
        model = SharedPrediction(unet, record, tensors, "joint")
        terminal, mid, pieces = backward_sample(
            model, adapters, params["prefix"], scaler, alpha, args.memory, diagnostic=diagnose,
        )
        end_losses.append(terminal)
        mid_losses.append(mid)
        calls["prefix"] += model.calls["student"]
        calls["suffix"] += model.calls["ema_target"]
        if diagnose:
            end_grads = accumulate(end_grads, pieces[0])
            mid_grads = accumulate(mid_grads, pieces[1])
    scale = scaler.get_scale()
    gradients = None
    if diagnose:
        first_norm, mid_norm = norm(end_grads), norm(mid_grads)
        gradients = {
            "terminal_prefix_norm": first_norm / scale,
            "terminal_suffix_norm": norm([p.grad for p in params["suffix"]]) / scale,
            "handoff_prefix_norm": mid_norm / scale,
            "weighted_handoff_prefix_norm": alpha * mid_norm / scale,
            "terminal_handoff_cosine": dot(end_grads, mid_grads) / max(first_norm * mid_norm, 1e-16),
        }
        if any(not isfinite(value) for value in gradients.values()) or min(
                gradients["terminal_prefix_norm"], gradients["terminal_suffix_norm"],
                gradients["handoff_prefix_norm"]) <= 0:
            raise ValueError("The terminal objective must reach both LoRAs.")
        for parameter, main, auxiliary in zip(params["prefix"], end_grads, mid_grads, strict=True):
            parameter.grad = main.add(auxiliary, alpha=alpha) if alpha else main
    if not all(isfinite(value) for value in end_losses + mid_losses):
        raise ValueError("Nonfinite training loss.")
    scaler.unscale_(optimizer)
    total_norm = float(torch.nn.utils.clip_grad_norm_(params["prefix"] + params["suffix"], 1., error_if_nonfinite=True))
    if total_norm <= 0:
        raise ValueError("The rollout gradient is zero.")
    scaler.step(optimizer)
    scaler.update()
    row = {
        "terminal_mse": mean(end_losses), "handoff_mse": mean(mid_losses),
        "loss": mean(end_losses) + alpha * mean(mid_losses), "unet_forward_calls": calls,
        "total_gradient_norm_pre_clip": total_norm, "gradient_clipped": total_norm > 1.,
    }
    if gradients:
        row["loss_gradients"] = gradients
    if before is not None:
        update_norms = {name: norm([p.detach() - previous for p, previous in zip(bank, before[name], strict=True)])
                        for name, bank in params.items()}
        if any(not isfinite(x) or x <= 0 for x in update_norms.values()):
            raise ValueError("Both LoRA banks must change on the first optimizer update.")
        row["bank_update_norm"] = update_norms
    return row


def bank_states(banks):
    return {name: {key: p.detach().cpu().contiguous() for key, p in bank.items()} for name, bank in banks.items()}


def save_checkpoint(path, banks, optimizer, scaler, step, report):
    payload = {"step": step, "banks": bank_states(banks), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict(), "report": report}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, banks, optimizer, scaler, settings):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    report = saved["report"]
    if report["inputs"] != settings or saved["step"] != len(report["updates"]):
        raise ValueError("Mismatched optimizer checkpoint or data split.")
    with torch.no_grad():
        for name, bank in banks.items():
            for key, parameter in bank.items():
                parameter.copy_(saved["banks"][name][key])
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    return report


def train_case(args, train, dev, common):
    began = perf_counter()
    calibration_path = args.output / "preparation" / "calibration.json"
    calibration = read(calibration_path)
    if calibration["inputs"] != common:
        raise ValueError("The pilot calibration does not match this fork.")
    alpha = 0. if args.case == "terminal" else calibration["handoff_weight"]
    inputs = common | {"case": args.case, "handoff_weight": alpha, "calibration_sha256": checksum(calibration_path)}
    destination = args.output / "train" / args.case
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "checkpoint.pt"
    report_path = destination / "training.json"
    rng = random.Random(SEED)
    order = []
    while len(order) < UPDATES * ACCUMULATION:
        order.extend(rng.sample(range(len(train)), len(train)))
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_models"):
            unet, adapters, banks = load_banks(args)
            params = {name: tuple(bank.values()) for name, bank in banks.items()}
            optimizer = torch.optim.AdamW(params["prefix"] + params["suffix"], lr=1e-4, weight_decay=.01, fused=True)
            scaler = fresh_scaler()
            report = load_checkpoint(path, banks, optimizer, scaler, inputs) if path.exists() else {
                "inputs": inputs, "updates": [], "evaluations": {}, "invocations": [],
            }
        if report_path.exists():
            previous = read(report_path)
            if previous["inputs"] != inputs:
                raise ValueError("The run log does not match the checkpoint.")
            report["invocations"] = previous["invocations"]
        completed = len(report["updates"])
        if completed > args.stop_after:
            raise ValueError("The saved model is already past the requested stop.")
        report["status"] = "running"
        write_record(report_path, report)
        for step in range(completed + 1, args.stop_after + 1):
            offset = (step - 1) * ACCUMULATION
            batch = [train[i] for i in order[offset:offset + ACCUMULATION]]
            label = f"update_{step:02d}"
            with meter.measure(label):
                stats = train_step(args, unet, adapters, params, optimizer, scaler, batch, alpha,
                                   step in CHECKS, step == 1)
            stage = meter.report()["stages"][label]
            row = stats | {"step": step, "examples": [example["id"] for example, _ in batch],
                           "seconds": stage["seconds"], "vram": stage}
            report["updates"].append(row)
            if step in (25, UPDATES):
                with meter.measure(f"evaluation_{step}"):
                    report["evaluations"][str(step)] = {"train": measure_latents(unet, adapters, train),
                                                        "dev": measure_latents(unet, adapters, dev)}
            if step in (*CHECKS, 25, UPDATES):
                save_checkpoint(path, banks, optimizer, scaler, step, report)
            write_record(report_path, report)
            if step in CHECKS or step % 5 == 0:
                print(args.case, json.dumps(row), flush=True)
        if args.stop_after == UPDATES:
            exported = {name: destination / file for name, file in BANK_FILES.items()}
            for name, state in bank_states(banks).items():
                exported[name].parent.mkdir(exist_ok=True)
                temporary = exported[name].with_suffix(".tmp")
                save_file(state, str(temporary), metadata={"rank": str(lora.RANK), "alpha": str(lora.RANK)})
                temporary.replace(exported[name])
            report["adapter_sha256"] = {name: checksum(file) for name, file in exported.items()}
            sample = dev[0]
            with meter.measure("verification_forward"):
                expected = trajectory(unet, adapters, *sample)
            del unet, adapters, banks, params, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            report["native_parity"] = parity(args, *sample, expected, meter, destination,
                                             exported["prefix"], exported["suffix"])
    report["status"] = "completed" if args.stop_after == UPDATES else "pilot_passed"
    if completed < args.stop_after:
        report["invocations"].append({"start": completed, "end": args.stop_after,
                                      "seconds": perf_counter() - began, "vram": meter.report()})
    report["optimizer_seconds"] = sum(item["seconds"] for item in report["updates"])
    write_record(report_path, report)


def matched_provenance(args, manifest_sha):
    archived = read(args.rollout / "inference" / "index.json")
    c0 = read(args.rollout / "train" / "c0" / "training.json")
    prefix_sha, suffix_sha = checksum(args.prefix), checksum(args.suffix)
    if (archived["hashes"]["manifest"] != manifest_sha or archived["hashes"]["endpoint"] != suffix_sha
            or archived["prefix_hashes"]["c0"] != prefix_sha or c0["adapter_sha256"] != prefix_sha
            or c0["status"] != "completed" or c0["inputs"]["holdout_sha256"] != args.holdout_sha
            or archived["hashes"]["source"] != checksum(args.source / "synchronized_scene.py")):
        raise ValueError("Expected the matched archived C0 and endpoint LoRAs.")
    return {
        "manifest_sha256": manifest_sha, "holdout_sha256": args.holdout_sha,
        "initial_prefix_sha256": prefix_sha, "initial_suffix_sha256": suffix_sha,
        "native_source_sha256": archived["hashes"]["source"], "grid": list(GRID + (END,)),
        "rank": lora.RANK, "seed": SEED, "accumulation": ACCUMULATION, "learning_rate": 1e-4,
        "optimizer": "fresh AdamW", "memory_mode": args.memory, "planned_updates": UPDATES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sdxl", "cache", "manifest", "prefix", "suffix", "rollout", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--holdout-sha", required=True)
    parser.add_argument("--memory", choices=("retained", "replay"), default="retained")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--stop-after", type=int, choices=(10, UPDATES))
    args = parser.parse_args()
    if bool(args.case) != bool(args.stop_after):
        parser.error("Supply a condition and stop point together or omit both for calibration.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    train, train_sha = load_examples(args.cache, "train")
    dev, dev_sha = load_examples(args.cache, "dev")
    if len(train) != 32 or len(dev) != 8 or train_sha != dev_sha or checksum(args.manifest) != train_sha:
        raise ValueError("Expected the locked training 32 and development eight.")
    common = matched_provenance(args, train_sha)
    if args.case:
        train_case(args, train, dev, common)
    else:
        prepare(args, train, dev, common)


if __name__ == "__main__":
    main()

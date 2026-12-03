"""Continue the matched 0-to-12 prefix with fixed-suffix losses on KCLOUD."""

import argparse
import gc
import json
from math import isfinite
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

from diffusers import UNet2DConditionModel
import numpy as np
from safetensors.torch import load_file, save_file
import torch

import distill_lora as lora
from cache_teacher import POSITIONS
from compare_steps import read, rgb
from probe_schedules import check_grid, masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import smoothstep
from reconstruction.scene_io import checksum, write_record
from stage import instrument
import synchronized_scene as native
from train_distillation import SEED, SharedPrediction, checkpoint, load_examples


START, _, HANDOFF, LATE, END = POSITIONS
GRID = (START, HANDOFF, LATE)
OBJECTIVES = {"c0": None, "c1": "propagation", "c2": "terminal"}
ACCUMULATION = 4
START_UPDATE = 100
RATIO = .25
CHECKS = (1, 10)


def advance(model, state, start, end, role):
    clean = model.predict_clean(state, start, role)
    sigma = torch.tensor(model.sigmas[start], dtype=torch.float32)
    end_sigma = torch.tensor(model.sigmas[end], dtype=torch.float32)
    epsilon = (state - clean) / sigma.to(state.device)
    # The native crop fusion uses a CUDA sigma. Diffusers Euler then uses its
    # CPU sigma to reconstruct x0 and form the derivative before the next crop.
    reconstructed = state - sigma * epsilon
    velocity = (state - reconstructed) / sigma
    return model.project(state + velocity * (end_sigma - sigma), end)


def prefix(model, role="student"):
    return advance(model, model.state(START), START, HANDOFF, role)


def suffix(model, state):
    middle = advance(model, state, HANDOFF, LATE, "ema_target")
    return middle, advance(model, middle, LATE, END, "ema_target")


def terminal_targets(model, propagated, id_):
    return {"propagation": propagated[id_].to("cuda"), "terminal": model.state(END)}


def norm(vector):
    return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in vector])))


def dot(first, second):
    return float(torch.stack([torch.dot(a.flatten(), b.flatten()) for a, b in zip(first, second, strict=True)]).sum())


def ratio_stats(direct, auxiliary, scale):
    primary_norm, aux_norm = norm(direct), norm(auxiliary)
    cosine = dot(direct, auxiliary) / max(primary_norm * aux_norm, 1e-16)
    return {"handoff_norm": primary_norm / scale, "auxiliary_norm": aux_norm / scale,
            "cosine": max(-1., min(1., cosine))}


def suffix_input_gradients(model, adapters, state, targets, scaler, divisor):
    leaf = state.detach().requires_grad_()
    values, gradients = {}, {}
    # The checkpointed U-Net must still see the frozen adapter during recomputation.
    with lora.use(adapters, "ema"):
        _, final = suffix(model, leaf)
        for index, (name, target) in enumerate(targets.items()):
            loss = model.mse(final, target)
            gradients[name], = torch.autograd.grad(
                scaler.scale(loss / divisor), leaf, retain_graph=index + 1 < len(targets),
            )
            values[name] = float(loss.detach())
    return values, gradients


def create_model(args):
    unet = UNet2DConditionModel.from_pretrained(
        args.sdxl, subfolder="unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
    ).to("cuda")
    adapters = lora.install(unet)
    lora.start_ema(adapters)
    lora.restore(adapters, load_file(str(args.suffix)), ema=True)
    unet.enable_gradient_checkpointing()
    unet.train()
    return unet, adapters


def provenance(args, manifest):
    original = read(args.start_checkpoint.with_name("training.json"))
    config = original["settings"]
    if (original["status"] != "completed" or config["objective"] != "prefix"
            or config["updates"] != START_UPDATE or config["memory_mode"] != "joint"
            or config["manifest_sha256"] != manifest or config["initial_adapter_sha256"] != checksum(args.suffix)
            or original["adapter_sha256"] != checksum(args.start_checkpoint.with_name("adapter.safetensors"))):
        raise ValueError("Expected the completed matched B checkpoint and its original frozen suffix.")
    return {"manifest_sha256": manifest, "holdout_sha256": args.holdout_sha,
            "initial_prefix_sha256": original["adapter_sha256"], "suffix_sha256": config["initial_adapter_sha256"],
            "initial_checkpoint_sha256": checksum(args.start_checkpoint), "initial_update": START_UPDATE,
            "grid": list(GRID + (END,)), "accumulation": ACCUMULATION, "seed": SEED,
            "rank": lora.RANK, "learning_rate": 1e-4}


def calibrators(train):
    families = sorted({record["family"] for record, _ in train})
    rows = [next((r, t) for r, t in train
                 if r["family"] == family and r["id"].endswith(f"-{style}-0"))
            for family in families for style in ("photo", "painted")]
    if len(rows) != 8:
        raise ValueError("Use one photo and one painting from each training family for calibration.")
    return rows


def prepare(args, train, inputs):
    started = perf_counter()
    prep = args.output / "preparation"
    prep.mkdir(parents=True, exist_ok=True)
    output = prep / "train-suffix-targets.safetensors"
    prior = torch.load(args.start_checkpoint, map_location="cpu", weights_only=True)
    if prior["step"] != START_UPDATE or prior["provenance"]["manifest_sha256"] != inputs["manifest_sha256"]:
        raise ValueError("The prefix checkpoint does not match the training split.")
    scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
    scaler.load_state_dict(prior["scaler"])
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_models"):
            unet, adapters = create_model(args)
            lora.restore(adapters, prior["weights"])
            weights = lora.parameters(adapters)
        with meter.measure("train_suffix_targets"), torch.no_grad(), lora.use(adapters, "ema"):
            propagated, gaps = {}, {}
            for record, tensors in train:
                model = SharedPrediction(unet, record, tensors, "joint")
                _, q = suffix(model, model.state(HANDOFF))
                if not torch.equal(q, model.project(q, END)):
                    raise ValueError("The fixed suffix changed its protected terminal latent.")
                propagated[record["id"]] = q.cpu().contiguous()
                gaps[record["id"]] = float(model.mse(q, model.state(END)))
            temporary = output.with_suffix(".tmp")
            save_file(propagated, str(temporary))
            temporary.replace(output)
        observations = []
        with meter.measure("calibration"):
            for record, tensors in calibrators(train):
                model = SharedPrediction(unet, record, tensors, "joint")
                with torch.no_grad():
                    state = prefix(model)
                targets = terminal_targets(model, propagated, record["id"])
                values, gradients = suffix_input_gradients(model, adapters, state, targets, scaler, 1)
                predicted = prefix(model, "replay")
                torch.testing.assert_close(predicted.detach(), state, atol=2e-5, rtol=0)
                loss = model.mse(predicted, model.state(HANDOFF))
                local = torch.autograd.grad(scaler.scale(loss), weights, retain_graph=True)
                directions = {}
                for index, name in enumerate(targets):
                    extra = torch.autograd.grad(predicted, weights, gradients[name],
                                                retain_graph=index + 1 < len(targets))
                    directions[name] = ratio_stats(local, extra, scaler.get_scale())
                observations.append({"scene": record["id"], "handoff_mse": float(loss.detach()),
                                     "auxiliary_mse": values, "gradients": directions})
                del loss, predicted, local, extra, gradients, targets
                print(f"Calibrated {record['id']}", flush=True)
        alphas = {}
        for term in ("propagation", "terminal"):
            values = [entry["gradients"][term] for entry in observations]
            if any(not isfinite(value) for row in values for value in row.values()):
                raise ValueError(f"Nonfinite calibration gradient for {term}.")
            denominator = median(row["auxiliary_norm"] for row in values)
            numerator = median(row["handoff_norm"] for row in values)
            if min(denominator, numerator) < 1e-10:
                raise ValueError(f"No usable calibration gradient for {term}.")
            alphas[term] = RATIO * numerator / denominator
        with meter.measure("differentiable_forward"), torch.no_grad():
            record, tensors = calibrators(train)[0]
            model = SharedPrediction(unet, record, tensors, "joint")
            state = prefix(model)
            with lora.use(adapters, "ema"):
                middle, final = suffix(model, state)
            expected = {i: z.cpu() for i, z in ((HANDOFF, state), (LATE, middle), (END, final))}
        del unet, model, adapters, weights, prior
        gc.collect()
        torch.cuda.empty_cache()
        parity = verify_native(args, record, tensors, expected, meter, prep)
    write_record(prep / "calibration.json", {
        "inputs": inputs, "target_sha256": checksum(output), "weight_initial_gradient_ratio": RATIO,
        "weights": alphas, "train_examples": observations, "suffix_teacher_vs_terminal_mse": gaps,
        "native_parity": parity, "vram": meter.report(), "seconds": perf_counter() - started,
    })
    print(f"Calibrated weights {alphas}; native forward max errors {parity['max_abs']}", flush=True)


@torch.no_grad()
def verify_native(args, record, tensors, expected, meter, prep):
    example = next(row for row in read(args.manifest)["examples"] if row["id"] == record["id"])
    settings = read(args.source / "inputs" / "unified-scene.json")
    config = settings["synchronization"] | {"seed": record["outpaint_seed"]}
    anchor = rgb(args.cache / record["id"] / "anchor.png")
    guide, exact, distance, _, _, _ = masks(anchor, config)
    edit = tensors["edit"].to("cuda")
    observed = {}
    route = GRID + (END,)

    def trace(step, _state, _epsilon, previous):
        index = route[step + 1]
        keep = tensors["guide"].to("cuda") + record["schedule"]["active_sigmas"][index] * tensors["noise"].to("cuda")
        observed[index] = torch.where(edit, previous, keep).cpu()

    folder = prep / "native-parity"
    folder.mkdir(exist_ok=True)
    with meter.measure("native_forward"):
        pipe = native.load_pipeline(args.sdxl, "cuda")
        with instrument(native, len(GRID), folder, teacher_indices=list(GRID), adapter=args.suffix,
                        prefix_adapter=args.start_checkpoint.with_name("adapter.safetensors"),
                        trace_step=trace, capture_index=HANDOFF):
            image, _ = native.outpaint(pipe, settings["build"] | example, config, guide, exact)
    schedule = read(folder / "schedule.json")
    check_grid(schedule, record["schedule"], GRID)
    rim = config["context_rim_px"]
    retain = smoothstep((distance - rim + 18.) / 23.)[..., None]
    panorama = np.rint(retain * guide + (1. - retain) * image).astype("u1")
    core = distance >= rim + 5
    if not np.array_equal(panorama[core], guide[core]):
        raise ValueError("The native pipeline altered the anchor core.")
    max_abs = {index: float((value - observed[index]).abs().max()) for index, value in expected.items()}
    report = {"id": record["id"], "protected_rgb_core_verified": True, "max_abs": max_abs, "schedule": schedule}
    write_record(folder / "comparison.json", report)
    print(f"Matched native trajectory errors: {max_abs}", flush=True)
    for index, value in expected.items():
        torch.testing.assert_close(observed[index], value, atol=2e-5, rtol=0)
    return report


def sample_step(model, adapters, tensor_targets, scaler, alpha, weights, record_gradients):
    gradients, values, replay_error = {}, {}, None
    if tensor_targets:
        with torch.no_grad():
            start = prefix(model)
        values, gradients = suffix_input_gradients(model, adapters, start, tensor_targets, scaler, ACCUMULATION)
    predicted = prefix(model, "replay" if tensor_targets else "student")
    loss = model.mse(predicted, model.state(HANDOFF))
    local = scaler.scale(loss / ACCUMULATION)
    aux = next(iter(gradients.values()), None)
    separate = None
    if record_gradients:
        direct = torch.autograd.grad(local, weights, retain_graph=aux is not None)
        downstream = None
        if aux is not None:
            downstream = torch.autograd.grad(predicted, weights, aux)
            replay_error = float((start - predicted.detach()).abs().max())
            torch.testing.assert_close(start, predicted.detach(), atol=2e-5, rtol=0)
        separate = direct, downstream
    elif aux is None:
        local.backward()
    else:
        torch.autograd.backward((local, predicted), (None, aux * alpha))
    return float(loss.detach()), next(iter(values.values()), None), separate, replay_error


def add(accumulated, extra):
    if accumulated is None:
        return list(extra)
    for total, partial in zip(accumulated, extra, strict=True):
        total.add_(partial)
    return accumulated


def update(unet, adapters, weights, optimizer, scaler, train, indices, term, propagated, alpha, diagnose):
    optimizer.zero_grad(set_to_none=True)
    primary, auxiliary, calls, replay = [], [], {}, []
    primary_grad, auxiliary_grad = None, None
    for index in indices:
        record, tensors = train[index]
        model = SharedPrediction(unet, record, tensors, "joint")
        targets = {term: terminal_targets(model, propagated, record["id"])[term]} if term else {}
        handoff, extra, grads, replay_error = sample_step(model, adapters, targets, scaler, alpha, weights, diagnose)
        primary.append(handoff)
        if extra is not None:
            auxiliary.append(extra)
        for name, count in model.calls.items():
            calls[name] = calls.get(name, 0) + count
        if diagnose:
            direct, downstream = grads
            primary_grad = add(primary_grad, direct)
            if downstream is not None:
                auxiliary_grad = add(auxiliary_grad, downstream)
                replay.append(replay_error)
    grad_stats = None
    scale = scaler.get_scale()
    if diagnose:
        if auxiliary_grad is not None:
            grad_stats = ratio_stats(primary_grad, auxiliary_grad, scale)
            grad_stats.update(weighted_auxiliary_norm=alpha * grad_stats["auxiliary_norm"],
                              prefix_recomputation_max_abs=max(replay))
        else:
            grad_stats = {"handoff_norm": norm(primary_grad) / scale}
        for index, (parameter, primary_value) in enumerate(zip(weights, primary_grad, strict=True)):
            parameter.grad = primary_value if auxiliary_grad is None else primary_value.add(auxiliary_grad[index], alpha=alpha)
        if any(not isfinite(value) for value in grad_stats.values()) or grad_stats["handoff_norm"] <= 0:
            raise ValueError("Missing or nonfinite loss-specific gradient.")
        if term and grad_stats["weighted_auxiliary_norm"] <= 0:
            raise ValueError("The post-suffix loss yielded no prefix gradient.")
    if not all(isfinite(value) for value in primary + auxiliary):
        raise ValueError("Nonfinite training loss.")
    scaler.unscale_(optimizer)
    total_norm = float(torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True))
    if total_norm <= 0:
        raise ValueError("The combined loss produced no prefix gradient.")
    scaler.step(optimizer)
    scaler.update()
    result = {"handoff_mse": mean(primary), "total_gradient_norm_pre_clip": total_norm,
              "gradient_clipped": total_norm > 1., "unet_forward_calls": calls,
              "loss": mean(primary)}
    if auxiliary:
        result.update(auxiliary_mse=mean(auxiliary), weighted_auxiliary_mse=alpha * mean(auxiliary),
                      loss=mean(primary) + alpha * mean(auxiliary))
    if grad_stats:
        result["loss_gradients"] = grad_stats
    return result


@torch.no_grad()
def evaluate(unet, adapters, rows):
    values = []
    for record, tensors in rows:
        model = SharedPrediction(unet, record, tensors, "joint")
        state = prefix(model)
        with lora.use(adapters, "ema"):
            _, final = suffix(model, state)
        values.append({"id": record["id"], "family": record["family"],
                       "handoff_mse": float(model.mse(state, model.state(HANDOFF))),
                       "terminal_mse": float(model.mse(final, model.state(END)))})
    return {"handoff_mean_mse": mean(row["handoff_mse"] for row in values),
            "terminal_mean_mse": mean(row["terminal_mse"] for row in values), "examples": values}


def train_case(args, train, inputs):
    started = perf_counter()
    prep = args.output / "preparation"
    calibration = read(prep / "calibration.json")
    cache = prep / "train-suffix-targets.safetensors"
    if calibration["inputs"] != inputs or calibration["target_sha256"] != checksum(cache):
        raise ValueError("The calibration and train-only targets must match this fork.")
    propagated = load_file(str(cache))
    if propagated.keys() != {row["id"] for row, _ in train}:
        raise ValueError("The auxiliary target cache must contain only the fixed training examples.")
    term = OBJECTIVES[args.case]
    alpha = calibration["weights"][term] if term else 0.
    dev, _ = load_examples(args.cache, "dev")
    if len(dev) != 8:
        raise ValueError("The fixed development split must have eight examples.")
    settings = inputs | {"case": args.case, "auxiliary": term, "weight": alpha,
                         "calibration_sha256": checksum(prep / "calibration.json"), "planned_additional_updates": 50}
    destination = args.output / "train" / args.case
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "training.json"
    current = destination / "checkpoint.pt"
    report = read(report_path) if report_path.exists() else {
        "inputs": settings, "updates": [], "evaluations": {}, "invocations": [],
    }
    if report["inputs"] != settings:
        raise ValueError("The resumed case has different data, weights or settings.")
    rng = random.Random(SEED)
    order = []
    while len(order) < (START_UPDATE + args.stop_after) * ACCUMULATION:
        order.extend(rng.sample(range(len(train)), len(train)))
    report["status"] = "running"
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_models"):
            unet, adapters = create_model(args)
            weights = lora.parameters(adapters)
            optimizer = torch.optim.AdamW(weights, lr=1e-4, weight_decay=.01, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
            prior = torch.load(current if current.exists() else args.start_checkpoint, map_location="cpu", weights_only=True)
            if current.exists() and prior["provenance"] != settings:
                raise ValueError("The optimizer checkpoint is mismatched.")
            lora.restore(adapters, prior["weights"])
            optimizer.load_state_dict(prior["optimizer"])
            scaler.load_state_dict(prior["scaler"])
            completed = prior["step"] - START_UPDATE
            del prior
        report["updates"] = [row for row in report["updates"] if row["additional_step"] <= completed]
        if completed != len(report["updates"]) or not 0 <= completed <= args.stop_after:
            raise ValueError("The checkpoint and per-step measurements must agree.")
        write_record(report_path, report)
        baseline = args.output / "preparation" / "initial-evaluation.json"
        if not baseline.exists():
            if completed != 0:
                raise ValueError("Missing the shared unmodified B100 evaluation.")
            with meter.measure("evaluation_initial"):
                write_record(baseline, {"train": evaluate(unet, adapters, train), "dev": evaluate(unet, adapters, dev)})
        for step in range(completed + 1, args.stop_after + 1):
            first = (START_UPDATE + step - 1) * ACCUMULATION
            indices = order[first:first + ACCUMULATION]
            label = f"update_{step:02d}"
            with meter.measure(label):
                values = update(unet, adapters, weights, optimizer, scaler, train, indices, term, propagated, alpha,
                                step in CHECKS)
            stage = meter.report()["stages"][label]
            line = values | {"additional_step": step, "examples": [train[i][0]["id"] for i in indices],
                             "seconds": stage["seconds"], "vram": stage}
            report["updates"].append(line)
            if step in (25, 50):
                with meter.measure(f"evaluation_{step}"):
                    report["evaluations"][str(step)] = {"train": evaluate(unet, adapters, train),
                                                       "dev": evaluate(unet, adapters, dev)}
            if step in (*CHECKS, 25, 50):
                checkpoint(current, adapters, optimizer, scaler, START_UPDATE + step, False, settings)
            write_record(report_path, report)
            if step in (*CHECKS, 25, 50) or step % 5 == 0:
                print(args.case, json.dumps(line), flush=True)
        if args.stop_after == 50:
            lora.save(adapters, destination / "adapter.safetensors")
            report["adapter_sha256"] = checksum(destination / "adapter.safetensors")
    report["status"] = "completed" if args.stop_after == 50 else "pilot_passed"
    report["invocations"].append({"start": completed, "end": args.stop_after,
                                  "seconds": perf_counter() - started, "vram": meter.report()})
    report["optimizer_seconds"] = sum(line["seconds"] for line in report["updates"])
    write_record(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sdxl", "cache", "manifest", "suffix", "start-checkpoint", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--holdout-sha", required=True)
    parser.add_argument("--case", choices=OBJECTIVES)
    parser.add_argument("--stop-after", choices=(10, 50), type=int)
    args = parser.parse_args()
    if bool(args.case) != bool(args.stop_after):
        parser.error("Supply a case and a stop point together, or omit both for calibration.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    train, manifest = load_examples(args.cache, "train")
    if len(train) != 32 or checksum(args.manifest) != manifest:
        raise ValueError("Use the existing fixed 32-sample train split.")
    inputs = provenance(args, manifest)
    if args.case:
        train_case(args, train, inputs)
    else:
        prepare(args, train, inputs)


if __name__ == "__main__":
    main()

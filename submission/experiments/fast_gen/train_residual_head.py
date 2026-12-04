"""Cache frozen five-step predictions and learn small terminal residual heads."""

import argparse
from math import isfinite
from pathlib import Path
import random
from statistics import mean

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from compare_steps import read
import distill_lora as lora
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
from residual_head import CONFIGS, context_from_proposal, conv_macs, correct, make_head
from residual_stage import PREFIX, instrument
import synchronized_scene as native
from train_distillation import SEED, SharedPrediction, load_examples
from train_masked_detail import HOLDOUT_SHA
from train_rollout import advance
from train_six_steps import Canvas

UPDATES = 100
BATCH_SIZE = 4
RATE = 3e-4
FIRST_WEIGHT = .2


def provenance(args):
    reports = {name: read(path) for name, path in
               (("inputs", args.manifest), ("development", args.old_manifest), ("locked", args.holdout))}
    ids, families, seeds = set(), set(), set()
    for name in ("development", "locked", "inputs"):
        rows = reports[name]["examples"]
        new_ids = {row["id"] for row in rows}
        new_families = {row["family"] for row in rows}
        new_seeds = {row[key] for key in ("seed", "outpaint_seed") for row in rows}
        if (ids & new_ids or families & new_families or seeds & new_seeds or len(new_ids) != len(rows)
                or len(new_seeds) != 2 * len(rows)):
            raise ValueError(f"Overlapping or duplicated residual training inputs in {name}.")
        if name == "inputs" and (len(rows) != 16 or len(new_families) != 4 or set(
                row["split"] for row in rows) != {"train"}):
            raise ValueError("Expected 16 new prompts and seeds from four training-only families.")
        ids.update(new_ids)
        seeds.update(new_seeds)
        families.update(new_families)
    original = read(args.adapter.with_name("training.json"))
    if (checksum(args.holdout) != HOLDOUT_SHA or original["status"] != "completed"
            or original["config"]["manifest_sha256"] != checksum(args.old_manifest)
            or original["adapter_sha256"] != checksum(args.adapter)
            or checksum(args.source / "synchronized_scene.py") != original["config"]["source_sha256"]):
        raise ValueError("The frozen model, source or locked splits changed.")
    return {"manifest_sha256": checksum(args.manifest), "original_manifest_sha256": checksum(args.old_manifest),
            "heldout_sha256": HOLDOUT_SHA, "prefix_adapter_sha256": checksum(args.adapter),
            "source_sha256": original["config"]["source_sha256"], "prefix": list(PREFIX),
            "code_sha256": {name: checksum(Path(__file__).with_name(name)) for name in
                            ("train_residual_head.py", "residual_head.py", "residual_stage.py")}}


def frozen_context(unet, record, tensors):
    model = SharedPrediction(unet, record, tensors, "joint")
    state = model.state(0)
    for start, end in zip(PREFIX[:-1], PREFIX[1:], strict=True):
        state = advance(model, state, start, end, "student")
    last = PREFIX[-1]
    sigma = tensors["guide"].new_tensor(model.sigmas[last]).to(state.device)
    clean = model.predict_clean(state, last, "student")
    epsilon = (state - clean) / sigma
    guide, noise, edit = (model.tensors[key] for key in ("guide", "noise", "edit"))
    proposal, state17 = context_from_proposal(state - sigma * epsilon, guide, noise, edit, model.sigmas[17])
    if model.calls["student"] != 10:
        raise ValueError("The residual cache must use the same five shared updates as deployment.")
    return {"proposal": proposal, "state17": state17, "guide": guide, "edit": edit, "target": model.state(19)}


@torch.inference_mode()
def prepare(args, config):
    rows, manifest = load_examples(args.cache, "train")
    if manifest != config["manifest_sha256"] or len(rows) != 16:
        raise ValueError("Use the novel training-only teacher cache.")
    output = args.output / "prefix-cache"
    output.mkdir(exist_ok=True)
    first = rows[0]
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_frozen_pipeline"):
            pipe = native.load_pipeline(args.sdxl, "cuda")
            lora.load_for_inference(pipe.unet, args.adapter)
        samples = []
        for record, tensors in rows:
            name = record["id"]
            with meter.measure(name):
                values = frozen_context(pipe.unet, record, tensors)
                path = output / f"{name}.safetensors"
                save_file({key: value.cpu().contiguous() for key, value in values.items()}, str(path))
                samples.append({"id": name, "sha256": checksum(path), "editable_mse": float(masked_mse(
                    values["proposal"], values["target"], values["edit"]))})
        expected = load_file(str(output / f"{first[0]['id']}.safetensors"))
        del values, pipe
        torch.cuda.empty_cache()
        settings = read(args.source / "inputs" / "unified-scene.json")
        row = next(row for row in read(args.manifest)["examples"] if row["id"] == first[0]["id"])
        cfg = settings["synchronization"] | {"seed": row["outpaint_seed"]}
        canvas = Canvas(args.cache, first[0], cfg)
        parity_output = output / "native"
        parity_output.mkdir(exist_ok=True)
        observed = {}

        def capture(initial, context, _terminal):
            observed.update(proposal=initial.cpu(), state17=context.cpu())

        with meter.measure("native_prefix_parity"):
            pipe = native.load_pipeline(args.sdxl, "cuda")
            with instrument(native, len(PREFIX), parity_output, teacher_indices=PREFIX, solver="euler",
                            record_latents=True, adapter=args.adapter, head_case="prefix-only", capture=capture):
                pixels, _ = native.outpaint(pipe, settings["build"] | row, cfg, canvas.guide, canvas.exact)
        for key, value in observed.items():
            torch.testing.assert_close(value, expected[key], atol=2e-5, rtol=0)
        composite = np.rint(canvas.retain[..., None] * canvas.guide + (1 - canvas.retain[..., None]) * pixels)
        if not np.array_equal(composite[canvas.core], canvas.guide[canvas.core]):
            raise ValueError("The native five-step path changed the protected anchor.")
        parity = {key: float((value - expected[key]).abs().max()) for key, value in observed.items()}
    write_record(output / "index.json", {"config": config, "samples": samples,
                 "native_parity_max_abs": parity, "measurements": meter.report()})
    print(f"cached {len(samples)} frozen-prefix predictions and verified native parity", flush=True)


def masked_mse(value, target, mask):
    return ((value - target).square() * mask).sum() / (mask.sum() * value.shape[1])


def train(args, config):
    folder = args.output / "prefix-cache"
    index_path = folder / "index.json"
    index = read(index_path)
    if index["config"] != config or len(index["samples"]) != 16:
        raise ValueError("The cached student and teachers must belong to the same run.")
    weights_path = args.output / "train" / args.case
    weights_path.mkdir(parents=True, exist_ok=True)
    inputs = []
    for row in index["samples"]:
        path = folder / f"{row['id']}.safetensors"
        if checksum(path) != row["sha256"]:
            raise ValueError(f"Modified frozen training input {path}.")
        inputs.append(load_file(str(path)))
    rng = random.Random(SEED)
    order = []
    while len(order) < UPDATES * BATCH_SIZE:
        order.extend(rng.sample(range(len(inputs)), len(inputs)))
    torch.manual_seed(SEED)
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_head"):
            head = make_head(args.case, "cuda")
            optimizer = torch.optim.AdamW(head.parameters(), lr=RATE, weight_decay=.01)
        passes = CONFIGS[args.case][-1]
        updates = []
        for step in range(1, UPDATES + 1):
            label = f"update_{step:03}"
            selected = order[(step - 1) * BATCH_SIZE:step * BATCH_SIZE]
            with meter.measure(label):
                batch = {key: torch.cat([inputs[i][key] for i in selected]).to("cuda") for key in inputs[0]}
                optimizer.zero_grad(set_to_none=True)
                mask, target = batch["edit"], batch["target"]
                preds = correct(head, batch["proposal"], batch["state17"], batch["guide"], mask, passes)
                losses = [masked_mse(pred, target, mask) for pred in preds]
                loss = ((1 - FIRST_WEIGHT) * losses[-1] + FIRST_WEIGHT * losses[0]) if passes == 2 else losses[0]
                loss.backward()
                grad = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
                if not isfinite(float(loss)) or grad <= 0 or not torch.equal(
                        preds[-1].detach().masked_select(~mask), batch["guide"].masked_select(~mask)):
                    raise ValueError("Nonfinite, zero or out-of-mask update.")
                optimizer.step()
            values = meter.report()["stages"][label]
            updates.append({"step": step, "loss": float(loss.detach()), "gradient_norm": grad,
                            "examples": [index["samples"][i]["id"] for i in selected],
                            "terminal_mse_by_pass": [float(item.detach()) for item in losses], "vram": values})
            if step in (1, 10, UPDATES):
                print(f"{args.case} {step}/{UPDATES}: {updates[-1]['loss']:.6f}, {values['seconds']:.3f}s",
                      flush=True)
        weights = weights_path / "head.safetensors"
        save_file({key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()}, str(weights))
        parameters = sum(parameter.numel() for parameter in head.parameters())
    size = inputs[0]["edit"].shape[-2:]
    write_record(weights_path / "training.json", config | {
        "case": args.case, "prefix_cache_sha256": checksum(index_path), "head_sha256": checksum(weights),
        "config": CONFIGS[args.case], "parameters": parameters, "conv_macs": conv_macs(args.case, *size),
        "updates": updates, "batch_size": BATCH_SIZE, "learning_rate": RATE, "seed": SEED,
        "first_pass_weight": FIRST_WEIGHT if passes == 2 else None,
        "optimizer_seconds": sum(row["vram"]["seconds"] for row in updates),
        "mean_last_ten_sample_mse": mean(row["terminal_mse_by_pass"][-1] for row in updates[-10:]),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "old-manifest", "holdout", "source", "adapter", "cache", "sdxl", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", choices=tuple(CONFIGS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = provenance(args)
    if args.case:
        train(args, config)
    else:
        prepare(args, config)


if __name__ == "__main__":
    main()

"""Fit the error predictor on the 16 training-only frozen proposals."""

import argparse
from math import isfinite
from pathlib import Path
import random
from statistics import mean

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from compare_steps import read
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
from roi_policy import CONTEXT, CORE, ERROR_SCALE, FEATHER, STRIDE, ErrorPredictor, residual_energy, select_boxes
from train_distillation import SEED

UPDATES = 160
ACCUMULATION = 4
LEARNING_RATE = 3e-4
TILE_WIDTH = 144


def load_training(args):
    previous = read(args.cached / "index.json")
    cache_config = previous["config"]
    manifest = read(args.manifest)["examples"]
    families = {row["id"]: row["family"] for row in manifest}
    if (cache_config["manifest_sha256"] != checksum(args.manifest)
            or cache_config["prefix_adapter_sha256"] != checksum(args.adapter)
            or len(families) != 16 or len(set(families.values())) != 4
            or {row["split"] for row in manifest} != {"train"}
            or set(families) != {row["id"] for row in previous["samples"]}):
        raise ValueError("Expected the frozen prefix cache of 16 train-only inputs.")
    items = {}
    for row in previous["samples"]:
        path = args.cached / f"{row['id']}.safetensors"
        if checksum(path) != row["sha256"]:
            raise ValueError(f"The training cache changed: {path}")
        tensors = load_file(str(path), device="cuda")
        proposal, context, guide, edit, teacher = (tensors[k] for k in ("proposal", "state17", "guide", "edit", "target"))
        energy = residual_energy(proposal, teacher)
        items[row["id"]] = (proposal, context, guide, edit, energy)
    return items, families, cache_config


def fit(items, ids):
    torch.manual_seed(SEED)
    net = ErrorPredictor().to("cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE)
    rng = random.Random(SEED)
    losses = []
    for _ in range(UPDATES):
        examples = rng.sample(list(ids), ACCUMULATION)
        proposal, context, guide, edit, energy = (torch.cat(tensors) for tensors in zip(
            *(items[name] for name in examples), strict=True))
        opt.zero_grad(set_to_none=True)
        estimate = net(proposal, context, guide, edit)
        error = F.smooth_l1_loss(estimate, torch.log1p(energy / ERROR_SCALE), reduction="none")
        loss = (error * edit).sum() / edit.sum()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    if not all(isfinite(loss) for loss in losses):
        raise ValueError("Nonfinite error predictor loss.")
    return net.eval(), {"first": losses[0], "last_10_mean": mean(losses[-10:]), "updates": UPDATES}


@torch.no_grad()
def validate(net, items, ids):
    results = []
    for name in ids:
        proposal, context, guide, edit, energy = items[name]
        predicted = net(proposal, context, guide, edit)
        choices = {"geometry": select_boxes(edit, TILE_WIDTH),
                   "learned": select_boxes(edit, TILE_WIDTH, predicted),
                   "oracle": select_boxes(edit, TILE_WIDTH, energy)}
        total = float((energy * edit).sum())
        if total <= 0:
            raise ValueError("No target residual for held-family evaluation.")
        captured = {key: sum(float(energy[..., y:y + CORE, x:x + CORE].sum()) for y, x in boxes) / total
                    for key, boxes in choices.items()}
        results.append({"id": name, "boxes_yx": choices, "energy_fraction": captured})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cached", "manifest", "adapter", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_frozen_cache"):
            items, families, source = load_training(args)
        held_families = []
        for family in sorted(set(families.values())):
            train = sorted(name for name, kind in families.items() if kind != family)
            held = sorted(set(families) - set(train))
            with meter.measure(f"holdout_{family}"):
                net, training = fit(items, train)
                scores = validate(net, items, held)
            held_families.append({"family": family, "train_ids": train, "validation": scores, "training": training})
            print(f"Held family {family}: evaluated {len(scores)} scenes", flush=True)
        with meter.measure("all_training"):
            net, training = fit(items, sorted(items))
            model = args.output / "error-predictor.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(model))
    out_of_family = [row for fold in held_families for row in fold["validation"]]
    write_record(args.output / "training.json", {
        "weights_sha256": checksum(model), "prefix_cache_sha256": checksum(args.cached / "index.json"),
        "source": source, "trained_ids": sorted(items), "held_family_checks": held_families,
        "held_family_mean_energy_fraction": {key: mean(row["energy_fraction"][key] for row in out_of_family)
                                             for key in ("geometry", "learned", "oracle")},
        "training": training, "seed": SEED, "learning_rate": LEARNING_RATE, "batch": ACCUMULATION,
        "design": {"core_latent": CORE, "crop_latent": CONTEXT, "stride": STRIDE, "feather": FEATHER,
                   "error_scale": ERROR_SCALE, "parameters": sum(p.numel() for p in net.parameters())},
        "vram": meter.report(),
    })


if __name__ == "__main__":
    main()

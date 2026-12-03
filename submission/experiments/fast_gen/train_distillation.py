"""Train the paired endpoint, consistency and middle-direction objectives on KCLOUD."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
from time import perf_counter

from diffusers import UNet2DConditionModel
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from cache_teacher import MIDDLE, POSITIONS
import distill_lora as lora
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.scene_io import checksum, write_record
from synchronized_scene import window_weights


MODES = ("endpoint", "consistency", "cached-direction", "student-direction", "prefix")
SEED = 378130
EMA = .99
DIRECTION = .25
JOINT_FORWARD = ("joint", "joint-uncheckpointed")


def training_interval(hop, objective):
    if objective == "prefix":
        return POSITIONS[0], None, POSITIONS[2]
    return POSITIONS[hop], MIDDLE[hop], POSITIONS[hop + 1]


class SharedPrediction:
    def __init__(self, unet, record, tensors, memory):
        self.unet, self.memory = unet, memory
        self.tensors = {name: value.to("cuda") for name, value in tensors.items()}
        self.sigmas = record["schedule"]["active_sigmas"]
        self.times = torch.tensor(record["schedule"]["active_timesteps"], device="cuda", dtype=torch.float32)
        self.guidance = record["schedule"]["guidance"]
        width, height = record["resolution_px"]
        tile_px, scale = record["tile_px"], record["vae_scale"]
        self.tile = tile_px // scale
        self.offset = (width - tile_px) // scale
        self.weights = window_weights(self.tile, self.tile - self.offset, "cuda")
        self.time_ids = [torch.tensor([[height, width, 0, x, height, tile_px]], device="cuda", dtype=unet.dtype).repeat(2, 1)
                         for x in (0, width - tile_px)]
        self.paired = memory in ("paired", *JOINT_FORWARD)
        self.chunks = (slice(None),) if self.paired else (slice(0, 1), slice(1, 2))
        self.calls = dict(student=0, replay=0, ema_target=0, middle_teacher=0)

    def state(self, index):
        return self.tensors[f"state_{index}"]

    def project(self, value, index):
        protected = self.tensors["guide"] + self.sigmas[index] * self.tensors["noise"]
        return torch.where(self.tensors["edit"], value, protected)

    def mse(self, first, second):
        mask = self.tensors["edit"]
        return ((first - second).square() * mask).sum() / (mask.sum() * first.shape[1])

    def normalized(self, state, index):
        sigma = torch.tensor(self.sigmas[index], dtype=torch.float32)
        return state / (sigma.square() + 1).sqrt()

    def tile_output(self, normalized, index, crop, branch, role):
        position = crop * self.offset
        data = normalized[..., position:position + self.tile].to(self.unet.dtype)
        if self.paired:
            data = torch.cat((data, data))
        self.calls[role] += 1
        return self.unet(
            data, self.times[index], encoder_hidden_states=self.tensors["embedding"][branch],
            added_cond_kwargs={"text_embeds": self.tensors["pooled"][branch], "time_ids": self.time_ids[crop][branch]},
            return_dict=False,
        )[0].float()

    def raw_outputs(self, normalized, index, role):
        return [self.tile_output(normalized, index, crop, branch, role)
                for crop in (0, 1) for branch in self.chunks]

    def fused_clean(self, state, index, outputs):
        tiles = outputs if self.paired else [torch.cat(outputs[:2]), torch.cat(outputs[2:])]
        clean = []
        for crop, (raw, weight) in enumerate(zip(tiles, self.weights, strict=True)):
            no, yes = raw.chunk(2)
            epsilon = no + self.guidance * (yes - no)
            position = crop * self.offset
            local_clean = state[..., position:position + self.tile] - self.sigmas[index] * epsilon
            clean.append(F.pad(local_clean * weight, (position, (1 - crop) * self.offset)))
        return clean[0] + clean[1]

    def consistency(self, state, index, clean):
        time = self.times[index] * 10
        denom = time.square() + .25
        return .25 / denom * self.normalized(state, index) + time / denom.sqrt() * clean

    def predict_clean(self, state, index, role):
        return self.fused_clean(state, index, self.raw_outputs(self.normalized(state, index), index, role))

    def advance(self, state, velocity, first, last):
        return self.project(state + (self.sigmas[last] - self.sigmas[first]) * velocity, last)

    def loss(self, objective, adapters, state, clean, first, middle, last):
        if objective == "consistency":
            with torch.no_grad(), lora.use(adapters, "ema"):
                target_state = self.state(last)
                target = (target_state if last == 19 else self.consistency(
                    target_state, last, self.predict_clean(target_state, last, "ema_target"),
                ))
            return self.mse(self.consistency(state, first, clean), target), None

        delta = self.sigmas[last] - self.sigmas[first]
        velocity = (state - clean) / self.sigmas[first]
        endpoint = self.mse(self.advance(state, velocity, first, last), self.state(last))
        if objective in {"endpoint", "prefix"}:
            return endpoint, None
        with torch.no_grad():
            if objective == "cached-direction":
                target = self.tensors[f"velocity_{middle}"]
            else:
                advance = self.sigmas[middle] - self.sigmas[first]
                current = self.project(state + advance * velocity.detach(), middle)
                with lora.use(adapters, "base"):
                    predicted = self.predict_clean(current, middle, "middle_teacher")
                target = (current - predicted) / self.sigmas[middle]
        direction = self.mse(delta * velocity, delta * target)
        return endpoint + DIRECTION * direction, direction

    def train_sample(self, hop, objective, adapters, scaler):
        first, middle, last = training_interval(hop, objective)
        state = self.state(first)
        normalized = self.normalized(state, first)
        if self.memory in JOINT_FORWARD:
            outputs = self.raw_outputs(normalized, first, "student")
            clean = self.fused_clean(state, first, outputs)
            loss, direction = self.loss(objective, adapters, state, clean, first, middle, last)
            scaler.scale(loss / 4).backward()
            return float(loss.detach()), float(direction.detach()) if direction is not None else None
        with torch.no_grad():
            measured = self.raw_outputs(normalized, first, "student")
        outputs = [value.requires_grad_() for value in measured]
        clean = self.fused_clean(state, first, outputs)
        loss, direction = self.loss(objective, adapters, state, clean, first, middle, last)
        # The small fused graph supplies the exact VJP for each crop and CFG branch.
        gradients = torch.autograd.grad(scaler.scale(loss / 4), outputs)
        for (crop, branch), gradient in zip(((crop, branch) for crop in (0, 1) for branch in self.chunks),
                                            gradients, strict=True):
            offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if self.memory == "offload" else nullcontext()
            with offload:
                raw = self.tile_output(normalized, first, crop, branch, "replay")
            raw.backward(gradient)
        return float(loss.detach()), float(direction.detach()) if direction is not None else None


def load_examples(cache, split):
    manifest = json.loads((cache / "cache-report.json").read_text())
    selected = [row for row in manifest["records"] if row["split"] == split]
    examples = []
    for row in selected:
        path = cache / row["id"] / "teacher.safetensors"
        if checksum(path) != row["cache_sha256"]:
            raise ValueError(f"Changed teacher sample: {path}")
        examples.append((row, load_file(str(path))))
    return examples, manifest["manifest_sha256"]


@torch.no_grad()
def development(unet, adapters, rows, method, memory):
    errors = []
    for index, (record, tensors) in enumerate(rows):
        hop = index % 4
        model = SharedPrediction(unet, record, tensors, memory)
        first, middle, last = training_interval(hop, method)
        begin = model.state(first)
        clean = model.predict_clean(begin, first, "student")
        loss, _ = model.loss(method, adapters, begin, clean, first, middle, last)
        errors.append(float(loss))
    return sum(errors) / len(errors) if errors else None


def checkpoint(path, adapters, optimizer, scaler, completed, ema, provenance):
    payload = {"step": completed, "weights": lora.state(adapters), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict(), "provenance": provenance}
    if ema:
        payload["ema"] = lora.state(adapters, ema=True)
    scratch = path.with_suffix(".tmp")
    torch.save(payload, scratch)
    scratch.replace(path)


def train(args):
    began = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, manifest = load_examples(args.cache, "train")
    if not rows:
        raise ValueError("The approved training split has no cached states.")
    dev, _ = load_examples(args.cache, "dev") if args.updates > 1 else ([], manifest)
    settings = {"objective": args.objective, "updates": args.updates, "accumulation": 4, "memory_mode": args.memory,
                "rank": lora.RANK, "seed": SEED, "learning_rate": 1e-4, "ema_decay": EMA,
                "direction_weight": DIRECTION, "manifest_sha256": manifest,
                "phase_start_sha256": checksum(args.resume) if args.resume else None}
    if args.initialize_adapter:
        origin = json.loads(args.initialize_adapter.with_name("training.json").read_text())
        adapter_sha = checksum(args.initialize_adapter)
        if (len(rows) != 32 or len(dev) != 8 or origin["status"] != "completed"
                or origin["settings"]["objective"] != "endpoint" or origin["settings"]["updates"] != 500
                or origin["settings"]["manifest_sha256"] != manifest or origin["adapter_sha256"] != adapter_sha):
            raise ValueError("Prefix training uses the paired 500-update endpoint adapter and team split.")
        first, _, last = training_interval(0, args.objective)
        settings.update(initial_adapter_sha256=adapter_sha, teacher_indices=[first, last])
        rng = random.Random(SEED)
        order = []
        while len(order) < 4 * args.updates:
            order.extend(rng.sample(range(len(rows)), len(rows)))
    report_path = args.output / "training.json"
    report = {"status": "running", "settings": settings, "updates": [], "development": []}
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old["settings"] == settings:
            report["updates"], report["development"] = old["updates"], old["development"]
    write_record(report_path, report)
    ema = args.objective == "consistency"
    current = args.output / "checkpoint.pt"
    with MemoryBudget(BUDGET_BYTES) as meter:
        with meter.measure("load_frozen_unet"):
            unet = UNet2DConditionModel.from_pretrained(
                args.sdxl, subfolder="unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
            ).to("cuda")
            adapters = lora.install(unet)
            if ema:
                lora.start_ema(adapters)
            weights = lora.parameters(adapters)
            if args.memory != "joint-uncheckpointed":
                unet.enable_gradient_checkpointing()
            unet.train()
            scaler = torch.amp.GradScaler("cuda", init_scale=64., growth_interval=2000)
            optimizer = torch.optim.AdamW(weights, lr=1e-4, weight_decay=.01, fused=True)
            saved = current if current.exists() else args.resume
            initial = 0
            if saved:
                prior = torch.load(saved, map_location="cpu", weights_only=True)
                if prior["provenance"]["manifest_sha256"] != manifest:
                    raise ValueError("Checkpoint training inputs differ from the approved manifest.")
                initial = prior["step"]
                if saved == current and prior["provenance"] != settings:
                    raise ValueError("Resume the checkpoint with its original training settings.")
                if saved == args.resume and (initial != args.updates - 100
                        or prior["provenance"]["objective"] != "endpoint"
                        or prior["provenance"]["memory_mode"] != args.memory):
                    raise ValueError("A direction ablation must fork the paired endpoint training exactly 100 updates early.")
                lora.restore(adapters, prior["weights"])
                if ema and "ema" in prior:
                    lora.restore(adapters, prior["ema"], ema=True)
                optimizer.load_state_dict(prior["optimizer"])
                scaler.load_state_dict(prior["scaler"])
                del prior
            elif args.initialize_adapter:
                lora.restore(adapters, load_file(str(args.initialize_adapter)))
            if args.save_initial and not saved:
                lora.save(adapters, args.output / "initial-adapter.safetensors")
            report["updates"] = [row for row in report["updates"] if row["step"] <= initial]
            report["development"] = [row for row in report["development"] if row["step"] <= initial]
            report["trainable_parameters"] = sum(parameter.numel() for parameter in weights)
            report["start_step"] = initial

        with meter.measure("training"):
            for step in range(initial + 1, args.updates + 1):
                tick = perf_counter()
                rng = random.Random(SEED + step)
                optimizer.zero_grad(set_to_none=True)
                losses, directions, calls = [], [], {}
                sample_indices = (order[4 * (step - 1):4 * step] if args.initialize_adapter
                                  else [rng.randrange(len(rows)) for _ in range(4)])
                for hop, sample_index in enumerate(sample_indices):
                    record, tensors = rows[sample_index]
                    predictor = SharedPrediction(unet, record, tensors, args.memory)
                    loss, direction = predictor.train_sample(hop, args.objective, adapters, scaler)
                    losses.append(loss)
                    if direction is not None:
                        directions.append(direction)
                    for key, value in predictor.calls.items():
                        calls[key] = calls.get(key, 0) + value
                scaler.unscale_(optimizer)
                gradient = float(torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True))
                if (step == initial + 1 and gradient <= 0) or not all(torch.isfinite(torch.tensor(losses))):
                    raise RuntimeError("The training update did not produce a finite, nonzero gradient.")
                scaler.step(optimizer)
                scaler.update()
                if ema:
                    lora.update_ema(adapters, EMA)
                torch.cuda.synchronize()
                elapsed = perf_counter() - tick
                row = {"step": step, "loss": sum(losses) / 4, "gradient_l2": gradient,
                       "seconds": elapsed, "unet_calls": calls}
                if directions:
                    row["direction_loss"] = sum(directions) / len(directions)
                report["updates"].append(row)
                if step == initial + 1 or step % 10 == 0 or step == args.updates:
                    print(f"{args.objective} {step}/{args.updates} loss={row['loss']:.6f} "
                          f"grad={gradient:.6f} sec/update={elapsed:.2f}", flush=True)
                    report["vram"] = meter.report()
                    if args.initialize_adapter and step in {1, 10}:
                        row["device_peak_through_update_bytes"] = report["vram"]["device_used_peak_bytes"]
                    write_record(report_path, report)
                if step % 50 == 0 or step in (args.fork_step, args.updates):
                    checkpoint(current, adapters, optimizer, scaler, step, ema, settings)
                    if step == args.fork_step:
                        checkpoint(args.output / "fork.pt", adapters, optimizer, scaler, step, ema, settings)
                if dev and step in {100, 250, args.updates}:
                    before = perf_counter()
                    score = development(unet, adapters, dev, args.objective, args.memory)
                    report["development"].append({"step": step, "loss": score, "seconds": perf_counter() - before})

        lora.save(adapters, args.output / "adapter.safetensors")
    report.update(status="completed", seconds=perf_counter() - began, vram=meter.report(),
                  optimizer_seconds=sum(row["seconds"] for row in report["updates"]),
                  adapter_sha256=checksum(args.output / "adapter.safetensors"))
    write_record(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "sdxl", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-adapter", type=Path)
    parser.add_argument("--objective", choices=MODES, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--fork-step", type=int)
    parser.add_argument("--memory", choices=(*JOINT_FORWARD, "paired", "split", "offload"), default="paired")
    parser.add_argument("--save-initial", action="store_true")
    args = parser.parse_args()
    if (args.objective in {"cached-direction", "student-direction"}) != (args.resume is not None):
        parser.error("The two direction objectives require the common endpoint fork.")
    if (args.objective == "prefix") != (args.initialize_adapter is not None):
        parser.error("The prefix objective starts from the completed endpoint adapter.")
    train(args)


if __name__ == "__main__":
    main()

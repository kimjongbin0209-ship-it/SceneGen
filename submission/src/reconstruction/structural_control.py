"""Train a narrow, randomly initialized ControlNet with residual outputs sized for frozen SDXL."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET
from .lora import ADAPTER_FILE, activate_adapter, encode_text, release_cuda
from .mask_comparison import INDOOR
from .town_memory import guide_image
from .visibility_cnn import features, load_model, predict, projection


SEED = 378504


def condition(p):
    x = features(p)
    return np.stack((x[2], x[4] * p.supported, p.supported)).astype(np.float32)


def branch():
    from diffusers import ControlNetModel

    model = ControlNetModel(
        in_channels=4,
        conditioning_channels=3,
        down_block_types=("DownBlock2D",) * 3,
        mid_block_type="UNetMidBlock2D",
        block_out_channels=(16, 32, 64),
        layers_per_block=2,
        norm_num_groups=8,
        attention_head_dim=4,
        conditioning_embedding_out_channels=(8, 8, 16, 16),
    )

    # Official ControlNet zero-convolutions, widened only at the SDXL residual interface.
    def head(cin, cout):
        layer = nn.Conv2d(cin, cout, 1)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer

    widths = (320, 320, 320, 320, 640, 640, 640, 1280, 1280)
    if len(widths) != len(model.controlnet_down_blocks):
        raise ValueError("Unexpected SDXL residual topology")
    model.controlnet_down_blocks = nn.ModuleList(
        head(layer.in_channels, w) for layer, w in zip(model.controlnet_down_blocks, widths)
    )
    model.controlnet_mid_block = head(64, 1280)
    return model


def residuals(net, z, t, cond, prompt):
    down, mid = net(
        z.float(), t, encoder_hidden_states=prompt, controlnet_cond=cond.float(), return_dict=False
    )
    return {
        "down_block_additional_residuals": tuple(x.to(z.dtype) for x in down),
        "mid_block_additional_residual": mid.to(z.dtype),
    }


def attach(pipe, path, controls, size, *, device="cuda"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = branch().eval().requires_grad_(False).to(device)
    net.load_state_dict(checkpoint["weights"])
    cond = torch.from_numpy(controls)
    if cond.ndim == 3:
        cond = cond.unsqueeze(0)
    cond = F.interpolate(cond, size=(size[1], size[0]), mode="nearest").to(device)

    def hook(_module, args, kwargs):
        z, t = args[:2]
        if len(z) % len(cond):
            raise ValueError("Control images do not match the denoising batch")
        batch = cond if len(z) == len(cond) else cond.repeat(len(z) // len(cond), 1, 1, 1)
        kwargs.update(residuals(net, z, t, batch, kwargs["encoder_hidden_states"]))
        return args, kwargs

    return pipe.unet.register_forward_pre_hook(hook, with_kwargs=True)


def choose(rows, split, count):
    selected = []
    scenes = sorted({r["scene"] for r in rows if r["id"].startswith(split + "/")})
    for scene in scenes:
        for route in ("yaw", "translation"):
            group = sorted(
                [r for r in rows if r["scene"] == scene and r["route"] == route], key=lambda x: x["id"]
            )
            ids = np.linspace(0, len(group) - 1, min(count, len(group)), dtype=int)
            selected.extend(group[i] for i in ids)
    return selected


def latents(root, rows, vae, cnn):
    out = []
    with torch.no_grad():
        for r in rows:
            with np.load(root / (r["id"] + ".npz")) as d:
                p = projection(d)
                mask = predict(p, cnn)
                pixels = np.stack((d["target"], guide_image(p, mask)))
                image = torch.from_numpy(pixels).permute(0, 3, 1, 2).to("cuda", torch.float32) / 127.5 - 1
                z = (vae.encode(image).latent_dist.mode() * vae.config.scaling_factor).cpu()
                m = F.interpolate(
                    torch.from_numpy(mask.astype(np.float32))[None, None], size=z.shape[-2:], mode="nearest"
                )
                out.append((z, m, torch.from_numpy(condition(p))[None]))
    return out


def noise_loss(net, unet, scheduler, example, text, pooled, generator, time=None):
    z, mask, cond = (x.to("cuda") for x in example)
    t = (
        torch.randint(100, 850, (1,), device="cuda", generator=generator)
        if time is None
        else torch.tensor([time], device="cuda")
    )
    noise = torch.randn(z[:1].shape, device="cuda", generator=generator)
    a, b = scheduler.add_noise(z, noise.expand_as(z), t).chunk(2)
    mixed = (a * mask + b * (1 - mask)).to(unet.dtype)
    size = torch.tensor(
        [[z.shape[-2] * 8, z.shape[-1] * 8, 0, 0, z.shape[-2] * 8, z.shape[-1] * 8]],
        device="cuda",
        dtype=unet.dtype,
    )
    pred = unet(
        mixed,
        t,
        text,
        added_cond_kwargs={"text_embeds": pooled, "time_ids": size},
        **residuals(net, mixed, t, cond, text),
        return_dict=False,
    )[0]
    seam = mask * F.max_pool2d(1 - mask, 3, 1, 1)
    weight = mask + 0.1 * (1 - mask) + 0.5 * seam
    return ((pred.float() - noise).square() * weight).sum() / (4 * weight.sum())


def train(args):
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLInpaintPipeline
    from .cuda import MemoryBudget
    from .frozen_linear import offload_frozen_linears

    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows = json.loads((args.pairs / "pairs.json").read_text())["rows"]
    tr, va = choose(rows, "train", 6), choose(rows, "val", 2)
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    with MemoryBudget(BUDGET) as mem:
        with mem.measure("cache"):
            text, pooled = (x.to("cuda", torch.bfloat16) for x in encode_text(args.sdxl, [INDOOR])[INDOOR])
            vae = (
                AutoencoderKL.from_pretrained(
                    args.sdxl,
                    subfolder="vae",
                    variant="fp16",
                    torch_dtype=torch.float32,
                    local_files_only=True,
                )
                .eval()
                .to("cuda")
            )
            cnn = load_model(args.cnn)
            train_data, dev_data = (latents(args.pairs, v, vae, cnn) for v in (tr, va))
            del vae, cnn
            release_cuda()
        with mem.measure("frozen_sdxl_and_random_control"):
            pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
                args.sdxl,
                variant="fp16",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                add_watermarker=False,
            )
            activate_adapter(pipe, args.adapter)
            unet = pipe.unet.requires_grad_(False)
            del pipe
            offload_frozen_linears(unet, 2304)
            unet.to("cuda").eval()
            unet.enable_gradient_checkpointing()
            net = branch().to("cuda")
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003)
            scheduler = DDPMScheduler.from_pretrained(args.sdxl, subfolder="scheduler", local_files_only=True)
        best = float("inf")
        with mem.measure("train"):
            generator = torch.Generator(device="cuda").manual_seed(SEED)
            for step in range(args.steps + 1):
                if step:
                    net.train()
                    loss = noise_loss(
                        net,
                        unet,
                        scheduler,
                        train_data[rng.integers(len(train_data))],
                        text,
                        pooled,
                        generator,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                if step % 25 == 0 or step == args.steps:
                    net.eval()
                    with torch.no_grad():
                        score = float(
                            np.mean(
                                [
                                    float(
                                        noise_loss(
                                            net,
                                            unet,
                                            scheduler,
                                            x,
                                            text,
                                            pooled,
                                            torch.Generator(device="cuda").manual_seed(SEED + i),
                                            [200, 400, 600][i % 3],
                                        )
                                    )
                                    for i, x in enumerate(dev_data)
                                ]
                            )
                        )
                    history.append({"step": step, "dev_noise_mse": score})
                    print(step, score, flush=True)
                    if step and score < best:
                        best = score
                        torch.save({"weights": net.state_dict(), "step": step}, args.output / "control.pt")
    path = args.output / "control.pt"
    write_report(
        args.output / "training.json",
        {
            "seed": SEED,
            "steps": args.steps,
            "dev": history,
            "lr": 0.0003,
            "parameters": sum(p.numel() for p in net.parameters()),
            "train_ids": [r["id"] for r in tr],
            "val_ids": [r["id"] for r in va],
            "selected_step": torch.load(path, weights_only=True)["step"],
            "weights_sha256": digest(path),
            "fixed_lora_sha256": digest(args.adapter / ADAPTER_FILE),
            "mask_sha256": digest(args.cnn),
            "vram": mem.report(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("sdxl", "adapter", "cnn", "pairs", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--steps", type=int, default=150)
    train(p.parse_args())

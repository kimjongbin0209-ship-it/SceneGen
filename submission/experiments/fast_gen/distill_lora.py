"""Small attention LoRA for the team-trained shared SDXL sampler."""

from contextlib import contextmanager
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F


RANK = 4
ATTENTION = ("to_q", "to_k", "to_v", "to_out.0")


class AttentionLoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        options = {"device": base.weight.device, "dtype": torch.float32}
        self.down = nn.Parameter(torch.empty(RANK, base.in_features, **options))
        self.up = nn.Parameter(torch.zeros(base.out_features, RANK, **options))
        nn.init.normal_(self.down, std=1 / RANK)
        self.mode = "online"

    def forward(self, value):
        output = self.base(value)
        if self.mode == "base":
            return output
        if self.mode == "prefix":
            down, up = self.prefix_down, self.prefix_up
        else:
            down, up = (self.ema_down, self.ema_up) if self.mode == "ema" else (self.down, self.up)
        return output + F.linear(F.linear(value, down.to(value.dtype)), up.to(value.dtype))


def install(unet):
    unet.requires_grad_(False)
    targets = [(name, module) for name, module in unet.named_modules()
               if isinstance(module, nn.Linear) and name.endswith(ATTENTION)]
    if not targets:
        raise ValueError("No SDXL attention projections found for LoRA.")
    adapters = {}
    for name, module in targets:
        parent, child = name.rsplit(".", 1)
        adapter = AttentionLoRA(module)
        setattr(unet.get_submodule(parent), child, adapter)
        adapters[name] = adapter
    return adapters


def parameters(adapters):
    return [factor for adapter in adapters.values() for factor in (adapter.down, adapter.up)]


@contextmanager
def use(adapters, mode):
    previous = [adapter.mode for adapter in adapters.values()]
    for adapter in adapters.values():
        adapter.mode = mode
    try:
        yield
    finally:
        for adapter, old in zip(adapters.values(), previous, strict=True):
            adapter.mode = old


@torch.no_grad()
def start_ema(adapters):
    for adapter in adapters.values():
        for name in ("down", "up"):
            adapter.register_buffer(f"ema_{name}", getattr(adapter, name).detach().clone(), persistent=False)


@torch.no_grad()
def update_ema(adapters, decay):
    for adapter in adapters.values():
        for name in ("down", "up"):
            getattr(adapter, f"ema_{name}").lerp_(getattr(adapter, name), 1 - decay)


def state(adapters, *, ema=False):
    prefix = "ema_" if ema else ""
    return {f"{name}.{key}": getattr(layer, prefix + key).detach().cpu().contiguous()
            for name, layer in adapters.items() for key in ("down", "up")}


@torch.no_grad()
def restore(adapters, weights, *, ema=False):
    names = {f"{name}.{factor}" for name in adapters for factor in ("down", "up")}
    if set(weights) != names:
        raise ValueError("LoRA weights do not match the SDXL attention projections.")
    prefix = "ema_" if ema else ""
    for name, layer in adapters.items():
        for factor in ("down", "up"):
            getattr(layer, prefix + factor).copy_(weights[f"{name}.{factor}"])


def save(adapters, path, *, ema=False):
    save_file(state(adapters, ema=ema), str(path), metadata={"rank": str(RANK), "alpha": str(RANK)})


def load_for_inference(unet, path, *, prefix=None):
    adapters = install(unet)
    restore(adapters, load_file(str(Path(path))))
    if prefix is not None:
        weights = load_file(str(prefix))
        factors = {(name, key): getattr(layer, key) for name, layer in adapters.items() for key in ("down", "up")}
        if weights.keys() != {f"{name}.{key}" for name, key in factors}:
            raise ValueError("Prefix LoRA weights do not match the SDXL attention projections.")
        for (name, key), factor in factors.items():
            value = weights[f"{name}.{key}"]
            if value.shape != factor.shape:
                raise ValueError(f"Prefix LoRA shape mismatch at {name}.{key}.")
            adapters[name].register_buffer(f"prefix_{key}", value.to(factor), persistent=False)
        for layer in adapters.values():
            layer.mode = "prefix"
    unet.requires_grad_(False)
    return adapters

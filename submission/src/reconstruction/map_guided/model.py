"""Trainable grounding and spatial adapters for the frozen four-channel SDXL Base."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .layout import CLASSES, MAX_LANDMARKS
from ..bundle import digest


GROUNDING_BLOCKS = (
    "down_blocks.1.attentions.0.transformer_blocks.0",
    "mid_block.attentions.0.transformer_blocks.0",
)
GROUPS = ("grounding", "geometry")
PHRASE_DIM = 1280  # Pooled projection from SDXL Base's second frozen text encoder.
GROUND_DIM = 256


class GroundingEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", torch.arange(8), persistent=False)
        self.projection = nn.Sequential(nn.Linear(PHRASE_DIM + 64, 512), nn.SiLU(), nn.Linear(512, GROUND_DIM))

    def forward(self, boxes, phrases, mask, strength=1.0):
        dtype = self.projection[0].weight.dtype
        device = self.frequencies.device
        angles = boxes.to(device, torch.float32)[..., None] * (torch.pi * 2 ** self.frequencies)
        fourier = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        inputs = torch.cat((phrases.to(device, dtype), fourier.to(dtype)), dim=-1)
        tokens = self.projection(inputs)
        return tokens, mask.to(tokens.device), strength


class UngroundedBlock(nn.Module):
    def forward(self, hidden, grounding):
        return hidden


class GatedGrounding(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.visual_norm = nn.LayerNorm(channels)
        self.visual = nn.Linear(channels, GROUND_DIM)
        self.query = nn.Linear(GROUND_DIM, GROUND_DIM, bias=False)
        self.key_value = nn.Linear(GROUND_DIM, 2 * GROUND_DIM, bias=False)
        self.output = nn.Linear(GROUND_DIM, channels)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, hidden, grounding):
        tokens, mask, strength = grounding
        batch, length, _ = hidden.shape
        tokens = tokens.to(device=hidden.device, dtype=hidden.dtype)
        mask = mask.to(hidden.device)
        visual = self.visual(self.visual_norm(hidden))
        query = self.query(visual).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        keys, values = self.key_value(torch.cat((visual, tokens), dim=1)).chunk(2, dim=-1)
        keys = keys.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        values = values.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        available = torch.cat((mask.new_ones((batch, length)), mask), dim=1)
        attended = F.scaled_dot_product_attention(query, keys, values, attn_mask=available[:, None, None])
        update = self.output(attended.transpose(1, 2).reshape(batch, length, GROUND_DIM))
        gate = self.gate.tanh().to(device=hidden.device, dtype=hidden.dtype)
        return hidden + gate * strength * mask.any(dim=1)[:, None, None] * update


class LowRankLinear(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base
        self.adapter = nn.Sequential(nn.Linear(base.in_features, rank, bias=False),
                                     nn.Linear(rank, base.out_features, bias=False))
        nn.init.zeros_(self.adapter[1].weight)
        self.enabled = True

    def forward(self, value):
        result = self.base(value)
        if self.enabled:
            dtype = self.adapter[0].weight.dtype
            result = result + self.adapter(value.to(dtype)).to(result.dtype)
        return result


class GeometryControl(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.semantics = nn.Embedding(len(CLASSES), 8, padding_idx=0)
        nn.init.zeros_(self.semantics.weight)
        self.stem = nn.Conv2d(16, 48, 3, stride=2, padding=1)
        self.time = nn.Sequential(nn.Linear(1, 48), nn.SiLU(), nn.Linear(48, 48))
        self.projection = nn.Sequential(nn.SiLU(), nn.Conv2d(48, 64, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(64, channels, 1))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, hidden, condition, timestep, strength):
        dense, ids = condition
        batch, _, height, width = hidden.shape
        device, dtype = hidden.device, self.stem.weight.dtype
        if batch % dense.shape[0]:
            raise ValueError("The control batch does not divide the SDXL batch.")
        repeat = batch // dense.shape[0]
        active = (dense[:, 4].bool() | dense[:, 7].bool()).flatten(1).any(1)
        active = active.to(device).repeat(repeat)
        size = (height * 2, width * 2)
        dense = F.interpolate(dense.to(device, torch.float32), size=size, mode="area").to(dtype)
        ids = F.interpolate(ids[:, None].to(device, torch.float32), size=size, mode="nearest")[:, 0].long()
        semantic = self.semantics(ids).permute(0, 3, 1, 2)
        features = self.stem(torch.cat((dense, semantic), dim=1)).repeat(repeat, 1, 1, 1)
        time = torch.as_tensor(timestep, device=device, dtype=dtype).reshape(-1, 1).expand(batch, 1) / 1000
        control = self.projection(features + self.time(time)[:, :, None, None]).float()
        dims = (2, 3)
        variance, mean = torch.var_mean(control, dim=dims, keepdim=True, unbiased=False)
        base_var, base_mean = torch.var_mean(hidden.detach().float(), dim=dims, keepdim=True, unbiased=False)
        normalized = (control - mean) * torch.rsqrt(variance + 1e-5) * (base_var + 1e-5).sqrt() + base_mean
        scale = self.gate.tanh().to(device=device, dtype=hidden.dtype) * strength * active[:, None, None, None]
        return hidden + scale * normalized.to(hidden.dtype)


class Adapters:
    def __init__(self, unet, groups=GROUPS):
        from diffusers.models.attention import BasicTransformerBlock

        if unet.config.in_channels != 4 or unet.config.cross_attention_dim != 2048:
            raise ValueError("The adapters require the four-channel SDXL Base architecture.")
        self.unet = unet.requires_grad_(False)
        self.modules = {}
        if "grounding" in groups:
            unet.position_net = GroundingEncoder()
            modules = {"position_net": unet.position_net}
            blocks = [(name, block) for name, block in unet.named_modules()
                      if isinstance(block, BasicTransformerBlock)]
            if not set(GROUNDING_BLOCKS).issubset(name for name, _ in blocks):
                raise ValueError("Missing SDXL grounding injection blocks.")
            for name, block in blocks:
                if name in GROUNDING_BLOCKS:
                    block.fuser = GatedGrounding(block.norm1.normalized_shape[-1])
                    modules[name + ".fuser"] = block.fuser
                else:
                    block.fuser = UngroundedBlock()
            self.modules["grounding"] = modules
        if "geometry" in groups:
            unet.geometry_control = GeometryControl(unet.config.block_out_channels[-1])
            attention = unet.get_submodule(GROUNDING_BLOCKS[-1] + ".attn2")
            attention.to_q = LowRankLinear(attention.to_q)
            self.geometry_projection = attention.to_q
            self.modules["geometry"] = {"geometry_control": unet.geometry_control,
                                        "mid_attention_query": attention.to_q.adapter}

    def train_groups(self, groups):
        parameters = []
        for group, modules in self.modules.items():
            selected = group in groups
            for module in modules.values():
                module.requires_grad_(selected)
                if selected:
                    parameters.extend(module.parameters())
        if "geometry" in self.modules:
            self.geometry_projection.enabled = "geometry" in groups
        return parameters

    def to(self, dtype):
        for modules in self.modules.values():
            for module in modules.values():
                module.to(dtype=dtype)

    def save(self, group, path, base):
        from safetensors.torch import save_file

        state = {f"{name}.{key}": tensor.detach().cpu().contiguous() for name, module in self.modules[group].items()
                 for key, tensor in module.state_dict().items()}
        save_file(state, path, metadata={"format": "worldgen-map-guided-v1", "base_unet_sha256": base, "group": group})

    def load(self, group, path, base):
        from safetensors import safe_open

        modules = self.modules[group]
        with safe_open(path, framework="pt", device="cpu") as archive:
            metadata = archive.metadata() or {}
            if (metadata.get("format"), metadata.get("group"), metadata.get("base_unet_sha256")) != (
                "worldgen-map-guided-v1", group, base
            ):
                raise ValueError(f"Incompatible {group} weights or SDXL Base snapshot: {path}.")
            expected = {f"{name}.{key}" for name, module in modules.items() for key in module.state_dict()}
            if set(archive.keys()) != expected:
                raise ValueError(f"Incomplete or unexpected {group} adapter weights: {path}.")
            for name, module in modules.items():
                module.load_state_dict({key: archive.get_tensor(f"{name}.{key}") for key in module.state_dict()})

    @contextmanager
    def geometry(self, condition, strength=1.0):
        if "geometry" not in self.modules or condition is None or strength == 0:
            yield
            return
        timestep = None

        def capture(module, args, kwargs):
            nonlocal timestep
            timestep = kwargs["timestep"] if "timestep" in kwargs else args[1]

        def inject(module, args, hidden):
            return self.unet.geometry_control(hidden, condition, timestep, strength)

        capture_handle = self.unet.register_forward_pre_hook(capture, with_kwargs=True)
        inject_handle = self.unet.mid_block.register_forward_hook(inject)
        try:
            yield
        finally:
            capture_handle.remove()
            inject_handle.remove()


def base_hash(model):
    return digest(model / "unet/diffusion_pytorch_model.fp16.safetensors")


def grounding_kwargs(rows, embeddings, *, cfg=False, strength=1.0):
    if not any(rows):
        return None
    offset = len(rows) if cfg else 0
    batch = len(rows) + offset
    boxes = torch.zeros(batch, MAX_LANDMARKS, 4)
    phrases = torch.zeros(batch, MAX_LANDMARKS, PHRASE_DIM)
    mask = torch.zeros(batch, MAX_LANDMARKS, dtype=torch.bool)
    for i, entries in enumerate(rows, start=offset):
        for j, entry in enumerate(entries[:MAX_LANDMARKS]):
            boxes[i, j] = torch.tensor(entry.box)
            phrases[i, j] = embeddings[entry.phrase].reshape(PHRASE_DIM)
            mask[i, j] = True
    return {"gligen": {"boxes": boxes, "phrases": phrases, "mask": mask, "strength": strength}}


def geometry_tensors(condition):
    dense, semantic = condition.channels()
    return torch.from_numpy(dense)[None], torch.from_numpy(semantic)[None]

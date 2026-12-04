"""Lightweight latent correction for the five-update shared Euler prefix."""

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

# (width, residual blocks, passes). The matched one-pass head uses a narrower, deeper network.
# Its estimated convolution MAC count is within 3% of the two-pass head.
CONFIGS = {"head-one": (32, 2, 1), "head-matched": (30, 5, 1), "head-two": (32, 2, 2)}
CASES = ("prefix-only", *CONFIGS)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1)
        self.second = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, value):
        return value + self.second(F.silu(self.first(F.silu(value))))


class ResidualHead(nn.Module):
    def __init__(self, width, blocks):
        super().__init__()
        self.stem = nn.Conv2d(13, width, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        self.output = nn.Conv2d(width, 4, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, value):
        return self.output(F.silu(self.blocks(self.stem(value))))


def make_head(case, device, weights=None):
    width, blocks, _ = CONFIGS[case]
    head = ResidualHead(width, blocks).to(device)
    if weights is not None:
        head.load_state_dict(load_file(str(weights)), strict=True)
    return head


def context_from_proposal(proposal, guide, noise, edit, sigma):
    return torch.where(edit, proposal, guide), torch.where(
        edit, proposal + sigma * noise, guide + sigma * noise)


def correct(head, initial, state17, guide, edit, passes):
    outputs = []
    state = initial
    mask = edit.to(state.dtype)
    for _ in range(passes):
        change = head(torch.cat((state, state17, guide, mask), dim=1))
        state = torch.where(edit, state + change, guide)
        outputs.append(state)
    return outputs


def conv_macs(case, height, width):
    channels, blocks, passes = CONFIGS[case]
    return height * width * 9 * passes * (17 * channels + 2 * blocks * channels**2)

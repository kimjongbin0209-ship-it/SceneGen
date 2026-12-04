"""Predict and select two equal-area regions for the last masked Euler update."""

from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

from residual_head import ResidualBlock

CORE = 40
CONTEXT = 80
STRIDE = 4
FEATHER = 4
ERROR_SCALE = .02
CONTROL = "geometry-crop"
CROP = "learned-crop"
FULL = "learned-full"
MODES = (CONTROL, CROP, FULL)


class ErrorPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(13, 24, 3, padding=1), ResidualBlock(24),
                                    ResidualBlock(24), nn.SiLU(), nn.Conv2d(24, 1, 3, padding=1))

    def forward(self, proposal, context, guide, edit):
        values = torch.cat((proposal, context, guide, edit.to(proposal.dtype)), dim=1)
        return F.softplus(self.layers(values))


def load_predictor(path, device):
    model = ErrorPredictor().to(device)
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().requires_grad_(False)


def residual_energy(proposal, teacher):
    return (proposal - teacher).square().mean(dim=1, keepdim=True)


def select_boxes(edit, tile_width, score=None):
    """Choose one square core in the exclusive editable part of each native tile."""
    height, width = edit.shape[-2:]
    if edit.shape != (1, 1, height, width) or min(height, tile_width) < CONTEXT:
        raise ValueError("The shared panorama does not support the matched crop sizes.")
    valid = F.avg_pool2d(edit.float(), CORE, stride=STRIDE)[0, 0] == 1
    rows, columns = valid.shape
    y = torch.arange(rows, device=edit.device) * STRIDE
    x = torch.arange(columns, device=edit.device) * STRIDE
    left = valid & (x + CORE <= width - tile_width)
    right = valid & (x >= tile_width)
    allowed = torch.stack((left, right))
    if score is None:
        # Prefer the original transition, then the middle of the field of view.
        metric = -abs(x + CORE / 2 - width / 2) * height - abs(y[:, None] + CORE / 2 - height / 2)
    else:
        metric = F.avg_pool2d(score, CORE, stride=STRIDE)[0, 0]
    best, indexes = metric.expand_as(allowed).masked_fill(~allowed, -torch.inf).flatten(1).max(1)
    if not bool(torch.isfinite(best).all()):
        raise ValueError("Each native crop needs a finite eligible editable region.")
    return [(index // columns * STRIDE, index % columns * STRIDE) for index in indexes.tolist()]


def crop_bounds(box, height, tile_width, offset):
    y, x = box
    margin = (CONTEXT - CORE) // 2
    return min(max(y - margin, 0), height - CONTEXT), min(max(x - margin, offset), offset + tile_width - CONTEXT)


def weights(edit, boxes):
    distance = torch.arange(CORE, device=edit.device, dtype=torch.float32)
    taper = (torch.minimum(distance, CORE - 1 - distance) + 1).div(FEATHER + 1).clamp(max=1)
    taper = taper.square() * (3 - 2 * taper)
    alpha = torch.zeros_like(edit, dtype=torch.float32)
    for y, x in boxes:
        alpha[..., y:y + CORE, x:x + CORE] = taper[:, None] * taper
    if int((alpha > 0).sum()) != 2 * CORE**2 or bool((~edit & (alpha > 0)).any()):
        raise ValueError("The compared masks must have equal area and preserve protected latents.")
    return alpha

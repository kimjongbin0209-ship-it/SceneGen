"""Stage frozen linear weights from host memory on a memory-constrained GPU."""

import torch
from torch import nn
from torch.nn import functional as F


class FrozenLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias):
        ctx.save_for_backward(weight)
        device = inputs.device
        return F.linear(inputs, weight.to(device, non_blocking=True),
                        None if bias is None else bias.to(device, non_blocking=True))

    @staticmethod
    def backward(ctx, gradient):
        weight, = ctx.saved_tensors
        return gradient @ weight.to(gradient.device, non_blocking=True), None, None


class HostLinear(nn.Linear):
    def __init__(self, layer):
        nn.Module.__init__(self)
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.weight = nn.Parameter(layer.weight.detach().pin_memory(), requires_grad=False)
        self.bias = (None if layer.bias is None else
                     nn.Parameter(layer.bias.detach().pin_memory(), requires_grad=False))

    def _apply(self, fn, recurse=True):
        # Parent device transfers keep this leaf on the host at its existing dtype.
        return self

    def forward(self, inputs):
        return FrozenLinearFunction.apply(inputs, self.weight, self.bias)


def offload_frozen_linears(model, mib):
    if mib < 0:
        raise ValueError("Frozen CPU offload must be nonnegative.")
    target = mib * 2**20
    if not target:
        return {"layers": 0, "bytes": 0}
    candidates = []
    for name, layer in model.named_modules():
        if name and type(layer) is nn.Linear and not layer.weight.requires_grad:
            parameters = list(layer.parameters())
            if all(not p.requires_grad and p.device.type == "cpu" for p in parameters):
                candidates.append((sum(p.numel() * p.element_size() for p in parameters), name))
    total, count = 0, 0
    for size, name in sorted(candidates, reverse=True):
        parent, _, child = name.rpartition(".")
        owner = model.get_submodule(parent)
        setattr(owner, child, HostLinear(getattr(owner, child)))
        total += size
        count += 1
        if total >= target:
            return {"layers": count, "bytes": total}
    raise ValueError("Not enough frozen CPU linear weights for the requested offload.")

"""Shared SDXL Base (four-channel) inpainting step used by every completion stage.

The default ``InpaintConfig`` reproduces the original call exactly: the same image, mask,
strength, CFG, step count and seed reach ``StableDiffusionXLInpaintPipeline``, and the raw
output is returned unchanged.  Every improvement is an explicit, named option so ablations
compare one change at a time:

* ``dilate_px``  grows the region SDXL may repaint, giving the sampler context across the seam.
  The original edit mask is still the only region whose pixels can change in the result.
* ``fill``       replaces the guide under the repaint region before encoding (classical
  ``cv2.inpaint`` Telea/NS, or a push-pull ``pyramid`` that extrapolates smooth colour without
  Telea's radial streaks, or ``nearest`` colour blurred by a 19 px Gaussian as in
  ``town_memory.guide_image``, or ``hybrid``: Telea near known pixels fading into push-pull
  farther in, so large holes keep a sharp boundary without long streaks; no learned model), so ``strength < 1`` does not inherit flat map colours.
* ``blend``      composites the result back onto the locked pixels: ``hard`` paste, or
  ``poisson`` gradient-domain blending (Perez et al. 2003) that keeps SDXL's texture inside
  the edit while matching the locked colours on its boundary.

Only allowed weights are involved (stabilityai/stable-diffusion-xl-base-1.0 plus team-trained
adapters); the classical steps here are deterministic numerical operations.
"""

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version

import cv2
import numpy as np


FILLS = ("guide", "telea", "ns", "pyramid", "nearest", "hybrid")
HYBRID_PX = 16  # telea within this distance of known pixels, push-pull beyond
BLENDS = ("none", "hard", "poisson")


@dataclass(frozen=True)
class InpaintConfig:
    steps: int = 32
    strength: float = 0.70
    cfg: float = 5.0
    dilate_px: int = 0
    fill: str = "guide"
    blend: str = "none"

    def __post_init__(self):
        if self.fill not in FILLS:
            raise ValueError(f"fill must be one of {FILLS}")
        if self.blend not in BLENDS:
            raise ValueError(f"blend must be one of {BLENDS}")
        if self.dilate_px < 0 or not 0 < self.strength <= 1 or self.steps < 1:
            raise ValueError("Invalid dilation, strength or step count.")
        if self.dilate_px and self.blend == "none":
            raise ValueError("A dilated repaint region needs a blend that restores the locked pixels.")


# Named arms for ablations. ``base`` is the call every experiment so far has used.
ARMS = {
    "base": InpaintConfig(),
    "hard": InpaintConfig(blend="hard"),
    "poisson": InpaintConfig(blend="poisson"),
    "dilate8-hard": InpaintConfig(dilate_px=8, blend="hard"),
    "dilate8-poisson": InpaintConfig(dilate_px=8, blend="poisson"),
    "telea-poisson": InpaintConfig(fill="telea", blend="poisson"),
    "telea-dilate8-poisson": InpaintConfig(fill="telea", dilate_px=8, blend="poisson"),
    "s085-poisson": InpaintConfig(strength=0.85, blend="poisson"),
    "s100-poisson": InpaintConfig(strength=1.0, blend="poisson"),
    "telea-s085-poisson": InpaintConfig(fill="telea", strength=0.85, blend="poisson"),
    "telea-s055-poisson": InpaintConfig(fill="telea", strength=0.55, blend="poisson"),
    "telea-s040-poisson": InpaintConfig(fill="telea", strength=0.40, blend="poisson"),
    "telea-cfg3-poisson": InpaintConfig(fill="telea", cfg=3.0, blend="poisson"),
    "telea-cfg7-poisson": InpaintConfig(fill="telea", cfg=7.5, blend="poisson"),
    "pyramid-poisson": InpaintConfig(fill="pyramid", blend="poisson"),
    "hybrid-poisson": InpaintConfig(fill="hybrid", blend="poisson"),
    "nearest-hard": InpaintConfig(fill="nearest", blend="hard"),  # the town/harbor world recipe
    "nearest-poisson": InpaintConfig(fill="nearest", blend="poisson"),
    "pyramid-s085-poisson": InpaintConfig(fill="pyramid", strength=0.85, blend="poisson"),
}


def config_from(name, **overrides):
    return replace(ARMS[name], **overrides)


def grow(edit, pixels):
    """Dilate a boolean mask by a disc of the given radius."""
    edit = np.asarray(edit, bool)
    if not pixels:
        return edit.copy()
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(edit.astype(np.uint8), disc) > 0


def push_pull(image, known):
    """Fill unknown pixels from a weighted image pyramid (Gortler et al. 1996 push-pull).

    Each coarser level averages known pixels only; holes are then filled coarse-to-fine, so
    large regions get a smooth extrapolation of the surrounding colour.
    """
    value = image.astype(np.float32) * known[..., None]
    weight = known.astype(np.float32)
    levels = [(value, weight)]
    while min(weight.shape) > 2:
        size = (max(1, weight.shape[1] // 2), max(1, weight.shape[0] // 2))
        value = cv2.resize(value, size, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
        levels.append((value, weight))
    value, weight = levels[-1]
    filled = value / np.maximum(weight, 1e-6)[..., None]
    for value, weight in reversed(levels[:-1]):
        coarse = cv2.resize(filled, weight.shape[::-1], interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(weight, 0, 1)[..., None]
        filled = alpha * (value / np.maximum(weight, 1e-6)[..., None]) + (1 - alpha) * coarse
    return np.clip(np.rint(filled), 0, 255).astype(image.dtype)


def fill(guide, region, mode):
    """Initial RGB under ``region``; pixels outside it are returned unchanged."""
    if mode == "guide" or not region.any():
        return guide.copy()
    if region.all():
        raise ValueError("Classical fill needs at least one known pixel.")
    if mode == "pyramid":
        return np.where(region[..., None], push_pull(guide, ~region), guide)
    if mode == "hybrid":
        near = fill(guide, region, "telea").astype(np.float32)
        far = push_pull(guide, ~region).astype(np.float32)
        distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
        weight = np.clip(distance / HYBRID_PX, 0, 1)[..., None]
        mixed = np.rint((1 - weight) * near + weight * far).astype(guide.dtype)
        return np.where(region[..., None], mixed, guide)
    if mode == "nearest":
        # Same as town_memory.guide_image: nearest known colour, then a 19 px Gaussian.
        _, labels = cv2.distanceTransformWithLabels(region.astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        palette = np.zeros((int(labels.max()) + 1, 3), np.uint8)
        palette[labels[~region]] = guide[~region]
        return np.where(region[..., None], cv2.GaussianBlur(palette[labels], (19, 19), 0), guide)
    flag = cv2.INPAINT_TELEA if mode == "telea" else cv2.INPAINT_NS
    filled = cv2.inpaint(np.ascontiguousarray(guide), region.astype(np.uint8), 5, flag)
    return np.where(region[..., None], filled, guide)


def poisson(raw, keep, edit, quantize=True):
    """Seamless clone of ``raw`` into ``keep`` over ``edit`` with Dirichlet boundary ``keep``.

    Solves the discrete Poisson equation with 4-neighbours; neighbours outside the image are
    dropped (Neumann).  Guidance comes from ``raw`` gradients between edit pixels only, so the
    result meets ``keep`` continuously at the boundary.  A genuine edge lying exactly on the
    boundary is softened over a few pixels; the benchmark measures this trade-off.
    Pixels outside ``edit`` are copied from ``keep`` bit for bit.  ``quantize=False`` returns
    the float solution (for depth) instead of rounding to 8-bit colour.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    edit = np.asarray(edit, bool)
    if not edit.any():
        return keep.copy()
    if edit.all():
        return raw.copy()
    h, w = edit.shape
    ys, xs = np.nonzero(edit)
    n = len(ys)
    index = np.full((h, w), -1, np.int64)
    index[ys, xs] = np.arange(n)
    source, target = raw.astype(np.float64), keep.astype(np.float64)
    diagonal = np.zeros(n)
    rhs = np.zeros((n, raw.shape[2]))
    rows, cols = [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        qy, qx = ys + dy, xs + dx
        inside = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
        p, qy, qx = np.nonzero(inside)[0], qy[inside], qx[inside]
        diagonal[p] += 1
        neighbour = index[qy, qx]
        unknown = neighbour >= 0
        # SDXL's own gradients guide only pairs inside the edit.  Across the boundary the
        # guidance is zero, so a colour jump that SDXL left at the mask edge is not copied.
        inner = p[unknown]
        rhs[inner] += source[ys[inner], xs[inner]] - source[qy[unknown], qx[unknown]]
        rows.append(inner)
        cols.append(neighbour[unknown])
        rhs[p[~unknown]] += target[qy[~unknown], qx[~unknown]]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    matrix = coo_matrix(
        (np.concatenate((-np.ones(len(rows)), diagonal)),
         (np.concatenate((rows, np.arange(n))), np.concatenate((cols, np.arange(n))))),
        shape=(n, n),
    ).tocsc()
    solution = splu(matrix).solve(rhs)
    if not quantize:
        out = keep.astype(np.float64)
        out[ys, xs] = solution
        return out
    out = keep.copy()
    out[ys, xs] = np.clip(np.rint(solution), 0, 255).astype(keep.dtype)
    return out


def blend(raw, keep, edit, mode):
    if raw.shape != keep.shape or raw.shape[:2] != edit.shape:
        raise ValueError("Blend inputs must share one pixel grid.")
    if mode == "none":
        return raw.copy()
    if mode == "hard":
        return np.where(edit[..., None], raw, keep)
    return poisson(raw, keep, edit)


def sample(pipe, guide, edit, *, prompt, negative, seed, config=InpaintConfig(), size=None, keep=None,
           callback=None):
    """Run one inpainting call and return ``(rgb, info)``.

    ``guide`` and ``edit`` are on the native pixel grid; ``size`` is the (width, height) SDXL
    samples at.  With ``blend == "none"`` the raw SDXL image is returned at ``size`` exactly as
    before.  Otherwise the result is brought back to the native grid and blended onto ``keep``
    (default: ``guide``), so only ``edit`` pixels can differ from ``keep``.
    """
    import torch
    from PIL import Image

    edit = np.asarray(edit, bool)
    native = guide.shape[1::-1]
    size = tuple(size or native)
    region = grow(edit, config.dilate_px)
    initial = fill(guide, region, config.fill)
    calls, first_timestep = 0, None

    def step(pipeline, index, timestep, values):
        nonlocal calls, first_timestep
        if calls == 0:
            first_timestep = float(timestep)
        calls += 1
        return values if callback is None else callback(pipeline, index, timestep, values)

    result = pipe(
        prompt=prompt, negative_prompt=negative,
        image=Image.fromarray(initial).resize(size, Image.Resampling.LANCZOS),
        mask_image=Image.fromarray(region.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST),
        strength=config.strength, width=size[0], height=size[1],
        guidance_scale=config.cfg, num_inference_steps=config.steps,
        generator=torch.Generator(device="cpu").manual_seed(seed), callback_on_step_end=step,
    )
    raw = np.asarray(result.images[0]).copy()
    info = {"inpaint": asdict(config), "unet_calls": calls, "first_timestep": first_timestep,
            "scheduler": type(pipe.scheduler).__name__, "diffusers": version("diffusers"),
            "repaint_pixels": int(region.sum()), "edit_pixels": int(edit.sum())}
    if config.blend == "none":
        return raw, info
    if tuple(raw.shape[1::-1]) != native:
        raw = np.asarray(Image.fromarray(raw).resize(native, Image.Resampling.LANCZOS))
    return blend(raw, guide if keep is None else keep, edit, config.blend), info

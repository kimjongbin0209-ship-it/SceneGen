"""Register DA3 geometry against independently observed ground pixels."""

import numpy as np

from .layout import CLASSES, FAR, NEAR
from ..geometry import depth_fit_masks, solve_depth_fit


MAP_GROUND = tuple(CLASSES.index(name) for name in ("road", "sidewalk", "land", "field", "floor"))
GROUND_LABELS = {"road", "sidewalk", "path", "floor", "earth", "grass", "dirt track", "field", "sand", "runway"}


class GroundSegmenter:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.processor = self.model = None

    def __call__(self, rgb):
        return self.probabilities(rgb)[0]

    def probabilities(self, rgb, *, include_sky=False):
        import torch
        from torch.nn.functional import interpolate
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        if self.model is None:
            self.processor = AutoImageProcessor.from_pretrained(self.checkpoint, local_files_only=True)
            self.model = AutoModelForSemanticSegmentation.from_pretrained(
                self.checkpoint, local_files_only=True, use_safetensors=True,
            ).eval()
            labels = [(index, name.split(",")[0].strip().lower()) for index, name in self.model.config.id2label.items()]
            self.labels = [index for index, name in labels if name in GROUND_LABELS]
            self.sky_label = next((index for index, name in labels if name == "sky"), None)
            if not self.labels:
                raise ValueError("The segmentation checkpoint has no registered ground labels.")
        inputs = self.processor(images=rgb, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = logits.softmax(dim=1)
            ground = probabilities[:, self.labels].sum(dim=1, keepdim=True)
            if not include_sky:
                return interpolate(ground, rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy(), None
            if self.sky_label is None:
                raise ValueError("The segmentation checkpoint has no registered sky label.")
            scores = torch.cat((ground, probabilities[:, self.sky_label:self.sky_label + 1]), dim=1)
            ground, sky = interpolate(scores, rgb.shape[:2], mode="bilinear", align_corners=False)[0].numpy()
            return ground, sky


def fit_ground_depth(depth, confidence, layout, ground):
    # A proxy intersection is a fit target only where the RGB segmenter independently sees ground.
    eligible = layout.valid & np.isin(layout.semantic, MAP_GROUND) & (ground >= .50) & (confidence >= .40)
    fit, holdout = depth_fit_masks(depth, layout.depth, eligible)
    trace = {"reference": "observed_ground", "fit_rays": int(fit.sum()), "heldout_rays": int(holdout.sum()),
             "status": "insufficient_ground"}
    if fit.sum() < 120 or holdout.sum() < 30:
        return None, trace
    x, y = depth[fit].astype(np.float64), layout.depth[fit].astype(np.float64)
    percentiles = np.quantile(np.stack((x, y)), [.1, .5, .9], axis=1)
    spreads = (percentiles[2] - percentiles[0]) / percentiles[1]
    tiles = np.unique(np.argwhere(fit) // 48, axis=0).shape[0]
    trace |= {"relative_depth_spread": spreads.tolist(), "source_depth_quantiles_m": percentiles[:, 0].tolist(),
              "reference_depth_quantiles_m": percentiles[:, 1].tolist(), "fit_tiles": tiles}
    if min(spreads) < .15 or tiles < 4:
        return None, trace | {"status": "degenerate_ground"}

    weights = (ground[fit] * confidence[fit]) / y
    scale0 = float(np.median(y / x))
    candidates = []
    for scale_only in (True, False):
        scale, shift = solve_depth_fit(x, y, weights, scale0, scale_only=scale_only)
        prediction = scale * depth[holdout] + shift
        target = layout.depth[holdout]
        errors = np.where((prediction > NEAR) & (prediction < FAR), np.abs(prediction - target) / target, np.inf)
        median, q75 = np.quantile(errors, [.5, .75], method="inverted_cdf")
        valid = (.15 <= scale <= 6. and abs(shift) <= .6 * percentiles[1, 1]
                 and median <= .12 and q75 <= .22)
        candidates.append({"model": "scale" if scale_only else "affine", "scale": scale, "shift": shift,
                           "heldout_absrel": float(median) if np.isfinite(median) else None,
                           "heldout_absrel_p75": float(q75) if np.isfinite(q75) else None, "valid": bool(valid)})
    trace["models"] = candidates
    selected = next((row for row in candidates if row["valid"]), None)
    if selected is None:
        return None, trace | {"status": "ground_alignment_rejected"}
    return (depth * selected["scale"] + selected["shift"]).astype(np.float32), trace | selected | {"status": "aligned"}

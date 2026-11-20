"""Compare SIFT matchers on the three cameras frozen by the DL3DV pair experiment."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter
import json
import re

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv
from pose_validation.geometry import LinkVerifier
from .bundle import digest
from .completion import BUDGET


class LightGlueVerifier(LinkVerifier):
    def __init__(self, scene, model):
        super().__init__(scene, support_step=24)
        self.model = model
        self.features = {}

    def features_at(self, index):
        import torch
        import torch.nn.functional as F

        if index not in self.features:
            view = self.view(index)
            descriptors = torch.as_tensor(view.descriptors, dtype=torch.float32, device="cuda")
            descriptors = F.normalize(descriptors, p=1, dim=-1).clamp_min(1e-6).sqrt()
            self.features[index] = {
                "keypoints": torch.as_tensor(view.pixels, dtype=torch.float32, device="cuda")[None],
                "scales": torch.as_tensor(view.scales, dtype=torch.float32, device="cuda")[None],
                "oris": torch.as_tensor(view.orientations, dtype=torch.float32, device="cuda")[None],
                "descriptors": F.normalize(descriptors, p=2, dim=-1)[None],
                "image_size": torch.tensor([view.size], dtype=torch.float32, device="cuda"),
            }
        return self.features[index]

    def pair(self, first, second):
        import torch

        key = first, second
        if key not in self.matches:
            a, b = self.view(first), self.view(second)
            if len(a.pixels) and len(b.pixels):
                with torch.inference_mode():
                    prediction = self.model({"image0": self.features_at(first), "image1": self.features_at(second)})
                forward = prediction["matches0"][0].cpu().numpy()
                reverse = prediction["matches1"][0].cpu().numpy()
            else:
                forward, reverse = (np.full(len(view.pixels), -1, int) for view in (a, b))
            self.matches[key], self.matches[second, first] = forward, reverse
        return self.matches[key]


def load_matcher(implementation, weights):
    import torch

    spec = spec_from_file_location("official_lightglue", implementation)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.LightGlue(features=None, input_dim=128, add_scale_ori=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {re.sub(r"^(self_attn|cross_attn)\.(\d+)\.", r"transformers.\2.\1.", name): value
             for name, value in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) - {"confidence_thresholds"} or unexpected:
        raise ValueError(f"Incompatible SIFT LightGlue checkpoint. Missing {missing}, unexpected {unexpected}")
    return model.eval().to("cuda")


def run(root, results, implementation, weights, output):
    from .cuda import MemoryBudget

    cv2.setNumThreads(2)
    experiment = json.loads(results.read_text())
    scenes = []
    begin = perf_counter()
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("load_lightglue"):
            model = load_matcher(implementation, weights)
        for scene in experiment["scenes"]:
            verifier = LightGlueVerifier(open_dl3dv(root / scene["scene"]), model)
            targets = []
            with memory.measure(f"match_{scene['scene'][:10]}"):
                for target in scene["targets"]:
                    fixed = next(row for row in target["arms"] if row["arm"] == "adaptive")
                    a, b, c = fixed["indices"]
                    names = [verifier.scene.frames[i].name for i in (a, b, c)]
                    if names != fixed["frames"]:
                        raise ValueError("The LightGlue input differs from the frozen B cameras.")
                    metrics, _ = verifier.triplet(a, b, c)
                    matches = {name: int((verifier.pair(i, j) >= 0).sum()) for name, i, j in
                               (("source_target", a, b), ("source_support", a, c), ("support_target", c, b))}
                    targets.append({"target": target["target"], "frames": names, "indices": [a,b,c],
                                    "matches": matches, "metrics": metrics,
                                    "preserved_fraction": fixed["preserved_fraction"],
                                    "mask_in_range": fixed["mask_in_range"],
                                    "passes_with_mask": metrics["passed"] and fixed["mask_in_range"]})
            del verifier
            scenes.append({"scene":scene["scene"],"split":scene["split"],"targets":targets})
            print(scene["scene"][:10], [item["metrics"]["passed"] for item in targets], flush=True)
    write_report(output, {"pose_results_sha256": digest(results), "model_code_sha256": digest(implementation),
                          "weights_sha256": digest(weights), "scenes": scenes,
                          "seconds": perf_counter() - begin, "vram": memory.report()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--implementation", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scenes, args.results, args.implementation, args.weights, args.output)


if __name__ == "__main__":
    main()

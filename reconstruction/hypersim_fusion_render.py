"""Render held-out depth decisions as 3D Gaussian surfaces after freezing model selection."""

import json

import numpy as np
import torch

from pose_validation.__main__ import write_report

from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import guard_old_views
from .harbor_disocclusion import protected_footprints
from .harbor_third_view import pair_layer
from .hypersim_fusion import (
    FRAMES,
    GATE,
    OUT,
    SCALES,
    cameras,
    network,
    old_depth,
    proposals,
    read_condition,
    rows,
)
from .hypersim_visibility import view, visibility
from .lora_reconstruction import read_rgb


def benchmark():
    test = json.loads((OUT / "test.json").read_text())
    checkpoint = OUT / f"model-v{test['version']}.pt"
    if test["model_sha256"] != digest(checkpoint) or test["gate_sha256"] != digest(GATE):
        raise ValueError("The held-out experiment has changed")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = network().eval()
    model.load_state_dict(state["state"])
    result = []
    for split, scene, frame, folder in rows("test"):
        old, src, file, cams = cameras(scene, frame)
        source_z = old_depth(split, scene, frame)
        original = initialize(old, src, source_z, 2, 1, max_depth_m=200)
        conditions = [read_condition(folder, i) for i in range(3)]
        views = [(cam, *condition) for cam, condition in zip(cams, conditions, strict=True)]
        colors = [read_rgb(folder / f"used-{i}.png") for i in range(3)]
        priors = [np.load(folder / f"depth-{i}.npz")["z"] for i in range(3)]
        old_obs = render(original, old)
        guard = [("old", old, old_obs)] + [(str(i), v[0], v[1]) for i, v in enumerate(views)]
        with np.load(folder / "features.npz") as data:
            d = {k: data[k] for k in data}
        with np.load(FRAMES / scene / f"{frame:04}.npz") as f:
            _, _, old_truth = view(f, 0)
        novel = next(p for p in sorted((FRAMES / scene).glob("????.npz")) if p > file)
        targets = []
        for name, target in (("A", file), ("new_camera", novel)):
            with np.load(target) as f:
                cam, _, truth = view(f, 0)
            valid, new, hidden = visibility(old, old_truth, cam, truth)
            targets.append((name, cam, truth, valid & ~new, hidden, render(original, cam)))
        diag = {}
        for method in ("harbor_AB", "fixed2", "fixed3", "learned"):
            if method == "harbor_AB":
                layer, diag = pair_layer(
                    views[:2], colors[:2], priors[:2], cams[0], views[0][2], [(old, old_obs)]
                )
                if layer is not None:
                    for v in views[:2]:
                        if len(layer):
                            layer = layer.take(protected_footprints(layer, v[0], v[2], v[1]))
            else:
                z, score = proposals(d, method, model)
                valid = np.isfinite(score) & (score >= state["cutoff"] if method == "learned" else True)
                depth = np.full(views[0][2].shape, np.nan, np.float32)
                depth[d["y"][valid], d["x"][valid]] = z[valid]
                layer = initialize(cams[0], colors[0], depth, 1, 4, max_depth_m=200) if valid.any() else None
            if layer is None:
                layer = original.take(slice(0, 0))
            layer = guard_old_views(layer, guard)
            merged = original.append(layer)
            for name, cam, truth, seen, hidden, before in targets:
                after = render(merged, cam)
                newly = ~before.supported & after.supported
                chosen = newly & hidden
                correct = chosen & (abs(after.depth / truth - 1) <= 0.10)
                front = newly & seen & (truth - after.depth > np.maximum(0.05, 0.025 * truth))
                crossed = (
                    before.supported
                    & after.supported
                    & (before.depth - after.depth > np.maximum(0.05, 0.025 * before.depth))
                )
                result.append(
                    {
                        "scene": scene,
                        "old": frame,
                        "target_frame": int((file if name == "A" else novel).stem),
                        "camera": name,
                        "method": method,
                        "gaussians": len(layer),
                        "hidden": int(hidden.sum()),
                        "new_hidden": int(chosen.sum()),
                        "correct_hidden": int(correct.sum()),
                        "false_foreground_gt": int(front.sum()),
                        "new_occlusion_of_old_render": int(crossed.sum()),
                    }
                )
        oracle = d["allowed"] & (abs(d["prior"][:, None] * SCALES / d["truth"][:, None] - 1) <= 0.1)
        write_report(
            folder / "render-eval.json",
            {
                "methods": [r for r in result if r["scene"] == scene and r["old"] == frame],
                "harbor_AB": diag,
                "correct_depth_reachable_hidden": int((d["hidden"] & oracle.any(1)).sum()),
                "hidden": int(d["total_hidden"]),
            },
        )
        print("rendered", scene, frame, flush=True)
    write_report(
        OUT / "render-test.json",
        {"gate_sha256": digest(GATE), "model_sha256": digest(checkpoint), "rows": result},
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    benchmark()

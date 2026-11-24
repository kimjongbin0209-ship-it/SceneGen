"""Re-render frozen depth decisions both at A and at the next unused capture."""

import json

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as old
from .bundle import digest
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import guard_old_views
from .hypersim_layered_views import OUT, rows
from .hypersim_visibility import view, visibility
from .lora_reconstruction import read_rgb


def run(output=OUT, method="layered"):
    test = json.loads((output / "test.json").read_text())
    if test["checkpoint_sha256"] != digest(output / "ranker.pt"):
        raise ValueError("Frozen test model differs")
    result = []
    for split, s, i, folder in rows("test"):
        source, rgb, target, cams = old.cameras(s, i)
        z = old.old_depth(split, s, i, rgb)
        original = initialize(source, rgb, z, 2, 1, max_depth_m=200)
        guard = [("source", source, render(original, source))] + [
            (str(j), c, old.read_condition(folder, j)[0]) for j, c in enumerate(cams)
        ]
        with np.load(output / split / s / f"{i:04}" / "selection.npz") as selected:
            active = len(selected["z"])
            depth = np.full(z.shape, np.nan, np.float32)
            depth[selected["y"], selected["x"]] = selected["z"]
        layer = (
            initialize(cams[0], read_rgb(folder / "used-0.png"), depth, 1, 4, max_depth_m=200)
            if active
            else original.take(slice(0, 0))
        )
        layer = guard_old_views(layer, guard)
        merged = original.append(layer)
        next_view = next(p for p in sorted((old.FRAMES / s).glob("????.npz")) if p > target)
        with np.load(old.FRAMES / s / f"{i:04}.npz") as f:
            _, _, old_truth = view(f, 0)
        for name, path in (("A", target), ("new_camera", next_view)):
            with np.load(path) as f:
                cam, _, truth = view(f, 0)
            valid, new, hidden = visibility(source, old_truth, cam, truth)
            before = render(original, cam)
            after = render(merged, cam)
            filled = ~before.supported & after.supported
            ok = filled & hidden & (abs(after.depth / truth - 1) <= 0.1)
            wrong = filled & valid & ~new & (truth - after.depth > np.maximum(0.05, 0.025 * truth))
            crossed = (
                before.supported
                & after.supported
                & (before.depth - after.depth > np.maximum(0.05, 0.025 * before.depth))
            )
            result.append(
                {
                    "scene": s,
                    "source_frame": i,
                    "camera": name,
                    "method": method,
                    "accepted_candidates": active,
                    "added_gaussians": len(layer),
                    "hidden": int(hidden.sum()),
                    "correct_hidden": int(ok.sum()),
                    "false_foreground_gt": int(wrong.sum()),
                    "new_occlusion_of_old_render": int(crossed.sum()),
                }
            )
    write_report(
        output / "render-test.json", {"checkpoint_sha256": test["checkpoint_sha256"], "rows": result}
    )


if __name__ == "__main__":
    run()

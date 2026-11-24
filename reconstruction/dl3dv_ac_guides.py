"""Replace SDXL conditioning with two posed reference images on the frozen DL3DV split."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import open_dl3dv
from pose_validation.geometry import LONG_EDGE
from .bundle import digest
from .completion import BUDGET, save_rgb
from .dl3dv_lightglue import LightGlueVerifier, load_matcher
from .dl3dv_pairs import heldout_inputs, metadata_view, rasterize
from .dl3dv_posed_depth import base_depths, load_base, observation, scale_to_tracks, source_depth_tracks
from .geometry import interior, pixels_at
from .lora import load_inputs, pair_directory, pairs_from, verify_pair
from .lora_dl3dv import SIZE
from .lora_reconstruction import stored_camera


DEPTH_TOLERANCE = .08
ROUND_TRIP_PX = 2.


def supported_warp(depth, visible, target, other, other_depth):
    """Check the 3D point against the second input, including genuine occlusion."""
    y, x = np.nonzero(visible)
    world = target.pose.center_m + target.rays()[y, x] * depth[y, x, None]
    uv, z = other.project(world)
    xy, inside = pixels_at(uv, other)
    u, v = xy.T
    front = other_depth[v, u]
    other_stable = interior(other_depth)[v, u]
    other_world = other.pose.center_m + other.rays()[v, u] * front[:, None]
    back, back_depth = target.project(other_world)
    round_trip = np.linalg.norm(back - np.column_stack((x, y)), axis=1)
    visible_in_other = inside & (z > .03)
    occluded = z > front * (1 + DEPTH_TOLERANCE)
    agrees = ((abs(z - front) <= DEPTH_TOLERANCE * front)
              & (round_trip <= ROUND_TRIP_PX) & (back_depth > .03))
    valid = ~visible_in_other | (other_stable & (agrees | occluded))
    keep = np.zeros_like(visible)
    keep[y[valid], x[valid]] = True
    return keep


def project_guide(views, depths, target, target_view, *, return_depth=False):
    a, c = views
    da, dc = depths
    rgb_a, visible_a, za = rasterize(a.camera, a.rgb, da, target_view, return_depth=True)
    rgb_c, visible_c, zc = rasterize(c.camera, c.rgb, dc, target_view, return_depth=True)
    keep_a = supported_warp(za, visible_a, target, c.camera, dc)
    keep_c = supported_warp(zc, visible_c, target, a.camera, da)
    # When both projections claim a target pixel, disagreeing depths leave a hole.
    conflict = visible_a & visible_c & (abs(za - zc) > DEPTH_TOLERANCE * np.minimum(za, zc))
    keep_a &= ~conflict
    keep_c &= ~conflict
    keep = keep_a | keep_c
    latent_sample = cv2.resize(keep.astype(np.uint8), (target.width // 8, target.height // 8),
                               interpolation=cv2.INTER_NEAREST)
    if latent_sample.min() == latent_sample.max():
        raise ValueError("Fusion guide needs both known and editable latent cells.")
    guide = np.where(keep_a[..., None], rgb_a, rgb_c)
    guide[~keep] = np.rint(np.median(guide[keep], axis=0)).astype(np.uint8)
    stats = {
        "a_only_px": int((keep_a & ~keep_c).sum()), "c_only_px": int((keep_c & ~keep_a).sum()),
        "shared_px": int((keep_a & keep_c).sum()), "conflict_px": int(conflict.sum()),
    }
    if return_depth:
        return guide, keep, stats, np.where(keep_a, za, np.where(keep_c, zc, 0.))
    return guide, keep, stats


def prepare(args):
    from .cuda import MemoryBudget

    cv2.setNumThreads(1)
    path = args.original / "pairs.json"
    manifest = json.loads(path.read_text())
    rows, size = pairs_from(args.original)
    splits = ("train", "dev", "test")
    if size != SIZE or tuple(sum(r["split"] == s for r in rows) for s in splits) != (88, 14, 6):
        raise ValueError("Expected the frozen 88/14/6 outdoor pairs.")
    if tuple(len({r["scene"] for r in rows if r["split"] == s}) for s in splits) != (4, 1, 2):
        raise ValueError("Expected the original 4/1/2 disjoint scenes.")
    args.output.mkdir(parents=True, exist_ok=False)
    result, changes = [], []
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("load_models"):
            model = load_base(args.base)
            matcher = load_matcher(args.implementation, args.weights)
        scene_id = None
        for row in rows:
            a, b, c = row["indices"]
            if row["scene"] != scene_id:
                scene_id = row["scene"]
                scene = open_dl3dv(args.scenes / scene_id)
                targets = {r["indices"][1] for r in rows if r["scene"] == scene_id}
                scene = heldout_inputs(scene, targets)
                verifier = LightGlueVerifier(scene, matcher)
            original = pair_directory(args.original, row)
            verify_pair(original, row, row["hashes"])
            target = stored_camera(row)
            target_view = replace(metadata_view(scene.frames[b]), intrinsic=target.intrinsic, size=SIZE)
            with memory.measure(row["id"]):
                views = [observation(scene, i, LONG_EDGE) for i in (a, c)]
                raw = base_depths(model, views, pose_conditioned=True)
                tracks = [source_depth_tracks(verifier, i, (j,), view.camera)
                          for (i, j), view in zip(((a,c), (c,a)), views, strict=True)]
                depths, fits = zip(*(scale_to_tracks(d, t) for d, t in zip(raw, tracks, strict=True)))
                guide, keep, stats = project_guide(views, depths, target, target_view)
            dest = pair_directory(args.output, row)
            dest.mkdir(parents=True)
            save_rgb(dest / "guide.png", guide)
            if not cv2.imwrite(str(dest / "edit.png"), (~keep).astype(np.uint8) * 255):
                raise OSError(dest / "edit.png")
            _, old_edit = load_inputs(original)
            stats |= {"gained_known_px": int((keep & old_edit).sum()),
                      "lost_known_px": int((~keep & ~old_edit).sum())}
            hashes = row["hashes"].copy()
            for name in hashes:
                if name in ("guide.png", "edit.png"):
                    hashes[name] = digest(dest / name)
                else:
                    copyfile(original / name, dest / name)
            result.append(row | {"hashes": hashes, "keep_fraction": float(keep.mean())})
            changes.append({"id": row["id"], "split": row["split"], "old_keep": row["keep_fraction"],
                            "new_keep": float(keep.mean()), "calibration": fits} | stats)
            if len(result) % 10 == 0 or len(result) == len(rows):
                print(f"{len(result)}/{len(rows)} guides written", flush=True)
    write_report(args.output / "pairs.json", manifest | {"pairs": result, "original_manifest_sha256": digest(path)})
    write_report(args.output / "guides.json", {
        "status": "completed", "original_manifest_sha256": digest(path),
        "posed_manifest_sha256": digest(args.output / "pairs.json"),
        "base_weights_sha256": digest(args.base / "model.safetensors"),
        "round_trip_px": ROUND_TRIP_PX, "relative_depth_tolerance": DEPTH_TOLERANCE,
        "pairs": changes, "vram": memory.report(),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("original", type=Path)
    for flag in ("base", "implementation", "weights", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()

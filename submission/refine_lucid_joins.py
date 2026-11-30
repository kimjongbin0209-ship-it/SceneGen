"""Rebuild sampled joins with LucidDreamer's scale and masked ray alignment."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import griddata

from complete_multiview import guard_patch, observe, paths, video
from meadow_color_match import to_lab, to_rgb
from meadow_shared_depth import UPSTREAM, at, rays_at, sheet, smoothstep, stable
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import interior, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.meadow_world import surface
from reconstruction.town_geometry import camera_at
from village_refine import layers, nearest, neighbors
from village_route import save_layers


def landmarks(world, camera, reference, raw, mask):
    """Match actual, visible saved Gaussian centers to the new monocular image."""
    old_points = np.concatenate([part.means for part in world])
    uv, z = camera.project(old_points)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    rendered_z = reference.depth[y, x]
    known = stable(reference) & interior(raw) & ~mask
    visible = (inside & (z > .18) & known[y, x]
               & (np.abs(z-rendered_z) <= np.maximum(.10, .032*rendered_z)))
    dist, _ = nearest(mask)
    take = np.flatnonzero(visible & (dist[y, x] <= 142))
    # The depth-buffer surface owns each correspondence when several splats
    # project to the same pixel.
    packed = y[take] * camera.width + x[take]
    order = np.lexsort((np.abs(z[take] - rendered_z[take]), packed))
    _, unique = np.unique(packed[order], return_index=True)
    take = take[order[unique]]
    x, y = xy[take].T
    tile = (x // 19 + 2*(y // 19)) % 5
    uv = uv[take]
    raw_z = at(raw, uv)
    draft = rays_at(camera, uv) * raw_z[:, None]
    actual = old_points[take] - optical_center(camera)
    return uv, z[take], draft, actual, dist[y, x], tile


def single_scale(draft, observed, z):
    """Minimize the paired world-space distance using one camera-depth scale."""
    products = np.sum(draft*observed, axis=1)
    lengths = np.sum(draft*draft, axis=1)
    base = 1 / np.maximum(z, 1.)**2
    weights = base.copy()
    for _ in range(7):
        scale = float(np.clip(np.sum(weights*products) / np.sum(weights*lengths), .20, 4.))
        error = np.linalg.norm(draft*scale-observed, axis=1) / np.maximum(z, .4)
        weights = base * np.minimum(1., .075 / np.maximum(error, 1e-8))
    return scale


def ray_interpolation(camera, uv, draft, old, query):
    """Adapted from LucidDreamer lines 451–484 under CC BY-NC-SA 4.0.

    Project each old boundary point onto the generated camera ray, then
    interpolate the residual in the mask. Pin the four image corners to zero.
    """
    factor = np.sum(old*draft, axis=1) / np.sum(draft*draft, axis=1)
    axis = camera.world_to_camera[2, :3]
    residual = ((factor-1)[:, None] * draft) @ axis
    limit = .52 * (draft @ axis)
    clipped = np.clip(residual, -limit, limit)
    w, h = camera.width-1, camera.height-1
    coordinates = np.vstack((uv, [[0, 0], [w, 0], [0, h], [w, h]]))
    values = np.r_[clipped, np.zeros(4)]
    z = griddata(coordinates, values, query, method="linear")
    missing = ~np.isfinite(z)
    if missing.any():
        z[missing] = griddata(coordinates, values, query[missing], method="nearest")
    return z


def align(world, camera, old, raw, mask):
    uv, z, draft, actual, distance, tile = landmarks(world, camera, old, raw, mask)
    training = (tile >= 2) & (np.arange(len(z)) % 3 == 0)
    boundary = (distance <= 12) & (np.arange(len(z)) % 2 == 0)
    validation = (tile == 0) & boundary
    btrain = (tile != 0) & boundary
    if min(training.sum(), btrain.sum(), validation.sum()) < 35:
        raise ValueError("Too few visible cloud correspondences at the seam.")
    gain = single_scale(draft[training], actual[training], z[training])
    scaled = draft * gain
    # Report interpolated boundary error on a separate spatial set.
    test = ray_interpolation(camera, uv[btrain], scaled[btrain], actual[btrain], uv[validation])
    before_test = scaled[validation] @ camera.world_to_camera[2, :3]
    target = z[validation]
    depth = (raw * gain).astype("f4")
    ys, xs = np.nonzero(mask)
    correction = ray_interpolation(camera, uv[boundary], scaled[boundary], actual[boundary],
                                  np.column_stack((xs, ys)))
    depth[mask] = np.clip(depth[mask]+correction, .34, 112.)
    return depth, {
        "source": UPSTREAM, "scale": gain, "world_matches": len(uv), "fit_points": int(training.sum()),
        "boundary_points": int(boundary.sum()), "heldout_boundary_points": int(validation.sum()),
        "heldout_scale_absrel": float(np.median(np.abs(before_test/target-1))),
        "heldout_ray_absrel": float(np.median(np.abs((before_test+test)/target-1))),
        "median_abs_mask_correction_m": float(np.median(np.abs(correction))),
    }


def match_rim_rgb(before, proposal, mask):
    """Compensate a small exposure drift near the observed side of the mask."""
    known = mask & before.supported & (nearest(~mask)[0] <= 7)
    if known.sum() < 80:
        return proposal
    rgb_delta = np.median((to_lab(before.rgb) - to_lab(proposal))[known], axis=0).clip([-6., -3., -3.], [6., 3., 3.])
    values = to_lab(proposal)
    values[mask] += .62 * rgb_delta
    fixed = proposal.copy()
    fixed[mask] = to_rgb(values)[mask]
    return fixed


def surface_update(world, camera, before, front_alpha, mask, depth, rgb, color_strength):
    observed_z = before.depth
    comparable = (mask & before.supported & np.isfinite(depth)
                  & (np.abs(depth-observed_z) <= np.maximum(.37, .15*observed_z)))
    feather = smoothstep(nearest(~mask)[0] / 5)
    offset = np.clip(depth-observed_z, -np.minimum(.35,.035*observed_z), np.minimum(.35,.035*observed_z))
    rgb_delta = ((rgb.astype("f4") - before.rgb) / 255).clip(-.21, .21)
    if comparable.sum() >= 24:
        filtered, _ = neighbors(comparable, comparable, observed_z, observed_z, offset, radius=6.)
        offset[comparable] = filtered
    finished = []
    changed = []
    origin = optical_center(camera)
    for index, layer in enumerate(world):
        uv, z = camera.project(layer.means)
        xy, inside = pixels_at(uv, camera)
        x, y = xy.T
        sampled = observed_z[y, x]
        visible_layer = front_alpha[y, x] >= .60 if index == 0 else front_alpha[y, x] < .60
        eligible = (inside & (z > .15) & comparable[y, x] & visible_layer
                    & (abs(z-sampled) <= np.maximum(.16,.029*sampled)))
        x, y = x[eligible], y[eligible]
        weight = color_strength*feather[y, x]
        dz = .70 * weight * offset[y, x]
        ratio = (1 + dz/z[eligible]).astype("f4")
        means, covars, color = layer.means.copy(), layer.covars.copy(), layer.rgb.copy()
        means[eligible] = origin + ratio[:, None]*(means[eligible]-origin)
        covars[eligible] *= ratio[:, None, None] ** 2
        color[eligible] = (color[eligible]+weight[:, None]*rgb_delta[y, x]).clip(0, 1)
        finished.append(replace(layer, means=means, covars=covars, rgb=color))
        changed.append(int(eligible.sum()))
    return tuple(finished), changed


def seam_samples(view, edge, core, mask):
    available = view.supported
    di, inner = nearest(available & core)
    do, outer = nearest(available & ~core)
    same = (di <= 6) & (do <= 8)
    dz = np.abs(view.depth.ravel()[inner] - view.depth.ravel()[outer])
    same &= dz <= np.maximum(.32, .16 * view.depth.ravel()[inner])
    valid = edge & same & mask
    return inner[valid], outer[valid]


def assessment(renderer, world, inspectors):
    stats = []
    for name, case in inspectors.items():
        camera, a, b = case["camera"], *case["matches"]
        view, _ = observe(renderer, *world, camera)
        color = view.rgb.reshape(-1, 3).astype("f4")
        depth = view.depth.ravel()
        registered = view.supported.ravel()
        supported = registered[a] & registered[b]
        stats.append({
            "id": name, "support": float(view.supported.mean()), "pairs": len(a),
            "rgb_jump": float(np.abs(color[a]-color[b]).mean()) if len(a) else None,
            "relative_depth_jump": float(np.median(np.abs(depth[a[supported]]-depth[b[supported]]) /
                                                   depth[a[supported]])) if supported.any() else None,
        })
    return stats


def mean_score(rows):
    return float(np.mean([row["rgb_jump"] for row in rows if row["rgb_jump"] is not None]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "base", "capture", "route", "depth", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    prior_run = json.loads((args.capture / "stage1.json").read_text())
    if prior_run["base_sha256"] != checksum(args.base) or prior_run["input_sha256"] != checksum(args.input):
        raise ValueError("The captured inpaintings were generated from a different camera or world.")
    args.output.mkdir(parents=True, exist_ok=True)
    before = layers(args.base)
    world = before
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    camera_size = tuple(spec["size_px"])
    route, fps = paths(args.route)
    torch.set_num_threads(4)
    inspections = {}
    for item in spec["views"]:
        name = item["id"]
        camera = camera_at(*item["pose"], size=camera_size)
        observation, alpha = observe(renderer, *before, camera)
        with np.load(args.capture / name / "capture.npz", allow_pickle=False) as record:
            data = dict(record)
        matches = seam_samples(observation, data["edge"], data["core"], data["mask"])
        inspections[name] = item | {
            "camera": camera, "observation": observation, "front_alpha": alpha, "matches": matches, **data
        }
    first = assessment(renderer, before, inspections)
    steps = []
    print(f"{spec['id']} scale and ray repair on {torch.cuda.get_device_name(0)}", flush=True)
    with meter:
        with meter.measure("single_scale_and_ray_alignment"):
            estimator = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            depth_info = estimator.info
            current = first
            for name, view in inspections.items():
                camera, old = view["camera"], view["observation"]
                raw, _ = estimator.estimate(view["rgb"])
                aligned, audit = align(before, camera, old, raw, view["mask"])
                rgb = match_rim_rgb(old, view["rgb"], view["mask"])
                references = [(case["camera"], case["observation"]) for case in inspections.values()]
                gap = surface(camera, rgb, aligned, view["gaps"], 233)
                gap = guard_patch(gap, references, world[1], True)
                choices = []
                for strength in (.90, .55, .28):
                    candidate, updated = surface_update(world, camera, old, view["front_alpha"], view["mask"],
                                                        aligned, rgb, strength)
                    candidate = (candidate[0], candidate[1].append(gap))
                    measurements = assessment(renderer, candidate, inspections)
                    if min(a["support"]-b["support"] for a,b in zip(measurements, current, strict=True)) >= -.004:
                        choices.append((mean_score(measurements), strength, candidate, updated, measurements))
                if choices:
                    score, strength, chosen, counts, measurement = min(choices, key=lambda row: row[0])
                else:
                    score, strength = float("inf"), 0.
                if score <= mean_score(current) + .03:
                    world, current = chosen, measurement
                    accepted = {"splats_updated": counts, "added": len(gap), "blend_strength": strength}
                else:
                    accepted = {"splats_updated": [0,0], "added": 0, "blend_strength": 0.,
                                "held": "Joined surface or neighboring view exceeded the acceptance check."}
                steps.append({"id": name, "alignment": audit, **accepted})
                print(name, audit, accepted, flush=True)
            del estimator
            torch.cuda.empty_cache()
            checkpoint = args.output / "world.npz"
            save_layers(checkpoint, *world)
        with meter.measure("identical_camera_route"):
            panels = []
            for label, scene in (("Before", before), ("After", world)):
                for name, view in inspections.items():
                    projection, _ = observe(renderer, *scene, view["camera"])
                    panels.append((f"{label} | {name.title()}", projection.rgb))
            sheet(panels, args.output / "comparison.jpg", columns=len(inspections))
            camera = camera_at(0, 0, 0, size=(960, 540))
            hero, _ = observe(renderer, *world, camera)
            from PIL import Image
            Image.fromarray(hero.rgb).save(args.output / "hero.jpg", quality=95, subsampling=0)
            frames = video(renderer, before, world, route, fps, (960, 540), args.output / "tour.mp4")
    write_record(args.output / "repair.json", {
        "scene": spec["id"], "capture_sha256": checksum(args.capture / "stage1.json"),
        "base_sha256": checksum(args.base), "world_sha256": checksum(checkpoint), "route_sha256": checksum(args.route),
        "method_sha256": checksum(Path(__file__)), "input_sha256": checksum(args.input),
        "depth": depth_info, "torch": str(torch.__version__), "cuda": torch.version.cuda, "gsplat": renderer.version,
        "frames": frames, "view_updates": steps, "inspection_before": first, "inspection_after": current,
        "before_rgb_join": mean_score(first), "after_rgb_join": mean_score(current), "fps": fps,
        "gaussians": sum(map(len, world)), "memory": meter.report(),
    })


if __name__ == "__main__":
    main()

"""Compare depth readouts on a frozen small-town Gaussian world."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, pose_record, save_rgb
from .completion_geometry import depth_tolerance
from .metrics import ALPHA, error_statistics
from .town import MISSING_COLOR, load_world, sky_image
from .town_geometry import Town, camera_at


OPACITY = 0.5
MIN_E5_COVERAGE = 0.95
MAX_OTHER_DROP = 0.005
MAX_NEW_FRONT = 0.005


def opacity_crossing(meta, alpha):
    """Return the packed Gaussian index where accumulated opacity reaches 0.5."""
    import torch
    from gsplat.cuda._wrapper import rasterize_to_indices_in_range

    height, width = alpha.shape
    means = meta["means2d"]
    conics = meta["conics"]
    opacities = meta["opacities"]
    offsets = meta["isect_offsets"]
    ids = meta["flatten_ids"]
    tile_size = meta["tile_size"]
    selected = torch.full((height * width,), -1, device=alpha.device, dtype=torch.long)
    if not ids.numel():
        return selected.reshape(height, width)
    transmittance = (alpha >= OPACITY).to(alpha.dtype).flatten()
    tile_ends = torch.cat((offsets.flatten(), offsets.new_tensor([ids.numel()])))
    max_intersections = int(tile_ends.diff().max())
    batches = math.ceil(max_intersections / (tile_size * tile_size))
    cutoff = math.log1p(-OPACITY)
    for batch in range(batches):
        if not bool((transmittance > 1 - OPACITY).any()):
            break
        # Flattened indices already address the packed Gaussian arrays for this camera.
        gs, pixels, _ = rasterize_to_indices_in_range(
            batch, batch + 1, transmittance.reshape(1, height, width),
            means[None], conics[None], opacities[None], width, height, tile_size, offsets, ids,
        )
        if not gs.numel():
            continue
        x, y = pixels % width + .5, pixels // width + .5
        dx, dy = (means[gs] - torch.stack((x, y), dim=-1)).unbind(dim=1)
        cxx, cxy, cyy = conics[gs].unbind(dim=1)
        power = .5 * (cxx * dx.square() + cyy * dy.square()) + cxy * dx * dy
        hit_alpha = (opacities[gs] * torch.exp(-power)).clamp(max=.999)

        # The index kernel returns a contiguous, depth-ordered segment per pixel.
        # Float64 avoids losing precision when subtracting a long prefix of other rays.
        start = torch.cat((pixels.new_zeros(1), (pixels[1:] != pixels[:-1]).nonzero()[:, 0] + 1))
        end = torch.cat((start[1:], pixels.new_tensor([pixels.numel()])))
        rays = pixels[start]
        prefix = torch.cat((hit_alpha.new_zeros(1, dtype=torch.float64),
                            torch.log1p(-hit_alpha.double()).cumsum(dim=0)))
        offset = transmittance[rays].double().log() - prefix[start]
        log_transmittance = prefix[1:] + offset.repeat_interleave(end - start, output_size=pixels.numel())
        crossed = log_transmittance <= cutoff
        first = crossed.clone()
        first[1:] &= ~((pixels[1:] == pixels[:-1]) & crossed[:-1])
        selected[pixels[first]] = gs[first]
        remaining = torch.where(crossed[end - 1], 0., log_transmittance[end - 1].exp())
        transmittance[rays] = remaining.to(alpha.dtype)

    selected = selected.reshape(height, width)
    if bool(((alpha > OPACITY + 2e-5) & (selected < 0)).any()):
        raise RuntimeError("The sorted hit traversal did not reproduce the rasterized opacity.")
    return selected


def intersect_planes(active, packed_ids, selected, depth, camera):
    """Replace a selected center depth with its ray/normal-plane intersection."""
    candidates = selected >= 0
    indices = packed_ids[selected[candidates]]
    normals = active.normals[indices]
    centers = active.means[indices]
    origin = camera.pose.center * CELL_METERS
    y, x = np.nonzero(candidates)
    pixels = np.column_stack((x + .5, y + .5, np.ones(len(x))))
    rays = pixels @ np.linalg.inv(camera.intrinsic).T @ camera.world_to_camera[:, :3]
    numerator = np.einsum("ij,ij->i", normals, centers - origin)
    denominator = np.einsum("ij,ij->i", normals, rays)
    facing = denominator < -1e-6
    intersection = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=facing)
    valid = facing & (intersection > .03) & (intersection < 30.)
    plane = depth.copy()
    plane[candidates] = np.where(valid, intersection, depth[candidates])
    return plane, int((~valid).sum())


def render_depths(world, camera, renderer, planes):
    import torch
    from .cuda import to_gpu

    render_start = perf_counter()
    active = renderer.active_cloud(world, camera)
    if not len(active):
        raise ValueError("This town camera has no active Gaussians.")
    with torch.no_grad():
        rendered, raw_alpha, meta = renderer.raster(
            to_gpu(active.means), to_gpu(active.covars), to_gpu(active.opacity),
            to_gpu(active.rgb), renderer.camera(camera),
        )
        rgb = rendered[0, ..., :3].cpu().numpy()
        expected = rendered[0, ..., 3].cpu().numpy()
        alpha = raw_alpha[0, ..., 0]
        render_seconds = perf_counter() - render_start
        read_start = perf_counter()
        selected = opacity_crossing(meta, alpha)
        crossed = selected >= 0
        front = rendered[0, ..., 3].clone()
        front[crossed] = meta["depths"][selected[crossed]]
        depths = {"expected": expected, "opacity50": front.cpu().numpy()}
        alpha = alpha.cpu().numpy()
        crossed = crossed.cpu().numpy()
        read_seconds = perf_counter() - read_start
        plane_seconds = None
        invalid_planes = None
        if planes:
            plane_start = perf_counter()
            depths["plane50"], invalid_planes = intersect_planes(
                active, meta["gaussian_ids"].cpu().numpy(), selected.cpu().numpy(), depths["opacity50"], camera,
            )
            plane_seconds = perf_counter() - plane_start
    return rgb, alpha, crossed, depths, {
        "render_seconds": render_seconds, "opacity50_seconds": read_seconds, "plane_seconds": plane_seconds,
        "plane_fallback_rays": invalid_planes, "visible_gaussians": meta["gaussian_ids"].numel(),
        "tile_intersections": meta["isect_ids"].numel(),
    }


def measure_depths(town, camera, world, renderer, planes):
    rgb, alpha, crossed, depths, runtime = render_depths(world, camera, renderer, planes)
    reference, surface = town.cast(camera)
    target = reference > 0
    valid = target & (alpha >= ALPHA)
    target_count = int(target.sum())
    tolerance = depth_tolerance(reference)
    original_front = valid & (depths["expected"] < reference - tolerance)
    original_behind = valid & (depths["expected"] > reference + tolerance)
    original_covered = valid & (np.abs(depths["expected"] - reference) <= tolerance)
    scores = {}
    for method, depth in depths.items():
        residual = depth - reference
        covered = valid & (np.abs(residual) <= tolerance)
        front = valid & (depth < reference - tolerance)
        new_front = front & ~original_front
        behind = valid & (depth > reference + tolerance)
        scores[method] = {
            "coverage": float(covered.sum() / target_count),
            "covered_rays": int(covered.sum()),
            "front_rays": int(front.sum()), "front_fraction": float(front.sum() / target_count),
            "new_front_rays": int(new_front.sum()), "new_front_fraction": float(new_front.sum() / target_count),
            "behind_rays": int(behind.sum()), "depth": error_statistics(np.abs(residual[valid])),
            "recovered_behind_rays": int((covered & original_behind).sum()),
            "previously_behind_depth": error_statistics(np.abs(residual[original_behind])),
            "coverage_gained_rays": int((covered & ~original_covered).sum()),
            "coverage_lost_rays": int((original_covered & ~covered).sum()),
        }
    arrays = {"rgb": rgb, "alpha": alpha, "crossed": crossed, "map_m": reference, "surface": surface, **depths}
    return {
        "target_rays": target_count, "valid_rays": int(valid.sum()), "missing_alpha_rays": int((target & ~valid).sum()),
        "opacity50_fallback_rays": int((target & ~crossed).sum()),
        "opacity50_valid_fallback_rays": int((valid & ~crossed).sum()),
        **runtime, "depths": scores,
    }, arrays


def save_frame(output, name, arrays, sky, camera):
    rgb = arrays["rgb"]
    alpha = arrays["alpha"]
    background = sky_image(camera, sky)
    background[arrays["surface"] > 0] = MISSING_COLOR
    rgb = rgb + (1 - alpha[..., None]) * (background.astype(np.float32) / 255)
    save_rgb(output / f"{name}.png", np.rint(255 * rgb.clip(0, 1)).astype(np.uint8))
    np.savez_compressed(output / f"{name}.npz", **{k: v for k, v in arrays.items() if k != "rgb"})


def verify_view(row, original, coverage, front_fraction):
    for label, previous in (("coverage", coverage), ("front_fraction", front_fraction)):
        difference = abs(row["depths"]["expected"][label] - previous)
        if difference * row["target_rays"] > 1.001:
            raise RuntimeError(f"Baseline replay changed {label} for {original}.")


def inspection_gates(inspection):
    results = {}
    for method in inspection[0]["depths"]:
        if method == "expected":
            continue
        e5 = next(row for row in inspection if row["id"] == "E5")
        other = [
            row["id"] for row in inspection if row["id"] != "E5"
            and row["depths"]["expected"]["coverage"] - row["depths"][method]["coverage"] > MAX_OTHER_DROP
        ]
        front = [row["id"] for row in inspection if row["depths"][method]["new_front_fraction"] > MAX_NEW_FRONT]
        e5_pass = e5["depths"][method]["coverage"] >= MIN_E5_COVERAGE
        results[method] = {"pass": e5_pass and not other and not front, "e5_pass": e5_pass,
                           "other_coverage_failures": other, "new_front_failures": front}
    return results


def summarize_route(rows):
    summary = {}
    for method in rows[0]["depths"]:
        worst = min(rows, key=lambda row: row["depths"][method]["coverage"])
        most_front = max(rows, key=lambda row: row["depths"][method]["new_front_fraction"])
        change = np.array([row["depths"][method]["coverage"] - row["depths"]["expected"]["coverage"] for row in rows])
        most_loss = int(change.argmin())
        summary[method] = {
            "mean_coverage": float(np.mean([row["depths"][method]["coverage"] for row in rows])),
            "worst_coverage": worst["depths"][method]["coverage"], "worst_frame": worst["frame"],
            "max_new_front_fraction": most_front["depths"][method]["new_front_fraction"],
            "max_new_front_frame": most_front["frame"],
            "max_coverage_loss": float(-change[most_loss]), "max_coverage_loss_frame": rows[most_loss]["frame"],
        }
    return summary


def run(plan_path, world_path, baseline_path, output, inspection_only, planes):
    from .cuda import MemoryBudget, Renderer

    baseline = json.loads(baseline_path.read_text())
    renderer = Renderer()
    plan_digest, world_digest = digest(plan_path), digest(world_path)
    if (plan_digest, world_digest, renderer.version) != (
        baseline["plan_sha256"], baseline["world_file_sha256"], baseline["gsplat"],
    ):
        raise ValueError("Expected the saved baseline plan, Gaussian world and gsplat version.")
    town = Town(json.loads(plan_path.read_text()))
    world, sky = load_world(world_path)
    output.mkdir(parents=True, exist_ok=False)
    inspection, route = [], []
    with MemoryBudget(BUDGET) as memory:
        for previous in baseline["inspection"]:
            name, seconds = previous["id"], previous["seconds"]
            camera = camera_at(*town.at_time(seconds))
            pose = pose_record(camera)
            if any(not np.allclose(pose[key], previous[key]) for key in pose):
                raise ValueError(f"The frozen camera {name} changed.")
            with memory.measure(name):
                score, arrays = measure_depths(town, camera, world, renderer, planes)
                verify_view(score, name, previous["final"]["coverage"], previous["final"]["front_fraction"])
                save_frame(output, name, arrays, sky, camera)
            inspection.append({"id": name, "seconds": seconds, **score})
            print(name, {label: round(row["coverage"], 5) for label, row in score["depths"].items()}, flush=True)
        if not inspection_only:
            route_frames = baseline["tour"]["frames"]
            for start in range(0, len(route_frames), 40):
                with memory.measure(f"route_{start}"):
                    for previous in route_frames[start:start + 40]:
                        seconds, frame = previous["seconds"], previous["frame"]
                        camera = camera_at(*town.at_time(seconds))
                        score, _ = measure_depths(town, camera, world, renderer, planes)
                        verify_view(score, f"frame {frame}", previous["coverage"], previous["front_fraction"])
                        route.append({"frame": frame, "seconds": seconds, **score})
                print(f"Route {len(route)}/{len(route_frames)}", flush=True)
            summary = summarize_route(route)
            wanted = {values["worst_frame"] for values in summary.values()}
            wanted.update(values["max_new_front_frame"] for key, values in summary.items() if key != "expected")
            wanted.update(values["max_coverage_loss_frame"] for key, values in summary.items() if key != "expected")
            with memory.measure("route_diagnostics"):
                for row in route:
                    frame = row["frame"]
                    if frame not in wanted:
                        continue
                    camera = camera_at(*town.at_time(row["seconds"]))
                    _, arrays = measure_depths(town, camera, world, renderer, planes)
                    save_frame(output, f"frame-{frame:03}", arrays, sky, camera)

    if (digest(plan_path), digest(world_path)) != (plan_digest, world_digest):
        raise OSError("An input changed during the depth comparison.")
    write_report(output / "depth-comparison.json", {
        "status": "completed", "plan_sha256": plan_digest, "world_sha256": world_digest, "gsplat": renderer.version,
        "render": "One RGB+ED raster per pose. All compared depths share its RGB and alpha.",
        "thresholds": {"alpha": ALPHA, "opacity_crossing": OPACITY, "min_e5_coverage": MIN_E5_COVERAGE,
                       "max_other_drop": MAX_OTHER_DROP, "max_new_front_fraction": MAX_NEW_FRONT},
        "inspection": inspection, "gates": inspection_gates(inspection),
        "frames": route, "route_summary": summarize_route(route) if route else {},
        "vram": memory.report(),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("world", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspection-only", action="store_true")
    parser.add_argument("--compare-planes", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.world, args.baseline, args.output, args.inspection_only, args.compare_planes)


if __name__ == "__main__":
    main()

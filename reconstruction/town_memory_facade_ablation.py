"""Edit only D3's approved facade RGB or wall-foot depth on a frozen cafe world."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, save_rgb
from .geometry import interior, pixels_at
from .town import load_world, save_depth_mask, save_world
from .town_geometry import camera_at
from .town_memory import (
    MAX_PRIOR_OCCLUSION, MIN_DEPTH_M, SKY, candidate_visibility, observe, preserved_metrics, protected_regions,
)
from .town_memory_diagnose import FAR_M, load_sources, quantiles
from .town_memory_facade_diagnose import SEAM_D3, fade_profile


RGB_POLYGON = ((77, 0), (390, 0), (408, 32), (397, 77), (392, 255), (382, 282), (84, 281))
RGB_CROP = (28, 0, 480, 340)
RGB_SIZE = (768, 576)
RGB_SEED = 378321
RGB_STRENGTH = .73
RGB_PROMPT = (
    "Photorealistic existing pale gray masonry facade on a quiet small-town street, "
    "fine gray stone blocks, subtle recessed mortar joints, natural stone grain and weathering, "
    "restrained horizontal trim, diffuse overcast light. Match adjacent historic storefront, fixed perspective, muted color."
)
RGB_NEGATIVE = "new doors, new windows, signage, text, people, cars, rails, steps, strong shadows, stark contrast, blur"
ARCHITECTURE_PROMPT = (
    "Photorealistic eye-level oblique street photograph of a small-town bakery facade. "
    "Two tall recessed sage-green shop windows in thick pale limestone surrounds, visible deep window reveals, "
    "projecting stone sills, warm brick pilasters, shallow cornice and soft contact shadows. "
    "Overcast daylight, the existing sidewalk is clear, natural material detail."
)
ARCHITECTURE_NEGATIVE = (
    "blank featureless wall, flat painted windows, signs, readable text, labels, people, vehicles, "
    "extra doorway, blocked sidewalk, warped windows, extreme contrast, CGI"
)
CONTACT_FLOOR = (151, 301, 395, 345)
SOURCE_BIN_PX = 12
DEPTH_STRENGTHS = (1., .75, .5, .25)


def change_rgb(layer, source_xy, rgb, edit, sdxl, output, memory, *, prompt=RGB_PROMPT, negative=RGB_NEGATIVE):
    x0, y0, x1, y1 = RGB_CROP
    polygon = np.zeros(edit.shape, np.uint8)
    cv2.fillPoly(polygon, [np.asarray(RGB_POLYGON, np.int32)], 1)
    mask = polygon.astype(bool) & edit
    subset = np.s_[y0:y1, x0:x1]
    raw, gen = generate(sdxl, rgb[subset], mask[subset], RGB_SEED, memory, "D3_local_rgb",
                        prompt=prompt, negative=negative, size=RGB_SIZE,
                        strength=RGB_STRENGTH, frozen_offload_mib=2304)
    resized = cv2.resize(raw, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
    upgraded = rgb.copy()
    weight = np.minimum(1., cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)/7.)
    blended = np.rint(rgb[subset]*(1-weight[subset][..., None]) + resized*weight[subset][..., None]).astype(np.uint8)
    upgraded[subset] = np.where(mask[subset][..., None], blended, rgb[subset])
    x, y = source_xy.T
    chosen = mask[y, x]
    colors = layer.rgb.copy()
    colors[chosen] = upgraded[y[chosen], x[chosen]].astype(np.float32) / 255
    save_rgb(output / "D3-original.png", rgb)
    save_rgb(output / "D3-sdxl-crop.png", raw)
    save_rgb(output / "D3-updated-rgb.png", upgraded)
    save_depth_mask(output / "D3-rgb-mask.png", mask)
    return replace(layer, rgb=colors), {
        "seed": RGB_SEED, "strength": RGB_STRENGTH, "prompt": prompt, "negative": negative,
        "crop": RGB_CROP, "size": RGB_SIZE, "polygon": RGB_POLYGON, "pixel_mask_count": int(mask.sum()),
        "color_candidates": int(chosen.sum()), "changed_gaussians": int(np.any(colors != layer.rgb, axis=1).sum()),
        "native_rgb_abs_change_8bit": float(np.abs(upgraded[mask].astype(float) - rgb[mask]).mean()),
        "mask_sha256": digest(output / "D3-rgb-mask.png"), "generation": gen,
    }


def sidewalk_frontier(source, original, neighbor, second):
    x0, y0, x1, y1 = CONTACT_FLOOR
    region = np.zeros(original.supported.shape, bool)
    region[y0:y1, x0:x1] = True
    stable = region & original.supported & interior(original.depth) & (original.depth < FAR_M)
    yy, xx = np.nonzero(stable)
    center = source.pose.center * CELL_METERS
    xyz = center + source.rays()[yy, xx] * original.depth[yy, xx, None]
    projected, z = neighbor.project(xyz)
    indices, in_frame = pixels_at(projected, neighbor)
    u, v = indices.T
    agrees = (in_frame & second.supported[v, u] & (z > MIN_DEPTH_M)
              & (abs(z - second.depth[v,u]) < np.maximum(.12, .03*z)))
    xx, yy, xyz = xx[agrees], yy[agrees], xyz[agrees]
    edges = []
    for start in range(x0, x1, SOURCE_BIN_PX):
        count = (xx >= start) & (xx < start + SOURCE_BIN_PX)
        if count.sum() < 12:
            continue
        at_edge = count & (yy <= np.percentile(yy[count], 15.) + 2)
        if at_edge.sum() >= 5:
            edges.append((float(np.median(xx[at_edge])), np.median(xyz[at_edge], axis=0)))
    if len(edges) < 4:
        raise ValueError("The frozen sidewalk did not have adequate, mutually visible edge samples")
    return np.asarray([x for x, _ in edges]), np.stack([xyz for _, xyz in edges]), len(xx)


def contact_depths(layer, source, source_xy, edge_x, edge_xyz):
    x, y = source_xy.T
    xmin, ymin, xmax, _ = SEAM_D3
    foot = (x >= xmin) & (x < xmax) & (y >= ymin) & (y < 307)
    groups = (x - xmin) // SOURCE_BIN_PX
    weights = np.zeros(len(layer), np.float64)
    for group in np.unique(groups[foot]):
        take = foot & (groups == group)
        end = np.percentile(y[take], 95)
        ramp = np.clip(1 - (end-y[take])/38., 0., 1.)
        weights[take] = ramp*ramp*(3.-2.*ramp)
    uv, depth = source.project(layer.means)
    distance = np.abs(uv[:, 0, None] - edge_x[None, :])
    matched = foot & (distance.min(axis=1) <= SOURCE_BIN_PX)
    anchor = np.column_stack([np.interp(uv[:,0], edge_x, edge_xyz[:,k]) for k in range(3)])
    center = source.pose.center * CELL_METERS
    rays = (layer.means - center) / depth[:, None]
    # Closest approach to the observed sidewalk edge while keeping the current pixel ray.
    goal = np.sum((anchor-center)*rays, axis=1) / np.sum(rays*rays, axis=1)
    cap = (goal > MIN_DEPTH_M) & (goal < FAR_M)
    weights[~(matched & cap)] = 0.
    return center, rays, depth, goal, weights, anchor, matched, cap


def guard(world, witnesses, renderer):
    return {name: preserved_metrics(ref, observe(world, camera, renderer), ref.supported)["new_foreground_fraction"]
            for name, camera, ref in witnesses}


def change_depth(layer, rest, world, source, source_xy, edit, witnesses, renderer, output):
    views = {name: (camera, frame) for name, camera, frame in witnesses}
    b4_cam, b4 = views["B4"]
    _, d3 = views["D3"]
    edge_x, edge_xyz, matched = sidewalk_frontier(source, d3, b4_cam, b4)
    center, rays, z, goal, weight, anchor, has_match, cap = contact_depths(layer, source, source_xy, edge_x, edge_xyz)
    matches = int((weight > 0).sum())
    if matches == 0:
        raise ValueError("No D3 wall-foot depth has a supported target inside the 20 m range")
    trials = []
    for level in DEPTH_STRENGTHS:
        depth = z + level * weight * (goal - z)
        active = (weight > 0) & (abs(depth-z) > 1e-5)
        xyz = layer.means.copy()
        xyz[active] = (center + rays[active]*depth[active,None]).astype(np.float32)
        local = replace(layer, means=xyz)
        inside, blocked = candidate_visibility(local, source, edit, witnesses)
        keep = active & inside & ~blocked & (depth > MIN_DEPTH_M) & (depth < FAR_M)
        xyz[~keep] = layer.means[~keep]
        visibility = guard(world.append(local).append(rest), witnesses, renderer)
        score = max(visibility.values())
        trials.append({"strength": level, "active": int(active.sum()), "eligible": int(keep.sum()),
                       "foreground_fraction_by_camera": visibility, "maximum_new_foreground_fraction": score})
        if keep.any() and score <= MAX_PRIOR_OCCLUSION:
            before_uv, _ = source.project(layer.means[keep])
            after_uv, _ = source.project(local.means[keep])
            shift = np.linalg.norm(before_uv-after_uv, axis=1)
            if shift.max() > 1e-3:
                raise ValueError("Depth-only edit changed the D3 projection")
            paired = keep & (weight >= .7)
            d0 = np.linalg.norm(layer.means[paired]-anchor[paired], axis=1)
            d1 = np.linalg.norm(local.means[paired]-anchor[paired], axis=1)
            np.savez_compressed(output/"depth-edit.npz", source_xy=source_xy, changed=keep,
                                depth_original=z, depth_goal=goal, blend=weight)
            return local, {"floor_roi_D3": CONTACT_FLOOR, "shared_floor_pixels": matched,
                           "contact_segments": len(edge_x), "contact_centers_world": edge_xyz.tolist(),
                           "matched_wall_seam": int(has_match.sum()), "target_out_of_range": int((has_match & ~cap).sum()),
                           "applied": True, "trials": trials, "selected_strength": level,
                           "changed_gaussians": int(keep.sum()), "source_projection_shift_px_max": float(shift.max()),
                           "depth_change_m": quantiles(depth[keep]-z[keep]), "strong_contact_centers": int(paired.sum()),
                           "point_to_frozen_edge_m_before": quantiles(d0),
                           "point_to_frozen_edge_m_after": quantiles(d1)}
    return layer, {"floor_roi_D3": CONTACT_FLOOR, "shared_floor_pixels": matched, "contact_segments": len(edge_x),
                   "applied": False, "changed_gaussians": 0, "trials": trials}


def identical_fields(original, revised, changed):
    if any(value.tobytes() != getattr(revised, key).tobytes()
           for key, value in vars(original).items() if key != changed):
        raise ValueError(f"The {changed} edit altered another Gaussian attribute")


def assess(output, worlds, check, e5_before, a_cam, a_before, original, frozen, real_e5, real_a, regions, renderer):
    result = {}
    for name, cloud, facade in worlds:
        full = observe(cloud, check, renderer)
        returned = observe(cloud, a_cam, renderer)
        seam = fade_profile(observe(facade, check, renderer), real_e5)
        result[name] = {"screen_coverage_E5": float(full.supported.mean()),
                        "supported_E5": int(full.supported.sum()),
                        "new_E5_vs_frozen": int((~real_e5.supported & full.supported).sum()),
                        "gained_E5_vs_baseline": int((~e5_before.supported & full.supported).sum()),
                        "lost_E5_vs_baseline": int((e5_before.supported & ~full.supported).sum()),
                        "frozen_E5": preserved_metrics(real_e5, full, real_e5.supported),
                        "seam": seam,
                        "return_vs_baseline": protected_regions(original, cloud, a_cam, a_before, returned, regions),
                        "return_vs_frozen": protected_regions(frozen, cloud, a_cam, real_a, returned, regions)}
        save_rgb(output / f"{name}-E5.png", full.rgb)
        save_rgb(output / f"{name}-A.png", returned.rgb)
        np.savez_compressed(output / f"{name}.npz", E5_depth=full.depth, E5_alpha=full.alpha,
                            A_depth=returned.depth, A_alpha=returned.alpha)
    return result


def run(args):
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    route = json.loads((args.run / "roundtrip.json").read_text())
    comparison_file = args.ablation / "result.json"
    comparison = json.loads(comparison_file.read_text())
    diagnostic_file = args.diagnosis / "diagnosis.json"
    diagnosis = json.loads(diagnostic_file.read_text())
    base_file = args.run / "world.npz"
    world_hash = digest(base_file)
    if (world_hash != comparison["frozen_world_sha256"] or world_hash != diagnosis["orig_world_sha256"]
            or digest(comparison_file) != diagnosis["comparison_sha256"]):
        raise ValueError("Use the saved cafe world and the paired D3 replay")
    frozen, _ = load_world(base_file)
    added, _ = load_world(args.ablation / "base_pose2" / "added.npz")
    n = diagnosis["paired_gaussians"]
    wall, rest = added.take(slice(0, n)), added.take(slice(n, None))
    original = frozen.append(added)
    rows = [row for row in route["steps"] if row["accepted"]]
    d3 = next(row for row in rows if row["name"] == "D3")
    _, _, rgb, _, _ = load_sources([d3], [args.run])[0]
    with np.load(args.diagnosis / "D3-depth.npz") as state:
        xy, edit = state["accepted_source_xy"], state["edit"]
    x, y = xy.T
    if (len(xy) != n or not np.array_equal(rgb[y,x].astype(np.float32)/255, wall.rgb)):
        raise ValueError("D3 accepted source identities do not match the frozen RGB")

    args.output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    check = camera_at(*next(row["pose"] for row in route["heldout"] if row["id"] == "E5"))
    a_cam = camera_at(*route["roundtrip"]["start"])
    source = camera_at(*d3["pose"])
    prior_ablation = None
    if args.compare:
        prior_ablation = json.loads((args.compare / "result.json").read_text())
        if (prior_ablation["world_sha256"] != world_hash
                or prior_ablation["paired_result_sha256"] != digest(comparison_file)
                or prior_ablation["diagnosis_sha256"] != digest(diagnostic_file)):
            raise ValueError("The previous local depth/RGB variants were built from a different world")
    with MemoryBudget(BUDGET) as memory:
        if prior_ablation:
            colored = load_world(args.compare / "d3-rgb.npz")[0]
            reshaped = load_world(args.compare / "d3-depth.npz")[0]
            color_settings, depth_settings = prior_ablation["rgb_settings"], prior_ablation["depth_settings"]
            improved, architecture = change_rgb(wall, xy, rgb, edit, args.sdxl, args.output, memory,
                                                prompt=ARCHITECTURE_PROMPT, negative=ARCHITECTURE_NEGATIVE)
            if architecture["mask_sha256"] != color_settings["mask_sha256"]:
                raise ValueError("Changing the prompt changed the source mask")
            identical_fields(wall, improved, "rgb")
        else:
            colored, color_settings = change_rgb(wall, xy, rgb, edit, args.sdxl, args.output, memory)
        with memory.measure("local_depth_and_kept_surfaces"):
            real_a, real_e5 = observe(frozen, a_cam, renderer), observe(frozen, check, renderer)
            a_before, e5_before = observe(original, a_cam, renderer), observe(original, check, renderer)
            with np.load(args.ablation / "base_pose2" / "renders.npz") as prior:
                if (not np.array_equal(e5_before.alpha, prior["e5_alpha"])
                        or not np.array_equal(e5_before.depth, prior["e5_depth"], equal_nan=True)):
                    raise ValueError("The baseline E5 did not match the 2-view experiment")
            witnesses = [("A", a_cam, real_a)]
            for row in rows:
                camera = camera_at(*row["pose"])
                witnesses.append((row["name"], camera, observe(frozen, camera, renderer)))
            if not prior_ablation:
                reshaped, depth_settings = change_depth(wall, rest, frozen, source, xy, edit, witnesses, renderer, args.output)
            identical_fields(wall, colored, "rgb")
            identical_fields(wall, reshaped, "means")
            worlds = [("baseline", original, wall), ("rgb", frozen.append(colored).append(rest), colored),
                      ("depth", frozen.append(reshaped).append(rest), reshaped)]
            if prior_ablation:
                worlds.append(("architecture", frozen.append(improved).append(rest), improved))
            results = assess(args.output, worlds, check, e5_before, a_cam, a_before, original, frozen, real_e5, real_a,
                             route["regions"], renderer)
        save_world(args.output/"d3-rgb.npz", colored, SKY)
        save_world(args.output/"d3-depth.npz", reshaped, SKY)
        if prior_ablation:
            save_world(args.output/"d3-architecture.npz", improved, SKY)
    alternate = {"alternate_prompt_settings": architecture, "original_local_run_vram": prior_ablation["vram"],
                 "original_local_run_sha256": digest(args.compare/"result.json")} if prior_ablation else {}
    write_report(args.output / "result.json", {"world_sha256": world_hash, "paired_result_sha256": digest(comparison_file),
                 "diagnosis_sha256": digest(diagnostic_file), "frozen_gaussians": len(frozen), "D3_gaussians": len(wall),
                 "preserved_B4_gaussians": len(rest), "depth_cap_m": FAR_M, "rgb_settings": color_settings,
                 "depth_settings": depth_settings, "modes": results, "vram": memory.report(), **alternate})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "ablation", "diagnosis", "sdxl", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="Reuse a completed local RGB/depth run and test one new prompt")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

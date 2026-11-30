"""Apply LucidDreamer-style scale and ray alignment to existing scene seams."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from complete_multiview import anchor_subjects, expand, observe, paths, video
from meadow_shared_depth import at, depth_colors, rays_at, sheet, smoothstep
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import interior, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.town_geometry import camera_at
from refine_lucid_joins import ray_interpolation
from repaint_scene_layers import protected_subjects
from village_refine import layers, nearest, outline
from village_route import save_layers


REFERENCE = (
    "https://github.com/luciddreamer-cvlab/LucidDreamer/blob/"
    "4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L427-L487"
)


@dataclass(frozen=True)
class Boundary:
    camera: object
    moving: object
    original: object
    trim: np.ndarray
    pixels: np.ndarray
    target_z: np.ndarray
    source_z: np.ndarray


def visible_surface(view, full):
    return (view.supported & full.supported
            & (abs(view.depth-full.depth) <= np.maximum(.15, .045*full.depth)))


def near_pairs(camera, reference, moving, full, protected, settings):
    """Estimate same-surface intersections at the moving layer's camera rays."""
    core, edge = outline(reference)
    known = visible_surface(reference, full) & interior(reference.depth) & core & ~protected
    active = visible_surface(moving, full) & interior(moving.depth) & ~protected
    if min(known.sum(), active.sum()) < 300:
        return None

    h, w = core.shape
    distance, match = nearest(known)
    contour_distance, _ = nearest(edge)
    yy, xx = np.indices((h, w))
    region = (active & ~core & (distance >= 2) & (distance <= 16.)
              & (contour_distance <= 18.) & (xx % 2 == 0) & (yy % 2 == 0))
    y, x = np.nonzero(region)
    yi, xi = np.unravel_index(match[y, x], (h, w))
    pixels = np.column_stack((x, y)).astype("f4")
    start = np.column_stack((xi, yi)).astype("f4")
    length = np.linalg.norm(start-pixels, axis=1)
    guide = (start-pixels) / np.maximum(length[:, None], 1.)
    # Inverse depth is affine in screen coordinates on a plane. Estimate
    # its derivative on the trusted side and intersect the new pixel's ray.
    step = start + 5. * guide
    deep = start + 10. * guide
    step_pixel, ok_a = pixels_at(step, camera)
    deep_pixel, ok_b = pixels_at(deep, camera)
    x1, y1 = step_pixel.T
    x2, y2 = deep_pixel.T
    z0, z1, z2 = reference.depth[yi, xi], at(reference.depth, step), at(reference.depth, deep)
    u0, u1, u2 = (1. / np.maximum(z, .18) for z in (z0, z1, z2))
    slope = (u2-u0)/10.
    predicted = 1. / np.maximum(u0-length*slope, .0065)
    modeled = moving.depth[y, x]
    color_error = abs(reference.rgb[yi, xi].astype("f4")-moving.rgb[y, x]).mean(axis=1)
    curvature = abs(u1-.5*(u0+u2))*z0
    change = abs(predicted/modeled-1)
    matchable = (ok_a & ok_b & known[y1, x1] & known[y2, x2]
                 & (curvature <= settings["curvature_limit"])
                 & (abs(z2/z0-1) <= .20) & (abs(predicted/z0-1) <= .28)
                 & (predicted > .24) & (predicted <= 145)
                 & (color_error < settings["matching_rgb_limit"])
                 & (change <= settings["matching_depth_limit"]))
    if matchable.sum() < 45:
        return None

    evidence = np.zeros((h, w), bool)
    evidence[y[matchable], x[matchable]] = True
    trim = (expand(evidence, settings["edge_range_px"]) & active
            & (contour_distance <= settings["edge_range_px"]+12))
    return Boundary(camera, moving, full, trim, pixels[matchable],
                    predicted[matchable], modeled[matchable])


def boundaries(renderer, world, anchor_source, subjects, camera, settings):
    primary, background = world
    anchor = primary.take(primary.sources == anchor_source)
    other = primary.take(primary.sources != anchor_source)
    empty = primary.take(slice(0, 0))
    full, _ = observe(renderer, primary, background, camera)
    protect = protected_subjects(renderer, subjects, camera, full)
    anchor_view, _ = observe(renderer, anchor, empty, camera)
    other_view, _ = observe(renderer, other, empty, camera)
    front, _ = observe(renderer, primary, empty, camera)
    rear, _ = observe(renderer, background, empty, camera)
    return (
        near_pairs(camera, anchor_view, other_view, full, protect, settings),
        near_pairs(camera, front, rear, full, protect, settings)
    )


def fit_scale(draft, target):
    """Solve the one-parameter squared 3D loss in the camera-centered frame."""
    denominator = np.einsum("ij,ij->", draft, draft, dtype="f8")
    if denominator <= 0:
        raise ValueError("Cannot fit the scale from zero-length rays.")
    return float(np.clip(np.einsum("ij,ij->", draft, target, dtype="f8")/denominator, .78, 1.25))


def depth_field(boundary, settings):
    camera = boundary.camera
    rays = rays_at(camera, boundary.pixels)
    raw = rays * boundary.source_z[:, None]
    matched = rays * boundary.target_z[:, None]
    tiles = (boundary.pixels[:, 0] // 18 + 2*(boundary.pixels[:, 1] // 18)).astype("i4")
    trial = tiles % 5 == 0
    train = ~trial if min(trial.sum(), (~trial).sum()) >= 20 else np.ones(len(tiles), bool)
    scale = fit_scale(raw[train], matched[train])
    scaled = scale*raw
    if not train.all():
        test_z = scale*boundary.source_z[trial]
        predicted = ray_interpolation(camera, boundary.pixels[train], scaled[train], matched[train],
                                      boundary.pixels[trial])
        expected = boundary.target_z[trial]
        heldout = {
            "samples": int(trial.sum()),
            "before_absrel": float(np.mean(abs(boundary.source_z[trial]/expected-1.))),
            "global_absrel": float(np.mean(abs(test_z/expected-1.))),
            "local_absrel": float(np.mean(abs((test_z+predicted)/expected-1.))),
        }
    else:
        heldout = None

    y, x = np.nonzero(boundary.trim)
    query = np.column_stack((x, y))
    residual = ray_interpolation(camera, boundary.pixels, scaled, matched, query)
    delta = np.zeros(boundary.trim.shape, "f4")
    original_z = boundary.moving.depth[y, x]
    cap = np.minimum(settings["max_offset_m"], settings["max_offset_ratio"]*original_z)
    delta[y, x] = np.clip((scale-1.)*original_z+residual, -cap, cap)
    distance, _ = nearest(~boundary.trim)
    weights = np.where(boundary.trim, smoothstep(distance/7.), 0.).astype("f4")
    return delta, weights, {"scale": scale, "matched_rays": len(raw), "spatial_holdout": heldout,
                            "median_proposed_displacement_m": float(np.median(abs(delta[y, x])))}


def accumulate(layer, anchor_source, anchor_camera, measurements, settings):
    """Combine view-specific axial offsets into a scale along the reference ray."""
    origin = optical_center(anchor_camera)
    radial = layer.means-origin
    correction = np.zeros(len(layer), "f4")
    support = np.zeros(len(layer), "f4")
    votes = np.zeros(len(layer), "i2")
    original = layer.sources == anchor_source
    for boundary, delta, weight in measurements:
        camera = boundary.camera
        coords, z = camera.project(layer.means)
        uv, visible = pixels_at(coords, camera)
        x, y = uv.T
        known = boundary.moving.depth[y, x]
        full = boundary.original.depth[y, x]
        jacobian = radial @ camera.world_to_camera[2, :3]
        valid = (visible & ~original & (z > .3) & (jacobian > .25) & (weight[y, x] > .03)
                 & (abs(z-known) <= np.maximum(.15, .043*known))
                 & (abs(z-full) <= np.maximum(.18, .05*full)))
        q = np.flatnonzero(valid)
        tone = weight[y[q], x[q]]
        change = delta[y[q], x[q]] / jacobian[q]
        correction[q] += tone*change
        support[q] += tone
        votes[q] += 1
    result = correction / np.maximum(support, settings["min_view_weight"])
    report = {"single_view_points": int((votes == 1).sum()), "multi_view_points": int((votes >= 2).sum())}
    return result, report


def apply_depth(layer, origin, ratios, strength):
    move = abs(ratios*strength) >= 1e-5
    scale = 1. + (ratios[move]*strength).astype("f4")
    means, covars = layer.means.copy(), layer.covars.copy()
    means[move] = origin + scale[:, None]*(means[move]-origin)
    covars[move] *= scale[:, None, None]**2
    if move.any():
        change = np.linalg.norm(means[move]-layer.means[move], axis=1)
        stats = {"points": int(move.sum()), "median_m": float(np.median(change)),
                 "p95_m": float(np.quantile(change, .95)), "max_m": float(change.max())}
    else:
        stats = {"points": 0}
    return replace(layer, means=means, covars=covars), stats


def score(renderer, world, cases):
    rows = {}
    for name, (camera, items) in cases.items():
        full, _ = observe(renderer, *world, camera)
        errors = []
        for boundary in items:
            if boundary is None:
                continue
            x, y = boundary.pixels.astype("i4").T
            expected = boundary.target_z
            z = full.depth[y, x]
            witnessed = full.supported[y, x]
            error = np.where(witnessed, abs(z/expected-1.), .40)
            errors.append(error)
        if not errors:
            continue
        rows[name] = {"mean_absrel": float(np.mean(np.concatenate(errors))),
                      "samples": sum(map(len, errors)), "support": float(full.supported.mean())}
    return rows


def mean_depth(rows, prefix):
    return float(np.mean([v["mean_absrel"] for k, v in rows.items() if k.startswith(prefix)]))


def choose(renderer, before, origin, ratios, cases, settings):
    base = score(renderer, before, cases)
    if len([key for key in base if key.startswith("route_")]) < 3:
        raise ValueError("At least three separate route cameras must validate the result.")
    candidates = []
    for strength in settings["strengths"]:
        updates = [apply_depth(layer, origin, ratio, strength) for layer, ratio in zip(before, ratios, strict=True)]
        world, motion = zip(*updates, strict=True)
        measured = score(renderer, world, cases)
        loss = mean_depth(measured, "route_")
        smallest_coverage = min(measured[k]["support"]-base[k]["support"] for k in base)
        worst_route = max(measured[k]["mean_absrel"]-base[k]["mean_absrel"]
                          for k in base if k.startswith("route_"))
        accepted = (loss < mean_depth(base, "route_")-.00001
                    and smallest_coverage >= -.0025 and worst_route <= .0020)
        candidates.append((loss, accepted, strength, world, measured, motion, smallest_coverage, worst_route))
    rows = [{"strength": a[2], "route_absrel": a[0], "eligible": a[1], "support_delta": a[6],
             "max_route_error_increase": a[7]} for a in candidates]
    eligible = [value for value in candidates if value[1]]
    if not eligible:
        return before, base, base, rows, {"strength": 0., "updates": [{"points": 0}, {"points": 0}]}
    value = min(eligible, key=lambda row: row[0])
    return value[3], base, value[4], rows, {"strength": value[2], "updates": list(value[5])}


def cameras(scene, route, fractions):
    fit = {v["id"]: tuple(v["pose"]) for v in scene["views"]}
    candidates = np.asarray(route)[:, 1:4]
    chosen = list(fit.values())
    extra = {}
    for fraction in fractions:
        order = np.argsort(abs(np.arange(len(route))-round(fraction*(len(route)-1))))
        for index in order:
            pose = tuple(candidates[index])
            differ = [np.linalg.norm((np.asarray(other)-pose)*[1., 1., .04]) for other in chosen]
            if min(differ) > .075:
                extra[f"route_{index}"] = pose
                chosen.append(pose)
                break
    return {k: camera_at(*pose, size=tuple(scene["size_px"])) for k, pose in (fit | extra).items()}


def write_comparison(renderer, before, after, cases, output):
    rgb, depths, shifts = [], [], []
    for key in ("left", "right", "back"):
        camera, _ = cases[key]
        original, _ = observe(renderer, *before, camera)
        updated, _ = observe(renderer, *after, camera)
        for label, view in (("Before", original), ("After", updated)):
            rgb.append((key.title()+" | "+label, view.rgb))
            depths.append((key.title()+" | "+label, depth_colors(view.depth, .8, 108.)))
        both = original.supported & updated.supported
        difference = np.where(both, abs(updated.depth-original.depth)/np.maximum(original.depth, .2), 0.)
        scaled = np.rint((difference/.08).clip(0, 1)*255).astype("u1")
        colors = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(original.rgb, cv2.COLOR_RGB2GRAY).astype("f4")*.43
        blend = smoothstep(scaled.astype("f4")/13.)[..., None]
        display = np.rint(blend*colors+(1.-blend)*gray[..., None]).astype("u1")
        shifts.append((key.title()+" | Relative depth change, 0-8%", display))
    sheet(rgb, output/"rgb-before-after.jpg", cell=(640, 363), columns=2)
    sheet(depths, output/"depth-before-after.jpg", cell=(640, 363), columns=2)
    sheet(shifts, output/"depth-change.jpg", cell=(560, 317), columns=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "settings", "base", "route", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--anchor-image", type=Path)
    parser.add_argument("--subject-config", type=Path)
    parser.add_argument("--skip-tour", action="store_true")
    args = parser.parse_args()
    scene = json.loads(args.input.read_text())
    specs = json.loads(args.settings.read_text())
    settings = specs["shared"] | specs["scenes"][scene["id"]]
    if checksum(args.base) != settings["base_sha256"]:
        raise ValueError("The base world must be the matching color-aligned scene.")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    route, fps = paths(args.route)
    before = layers(args.base)
    source = scene["anchor_source"]
    keyframes = cameras(scene, route, settings["route_fractions"])
    anchor_camera = camera_at(0, 0, 0, size=tuple(scene["size_px"]))
    origin = optical_center(anchor_camera)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    print(scene["id"], torch.cuda.get_device_name(0), flush=True)
    with meter:
        with meter.measure("luciddreamer_depth_alignment"):
            subjects = []
            if scene.get("pasture"):
                spec = json.loads(args.subject_config.read_text())
                anchor = before[0].take(before[0].sources == source)
                _, subjects, _, _ = anchor_subjects(anchor, renderer, spec, args.anchor_image, output)
            cases = {name: (camera, boundaries(renderer, before, source, subjects, camera, settings))
                     for name, camera in keyframes.items()}
            adjustments = [[], []]
            alignments = []
            for name, (_, items) in cases.items():
                if name.startswith("route_"):
                    continue
                for layer, boundary in enumerate(items):
                    if boundary is None:
                        continue
                    delta, weight, facts = depth_field(boundary, settings)
                    adjustments[layer].append((boundary, delta, weight))
                    alignments.append({"camera": name, "layer": layer, **facts})
            accumulations = [accumulate(layer, source, anchor_camera, adjustments[i], settings)
                             for i, layer in enumerate(before)]
            ratios, counts = zip(*accumulations, strict=True)
            world, baseline, selected, trials, final = choose(renderer, before, origin, ratios, cases, settings)
            for old, new in zip(before, world, strict=True):
                for key in ("rgb", "opacity", "sources", "normals"):
                    if not np.array_equal(getattr(old, key), getattr(new, key)):
                        raise ValueError(f"The depth pass altered {key}.")
            checkpoint = output/"world.npz"
            save_layers(checkpoint, *world)
            print("validation", mean_depth(baseline, "route_"), mean_depth(selected, "route_"), final, flush=True)
            print("candidate_scores", trials, flush=True)
        with meter.measure("same_camera_depth_and_rgb_render"):
            write_comparison(renderer, before, world, cases, output)
            frames = [] if args.skip_tour else video(renderer, before, world, route, fps, (960, 540), output/"tour.mp4")
    write_record(output/"report.json", {
        "scene": scene["id"], "source": REFERENCE, "input_sha256": checksum(args.input),
        "base_sha256": checksum(args.base), "world_sha256": checksum(checkpoint),
        "code_sha256": checksum(Path(__file__)), "configuration_sha256": checksum(args.settings),
        "route_sha256": checksum(args.route), "gpu": torch.cuda.get_device_name(0),
        "gaussians": sum(map(len, world)), "ray_pairs": alignments, "view_support": counts,
        "baseline": baseline, "selected": selected, "trials": trials, "selection": final,
        "before_route_absrel": mean_depth(baseline, "route_"), "after_route_absrel": mean_depth(selected, "route_"),
        "fps": fps, "frames": frames, "memory": meter.report(),
    })


if __name__ == "__main__":
    main()

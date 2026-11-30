"""Repaint visible seams in three Gaussian scenes with depth-separated SDXL guides."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import anchor_subjects, expand, largest, observe, paths, screen_subject, shrink, video
from lucid_capture import RecordedDecode, footprint_join, save_capture
from meadow_shared_depth import depth_colors, sheet, smoothstep, stable
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.town_geometry import camera_at
from refine_lucid_joins import align
from village import load_pipeline, sample
from village_refine import layers, nearest, outline
from village_route import hole_mask, reflect_boundary, save_layers


@dataclass(frozen=True)
class Inspection:
    camera: object
    before: object
    front_alpha: np.ndarray
    core: np.ndarray
    edge: np.ndarray
    trim: np.ndarray
    protected: np.ndarray
    strips: tuple
    pairs: tuple[np.ndarray, np.ndarray]


def protected_subjects(renderer, subjects, camera, view):
    protected = np.zeros(view.alpha.shape, bool)
    for part in subjects:
        alpha, z = screen_subject(renderer, part, camera)
        solid = largest((alpha >= .75) & (z > .15)
                        & (abs(z-view.depth) <= np.maximum(.24, .06*view.depth)))
        protected |= expand(solid, 11)
    return protected


def side_strips(inner, outer, pad):
    """Find the gap between nested source footprints on either side."""
    height, width = inner.shape
    y = np.arange(height)
    xx = np.arange(width)[None, :]
    good = (y >= .14*height) & (y <= .88*height)
    shared = np.any(inner, axis=1) & np.any(outer, axis=1)
    strips = []
    for side in (-1, 1):
        ix = np.argmax(inner[:, ::-side], axis=1)
        ox = np.argmax(outer[:, ::-side], axis=1)
        if side == 1:
            ix, ox = width-1-ix, width-1-ox
        distance = (ox-ix) * side
        stable_y = shared & good & (distance >= 13) & (distance <= .22*width)
        stable_y &= (ix > 26) & (ix < width-27)
        if stable_y.sum() < .30*height:
            continue
        ix = np.interp(y, y[stable_y], ix[stable_y])
        ox = np.interp(y, y[stable_y], ox[stable_y])
        ix = median_filter(ix, size=13)
        ox = median_filter(ox, size=13)
        l, r = np.minimum(ix, ox), np.maximum(ix, ox)
        coverage = ((xx >= (l-pad)[:, None]) & (xx <= (r+pad)[:, None])
                    & ((y >= 5) & (y < height-5))[:, None])
        strips.append((coverage, l, r))
    return tuple(strips)


def strip_pairs(view, strips):
    """Sample fixed jumps at both source edges across compatible depth."""
    h, w = view.alpha.shape
    y = np.arange(h)
    pairs = []
    rgb = view.rgb.astype("f4")
    for _, left, right in strips:
        for boundary in (left, right):
            x = np.rint(boundary).astype("i4")
            a, b = (x-5).clip(0, w-1), (x+5).clip(0, w-1)
            za, zb = view.depth[y, a], view.depth[y, b]
            same = abs(za-zb) <= np.maximum(.23, .085*np.minimum(za, zb))
            jump = abs(rgb[y, a]-rgb[y, b]).mean(axis=1)
            good = (view.supported[y, a] & view.supported[y, b] & same
                    & (jump >= 8) & (y >= .08*h) & (y <= .91*h))
            pairs.append((y[good]*w+a[good], y[good]*w+b[good]))
    return tuple(np.concatenate(parts) for parts in zip(*pairs, strict=True)) if pairs else None


def strip_guide(reference, estimate, strips, mask, pad):
    """Set a joint texture guide across both edges using retained pixels beyond them."""
    y, x = np.indices(mask.shape, dtype="f4")
    for coverage, lower, upper in strips:
        left = lower[:, None]-pad
        right = upper[:, None]+pad
        t = ((x-left)/(right-left)).clip(0, 1)
        a = np.broadcast_to(left-2.-21.*t, x.shape).astype("f4")
        b = np.broadcast_to(right+2.+21.*(1.-t), x.shape).astype("f4")
        pick = smoothstep(t)
        low = cv2.remap(reference.rgb, a, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        high = cv2.remap(reference.rgb, b, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # If the chosen colors come from different depth layers, favor the
        # same layer as the old target surface through the center of the strip.
        za = cv2.remap(reference.depth, a, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        zb = cv2.remap(reference.depth, b, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        d = np.maximum(reference.depth, .15)
        affinity_a = np.maximum(.05, 1. / (1.+(abs(za-d)/(.25+.13*d))**2))
        affinity_b = np.maximum(.05, 1. / (1.+(abs(zb-d)/(.25+.13*d))**2))
        pick = (pick*affinity_b) / ((1.-pick)*affinity_a+pick*affinity_b)
        guided = (1.-pick[..., None])*low + pick[..., None]*high
        edit = coverage & mask
        estimate[edit] = np.rint(guided[edit]).clip(0, 255).astype("u1")
    return estimate


def repair_scope(renderer, world, anchor, subjects, camera, config):
    before, front_alpha = observe(renderer, *world, camera)
    _, edge, core = footprint_join(renderer, world[0], anchor, world[1], camera, before, config)
    anchor_view, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    _, anchor_edge = outline(anchor_view)
    # Keep the established overlap seams, plus the wider shape of the anchor
    # footprint where it is covered by nearby pixels of compatible depth.
    known = before.supported
    protected = protected_subjects(renderer, subjects, camera, before)
    inner, first = nearest(known & core)
    outer, second = nearest(known & ~core)
    z1, z2 = before.depth.ravel()[first], before.depth.ravel()[second]
    shared_depth = abs(z1-z2) <= np.maximum(.25, .095*np.minimum(z1, z2))
    edge |= anchor_edge & shared_depth & (inner <= 10) & (outer <= 12)
    edge &= ~protected
    distance, _ = nearest(edge)
    # A fixed-pixel band is wider than the initial narrow metric radius.
    # Limit it to linked surfaces and preserve the cow regions.
    trim = known & ~protected & (distance <= config["color_width_px"])
    trim &= shared_depth | (distance <= 5)
    strips = ()
    if config["wide_strips"]:
        primary_footprint, _ = outline(replace(before, alpha=front_alpha))
        strips = side_strips(core, primary_footprint, config["strip_pad_px"])
        if strips:
            trim = (np.logical_or.reduce([strip[0] for strip in strips]) | (trim & (distance < 7))) & ~protected
    gaps = hole_mask(before.alpha) & ~protected
    if config.get("pasture"):
        yy = np.arange(camera.height)[:, None]
        trim &= (yy >= .09*camera.height) & (yy < .93*camera.height)
        trim &= (before.depth >= 8.1) | (yy > .58*camera.height)
        gaps &= ~expand((before.depth > .2) & (before.depth < 8.), 12)
    band = edge & (inner <= 6) & (outer <= 8) & shared_depth
    if band.sum() < 55:
        raise ValueError("A validation camera has too few comparable seam samples.")
    contrast_pairs = strip_pairs(before, strips)
    pairs = (first[band], second[band])
    if contrast_pairs is not None and len(contrast_pairs[0]) >= 40:
        pairs = contrast_pairs
    return Inspection(camera, before, front_alpha, core, edge, trim, protected, strips, pairs), gaps


def isophote_guide(inspect, alternate, mask):
    """Carry known isophotes across the seam, keeping distinct depth layers."""
    view = inspect.before
    context = view.supported & ~mask
    reflected, distance = reflect_boundary(view.rgb, context, mask)
    expected = np.where(view.supported, view.depth, view.depth.ravel()[nearest(context)[1]])
    comparable = (alternate.supported & (alternate.depth > .2)
                  & (abs(alternate.depth-expected) <= np.maximum(.22, .07*expected)))
    # The alternate layer is the projection of non-anchor splats. Its colors
    # initialize compatible holes but cannot cover any nearer projected object.
    missing = mask & ~view.supported & comparable
    canvas = reflected.copy()
    canvas[missing] = alternate.rgb[missing]
    solve = mask & ~missing
    # NS inpainting propagates isophotes. Solve the small bands of each depth
    # group separately so that dark foreground structures cannot leak into a sky.
    depth = np.log(np.maximum(expected, .18))
    edges = np.unique(np.quantile(depth[mask], [.32, .69]))
    group = np.digitize(depth, edges)
    estimate = canvas.copy()
    for index in range(len(edges)+1):
        chosen = solve & (group == index)
        if chosen.sum() < 20:
            continue
        volume = (group == index) | ((depth >= depth[chosen].min()-.075) & (depth <= depth[chosen].max()+.075))
        allowed = volume & ~mask & view.supported & expand(chosen, 56)
        if allowed.sum() < 32:
            continue
        neighbor, _ = reflect_boundary(view.rgb, allowed, expand(chosen, 8) & ~allowed)
        band = canvas.copy()
        border = expand(chosen, 8) & ~allowed & ~chosen & ~missing
        band[border] = neighbor[border]
        estimate[chosen] = cv2.inpaint(band, chosen.astype("u1"), 4, cv2.INPAINT_NS)[chosen]
    # Carry texture from the second registered source only when its color is
    # in the same range as the original geometry at the observed depth.
    drift = abs(alternate.rgb.astype("f4")-view.rgb).mean(axis=2)
    donor = mask & comparable & view.supported & (drift <= 28.)
    detail = alternate.rgb.astype("f4") - cv2.GaussianBlur(alternate.rgb.astype("f4"), (0, 0), 2.2)
    estimate[donor] = np.rint(estimate[donor]+.38*detail[donor]).clip(0, 255).astype("u1")
    estimate[~mask] = view.rgb[~mask]
    return estimate, {"reprojected_hole_px": int(missing.sum()), "compatible_source_texture_px": int(donor.sum()),
                      "mask_depth_bands": len(edges)+1, "max_context_dist_px": float(distance[mask].max())}


def seed_captures(renderer, world, anchor, subjects, spec, painter, output):
    captures, inspectors = [], {}
    primary, background = world
    alternate = primary.take(primary.sources != spec["anchor_source"])
    for view in spec["views"]:
        camera = camera_at(*view["pose"], size=tuple(spec["size_px"]))
        inspect, gaps = repair_scope(renderer, world, anchor, subjects, camera, spec)
        inspectors[view["id"]] = inspect
        mask = inspect.trim | (expand(gaps, 7) & ~inspect.protected)
        if mask.sum() < 200:
            raise ValueError("Expected an editable boundary at the recorded camera.")
        back, _ = observe(renderer, alternate, background, camera)
        guide, evidence = isophote_guide(inspect, back, mask)
        guide = strip_guide(inspect.before, guide, inspect.strips, mask, spec["strip_pad_px"])
        strength = spec["strip_strength"] if inspect.strips else spec["structure_strength"]
        rgb = sample(painter, spec, view["seed"], repair=(guide, mask), strength=strength)
        raw = painter.rgb.copy()
        if not np.array_equal(rgb[~mask], inspect.before.rgb[~mask]):
            raise ValueError("The proposal altered known RGB outside the edit.")
        directory = output/view["id"]
        save_capture(directory, inspect.before, mask, gaps, inspect.edge, inspect.core, guide, raw, rgb)
        info = view | evidence | {"edit_px": int(mask.sum()), "disoccluded_px": int(gaps.sum()),
                                  "protected_px": int(inspect.protected.sum()), "outside_mask_exact": True,
                                  "bridged_strips": len(inspect.strips), "strength": strength}
        print(spec["id"], "SDXL", info, flush=True)
        captures.append((inspect, mask, guide, rgb, info, directory))
    return captures, inspectors


def paired_correction(world, captures, estimator):
    aligned = []
    for inspect, mask, guide, rgb, info, directory in captures:
        raw, _ = estimator.estimate(rgb)
        depth, statistics = align(world, inspect.camera, inspect.before, raw, mask)
        Image.fromarray(depth_colors(depth, .5, 115.)).save(directory/"06-aligned-depth.png")
        usable = (inspect.before.supported & mask & ~inspect.protected
                  & (abs(depth-inspect.before.depth) <= np.maximum(.36, .115*inspect.before.depth)))
        if usable.sum() < 110:
            raise ValueError("Too little SDXL content agrees with the old surface depth.")
        evidence = np.where(usable, smoothstep(nearest(~mask)[0]/9.), 0.).astype("f4")
        start = inspect.before.rgb.astype("f4")
        guide_edit = np.clip((guide.astype("f4")-start)/255., -.32, .32)
        model_edit = np.clip((rgb.astype("f4")-start)/255., -.32, .32)
        aligned.append((inspect, evidence, guide_edit, model_edit))
        info.update({"depth_alignment": statistics, "depth_agreeing_edit_px": int(usable.sum())})
    return aligned


def apply_colors(world, sources, model_share, gain):
    finished, counts = [], []
    for index, layer in enumerate(world):
        weights = np.zeros(len(layer), "f4")
        accumulated = np.zeros_like(layer.rgb)
        for inspect, evidence, guide, proposal in sources:
            uv, z = inspect.camera.project(layer.means)
            xy, inside = pixels_at(uv, inspect.camera)
            x, y = xy.T
            observed_z = inspect.before.depth[y, x]
            front = inspect.front_alpha[y, x]
            visible_layer = front >= .60 if index == 0 else front < .60
            visible = (inside & (z > .15) & visible_layer & (evidence[y, x] > .025)
                       & (abs(z-observed_z) <= np.maximum(.13, .031*observed_z)))
            selected = np.flatnonzero(visible)
            vx, vy = x[selected], y[selected]
            weight = evidence[vy, vx]
            delta = (1.-model_share)*guide[vy, vx] + model_share*proposal[vy, vx]
            accumulated[selected] += delta*weight[:, None]
            weights[selected] += weight
        amount = np.maximum(weights, 1.)
        color = (layer.rgb + gain*accumulated/amount[:, None]).clip(0, 1)
        counts.append(int(np.any(layer.rgb != color, axis=1).sum()))
        finished.append(replace(layer, rgb=color))
    return tuple(finished), counts


def evaluate(renderer, world, views):
    scores = {}
    for name, case in views.items():
        rgb, _ = observe(renderer, *world, case.camera)
        if not np.array_equal(rgb.depth, case.before.depth) or not np.array_equal(rgb.alpha, case.before.alpha):
            raise ValueError("The RGB-only fusion altered depth or coverage.")
        if case.protected.any() and not np.array_equal(rgb.rgb[case.protected], case.before.rgb[case.protected]):
            # Cross-camera reprojection of an edited background pixel can
            # affect a very small number of blend pixels around a protected cow.
            delta = abs(rgb.rgb[case.protected].astype("f4")-case.before.rgb[case.protected])
            cow_delta = float(delta.mean())
        else:
            cow_delta = 0.
        a, b = case.pairs
        color = rgb.rgb.reshape(-1, 3).astype("f4")
        scores[name] = {"rgb_jump": float(abs(color[a]-color[b]).mean()),
                        "pairs": len(a), "protected_rgb_change": cow_delta,
                        "coverage": float(rgb.supported.mean())}
    return scores


def pick(renderer, before, sources, inspectors, spec):
    initial = evaluate(renderer, before, inspectors)
    choices = []
    for amount, gain in spec["blends"]:
        world, count = apply_colors(before, sources, amount, gain)
        scores = evaluate(renderer, world, inspectors)
        changes = {key: scores[key]["rgb_jump"]-initial[key]["rgb_jump"] for key in scores}
        test = [value for key, value in changes.items() if key.startswith("route")]
        worst = max(test, default=0.)
        mean = float(np.mean(list(changes.values())))
        safe = worst <= spec["route_tolerance"] and max(row["protected_rgb_change"] for row in scores.values()) <= .32 and mean < -.01
        choices.append((mean, safe, world, scores, count, amount, gain, worst))
    valid = [row for row in choices if row[1]]
    record = [{"mean_rgb_jump_change": row[0], "accepted": row[1], "model_mix": row[5],
               "strength": row[6], "worst_heldout_jump_increase": row[7]} for row in choices]
    if not valid:
        return before, initial, initial, record, {"updated_splats": [0,0], "method": "preserve"}
    _, _, world, after, count, amount, gain, _ = min(valid, key=lambda row: row[0])
    return world, initial, after, record, {"updated_splats": count, "model_mix": amount, "strength": gain}


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("input", "settings", "base", "route", "sdxl", "depth", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--anchor-image", type=Path)
    parser.add_argument("--subject-config", type=Path)
    args = parser.parse_args()
    scene = json.loads(args.input.read_text())
    settings = json.loads(args.settings.read_text())
    config = scene | settings["shared"] | settings["scenes"][scene["id"]]
    if checksum(args.base) != config["baseline_sha256"]:
        raise ValueError("The replay world must match the previous scene.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    before = layers(args.base)
    primary = before[0]
    anchor = primary.take(primary.sources == config["anchor_source"])
    route, fps = paths(args.route)
    renderer = Renderer(160)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    meter = MemoryBudget(BUDGET_BYTES)
    print(f"{config['id']} on {torch.cuda.get_device_name(0)}", flush=True)
    with meter:
        with meter.measure("sdxl_reprojection_and_guided_completion"):
            subjects = []
            if config.get("pasture"):
                subject_spec = json.loads(args.subject_config.read_text())
                _, subjects, _, _ = anchor_subjects(anchor, renderer, subject_spec, args.anchor_image, out)
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = RecordedDecode(StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False))
            captures, inspectors = seed_captures(renderer, before, anchor, subjects, config, painter, out)
            del painter, pipe
            torch.cuda.empty_cache()
        with meter.measure("depth_gate_and_rgb_fusion"):
            estimator = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            depth_info = estimator.info
            candidates = paired_correction(before, captures, estimator)
            del estimator
            torch.cuda.empty_cache()
            for fraction in config["route_validation"]:
                index = int(round(fraction*(len(route)-1)))
                cam = camera_at(*route[index][1:], size=tuple(config["size_px"]))
                inspectors[f"route_{index}"], _ = repair_scope(renderer, before, anchor, subjects, cam, config)
            world, initial, result, trials, selected = pick(renderer, before, candidates, inspectors, config)
            checkpoint = out/"world.npz"
            save_layers(checkpoint, *world)
            for name, step in result.items():
                print(name, initial[name]["rgb_jump"], step["rgb_jump"], flush=True)
            print("Selected", selected, flush=True)
        with meter.measure("matched_camera_render"):
            panels = []
            for name in ("left", "right", "back"):
                inspect = inspectors[name]
                after, _ = observe(renderer, *world, inspect.camera)
                panels.extend([(name.title()+" | Before", inspect.before.rgb), (name.title()+" | After", after.rgb)])
            sheet(panels, out/"before-after.jpg", columns=2, cell=(720, 408))
            gallery = []
            for _, _, _, _, info, directory in captures:
                for label, filename in (("Guide", "03-guide.png"), ("SDXL raw", "04-sdxl-decoded.png"),
                                        ("Aligned depth", "06-aligned-depth.png")):
                    gallery.append((info["id"].title()+" | "+label,
                                    np.array(Image.open(directory/filename).convert("RGB"))))
            sheet(gallery, out/"inpaint-and-depth.jpg", columns=3, cell=(440, 249))
            frames = video(renderer, before, world, route, fps, (960, 540), out/"tour.mp4")
    write_record(out/"report.json", {
        "scene": config["id"], "baseline_sha256": checksum(args.base), "world_sha256": checksum(checkpoint),
        "script_sha256": checksum(Path(__file__)), "input_sha256": checksum(args.input),
        "settings_sha256": checksum(args.settings), "route_sha256": checksum(args.route),
        "depth": depth_info, "camera_config": spec_sizes(config), "gpu": torch.cuda.get_device_name(0),
        "diffusers": version("diffusers"), "inferences": [row[4] for row in captures],
        "before": initial, "after": result, "trials": trials, "selection": selected,
        "geometry_changed": False, "fps": fps, "frames": frames, "memory": meter.report(),
    })


def spec_sizes(config):
    return {"capture_px": config["size_px"], "movie_px": [960, 540]}


if __name__ == "__main__":
    main()

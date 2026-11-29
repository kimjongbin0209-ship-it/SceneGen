"""Remove depth-bridge fragments and acquire corroborated cattle surfaces."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from complete_multiview import (
    compare, expand, guard_patch, largest, nearest, observe, rect_mask, screen_subject, seed_mask, shrink,
)
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import initialize, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, ray_depth
from village_route import reflect_boundary, save_layers


@dataclass(frozen=True)
class Cow:
    name: str
    anchor_mask: np.ndarray
    measured: object
    center: np.ndarray
    axes: np.ndarray
    radii: np.ndarray
    tail: np.ndarray
    ground: float

    def scaled(self, xyz):
        return ((xyz - self.center) @ self.axes) / self.radii


def identify(primary, renderer, anchor_image, config):
    camera = camera_at(0, 0, 0, size=(768, 432))
    anchor = primary.take(primary.sources == 0)
    view, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    rgb = np.array(Image.open(anchor_image).convert("RGB").resize((camera.width, camera.height)))
    uv, z = camera.project(primary.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    origin = optical_center(camera)
    rays = camera.rays()
    cows = []
    cut = np.zeros(len(primary), bool)
    audit = []
    for entry in config["subjects"]:
        silhouette = seed_mask(rgb, rect_mask(view.alpha.shape, entry["bounds_px"]),
                               rect_mask(view.alpha.shape, entry["seed_px"]))
        stable = shrink(silhouette, 5) & view.supported
        collar = ~expand(silhouette, 7) & view.supported
        _, front = nearest(stable)
        _, behind = nearest(collar)
        fg = view.depth.ravel()[front].reshape(stable.shape)
        bg = view.depth.ravel()[behind].reshape(stable.shape)

        def point(pixel):
            a, b = pixel
            return origin + view.depth[b, a] * rays[b, a]

        head = point(entry["head_px"])
        tail = point(entry["tail_px"])
        direction = tail - head
        direction[1] = 0.
        direction /= np.linalg.norm(direction)
        cross = np.array([-direction[2], 0., direction[0]])
        axes = np.column_stack((direction, [0., 1., 0.], cross))
        torso = stable & rect_mask(stable.shape, entry["torso_px"])
        positions = (origin + view.depth[..., None] * rays)[torso]
        low, high = np.quantile(positions @ axes, [.07, .93], axis=0)
        radii = np.maximum((high - low) * .59, entry["min_radii_m"])
        midpoint = (low + high) / 2
        # Move the cross-section slightly inward from the observed coat.
        midpoint[2] += .26 * radii[2] * np.sign(midpoint[2] - origin @ cross)
        center = axes @ midpoint
        ground = float(np.quantile((origin + view.depth[..., None] * rays)[
            rect_mask(stable.shape, entry["ground_px"]) & view.supported, 1], .4))
        measured = inside & stable[y,x] & (primary.sources == 0)
        measured &= np.abs(z - fg[y,x]) <= np.maximum(.25, .039 * z)
        cow = Cow(entry["id"], silhouette, primary.take(measured), center, axes, radii, tail, ground)
        shape = cow.scaled(primary.means)
        # Intermediate depth samples on a silhouette connect two physical
        # layers. Opacity alone cannot identify them as artifacts.
        uncertain = expand(silhouette, 14) & ~shrink(silhouette, 8)
        front_margin = np.maximum(.22, .025 * fg[y,x])
        back_margin = np.maximum(.24, .024 * bg[y,x])
        between = (z > fg[y,x] + front_margin) & (z < bg[y,x] - back_margin)
        elevated = (primary.means[:,1] > ground + .20) & (primary.means[:,1] < center[1] + 2.2)
        near = (np.abs(shape[:,2]) < 3.2) & (np.abs(shape[:,0]) < 3.5)
        bridges = inside & uncertain[y,x] & between & elevated & near
        # Expand the cut outwards from identified depth bridges in 3D. This
        # finds filler immediately alongside the same torn surface.
        candidates = np.flatnonzero(inside & uncertain[y,x] & elevated & near & ~measured
                                   & (z > fg[y,x] - .25) & (z < bg[y,x] - back_margin))
        drop = bridges.copy()
        if bridges.any() and len(candidates):
            distance = cKDTree(primary.means[bridges]).query(primary.means[candidates],
                                                            distance_upper_bound=.24, workers=4)[0]
            drop[candidates[np.isfinite(distance)]] = True
        cut |= drop
        audit.append({"name": cow.name, "center_m": center.tolist(), "radii_m": radii.tolist(),
                      "tail_m": tail.tolist(), "ground_m": ground,
                      "removed": int(drop.sum()), "removed_anchor": int((drop & (primary.sources == 0)).sum()),
                      "retained_anchor_surface": len(cow.measured)})
        cows.append(cow)
    return primary.take(~cut), primary.take(cut), cows, audit


def view_at(position, target, size):
    offset = np.asarray(target) - position
    yaw = np.degrees(np.arctan2(offset[2], offset[0]))
    return camera_at(float(position[0]), float(position[2]), float(yaw), size=size)


def torso_projection(cow, camera):
    origin = optical_center(camera)
    o = cow.scaled(origin)
    rays = camera.rays() @ cow.axes / cow.radii
    a = np.einsum("...i,...i->...", rays, rays)
    b = rays @ o
    c = o @ o - 1.
    discr = b*b - a*c
    root = np.sqrt(np.maximum(0, discr))
    z = (-b - root) / a
    return np.where((discr > 0) & (z > .15), z, 0).astype("f4")


def acquisition_camera(cow, row, size):
    # Offsets are relative to the estimated torso frame. Positive length
    # places the camera behind the animal, even when each animal faces differently.
    axis, lateral = row["offset_m"]
    position = cow.center + axis * cow.axes[:,0] + lateral * cow.axes[:,2]
    return view_at(position, cow.center, size)


@dataclass(frozen=True)
class View:
    camera: object
    rgb: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    source: int


def cow_prompt(cow, row, size):
    coat = ("black and white Holstein with a warm chestnut flank"
            if cow.name == "holstein" else "deep chestnut Jersey cow")
    viewpoint = "rear three-quarter view" if row["offset_m"][0] > 3 else "side view"
    return {
        "size_px": size, "steps": 28, "guidance": 6.3,
        "repair_prompt": (
            f"Photograph of the same grazing {coat} from a {viewpoint}. "
            "Complete the existing rounded hindquarters and tail root in the mask. "
            "Match afternoon rim light, short coat texture and pasture. Keep the long body on one animal."
        ),
        "repair_prompt_2": (
            "Realistic bovine anatomy, solid curved rump and flank joining the visible body. "
            "Natural coat pattern, grazing head stays low and out of the rear view, subtle backlit fur."
        ),
        "negative_prompt": "second cow, duplicate anatomy, face on rump, extra head, extra leg, floating tail, grass on body, hole, streak, collage, blur, text",
        "negative_prompt_2": "horns on hindquarters, standing head, transparent animal, joined animals, ghost limbs, overpainted outline, plastic, watermark",
    }


def guide_color(cow, camera, depth):
    good = depth > 0
    world = optical_center(camera) + camera.rays()[good] * depth[good, None]
    xyz = cow.scaled(cow.measured.means)
    torso = (np.abs(xyz[:,1]) < 1.16) & (np.abs(xyz[:,0]) < 1.15)
    positions, palette = xyz[torso], cow.measured.rgb[torso]
    distance, ids = cKDTree(positions).query(cow.scaled(world), k=8, workers=4)
    weight = 1. / np.maximum(distance, .075)**2
    rgb = (palette[ids] * (weight / weight.sum(axis=1, keepdims=True))[...,None]).sum(axis=1)
    guide = np.zeros((*depth.shape,3), "u1")
    guide[good] = np.rint(rgb*255).clip(0,255).astype("u1")
    return guide


def fit_cow_depth(raw, old, depth, edit, fixed):
    known = old.supported & ~edit
    distance, _ = nearest(edit)
    audit = {"mode": "torso scale"}
    try:
        previous = replace(old, alpha=np.where(known, old.alpha, 0.))
        aligned, check = ray_depth(raw, previous, distance, max_global_error=.40)
        if check["heldout_median_absrel"]["ray"] > .12:
            raise ValueError("Scene depth in the opposite view did not align.")
        audit = check | {"mode": "scene ray alignment"}
    except ValueError:
        # At a true rear view there may be little of the original scene visible.
        # The 3D torso fit supplies a local, explicitly logged depth gauge.
        aligned = raw * np.median(depth[fixed] / raw[fixed])
    offset = aligned[fixed] - depth[fixed]
    correction = aligned - float(np.median(offset)) - depth
    result = depth + .75 * np.clip(correction, -.70, .70)
    audit["torso_depth_residual_m"] = float(np.median(np.abs(offset - np.median(offset))))
    return result, audit


def capture_cow(cow, renderer, world, background, row, size, painter, depth_model, source, output):
    camera = acquisition_camera(cow, row, size)
    old, _ = observe(renderer, world, background, camera)
    known_alpha, known_z = screen_subject(renderer, cow.measured, camera)
    proxy = torso_projection(cow, camera)
    body = proxy > .15
    # A color on the saved front surface is context only when it is visible
    # from this camera. On the rear side the fitted shell occludes that sheet.
    observed = (known_alpha > .77) & ((proxy <= .15) | (known_z <= proxy + .12))
    missing = body & ~observed
    if missing.sum() < 150:
        return None, row | {"status":"covered", "mask_px":int(missing.sum())}
    edit = expand(missing, 9) & ~shrink(observed, 3)
    context = old.supported & ~edit
    guide, _ = reflect_boundary(old.rgb, context, old.alpha < .72) if context.any() else (old.rgb, None)
    guide = guide.copy()
    color = guide_color(cow, camera, proxy)
    guide[missing] = color[missing]
    settings = cow_prompt(cow, row, size)
    rgb = sample(painter, settings, row["seed"], repair=(guide, edit), strength=.68)
    raw, _ = depth_model.estimate(rgb)
    permitted = expand(body, 4) & (missing | observed)
    sure = shrink(body, 11) & np.isfinite(raw) & (raw > .1)
    if sure.sum() < 80:
        return None, row | {"status":"insufficient body interior", "mask_px":int(edit.sum())}
    segmented = seed_mask(rgb, permitted, sure)
    fixed = segmented & sure & body
    depth, audit = fit_cow_depth(raw, old, proxy, edit, fixed)
    valid = (largest(segmented & body) & missing & np.isfinite(depth) & (depth > .15))
    # Limit directions with grass or sky depth crossing the candidate contour.
    near = np.abs(depth - proxy) <= .48
    valid &= near & (shrink(segmented, 1) | (shrink(body, 3) & near))
    for name, array in (("before", old.rgb), ("guide", guide), ("inpaint", rgb),
                        ("mask", valid.astype("u1") * 255)):
        Image.fromarray(array).save(output / f"{cow.name}-{row['id']}-{name}.jpg", quality=92)
    eye = optical_center(camera)
    return View(camera, rgb, depth, valid, source), row | {
        "status":"painted", "mask_px":int(edit.sum()), "candidate_px":int(valid.sum()),
        "alignment":audit, "prompt":settings,
        "pose":[float(eye[0]), float(eye[2]), float(camera.pose.yaw)],
    }


def paired_shell(cloud, view, partners):
    origin = optical_center(view.camera)
    rays = cloud.means - origin
    axial = rays @ view.camera.world_to_camera[2,:3]
    rays /= axial[:,None]
    depth_sum = np.zeros(len(cloud), "f4")
    rgb_sum = np.zeros_like(cloud.rgb)
    count = np.zeros(len(cloud), "i4")
    for other in partners:
        if other is view or not other.valid.any():
            continue
        if np.linalg.norm(optical_center(other.camera) - origin) > 4.65:
            continue
        uv, z = other.camera.project(cloud.means)
        xy, inside = pixels_at(uv, other.camera)
        x, y = xy.T
        slope = rays @ other.camera.world_to_camera[2,:3]
        expected = other.depth[y,x]
        color = other.rgb[y,x] / 255.
        agreement = (inside & other.valid[y,x] & (slope > .38) & (z > .15)
                     & (np.abs(z-expected) <= np.maximum(.20, .055*expected))
                     & (np.abs(cloud.rgb-color).mean(axis=1) <= .18))
        depth_sum[agreement] += (expected[agreement] - z[agreement]) / slope[agreement]
        rgb_sum[agreement] += color[agreement]
        count[agreement] += 1
    keep = count > 0
    scale = 1 + .5 * depth_sum[keep] / (count[keep] * axial[keep])
    layer = cloud.take(keep)
    return replace(layer, means=(origin + (layer.means-origin)*scale[:,None]).astype("f4"),
                   covars=(layer.covars*scale[:,None,None]**2).astype("f4"),
                   rgb=(.65*layer.rgb + .35*rgb_sum[keep]/count[keep,None]).astype("f4"))


def lift_shell(cow, preview, cameras, original, references, stride):
    anchor = camera_at(0, 0, 0, size=(768,432))
    fused = original.take(slice(0,0))
    counts = []
    for view in preview:
        if view is None or not view.valid.any():
            counts.append(0)
            continue
        cloud = initialize(view.camera, view.rgb, np.where(view.valid, view.depth, np.nan),
                           stride, view.source, max_depth_m=120)
        cloud.opacity[:] = .92
        paired = paired_shell(cloud, view, cameras)
        xy, inside = pixels_at(anchor.project(paired.means)[0], anchor)
        x, y = xy.T
        keep = ~inside | expand(cow.anchor_mask, 5)[y,x]
        # Keep the original front depth. Candidate views can corroborate
        # a point that is occluded by the anchor without repainting its pixels.
        viable = guard_patch(paired.take(keep), references, original.take(slice(0,0)), False)
        if len(fused) and len(viable):
            duplicate = cKDTree(fused.means).query(viable.means, distance_upper_bound=.027*stride, workers=4)[0]
            viable = viable.take(~np.isfinite(duplicate))
        fused = fused.append(viable)
        counts.append(len(viable))
    return fused, counts


def main():
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "base", "anchor-image", "sdxl", "depth", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    config = json.loads(args.input.read_text())
    original, background = layers(args.base)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    print(f"CUDA inference GPU: {torch.cuda.get_device_name(0)}", flush=True)
    with meter:
        with meter.measure("remove_depth_bridges"):
            primary, removed, cows, audit = identify(original, renderer, args.anchor_image, config)
            print("Removed fragmented splats:", len(removed), flush=True)
            anchor = camera_at(0,0,0,size=(768,432))
            baseline, _ = observe(renderer, original, background, anchor)
            references = [(anchor, baseline)]
        with meter.measure("side_and_rear_rgbd"):
            pipe = load_pipeline(args.sdxl, "cuda")
            painter = StableDiffusionXLInpaintPipeline(**pipe.components, add_watermarker=False)
            depth_model = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
            appearances = []
            for i, cow in enumerate(cows):
                candidates, records = [], []
                for j, row in enumerate(config["cow_views"]):
                    row = row | {"seed":config["cow_seed"] + 30*i + row["seed_offset"]}
                    print("Acquiring", cow.name, row["id"], flush=True)
                    view, record = capture_cow(cow, renderer, primary, background, row,
                                               tuple(config["cow_view_px"]), painter, depth_model,
                                               1800+16*i+j, args.output)
                    candidates.append(view)
                    records.append(record)
                valid = [view for view in candidates if view is not None]
                layer, counts = lift_shell(cow, candidates, valid, primary, references, stride=1)
                for record, n in zip(records, counts, strict=True):
                    record["fused"] = n
                    print(cow.name, record["id"], record["status"], n, flush=True)
                primary = primary.append(layer)
                appearances.append({"cow":cow.name, "added":len(layer), "acquisition":records})
            del painter, pipe, depth_model
            torch.cuda.empty_cache()
        with meter.measure("paired_rear_renders"):
            inspection = list(config["replay"])
            for cow in cows:
                view = acquisition_camera(cow, {"offset_m":[6.7,.12]}, (640,360))
                eye = optical_center(view)
                label = "Holstein rear" if cow.name == "holstein" else "Jersey rear"
                inspection.append({"pose":[float(eye[0]),float(eye[2]),float(view.pose.yaw)],"label":label})
            tests = compare(renderer, (original,background), (primary,background), (), (),
                            {"inspect":inspection}, args.output)
            world = args.output/"cow-world.npz"
            save_layers(world, primary, background)
    write_record(args.output/"cow-report.json", {
        "memory":meter.report(), "base_sha256":checksum(args.base), "world_sha256":checksum(world),
        "input_sha256":checksum(args.input), "method_sha256":checksum(Path(__file__)),
        "gaussians_before":len(original)+len(background), "gaussians_after":len(primary)+len(background),
        "removed":len(removed), "details":audit, "reconstruction":appearances, "heldout":tests,
    })


if __name__ == "__main__":
    main()

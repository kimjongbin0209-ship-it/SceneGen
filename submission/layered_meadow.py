"""Inpaint the pasture's coat and grass as separately calibrated RGB-D layers."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from complete_multiview import (
    compare, expand, guard_patch, largest, metrics, nearest, observe, paths, screen_subject, seed_mask, shrink, video,
)
from cow_repair import View, acquisition_camera, cow_prompt, guide_color, identify, paired_shell, torso_projection
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import Cloud, initialize, pixels_at, solve_depth_fit
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers
from village_route import reflect_boundary, save_layers


@dataclass(frozen=True)
class Ground:
    origin_xz: np.ndarray
    coefficients: np.ndarray
    anchors: object
    centers: np.ndarray

    def height(self, xz):
        return (xz - self.origin_xz) @ self.coefficients[1:] + self.coefficients[0]

    def project(self, camera):
        eye = optical_center(camera)
        rays = camera.rays()
        direction = rays[..., 1] - rays[..., (0, 2)] @ self.coefficients[1:]
        z = np.divide(float(self.height(eye[[0, 2]]) - eye[1]), direction,
                      out=np.zeros_like(direction), where=direction < -.012)
        world = eye + rays*z[..., None]
        near = np.zeros(z.shape, bool)
        for center in self.centers:
            scale = (world[..., (0, 2)] - center) / [5.4, 3.95]
            near |= np.sum(scale**2, axis=-1) < 1.
        return z.astype("f4"), world, near & (z > .25)


def grass_model(primary, cows, camera):
    uv, z = camera.project(primary.means)
    xy, inside = pixels_at(uv, camera)
    x, y = xy.T
    union = np.logical_or.reduce([expand(cow.anchor_mask, 12) for cow in cows])
    centers = np.array([cow.center[[0, 2]] for cow in cows])
    local = np.zeros(len(primary), bool)
    for center in centers:
        offset = (primary.means[:, (0, 2)] - center) / [5.75, 4.1]
        local |= (offset**2).sum(axis=1) < 1.
    height = primary.means[:, 1]
    grass = (inside & ~union[y, x] & (primary.sources == 0) & local
             & (np.abs(height - np.median([cow.ground for cow in cows])) < .50) & (z > .15))
    points = primary.means[grass]
    if len(points) < 300:
        raise ValueError("Too few source grass splats to register the ground.")
    origin = centers.mean(axis=0)
    design = np.column_stack((np.ones(len(points)), points[:, (0,2)] - origin))
    target = points[:, 1]
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    for _ in range(8):
        residual = target - design@coefficients
        w = np.sqrt(np.minimum(1., .075 / np.maximum(np.abs(residual), 1e-5)))
        coefficients = np.linalg.lstsq(design * w[:,None], target*w, rcond=None)[0]
    kept = np.abs(target-design@coefficients) <= .17
    if kept.sum() < 300:
        raise ValueError("Grass samples do not support a common ground surface.")
    model = Ground(origin, coefficients, primary.take(np.flatnonzero(grass)[kept]), centers)
    return model, {
        "origin_xz_m":origin.tolist(), "height_and_slopes":coefficients.tolist(),
        "fit_splats":int(grass.sum()), "inliers":int(kept.sum()),
        "median_residual_m":float(np.median(np.abs(target[kept]-design[kept]@coefficients))),
    }


def isolate(primary, cows, ground, anchor, config):
    """Cut elevated, uncorroborated splats near the animals and preserve the trained front."""
    uv, z = anchor.project(primary.means)
    xy, inside = pixels_at(uv, anchor)
    x, y = xy.T
    height = primary.means[:,1] - ground.height(primary.means[:,(0,2)])
    protected_seam = primary.sources == config["seam_source"]
    source_anchor = primary.sources == 0
    risky = np.zeros(len(primary), bool)
    confirmed = np.zeros(len(primary), bool)
    terrain_conflict = np.zeros(len(primary), bool)
    for cow in cows:
        shape = cow.scaled(primary.means)
        window = ((shape[:,0]/2.4)**2 + (shape[:,2]/3.4)**2) <= 1.
        vicinity = window & (height > .20) & (height < 3.7)
        core = shrink(cow.anchor_mask, 4)
        core_evidence = inside & core[y,x] & source_anchor
        # If an anchor splat is still in plausible body range, keep that RGB
        # evidence, including the measured parts of the head and legs.
        supported_body = (np.abs(shape[:,0]) <= 1.67) & (np.abs(shape[:,2]) <= 1.83)
        confirmed |= core_evidence & supported_body & (z > .15)
        around_silhouette = inside & expand(cow.anchor_mask, 23)[y,x]
        old_body_fills = (primary.sources >= 1600) & (primary.sources < 1880)
        terrain_conflict |= vicinity & ~core_evidence & around_silhouette
        risky |= (vicinity & (around_silhouette | ~source_anchor)) | (old_body_fills & window)
    take = (risky | terrain_conflict) & ~confirmed & ~protected_seam
    return primary.take(~take), primary.take(take), {
        "removed":int(take.sum()), "removed_original":int((take & source_anchor).sum()),
        "protected_seam":int(protected_seam.sum()), "kept_measured_body":int(confirmed.sum()),
    }


def filled_grass(ground, world, mask):
    tree = cKDTree(ground.anchors.means[:,(0,2)])
    distance, ids = tree.query(world[mask][:,(0,2)], k=6, workers=4)
    w = 1./np.maximum(distance,.045)**2
    color = np.sum(ground.anchors.rgb[ids]*(w/w.sum(axis=1,keepdims=True))[...,None], axis=1)
    return np.rint(color*255).clip(0,255).astype("u1")


def side_camera(row, size):
    return camera_at(*row["pose"], size=size)


def register(raw, known_depth, valid, *, regional=False):
    """Estimate the depth gauge from disjoint support and holdout rays."""
    y, x = np.indices(raw.shape)
    tile = ((x//13 + 2*(y//13)) % 5) == 0
    good = valid & np.isfinite(raw) & (raw > .15) & (known_depth > .15)
    training = good & ~tile & (x % 2 == 0) & (y % 2 == 0)
    if training.sum() < 60:
        return None, {"status":"held", "train_px":int(training.sum()), "heldout_px":int((good & tile).sum())}
    a, b = raw[training].astype("f8"), known_depth[training].astype("f8")
    ratio = float(np.median(b/a))
    scale, shift = solve_depth_fit(a, b, np.ones_like(a), ratio, scale_only=regional)
    audit = good & tile
    if (scale <= 0 or not np.isfinite(scale + shift)
            or np.median(np.abs((scale*a+shift)/b - 1.)) > np.median(np.abs(ratio*a/b - 1.)) + .01):
        scale, shift = ratio, 0.
    depth = (scale*raw + shift).astype("f4")
    residual = np.abs(depth[audit]/known_depth[audit] - 1.)
    return depth, {
        "status":"aligned", "scale":float(scale), "shift_m":float(shift), "train_px":int(training.sum()),
        "heldout_px":int(audit.sum()), "heldout_median_absrel":float(np.median(residual)) if len(residual) else None,
    }


def grass_view(renderer, current, ground, cow_priors, config, row, painter, estimator, source, output):
    camera = side_camera(row, tuple(config["grass_px"]))
    old, _ = observe(renderer, *current, camera)
    prior_z, world, region = ground.project(camera)
    error = np.abs(old.depth - prior_z)
    good = old.supported & (error <= np.maximum(.25, .038 * prior_z))
    blocked = np.zeros(good.shape, bool)
    for cow in cow_priors:
        body = torso_projection(cow, camera)
        blocked |= expand((body > .15) & (body < prior_z-.24), 3)
    # The pasture paint does not inherit color from old cow fragments. Rays
    # through future cow positions can still carry ground behind the body.
    trusted = good & ~blocked
    needed = region & (~good | blocked)
    if needed.sum() < 80:
        return None, row | {"status":"covered", "mask_px":int(needed.sum())}
    edit = needed | (expand(needed, 3) & region & ~trusted)
    guide = old.rgb.copy()
    guide[edit] = filled_grass(ground, world, edit)
    rgb = sample(painter, config["ground_settings"], row["seed"],
                 repair=(guide, edit), strength=config["ground_settings"]["strength"])
    raw, _ = estimator.estimate(rgb)
    trusted &= region & ~edit
    calibrated, audit = register(raw, old.depth, trusted)
    if calibrated is None or audit.get("heldout_median_absrel") is None or audit["heldout_median_absrel"] > .24:
        # A rear shot may lie outside the observed pasture. Use the ground
        # already fit from measured grass instead of accepting image-depth drift.
        z = prior_z
        audit["reference"]="fitted ground only"
    else:
        displacement = calibrated - prior_z
        limit = .095 / np.maximum(.08, np.abs(camera.rays()[...,1]))
        z = prior_z + .24 * np.clip(displacement, -limit, limit)
        audit["reference"]="observed grass and fitted ground"
    valid = needed & np.isfinite(z) & (z>.25) & (z < 38.)
    Image.fromarray(rgb).save(output/f"grass-{row['id']}.jpg", quality=89)
    return View(camera,rgb,z,valid,source), row | {
        "status":"inpainted", "mask_px":int(edit.sum()), "candidate_px":int(valid.sum()), "depth":audit,
    }


def add_grass(views, primary, ground, cameras):
    fresh = primary.take(slice(0,0))
    counts = []
    for view in views:
        if view is None or not view.valid.any():
            counts.append(0)
            continue
        layer = initialize(view.camera, view.rgb, np.where(view.valid,view.depth,np.nan),
                           2,view.source,max_depth_m=100)
        layer.opacity[:] = .95
        # The fitted ground is shared by all grass views. Deduplicate in
        # world X/Z to avoid coincident near-planar layers and color flicker.
        if len(fresh):
            duplicate = cKDTree(fresh.means[:,(0,2)]).query(layer.means[:,(0,2)],
                                                           distance_upper_bound=.037,workers=4)[0]
            layer = layer.take(~np.isfinite(duplicate))
        layer = guard_patch(layer,cameras,primary.take(slice(0,0)),True)
        height = layer.means[:,1] - ground.height(layer.means[:,(0,2)])
        layer = layer.take(np.abs(height) < .12)
        fresh = fresh.append(layer)
        counts.append(len(layer))
    return fresh, counts


def ground_grid(samples, old, ground, references, spacing):
    """Resample calibrated grass on a metric surface shared by all cameras."""
    if not len(samples):
        return samples
    horizontal = samples.means[:, (0, 2)]
    low = np.floor(horizontal.min(axis=0)/spacing).astype(int)
    high = np.ceil(horizontal.max(axis=0)/spacing).astype(int)
    a, b = np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1))
    horizontal_grid = np.column_stack((a.ravel(),b.ravel())) * spacing
    distance, indices = cKDTree(horizontal).query(horizontal_grid,k=min(len(samples),8),workers=4)
    if distance.ndim == 1:
        distance, indices = distance[:,None], indices[:,None]
    valid = distance[:,0] <= .135
    # Preserve substrate already supported at the same ground height.
    true_ground = np.abs(old.means[:,1] - ground.height(old.means[:,(0,2)])) <= .08
    if true_ground.any():
        existing = cKDTree(old.means[true_ground][:,(0,2)]).query(
            horizontal_grid,distance_upper_bound=.047,workers=4,
        )[0]
        valid &= ~np.isfinite(existing)
    xz, distance, indices = horizontal_grid[valid], distance[valid], indices[valid]
    w = 1. / np.maximum(distance,.036)**2
    w /= w.sum(axis=1,keepdims=True)
    color = (samples.rgb[indices]*w[...,None]).sum(axis=1)
    # Near the measured terrain, match its local color so that the generated
    # grass reaches the measured edge without a strip of a different tone.
    support, donor = cKDTree(ground.anchors.means[:,(0,2)]).query(xz,workers=4)
    blend = .63*np.clip(1-support/.24,0,1.)
    color = color*(1-blend[:,None]) + ground.anchors.rgb[donor]*blend[:,None]
    error = samples.means[:,1]-ground.height(horizontal)
    y = ground.height(xz) + np.clip((w*error[indices]).sum(axis=1),-.032,.032)
    dx = np.array([1,ground.coefficients[1],0])
    dz = np.array([0,ground.coefficients[2],1])
    normal = np.cross(dz,dx)
    normal /= np.linalg.norm(normal)
    # World tangents, rather than the screen pixel lattice, define footprints.
    covariance = (spacing*.80)**2*(np.outer(dx,dx)+np.outer(dz,dz)) + (spacing*.17)**2*np.outer(normal,normal)
    count = len(xz)
    surface = Cloud(np.column_stack((xz[:,0],y,xz[:,1])).astype("f4"),
                    np.broadcast_to(normal,(count,3)).astype("f4"),
                    np.broadcast_to(covariance,(count,3,3)).astype("f4"),
                    color.astype("f4"), np.full(count,.96,"f4"),np.full(count,1940,"u2"))
    return guard_patch(surface,references,old.take(slice(0,0)),True)


def crop_camera(camera, body, size):
    y, x = np.nonzero(body)
    if len(x) < 15:
        return None
    width = min(camera.width, max(280, int(np.ceil(2.2 * np.ptp(x))), int(3.4*np.ptp(y))))
    height = min(camera.height, int(round(width * size[1] / size[0])))
    x0 = int(np.clip((x.min()+x.max()-width)//2,0,camera.width-width))
    y0 = int(np.clip((y.min()+y.max()-height)//2 + .08*height,0,camera.height-height))
    intrinsic = camera.intrinsic.copy()
    intrinsic[:2,2] -= [x0,y0]
    return replace(camera, intrinsic=intrinsic, width=width, height=height).resized(*size)


def coat_view(renderer, current, grass_world, cow, config, row, painter, estimator, source, output):
    size = tuple(config["coat_px"])
    near_camera = side_camera(row,size) if "pose" in row else acquisition_camera(cow,row,size)
    silhouette = torso_projection(cow,near_camera) > .15
    camera = crop_camera(near_camera,silhouette,size)
    if camera is None:
        return None,row | {"status":"out of view"}
    proxy = torso_projection(cow,camera)
    body = proxy > .15
    old, _ = observe(renderer,*current,camera)
    terrain, _ = observe(renderer,*grass_world,camera)
    cow_alpha, cow_depth = screen_subject(renderer,cow.measured,camera)
    # Existing front splats should only remain visible when they lie on
    # the camera-facing side of the proposed body.
    observed = (cow_alpha >= .78) & ((proxy <= .15) | (cow_depth < proxy+.18))
    color = guide_color(cow,camera,proxy)
    coat_error = np.abs(old.rgb.astype("f4")-color).mean(axis=2)
    observed |= body & old.supported & (np.abs(old.depth-proxy) < .30) & (coat_error < 44.)
    missing = body & ~observed
    if missing.sum() < 120:
        return None,row | {"status":"already supported", "mask_px":int(missing.sum())}
    edit = expand(missing,10) & ~shrink(observed,3)
    guide = old.rgb.copy()
    guide[edit] = terrain.rgb[edit]
    guide[missing] = color[missing]
    settings = cow_prompt(cow,row if "offset_m" in row else row | {"offset_m":[0,0]},size)
    settings["repair_prompt"] += " A natural continuous hind leg meets the hoof near the ground. Keep the visible cow shape and pose."
    # Keep both text encoders under the Stable Diffusion token limit.
    if len(painter.tokenizer(settings["repair_prompt"]).input_ids) > painter.tokenizer.model_max_length:
        settings["repair_prompt"] = (f"Photograph of the same {cow.name} grazing cow. "
                                    "Complete the existing rump and flank, tail root and realistic legs, "
                                    "match the neighboring coat texture and afternoon backlight.")
    rgb = sample(painter,settings,row["seed"],repair=(guide,edit),strength=.77)
    raw, _ = estimator.estimate(rgb)
    core = shrink(body,10) & np.isfinite(raw) & (raw > .15)
    anchor_check = observed & body & ~edit
    fitted, audit = register(raw,cow_depth,anchor_check,regional=True)
    if fitted is None or audit.get("heldout_median_absrel") is None or audit["heldout_median_absrel"] > .17:
        fitted, audit = register(raw,proxy,core,regional=True)
        audit["reference"]="fitted torso only"
    else:
        audit["reference"]="measured coat and fitted torso"
    if fitted is None:
        return None,row | {"status":"held for insufficient coat depth", "depth":audit}
    expected = body & np.isfinite(fitted)
    offset = float(np.median((fitted-proxy)[core & expected]))
    depth = proxy + .55 * np.clip(fitted-proxy-offset, -.66,.66)
    # Keep the repaired coat where image and reference select a connected
    # torso. Background pixels of the diffusion output are never lifted here.
    allowed = body & (missing | observed)
    coat = largest(seed_mask(rgb,allowed,shrink(body,13)) & body)
    valid = missing & coat & (depth > .16) & np.isfinite(depth)
    # Blend in the generated coat gradually near the visible body and limit
    # color excursions that create a pasted oval in strongly oblique renders.
    interior = np.minimum(nearest(~valid)[0]/8.,1.)
    generated_weight = .25 + .48*interior
    rgb[valid] = np.rint(rgb[valid]*generated_weight[valid,None]
                         + color[valid]*(1-generated_weight[valid,None])).astype("u1")
    Image.fromarray(rgb).save(output/f"coat-{cow.name}-{row['id']}.jpg",quality=89)
    return View(camera,rgb,depth,valid,source),row | {
        "status":"inpainted", "mask_px":int(edit.sum()), "candidate_px":int(valid.sum()), "depth":audit,
        "prompts":settings,
    }


def add_coat(views, primary, cow, ground, reference):
    fresh = primary.take(slice(0,0))
    counts = []
    valid = [view for view in views if view is not None and view.valid.any()]
    anchor = reference[0][0]
    for view in views:
        if view is None or not view.valid.any():
            counts.append(0)
            continue
        proposed = initialize(view.camera, view.rgb, np.where(view.valid,view.depth,np.nan),
                              1,view.source,max_depth_m=80)
        proposed.opacity[:] = .94
        layer = paired_shell(proposed,view,valid)
        uv, _ = anchor.project(layer.means)
        xy, known = pixels_at(uv,anchor)
        x, y = xy.T
        aperture = expand(cow.anchor_mask,6)
        height = layer.means[:,1] - ground.height(layer.means[:,(0,2)])
        keep = (~known | aperture[y,x]) & (height > .19)
        layer = guard_patch(layer.take(keep),reference,primary.take(slice(0,0)),False)
        if len(fresh) and len(layer):
            duplicate = cKDTree(fresh.means).query(layer.means,distance_upper_bound=.027,workers=4)[0]
            layer = layer.take(~np.isfinite(duplicate))
        fresh = fresh.append(layer)
        counts.append(len(layer))
    return fresh,counts


def layer_contact(renderer, states, config, path):
    rows = [row for row in config["inspection"] if row["label"] not in ("Original center","Rear center")]
    panel = (320,180)
    canvas = Image.new("RGB",(113+len(rows)*(panel[0]+4),38+len(states)*(panel[1]+4)), "#24312b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for column, row in enumerate(rows):
        x = 113+column*(panel[0]+4)
        camera = side_camera(row,(640,360))
        draw.text((x+7,8),row["label"],fill="white",font=font)
        for i,(label,state) in enumerate(states.items()):
            y = 38+i*(panel[1]+4)
            if column == 0:
                draw.text((5,y+8),label,fill="white",font=font)
            view,_ = observe(renderer,*state,camera)
            canvas.paste(Image.fromarray(view.rgb).resize(panel,Image.Resampling.LANCZOS),(x,y))
    canvas.save(path)


def rgba_rays_stats(renderer, baseline, current, ground, config):
    records = []
    for row in config["inspection"]:
        camera = side_camera(row, (640,360))
        before, _ = observe(renderer, *baseline, camera)
        after, _ = observe(renderer, *current, camera)
        z, _, patch = ground.project(camera)
        local = patch & (z > 0)
        score = row | metrics(before, after)
        score["ground_roi_pixels"] = int(local.sum())
        for label, frame in (("before", before), ("after", after)):
            score[f"ground_roi_low_{label}"] = float((frame.alpha[local] < .35).mean()) if local.any() else None
        records.append(score)
    return records


def main():
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("input","base","anchor-image","output"):
        parser.add_argument("--"+option, type=Path, required=True)
    for option in ("sdxl","depth","route","world"):
        parser.add_argument("--"+option, type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not args.preview and any(getattr(args,name) is None for name in ("sdxl","depth","route","world")):
        parser.error("A full run requires --sdxl, --depth, --route and --world.")
    torch.set_num_threads(4)
    config = json.loads(args.input.read_text())
    initial_hash = checksum(args.base)
    if initial_hash != config["base_sha256"]:
        parser.error("The input must be the archived 0.30 m meadow seam world.")
    args.output.mkdir(parents=True)
    original, background = layers(args.base)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    print(f"CUDA server GPU: {torch.cuda.get_device_name(0)}",flush=True)
    anchor = camera_at(0,0,0,size=(768,432))
    with meter:
        with meter.measure("separate_measured_surfaces"):
            _, _, cows, _ = identify(original, renderer, args.anchor_image, config)
            ground, fit = grass_model(original, cows, anchor)
            primary, removed, info = isolate(original, cows, ground, anchor, config)
            print("Prepared separate layers.", fit, info, flush=True)
        if args.preview:
            checks = compare(renderer, (original,background), (primary,background), (), (),
                             {"inspect":config["inspection"]}, args.output)
            write_record(args.output/"preview.json", {"ground":fit, "cut":info,"views":checks})
            return
        with meter.measure("paint_grass_and_register_to_ground"):
            pipeline = load_pipeline(args.sdxl,"cuda")
            painter = StableDiffusionXLInpaintPipeline(**pipeline.components,add_watermarker=False)
            estimator = MetricDepth("Outdoor","cuda",args.depth,size="Small")
            cleaned = (primary,background)
            protected, _ = observe(renderer,*cleaned,anchor)
            references = [(anchor,protected)]
            views, fields = [], []
            for i,row in enumerate(config["grass_views"]):
                row = row | {"seed":config["grass_seed"] + i}
                print("Grass",row["id"],flush=True)
                patch, record = grass_view(renderer,cleaned,ground,cows,config,row,painter,estimator,
                                           1920+i,args.output)
                views.append(patch)
                fields.append(record)
            grass_candidates, gains = add_grass(views,primary,ground,references)
            for record, n in zip(fields,gains,strict=True):
                record["added"]=n
                print("Grass",record["id"],n,"accepted",flush=True)
            grass = ground_grid(grass_candidates,primary,ground,references,config["grass_spacing_m"])
            print("Metric ground samples:",len(grass),flush=True)
            after_grass = (primary.append(grass),background)
        with meter.measure("paint_coat_and_register_to_cow"):
            uv, _ = anchor.project(primary.means)
            xy, inside = pixels_at(uv,anchor)
            x, y = xy.T
            mask = np.logical_or.reduce([cow.anchor_mask for cow in cows])
            body = inside & mask[y,x] & (primary.means[:,1] > ground.height(primary.means[:,(0,2)]) + .13)
            grass_world = (primary.take(~body).append(grass), background)
            coat = primary.take(slice(0,0))
            coats = []
            for i,cow in enumerate(cows):
                views, detail = [], []
                for j,row in enumerate(config["coat_views"]):
                    row = row | {"seed":config["coat_seed"] + 30*i + j}
                    print("Coat",cow.name,row["id"],flush=True)
                    patch, record = coat_view(renderer,after_grass,grass_world,cow,config,row,
                                              painter,estimator,1950+i*16+j,args.output)
                    views.append(patch)
                    detail.append(record)
                fresh, gains = add_coat(views,primary,cow,ground,references)
                for record, n in zip(detail,gains,strict=True):
                    record["added"]=n
                    print("Coat",cow.name,record["id"],n,"accepted",flush=True)
                coat = coat.append(fresh)
                coats.append({"name":cow.name, "added":len(fresh), "acquisition":detail})
            del painter,pipeline,estimator
            torch.cuda.empty_cache()
        with meter.measure("fixed_views_and_tour"):
            baseline = (original,background)
            final = (after_grass[0].append(coat),background)
            retained = final[0].take(final[0].sources == config["seam_source"])
            existing = original.take(original.sources == config["seam_source"])
            if len(retained) != len(existing) or not all(np.array_equal(a,b) for a,b in
                    zip(vars(retained).values(),vars(existing).values(),strict=True)):
                raise RuntimeError("The submitted narrow seam splats changed.")
            output = args.output
            checks = compare(renderer,baseline,final,(),(),{"inspect":config["inspection"]},output)
            layer_contact(renderer,{"Before":baseline,"Grass pass":after_grass,"Both passes":final},config,
                          output/"layers.jpg")
            grass_checks = rgba_rays_stats(renderer,baseline,after_grass,ground,config)
            local_checks = rgba_rays_stats(renderer,baseline,final,ground,config)
            save_layers(args.world,*final)
            path, fps = paths(args.route)
            frames = video(renderer,baseline,final,path,fps,tuple(config["frame_px"]),output/"tour.mp4")
    write_record(output/"layered.json", {
        "device":"cuda","memory":meter.report(),"method_sha256":checksum(Path(__file__)),
        "base_sha256":initial_hash,"world_sha256":checksum(args.world),"config_sha256":checksum(args.input),
        "route_sha256":checksum(args.route),"seam_half_width_m":config["seam_half_width_m"],
        "seam_unchanged_splats":len(existing),"cut":info,"ground_fit":fit,"ground_acquisition":fields,
        "ground_observations":len(grass_candidates),"ground_added":len(grass),
        "ground_spacing_m":config["grass_spacing_m"],"coat_added":len(coat),"coat_acquisition":coats,
        "frames":frames,"heldout":checks,"grass_only_local":grass_checks,"final_local":local_checks,
        "before_count":len(original)+len(background),"world_count":sum(map(len,final)),
    })


if __name__ == "__main__":
    main()

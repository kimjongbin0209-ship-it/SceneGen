"""Repair a pasture seam by reprojecting background before masked inpainting."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import (
    anchor_subjects, expand, guard_patch, metrics, observe, paths, screen_subject, shrink,
)
from meadow_panorama import panorama_camera, smoothstep
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import interior, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.keyframe_mask import optical_center
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.meadow_world import surface
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, nearest, outline, ray_depth
from village_route import reflect_boundary, save_layers


def background_frame(renderer, terrain, subjects, camera):
    """Get single-layer RGB and Z, excluding the original visible foreground."""
    observation, _ = observe(renderer, terrain, terrain.take(slice(0, 0)), camera)
    foreground = np.zeros(observation.depth.shape, bool)
    for subject in subjects:
        alpha, z = screen_subject(renderer, subject, camera)
        visible = (alpha > .11) & ((z <= observation.depth + .2) | ~observation.supported)
        foreground |= expand(visible, 11)
    return observation, foreground


def terrain_colors(rgb):
    hue = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hue[..., 0] >= 17) & (hue[..., 0] <= 81) & (hue[..., 1] >= 35)


def seam_region(renderer, anchor, old, foreground, camera, config):
    canonical, _ = observe(renderer, anchor, anchor.take(slice(0, 0)), camera)
    core, edge = outline(canonical)
    reliable = old.supported & ~foreground
    inner_dist, inner = nearest(reliable & core)
    outer_dist, outer = nearest(reliable & ~core)
    z_in = old.depth.ravel()[inner]
    z_out = old.depth.ravel()[outer]
    sides = np.abs(np.arange(camera.width) - camera.intrinsic[0, 2])
    eligible = expand(terrain_colors(old.rgb), 7)
    y = np.arange(camera.height)[:, None] / camera.height
    edge &= ((inner_dist <= 10) & (outer_dist <= 17) & eligible & ~foreground
             & (y >= config["vertical_range"][0]) & (y <= config["vertical_range"][1])
             & (sides[None, :] >= config["side_start_fraction"] * camera.width))
    if not edge.any():
        raise ValueError("No connected grass/hillside seam was visible in the padded view.")
    dist, lookup = nearest(edge)
    frac = inner_dist / np.maximum(inner_dist + outer_dist, 1.)
    blended = 1. / ((1.-frac)/np.maximum(z_in, .15) + frac/np.maximum(z_out, .15))
    z_edge = blended.ravel()[lookup]
    radius = np.clip(camera.focal * config["epsilon_m"] / np.maximum(z_edge, .15), 4.0, 29.0)
    # Do not bridge genuine foreground/background depth jumps.
    connect = np.abs(z_in-z_out) <= np.maximum(1.2, .23*np.minimum(z_in, z_out))
    # Prefer the rendered surface depth when its local boundary is smooth.
    stable = reliable & interior(old.depth)
    expected = np.where(stable, old.depth, blended).astype("f4")
    mask = ((dist <= radius) & connect & eligible & ~foreground
            & (expected >= config["depth_range_m"][0]) & (expected <= config["depth_range_m"][1]))
    return mask, expected, stable, edge


def warp_background(source, foreground, donor, target):
    """Lift clean background pixels and z-buffer them into the target view."""
    good = source.supported & interior(source.depth) & ~foreground & terrain_colors(source.rgb)
    world = optical_center(donor) + donor.rays()[good] * source.depth[good, None]
    projected, z = target.project(world)
    xy, inside = pixels_at(projected, target)
    x, y = xy.T
    valid = inside & (z > .15)
    flat = y[valid] * target.width + x[valid]
    points = np.flatnonzero(valid)
    # Sort by target pixel and then by distance in the recipient camera.
    ordered = np.lexsort((z[points], flat))
    keys, first = np.unique(flat[ordered], return_index=True)
    chosen = points[ordered[first]]
    shape = (target.height, target.width)
    depth = np.zeros(shape, "f4")
    rgb = np.zeros((*shape, 3), "u1")
    confidence = np.zeros(shape, "f4")
    depth.ravel()[keys] = z[chosen]
    rgb.reshape(-1, 3)[keys] = source.rgb[good][chosen]
    confidence.ravel()[keys] = np.maximum(.2, source.alpha[good][chosen])
    return rgb, depth, confidence


def blend_background(renderer, terrain, subjects, target, old, expected, stable, roi, route, config):
    colors, depths, weights = [], [], []
    counts = []
    for index in config["donor_frames"]:
        camera = camera_at(*route[index][1:], size=tuple(config["donor_size_px"]))
        source, foreground = background_frame(renderer, terrain, subjects, camera)
        rgb, depth, confidence = warp_background(source, foreground, camera, target)
        within = np.abs(depth-expected) <= np.maximum(.31, .046*expected)
        valid = (depth > .15) & within
        # Small pixel splat gaps can borrow a nearby hit with the same depth.
        if valid.any():
            distance, lookup = nearest(valid)
            fill = (distance <= 1.5) & ~valid
            nearest_z = depth.ravel()[lookup]
            fill &= np.abs(nearest_z-expected) <= np.maximum(.29, .045*expected)
            depth[fill] = nearest_z[fill]
            rgb[fill] = rgb.reshape(-1,3)[lookup[fill]]
            confidence[fill] = .6*confidence.ravel()[lookup[fill]]
            valid |= fill
        # Exposure is estimated only on clean projected overlap outside the
        # repair band, rather than from different grass or foregound pixels.
        overlap = valid & stable & ~roi & expand(roi, 30)
        offset = (np.median((old.rgb.astype("f4")-rgb)[overlap],axis=0).clip(-9,9)
                  if overlap.sum() >= 64 else np.zeros(3,"f4"))
        color = np.clip(rgb.astype("f4") + offset, 0, 255)
        counts.append({"frame":index, "pose":route[index][1:], "overlap_px":int(overlap.sum()),
                       "verified_roi_px":int((roi & valid).sum()),"rgb_offset":offset.tolist()})
        colors.append(color)
        depths.append(depth)
        weights.append(np.where(valid, confidence, 0.))
    if len(weights) != 2:
        raise ValueError("Use exactly one left and one right donor for this comparison.")
    both = (weights[0]>0) & (weights[1]>0)
    conflict = both & ((np.abs(depths[0]-depths[1]) > np.maximum(.27, .036*expected))
                      | (np.abs(colors[0]-colors[1]).mean(axis=2) > 42))
    for i in range(2):
        worse = np.abs(depths[i]-expected) > np.abs(depths[1-i]-expected)
        weights[i][conflict & worse] = 0.
    w = weights[0]+weights[1]
    rgb = np.sum(np.stack(colors)*np.stack(weights)[...,None],axis=0)/np.maximum(w[...,None],1e-6)
    d = (depths[0]*weights[0]+depths[1]*weights[1])/np.maximum(w,1e-6)
    locked = (w>0.) & roi
    stats = {"donors":counts, "two_donor_roi_px":int((roi & both & ~conflict).sum()),
             "conflicting_roi_px":int((roi & conflict).sum()),
             "reprojected_px":int(locked.sum())}
    return np.rint(rgb).clip(0,255).astype("u1"), d.astype("f4"), locked, stats


def inpaint_remaining(old, stable, expected, roi, locked, rgb, depth, config, painter, estimator):
    guide = old.rgb.copy()
    guide[locked] = rgb[locked]
    registered = np.where(locked,depth,old.depth)
    keep = roi & ~locked & stable & (np.abs(old.depth-expected) <= np.maximum(.25,.040*expected))
    residual = roi & ~locked & ~keep
    evidence = {"stable_target_px":int(keep.sum()), "residual_px":int(residual.sum()),
                "inpaint_mask_px":0, "accepted_inpaint_px":0}
    if not residual.any():
        return guide, registered, residual, residual.copy(), evidence
    supported = (stable & ~residual) | locked
    filled, distance = reflect_boundary(guide, supported, residual)
    spec = config["inpaint"]
    proposal = sample(painter, spec, spec["seed"], repair=(filled,residual), strength=spec["strength"])
    if not np.array_equal(proposal[~residual], guide[~residual]):
        raise RuntimeError("The inpainter modified known or reprojected pixels.")
    raw, _ = estimator.estimate(proposal)
    alpha = np.where(supported,1.,0.).astype("f4")
    reference = replace(old, depth=registered, alpha=alpha, supported=supported)
    evidence["inpaint_mask_px"] = int(residual.sum())
    try:
        aligned, audit = ray_depth(raw, reference, nearest(residual)[0], max_global_error=.36)
    except ValueError as error:
        evidence["depth_rejection"] = str(error)
        return guide, registered, residual, np.zeros(residual.shape,bool), evidence
    evidence["depth_alignment"] = audit
    error = np.abs(aligned-expected)
    valid = residual & np.isfinite(aligned) & (error <= np.maximum(.43,.09*expected))
    if audit["heldout_median_absrel"]["ray"] > .095:
        valid[:] = False
    feather = np.clip(distance/5.,0,1.)
    mixed = np.rint(proposal*(.45+.55*feather[...,None]) + filled*(.55-.55*feather[...,None])).astype("u1")
    guide[valid] = mixed[valid]
    registered[valid] = aligned[valid]
    evidence["accepted_inpaint_px"] = int(valid.sum())
    return guide, registered, residual, valid, evidence


def apply_patch(original, camera, old, target_rgb, depth, locked, filled, references):
    primary, backing = original
    uv, z = camera.project(primary.means)
    xy, inside = pixels_at(uv,camera)
    x, y = xy.T
    updated = locked | filled
    alpha = smoothstep(nearest(~updated)[0]/5.)
    old_z = old.depth[y,x]
    compatible = np.abs(z-old_z) <= np.maximum(.24,.027*old_z)
    safe = inside & (z>.15) & updated[y,x] & compatible & (primary.sources < 80)
    # Share the reprojected appearance across views by updating each matched
    # 3D Gaussian only once. The installed surface does not inherit a depth
    # discontinuity just because two neighboring colors differ.
    delta = (target_rgb.astype("f4")-old.rgb)/255.
    rgb = primary.rgb.copy()
    rgb[safe] = np.clip(rgb[safe] + .92*alpha[y[safe],x[safe],None]*delta[y[safe],x[safe]],0.,1.)
    changed = replace(primary,rgb=rgb)
    # Add geometry only on genuinely unsupported target rays. A thin patch
    # may underlay missing support, but it must not cover established views.
    holes = updated & ~old.supported & (depth > .15)
    patch = surface(camera,target_rgb,depth,holes,2010)
    if len(patch):
        patch = guard_patch(patch,references,primary.take(slice(0,0)),True)
    return (changed.append(patch),backing), {
        "recolored_splats":int((np.abs(rgb-primary.rgb).max(axis=1)>.001).sum()),
        "added_splats":len(patch),
        "uncovered_reprojected_px":int((holes & locked).sum()),
        "uncovered_inpainted_px":int((holes & filled).sum()),
    }


def audit_view(old, new, core, edge):
    left_distance, left = nearest(old.supported & core)
    right_distance, right = nearest(old.supported & ~core)
    valid = edge & (left_distance <= 5) & (right_distance <= 10)
    p,q = left[valid],right[valid]
    loss = {}
    for name, frame in (("before",old),("after",new)):
        covered = frame.supported.ravel()
        a,b = p[covered[p] & covered[q]], q[covered[p] & covered[q]]
        rgb = frame.rgb.reshape(-1,3).astype("f4")
        z = frame.depth.ravel()
        loss[name] = {
            "pairs":len(a),
            "rgb_jump":float(np.abs(rgb[a]-rgb[b]).mean()) if len(a) else None,
            "depth_jump":float(np.median(np.abs(z[a]-z[b])/np.maximum(z[a],.15))) if len(a) else None,
        }
    return metrics(old,new) | {"seam":loss}


def export_comparison(renderer,before,after,anchor,route,fps,config,output):
    width,height = config["frame_px"]
    command = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
               "-video_size",f"{width}x{height}","-framerate",str(fps),"-i","-","-c:v","libx264",
               "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(output/"tour.mp4")]
    ids = config["comparison_frames"]
    wide, high = 320, 180
    sheet = Image.new("RGB",(87+len(ids)*(wide+4),38+2*(high+4)),"#24312b")
    text = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    frames = []
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        try:
            for idx, row in enumerate(route):
                camera = camera_at(*row[1:],size=(width,height))
                old,_ = observe(renderer,*before,camera)
                new,_ = observe(renderer,*after,camera)
                encoder.stdin.write(new.rgb.tobytes())
                record = {"frame":idx,**metrics(old,new)}
                if idx in ids:
                    i = ids.index(idx)
                    label = config["comparison_labels"][i]
                    base,_ = observe(renderer,anchor,anchor.take(slice(0,0)),camera)
                    core, edge = outline(base)
                    x = 87 + i*(wide+4)
                    y = np.arange(height)[:,None]/height
                    range_y = config["vertical_range"]
                    sides = np.abs(np.arange(width)-camera.intrinsic[0,2]) >= .18*width
                    edge &= sides[None,:] & (y>=range_y[0]) & (y<=range_y[1]) & expand(terrain_colors(old.rgb),6)
                    record = record | {"label":label,"pose":row[1:]} | audit_view(old,new,core,edge)
                    text.text((x+7,8),label,"white",font=font)
                    for j, frame in enumerate((old,new)):
                        img = Image.fromarray(frame.rgb).resize((wide,high),Image.Resampling.LANCZOS)
                        sheet.paste(img,(x,38+j*(high+4)))
                        if i==0:
                            text.text((7,46+j*(high+4)),("Before","After")[j],"white",font=font)
                frames.append(record)
                if idx % 24 == 0:
                    print(f"Rendered {idx}/{len(route)-1}",flush=True)
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the matched pasture tour.")
    sheet.save(output/"comparison.png")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input","subjects","base","route","anchor-image","sdxl","depth","output","world"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    subject_config = json.loads(args.subjects.read_text())
    if checksum(args.base) != config["base_sha256"]:
        parser.error("The input must be the archived paired-view pasture.")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    original = layers(args.base)
    route,fps = paths(args.route)
    renderer = Renderer(160)
    budget = MemoryBudget(BUDGET_BYTES)
    print(f"CUDA GPU: {torch.cuda.get_device_name(0)}",flush=True)
    primary = original[0]
    anchor = primary.take(primary.sources < 20)
    terrain = primary.take(primary.sources < 80)
    target = panorama_camera(route[config["panorama_frame"]][1:],config)
    with budget:
        with budget.measure("background_reprojection"):
            _, subjects, _, _ = anchor_subjects(primary,renderer,subject_config,args.anchor_image,args.output)
            old, fg = background_frame(renderer,terrain,subjects,target)
            roi, expected, stable, _ = seam_region(renderer,anchor,old,fg,target,config)
            rgb, z, locked, reprojection = blend_background(renderer,terrain,subjects,target,old,expected,stable,roi,
                                                           route,config)
            print("Seam pixels:",int(roi.sum()),"retained reprojections:",int(locked.sum()),flush=True)
        with budget.measure("inpaint_uncovered_background"):
            if not roi.any():
                raise ValueError("There are no editable terrain rays in the join.")
            model = load_pipeline(args.sdxl,"cuda")
            painter = StableDiffusionXLInpaintPipeline(**model.components,add_watermarker=False)
            estimator = MetricDepth("Outdoor","cuda",args.depth,size="Small")
            texture, depth, residual, accepted, paint = inpaint_remaining(old,stable,expected,roi,locked,rgb,z,
                                                                          config,painter,estimator)
            if (locked & residual).any():
                raise RuntimeError("A reprojected background pixel reached the inpainting mask.")
            del painter,model,estimator
            torch.cuda.empty_cache()
            print("Inpainting record:",paint,flush=True)
        with budget.measure("aligned_terrain_export"):
            protected = []
            for idx in config["donor_frames"] + [config["comparison_frames"][0]]:
                cam = camera_at(*route[idx][1:],size=(640,360))
                view,_ = observe(renderer,*original,cam)
                protected.append((cam,view))
            final, repair = apply_patch(original,target,old,texture,depth,locked,accepted,protected)
            print("World update:",repair,flush=True)
            save_layers(args.world,*final)
            frames = export_comparison(renderer,original,final,anchor,route,fps,config,args.output)
    for name, data in (("input-background",old.rgb),("restored-background",texture),
                       ("terrain-band",roi.astype("u1")*255),("reprojected",locked.astype("u1")*255),
                       ("inpaint-mask",residual.astype("u1")*255)):
        Image.fromarray(data).save(args.output/f"{name}.png")
    write_record(args.output/"report.json", {
        "base_sha256":checksum(args.base),"world_sha256":checksum(args.world),"route_sha256":checksum(args.route),
        "method_sha256":checksum(Path(__file__)),"input_sha256":checksum(args.input),
        "subject_input_sha256":checksum(args.subjects),"device":"cuda","memory":budget.report(),
        "frame_px":config["frame_px"],"fps":fps,"roi_px":int(roi.sum()),"reprojection":reprojection,"inpaint":paint,
        "repair":repair,"gaussians_before":sum(map(len,original)),"gaussians_after":sum(map(len,final)),
        "frames":frames,
    })


if __name__ == "__main__":
    main()

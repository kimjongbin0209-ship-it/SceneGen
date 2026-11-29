"""Generate overlapping pasture views, align their point clouds, and rebuild the join."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from diffusers import StableDiffusionXLInpaintPipeline

from complete_multiview import anchor_subjects, expand, guard_patch, nearest, observe, paths, screen_subject
from meadow_panorama import panorama_camera, smoothstep
from meadow_reproject import export_comparison, terrain_colors
from reconstruction.cuda import MemoryBudget, Renderer
from reconstruction.geometry import initialize, interior, pixels_at
from reconstruction.harbor_pose_sampling import BUDGET_BYTES, checksum, write_record
from reconstruction.lucid_da2 import MetricDepth
from reconstruction.lucid_world import align as lucid_align, preview_depth
from reconstruction.meadow_world import surface
from reconstruction.town_geometry import camera_at
from village import load_pipeline, sample
from village_refine import layers, outline
from village_route import reflect_boundary, save_layers


def foreground_mask(renderer, subjects, camera, observation, padding):
    mask = np.zeros(observation.depth.shape, bool)
    for part in subjects:
        alpha, depth = screen_subject(renderer, part, camera)
        front = (alpha > .09) & ((depth < observation.depth + .3) | ~observation.supported)
        mask |= expand(front, padding)
    return mask


def alignment(raw, camera, view, visible):
    """Use the existing LucidDreamer Eq. 2 implementation and report held-out rays."""
    eligible = visible & interior(np.where(visible, view.depth, 0)) & interior(raw)
    y, x = np.indices(raw.shape)
    checker = ((x // 17 + 2*(y // 17)) % 5) == 0
    train = eligible & ~checker
    audit = eligible & checker
    if int(train.sum()) < 128 or int(audit.sum()) < 30:
        raise ValueError("Too few held-overlap rays for LucidDreamer alignment.")
    aligned, scaled, record = lucid_align(raw, camera, view, train)
    error = np.abs(aligned[audit]/view.depth[audit]-1.)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite held-out alignment error.")
    record.update(heldout_pixels=int(audit.sum()),
                  heldout_raw_median=float(np.median(np.abs(raw[audit]/view.depth[audit]-1.))),
                  heldout_scale_median=float(np.median(np.abs(scaled[audit]/view.depth[audit]-1.))),
                  heldout_aligned_median=float(np.median(error)))
    return aligned, record


def acquisition_masks(view, foreground, settings):
    known = view.supported
    radius, lookup = nearest(known)
    edge_rgb = view.rgb.reshape(-1,3)[lookup]
    edge_depth = view.depth.ravel()[lookup]
    y = np.arange(known.shape[0])[:,None]/known.shape[0]
    lo, hi = settings["vertical_range"]
    vicinity = (radius <= settings["extend_px"]) & (y >= lo) & (y <= hi)
    novel = (~known & vicinity & ~foreground & terrain_colors(edge_rgb)
             & (edge_depth >= 6.) & (edge_depth < 100.))
    # SDXL sees the retained projection, and also generates a collar of
    # already visible terrain on the same footprint as the previous view.
    overlap = known & expand(novel, settings["overlap_px"]) & ~foreground
    return novel, overlap, edge_depth


def acquire(renderer, memory, subjects, row, settings, painter, estimator, protected, source, output):
    camera = panorama_camera(row["pose"], settings)
    old,_ = observe(renderer,memory,memory.take(slice(0,0)),camera)
    foreground = foreground_mask(renderer, subjects, camera, old, 14)
    novel, overlap, predict_depth = acquisition_masks(old,foreground,settings)
    edit = novel | overlap
    fraction = float(old.supported.mean())
    record = row | {"visible_overlap_fraction":fraction, "new_mask_px":int(novel.sum()),
                    "regenerated_overlap_px":int(overlap.sum())}
    if fraction < settings["minimum_overlap"] or novel.sum() < 100 or overlap.sum() < 100:
        return memory.take(slice(0,0)), None, record | {"status":"held", "added":0}
    fixed = old.supported & ~edit
    guide,_ = reflect_boundary(old.rgb,fixed,novel)
    photo = sample(painter,settings,row["seed"],repair=(guide,edit),strength=settings["strength"])
    if not np.array_equal(photo[fixed],old.rgb[fixed]):
        raise RuntimeError("SDXL changed the retained RGB from the previous view.")
    raw,_ = estimator.estimate(photo)
    fitted,audit = alignment(raw,camera,old,fixed)
    if audit["heldout_aligned_median"] > settings["maximum_alignment_error"]:
        return memory.take(slice(0,0)),None,record | {"status":"held by depth","alignment":audit,"added":0}
    approach = smoothstep(np.clip(nearest(old.supported)[0]/18.,0.,1.))
    good_depth = np.isfinite(fitted) & (np.abs(fitted-predict_depth)<=np.maximum(.54,.22*predict_depth))
    # Start from the attached surface and retain depth variation farther
    # away. Only the newly uncovered part becomes additional geometry.
    depth = (predict_depth + approach * (fitted - predict_depth)).astype("f4")
    usable = novel & terrain_colors(photo) & good_depth
    cloud = surface(camera,photo,depth,usable,source)
    cloud = guard_patch(cloud,protected,memory.take(slice(0,0)),True) if len(cloud) else cloud
    for label, array in (("guide",guide),("sdxl",photo),("overlap",overlap.astype("u1")*255),
                         ("depth",preview_depth(depth))):
        Image.fromarray(array).save(output/f"{row['id']}-{label}.jpg",quality=91)
    return cloud,camera,record | {"status":"aligned","alignment":audit,
                                 "used_depth_px":int(usable.sum()),"added":len(cloud)}


def transfer_extensions(original, generated, renderer):
    """Replace earlier auxiliary surface samples only where a new view covers the same surface."""
    primary, backing = original
    keep = np.ones(len(primary),bool)
    for layer, camera in generated:
        if not len(layer):
            continue
        support,_ = observe(renderer,layer,layer.take(slice(0,0)),camera)
        uv, z = camera.project(primary.means)
        xy, inside = pixels_at(uv,camera)
        x,y = xy.T
        d = support.depth[y,x]
        same = np.abs(d-z) <= np.maximum(.12,.019*d)
        usable = (inside & (z>.15) & same & (support.alpha[y,x]>.91)
                  & (primary.sources>=20) & (primary.sources<80))
        keep &= ~usable
    world = primary.take(keep)
    for layer,_ in generated:
        world = world.append(layer)
    return (world,backing),int((~keep).sum())


def constrain_extensions(renderer, original, anchor, subjects, generated, camera, cfg, route):
    """Commit new view geometry only where it continues the same nearby terrain."""
    settings = cfg["transfer"]
    old, band, _, _, _ = seam_context(renderer,original,anchor,subjects,camera,cfg["seam"])
    near_seam = expand(band,settings["collar_px"])
    references = []
    for idx in range(0,len(route),24):
        cam = camera_at(*route[idx][1:],size=(480,270))
        view,_ = observe(renderer,*original,cam)
        references.append((cam,replace(view,supported=view.supported & (view.alpha>=.94))))
    accepted = []
    for layer, source in generated:
        uv,z = camera.project(layer.means)
        xy,inside = pixels_at(uv,camera)
        x,y = xy.T
        expected = old.depth[y,x]
        near_surface = np.abs(z-expected)<=np.maximum(.18,settings["max_absrel"]*expected)
        supported = old.supported[y,x]
        keep = inside & (z > .15) & near_seam[y,x] & (~supported | near_surface)
        indices = np.flatnonzero(keep)
        selected = layer.take(indices)
        blend = np.where(supported[indices],settings["generated_color_weight"],1.)
        context = old.rgb[y[indices],x[indices]] / 255.
        color = context*(1.-blend[:,None]) + blend[:,None]*selected.rgb
        selected = replace(selected,rgb=color.astype("f4"))
        if len(selected):
            selected = guard_patch(selected,references,selected.take(slice(0,0)),True)
        accepted.append((selected,source))
    return accepted


def seam_context(renderer, merged, anchor, subjects, camera, cfg):
    primary, _ = merged
    view,_ = observe(renderer,primary,primary.take(slice(0,0)),camera)
    reference,_ = observe(renderer,anchor,anchor.take(slice(0,0)),camera)
    foreground = foreground_mask(renderer,subjects,camera,view,14)
    core, edge = outline(reference)
    strong = view.supported & ~foreground
    near, near_idx = nearest(strong & core)
    far, far_idx = nearest(strong & ~core)
    z0,z1 = view.depth.ravel()[near_idx],view.depth.ravel()[far_idx]
    z = np.maximum(.15,np.minimum(z0,z1))
    radius = (camera.focal*cfg["epsilon_m"]/z).clip(5.,26.)
    x = np.abs(np.arange(camera.width)-camera.intrinsic[0,2])
    edge &= (near<=10) & (far<=14) & (x[None,:]>=cfg["side_start_fraction"]*camera.width)
    if not edge.any():
        raise ValueError("The shared anchor seam did not have valid observations on both sides.")
    edge_distance,_ = nearest(edge)
    lo,hi = cfg["vertical_range"]
    v = np.arange(camera.height)[:,None]/camera.height
    band = ((edge_distance<=radius) & ~foreground & expand(terrain_colors(view.rgb),7)
            & (v>=lo) & (v<=hi) & (np.abs(z0-z1)<=np.maximum(1.,.20*z)))
    known_inside = strong & core & ~band
    known_outside = strong & ~core & ~band
    if not known_inside.any() or not known_outside.any() or band.sum()<100:
        raise ValueError("The seam did not retain two stable color and depth banks.")
    d0,i0 = nearest(known_inside)
    d1,i1 = nearest(known_outside)
    blend = smoothstep(d0/np.maximum(d0+d1,1.))
    a,b = view.depth.ravel()[i0],view.depth.ravel()[i1]
    bridge = (1./((1-blend)/np.maximum(a,.15)+blend/np.maximum(b,.15))).astype("f4")
    continuous = np.abs(a-b)<=np.maximum(.84,.19*np.minimum(a,b))
    near_colors = view.rgb.reshape(-1,3)[i0]
    far_colors = view.rgb.reshape(-1,3)[i1]
    guide = view.rgb.copy()
    guide[band] = np.rint(near_colors[band]*(1-blend[band,None])
                         + far_colors[band]*blend[band,None]).astype("u1")
    return view,band,bridge,continuous,guide


def trim_layer(cloud,camera,band,depth):
    uv,z = camera.project(cloud.means)
    xy,inside = pixels_at(uv,camera)
    x,y = xy.T
    remove = inside & (z>.15) & band[y,x] & (np.abs(depth[y,x]-z)<=np.maximum(.24,.035*depth[y,x]))
    return cloud.take(~remove),cloud.take(remove)


def rebuild_seam(renderer, merged, anchor, subjects, camera, cfg, painter, estimator, output):
    old, band, bridge, consistent, seed_guide = seam_context(renderer,merged,anchor,subjects,camera,cfg)
    edit = band & consistent
    # Cut old centres in the actual edited surface band before synthesizing
    # its replacement. The observed depth banks remain available for fitting.
    primary, cut_primary = trim_layer(merged[0],camera,edit,old.depth)
    if cfg.get("preserve_covered_background"):
        background = merged[1]
        cut_background = background.take(slice(0,0))
    else:
        background, cut_background = trim_layer(merged[1],camera,edit,old.depth)
    cut,_ = observe(renderer,primary,background,camera)
    guide = old.rgb.copy()
    guide[edit] = seed_guide[edit]
    sample_rgb = sample(painter,cfg,cfg["seed"],repair=(guide,edit),strength=cfg["strength"])
    raw,_ = estimator.estimate(sample_rgb)
    aligned,audit = alignment(raw,camera,old,old.supported & ~edit)
    if audit["heldout_aligned_median"] > cfg["maximum_alignment_error"]:
        raise ValueError("The cut-and-repaint depth proposal failed held-out alignment.")
    taper = smoothstep(np.clip(nearest(~edit)[0]/8.,0.,1.))
    depth = bridge + .57*taper*np.clip(aligned-bridge,-.09*bridge,.09*bridge)
    if cfg.get("preserve_covered_background"):
        compatible = old.supported & (np.abs(old.depth-bridge)<=np.maximum(.45,.065*bridge))
        pull = .61*(1.-.35*taper)
        depth = np.where(compatible,depth*(1.-pull)+old.depth*pull,depth)
    valid = edit & np.isfinite(depth) & (depth > .15) & (depth < 130)
    rgb_weight = taper*cfg.get("generated_color_weight",1.)
    color_delta = (sample_rgb.astype("f4")-old.rgb)*rgb_weight[...,None]
    limit = cfg.get("maximum_color_delta",255)
    rgb = np.rint(old.rgb + np.clip(color_delta,-limit,limit)).clip(0,255).astype("u1")
    new = initialize(camera,rgb,np.where(valid,depth,np.nan),1,2300,max_depth_m=160)
    new.opacity[:] = .94
    repaired = (primary.append(new),background)
    for label,array in (("cut",cut.rgb),("seam-mask",edit.astype("u1")*255),
                        ("seam-sdxl",sample_rgb),("seam-depth",preview_depth(depth))):
        Image.fromarray(array).save(output/f"{label}.jpg",quality=92)
    return repaired,(cut_primary,cut_background),{
        "mask_px":int(edit.sum()), "removed_primary":len(cut_primary),
        "removed_background":len(cut_background),"added":len(new),"alignment":audit,
    }


def preserve_support(renderer, before, after, removed, route):
    """Recover removed centres whose other views lack any replacement coverage."""
    restore = [np.zeros(len(layer),bool) for layer in removed]
    for idx in range(0,len(route),12):
        camera = camera_at(*route[idx][1:],size=(640,360))
        old,_ = observe(renderer,*before,camera)
        new,_ = observe(renderer,*after,camera)
        lost_depth = (new.depth > old.depth + np.maximum(.28,.047*old.depth))
        lost_foreground = terrain_colors(old.rgb) & ~terrain_colors(new.rgb) & (new.alpha < .94)
        needs = (old.alpha>=.90) & ((new.alpha<.84) | lost_depth | lost_foreground)
        if not needs.any():
            continue
        for i,layer in enumerate(removed):
            uv,z = camera.project(layer.means)
            xy,inside = pixels_at(uv,camera)
            x,y = xy.T
            depth = old.depth[y,x]
            near = np.abs(depth-z)<=np.maximum(.16,.032*depth)
            restore[i] |= inside & needs[y,x] & near
    return tuple(layer.append(cut.take(mask)) for layer,cut,mask in zip(after,removed,restore,strict=True)),[
        int(mask.sum()) for mask in restore
    ]


def acquisition_figure(specs, output):
    labels = [("guide","Projected context"),("overlap","Overlap repainted"),
              ("sdxl","SDXL view"),("depth","Aligned depth")]
    panels = [row for row in specs if (output/f"{row['id']}-sdxl.jpg").exists()]
    if not panels:
        return
    canvas = Image.new("RGB",(118+len(labels)*260,32+len(panels)*145),"#24312b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for j,(label,heading) in enumerate(labels):
        draw.text((118+260*j,8),heading,"white",font=font)
        for i,row in enumerate(panels):
            y = 32+145*i
            if j==0:
                draw.text((5,y+8),row["label"],"white",font=font)
            with Image.open(output/f"{row['id']}-{label}.jpg") as image:
                canvas.paste(image.resize((256,141),Image.Resampling.LANCZOS),(118+j*260,y))
    canvas.save(output/"generation.jpg",quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input","subjects","base","route","anchor-image","sdxl","depth","output","world"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    cfg = json.loads(args.input.read_text())
    subject_cfg = json.loads(args.subjects.read_text())
    if checksum(args.base)!=cfg["base_sha256"]:
        parser.error("Use the archived meadow-reproject world when comparing the new acquisition.")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    original = layers(args.base)
    route,fps = paths(args.route)
    renderer = Renderer(160)
    meter = MemoryBudget(BUDGET_BYTES)
    print(f"CUDA GPU: {torch.cuda.get_device_name(0)}",flush=True)
    with meter:
        with meter.measure("overlapping_sdxl_views_and_lucid_alignment"):
            _, subjects, _, _ = anchor_subjects(original[0],renderer,subject_cfg,args.anchor_image,args.output)
            anchor = original[0].take(original[0].sources<20)
            memory = anchor
            protected = []
            for pose in subject_cfg["protect"]:
                camera = camera_at(*pose,size=(640,360))
                ref,_ = observe(renderer,anchor,anchor.take(slice(0,0)),camera)
                protected.append((camera,ref))
            model = load_pipeline(args.sdxl,"cuda")
            painter = StableDiffusionXLInpaintPipeline(**model.components,add_watermarker=False)
            estimator = MetricDepth("Outdoor","cuda",args.depth,size="Small")
            generated, acquisitions = [], []
            for i,row in enumerate(cfg["acquisition"]):
                layer,camera,record = acquire(renderer,memory,subjects,row,cfg["views"],painter,estimator,
                                              protected,2180+i,args.output)
                memory = memory.append(layer)
                acquisitions.append(record)
                if camera is not None and len(layer):
                    generated.append((layer,camera))
                print(row["id"],record,flush=True)
            if not generated:
                raise ValueError("The generated neighbors did not pass the geometry checks.")
            new_view_geometry = sum(len(layer) for layer,_ in generated)
            settings = cfg["seam"]
            camera = panorama_camera(route[settings["frame"]][1:],settings)
            if "transfer" in cfg:
                generated = constrain_extensions(renderer,original,anchor,subjects,generated,camera,cfg,route)
            transferred = sum(len(layer) for layer,_ in generated)
            print(f"Accepted {transferred}/{new_view_geometry} new-view splats in the shared scene.",flush=True)
            stages, n_replaced = transfer_extensions(original,generated,renderer)
        with meter.measure("remove_and_repaint_shared_seam"):
            final, removed, seam = rebuild_seam(renderer, stages, anchor, subjects, camera,settings,painter,
                                                 estimator,args.output)
            if "transfer" in cfg:
                final, restored = preserve_support(renderer,stages,final,removed,route)
                seam["restored_for_cross_view_coverage"] = restored
            print("Seam",seam,flush=True)
            del painter,model,estimator
            torch.cuda.empty_cache()
        with meter.measure("same_route_comparison"):
            save_layers(args.world,*final)
            frames = export_comparison(renderer,original,final,anchor,route,fps,cfg,args.output)
    acquisition_figure(acquisitions,args.output)
    write_record(args.output/"report.json",{
        "device":"cuda","memory":meter.report(),"method_sha256":checksum(Path(__file__)),
        "base_sha256":checksum(args.base),"world_sha256":checksum(args.world),"route_sha256":checksum(args.route),
        "input_sha256":checksum(args.input),"subject_input_sha256":checksum(args.subjects),
        "acquisition":acquisitions,"replaced_older_auxiliary":n_replaced,"seam":seam,"frames":frames,
        "initial_geometry":len(anchor),"new_view_geometry":new_view_geometry,"transferred_new_view_geometry":transferred,
        "gaussians_before":sum(map(len,original)),"gaussians_after":sum(map(len,final)),
    })


if __name__=="__main__":
    main()

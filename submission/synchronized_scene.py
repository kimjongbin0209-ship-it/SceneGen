"""Generate a shared panorama with synchronized SDXL crops and lift it once to 3D."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import EulerDiscreteScheduler

from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.geometry import camera_at, camera_path, panorama_camera, surface
from reconstruction.masks import nearest, outline, reflect_boundary, smoothstep
from reconstruction.rendering import depth_colors, observe, sheet, video
from reconstruction.scene_io import checksum, layers, save_layers, write_record
from reconstruction.sdxl import load_pipeline, sample
from reconstruction.seams import side_strips, strip_pairs
from reconstruction.viewer import export_viewer


METHODS = {
    "overlap_sampling": "https://github.com/omerbt/MultiDiffusion/blob/master/panorama.py",
    "clean_prediction_synchronization": "https://github.com/KAIST-Visual-AI-Group/SyncTweedies",
}


def cylinder_warp(anchor_shape, width, height, focal):
    """Where each cylinder-canvas pixel samples the pinhole anchor (same focal, same centre).

    Returns the sampling maps, the pixels the anchor covers, and cos(azimuth), which turns
    the anchor's z-depth into the cylinder's horizontal distance (r = z / cos).
    """
    h, w = anchor_shape
    theta = (np.arange(width)-(width-1)/2)/focal
    row = (np.arange(height)-(height-1)/2)/focal
    ahead = abs(theta) < np.radians(80)
    cos = np.cos(np.where(ahead, theta, 0.))
    map_x = np.broadcast_to(np.where(ahead, focal*np.tan(np.where(ahead, theta, 0.)), -1e4)+(w-1)/2, (height, width))
    map_y = focal*row[:, None]/cos[None, :]+(h-1)/2
    source = (map_x >= 0) & (map_x <= w-1) & (map_y >= 0) & (map_y <= h-1)
    return map_x.astype("f4"), map_y.astype("f4"), source, cos


def panorama_input(anchor, width, height, rim, focal=None):
    """Guide, protected pixels and distance inside the anchor; the last value places it.

    Without `focal` the anchor is pasted unwarped at the centre of a pinhole canvas and
    placed by (top, left). With `focal` the canvas is a cylinder and the anchor is
    resampled onto it; the placement is then the `cylinder_warp` tuple.
    """
    h, w = anchor.shape[:2]
    if focal is None:
        left, top = (width-w)//2, (height-h)//2
        frame = np.zeros((height, width, 3), "u1")
        frame[top:top+h, left:left+w] = anchor
        source = np.zeros(frame.shape[:2], bool)
        source[top:top+h, left:left+w] = True
        placement = (top, left)
    else:
        placement = cylinder_warp((h, w), width, height, focal)
        map_x, map_y, source, _ = placement
        frame = cv2.remap(anchor, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        frame[~source] = 0
    inside, _ = nearest(~source)
    guide, outside = reflect_boundary(frame, source, ~source)
    softened = cv2.GaussianBlur(guide, (0,0), 13.).astype("f4")
    mix = .65 * smoothstep(outside/75.)
    guide = np.rint(guide + mix[...,None]*(softened-guide)).astype("u1")
    exact = inside >= rim
    return guide, exact, inside, placement


def window_weights(size, overlap, device):
    if not 0 < overlap < size:
        raise ValueError("The panorama must have two genuinely overlapping crops.")
    phase = (torch.arange(overlap, device=device, dtype=torch.float32)+1)/(overlap+1)
    rising = .5 - .5*torch.cos(torch.pi*phase)
    edge_a = torch.ones(size, device=device, dtype=torch.float32)
    edge_b = torch.ones_like(edge_a)
    edge_a[-overlap:] = 1.-rising
    edge_b[:overlap] = rising
    return edge_a[None, None, None, :], edge_b[None, None, None, :]


def axis_windows(length, tile, count, device):
    """Crop starts and 1-D cosine weights for `count` evenly spaced crops along one latent axis.

    Neighbouring crops share a cosine cross-fade over their overlap, so the weights of the
    (at most two) crops covering any position sum to one. Two crops reproduce window_weights.
    """
    if count == 1:
        if tile != length:
            raise ValueError("A single crop must span the whole axis.")
        return [0], [torch.ones(tile, device=device, dtype=torch.float32)]
    if tile > length:
        raise ValueError("A crop is larger than the canvas.")
    starts = [round(k*(length-tile)/(count-1)) for k in range(count)]
    weights = [torch.ones(tile, device=device, dtype=torch.float32) for _ in starts]
    for k in range(count-1):
        overlap = starts[k]+tile-starts[k+1]
        if k+2 < count and starts[k+2] < starts[k]+tile:
            raise ValueError("Three crops may not overlap at one position.")
        right, left = window_weights(tile, overlap, device)
        weights[k] = weights[k]*right.flatten()
        weights[k+1] = weights[k+1]*left.flatten()
    return starts, weights


def tile_grid(settings, latent_shape, scale, device):
    """Return (row slice, column slice, top px, left px, weight) for every crop of the canvas."""
    height, width = latent_shape[-2:]
    tile = settings["tile_px"]
    tile_w, tile_h = (tile, height*scale) if isinstance(tile, int) else tile
    count_x, count_y = settings.get("tiles", (2, 1))
    tw, th = tile_w//scale, tile_h//scale
    xs, wx = axis_windows(width, tw, count_x, device)
    ys, wy = axis_windows(height, th, count_y, device)
    grid = []
    for y0, row_weight in zip(ys, wy):
        for x0, column_weight in zip(xs, wx):
            weight = row_weight[None, None, :, None]*column_weight[None, None, None, :]
            if count_y == 1:
                weight = column_weight[None, None, None, :]
            grid.append((slice(y0, y0+th), slice(x0, x0+tw), y0*scale, x0*scale, weight))
    return grid, (tile_w, tile_h)


def overlap_disagreement(grid, estimates):
    """Mean absolute difference of clean predictions over every overlapping crop pair."""
    values = []
    for a in range(len(grid)):
        for b in range(a+1, len(grid)):
            ra, ca = grid[a][:2]
            rb, cb = grid[b][:2]
            top, bottom = max(ra.start, rb.start), min(ra.stop, rb.stop)
            left, right = max(ca.start, cb.start), min(ca.stop, cb.stop)
            if top >= bottom or left >= right:
                continue
            pa = estimates[a][..., top-ra.start:bottom-ra.start, left-ca.start:right-ca.start]
            pb = estimates[b][..., top-rb.start:bottom-rb.start, left-cb.start:right-cb.start]
            values.append((pa-pb).abs().mean())
    return torch.stack(values).mean()


def push_far(depth, setting, cap=140.):
    """Shift disparity so far content moves back while the near 5th percentile keeps its depth.

    Monocular metric depth compresses distant scenery into a few tens of metres, so a
    forward-moving camera magnifies the whole view like a zoom. Subtracting a constant
    from disparity (the shift that affine-invariant depth leaves free) restores parallax.
    A number `alpha` moves the 99.5th percentile back by 1/(1 - alpha); a mapping
    {"median_ratio": R} picks the shift that puts the median R times farther than the
    5th percentile, for vistas whose midground the depth model places too close.
    Everything is then rescaled so the near ground stays where it was, and capped below
    the renderer's far plane.
    """
    near, far = np.percentile(depth, 5), np.percentile(depth, 99.5)
    if isinstance(setting, dict):
        ratio = setting["median_ratio"]
        shift = (ratio/np.percentile(depth, 50) - 1./near)/(ratio - 1.)
        floor = 1e-4
    else:
        shift = setting/far
        floor = .25*(1-setting)/far
    shifted = lambda z: 1./np.maximum(1./z-shift, floor)
    return np.minimum(shifted(depth)*near/shifted(np.float64(near)), cap).astype("f4")


def start_steps(settings, exact, outside, scale, device):
    """Per-latent first denoising step (soft strength, as in Differential Diffusion).

    Pixels of the editable rim and the near guide start at the configured strength.
    With `far_strength`, the strength ramps up with the distance outside the anchor over
    `far_ramp_px`, so far guide pixels (long reflections, flat blurs) start from noise.
    """
    steps = settings["steps"]
    strength = np.full(exact.shape, settings["strength"], "f4")
    if "far_strength" in settings:
        low, high = settings["far_ramp_px"]
        ramp = smoothstep((outside-low)/(high-low))
        strength += (settings["far_strength"]-settings["strength"])*ramp.astype("f4")
    strength = torch.from_numpy(strength).to(device)[None, None]
    strength = torch.nn.functional.max_pool2d(strength, scale, scale)
    begin = steps-torch.clamp(torch.round(steps*strength), min=1)
    return begin.to(torch.int64)


@torch.inference_mode()
def outpaint(pipe, scene, settings, guide, exact, outside=None):
    h, w = guide.shape[:2]
    device = torch.device("cuda")
    pipe.vae.enable_tiling()
    pipe.vae.to(torch.float32)
    image = torch.from_numpy(guide).to(device=device, dtype=torch.float32).permute(2,0,1)[None]/127.5-1.
    clean = pipe.vae.encode(image).latent_dist.mode()*pipe.vae.config.scaling_factor
    scale = pipe.vae_scale_factor
    grid, (tile_w, tile_h) = tile_grid(settings, clean.shape, scale, device)
    edit = torch.from_numpy((~exact).astype("f4")).to(device)[None,None]
    edit = torch.nn.functional.max_pool2d(edit, scale, scale) > 0
    noise = torch.randn(clean.shape, generator=torch.Generator("cpu").manual_seed(settings["seed"]),
                        dtype=torch.float32).to(device)
    p, n, pooled, pooled_n = pipe.encode_prompt(
        prompt=scene["outpaint_prompt"], prompt_2=scene["outpaint_prompt_2"],
        negative_prompt=scene["negative_prompt"], negative_prompt_2=scene["negative_prompt_2"],
        device=device, do_classifier_free_guidance=True,
    )
    embedding = torch.cat([n,p])
    text = torch.cat([pooled_n,pooled])
    conditions = [torch.tensor([[h,w,top,left,tile_h,tile_w]],device=device,dtype=embedding.dtype).repeat(2,1)
                  for _, _, top, left, _ in grid]
    scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    scheduler.set_timesteps(settings["steps"], device=device)
    first = start_steps(settings, exact, outside, scale, device)
    begin = int(first[edit].min())
    scheduler.set_begin_index(begin)
    timesteps = scheduler.timesteps[begin:]
    latent = clean + noise*scheduler.sigmas[begin].to(device)
    overlaps = []
    for i,t in enumerate(timesteps):
        sigma = scheduler.sigmas[begin+i].to(device)
        normalized = scheduler.scale_model_input(latent,t)
        estimates = []
        fusion = torch.zeros_like(latent)
        for k, (rows, crop, _, _, gain) in enumerate(grid):
            local = normalized[...,rows,crop]
            model_in = torch.cat([local,local]).to(pipe.unet.dtype)
            raw = pipe.unet(model_in, t, encoder_hidden_states=embedding,
                            added_cond_kwargs={"text_embeds":text,"time_ids":conditions[k]},
                            return_dict=False)[0].float()
            no, yes = raw.chunk(2)
            epsilon = no+settings["guidance"]*(yes-no)
            predicted_clean = latent[...,rows,crop]-sigma*epsilon
            estimates.append(predicted_clean)
            fusion[...,rows,crop] += gain*predicted_clean
        disagreement = overlap_disagreement(grid, estimates)
        overlaps.append(float(disagreement))
        joint_epsilon = (latent-fusion)/sigma
        latent = scheduler.step(joint_epsilon,t,latent,return_dict=False)[0]
        reference = clean + noise*scheduler.sigmas[begin+i+1].to(device)
        latent = torch.where(edit & (first <= begin+i+1), latent, reference)
        if i % 6 == 0:
            print(f"Shared denoising step {i+1}/{len(timesteps)}", flush=True)
    pixels = pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
    image = pipe.image_processor.postprocess(pixels,output_type="pil")[0]
    return np.array(image), {"steps":len(timesteps), "first_overlap_x0_difference":overlaps[0],
                            "last_overlap_x0_difference":overlaps[-1],
                            "tile_overlap_px":(grid[0][1].stop-grid[1][1].start)*scale,
                            "tiles":[len({g[3] for g in grid}),len({g[2] for g in grid})],
                            "tile_px":[tile_w,tile_h]}


def cut_scores(renderer, before, new, route, size):
    if before is None:
        return []
    primary, background = before
    anchor = primary.take(primary.sources == 1)
    empty = anchor.take(slice(0,0))
    results = []
    for row in route:
        if row.get("id") not in ("left","right","back"):
            continue
        cam = camera_at(*row["pose"],size=size)
        v0,_ = observe(renderer,*before,cam)
        v1,_ = observe(renderer,*new,cam)
        anchor_view,_ = observe(renderer,anchor,empty,cam)
        primary_view,_ = observe(renderer,primary,empty,cam)
        strips = side_strips(outline(anchor_view)[0],outline(primary_view)[0],20)
        pair = strip_pairs(v0,strips)
        if pair is None or len(pair[0]) < 30:
            continue
        a,b = pair
        valid = v1.supported.ravel()[a] & v1.supported.ravel()[b]
        a,b = a[valid],b[valid]
        if len(a) < 30:
            continue
        report = {"id":row["id"],"pairs":len(a)}
        for label,view in (("before",v0),("after",v1)):
            rgb = view.rgb.reshape(-1,3).astype("f4")
            report[label] = float(abs(rgb[a]-rgb[b]).mean())
        results.append(report)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input","sdxl","depth","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--scene",required=True)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--canvas",type=Path,
                        help="JSON whose keys replace the synchronization settings (canvas size, tiles)")
    args = parser.parse_args()
    set_all = json.loads(args.input.read_text(encoding="utf-8"))
    scene = set_all["build"] | set_all["scenes"][args.scene] | {"id":args.scene}
    cfg = set_all["synchronization"]
    if args.canvas:
        cfg = cfg | json.loads(args.canvas.read_text(encoding="utf-8"))
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    renderer, meter = Renderer(160), MemoryBudget(BUDGET_BYTES)
    width,height = cfg["size_px"]
    image_size = tuple(scene["frame_px"])
    initial_camera = camera_at(0,0,0,size=tuple(scene["size_px"]))
    panoramic = panorama_camera((0,0,0), {"reference_size_px":scene["size_px"],"size_px":cfg["size_px"],
                                          "projection":cfg.get("projection","perspective")})
    cylinder = cfg.get("projection") == "cylinder"
    print(scene["title"], torch.cuda.get_device_name(0), flush=True)
    with meter:
        with meter.measure("synchronized_panorama"):
            pipe = load_pipeline(args.sdxl,"cuda")
            anchor = sample(pipe,scene,scene["seed"])
            guide,exact,distance,placement = panorama_input(anchor,width,height,cfg["context_rim_px"],
                                                            panoramic.intrinsic[0,0] if cylinder else None)
            outside = nearest(distance > 0)[0] if "far_strength" in cfg else None
            rgb, sync = outpaint(pipe,scene,cfg,guide,exact,outside)
            retain = smoothstep((distance-cfg["context_rim_px"]+18.)/23.)
            canvas = np.rint(retain[...,None]*guide+(1.-retain[...,None])*rgb).astype("u1")
            if not np.array_equal(canvas[distance>=cfg["context_rim_px"]+5],
                                  guide[distance>=cfg["context_rim_px"]+5]):
                raise ValueError("The protected anchor core changed.")
            del pipe
            torch.cuda.empty_cache()
        with meter.measure("single_rgbd_lift"):
            depth = MetricDepth("Outdoor","cuda",args.depth,size="Small")
            anchor_z,_ = depth.estimate(anchor)
            wide_z,_ = depth.estimate(canvas)
            info = depth.info
            del depth
            torch.cuda.empty_cache()
            if cylinder:
                map_x,map_y,source,cos = placement
                reference = cv2.remap(anchor_z.astype("f4"),map_x,map_y,cv2.INTER_NEAREST)/cos[None,:]
                cropped, keep = wide_z, exact & source
            else:
                top,left = placement
                h,w = anchor_z.shape
                reference, cropped = anchor_z, wide_z[top:top+h,left:left+w]
                keep = exact[top:top+h,left:left+w]
            usable = keep & (reference > .25) & np.isfinite(cropped) & (cropped > .25)
            gain = float(np.clip(np.median(reference[usable]/cropped[usable]),.55,1.85))
            aligned = (wide_z*gain).clip(.38,108.)
            if cfg.get("far_shift"):
                aligned = push_far(aligned,cfg["far_shift"])
            cloud = surface(panoramic,canvas,aligned,np.isfinite(aligned),31,**cfg.get("lift",{}))
            empty = cloud.take(slice(0,0))
            world = (cloud,empty)
            checkpoint = output/"world.npz"
            save_layers(checkpoint,*world)
            for name,pixels in (("anchor",anchor),("anchor-depth",depth_colors(anchor_z,1.4,105.)),
                                ("inpaint-guide",guide),("raw-synchronized",rgb),("panorama",canvas),
                                ("panorama-depth",depth_colors(aligned,1.4,105.))):
                Image.fromarray(pixels).save(output/(name+".png"))
        with meter.measure("matched_route"):
            old_world = layers(args.baseline) if args.baseline else None
            if old_world is None:
                anchor_cloud = surface(initial_camera,anchor,anchor_z,np.isfinite(anchor_z),1)
                old_for_video = (anchor_cloud,empty)
            else:
                old_for_video = old_world
            path = camera_path(scene["route"],scene["fps"])
            comparisons, selected_views = [], []
            for stop in scene["route"]:
                if "id" not in stop:
                    continue
                camera = camera_at(*stop["pose"],size=image_size)
                new,_ = observe(renderer,*world,camera)
                Image.fromarray(new.rgb).save(output/(stop["id"]+".jpg"),quality=95,subsampling=0)
                selected_views.append((stop["id"].title(),new.rgb))
                if old_world:
                    prior,_ = observe(renderer,*old_world,camera)
                    comparisons += [(stop["id"].title()+" | Independent",prior.rgb),
                                    (stop["id"].title()+" | Synchronized",new.rgb)]
            sheet(selected_views,output/"views.jpg",cell=(480,270),columns=3)
            if comparisons:
                sheet(comparisons,output/"compare.jpg",cell=(640,360),columns=2)
            final_raster,_ = observe(renderer,*world,camera_at(0,0,0,size=image_size))
            sheet([("SDXL anchor",anchor),("Anchor depth",depth_colors(anchor_z,1.4,105.)),
                   ("Shared SDXL guide",guide),("Synchronized panorama",canvas),
                   ("Panorama depth",depth_colors(aligned,1.4,105.)),("Final Gaussian render",final_raster.rgb)],
                  output/"workflow.jpg",cell=(460,260),columns=3)
            frames = video(renderer,old_for_video,world,path,scene["fps"],image_size,output/"tour.mp4")
            seam = cut_scores(renderer,old_world,world,scene["route"],image_size)
    export_viewer(scene,path,checkpoint,output)
    write_record(output/"report.json",{
        "scene":args.scene,"references":METHODS,"settings_sha256":checksum(args.input),
        "canvas_settings":cfg,
        "source_code_sha256":checksum(Path(__file__)),"anchor_sha256":checksum(output/"anchor.png"),
        "world_sha256":checksum(checkpoint),"baseline_sha256":checksum(args.baseline) if args.baseline else None,
        "synchronization":sync,"depth":info,"depth_scale":gain,"gaussians":len(cloud),
        "frames":frames,"seam_samples":seam,"route":path,"memory":meter.report(),
    })


if __name__ == "__main__":
    main()

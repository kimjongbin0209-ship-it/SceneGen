"""Generate, save and replay a map-constrained small-town Gaussian world."""

from argparse import ArgumentParser
from pathlib import Path
import gc
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, pose_record, save_rgb
from .completion_geometry import depth_tolerance
from .geometry import Cloud, fit_depth, interior, pixels_at
from .metrics import ALPHA, error_statistics
from .re10k import estimate_one
from .town_geometry import FAR, SIZE, SPACING, Town, camera_at


SDXL_SIZE = (1024, 576)
SKY_COLOR = (180, 204, 224)
MISSING_COLOR = (38, 41, 46)
RELIEF_M = 0.03
MAX_COMPLETIONS = 1
FIRST_STRENGTH = .84
LATER_STRENGTH = .80


def sky_image(camera, color):
    height, width = camera.height, camera.width
    gradient = np.linspace(-12, 16, height, dtype=np.float32)[:, None, None]
    rgb = np.asarray(color, dtype=np.float32)[None, None, :] + gradient
    return np.broadcast_to(rgb.clip(0,255),(height,width,3)).astype(np.uint8).copy()


def render_image(world, camera, plane, sky, renderer):
    background = sky_image(camera, sky)
    background[plane > 0] = MISSING_COLOR
    result, alpha, stats = renderer.rasterize(world, camera)
    blended = result[..., :3] + (1-alpha[..., None]) * (background.astype(np.float32)/255)
    return np.rint(255*blended.clip(0,1)).astype(np.uint8), result[..., 3], alpha, stats


class SurfaceGrid:
    def __init__(self, town):
        self.town = town
        self.points, self.plane = town.samples()
        self.means = self.points.copy()
        self.colors = np.zeros(self.points.shape, np.uint8)
        self.sources = np.zeros(len(self.points), dtype=np.uint16)
        self.sky = SKY_COLOR
        self.normals = town.normal_lookup()
        n = self.normals
        self.covariance = ((SPACING*0.66)**2 *
                           (np.eye(3, dtype=np.float32)[None]-0.96*n[:, :, None]*n[:, None, :]))

    def visible(self, camera, plane):
        uv, axial = camera.project(self.points)
        pixels, inside = pixels_at(uv,camera)
        x,y = pixels.T
        mask = inside & (axial > .03) & (axial < FAR) & (self.plane == plane[y,x])
        return np.flatnonzero(mask), pixels[mask]

    def cloud(self):
        keep = self.sources != 0
        plane = self.plane[keep]
        return Cloud(self.means[keep],self.normals[plane],self.covariance[plane],
                     self.colors[keep].astype(np.float32)/255,
                     np.full(keep.sum(),.92,np.float32),self.sources[keep])

    def condition(self,camera,renderer):
        depth, plane, guide = self.town.cast(camera, shade=True)
        if not self.sources.any():
            return depth,plane,guide,np.ones(depth.shape,bool),None
        colored, rendered, alpha, _ = render_image(self.cloud(),camera,plane,self.sky,renderer)
        same = (plane > 0) & (alpha >= .65) & (np.abs(rendered-depth) <= depth_tolerance(depth))
        # A thin boundary is editable so new textures can meet the old surface.
        keep = cv2.erode(same.astype(np.uint8),np.ones((5,5),np.uint8)) > 0
        edit = (plane > 0) & ~keep
        guide[plane==0] = sky_image(camera,self.sky)[plane==0]
        for index in np.unique(plane[edit]):
            old = self.colors[(self.sources != 0)&(self.plane==index)]
            if len(old):
                selected = edit & (plane==index)
                shift = np.median(old,axis=0)-np.median(guide[selected],axis=0)
                guide[selected] = np.rint(guide[selected]+.5*shift.clip(-48,48)).clip(0,255).astype(np.uint8)
        guide[keep] = colored[keep]
        return depth,plane,guide,edit,keep

    def add(self,indices,pixels,camera,rgb,raw,depth,plane,guide,synthesis,source_bit):
        first = not self.sources.any()
        mask = (depth > 0) & (depth < 22) & interior(depth)
        try:
            calibrated, fit = fit_depth(raw,depth,mask)
        except ValueError as error:
            calibrated = np.full(depth.shape,np.nan,np.float32)
            fit = {"reason":str(error)}
        x,y = pixels.T
        difference = calibrated[y,x]-depth[y,x]
        faces = self.plane[indices]
        # Keep the road and the footprint in the map frame. DA3 provides small relief
        # only on already identified surfaces where its depth agrees with that frame.
        refine = (faces > 1) & interior(calibrated)[y,x] & (np.abs(difference) <= depth_tolerance(depth[y,x]))
        normal = self.normals[faces]
        ray = camera.rays()[y,x]
        displacement = np.einsum("ij,ij->i",ray,normal)*np.where(refine,difference,0)
        shift = np.clip(.25*displacement,-RELIEF_M,RELIEF_M)
        self.means[indices] += (shift[:,None]*normal).astype(np.float32)
        agreement = texture_confidence(calibrated,depth,plane,synthesis)
        texture = np.rint(guide+(rgb.astype(np.float32)-guide)*agreement[...,None]).astype(np.uint8)
        self.colors[indices] = texture[y,x]
        self.sources[indices] = source_bit
        if first:
            rows = np.arange(depth.shape[0])[:, None]
            clear = (depth == 0) & (rows < .32*depth.shape[0])
            if clear.sum() > 256:
                self.sky = tuple(np.rint(np.median(rgb[clear],axis=0)).clip(115,249).astype(int).tolist())
        weights = agreement[y,x]
        return texture, {"added":len(indices),"refined":int(refine.sum()),"depth_fit":fit,
                         "generated_rgb_weight_mean":float(weights.mean()),
                         "guide_only_points":int((weights==0).sum())}


def texture_confidence(calibrated,depth,plane,synthesis):
    # When SDXL paints a facade over the road or sky inside a wall, prevent its
    # texture from becoming permanent on the wrong surface in other views.
    ground = plane==1
    tolerance = np.maximum(np.where(ground,.35,.50), np.where(ground,.075,.11)*depth)
    residual = np.abs(calibrated-depth)
    agreement = 1-np.clip((residual-tolerance)/(1.3*tolerance),0,1)
    agreement = np.where(synthesis & np.isfinite(agreement),agreement,0).astype(np.float32)
    return agreement*agreement*(3-2*agreement)


def save_world(path,world,sky):
    np.savez_compressed(path,**vars(world),sky=np.asarray(sky,dtype=np.uint8))


def load_world(path):
    with np.load(path,allow_pickle=False) as arrays:
        return Cloud(*(arrays[key] for key in ("means","normals","covars","rgb","opacity","sources"))), tuple(arrays["sky"])


def save_depth_mask(path, mask):
    if not cv2.imwrite(str(path),mask.astype(np.uint8)*255):
        raise OSError(path)


def acquire(grid,camera,name,number,model,sdxl,output,renderer,memory,*,measurement_prefix=""):
    import torch

    folder=output/"shots"/name
    folder.mkdir(parents=True)
    label = measurement_prefix+name
    with memory.measure(f"{label}_condition"):
        depth,plane,guide,edit,keep=grid.condition(camera,renderer)
        indices,pixels=grid.visible(camera,plane)
        x,y=pixels.T
        new=(grid.sources[indices]==0)&edit[y,x]
        indices,pixels=indices[new],pixels[new]
    shot={"id":name,"seed":grid.town.plan["seed"]+number,**pose_record(camera),
          "masked_fraction":float(edit.mean()),"candidate_points":len(indices)}
    save_rgb(folder/"guide.png",guide)
    save_depth_mask(folder/"edit.png",edit)
    if len(indices) < 60:
        return shot | {"accepted":False,"reason":"insufficient_new_surface"}
    # Reuse the material prompt. Perspective comes from the map and reprojected RGB.
    strength = FIRST_STRENGTH if keep is None else LATER_STRENGTH
    kernel = np.ones((7,7),np.uint8)
    edges = cv2.dilate(plane,kernel) != cv2.erode(plane,kernel)
    synthesis = edit & ~edges
    save_depth_mask(folder/"synthesis-mask.png",synthesis)
    rgb,info=generate(sdxl,guide,synthesis,shot["seed"],memory,label,
                      prompt=grid.town.plan["prompt"],negative=grid.town.plan["negative"],
                      size=SDXL_SIZE,strength=strength)
    info["strength"] = strength
    save_rgb(folder/"sdxl.png",rgb)
    rgb=cv2.resize(rgb,(camera.width,camera.height),interpolation=cv2.INTER_AREA)
    rgb[~synthesis]=guide[~synthesis]
    with memory.measure(f"{label}_da3"):
        try:
            model.to("cuda")
            raw=estimate_one(model,rgb,camera)
        finally:
            model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
    np.save(folder/"da3.npy",raw,allow_pickle=False)
    with memory.measure(f"{label}_fusion"):
        image,stats=grid.add(indices,pixels,camera,rgb,raw,depth,plane,guide,synthesis,1<<number)
    save_rgb(folder/"used-rgb.png",image)
    print(name,"added",stats["added"],"depth-refined",stats["refined"],flush=True)
    return shot | stats | {"accepted":True,"sdxl":info,"rgb_sha256":digest(folder/"sdxl.png")}


def find_completion(grid,refs,tests):
    end=grid.town.tour[-1,0]
    candidates=[]
    for t in np.linspace(.4,end-.3,26):
        x,z,yaw=grid.town.at_time(t)
        if any(abs(t-value)<.13 for value in tests):
            continue
        if any(np.linalg.norm(np.array([x,z])-np.array([rx,rz]))<.35
               and abs(((yaw-ry+180)%360)-180)<8 for _,rx,rz,ry in refs):
            continue
        cam=camera_at(x,z,yaw,(320,180))
        _,plane=grid.town.cast(cam)
        visible,_=grid.visible(cam,plane)
        if not len(visible):
            continue
        overlap=float((grid.sources[visible]>0).mean())
        novelty=int((grid.sources[visible]==0).sum())
        if .20<=overlap<.97 and novelty>=180:
            candidates.append((novelty,overlap,float(t)))
    return max(candidates,default=None), sorted(candidates,reverse=True)


def metric(camera,town,world,sky,renderer):
    depth,plane=town.cast(camera)
    rgb,render_depth,alpha,stats=render_image(world,camera,plane,sky,renderer)
    target=depth>0
    good=(alpha>=ALPHA)&target
    residual=np.abs(render_depth-depth)
    covered=good & (residual<=depth_tolerance(depth))
    front=good & (render_depth<depth-depth_tolerance(depth))
    denom=max(1,int(target.sum()))
    return rgb,covered,{
        "target_pixels":int(target.sum()),"render_pixels":int(good.sum()),
        "coverage":float(covered.sum()/denom),"front_fraction":float(front.sum()/denom),
        "depth":error_statistics(residual[good]),**stats,
    }


def inspect(town,output,worlds,renderer,memory):
    directory=output/"inspection"
    directory.mkdir()
    data=[]
    for number,t in enumerate(town.plan["inspection_seconds"],1):
        camera=camera_at(*town.at_time(t))
        row={"id":f"E{number}","seconds":t,**pose_record(camera)}
        with memory.measure(f"inspection_{number}"):
            _,_,maprgb=town.cast(camera,shade=True)
            save_rgb(directory/f"E{number}-map.png",maprgb)
            for name,(world,sky) in worlds.items():
                image,covered,metrics=metric(camera,town,world,sky,renderer)
                save_rgb(directory/f"E{number}-{name}.png",image)
                save_depth_mask(directory/f"E{number}-{name}-coverage.png",covered)
                row[name]=metrics
        data.append(row)
    return data


def render_tour(town,world,sky,output,renderer,memory):
    end=town.tour[-1,0]
    fps=int(town.plan["video_fps"])
    times=np.arange(round(fps*end)+1)/fps
    times[-1]=end
    filename=output/"walkthrough.mp4"
    video=cv2.VideoWriter(str(filename),cv2.VideoWriter_fourcc(*"mp4v"),fps,SIZE)
    if not video.isOpened():
        raise RuntimeError("Could not create the walkthrough video.")
    rows=[]
    try:
        with memory.measure("saved_world_tour"):
            for i,t in enumerate(times):
                camera=camera_at(*town.at_time(t))
                image,_,score=metric(camera,town,world,sky,renderer)
                video.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
                rows.append({"frame":i,"seconds":float(t),"coverage":score["coverage"],
                             "front_fraction":score["front_fraction"]})
                if i%60==0:
                    print("tour frame",i,"of",len(times),flush=True)
    finally:
        video.release()
    saved=cv2.VideoCapture(str(filename))
    ok, first=saved.read()
    frames=int(saved.get(cv2.CAP_PROP_FRAME_COUNT))
    saved.release()
    if not ok or first.shape[:2]!=SIZE[::-1] or frames!=len(times):
        raise OSError("The saved walkthrough video did not decode to the expected route.")
    return {"frames":rows,"fps":fps,"duration_s":len(times)/fps,
            "mean_coverage":float(np.mean([row["coverage"] for row in rows])),
            "worst_coverage":min(row["coverage"] for row in rows),
            "max_front_fraction":max(row["front_fraction"] for row in rows)}


def run(plan_path,output,sdxl,da3,only_world):
    from .cuda import MemoryBudget,Renderer

    cv2.setNumThreads(1)
    plan=json.loads(plan_path.read_text())
    town=Town(plan)
    output.mkdir(parents=True,exist_ok=False)
    report={"status":"running","plan":plan,"plan_sha256":digest(plan_path),"size":SIZE,"sdxl_size":SDXL_SIZE,
            "spacing_m":SPACING,"relief_limit_m":RELIEF_M,"shots":[],"scouts":[]}
    renderer=Renderer()
    with MemoryBudget(BUDGET) as memory:
        if only_world:
            world,sky=load_world(only_world)
            inputs={"final":(world,sky)}
        else:
            from depth_anything_3.api import DepthAnything3

            with memory.measure("load_da3"):
                model=DepthAnything3.from_pretrained(da3).eval().to("cpu")
            grid=SurfaceGrid(town)
            refs=plan["references"]
            if len(refs)+MAX_COMPLETIONS>16:
                raise ValueError("Too many cameras for the Gaussian source flags.")
            for i,(name,x,z,yaw) in enumerate(refs):
                shot=acquire(grid,camera_at(x,z,yaw),name,i,model,sdxl,output,renderer,memory)
                report["shots"].append(shot)
                write_report(output/"progress.json",report)
            save_world(output/"world-initial.npz",grid.cloud(),grid.sky)
            with memory.measure("completion_candidates"):
                candidate,scouts=find_completion(grid,refs,plan["inspection_seconds"])
            report["scouts"]=scouts
            if candidate:
                _,_,t=candidate
                shot=acquire(grid,camera_at(*town.at_time(t)),"S1",len(refs),model,sdxl,output,renderer,memory)
                report["shots"].append(shot | {"seconds":t})
            save_world(output/"world.npz",grid.cloud(),grid.sky)
            world,sky=load_world(output/"world.npz")
            inputs={"initial":load_world(output/"world-initial.npz"),"final":(world,sky)}
            report["world_file_sha256"]=digest(output/"world.npz")
            report["structure_slots"]=len(grid.points)
            del model,grid
            gc.collect()
        report["gaussians"]=len(world)
        report["inspection"]=inspect(town,output,inputs,renderer,memory)
        report["tour"]=render_tour(town,world,sky,output,renderer,memory)
    report.update({"status":"completed","vram":memory.report(),"gsplat":renderer.version})
    write_report(output/"metrics.json",report)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--sdxl",type=Path)
    parser.add_argument("--da3",type=Path)
    parser.add_argument("--world",type=Path,help="Replay a saved Gaussian world and skip image generation.")
    args=parser.parse_args()
    if args.world is None and (args.sdxl is None or args.da3 is None):
        parser.error("Generation needs --sdxl and --da3, or --world for replay.")
    run(args.plan,args.output,args.sdxl,args.da3,args.world)


if __name__=="__main__":
    main()

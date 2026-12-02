"""Select teacher-grid noise positions on the two development scenes."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from compare_steps import CHECKS, gradient_error, psnr, read, rgb, view_metrics
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.depth import MetricDepth
from reconstruction.geometry import camera_at, panorama_camera, surface
from reconstruction.masks import smoothstep
from reconstruction.rendering import observe, sheet, stable
from reconstruction.scene_io import checksum, layers, write_record
from stage import instrument
import synchronized_scene


DEVELOPMENT = ("anime-indigo-lane", "ghibli-tea-valley")
VALIDATION = "meadow"
INDICES = {
    2: [(0, index) for index in (18, 2, 4, 6, 8, 10, 12, 14, 16)],
    4: [(0, 6, 12, 18), (0, 3, 12, 18), (0, 9, 12, 18), (0, 6, 9, 18),
        (0, 6, 15, 18), (0, 6, 12, 15), (0, 6, 12, 17)],
}
PAIRED_INPUTS = tuple(key for key in CHECKS if key != "last_denoise_sigma")


def directory(root, scene, indices):
    return root / scene / "-".join(map(str, indices))


def reference(root, scene, steps=19):
    return root / scene / str(steps) / scene


def masks(anchor, cfg):
    width, height = cfg["size_px"]
    rim = cfg["context_rim_px"]
    guide, exact, distance, (top, left) = synchronized_scene.panorama_input(anchor, width, height, rim)
    h, w = anchor.shape[:2]
    outside = np.ones(guide.shape[:2], bool)
    outside[top:top+h, left:left+w] = False
    return guide, exact, distance, (top, left), outside, (distance > rim - 18) & (distance < rim + 5)


def check_grid(schedule, teacher, indices):
    changed = [key for key in PAIRED_INPUTS if schedule[key] != teacher[key]]
    if changed:
        raise ValueError(f"Paired sampling inputs changed: {changed}")
    expected_sigmas = [teacher["active_sigmas"][index] for index in indices] + [teacher["terminal_sigma"]]
    expected_times = [teacher["active_timesteps"][index] for index in indices]
    if schedule["active_sigmas"] != expected_sigmas or schedule["active_timesteps"] != expected_times:
        raise ValueError(f"The sampler used different sigma or timestep values for {indices}.")
    if schedule["effective_steps"] != len(indices) or schedule["unet_calls"] != 2 * len(indices):
        raise ValueError(f"Unexpected shared update or U-Net count for {indices}.")


def generate(args, data, meter):
    cfg = data["synchronization"]
    with meter.measure("cached_anchor_panorama_probes"):
        pipe = synchronized_scene.load_pipeline(args.sdxl, "cuda")
        for scene_id in DEVELOPMENT:
            scene = data["build"] | data["scenes"][scene_id]
            orig = reference(args.references, scene_id)
            anchor = rgb(orig / "anchor.png")
            if checksum(orig / "anchor.png") != read(orig / "report.json")["anchor_sha256"]:
                raise ValueError(f"The archived anchor changed for {scene_id}.")
            teacher = read(orig / "schedule.json")
            guide, exact, distance, _, _, _ = masks(anchor, cfg)
            rim = cfg["context_rim_px"]
            retain = smoothstep((distance - rim + 18.) / 23.)
            core = distance >= rim + 5
            for steps, variants in INDICES.items():
                for index, indices in enumerate(variants):
                    out = directory(args.output, scene_id, indices)
                    out.mkdir(parents=True)
                    with instrument(synchronized_scene, steps, out, teacher_indices=indices):
                        raw, _ = synchronized_scene.outpaint(pipe, scene, cfg, guide, exact)
                    canvas = np.rint(retain[..., None] * guide + (1. - retain[..., None]) * raw).astype("u1")
                    if not np.array_equal(canvas[core], guide[core]):
                        raise ValueError("The protected RGB core changed.")
                    check_grid(read(out / "schedule.json"), teacher, indices)
                    if index == 0 and not np.array_equal(canvas, rgb(reference(args.references, scene_id, steps) / "panorama.png")):
                        raise ValueError(f"The {steps}-step Karras probe did not replay {scene_id}.")
                    Image.fromarray(canvas).save(out / "panorama.png")
                    print(f"Probe {scene_id}: {indices}", flush=True)
        del pipe
        torch.cuda.empty_cache()


def score(args, data, meter):
    renderer = Renderer(160)
    cfg = data["synchronization"]
    records = {str(step): [] for step in INDICES}
    with meter.measure("probe_depth_and_return_render"):
        depth = MetricDepth("Outdoor", "cuda", args.depth, size="Small")
        for scene_id in DEVELOPMENT:
            recipe = data["build"] | data["scenes"][scene_id]
            orig = reference(args.references, scene_id)
            if depth.info != read(orig / "report.json")["depth"]:
                raise ValueError("The probe used a different DA2 checkpoint from the reference.")
            anchor = rgb(orig / "anchor.png")
            _, exact, _, (top, left), outside, band = masks(anchor, cfg)
            anchor_z, _ = depth.estimate(anchor)
            h, w = anchor_z.shape
            base_panorama = rgb(orig / "panorama.png")
            pano_camera = panorama_camera((0, 0, 0), {"reference_size_px": recipe["size_px"], "size_px": cfg["size_px"]})
            final_camera = camera_at(*recipe["route"][-1]["pose"], size=tuple(recipe["frame_px"]))
            baseline = observe(renderer, *layers(orig / "world.npz"), final_camera)[0]
            baseline_mask = stable(baseline)
            for steps, variants in INDICES.items():
                panels = []
                for index, indices in enumerate(variants):
                    folder = directory(args.output, scene_id, indices)
                    image = rgb(folder / "panorama.png")
                    wide_z, _ = depth.estimate(image)
                    crop = wide_z[top:top+h, left:left+w]
                    valid = exact[top:top+h, left:left+w] & (anchor_z > .25) & np.isfinite(crop) & (crop > .25)
                    gain = float(np.clip(np.median(anchor_z[valid] / crop[valid]), .55, 1.85))
                    aligned = (wide_z * gain).clip(.38, 108.)
                    cloud = surface(pano_camera, image, aligned, np.isfinite(aligned), 31)
                    if index == 0:
                        saved = layers(reference(args.references, scene_id, steps) / "world.npz")[0]
                        if not all(np.array_equal(value, vars(saved)[name]) for name, value in vars(cloud).items()):
                            raise ValueError(f"The cached {steps}-step lift disagrees with {scene_id}.")
                    view = observe(renderer, cloud, cloud.take(slice(0, 0)), final_camera)[0]
                    scores = view_metrics(view, baseline, baseline_mask)
                    outside_psnr = psnr(image, base_panorama, outside)
                    records[str(steps)].append({
                        "scene": scene_id, "teacher_indices": indices, "panorama_sha256": checksum(folder / "panorama.png"),
                        "depth_scale": gain, "outside_psnr_db": outside_psnr,
                        "blend_gradient_mae_8bit": gradient_error(image, base_panorama, band),
                        "return": scores, "schedule": read(folder / "schedule.json"),
                    })
                    panels.append((f"{indices} | depth {scores['depth_absrel']:.2%}", image))
                sheet(panels, args.output / f"{scene_id}-{steps}-steps.jpg", columns=3, cell=(500, 214))
    return records


def choose(records):
    selection = {}
    for step, rows in records.items():
        grouped = {tuple(indices): [row for row in rows if row["teacher_indices"] == indices]
                   for indices in INDICES[int(step)]}

        def ranking(indices):
            trials = grouped[indices]
            return (max(row["return"]["depth_absrel"] for row in trials),
                    -mean(float(row["outside_psnr_db"]) for row in trials))

        best = min(grouped, key=ranking)
        selection[step] = {"teacher_indices": best, "development_worst_absrel": ranking(best)[0]}
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdxl", "depth", "references", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = read(args.source / "inputs" / "unified-scene.json")
    torch.set_num_threads(4)
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        generate(args, data, meter)
        records = score(args, data, meter)
    selection = choose(records)
    write_record(args.output / "selection.json", {
        "development": DEVELOPMENT, "validation": VALIDATION, "reference_step": 19, "control_step": 12,
        "selection_rule": "lowest worst development return depth AbsRel, then highest mean outside-anchor PSNR",
        "probes": records, "selected": selection, "memory": meter.report(),
    })
    print(f"Selected {selection}", flush=True)


if __name__ == "__main__":
    main()

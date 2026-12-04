"""Generate any configured scene using one prompt-to-3D pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PROMPTS = frozenset({
    "prompt", "prompt_2", "negative_prompt", "negative_prompt_2",
    "outpaint_prompt", "outpaint_prompt_2", "seam_prompt", "seam_prompt_2", "seam_negative",
})
METADATA = frozenset({"title", "title_ko"})


def write_config(output, data):
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return output


def finish(scene, prompts, data, sdxl, depth, initial, aligned, final, launcher):
    """Repaint the common overlap strip and export the final world."""
    from reconstruction.viewer import export_viewer

    scripts = Path(__file__).resolve().parent
    recipe = data["build"]
    repaint = data["repaint"]
    camera_sizes = data["alignment"]
    views = [{"id": row["id"], "pose": row["pose"], "seed": repaint["seed"][row["id"]]}
             for row in recipe["route"] if row.get("id") in camera_sizes["inspection_ids"]]
    spec = {"id": scene, "anchor_source": 1, "size_px": camera_sizes["size_px"],
            "views": views, "steps": repaint["steps"], "guidance": repaint["guidance"],
            "seam_width_m": repaint["seam_width_m"], "max_seam_px": repaint["max_seam_px"],
            "repair_prompt": prompts["outpaint_prompt"], "repair_prompt_2": prompts["outpaint_prompt_2"],
            "negative_prompt": prompts["negative_prompt"], "negative_prompt_2": prompts["negative_prompt_2"]}
    final.mkdir(parents=True, exist_ok=True)
    scene_spec = write_config(final/"repaint-input.json", spec)
    baseline = aligned/"world.npz"
    settings = write_config(final/"repaint-settings.json", {
        "shared": repaint["shared"],
        "scenes": {scene: repaint["local"] | {"baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()}},
    })
    print(f"[{scene}] Shared color repair and final 3D export", flush=True)
    subprocess.run(
        [*launcher, str(scripts/"repaint_scene_layers.py"), "--input", str(scene_spec),
         "--settings", str(settings), "--base", str(baseline), "--route", str(initial/"report.json"),
         "--sdxl", str(sdxl), "--depth", str(depth), "--output", str(final)], check=True,
    )
    subprocess.run(
        [*launcher, str(scripts/"export_splats.py"), str(final/"world.npz"), str(final/"scene.ply"),
         "--include-background"], check=True,
    )
    record = json.loads((initial/"report.json").read_text(encoding="utf-8"))
    export_viewer(recipe | {"id": scene} | prompts, record["path_t_x_z_yaw"], final/"world.npz", final)


def run(scene, prompts, data, sdxl, depth, output, launcher):
    if set(prompts) != PROMPTS | METADATA:
        raise ValueError(f"{scene} must provide only the documented prompts and display titles.")
    recipe = data["build"]
    if PROMPTS.intersection(recipe) or METADATA.intersection(recipe) or "id" in recipe:
        raise ValueError("Scene text belongs in the prompts section.")
    scripts = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    build_config = write_config(output/"build-input.json", recipe | {"id": scene} | prompts)
    initial = output/"build"
    print(f"[{scene}] SDXL → RGB-D → shared Gaussian scene", flush=True)
    subprocess.run(
        [*launcher, str(scripts/"build_animated_village.py"),
         "--input", str(build_config), "--sdxl", str(sdxl), "--depth", str(depth), "--output", str(initial)],
        check=True,
    )

    depth_stage = data["alignment"]
    inspections = set(depth_stage["inspection_ids"])
    aligned_input = {
        "id": scene,
        "size_px": depth_stage["size_px"],
        "anchor_source": 1,
        "views": [{"id": row["id"], "pose": row["pose"]} for row in recipe["route"] if row.get("id") in inspections],
    }
    scene_input = write_config(output/"alignment-input.json", aligned_input)
    baseline = initial/"world.npz"
    settings = write_config(output/"alignment-settings.json", {
        "shared": depth_stage["shared"],
        "scenes": {scene: depth_stage["local"] | {"base_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()}},
    })
    print(f"[{scene}] LucidDreamer boundary depth", flush=True)
    aligned = output/"aligned"
    subprocess.run(
        [*launcher, str(scripts/"align_lucid_scene_depth.py"),
         "--input", str(scene_input), "--settings", str(settings),
         "--base", str(baseline), "--route", str(initial/"report.json"), "--output", str(aligned)],
        check=True,
    )
    finish(scene, prompts, data, sdxl, depth, initial, aligned, output/"final", launcher)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "sdxl", "depth", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--canvas", type=Path, help="Optional synchronized canvas JSON overrides.")
    parser.add_argument("--mode", choices=("synchronized", "independent"), default="synchronized")
    parser.add_argument("--python-bootstrap", type=Path,
                        help="Optional Python bootstrap for a preloaded CUDA renderer.")
    args = parser.parse_args()
    if args.canvas and args.mode != "synchronized":
        parser.error("--canvas requires synchronized mode.")
    data = json.loads(args.input.read_text(encoding="utf-8"))
    names = args.scene if args.scene else list(data["scenes"])
    if len(set(names)) != len(names) or any(name not in data["scenes"] for name in names):
        parser.error("--scene must name a configured scene once")
    launcher = [sys.executable, "-u"]
    if args.python_bootstrap:
        launcher.append(str(args.python_bootstrap.resolve(strict=True)))
    scripts = Path(__file__).resolve().parent
    for name in names:
        directory = args.output.resolve()/name
        if args.mode == "independent":
            run(name, data["scenes"][name], data, args.sdxl.resolve(), args.depth.resolve(), directory, launcher)
            continue
        command = [*launcher, str(scripts/"synchronized_scene.py"), "--input", str(args.input.resolve()),
                   "--scene", name, "--sdxl", str(args.sdxl.resolve()), "--depth", str(args.depth.resolve()),
                   "--output", str(directory)]
        if args.canvas:
            command.extend(("--canvas", str(args.canvas.resolve(strict=True))))
        subprocess.run(command, check=True)
        subprocess.run(
            [*launcher, str(scripts/"export_splats.py"), str(directory/"world.npz"),
             str(directory/"scene.ply"), "--include-background"], check=True,
        )
    if args.mode == "synchronized" and len(names) > 1:
        import numpy as np
        from PIL import Image

        from reconstruction.rendering import sheet

        panels = []
        for name in names:
            for view in ("front", "left", "right"):
                path = args.output/name/(view+".jpg")
                with Image.open(path) as item:
                    rgb = np.array(item.convert("RGB"))
                panels.append((data["scenes"][name]["title"]+" | "+view.title(), rgb))
        sheet(panels, args.output/"three-scenes.jpg", cell=(480,270), columns=3)


if __name__ == "__main__":
    main()

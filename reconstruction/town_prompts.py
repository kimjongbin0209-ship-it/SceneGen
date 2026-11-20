"""Compare small-town prompts using the same fixed cameras and random seeds."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2

from pose_validation.__main__ import write_report
from .completion import BUDGET
from .town import SurfaceGrid, acquire, metric, save_rgb, save_world
from .town_geometry import Town, camera_at


def compare(plan_path, styles_path, sdxl, da3, output, shot_ids, style_ids):
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    cv2.setNumThreads(1)
    plan = json.loads(plan_path.read_text())
    all_styles = {style["id"]: style for style in json.loads(styles_path.read_text())}
    references = {row[0]: (i, row) for i, row in enumerate(plan["references"])}
    styles = [all_styles[key] for key in style_ids] if style_ids else list(all_styles.values())
    selected = [references[key] for key in shot_ids]

    output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    report = {"views": shot_ids, "styles": []}
    with MemoryBudget(BUDGET) as memory:
        with memory.measure("load_da3"):
            model = DepthAnything3.from_pretrained(da3).eval().to("cpu")
        for style in styles:
            key = style["id"]
            folder = output/key
            folder.mkdir()
            styled_plan = plan | {"prompt": style.get("prompt", plan["prompt"])}
            write_report(folder/"plan.json", styled_plan)
            grid = SurfaceGrid(Town(styled_plan))
            rows = []
            for number, (name,x,z,yaw) in selected:
                camera = camera_at(x,z,yaw)
                shot = acquire(grid,camera,name,number,model,sdxl,folder,renderer,memory,
                               measurement_prefix=f"{key}_")
                with memory.measure(f"{key}_{name}_render"):
                    image, _, scores = metric(camera,grid.town,grid.cloud(),grid.sky,renderer)
                save_rgb(folder/f"{name}-fused.png",image)
                rows.append(shot | {"own_pose_render": scores})
            save_world(folder/"world.npz",grid.cloud(),grid.sky)
            report["styles"].append({"id":key,"name":style["name"],"prompt":styled_plan["prompt"],"shots":rows})
    report["vram"] = memory.report()
    write_report(output/"compare.json",report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("styles", type=Path)
    parser.add_argument("--sdxl", type=Path, required=True)
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", nargs="+", default=["M1", "C3"])
    parser.add_argument("--only-styles", nargs="+")
    args = parser.parse_args()
    compare(args.plan,args.styles,args.sdxl,args.da3,args.output,args.shots,args.only_styles)


if __name__ == "__main__":
    main()

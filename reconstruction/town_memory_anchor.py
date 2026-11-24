"""Create the first posed cafe reference from an authored placement guide."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, pose_record, save_rgb
from .town_geometry import Town, camera_at


RAIL_PROMPT = ("Architectural photograph of a black wrought-iron stair handrail beside a sage-green cafe door. "
               "One narrow sloped metal top rail, three straight vertical balusters, open space between them, "
               "low natural stone step, red brick, overcast daylight, realistic clean detail.")
RAIL_CROP = (460, 295, 883, 576)
RAIL_MASK = (550, 412, 708, 566)


def add_railing(source, sdxl, seed, memory, offload):
    from .lora_reconstruction import read_rgb

    photo = read_rgb(source / "sdxl.png")
    guide = photo.copy()
    top = ((572, 510), (688, 448))
    cv2.line(guide, *top, (32, 34, 35), 9, cv2.LINE_AA)
    for start, end in (((572, 510), (572, 548)), ((624, 482), (624, 536)), ((688, 448), (688, 525))):
        cv2.line(guide, start, end, (34, 35, 36), 7, cv2.LINE_AA)
    lx, ly, rx, ry = RAIL_MASK
    mask = np.zeros(photo.shape[:2], bool)
    mask[ly:ry, lx:rx] = True
    x, y, u, v = RAIL_CROP
    image, settings = generate(sdxl, guide[y:v, x:u], mask[y:v, x:u], seed, memory, "anchor_rail",
                               prompt=RAIL_PROMPT, negative="person, opaque fence, wood railing, bar across door, blur",
                               size=(768, 512), strength=.56, frozen_offload_mib=offload)
    patch = cv2.resize(image, (u-x, v-y), interpolation=cv2.INTER_AREA)
    photo[y:v, x:u] = np.where(mask[y:v, x:u, None], patch, photo[y:v, x:u])
    return photo, guide, mask, settings


def main():
    from .cuda import MemoryBudget

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sdxl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rail-from", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    plan = json.loads(args.plan.read_text())
    name, *pose = plan["anchors"][0]
    camera = camera_at(*pose)
    if args.rail_from:
        parent = json.loads((args.rail_from / "anchor.json").read_text())
        if parent["pose"] != pose or digest(args.rail_from / "sdxl.png") != parent["rgb_sha256"]:
            raise ValueError("The first cafe image or its camera changed.")
        seed = plan["anchor_seed"] + 1 if args.seed is None else args.seed
        args.output.mkdir(parents=True, exist_ok=False)
        with MemoryBudget(BUDGET) as memory:
            image, guide, mask, settings = add_railing(args.rail_from, args.sdxl, seed, memory, plan["frozen_offload_mib"])
        save_rgb(args.output / "sdxl.png", image)
        save_rgb(args.output / "rail-guide.png", guide)
        cv2.imwrite(str(args.output / "rail-mask.png"), mask.astype(np.uint8) * 255)
        write_report(args.output / "anchor.json", parent | {
            "plan_sha256": digest(args.plan), "rgb_sha256": digest(args.output / "sdxl.png"),
            "first_sdxl_sha256": parent["rgb_sha256"], "first_vram": parent["vram"],
            "rail_seed": seed, "rail_strength": .56, "rail_prompt": RAIL_PROMPT, "rail_crop": RAIL_CROP,
            "rail_mask": RAIL_MASK, "rail_sdxl": settings, "vram": memory.report(),
        })
        return
    town = Town(json.loads(args.map.read_text()))
    _, _, guide = town.cast(camera, shade=True)
    seed = plan["anchor_seed"] if args.seed is None else args.seed
    args.output.mkdir(parents=True, exist_ok=False)
    save_rgb(args.output / "layout-guide.png", guide)
    with MemoryBudget(BUDGET) as memory:
        image, settings = generate(args.sdxl, guide, np.ones(guide.shape[:2], bool), seed, memory, name,
                                   prompt=plan["anchor_prompt"], negative=plan["negative_prompt"],
                                   size=tuple(plan["generation_size_px"]), strength=.87,
                                   frozen_offload_mib=plan["frozen_offload_mib"])
    save_rgb(args.output / "sdxl.png", image)
    write_report(args.output / "anchor.json", {
        "status": "completed", "name": name, "pose": pose, "seed": seed, "strength": .87,
        "map_sha256": digest(args.map), "plan_sha256": digest(args.plan), "rgb_sha256": digest(args.output / "sdxl.png"),
        "guide_sha256": digest(args.output / "layout-guide.png"), "generation_size_px": plan["generation_size_px"],
        "prompt": plan["anchor_prompt"], "negative_prompt": plan["negative_prompt"],
        **pose_record(camera), "sdxl": settings, "vram": memory.report(),
    })


if __name__ == "__main__":
    main()

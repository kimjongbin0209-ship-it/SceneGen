"""Generate the S00 anchor from an authored harbor placement guide."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, generate, save_rgb
from .town_geometry import Town, camera_at, inside_rect, masonry


class HarborGuide(Town):
    """Render only RGB conditioning from the map."""

    def __init__(self, plan):
        self.buildings = plan["map"]["buildings"]
        self.land = [*plan["map"]["sidewalks_m"], *plan["map"]["land_m"]]
        route = plan["anchors"]
        super().__init__(plan["map"] | {
            "references": route + plan["inspection"],
            "path": [[i, *pose] for i, (_, *pose) in enumerate(route)],
        })

    def rgb(self, camera):
        return self.cast(camera, shade=True)[2]

    def shade(self, points, plane, depth):
        rgb = super().shade(points, plane, depth)
        ground = plane == 1
        land = ground & np.logical_or.reduce([inside_rect(points[..., 0], points[..., 2], rect) for rect in self.land])
        sea = ground & ~land
        p = points[sea]
        ripple = np.sin(p[:, 0]*6.4 + p[:, 2]*11.6) * np.sin(p[:, 2]*4.2)
        base = np.array([58., 130., 141.])
        haze = np.clip(depth[sea] / 25.0, 0., .8)[:, None]
        water = (1.-haze)*(base + ripple[:, None]*12.) + haze*np.array([146., 174., 182.])
        rgb[sea] = np.rint(water).astype(np.uint8)
        sky = plane == 0
        horizon = np.clip((.55 - np.indices(plane.shape)[0]/plane.shape[0])*1.3, 0., 1.)
        skycolor = np.array([194, 207, 214]) + horizon[..., None]*np.array([-51, -30, -14])
        rgb[sky] = skycolor[sky].astype(np.uint8)

        for i, item in enumerate(self.buildings):
            if item["id"] not in {"customs-hall", "quay-warehouse", "lighthouse", "observatory"}:
                continue
            start = 2 + 5*i
            roof = plane == start + 4
            rgb[roof] = (82, 115, 103) if item["id"] in {"customs-hall", "lighthouse"} else (84, 98, 119)
            if item["id"] == "customs-hall":
                front = plane == start + 2
                rgb[front] = customs_front(points[front], item)
        return rgb


def customs_front(points, building):
    x, y = points[:, :2].T
    left, _, right, _ = building["footprint_m"]
    u = (x-left)/(right-left)
    shade, mortar = masonry(x, y, .53, .24, .011)
    stone = np.asarray(building["rgb"], float) + (19*shade - 16*mortar)[:, None]
    for center in (.26, .74):
        offset = np.abs(u-center)*(right-left)
        rim = (y > .04) & (offset < .70) & (
            (y < 1.73) | (offset**2 + (y-1.73)**2 < .70**2))
        opening = (y > .055) & (offset < .55) & (
            (y < 1.73) | (offset**2 + (y-1.73)**2 < .55**2))
        stone[rim] = [230, 209, 170]
        stone[opening] = [54, 52, 42]
        inner = opening & (offset > .43)
        stone[inner] = [111, 94, 68]
    cornice = (y >= 2.70) & (y <= 2.82)
    stone[cornice] = [157, 136, 104]
    stone[y > 3.10] = [84, 119, 105]
    return stone.clip(0, 255).astype(np.uint8)


def main():
    from .cuda import MemoryBudget

    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "sdxl", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate", type=int, default=0)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    _, *pose = plan["anchors"][0]
    placement = HarborGuide(plan).rgb(camera_at(*pose))
    seed, strength = plan["anchor_candidates"][args.candidate]
    args.output.mkdir(parents=True, exist_ok=False)
    save_rgb(args.output / "layout-guide.png", placement)
    with MemoryBudget(BUDGET) as memory:
        image, settings = generate(args.sdxl, placement, np.ones(placement.shape[:2], bool), seed,
                                   memory, "harbor_S00", prompt=plan["prompts"]["S00"],
                                   negative=plan["prompts"]["negative"], strength=strength,
                                   size=tuple(plan["generation_size_px"]),
                                   frozen_offload_mib=plan["frozen_offload_mib"])
    image_path = args.output / "sdxl.png"
    save_rgb(image_path, image)
    write_report(args.output / "anchor.json", {"pose": pose, "seed": seed, "strength": strength,
                 "plan_sha256": digest(args.plan), "rgb_sha256": digest(image_path),
                 "sdxl": settings, "vram": memory.report()})


if __name__ == "__main__":
    main()

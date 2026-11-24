"""Resolve small mapped landmarks at higher resolution before generating any street views."""

import cv2
import numpy as np
from PIL import Image

from pose_validation.__main__ import write_report

from . import lucid_map as design
from .bundle import digest
from .completion import save_rgb
from .lora_reconstruction import read_rgb


def build():
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline

    from .harbor_learned_preview import PUBLIC
    from .lora import activate_adapter

    root = design.OUT
    initial = root / "overview-proposal.png"
    if not initial.exists():
        save_rgb(initial, read_rgb(root / "overview.png"))
    master = read_rgb(initial)
    plan = design.patrol.read(design.PLAN)
    layout = design.outline.outline(plan)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(PUBLIC / "sdxl-base-1.0"),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    ).to("mps")
    activate_adapter(pipe, design.patrol.bench.ADAPTER)
    pipe.set_progress_bar_config(disable=True)
    records = []
    descriptions = {b["id"]: appearance for b, _, appearance in design.landmarks(plan)}
    for i, b in enumerate(plan["map"]["buildings"]):
        name = b["id"]
        if name not in descriptions:
            continue
        a, y, c, f = b["footprint_m"]
        x0, y0 = np.rint(design.map_xy(a, f, layout)).astype(int)
        x1, y1 = np.rint(design.map_xy(c, y, layout)).astype(int)
        half = int(max(11, 1.05 * max(x1 - x0, y1 - y0)))
        u, v = (x0 + x1) // 2, (y0 + y1) // 2
        ys = slice(max(0, v - half), min(master.shape[0], v + half))
        xs = slice(max(0, u - half), min(master.shape[1], u + half))
        if ys.start >= ys.stop or xs.start >= xs.stop:
            raise ValueError(f"Landmark {name} lies outside the overview")
        region = master[ys, xs].copy()
        mask = np.zeros(region.shape[:2], "u1")
        cv2.rectangle(
            mask,
            (x0 - xs.start - 1, y0 - ys.start - 1),
            (x1 - xs.start + 1, y1 - ys.start + 1),
            255,
            -1,
        )
        guide = region.copy()
        # A broad footprint and roof-tone hint, with no vertices or walls inserted in 3D.
        guide[mask > 0] = (
            guide[mask > 0].astype(float) * 0.30 + np.array([119, 112, 101]) * 0.70
        ).astype("u1")
        prompt = (
            "Orthographic drone photograph straight down at the roof of a single "
            + descriptions[name]
            + ". The entire roof is visible from overhead, an ancient coastal village, realistic aerial architectural photograph."
        )
        folder = root / "roof-details"
        folder.mkdir(exist_ok=True)
        if (folder / (name + ".png")).is_file():
            out = read_rgb(folder / (name + ".png"))
        else:
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    negative_prompt="ground level, horizon, letters, numbers, illustration, diagram, empty field, water only",
                    image=Image.fromarray(guide).resize(
                        (512, 512), Image.Resampling.LANCZOS
                    ),
                    mask_image=Image.fromarray(mask).resize(
                        (512, 512), Image.Resampling.NEAREST
                    ),
                    width=512,
                    height=512,
                    guidance_scale=6.0,
                    strength=0.91,
                    num_inference_steps=24,
                    generator=torch.Generator(device="cpu").manual_seed(
                        design.SEED + 200 + i
                    ),
                ).images[0]
            out = np.asarray(result)
            save_rgb(folder / (name + ".png"), out)
        small = cv2.resize(out, region.shape[1::-1], interpolation=cv2.INTER_AREA)
        alpha = cv2.GaussianBlur(mask, (3, 3), 0.65).astype(float)[..., None] / 255
        master[ys, xs] = np.rint(region * (1 - alpha) + small * alpha).astype("u1")
        records.append(
            {
                "landmark": name,
                "footprint": b["footprint_m"],
                "seed": design.SEED + 200 + i,
                "crop": np.asarray([xs.start, ys.start, xs.stop, ys.stop]).tolist(),
                "sha256": digest(folder / (name + ".png")),
            }
        )
        print("design", name, flush=True)
    save_rgb(root / "overview.png", master)
    meta = design.patrol.read(root / "overview.json")
    meta.update(
        image_sha256=digest(root / "overview.png"),
        global_pass_sha256=digest(initial),
        roof_details=records,
    )
    write_report(root / "overview.json", meta)


if __name__ == "__main__":
    build()

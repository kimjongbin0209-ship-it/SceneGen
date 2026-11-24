"""Regenerate four predetermined poses with the same map and seed but no earlier street observations."""

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_world as lucid
from .completion import save_rgb
from .gaussian_cpu import render
from .lora_reconstruction import read_rgb
from .re10k import estimate_one

SELECTION = {
    ("quay-warehouse", "pan"),
    ("library", "pan"),
    ("harbor-house", "left"),
    ("lighthouse", "left"),
}


def run():
    rows, conditions, prompts = lucid.prepare()
    selected = [
        (i, r) for i, r in enumerate(rows) if (r["target"], r["view"]) in SELECTION
    ]
    model = patrol.Painter(
        {
            **{r["id"]: prompts[r["id"]] for _, r in selected},
            "negative": prompts["negative"],
        }
    )
    totals = []
    strips = []
    for i, r in selected:
        cam = patrol.camera(r["pose"])
        prior = render(lucid.empty(), cam)
        guide, masks, words, _ = conditions[i]
        key = r["id"]
        out = lucid.OUT / "independent" / key
        out.mkdir(parents=True, exist_ok=True)
        rgb, _ = model.image(
            cam,
            prior,
            ~prior.supported,
            guide,
            {"prompts": prompts},
            lucid.design.SEED + 700 + i,
            np.zeros((cam.height, cam.width, 4), "u1"),
            prompt_key=key,
            regions=masks,
            words=words,
            map_initialization=True,
        )
        raw, aux = estimate_one(model.depth, rgb, cam, with_aux=True)
        raw = np.where(aux["sky"] < 0.5, raw, np.nan)
        save_rgb(out / "sdxl.png", rgb)
        np.savez_compressed(out / "depth.npz", raw=raw)
        folder = lucid.OUT / "frames" / key
        with (
            np.load(folder / "frame.npz") as f,
            np.load(folder / "registration.npz") as g,
        ):
            prev = read_rgb(folder / "previous.png")
            known = f["known"]
            gt = g["source_depth"]
            masks_valid = (
                known
                & np.isfinite(raw)
                & np.isfinite(f["raw"])
                & ~f["sky"]
                & (gt > 0.1)
                & (raw > 0.1)
                & (f["raw"] > 0.1)
            )
            y, x = np.indices(known.shape)
            calibrate = masks_valid & ((x // 8 + y // 8) % 2 == 0)
            evaluate = masks_valid & ~calibrate
            result = {
                "id": key,
                "target": r["target"],
                "known_pixels": int(known.sum()),
                "common_depth": int(masks_valid.sum()),
                "scale_fit_pixels": int(calibrate.sum()),
                "scale_check_pixels": int(evaluate.sum()),
            }
            for name, rgbv, z in [
                ("independent", rgb, raw),
                ("shared", f["rgb"], f["raw"]),
            ]:
                result[name] = {
                    "known_rgb_mae": float(
                        abs(rgbv.astype(float) - prev)[known].mean() / 255
                    )
                    if known.any()
                    else None,
                    "raw_depth_to_previous_absrel": float(
                        (abs(z - gt)[masks_valid] / gt[masks_valid]).mean()
                    )
                    if masks_valid.any()
                    else None,
                }
                if calibrate.any() and evaluate.any():
                    scale = float(np.median(gt[calibrate] / z[calibrate]))
                    result[name]["fitted_scale"] = scale
                    result[name]["calibrated_to_previous_absrel"] = float(
                        (abs(scale * z[evaluate] - gt[evaluate]) / gt[evaluate]).mean()
                    )
            totals.append(result)
            bar = np.full((22, 3 * 256, 3), 31, "u1")
            for j, title in enumerate(
                (f"{key} | prior projection", "map only", "map + prior observations")
            ):
                cv2.putText(
                    bar,
                    title,
                    (j * 256 + 5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.41,
                    (239, 239, 232),
                    1,
                    cv2.LINE_AA,
                )
            strips.extend(
                [
                    bar,
                    np.hstack(
                        [
                            cv2.resize(image, (256, 144), interpolation=cv2.INTER_AREA)
                            for image in (prev, rgb, f["rgb"])
                        ]
                    ),
                ]
            )
        print(result, flush=True)
    write_report(lucid.OUT / "independent.json", totals)
    if strips:
        save_rgb(lucid.OUT / "independent-comparison.png", np.vstack(strips))


if __name__ == "__main__":
    run()

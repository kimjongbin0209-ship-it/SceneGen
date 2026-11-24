"""Depth-only ablation at the frozen harbor poses using identical RGB and sky masks."""

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_da2 as experiment
from . import lucid_map_first as original
from . import lucid_world as lucid
from .completion import save_rgb
from .gaussian_cpu import render
from .lora_reconstruction import read_rgb
from .lucid_compare import placement_rays
from .town import load_world


def rotation_consistency():
    """Depth-shape check on fixed, identical image rays transported by a pure camera rotation."""
    rows = patrol.read(original.OUT / "references.json")["frames"]
    roots = {"DA3": original.OUT, "DA2": experiment.ROOT}
    by_site = {}
    records = []
    for r in rows:
        loc = r["camera"]
        cam = patrol.camera(r["pose"])
        folder = original.OUT / "frames" / r["id"]
        with np.load(folder / "reference.npz") as f:
            rgb = f["rgb"]
            copied = f["known"]
        depths = {}
        for key, root in roots.items():
            with np.load(root / "frames" / r["id"] / "depth.npz") as f:
                depths[key] = np.where(~f["sky"] & (f["raw"] > 0.1), f["raw"], np.nan)
        y, x = np.indices(copied.shape)
        for old_name, old_cam, old_rgb, old_depths in by_site.get(loc, []):
            rays = cam.rays() @ old_cam.world_to_camera[:, :3].T
            proj = rays @ old_cam.intrinsic.T
            uv = proj[..., :2] / np.maximum(proj[..., 2:], 1e-6)
            u, v = uv[..., 0].astype("f4"), uv[..., 1].astype("f4")
            valid = (
                copied
                & (rays[..., 2] > 0.05)
                & (u >= 2)
                & (v >= 2)
                & (u < cam.width - 2)
                & (v < cam.height - 2)
            )
            sample = cv2.remap(old_rgb, u, v, cv2.INTER_LINEAR)
            valid &= np.max(abs(sample.astype(float) - rgb), axis=-1) <= 1
            reference = {}
            for key, z in old_depths.items():
                reference[key] = cv2.remap(z, u, v, cv2.INTER_NEAREST) / np.maximum(
                    rays[..., 2], 0.05
                )
                valid &= np.isfinite(reference[key]) & np.isfinite(depths[key])
            fit = valid & ((x // 8 + y // 8) % 2 == 0)
            score = valid & ~fit
            if min(fit.sum(), score.sum()) < 96:
                continue
            rec = {
                "from": old_name,
                "to": r["id"],
                "fit": int(fit.sum()),
                "test": int(score.sum()),
            }
            for key in roots:
                factor = float(np.median(reference[key][fit] / depths[key][fit]))
                ratio = depths[key][score] / reference[key][score]
                rec[key] = {
                    "raw_absrel": float(abs(ratio - 1).mean()),
                    "calibrated_absrel": float(abs(ratio * factor - 1).mean()),
                    "scale": factor,
                }
            records.append(rec)
        by_site.setdefault(loc, []).append((r["id"], cam, rgb, depths))
    total = sum(r["test"] for r in records)
    summary = {
        key: {
            m: sum(r["test"] * r[key][m] for r in records) / total
            for m in ("raw_absrel", "calibrated_absrel")
        }
        for key in roots
    }
    write_report(
        experiment.ROOT / "pan-depth.json",
        {
            "pairs": len(records),
            "test_pixels": total,
            "summary": summary,
            "by_pair": records,
        },
    )
    return summary


def evaluate():
    roots = {"DA3": original.OUT, "DA2": experiment.ROOT}
    scenes = {k: load_world(p / "world.npz")[0] for k, p in roots.items()}
    rows = patrol.read(original.OUT / "references.json")["frames"]
    rects = {
        b["id"]: b["footprint_m"]
        for b in patrol.read(lucid.design.PLAN)["map"]["buildings"]
    }
    placement = {}
    pose_rows = []
    inspection = []
    details = []
    for tag, pose in patrol.read(patrol.OUT / "plan.json")["inspection"]:
        cam = patrol.camera(pose)
        masks = {k: render(scene, cam).supported for k, scene in scenes.items()}
        inspection.append(
            {
                "id": tag,
                **{k: int(mask.sum()) for k, mask in masks.items()},
                "both": int((masks["DA2"] & masks["DA3"]).sum()),
            }
        )
    for r in rows:
        cam = patrol.camera(r["pose"])
        layer = {k: render(scene, cam) for k, scene in scenes.items()}
        home = original.OUT / "frames" / r["id"]
        with np.load(home / "reference.npz") as f:
            rgb = f["rgb"]
        with np.load(home / "depth.npz") as d:
            sky = d["sky"]
        ok = ~sky & layer["DA2"].supported & layer["DA3"].supported
        slot = {"id": r["id"], "common": int(ok.sum())}
        for k, im in layer.items():
            slot[k + "_sum_abs"] = abs(im.rgb.astype(float) - rgb)[ok].sum() / 255
            if r["target"] and "pan" not in r["view"]:
                groups = placement.setdefault(
                    r["target"], {n: np.zeros(3, int) for n in roots}
                )
                groups[k] += placement_rays(im, cam, rects[r["target"]])
        pose_rows.append(slot)
        if (r["target"], r["view"]) in {
            ("library", "front"),
            ("quay-warehouse", "pan"),
            ("lighthouse", "front"),
        }:
            pieces = [
                rgb,
                read_rgb(home / "raw-depth.png"),
                read_rgb(roots["DA2"] / "frames" / r["id"] / "raw-depth.png"),
            ] + [
                np.where(
                    layer[k].supported[..., None], layer[k].rgb, [35, 41, 42]
                ).astype("u1")
                for k in ("DA3", "DA2")
            ]
            bar = np.full((22, 5 * 220, 3), 30, "u1")
            for i, n in enumerate(
                [
                    r["id"] + " | fixed SDXL",
                    "DA3 raw depth",
                    "DA2 raw depth",
                    "DA3 | 3D render",
                    "DA2 | 3D render",
                ]
            ):
                cv2.putText(
                    bar,
                    n,
                    (i * 220 + 5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (240, 239, 234),
                    1,
                    cv2.LINE_AA,
                )
            details.extend(
                [
                    bar,
                    np.hstack(
                        [
                            cv2.resize(im, (220, 124), interpolation=cv2.INTER_AREA)
                            for im in pieces
                        ]
                    ),
                ]
            )
    common = sum(r["common"] for r in pose_rows)
    result = {
        "reference_bank": original.OUT.name,
        "evaluation": len(inspection),
        "inspection_pixels": len(inspection) * cam.width * cam.height,
        "gaussians": {k: len(c) for k, c in scenes.items()},
        "support": {k: sum(r[k] for r in inspection) for k in ("DA3", "DA2", "both")},
        "rgb_common": common,
        "rgb_mae": {
            k: float(sum(r[k + "_sum_abs"] for r in pose_rows) / (3 * common))
            for k in roots
        },
        "placement": {
            n: {k: v.tolist() for k, v in rec.items()} for n, rec in placement.items()
        },
        "inspection": inspection,
        "by_reference": pose_rows,
    }
    result["pan_consistency"] = rotation_consistency()
    write_report(experiment.ROOT / "comparison.json", result)
    save_rgb(experiment.ROOT / "depth-comparison.png", np.vstack(details))
    print(result["support"], result["rgb_mae"], flush=True)


if __name__ == "__main__":
    evaluate()

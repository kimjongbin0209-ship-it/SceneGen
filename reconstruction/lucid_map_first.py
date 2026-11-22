"""Finish all map-conditioned 2D photographs before reconstructing any street geometry."""

import argparse

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_map as design
from . import lucid_world as lucid
from .bundle import digest
from .completion import save_rgb
from .keyframe_mask import optical_center
from .re10k import estimate_one
from .town_memory import Projection

OUT = lucid.OUT / "map-first"
FACADES = {
    "library": "octagonal limestone library observatory with a dark dome and narrow windows",
    "lighthouse": "single tall round stone lighthouse with a lantern on a rocky cape",
    "quay-warehouse": "limestone warehouse with broad timber doors",
    "customs-hall": "two-arched customs hall of pale limestone",
    "rope-store": "stone rope storehouse with coiled rope under its eaves",
    "harbor-house": "slate-roofed harbor house with timber shutters",
    "sailmaking-shed": "timber sailmaking shed with folded canvas",
}


def rotate(previous, cam):
    """Same optical center: direction alone fixes the exact image homography."""
    rgb = np.zeros((cam.height, cam.width, 3), np.uint8)
    depth = np.zeros((cam.height, cam.width), np.float32)
    confidence = np.zeros_like(depth)
    for old, image in previous:
        if not np.allclose(optical_center(cam), optical_center(old)):
            raise ValueError("Pan transport requires the same optical center")
        field = cam.rays() @ old.world_to_camera[:, :3].T
        pix = field @ old.intrinsic.T
        uv = pix[..., :2] / np.maximum(pix[..., 2:], 1e-6)
        x, y = uv[..., 0], uv[..., 1]
        distance = np.minimum.reduce([x, y, old.width - 1 - x, old.height - 1 - y])
        update = (field[..., 2] > 0) & (distance >= 2) & (distance > confidence)
        warped = cv2.remap(image, x.astype("f4"), y.astype("f4"), cv2.INTER_LINEAR)
        rgb[update] = warped[update]
        confidence[update] = distance[update]
    known = confidence > 0
    return Projection(rgb, depth, known.astype("f4"), known)


def inputs():
    rows, conditions, prompts = lucid.prepare()
    plan = patrol.read(design.PLAN)
    terms = {b["id"]: term for b, term, _ in design.landmarks(plan)}
    for r, (_, _, words, _original) in zip(rows, conditions, strict=True):
        target = r["target"]
        if target is None or target not in words:
            continue
        terms_here = ", ".join(
            terms[key] for key in words if key in terms and key != target
        )
        appearance = next(
            b.get("appearance", FACADES.get(target, term))
            for b, term, _ in design.landmarks(plan)
            if b["id"] == target
        )
        prompts[r["id"]] = (
            f"Street level photograph facing the {appearance}, ancient harbor quay and turquoise bay. Nearby {terms_here or 'stone paving'}. Warm afternoon, realistic facade, natural scale."
        )
    return rows, conditions, prompts


def paint():
    rows, conditions, prompts = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    lucid.record_checkpoints(OUT, include_control=False)
    shared = digest(lucid.OUT / "overview.png")
    model = None
    prior = {}
    records = []
    for i, (r, (map_view, regions, words, _)) in enumerate(
        zip(rows, conditions, strict=True)
    ):
        cam = patrol.camera(r["pose"])
        # Two cameras at different positions never exchange a pixel before the RGB bank is sealed.
        history = prior.setdefault(r["camera"], [])
        obs = rotate(history, cam)
        guide = (
            lucid.street_guide(obs, obs.supported, map_view) if history else map_view
        )
        folder = OUT / "frames" / r["id"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "reference.npz"
        seed = design.SEED + 700 + i
        if path.exists():
            with np.load(path) as f:
                if (
                    f["master"].item() != shared
                    or f["prompt"].item() != prompts[r["id"]]
                    or f["seed"] != seed
                    or not np.array_equal(guide, f["guide"])
                    or not np.array_equal(obs.supported, f["known"])
                    or not np.array_equal(r["pose"], f["pose"])
                ):
                    raise ValueError("Cached map-first input changed: " + r["id"])
                rgb = f["rgb"]
        else:
            baseline = lucid.OUT / "frames" / r["id"] / "frame.npz"
            rgb = None
            if baseline.exists():
                with np.load(baseline) as f:
                    if (
                        not obs.supported.any()
                        and not f["known"].any()
                        and f["prompt"].item() == prompts[r["id"]]
                        and np.array_equal(f["guide"], guide)
                        and f["master"].item() == shared
                        and f["seed"] == seed
                    ):
                        rgb = f["rgb"]
            if rgb is None:
                if model is None:
                    model = patrol.Painter(prompts)
                rgb, _ = model.image(
                    cam,
                    obs,
                    ~obs.supported,
                    guide,
                    {"prompts": prompts},
                    seed,
                    np.zeros((cam.height, cam.width, 4), "u1"),
                    prompt_key=r["id"],
                    regions=regions,
                    words=words,
                    map_initialization=True,
                    use_depth_control=False,
                )
            tmp = path.with_name("pending.npz")
            np.savez_compressed(
                tmp,
                rgb=rgb,
                guide=guide,
                known=obs.supported,
                pose=r["pose"],
                master=shared,
                seed=seed,
                prompt=prompts[r["id"]],
                K=cam.intrinsic,
                world_to_camera=cam.world_to_camera,
            )
            tmp.replace(path)
        if not np.array_equal(rgb[obs.supported], obs.rgb[obs.supported]):
            raise ValueError("Pan changed a shared image ray")
        history.append((cam, rgb))
        for name, image in [
            ("sdxl", rgb),
            ("map-projection", map_view),
            ("map-guide", guide),
            ("previous", obs.rgb),
        ]:
            save_rgb(folder / (name + ".png"), image)
        records.append(
            {
                **r,
                "seed": seed,
                "pan_pixels": int(obs.supported.sum()),
                "prior_3d_pixels": 0,
                "reference_sha256": digest(path),
            }
        )
        print(
            i + 1, "/", len(rows), r["id"], "pan", records[-1]["pan_pixels"], flush=True
        )
    bank = {"shared_overview": shared, "frames": records}
    manifest = OUT / "references.json"
    if not manifest.exists() or patrol.read(manifest) != bank:
        write_report(manifest, bank)
    print("complete 2D reference bank", len(records), flush=True)


def depth():
    import torch
    from depth_anything_3.api import DepthAnything3

    from .harbor_learned_preview import PUBLIC

    torch.set_num_threads(4)
    rows = patrol.read(OUT / "references.json")["frames"]
    if len(rows) != len(patrol.read(lucid.OUT / "cameras.json")["poses"]):
        raise ValueError("Incomplete 2D bank")
    model = (
        DepthAnything3.from_pretrained(
            str(PUBLIC / "DA3METRIC-LARGE"), local_files_only=True
        )
        .eval()
        .to("cpu")
    )
    for r in rows:
        folder = OUT / "frames" / r["id"]
        ref = folder / "reference.npz"
        if digest(ref) != r["reference_sha256"]:
            raise ValueError("Reference bank changed")
        dest = folder / "depth.npz"
        if dest.exists():
            with np.load(dest) as f:
                if f["input"].item() != r["reference_sha256"]:
                    raise ValueError("Depth input changed")
            continue
        cam = patrol.camera(r["pose"])
        with np.load(ref) as f:
            rgb = f["rgb"]
        raw, aux = estimate_one(model, rgb, cam, with_aux=True)
        sky = aux["sky"] > 0.5
        tmp = dest.with_name("depth.partial.npz")
        np.savez_compressed(tmp, raw=raw, sky=sky, input=r["reference_sha256"])
        tmp.replace(dest)
        save_rgb(
            folder / "raw-depth.png", lucid.preview_depth(np.where(sky, np.nan, raw))
        )
        print("depth", r["id"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("paint", "depth"))
    opt = p.parse_args()
    {"paint": paint, "depth": depth}[opt.stage]()

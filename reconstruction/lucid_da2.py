"""Frozen metric Depth Anything V2 on the same 62 harbor RGBs and four Hypersim scenes."""

import argparse
import shutil
from hashlib import file_digest, sha256

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import hypersim_fusion as bench
from . import lucid_depth_check as check
from . import lucid_map_first as refs
from . import lucid_world as lucid
from .bundle import digest
from .completion import save_rgb
from .harbor_learned_preview import PUBLIC
from .hypersim_visibility import view, visibility
from .lora_reconstruction import read_rgb
from .town_memory import Projection

ROOT = lucid.OUT / "map-first-da2"
BENCH = ROOT / "hypersim"


class MetricDepth:
    def __init__(self, domain, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device
        self.name = "Depth-Anything-V2-Metric-" + domain + "-Large-hf"
        folder = PUBLIC / ("DA2-Metric-" + domain + "-Large")
        self.processor = AutoImageProcessor.from_pretrained(
            folder, local_files_only=True, use_fast=False
        )
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(folder, local_files_only=True)
            .eval()
            .to(device)
        )
        if self.model.config.depth_estimation_type != "metric":
            raise ValueError("Expected metric model")
        torch.set_num_threads(4)
        with (folder / "model.safetensors").open("rb") as f:
            self.hash = file_digest(f, "sha256").hexdigest()
        meta = folder / ".cache/huggingface/download/model.safetensors.metadata"
        self.info = {
            "model": "depth-anything/" + self.name,
            "weights_sha256": self.hash,
            "revision": meta.read_text().splitlines()[0] if meta.is_file() else None,
            "processor_sha256": digest(folder / "preprocessor_config.json"),
            "max_depth_m": self.model.config.max_depth,
            "device": device,
            "precision": "float32",
        }
        print(self.info, flush=True)

    def estimate(self, rgb):
        import torch
        import torch.nn.functional as F

        batch = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            pred = self.model(**batch).predicted_depth[:, None].float().cpu()
            z = F.interpolate(
                pred, size=rgb.shape[:2], mode="bicubic", align_corners=False
            )[0, 0].numpy()
        if not np.isfinite(z).all() or not np.any(z > 0):
            raise ValueError("Invalid DA2 raw metric depth")
        return np.maximum(z, 0), list(batch.pixel_values.shape[-2:])


def shared_file(source, dest):
    if dest.exists():
        if digest(source) != digest(dest):
            raise ValueError("Immutable reference differs: " + str(source))
        return
    try:
        dest.hardlink_to(source)
    except OSError:
        shutil.copy2(source, dest)


def harbor(model):
    ROOT.mkdir(exist_ok=True)
    shared_file(refs.OUT / "references.json", ROOT / "references.json")
    rows = patrol.read(ROOT / "references.json")["frames"]
    inputs = []
    for i, r in enumerate(rows):
        source = refs.OUT / "frames" / r["id"]
        dest = ROOT / "frames" / r["id"]
        dest.mkdir(parents=True, exist_ok=True)
        for file in (
            "reference.npz",
            "sdxl.png",
            "map-projection.png",
            "map-guide.png",
            "previous.png",
        ):
            shared_file(source / file, dest / file)
        if digest(dest / "reference.npz") != r["reference_sha256"]:
            raise ValueError("Input RGB or camera mismatch")
        with np.load(source / "depth.npz") as fixed:
            sky = fixed["sky"]
            if fixed["input"].item() != r["reference_sha256"]:
                raise ValueError("DA3 validity mask input mismatch")
        path = dest / "depth.npz"
        if path.exists():
            with np.load(path) as f:
                if (
                    f["weights"].item() != model.hash
                    or f["input"].item() != r["reference_sha256"]
                    or not np.array_equal(f["sky"], sky)
                ):
                    raise ValueError("DA2 depth cache mismatch")
                z = f["raw"]
                shape = f["network_hw"].tolist()
        else:
            with np.load(dest / "reference.npz") as f:
                z, shape = model.estimate(f["rgb"])
            tmp = dest / "depth.partial.npz"
            np.savez_compressed(
                tmp,
                raw=z,
                sky=sky,
                input=r["reference_sha256"],
                weights=model.hash,
                network_hw=shape,
            )
            tmp.replace(path)
        save_rgb(dest / "raw-depth.png", lucid.preview_depth(np.where(sky, np.nan, z)))
        inputs.append(
            {
                "id": r["id"],
                "reference": r["reference_sha256"],
                "depth": digest(path),
                "network_hw": shape,
            }
        )
        print("DA2 harbor", i + 1, "/", len(rows), r["id"], flush=True)
    write_report(
        ROOT / "model.json",
        {
            **model.info,
            "sky": "frozen DA3 sky mask from the same RGB",
            "references": digest(ROOT / "references.json"),
            "frames": inputs,
        },
    )


def bench_depth(model, domain):
    dest = BENCH / domain
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        for _, scene, frame, folder in bench.rows(split):
            source = lucid.OUT / "hypersim-rgb" / f"{scene}-{frame:04}.npz"
            with np.load(source) as f:
                rgb = f["rgb"]
            bench.old_depth(split, scene, frame, rgb)
            edit = read_rgb(folder / "used-0.png")
            rh = sha256(rgb.tobytes()).hexdigest()
            eh = digest(folder / "used-0.png")
            path = dest / f"{scene}-{frame:04}.npz"
            if path.is_file():
                with np.load(path) as f:
                    if (
                        f["weights"].item() != model.hash
                        or f["source_rgb"].item() != rh
                        or f["edited_rgb"].item() != eh
                    ):
                        raise ValueError("Benchmark input changed")
                continue
            captured, shape = model.estimate(rgb)
            completed, other_shape = model.estimate(edit)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp,
                captured=captured,
                completed=completed,
                source_rgb=rh,
                edited_rgb=eh,
                weights=model.hash,
                network_hw=shape,
                edited_network_hw=other_shape,
            )
            tmp.replace(path)
            print("DA2 benchmark", domain, scene, frame, flush=True)
    write_report(dest / "model.json", model.info)


def score_bench():
    totals = {}
    methods = ("DA3", "DA2-Indoor", "DA2-Outdoor")
    for split in ("validation", "test"):
        for _, scene, frame, folder in bench.rows(split):
            src, _, target_file, _ = bench.cameras(scene, frame)
            with np.load(bench.FRAMES / scene / f"{frame:04}.npz") as f:
                _, _, sz = view(f, 0)
            with np.load(target_file) as f:
                cam, _, tz = view(f, 0)
            with np.load(lucid.OUT / "hypersim-rgb" / f"{scene}-{frame:04}.npz") as f:
                cap = {"DA3": bench.old_depth(split, scene, frame, f["rgb"])}
            with np.load(folder / "depth-0.npz") as f:
                if f["rgb_sha256"].item() != digest(folder / "used-0.png"):
                    raise ValueError("DA3 edited RGB changed")
                depth = {"DA3": f["z"] / f["scale"]}
            for name in methods[1:]:
                with np.load(
                    BENCH / name.split("-")[1] / f"{scene}-{frame:04}.npz"
                ) as f:
                    cap[name] = f["captured"]
                    depth[name] = f["completed"]
            with np.load(folder / "view-0.npz") as f:
                obs = Projection(
                    *(f[k] for k in ("rgb", "depth", "alpha", "supported"))
                )
                edit = f["edit"]
                known = obs.supported & ~edit
            _, _, hidden = visibility(src, sz, cam, tz)
            common_raw = np.logical_and.reduce(
                [np.isfinite(z) & (z > 0.1) & (z < 200) for z in depth.values()]
            )
            values = {}
            for n in methods:
                masked = np.where(common_raw, depth[n], np.nan)
                aligned, scaled, _ = lucid.align(masked, cam, obs, known, fallback=1.0)
                values[n] = {"raw": masked, "scaled": scaled, "boundary": aligned}
            common = hidden & edit & common_raw
            for vs in values.values():
                common &= np.isfinite(vs["boundary"]) & (vs["boundary"] > 0.1)
            common_cap = np.logical_and.reduce(
                [np.isfinite(z) & (z > 0.03) for z in cap.values()]
            )
            obj = totals.setdefault(
                scene,
                {
                    n: {
                        key: np.zeros(4)
                        for key in ("captured", "raw", "scaled", "boundary")
                    }
                    for n in methods
                },
            )
            for n in methods:
                obj[n]["captured"] += check.errors(cap[n], sz, common_cap)
                for key, z in values[n].items():
                    obj[n][key] += check.errors(z, tz, common)
    out = {
        s: {
            n: {key: check.summary(v) for key, v in group.items()}
            for n, group in by.items()
        }
        for s, by in totals.items()
    }
    write_report(BENCH / "comparison.json", out)
    print("paired Hypersim", list(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("harbor", "outdoor", "indoor", "bench-score"))
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = ap.parse_args()
    if args.action == "bench-score":
        score_bench()
    else:
        domain = "Outdoor" if args.action == "harbor" else args.action.title()
        model = MetricDepth(domain, args.device)
        if args.action in ("outdoor", "harbor"):
            harbor(model)
        if args.action != "harbor":
            bench_depth(model, domain)

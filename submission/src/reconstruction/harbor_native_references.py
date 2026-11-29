"""Generate full-resolution harbor references from noise and camera-projected map regions."""

import argparse
import fcntl
import gc
import json
import time

import cv2
import numpy as np
from PIL import Image

from . import harbor_camera_coverage as coverage
from . import harbor_map_patrol as patrol
from .bundle import digest
from .harbor_dense_capture import OUT as BANK
from .harbor_dense_capture import write_json
from .harbor_endpoint_capture import OUT as ENDPOINT
from .harbor_endpoint_capture import SOURCES
from .harbor_pose_sampling import checksum, sample_pose
from .lora import ADAPTER_FILE, activate_adapter
from .lora_reconstruction import read_rgb
from .lucid_map import map_inputs, street_condition

OUT = ENDPOINT / "native-references"
WIDTH, HEIGHT = 1536, 864
STEPS = 32
DETAIL = (
    "Architectural survey photograph, deep focus, hard afternoon sunlight, "
    "chiseled stone blocks, clear mortar joints, crisp timber grain on the doors, "
    "sharply defined eaves."
)


def reference_inputs(all_poses):
    plan = json.loads(coverage.PLAN.read_text())
    specs = []
    if all_poses:
        bank_manifest = json.loads((BANK / "cameras.json").read_text())
        rows = bank_manifest["rows"]
        if (
            bank_manifest["map"] != digest(coverage.PLAN)
            or len(rows) != 1024
            or len({tuple(r["pose"]) for r in rows}) != 1024
        ):
            raise ValueError("Map or 1024-camera schedule mismatch")
        # Only map-space region masks and tokens enter text-to-image sampling.
        # The placeholder guide returned by street_condition is discarded.
        overview = map_inputs(plan, [])[0]
        for r in rows:
            with np.load(BANK / "frames" / (r["id"] + ".npz")) as meta:
                if (
                    not np.array_equal(meta["pose"], r["pose"])
                    or int(meta["seed"]) != r["seed"]
                ):
                    raise ValueError(r["id"])
                prompt = str(meta["prompt"])
            target = (
                "quay-warehouse"
                if np.linalg.norm(np.array(r["pose"][:2]) - [2.5, 10.5]) < 6
                else None
            )
            specs.append((r["id"], r["pose"], target, prompt, r["seed"]))
    else:
        overview = read_rgb(coverage.BASE / "overview.png")
        for i, name in enumerate(SOURCES):
            with np.load(BANK / "frames" / (name + ".npz")) as f:
                pose = f["pose"].tolist()
            _, _, _, prompt = street_condition(
                patrol.camera(pose), plan, overview, "quay-warehouse"
            )
            specs.append(
                (name, pose, "quay-warehouse", prompt + " " + DETAIL, 851400 + i)
            )
    negative = (
        plan["prompts"]["negative"]
        if all_poses
        else plan["prompts"]["negative"]
        + ", shallow depth of field, soft focus, motion blur"
    )
    session = {
        "width": WIDTH,
        "height": HEIGHT,
        "steps": STEPS,
        "guidance": 6.0,
        "scheduler": "DPM++ 2M Karras",
        "regional_strength": 2.5,
        "regional_steps": 11,
        "negative": negative,
        "plan_sha256": digest(coverage.PLAN),
        "adapter_sha256": digest(patrol.bench.ADAPTER / ADAPTER_FILE),
        "poses": [
            {"id": n, "pose": p, "seed": seed, "prompt": prompt}
            for n, p, _, prompt, seed in specs
        ],
    }
    return plan, overview, specs, session


def generate(all_poses=False, limit=None):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    if not torch.backends.mps.is_available():
        raise RuntimeError("The local SDXL run requires Metal.")
    destination = BANK / "pose-references-1536" if all_poses else OUT
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination / "generation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan, overview, specs, session = reference_inputs(all_poses)
    negative = session["negative"]
    if all_poses:
        manifest = destination / "poses.json"
        if manifest.exists() and json.loads(manifest.read_text()) != session:
            raise ValueError("Native reference inputs changed")
        if not manifest.exists():
            write_json(manifest, session)
        signature = digest(manifest)
        if limit is not None:
            specs = specs[:limit]
    else:
        signature = None
    model = patrol.PUBLIC / "sdxl-base-1.0"
    pipe = StableDiffusionXLPipeline.from_pretrained(
        str(model),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, patrol.bench.ADAPTER)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        use_karras_sigmas=True,
    )
    torch.set_num_threads(3)
    pipe.to("mps")
    pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)
    keys = (
        "prompt_embeds",
        "negative_prompt_embeds",
        "pooled_prompt_embeds",
        "negative_pooled_prompt_embeds",
    )
    with torch.inference_mode():
        embeddings = {
            text: dict(
                zip(
                    keys,
                    pipe.encode_prompt(
                        prompt=text, negative_prompt=negative, device="mps"
                    ),
                    strict=True,
                )
            )
            for text in dict.fromkeys(spec[3] for spec in specs)
        }
    pipe.text_encoder = pipe.text_encoder_2 = None
    gc.collect()
    torch.mps.empty_cache()
    for i, (name, pose, target, prompt, seed) in enumerate(specs):
        path = destination / (name + ".png")
        record = destination / (name + ".json")
        if all_poses and record.exists():
            previous = json.loads(record.read_text())
            if (
                previous["manifest_sha256"] != signature
                or previous["pose"] != pose
                or previous["sha256"] != digest(path)
            ):
                raise ValueError("Stale native reference " + name)
            continue
        _, masks, words, condition_prompt = street_condition(
            patrol.camera(pose), plan, overview, target
        )
        if all_poses and condition_prompt != prompt:
            raise ValueError("Pose prompt changed " + name)
        conditioning = embeddings[prompt]
        start = time.monotonic()
        img, calls = sample_pose(
            pipe, conditioning, prompt, seed, masks, words, session
        )
        tmp = destination / (name + ".partial.png")
        img.save(tmp)
        tmp.replace(path)
        np.savez_compressed(destination / (name + "-regions.npz"), **masks)
        write_json(
            record,
            {
                **({"manifest_sha256": signature} if all_poses else {}),
                "model": model.name,
                "adapter_sha256": digest(patrol.bench.ADAPTER / ADAPTER_FILE),
                "plan_sha256": digest(coverage.PLAN),
                "pose": pose,
                "seed": seed,
                "size": list(img.size),
                "prompt": prompt,
                "negative": negative,
                "steps": STEPS,
                "cfg": 6.0,
                "scheduler": "DPM++ 2M Karras",
                "initial_latent": "random noise",
                "source_rgb_used": False,
                "postprocessing": False,
                "region_tokens": words,
                "regional_strength": 2.5,
                "regional_steps": 11,
                "active_attention_calls": calls,
                "sha256": digest(path),
            },
        )
        print(
            f"{i + 1}/{len(specs)} {name} {img.size} {time.monotonic() - start:.1f}s",
            flush=True,
        )
        torch.mps.empty_cache()

    if all_poses and len(specs) == len(session["poses"]):
        hashes = [
            json.loads((destination / (r["id"] + ".json")).read_text())["sha256"]
            for r in session["poses"]
        ]
        if len(set(hashes)) != len(session["poses"]):
            raise ValueError("Repeated native images")
        write_json(
            destination / "complete.json",
            {
                "manifest_sha256": signature,
                "count": len(hashes),
                "unique_rgb_files": len(set(hashes)),
                "size": [WIDTH, HEIGHT],
            },
        )


def prepare_portable(destination):
    """Export only the pose, regional maps and sampling settings for a remote GPU."""
    plan, overview, specs, schedule = reference_inputs(all_poses=True)
    regions = destination / "regions"
    regions.mkdir(exist_ok=True, parents=True)
    write_json(destination / "poses.json", schedule)
    files = {}
    for name, loc, target, expected_prompt, _ in specs:
        _, masks, words, prompt = street_condition(
            patrol.camera(loc), plan, overview, target
        )
        if expected_prompt != prompt:
            raise ValueError("Camera prompt changed")
        f = regions / (name + ".npz")
        np.savez_compressed(f, **masks)
        files[name] = {"sha256": digest(f), "words": words}
    model = patrol.PUBLIC / "sdxl-base-1.0"
    paths = [
        model / "model_index.json",
        *model.glob("*/*.fp16.safetensors"),
        *model.glob("*/config.json"),
        *model.glob("scheduler/*.json"),
        *model.glob("tokenizer*/*.json"),
        *model.glob("tokenizer*/*.txt"),
    ]
    write_json(
        destination / "conditions.json",
        {
            "manifest_sha256": digest(destination / "poses.json"),
            "base_files": {
                str(p.relative_to(model)): checksum(p) for p in sorted(set(paths))
            },
            "poses": files,
        },
    )


def compare():
    from PIL import ImageDraw

    cols = (
        (ENDPOINT / "high", "-reference.png", "Previous 1280 x 720"),
        (OUT, ".png", "Native SDXL 1536 x 864"),
    )
    canvas = Image.new("RGB", (1024, 660), "#faf9f5")
    draw = ImageDraw.Draw(canvas)
    metrics = {}
    for i, name in enumerate(SOURCES):
        metrics[name] = {}
        for j, (root, suffix, title) in enumerate(cols):
            with Image.open(root / (name + suffix)) as im:
                rgb = im.convert("RGB")
            x, y = 512 * j, 330 * i
            draw.text((x + 10, y + 9), name + "   |   " + title, fill="#1c2927")
            canvas.paste(
                rgb.resize((504, 284), Image.Resampling.LANCZOS), (x + 4, y + 34)
            )
            # Same display grid and camera-derived warehouse region for both resolutions.
            display = np.asarray(rgb.resize((1280, 720), Image.Resampling.LANCZOS))
            gray = cv2.cvtColor(display, cv2.COLOR_RGB2GRAY)
            with np.load(OUT / (name + "-regions.npz")) as f:
                roi = (
                    cv2.resize(
                        f["quay-warehouse"], (1280, 720), interpolation=cv2.INTER_LINEAR
                    )
                    > 0.5
                )
            grad = np.hypot(
                cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            )
            metrics[name][title] = round(float(np.percentile(grad[roi], 90)), 2)
    canvas.save(OUT / "comparison.jpg", quality=94)
    write_json(
        OUT / "comparison.json",
        {
            "metric": "P90 Sobel gradient within projected warehouse heat > 0.5, evaluated at 1280x720; independent compositions",
            "values": metrics,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--all-poses",
        action="store_true",
        help="Generate native RGB references for the existing 128 × 8 dense camera schedule.",
    )
    p.add_argument(
        "--limit",
        type=int,
        help="Process a prefix of the dense schedule; completed poses are verified on resume.",
    )
    from pathlib import Path

    p.add_argument(
        "--prepare-portable",
        type=Path,
        help="Export the dense pose manifest, mask inputs and base-weight fingerprints for CUDA replay.",
    )
    args = p.parse_args()
    if args.prepare_portable:
        prepare_portable(args.prepare_portable)
        raise SystemExit
    if args.limit is not None and (not args.all_poses or not 1 <= args.limit <= 1024):
        p.error("--limit requires --all-poses and a value between 1 and 1024")
    generate(args.all_poses, args.limit)
    if not args.all_poses:
        from .harbor_endpoint_report import gallery

        compare()
        gallery()

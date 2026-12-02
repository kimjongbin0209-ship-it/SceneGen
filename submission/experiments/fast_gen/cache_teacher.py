"""Record the actual shared 19-step SDXL states for the approved text-and-seed split."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import smoothstep
from reconstruction.scene_io import checksum, write_record
from stage import instrument
import synchronized_scene as native


POSITIONS = (0, 6, 12, 17, 19)
MIDDLE = (2, 8, 14, 18)


@contextmanager
def observe_inputs(pipe, tensors):
    encode, prompt = pipe.vae.encode, pipe.encode_prompt

    def capture_encode(*args, **kwargs):
        output = encode(*args, **kwargs)
        tensors["guide"] = (output.latent_dist.mode() * pipe.vae.config.scaling_factor).float().cpu()
        return output

    def capture_prompt(*args, **kwargs):
        positive, negative, pooled, pooled_negative = output = prompt(*args, **kwargs)
        tensors["embedding"] = torch.cat((negative, positive)).cpu()
        tensors["pooled"] = torch.cat((pooled_negative, pooled)).cpu()
        return output

    pipe.vae.encode, pipe.encode_prompt = capture_encode, capture_prompt
    try:
        yield
    finally:
        pipe.vae.encode, pipe.encode_prompt = encode, prompt


def cache_sample(pipe, row, settings, anchor_dtype, folder):
    start = perf_counter()
    scene = settings["build"] | row
    cfg = settings["synchronization"] | {"seed": row["outpaint_seed"]}
    pipe.vae.disable_tiling()
    pipe.vae.to(dtype=anchor_dtype)
    anchor = native.sample(pipe, scene, row["seed"])
    anchor_end = perf_counter()
    width, height = cfg["size_px"]
    guide, exact, distance, _ = native.panorama_input(anchor, width, height, cfg["context_rim_px"])
    scale = pipe.vae_scale_factor
    states, middle, tensors = {}, {}, {}

    def trace(index, state, epsilon, previous):
        if index in POSITIONS or index in MIDDLE:
            states[index] = state.float().cpu()
        if index in MIDDLE:
            middle[index] = epsilon.float().cpu()
        if index == 18:
            states[19] = previous.float().cpu()

    folder.mkdir(parents=True, exist_ok=True)
    with observe_inputs(pipe, tensors), instrument(native, 19, folder, trace_step=trace):
        raw, _ = native.outpaint(pipe, scene, cfg, guide, exact)
    elapsed = perf_counter() - start
    expected = sorted(set(POSITIONS + MIDDLE))
    if sorted(states) != expected or sorted(middle) != list(MIDDLE):
        raise ValueError("The native teacher did not visit all required indices.")
    edit = F.max_pool2d(torch.from_numpy((~exact).astype("f4"))[None, None], scale, scale) > 0
    states[19] = torch.where(edit, states[19], tensors["guide"])
    tensors["edit"] = edit
    tensors["noise"] = torch.randn(tensors["guide"].shape,
                                   generator=torch.Generator("cpu").manual_seed(cfg["seed"]), dtype=torch.float32)
    tensors.update({f"state_{key}": value for key, value in states.items()})
    tensors.update({f"velocity_{key}": value for key, value in middle.items()})
    schedule = json.loads((folder / "schedule.json").read_text())
    if not torch.equal(tensors["state_0"], tensors["guide"] + schedule["start_sigma"] * tensors["noise"]):
        raise ValueError("The cache did not reproduce the teacher's starting latent.")
    retain = smoothstep((distance - cfg["context_rim_px"] + 18.) / 23.)
    panorama = np.rint(retain[..., None] * guide + (1. - retain[..., None]) * raw).astype("u1")
    Image.fromarray(anchor).save(folder / "anchor.png")
    Image.fromarray(panorama).save(folder / "panorama.png")
    cache = folder / "teacher.safetensors"
    save_file({key: tensor.contiguous() for key, tensor in tensors.items()}, str(cache))
    return {
        "id": row["id"], "split": row["split"], "family": row["family"],
        "anchor_seed": row["seed"], "outpaint_seed": cfg["seed"], "positions": POSITIONS, "middle": MIDDLE,
        "anchor_seconds": anchor_end - start, "rollout_seconds": elapsed,
        "tile_px": cfg["tile_px"], "resolution_px": cfg["size_px"], "vae_scale": scale,
        "schedule": schedule, "cache_sha256": checksum(cache), "panorama_sha256": checksum(folder / "panorama.png"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "settings", "sdxl", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    start = perf_counter()
    settings = json.loads(args.settings.read_text())
    manifest = json.loads(args.manifest.read_text())
    examples = manifest["examples"][:args.limit]
    records, pending = [], []
    for row in examples:
        folder = args.output / row["id"]
        record_path = folder / "record.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if checksum(folder / "teacher.safetensors") != record["cache_sha256"]:
                raise ValueError(f"Changed teacher cache: {folder}")
            records.append(record)
        else:
            pending.append(row)
    torch.set_num_threads(4)
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        if pending:
            with meter.measure("load_teacher"):
                pipe = native.load_pipeline(args.sdxl, "cuda")
                anchor_dtype = pipe.vae.dtype
            for row in pending:
                folder = args.output / row["id"]
                with meter.measure(row["id"]):
                    record = cache_sample(pipe, row, settings, anchor_dtype, folder)
                write_record(folder / "record.json", record)
                records.append(record)
                print(f"{len(records)}/{len(examples)} {row['id']} teacher {record['rollout_seconds']:.2f}s", flush=True)
    write_record(args.output / "cache-report.json", {
        "manifest_sha256": checksum(args.manifest), "records": records, "invocation_seconds": perf_counter() - start,
        "rollout_seconds": sum(row["rollout_seconds"] for row in records), "memory": meter.report(),
    })


if __name__ == "__main__":
    main()

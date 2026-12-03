"""Verify the trained jump and the shared native Euler suffix on KCLOUD."""

import argparse
import gc
from pathlib import Path

from diffusers import UNet2DConditionModel
import numpy as np
import torch

from cache_teacher import POSITIONS
from compare_steps import read, rgb
from distill_lora import load_for_inference
from probe_schedules import check_grid, masks
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget
from reconstruction.masks import smoothstep
from reconstruction.scene_io import checksum, write_record
from stage import digest, instrument
import synchronized_scene as native
from train_distillation import SharedPrediction, load_examples


HANDOFF = POSITIONS[2]
GRIDS = {"a": POSITIONS[:-1], "b": POSITIONS[:1] + POSITIONS[2:-1]}


def forward_jump(sdxl, adapter, record, tensors):
    unet = UNet2DConditionModel.from_pretrained(
        sdxl, subfolder="unet", variant="fp16", local_files_only=True, torch_dtype=torch.float16,
    ).to("cuda")
    load_for_inference(unet, adapter)
    model = SharedPrediction(unet, record, tensors, "joint")
    start = model.state(0)
    clean = model.predict_clean(start, 0, "student")
    return model.advance(start, (start - clean) / model.sigmas[0], 0, HANDOFF).cpu()


def verify_route(args, record, tensors, scene, cfg, anchor, meter, case, expected):
    grid = GRIDS[case]
    route = grid + (POSITIONS[-1],)
    handoff = tensors[f"state_{HANDOFF}"].to("cuda")
    terminal = tensors[f"state_{POSITIONS[-1]}"].to("cuda")
    edit = tensors["edit"].to("cuda")
    guide, exact, distance, _, _, _ = masks(anchor, cfg)
    saved = args.output / case
    saved.mkdir(parents=True, exist_ok=True)
    states, metrics = {}, {}

    def trace(step, sample, _epsilon, previous):
        index, following = route[step:step + 2]
        states[str(index)] = digest(sample.cpu().numpy())
        if following == HANDOFF:
            if expected is not None:
                actual = torch.where(edit, previous, handoff).cpu()
                metrics["train_inference_max_abs_at_12"] = float((actual - expected).abs().max())
                torch.testing.assert_close(actual, expected, rtol=0, atol=2e-5)
            previous.copy_(handoff)
        elif following == POSITIONS[-1]:
            states[str(following)] = digest(torch.where(edit, previous, terminal).cpu().numpy())

    with meter.measure(f"native_euler_{case}"):
        pipe = native.load_pipeline(args.sdxl, "cuda")
        with instrument(native, len(grid), saved, teacher_indices=list(grid), adapter=args.endpoint,
                        prefix_adapter=args.prefix if case == "b" else None, trace_step=trace,
                        capture_index=HANDOFF):
            raw, _ = native.outpaint(pipe, scene, cfg, guide, exact)
    schedule = read(saved / "schedule.json")
    check_grid(schedule, record["schedule"], grid)
    rim = cfg["context_rim_px"]
    retain = smoothstep((distance - rim + 18.) / 23.)[..., None]
    canvas = np.rint(retain * guide + (1. - retain) * raw).astype("u1")
    core = distance >= rim + 5
    if (states["0"] != digest(tensors["state_0"].numpy())
            or states[str(HANDOFF)] != digest(tensors[f"state_{HANDOFF}"].numpy())
            or not np.array_equal(canvas[core], guide[core])):
        raise ValueError("The preflight changed the start, the inserted teacher state, or the anchor core.")
    return metrics | {"schedule": schedule, "state_sha256": states, "panorama_sha256": digest(canvas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "sdxl", "cache", "manifest", "endpoint", "prefix", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows, manifest = load_examples(args.cache, "dev")
    if manifest != checksum(args.manifest) or len(rows) != 8:
        raise ValueError("The preflight needs the fixed team development split.")
    record, tensors = rows[0]
    example = next(row for row in read(args.manifest)["examples"] if row["id"] == record["id"])
    settings = read(args.source / "inputs" / "unified-scene.json")
    scene = settings["build"] | example
    cfg = settings["synchronization"] | {"seed": record["outpaint_seed"]}
    anchor = rgb(args.cache / record["id"] / "anchor.png")
    with MemoryBudget(BUDGET_BYTES) as meter, torch.inference_mode():
        with meter.measure("training_forward"):
            expected = forward_jump(args.sdxl, args.prefix, record, tensors)
        gc.collect()
        torch.cuda.empty_cache()
        a = verify_route(args, record, tensors, scene, cfg, anchor, meter, "a", None)
        gc.collect()
        torch.cuda.empty_cache()
        b = verify_route(args, record, tensors, scene, cfg, anchor, meter, "b", expected)
    if (any(a["state_sha256"][str(index)] != b["state_sha256"][str(index)] for index in POSITIONS[2:])
            or a["panorama_sha256"] != b["panorama_sha256"]
            or a["schedule"]["adapter_sha256"] != b["schedule"]["adapter_sha256"]
            or b["schedule"]["prefix_adapter_sha256"] != checksum(args.prefix)):
        raise ValueError("The two suffixes differ when given the same T12.")
    write_record(args.output / "parity.json", {
        "scene": record["id"], "manifest_sha256": manifest, "a": a, "b": b, "vram": meter.report(),
    })
    print(f"Prefix parity at {record['id']}, max abs difference {b['train_inference_max_abs_at_12']:.8g}; "
          "same T12 gives identical suffix states and panorama", flush=True)


if __name__ == "__main__":
    main()

"""Check paired conditions and score the LCM study on the three final scenes."""

import argparse
from pathlib import Path

from diffusers import DDPMScheduler
import torch

from compare_distillation import LABELS, REPORT_KEYS, SCENES, STEPS, check_conditions, measure_scene, summarize
from compare_steps import read
from lcm_sampling import distilled_grid
from probe_schedules import PAIRED_INPUTS, reference
from reconstruction.cuda import BUDGET_BYTES, MemoryBudget, Renderer
from reconstruction.rendering import sheet
from reconstruction.scene_io import checksum, write_record


BASELINES = ("teacher", "karras12", "endpoint", "consistency")
LCM_CASES = ("lcm-matched", "lcm-mse", "lcm-huber")
CASES = BASELINES + LCM_CASES
CASE_LABELS = LABELS | {
    "consistency": "4 | Prior LoRA + Euler",
    "lcm-matched": "4 | Prior LoRA + LCM",
    "lcm-mse": "4 | Team LCM MSE",
    "lcm-huber": "4 | Team LCM Pseudo-Huber",
}
BANKS = (0, 1, 2)
GUIDE_INPUTS = tuple(key for key in PAIRED_INPUTS if key not in {"guidance", "first_crop_unet_inputs_sha256"})


def load_training(args):
    roots = {case: args.previous / "train" / case for case in ("endpoint", "consistency")}
    roots.update({f"lcm-{loss}": args.batch / "train" / loss for loss in ("mse", "huber")})
    fork_sha = checksum(roots["lcm-mse"] / "fork.pt")
    records = {}
    for case, directory in roots.items():
        record = read(directory / "training.json")
        start = 400 if case == "lcm-huber" else 0
        if (record["status"] != "completed" or record["settings"]["updates"] != 500
                or record["start_step"] != start or len(record["updates"]) != 500 - start
                or record["adapter_sha256"] != checksum(directory / "adapter.safetensors")):
            raise ValueError(f"Incomplete or changed training record for {case}.")
        if start and record["settings"]["phase_start_sha256"] != fork_sha:
            raise ValueError("Pseudo-Huber did not resume the common 400-update MSE checkpoint.")
        records[case] = record
    records["lcm-matched"] = records["consistency"]
    return records


def paired_runs(args, scene, bank):
    roots = {case: args.previous / "inference" / case for case in BASELINES}
    roots["teacher"] = args.previous / "teacher-replay"
    roots["consistency"] = args.batch / "inference" / "consistency"
    roots.update({case: args.batch / "inference" / f"{case}-{bank}" for case in LCM_CASES})
    dirs = {case: reference(root, scene, STEPS.get(case, 4)) for case, root in roots.items()}
    captures = {case: (read(path / "report.json"), read(path / "schedule.json"),
                       read(path.parent / "timing.json")) for case, path in dirs.items()}
    return dirs, captures


def check_lcm(scene, captures, adapters, alphas, bank):
    check_conditions(scene, {case: captures[case] for case in BASELINES}, adapters)
    ref_report, ref, _ = captures["consistency"]
    expected_times, expected_sigmas = distilled_grid(alphas, ref["start_timestep"], ref["start_sigma"])
    for case in LCM_CASES:
        report, schedule, timing = captures[case]
        same = case == "lcm-matched"
        solver = "lcm-matched" if same else "lcm-distilled"
        pairs = PAIRED_INPUTS if same else GUIDE_INPUTS
        if any(report[key] != ref_report[key] for key in REPORT_KEYS) or any(schedule[key] != ref[key] for key in pairs):
            raise ValueError(f"{scene} {case} changed the paired scene inputs.")
        if (timing["exit_code"] != 0 or timing["steps"] != 4 or timing["depth_backend"] != "da2"
                or timing["solver"] != solver or schedule["solver"] != solver
                or schedule["adapter_sha256"] != adapters[case]["adapter_sha256"]):
            raise ValueError(f"{scene} {case} has an unexpected solver or adapter.")
        if (len(report["frames"]) != 97 or schedule["lcm_updates"] != 4
                or schedule["unet_calls"] != 8 or schedule["anchor_unet_calls"] != 33
                or schedule["condition_samples"] != (16 if same else 8)
                or schedule["total_unet_calls"] != 41 or schedule["renoise_bank"] != bank
                or len(set(schedule["renoise_sha256"])) != 3):
            raise ValueError(f"{scene} {case} has an unexpected call count or re-noise bank.")
        expect_t = ref["active_timesteps"] if same else expected_times
        expect_s = ref["active_sigmas"] if same else expected_sigmas + [0.0]
        if schedule["active_sigmas"] != expect_s or schedule["active_timesteps"] != expect_t:
            raise ValueError(f"{scene} {case} used an unexpected actual noise grid.")
        if not same and (schedule["guidance"] != 1.0
                         or schedule["renoise_sha256"] != captures["lcm-matched"][1]["renoise_sha256"]):
            raise ValueError(f"{scene} {case} did not use the paired noises and single-condition student.")
    return captures["lcm-matched"][1]["renoise_sha256"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdxl", "batch", "previous", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    alphas = DDPMScheduler.from_pretrained(args.sdxl, subfolder="scheduler",
                                           local_files_only=True).alphas_cumprod
    data = read(args.source / "inputs" / "unified-scene.json")
    adapters = load_training(args)
    renderer = Renderer(160)
    results, panels = {}, []
    with MemoryBudget(BUDGET_BYTES), torch.inference_mode():
        for scene in SCENES:
            hashes = set()
            for bank in BANKS:
                dirs, captures = paired_runs(args, scene, bank)
                hashes.add(check_lcm(scene, captures, adapters, alphas, bank))
                output = args.output / scene if bank == 0 else args.output / scene / f"bank-{bank}"
                results[f"{scene}/bank-{bank}"], overview = measure_scene(
                    scene, data, dirs, captures, renderer, output, args.revision, CASE_LABELS, pictures=bank == 0,
                    paired_inputs=GUIDE_INPUTS,
                )
                panels.extend(overview)
            if len(hashes) != len(BANKS):
                raise ValueError(f"{scene} repeats a supposedly independent re-noise bank.")
            print(f"Verified and evaluated {scene} across {len(BANKS)} re-noise banks", flush=True)
    sheet(panels, args.output / "panorama-overview.jpg", columns=len(CASES), cell=(550, 242))
    write_record(args.output / "summary.json", {
        "scene_order": SCENES, "renoise_banks": BANKS, "case_order": CASES, "source_revision": args.revision,
        "all_conditions_paired_inputs": GUIDE_INPUTS, "matched_sampler_paired_inputs": PAIRED_INPUTS,
        "conditions": summarize(results, CASES, adapters),
    })


if __name__ == "__main__":
    main()

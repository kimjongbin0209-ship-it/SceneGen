"""Set the shared Euler schedule while executing the original synchronized generator."""

from functools import wraps
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def fixed_start_scheduler(native, original_steps, strength, stats):
    """Keep the original strength slice and replace its active Karras tail."""

    class FixedStartEuler(native):
        def set_timesteps(self, num_inference_steps=None, device=None):
            super().set_timesteps(original_steps, device=device)
            begin = original_steps - round(original_steps * strength)
            head, tail = float(self.sigmas[begin]), float(self.sigmas[-2])
            first_t = self.timesteps[begin].clone()
            last_t = self.timesteps[-1].clone()
            terminal = float(self.sigmas[-1])
            if num_inference_steps != original_steps:
                active = round(num_inference_steps * strength)
                skip = num_inference_steps - active
                left = np.linspace(float(self.sigmas[0]) ** (1 / 7), head ** (1 / 7), skip, endpoint=False)
                right = np.linspace(head ** (1 / 7), tail ** (1 / 7), active)
                sigmas = np.append(np.concatenate((left, right)) ** 7, terminal).astype("f4")
                sigmas[skip], sigmas[-2] = head, tail
                super().set_timesteps(device=device, sigmas=sigmas)
                self.timesteps[skip], self.timesteps[-1] = first_t, last_t
            return None

        def set_begin_index(self, begin_index=0):
            super().set_begin_index(begin_index)
            stats.update(start_sigma=float(self.sigmas[begin_index]),
                         terminal_sigma=float(self.sigmas[-1]),
                         last_denoise_sigma=float(self.sigmas[-2]),
                         start_timestep=float(self.timesteps[begin_index]),
                         active_sigmas=self.sigmas[begin_index:].tolist(),
                         active_timesteps=self.timesteps[begin_index:].tolist())

    return FixedStartEuler


def instrument(stage, steps, output):
    import torch

    native = stage.outpaint
    native_sample = stage.sample
    native_scheduler = stage.EulerDiscreteScheduler
    anchor_calls = 0

    @wraps(native_sample)
    def sample(pipe, *args, **kwargs):
        def count_anchor(_module, _args):
            nonlocal anchor_calls
            anchor_calls += 1

        hook = pipe.unet.register_forward_pre_hook(count_anchor)
        try:
            return native_sample(pipe, *args, **kwargs)
        finally:
            hook.remove()

    @wraps(native)
    def outpaint(pipe, scene, settings, guide, exact):
        strength = settings["strength"]
        nominal = round(steps / strength)
        if round(nominal * strength) != steps:
            raise ValueError(f"The native strength {strength} cannot slice to {steps} steps.")
        height, width = exact.shape
        scale = pipe.vae_scale_factor
        shape = (1, pipe.vae.config.latent_channels, height // scale, width // scale)
        noise = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(settings["seed"]),
                            dtype=torch.float32)
        stats = {
            "nominal_steps": nominal, "effective_steps": steps, "unet_calls": 0, "seed": settings["seed"],
            "anchor_unet_calls": anchor_calls,
            "strength": strength, "guidance": settings["guidance"], "tile_px": settings["tile_px"],
            "guide_sha256": digest(guide), "protected_mask_sha256": digest(exact),
            "protected_pixels": int(exact.sum()), "initial_noise_sha256": digest(noise.numpy()),
            "first_crop_unet_inputs_sha256": [],
        }

        def count(_module, args):
            stats["unet_calls"] += 1
            if stats["unet_calls"] <= 2:
                stats["first_crop_unet_inputs_sha256"].append(digest(args[0].detach().cpu().numpy()))

        hook = pipe.unet.register_forward_pre_hook(count)
        stage.EulerDiscreteScheduler = fixed_start_scheduler(native_scheduler, settings["steps"], strength, stats)
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start = perf_counter()
        try:
            gpu_start.record()
            rgb, summary = native(pipe, scene, settings | {"steps": nominal}, guide, exact)
            gpu_end.record()
            torch.cuda.synchronize()
            stats["outpaint_seconds"] = perf_counter() - start
            stats["outpaint_cuda_elapsed_seconds"] = gpu_start.elapsed_time(gpu_end) / 1000
        finally:
            hook.remove()
            stage.EulerDiscreteScheduler = native_scheduler
        if summary["steps"] != steps or stats["unet_calls"] != steps * 2:
            raise RuntimeError(f"The native shared denoiser did not run {steps} updates and {steps * 2} calls.")
        stats["total_unet_calls"] = anchor_calls + stats["unet_calls"]
        np.save(output / "protected-mask.npy", exact, allow_pickle=False)
        (output / "schedule.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Shared panorama: {steps} updates, {stats['unet_calls']} U-Net calls, "
              f"{stats['outpaint_seconds']:.2f}s", flush=True)
        return rgb, summary

    stage.sample = sample
    stage.outpaint = outpaint


def use_da3_depth(stage):
    from da3_depth import CameraConditionedDA3

    input_file = Path(sys.argv[sys.argv.index("--input") + 1])
    recipe = json.loads(input_file.read_text(encoding="utf-8"))
    anchor_size = recipe["build"]["size_px"]
    pano_camera_config = {
        "reference_size_px": anchor_size,
        "size_px": recipe["synchronization"]["size_px"],
    }
    cameras = (stage.camera_at(0, 0, 0, size=tuple(anchor_size)),
               stage.panorama_camera((0, 0, 0), pano_camera_config))

    def load_depth(_domain, device, folder, *, size):
        return CameraConditionedDA3(folder, device, cameras)

    stage.MetricDepth = load_depth


def main():
    bootstrap = os.environ.get("CREATIVEGEN_CUDA_BOOTSTRAP")
    if bootstrap and sys.argv[1] != "--dispatch":
        os.execv(sys.executable, [sys.executable, "-u", bootstrap, __file__, "--dispatch", *sys.argv[1:]])
    if sys.argv[1] == "--dispatch":
        del sys.argv[1]
    sys.argv = sys.argv[1:]
    target = Path(sys.argv[0])
    if target.stem != "synchronized_scene":
        runpy.run_path(str(target), run_name="__main__")
        return
    stage = importlib.import_module(target.stem)
    if Path(stage.__file__).resolve() != target.resolve():
        raise RuntimeError(f"Imported a different synchronized scene generator than {target}.")
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    instrument(stage, int(os.environ["CREATIVEGEN_SYNC_STEPS"]), output)
    if os.environ.get("CREATIVEGEN_DEPTH_BACKEND", "da2") == "da3":
        use_da3_depth(stage)
    stage.main()


if __name__ == "__main__":
    main()

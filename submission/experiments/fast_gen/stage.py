"""Instrument the shared sampler while executing the original synchronized generator."""

from contextlib import contextmanager
from functools import wraps
import hashlib
import importlib
import json
from math import prod
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np


TEACHER_STEPS = 19
LCM_SOLVERS = ("lcm-matched", "lcm-distilled", "lcm-wider")


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def fixed_start_scheduler(native, original_steps, strength, stats, teacher_indices, solver, trace_step=None,
                          input_latents=None, restart=None):
    """Keep the original strength slice and replace its active Karras tail."""

    import torch

    class FixedStartScheduler(native):
        def set_karras_timesteps(self, num_inference_steps, device):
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

        def set_timesteps(self, num_inference_steps=None, device=None):
            if teacher_indices is None:
                self.set_karras_timesteps(num_inference_steps, device)
            else:
                teacher_nominal = round(TEACHER_STEPS / strength)
                self.set_karras_timesteps(teacher_nominal, device)
                teacher_begin = teacher_nominal - TEACHER_STEPS
                selected = [teacher_begin + index for index in teacher_indices]
                skip = num_inference_steps - len(selected)
                self.sigmas = torch.cat((self.sigmas[:skip], self.sigmas[selected], self.sigmas[-1:]))
                self.timesteps = torch.cat((self.timesteps[:skip], self.timesteps[selected]))
                self.num_inference_steps = num_inference_steps
            self.dpm = None
            self.restart_clean = None
            if solver == "dpmpp-2m":
                self.dpm = dpm_on_euler_grid(self, device, stats)

        def set_begin_index(self, begin_index=0):
            super().set_begin_index(begin_index)
            if self.dpm is not None:
                self.dpm.set_begin_index(begin_index)
            stats.update(start_sigma=float(self.sigmas[begin_index]),
                         terminal_sigma=float(self.sigmas[-1]),
                         last_denoise_sigma=float(self.sigmas[-2]),
                         start_timestep=float(self.timesteps[begin_index]),
                         active_sigmas=self.sigmas[begin_index:].tolist(),
                         active_timesteps=self.timesteps[begin_index:].tolist())

        def scale_model_input(self, sample, timestep):
            if self.restart_clean is not None:
                edit, noise, observations = restart
                sigma = self.sigmas[self.step_index].to(sample.device)
                # The native loop has already projected the protected context for this sigma.
                before = sample.clone()
                sample.copy_(torch.where(edit, self.restart_clean + sigma * noise, sample))
                observations.append((before, sample.clone(), self.step_index - self.begin_index))
                self.restart_clean = None
            if input_latents is not None:
                input_latents.append(sample.detach().clone())
            return super().scale_model_input(sample, timestep)

        def step(self, model_output, timestep, sample, *, return_dict=True, **kwargs):
            if self.dpm is None:
                stats["solver_orders"].append(1)
                result = super().step(model_output, timestep, sample, return_dict=return_dict, **kwargs)
                if restart is not None and self.step_index == len(self.timesteps) - 1:
                    source_sigma = self.sigmas[self.step_index - 1].to(sample.device)
                    # Recover the fused clean estimate from the epsilon passed to native Euler.
                    self.restart_clean = sample - source_sigma * model_output
                if trace_step is not None:
                    previous = result.prev_sample if return_dict else result[0]
                    trace_step(self.step_index - self.begin_index - 1, sample, model_output, previous)
                return result
            # The fused latent uses Euler coordinates. DPM-Solver++ expects VP coordinates.
            vp_sample = super().scale_model_input(sample, timestep)
            output = self.dpm.step(model_output, timestep, vp_sample, **kwargs)
            self._step_index = self.dpm.step_index
            previous = output.prev_sample * (self.sigmas[self.step_index] ** 2 + 1) ** 0.5
            return type(output)(prev_sample=previous) if return_dict else (previous,)

    return FixedStartScheduler


def dpm_on_euler_grid(euler, device, stats):
    from diffusers import DPMSolverMultistepScheduler

    class MeasuredDPM(DPMSolverMultistepScheduler):
        def dpm_solver_first_order_update(self, *args, **kwargs):
            stats["solver_orders"].append(1)
            return super().dpm_solver_first_order_update(*args, **kwargs)

        def multistep_dpm_solver_second_order_update(self, *args, **kwargs):
            stats["solver_orders"].append(2)
            return super().multistep_dpm_solver_second_order_update(*args, **kwargs)

    if euler.config.prediction_type != "epsilon" or float(euler.sigmas[-1]) != 0:
        raise ValueError("This solver comparison uses epsilon prediction and a zero terminal sigma.")
    dpm = MeasuredDPM.from_config(
        euler.config, algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint",
        use_karras_sigmas=False, use_flow_sigmas=False, thresholding=False, final_sigmas_type="zero",
    )
    dpm.set_timesteps(euler.num_inference_steps, device=device)
    # Preserve the exact fractional timesteps and sigma ratios chosen by Euler, including the inactive prefix.
    dpm.timesteps, dpm.sigmas = euler.timesteps.clone(), euler.sigmas.clone()
    return dpm


@contextmanager
def instrument(stage, steps, output, *, teacher_indices=None, solver="euler", trace_step=None,
               adapter=None, renoise_bank=0, prefix_adapter=None, capture_index=None,
               record_latents=False, masked_restart=False):
    import torch

    if teacher_indices is not None and (len(teacher_indices) != steps or teacher_indices[0] != 0
            or list(teacher_indices) != sorted(set(teacher_indices)) or teacher_indices[-1] >= TEACHER_STEPS):
        raise ValueError("Teacher indices must be increasing, start at zero, and match the active step count.")
    wide_lcm = solver == "lcm-wider"
    if (solver not in {"euler", "dpmpp-2m", *LCM_SOLVERS}
            or (solver not in {"euler", "lcm-wider"} and teacher_indices is None)):
        raise ValueError("A matched alternative solver requires an explicit teacher grid.")
    if wide_lcm and teacher_indices is not None:
        raise ValueError("Wider LCM uses its own training grid.")
    is_lcm = solver in LCM_SOLVERS
    if masked_restart and (solver != "euler" or tuple(teacher_indices or ()) != (0, 2, 6, 8, 12, 17)):
        raise ValueError("The masked restart replaces the last update of the fixed six-step Euler grid.")
    if record_latents and is_lcm:
        raise ValueError("Shared latent tracing is supported on the Euler and DPM++ paths.")
    if is_lcm and (steps != (6 if wide_lcm else 4) or adapter is None or trace_step is not None):
        raise ValueError("LCM requires a team-trained adapter and the matching update budget.")
    if prefix_adapter is not None and (adapter is None or solver != "euler" or steps < 2):
        raise ValueError("A first-step adapter requires Euler and a shared suffix adapter.")
    if capture_index is not None and (solver != "euler" or not teacher_indices or capture_index not in teacher_indices):
        raise ValueError("The captured state must be an active Euler teacher index.")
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
    def outpaint(pipe, scene, settings, guide, exact, outside=None):
        tiles = tuple(settings.get("tiles", (2, 1)))
        calls_per_update = prod(tiles)
        if wide_lcm and (tiles != (3, 1) or outside is None or settings.get("far_strength") != 1.):
            raise ValueError("Wider LCM needs the three-tile canvas with full far strength.")
        if is_lcm and not wide_lcm and (tiles != (2, 1) or not isinstance(settings["tile_px"], int)
                                       or outside is not None):
            raise ValueError("Flat LCM needs two horizontal crops and uniform strength.")

        scale = pipe.vae_scale_factor
        strength = settings["strength"]
        if outside is not None:
            # Match the native loop's earliest editable latent, including the distance ramp.
            cell_strength = stage.latent_strength(settings, exact, outside, scale, "cpu")
            edit_cells = torch.nn.functional.max_pool2d(
                torch.from_numpy((~exact).astype("f4"))[None, None], scale, scale,
            ) > 0
            strength = float(cell_strength[edit_cells].max())
        nominal = round(steps / strength)
        if round(nominal * strength) != steps:
            raise ValueError(f"The native strength {strength} cannot slice to {steps} steps.")
        adapter_sha256 = None
        prefix_sha256 = None
        if adapter is not None:
            from distill_lora import load_for_inference
            from reconstruction.scene_io import checksum

            adapters = load_for_inference(pipe.unet, adapter, prefix=prefix_adapter)
            adapter_sha256 = checksum(Path(adapter))
            if prefix_adapter is not None:
                prefix_sha256 = checksum(Path(prefix_adapter))
        height, width = exact.shape
        shape = (1, pipe.vae.config.latent_channels, height // scale, width // scale)
        noise = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(settings["seed"]),
                            dtype=torch.float32)
        stats = {
            "nominal_steps": nominal, "effective_steps": steps, "unet_calls": 0, "seed": settings["seed"],
            "condition_samples": 0, "tiles_per_update": calls_per_update,
            "anchor_unet_calls": anchor_calls,
            "adapter_sha256": adapter_sha256,
            "solver": solver, "solver_orders": [], "teacher_indices": teacher_indices,
            "strength": settings["strength"], "max_edit_strength": strength, "guidance": settings["guidance"], "tile_px": settings["tile_px"],
            "guide_sha256": digest(guide), "protected_mask_sha256": digest(exact),
            "protected_pixels": int(exact.sum()), "initial_noise_sha256": digest(noise.numpy()),
            "first_crop_unet_inputs_sha256": [],
        }

        if outside is not None:
            stats["outside_distance_sha256"] = digest(outside)
        if wide_lcm:
            stats["first_crop_cfg_pair_sha256"] = []

        def count(_module, args):
            if prefix_adapter is not None and stats["unet_calls"] == calls_per_update:
                for layer in adapters.values():
                    layer.mode = "online"
                stats["prefix_unet_calls"] = stats["unet_calls"]
            stats["unet_calls"] += 1
            stats["condition_samples"] += args[0].shape[0]
            if stats["unet_calls"] <= calls_per_update:
                values = args[0].detach().cpu().numpy()
                stats["first_crop_unet_inputs_sha256"].append(digest(values))
                if wide_lcm:
                    stats["first_crop_cfg_pair_sha256"].append(digest(np.repeat(values, 2, axis=0)))

        captured = []
        input_latents = [] if record_latents else None
        observations = []
        restart = None
        if masked_restart:
            edit = torch.from_numpy((~exact).astype("f4")).to("cuda")[None, None]
            edit = torch.nn.functional.max_pool2d(edit, scale, scale) > 0
            restart = (edit, noise.to("cuda"), observations)

        def trace(index, sample, epsilon, previous):
            if capture_index is not None and teacher_indices[index] == capture_index:
                captured.append(sample.detach().cpu().numpy())
            if trace_step is not None:
                trace_step(index, sample, epsilon, previous)

        hook = pipe.unet.register_forward_pre_hook(count)
        stage.EulerDiscreteScheduler = fixed_start_scheduler(
            native_scheduler, settings["steps"], strength, stats, teacher_indices, "euler" if is_lcm else solver,
            trace if capture_index is not None or trace_step is not None else None,
            input_latents=input_latents, restart=restart,
        )
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start = perf_counter()
        try:
            gpu_start.record()
            active_settings = settings | {"steps": nominal}
            if wide_lcm:
                from wider_lcm import outpaint as outpaint_wide_lcm

                rgb, summary = outpaint_wide_lcm(
                    pipe, scene, active_settings, guide, exact, outside, native_scheduler, stats, noise, renoise_bank,
                )
            elif is_lcm:
                from lcm_sampling import outpaint as outpaint_lcm

                rgb, summary = outpaint_lcm(
                    pipe, scene, active_settings, guide, exact, stage.EulerDiscreteScheduler,
                    stats, noise, renoise_bank, distilled=solver == "lcm-distilled",
                )
            else:
                # Older pinned archives expose the five-argument sampler.
                native_args = (pipe, scene, active_settings, guide, exact)
                if outside is not None:
                    native_args += (outside,)
                rgb, summary = native(*native_args)
            gpu_end.record()
            torch.cuda.synchronize()
            stats["outpaint_seconds"] = perf_counter() - start
            stats["outpaint_cuda_elapsed_seconds"] = gpu_start.elapsed_time(gpu_end) / 1000
        finally:
            hook.remove()
            stage.EulerDiscreteScheduler = native_scheduler
        measured_updates = stats["lcm_updates"] if is_lcm else len(stats["solver_orders"])
        expected_calls = steps * calls_per_update
        if summary["steps"] != steps or stats["unet_calls"] != expected_calls or measured_updates != steps:
            raise RuntimeError(f"The native shared denoiser did not run {steps} updates and {expected_calls} calls.")
        if is_lcm and len(stats["renoise_sha256"]) != steps - 1:
            raise RuntimeError("LCM must re-noise once per nonfinal update.")
        if prefix_adapter is not None:
            if stats.get("prefix_unet_calls") != calls_per_update:
                raise RuntimeError("The first-step adapter must cover every crop in the first update.")
            stats["prefix_adapter_sha256"] = prefix_sha256
        if capture_index is not None:
            latent, = captured
            stats["captured_index"] = capture_index
            stats["captured_latent_sha256"] = digest(latent)
            np.save(output / "captured-latent.npy", latent, allow_pickle=False)
        if input_latents is not None:
            if len(input_latents) != steps:
                raise RuntimeError("Expected one shared latent input for every solver update.")
            stats["shared_input_latents_sha256"] = [digest(value.cpu().numpy()) for value in input_latents]
        if masked_restart:
            if len(observations) != 1 or observations[0][2] != steps - 1:
                raise RuntimeError("Expected one masked restart just before the terminal update.")
            before, after, _ = observations[0]
            difference = after - before
            protected_same = torch.equal(before.masked_select(~edit), after.masked_select(~edit))
            changed = difference.masked_select(edit)
            if not protected_same or not torch.isfinite(changed).all() or not torch.any(changed):
                raise RuntimeError("The restart must change only the finite editable latent.")
            stats["masked_restart"] = {
                "source_teacher_index": teacher_indices[-2],
                "restart_teacher_index": teacher_indices[-1],
                "sigma": stats["active_sigmas"][-2],
                "pre_restart_sha256": digest(before.cpu().numpy()),
                "post_restart_sha256": digest(after.cpu().numpy()),
                "protected_latent_equal": protected_same,
                "edit_cell_count": int(edit.sum()),
                "latent_cell_count": edit.numel(),
                "edit_change_rms": float(changed.square().mean().sqrt()),
            }
        stats["total_unet_calls"] = anchor_calls + stats["unet_calls"]
        np.save(output / "protected-mask.npy", exact, allow_pickle=False)
        (output / "schedule.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Shared panorama: {steps} updates, {stats['unet_calls']} U-Net calls, "
              f"{stats['outpaint_seconds']:.2f}s", flush=True)
        return rgb, summary

    stage.sample = sample
    stage.outpaint = outpaint
    try:
        yield
    finally:
        stage.sample = native_sample
        stage.outpaint = native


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
    if os.environ.get("CREATIVEGEN_DEPTH_BACKEND", "da2") == "da3":
        use_da3_depth(stage)
    teacher_indices = json.loads(os.environ.get("CREATIVEGEN_SYNC_TEACHER_INDICES", "null"))
    solver = os.environ.get("CREATIVEGEN_SYNC_SOLVER", "euler")
    adapter = os.environ.get("CREATIVEGEN_SYNC_ADAPTER") or None
    prefix_adapter = os.environ.get("CREATIVEGEN_SYNC_PREFIX_ADAPTER") or None
    capture = os.environ.get("CREATIVEGEN_SYNC_CAPTURE_INDEX")
    renoise_bank = int(os.environ.get("CREATIVEGEN_LCM_RENOISE_BANK", "0"))
    with instrument(stage, int(os.environ["CREATIVEGEN_SYNC_STEPS"]), output,
                    teacher_indices=teacher_indices, solver=solver, adapter=adapter, renoise_bank=renoise_bank,
                    prefix_adapter=prefix_adapter, capture_index=int(capture) if capture else None,
                    record_latents=os.environ.get("CREATIVEGEN_SYNC_TRACE_LATENTS") == "1",
                    masked_restart=os.environ.get("CREATIVEGEN_SYNC_MASKED_RESTART") == "1"):
        stage.main()


if __name__ == "__main__":
    main()

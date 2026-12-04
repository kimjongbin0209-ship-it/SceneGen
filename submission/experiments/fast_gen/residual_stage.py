"""Use the submitted shared sampler for five updates and replace its terminal call."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import stage

PREFIX = (0, 2, 6, 8, 12)
native_instrument = stage.instrument


@contextmanager
def instrument(native, steps, output, *, teacher_indices, solver, record_latents, adapter,
               head_case, head_weights=None, capture=None):
    import torch
    import torch.nn.functional as F
    from reconstruction.scene_io import checksum, write_record
    from residual_head import CASES, CONFIGS, context_from_proposal, correct, make_head

    if (steps != len(PREFIX) or tuple(teacher_indices or ()) != PREFIX or solver != "euler"
            or not record_latents or adapter is None or head_case not in CASES
            or (head_weights is None) != (head_case == "prefix-only")):
        raise ValueError("The residual arm uses the frozen five-update Euler prefix.")
    factory = stage.fixed_start_scheduler
    encode_result = None
    noise = None
    edit = None
    head = None
    measured = {}
    event_begin = None
    event_end = None

    def with_terminal(*args, **kwargs):
        parent = factory(*args, **kwargs)

        class TerminalEuler(parent):
            def set_karras_timesteps(self, num_inference_steps, device):
                super().set_karras_timesteps(num_inference_steps, device)
                self.sigma17 = self.sigmas[len(self.timesteps) - stage.TEACHER_STEPS + 17].to(device)

            def step(self, model_output, timestep, sample, *, return_dict=True, **kwargs):
                if self.step_index != len(self.timesteps) - 1:
                    return super().step(model_output, timestep, sample, return_dict=return_dict, **kwargs)
                if return_dict or encode_result is None or measured:
                    raise ValueError("Expected exactly one native terminal update.")
                proposal = sample - self.sigmas[self.step_index].to(sample.device) * model_output
                initial, context = context_from_proposal(proposal, encode_result, noise, edit, self.sigma17)
                event_begin.record()
                terminal = initial if head is None else correct(
                    head, initial, context, encode_result, edit, CONFIGS[head_case][-1])[-1]
                event_end.record()
                if capture is not None:
                    capture(initial, context, terminal)
                measured.update(initial=initial, context=context, sigma=float(self.sigma17), terminal=terminal)
                super().step(model_output, timestep, sample, return_dict=False, **kwargs)
                return (terminal,)

        return TerminalEuler

    with native_instrument(native, steps, output, teacher_indices=teacher_indices, solver=solver,
                          record_latents=record_latents, adapter=adapter):
        original_outpaint = native.outpaint

        def outpaint(pipe, scene, settings, guide, exact, outside=None):
            nonlocal encode_result, edit, noise, head, event_begin, event_end
            scale = pipe.vae_scale_factor
            edit = F.max_pool2d(torch.from_numpy((~exact).astype("f4"))[None, None].to("cuda"), scale) > 0
            dimensions = (1, pipe.vae.config.latent_channels, *edit.shape[-2:])
            noise = torch.randn(dimensions, generator=torch.Generator("cpu").manual_seed(settings["seed"]),
                                dtype=torch.float32).to("cuda")
            if head_weights is not None:
                head = make_head(head_case, "cuda", head_weights).eval()
            event_begin, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            encode = pipe.vae.encode

            def observe_encode(*a, **kw):
                nonlocal encode_result
                result = encode(*a, **kw)
                encode_result = result.latent_dist.mode() * pipe.vae.config.scaling_factor
                return result

            with patch.object(pipe.vae, "encode", observe_encode):
                pixels, summary = original_outpaint(pipe, scene, settings, guide, exact, outside)
            if not measured:
                raise ValueError("The terminal replacement was never visited.")
            terminal = measured["terminal"]
            protected = torch.equal(terminal.masked_select(~edit), encode_result.masked_select(~edit))
            if not protected or not torch.isfinite(terminal).all():
                raise ValueError("A terminal correction changed protected or finite values.")
            schedule_file = output / "schedule.json"
            schedule = json.loads(schedule_file.read_text())
            schedule["residual_terminal"] = {
                "case": head_case, "passes": 0 if head is None else CONFIGS[head_case][-1],
                "head_sha256": checksum(head_weights) if head_weights is not None else None,
                "head_cuda_seconds": event_begin.elapsed_time(event_end) / 1000,
                "sigma_17": measured["sigma"], "protected_latent_equal": protected,
                "proposal_sha256": stage.digest(measured["initial"].cpu().numpy()),
                "context_sha256": stage.digest(measured["context"].cpu().numpy()),
                "terminal_sha256": stage.digest(terminal.cpu().numpy()),
            }
            write_record(schedule_file, schedule)
            return pixels, summary

        with patch.object(stage, "fixed_start_scheduler", with_terminal), patch.object(native, "outpaint", outpaint):
            yield


def main():
    bootstrap = os.environ.get("CREATIVEGEN_CUDA_BOOTSTRAP")
    if bootstrap and sys.argv[1] != "--dispatch":
        os.execv(sys.executable, [sys.executable, "-u", bootstrap, __file__, "--dispatch", *sys.argv[1:]])
    head_case = os.environ["CREATIVEGEN_RESIDUAL_CASE"]
    path = os.environ.get("CREATIVEGEN_RESIDUAL_HEAD")

    def wrap(native, steps, output, *, teacher_indices, solver, record_latents, adapter, **extra):
        if extra.get("masked_restart") or extra.get("capture_index") is not None or extra.get("prefix_adapter"):
            raise ValueError("The terminal head uses the five-update native prefix.")
        return instrument(native, steps, output, teacher_indices=teacher_indices, solver=solver,
                          record_latents=record_latents, adapter=adapter, head_case=head_case,
                          head_weights=Path(path) if path else None)

    with patch.object(stage, "instrument", wrap):
        stage.main()


if __name__ == "__main__":
    main()

"""Crop actual U-Net inputs at the final masked Euler update."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import stage

GRID = (0, 2, 6, 8, 12, 17)
native_instrument = stage.instrument


@contextmanager
def instrument(native, steps, output, *, teacher_indices, solver, adapter, record_latents, masked_restart,
               mode, model_path):
    from roi_policy import CONTROL, FULL, MODES, load_predictor
    if (tuple(teacher_indices or ()) != GRID or steps != 6 or solver != "euler" or adapter is None
            or not (record_latents and masked_restart) or mode not in MODES
            or (model_path is None) != (mode == CONTROL)):
        raise ValueError("The compact masked update requires the exact six-step Euler restart grid.")
    with native_instrument(native, steps, output, teacher_indices=teacher_indices, solver=solver, adapter=adapter,
                           record_latents=record_latents, masked_restart=masked_restart):
        original = native.outpaint

        def outpaint(pipe, scene, settings, guide, exact, outside=None):
            if (tuple(settings.get("tiles", (2, 1))) != (2, 1)
                    or not isinstance(settings["tile_px"], int) or outside is not None):
                raise ValueError("This terminal ROI policy requires the original two horizontal crops and uniform strength.")
            model = load_predictor(model_path, "cuda") if model_path else None
            return crop_terminal(native, original, pipe, scene, settings, guide, exact, output, model, model_path,
                                 mode, small=mode != FULL)

        with patch.object(native, "outpaint", outpaint):
            yield


def crop_terminal(native, outpaint, pipe, scene, settings, guide, exact, output, model, model_path, mode, *, small):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from reconstruction.scene_io import checksum, write_record
    from roi_policy import CONTEXT, CORE, crop_bounds, select_boxes, weights

    height, width = (value // pipe.vae_scale_factor for value in exact.shape)
    scale = pipe.vae_scale_factor
    tile = settings["tile_px"] // scale
    native_offsets = (0, width - tile)
    original_factory = stage.fixed_start_scheduler
    encode = pipe.vae.encode
    clean_guide = None
    chosen = {}
    calls = []
    selection_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    denoise_events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(2)]

    def observe_encode(*args, **kwargs):
        nonlocal clean_guide
        result = encode(*args, **kwargs)
        clean_guide = result.latent_dist.mode() * pipe.vae.config.scaling_factor
        return result

    def scheduler(*args, restart=None, **kwargs):
        if restart is None:
            raise ValueError("Expected the parent's masked restart.")
        parent = original_factory(*args, restart=restart, **kwargs)
        edit, _, _ = restart

        class RegionEuler(parent):
            def scale_model_input(self, sample, timestep):
                if self.restart_clean is None:
                    return super().scale_model_input(sample, timestep)
                if clean_guide is None or chosen:
                    raise ValueError("Expected one terminal proposal and encoded guide.")
                proposal = torch.where(edit, self.restart_clean, clean_guide)
                normalized = super().scale_model_input(sample, timestep)
                selection_events[0].record()
                scores = None if model is None else model(proposal, sample, clean_guide, edit)
                boxes = select_boxes(edit, tile, scores)
                alpha = weights(edit, boxes)
                contexts = [crop_bounds(box, height, tile, offset)
                            for box, offset in zip(boxes, native_offsets, strict=True)]
                selection_events[1].record()
                chosen.update(proposal=proposal, scores=scores, boxes=boxes, alpha=alpha,
                              contexts=contexts, normalized=normalized)
                return normalized

            def step(self, model_output, timestep, sample, *, return_dict=True, **kwargs):
                result = super().step(model_output, timestep, sample, return_dict=return_dict, **kwargs)
                if not chosen:
                    return result
                if return_dict or len(calls) != 2 or "terminal" in chosen:
                    raise ValueError("Expected exactly two genuine terminal crop calls.")
                base, alpha = chosen["proposal"], chosen["alpha"]
                local = torch.where(alpha > 0, torch.lerp(base, result[0], alpha), base)
                chosen["terminal"] = local
                return (local,)

        return RegionEuler

    def crop_input(_module, args, kwargs):
        if not chosen:
            return None
        index = len(calls)
        if index >= 2 or tuple(args[0].shape) != (2, 4, height, tile):
            raise ValueError("Unexpected native terminal U-Net input.")
        if small:
            y, x = chosen["contexts"][index]
            patch_latent = chosen["normalized"][..., y:y + CONTEXT, x:x + CONTEXT]
            image = torch.cat((patch_latent, patch_latent)).to(args[0].dtype)
            conditions = kwargs["added_cond_kwargs"]
            ids = conditions["time_ids"].new_tensor([height * scale, width * scale, y * scale, x * scale,
                                                      CONTEXT * scale, CONTEXT * scale]).expand(2, -1)
            args = (image, *args[1:])
            kwargs = kwargs | {"added_cond_kwargs": conditions | {"time_ids": ids}}
        denoise_events[index][0].record()
        return args, kwargs

    def restore_tile(_module, args, _kwargs, output_value):
        if not chosen:
            return None
        index = len(calls)
        denoise_events[index][1].record()
        calls.append(list(args[0].shape))
        if not small:
            return None
        y, x = chosen["contexts"][index]
        relative_x = x - native_offsets[index]
        return (F.pad(output_value[0], (relative_x, tile - relative_x - CONTEXT, y, height - y - CONTEXT)),)

    before = pipe.unet.register_forward_pre_hook(crop_input, with_kwargs=True)
    after = pipe.unet.register_forward_hook(restore_tile, with_kwargs=True)
    try:
        with patch.object(pipe.vae, "encode", observe_encode), patch.object(stage, "fixed_start_scheduler", scheduler):
            pixels, summary = outpaint(pipe, scene, settings, guide, exact)
    finally:
        before.remove()
        after.remove()
    if "terminal" not in chosen:
        raise RuntimeError("The terminal masked update did not run.")
    alpha, initial, terminal = (chosen[k] for k in ("alpha", "proposal", "terminal"))
    frozen = torch.equal(initial.masked_select(alpha == 0), terminal.masked_select(alpha == 0))
    expected_shape = [2, 4, CONTEXT, CONTEXT] if small else [2, 4, height, tile]
    if not frozen or calls != [expected_shape, expected_shape] or not torch.isfinite(terminal).all():
        raise ValueError("The terminal mask, protected proposal or actual U-Net crop sizes diverged.")
    fields = {"proposal": initial.cpu().numpy(), "alpha": alpha.cpu().numpy()}
    if chosen["scores"] is not None:
        fields["error_score"] = chosen["scores"].cpu().numpy()
    np.savez(output / "roi-trace.npz", **fields)
    path = output / "schedule.json"
    report = json.loads(path.read_text())
    report["roi_terminal"] = {
        "mode": mode, "weights_sha256": checksum(model_path) if model_path else None,
        "proposal_sha256": stage.digest(fields["proposal"]),
        "mask_sha256": stage.digest(fields["alpha"]), "trace_sha256": checksum(output / "roi-trace.npz"),
        "core_yx_latent": chosen["boxes"], "core_side_latent": CORE,
        "unet_crop_yx_latent": chosen["contexts"] if small else [(0, offset) for offset in native_offsets],
        "unet_input_shapes": calls, "vae_scale": scale, "updated_cells": int((alpha > 0).sum()), "latent_cells": alpha.numel(),
        "alpha_weight_sum": float(alpha.sum()), "latent_outside_equal": frozen,
        "selection_cuda_seconds": selection_events[0].elapsed_time(selection_events[1]) / 1000,
        "terminal_unet_cuda_seconds": sum(begin.elapsed_time(end) for begin, end in denoise_events) / 1000,
    }
    write_record(path, report)
    return pixels, summary


def main():
    bootstrap = os.environ.get("CREATIVEGEN_CUDA_BOOTSTRAP")
    if bootstrap and sys.argv[1] != "--dispatch":
        os.execv(sys.executable, [sys.executable, "-u", bootstrap, __file__, "--dispatch", *sys.argv[1:]])
    mode = os.environ["CREATIVEGEN_ROI_MODE"]
    weights_path = os.environ.get("CREATIVEGEN_ROI_WEIGHTS")

    def wrap(native, steps, output, *, teacher_indices, solver, adapter, record_latents, masked_restart, **extra):
        if extra.get("prefix_adapter") or extra.get("capture_index") is not None:
            raise ValueError("The ROI paths use one fixed adapter and restart.")
        return instrument(native, steps, output, teacher_indices=teacher_indices, solver=solver, adapter=adapter,
                          record_latents=record_latents, masked_restart=masked_restart, mode=mode,
                          model_path=Path(weights_path) if weights_path else None)

    with patch.object(stage, "instrument", wrap):
        stage.main()


if __name__ == "__main__":
    main()

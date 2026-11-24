"""Replay the previous B2 and side-view decision on the frozen 1.19 s residual."""

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_learned_preview as preview
from . import harbor_preview_fusion as learned
from . import hypersim_alignment_eval as aligned
from . import hypersim_alignment_fusion as fusion
from . import hypersim_contrast_inputs as inputs
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_corner_retarget import BASE, OUT, added, partition, scene, visibility
from .lora_reconstruction import read_rgb


def diagnose():
    current, ref, roi, _, _ = scene()
    plan, meta, parent = preview.route()
    source, sz, rgb, _, _ = preview.source_and_views(parent, plan, meta)
    views = [preview.read_condition(BASE, j) for j in range(4)]
    depths = [preview.rig.load_z(BASE, j) for j in range(4)]
    colors = [read_rgb(BASE / f"used-{j}.png") for j in range(4)]
    a, ca = views[0]
    d, cd = views[3]
    t = {
        "a": a,
        "A": ca,
        "d": d,
        "D": cd,
        "s": source,
        "sz": sz,
        "src_rgb": rgb,
        "za": depths[0],
        "zd": depths[3],
        "ca": colors[0],
        "cd": colors[3],
        "parent": np.full_like(sz, np.nan),
    }
    guards = [
        ("source", source, render(parent, source)),
        *[(str(j), c, v[0]) for j, (c, v) in enumerate(views[:3])],
    ]
    _, local, stereo = learned.context_depths(t, [(views[j][0], depths[j], colors[j]) for j in (1, 2)])
    maps = fusion.prepare_maps(
        t, BASE, None, "anchor", learned.weights(inputs.ALIGN / "models/anchor-all.npz")
    )
    ranking, _, _, _ = fusion.choices(t, maps, learned.weights(inputs.ALIGN / "models/fusion-anchor.npz"))
    eligible = ca[1] & ~ca[0].supported & np.isfinite(t["za"])
    raw = [np.where(eligible, z, np.nan) for z in (local, stereo, ranking)]

    def supports(z):
        if not np.isfinite(z).any():
            return np.zeros_like(roi)
        layer = initialize(a, t["ca"], z, 1, 8, max_depth_m=200)
        return added(current, layer, ref, roi)

    raw_support = np.logical_or.reduce([supports(z) for z in raw])
    guarded = np.logical_or.reduce(
        [added(current, aligned.guarded(t, z, np.isfinite(z), parent, guards), ref, roi) for z in raw]
    )
    banks = learned.depth_choices(t, BASE, parent, guards, local, stereo)
    offered = np.logical_or.reduce([supports(z) for z in banks])
    with np.load(BASE / "selection.npz") as f:
        selected = supports(f["z"])
    shared, finite, envelope = visibility(
        ref, roi, [(a, ca[0], ca[1] & ~ca[0].supported, ca[2]), (d, *cd)], [depths[0], depths[3]]
    )
    counts, assignment = partition(
        roi,
        [
            ("final_footprint_guard", selected),
            ("learned_visibility_or_wall_score", offered),
            ("anchor_candidate_cutoffs", guarded),
            ("early_footprint_guard", raw_support),
            ("no_joint_edit_ray", ~shared),
            ("no_joint_finite_depth", ~finite),
            ("no_common_depth_envelope", ~envelope),
            ("no_verified_depth_candidate", roi),
        ],
    )
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / "previous-trace.npz",
        reason=assignment,
        raw_candidate=raw_support,
        protected=guarded,
        bank=offered,
        selected=selected,
        shared=shared,
        finite=finite,
        envelope=envelope,
    )
    with np.load(preview.PARENT / "trace.npz") as f:
        if np.any(roi & ~f["remaining"]):
            raise ValueError("Current residual is outside the historical wall-pair trace")
        old_labels = f["reason"][roi]
    historic = {
        name: int(np.count_nonzero(old_labels == i))
        for i, name in enumerate(
            ("no_joint_edit_ray", "no_reciprocal_depth_color_match", "wall_or_footprint_guard"), 1
        )
    }
    write_report(
        OUT / "previous-diagnosis.json",
        {
            "roi": int(roi.sum()),
            "counts": counts,
            "original_corner_pair_on_same_roi": historic,
            "views": "B2 target (0) and its selected side view (3); context cameras 1 and 2 supply depth evidence",
            "joint_test": "shared editable and unoccluded reference-ray sample at one of 1023 depths in 0.31..199.9 m",
            "wall_test": "counterfactual Gaussian support before and after the actual previous guard and ranking stages",
            "raw_support": int(raw_support.sum()),
            "guarded": int(guarded.sum()),
            "bank": int(offered.sum()),
            "selected": int(selected.sum()),
            "shared": int(shared.sum()),
            "finite": int(finite.sum()),
            "envelope": int(envelope.sum()),
        },
    )
    print("Baseline diagnosis", counts, flush=True)

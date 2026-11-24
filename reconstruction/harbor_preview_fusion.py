"""Apply frozen project depth heads to a new harbor pose and export its navigable world."""

from dataclasses import replace

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as active
from . import hypersim_alignment_eval as aligned
from . import hypersim_alignment_fusion as fusion
from . import hypersim_contrast_eval as contrast
from . import hypersim_contrast_inputs as inputs
from . import hypersim_local_stereo as stereo
from . import hypersim_shared_eval as previous
from . import hypersim_shared_learning as shared
from . import hypersim_surface_context as surface
from . import hypersim_wall_envelope as envelope
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_depth_feedback import composite_sky, guard_old_views
from .harbor_disocclusion import route_pose, sky_layer
from .harbor_learned_preview import (
    PARENT,
    PLAN,
    read,
    read_condition,
    route,
    source_and_views,
)
from .hypersim_layered_views import fit_planes
from .hypersim_wall_guard import policy
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town import load_world, save_world
from .town_geometry import camera_at
from .town_memory import SKY
from .town_viewer import encode_world, write_viewer


def weights(path):
    with np.load(path) as f:
        return {k: f[k] for k in f}


def context_depths(t, refs):
    photos = [(cam, color, None) for cam, _, color in refs] + [(t["s"], t["src_rgb"], t["sz"])]
    planes = fit_planes(t["s"], t["sz"])
    local, atlas = [], []
    for k in ("A", "D"):
        cam, rgb, raw = t[k.lower()], t["c" + k.lower()], t["z" + k.lower()]
        match = stereo.sweep(cam, rgb, raw, photos)
        depth, scale, _ = stereo.local_field(raw, t[k], match)
        local.append(depth)
        atlas.append(surface.context(cam, rgb, raw, t[k], refs, planes, t["src_rgb"], scale))
    ctx = {"features": surface.additional_features(t, atlas)}
    for k, view in zip(("A", "D"), atlas, strict=True):
        ctx[k], ctx["anchors" + k] = view[0], view[3]
    edit = t["A"][1] & ~t["A"][0].supported

    def reciprocal(za, zd):
        return active.fuse(t["a"], za, t["ca"], t["d"], zd, t["cd"], t["D"][1], edit, t["s"], t["sz"])[0]

    return ctx, reciprocal(ctx["A"], ctx["D"]), reciprocal(*local)


def depth_choices(t, out, world, guards, ctx_z, stereo_z):
    maps = fusion.prepare_maps(t, out, None, "anchor", weights(inputs.ALIGN / "models/anchor-all.npz"))
    z, quality, risk, _ = fusion.choices(t, maps, weights(inputs.ALIGN / "models/fusion-anchor.npz"))
    eligible = t["A"][1] & ~t["A"][0].supported & np.isfinite(t["za"])
    margin = aligned.known_competitor(t, maps, z)

    def protect(z):
        layer = aligned.guarded(t, z, eligible & np.isfinite(z), world, guards)
        _, xy, _, inside = rig.point_lookup(t["a"], layer.means)
        kept = np.zeros(z.shape, bool)
        kept[xy[inside, 1], xy[inside, 0]] = True
        return np.where(kept, z, np.nan)

    z = protect(z)
    keep = aligned.keep({"z": z, "q": quality, "risk": risk, "margin": margin}, policy())
    parent = np.where(keep, z, np.nan)
    relaxed = np.where((quality >= 0.2) & (risk <= 0.65) & ~keep, z, np.nan)
    return [parent, protect(ctx_z), relaxed, protect(stereo_z)]


def predict(t, ctx, depths):
    frozen = read(inputs.OUT / "frozen.json")
    params, old = frozen["params"], inputs.previous_params()
    vis, wall = params["vis_model"], params["wall_model"]
    selected = (vis + "/v.npz", wall + "/w.npz")
    for key in selected:
        if digest(inputs.OUT / key) != frozen["hashes"][key]:
            raise ValueError("Selected checkpoint changed")
    vw, ww = [weights(inputs.OUT / k) for k in selected]
    prev_vis, prev_wall, envelope_table = [
        weights(inputs.CACHE / k) for k in ("v-context.npz", "w.npz", "wall-envelope.npz")
    ]
    geo = inputs.shape_features(t, ctx)
    extra = ctx["features"][..., [0, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17]]
    vx = np.concatenate([geo, extra], axis=2).astype(np.float16)
    visible = contrast.logits(vx.astype(np.float32), vw)[..., 0]
    oldx = np.concatenate([stereo.descriptors(t).astype(np.float16), ctx["features"]], axis=2)
    pred = {"visible": shared.probability(oldx.astype(np.float32), prev_vis)}
    wctx = shared.wall_inputs(t)
    dataset = {vis: {"visibility": visible}, wall: {}, "banks": [], "parent": depths[0]}
    stats = {}
    for name, z in zip(inputs.NAMES, depths, strict=True):
        env = envelope.clearances(t, z, envelope_table["table"])
        clearance = env[..., old["envelope"]]
        ids = np.flatnonzero(np.isfinite(z))
        risk = np.ones(z.shape, np.float32)
        scores = np.empty((len(ids), 2), np.float32)
        for start in range(0, len(ids), 8192):
            sl = slice(start, start + 8192)
            ix = ids[sl]
            base = shared.wall_features(t, wctx, ix, z.ravel()[ix])
            rp = shared.probability(base, prev_wall)
            risk.ravel()[ix] = rp
            wx = inputs.wall_evidence(t, wctx, ix, z.ravel()[ix], ctx, rp, clearance.ravel()[ix], base)
            scores[sl] = contrast.logits(wx.astype(np.float16).astype(np.float32), ww)
        pred.update({name: z, name + "_risk": risk, name + "_envelope": env})
        dataset["banks"].append({"ids": ids, "z": z.ravel()[ids], "clear": clearance.ravel()[ids]})
        dataset[wall][name] = scores
        stats[name] = len(ids)
    dataset["base"] = previous.blend(pred, old, "final")
    chosen = contrast.output(dataset, params)
    if not np.isfinite(visible).all():
        raise ValueError("Invalid visibility score")
    stats.update(
        previous=int(np.isfinite(dataset["base"]).sum()),
        final=int(np.isfinite(chosen).sum()),
        added_over_previous=int((np.isfinite(chosen) & ~np.isfinite(dataset["base"])).sum()),
        removed_from_previous=int((~np.isfinite(chosen) & np.isfinite(dataset["base"])).sum()),
    )
    return chosen, stats, visible


def compare(before, after):
    front = (
        before.supported
        & after.supported
        & (before.depth - after.depth > np.maximum(0.05, 0.025 * before.depth))
    )
    return {
        "before_missing": int((~before.supported).sum()),
        "after_missing": int((~after.supported).sum()),
        "new_support": int((~before.supported & after.supported).sum()),
        "lost_support": int((before.supported & ~after.supported).sum()),
        "new_foreground": int(front.sum()),
    }


def finish(out):
    plan, meta, world = route()
    if read(out / "input.json")["parent"] != meta["world_sha256"]:
        raise ValueError("Input came from a different harbor world")
    gen = read(out / "generation.json")
    source, sz, rgb, _, sky = source_and_views(world, plan, meta)
    views = [read_condition(out, j) for j in range(4)]
    depths = [rig.load_z(out, j) for j in range(4)]
    colors = [read_rgb(out / f"used-{j}.png") for j in range(4)]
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
    guards = [("source", source, render(world, source))]
    guards += [(str(j), cam, obs) for j, (cam, (obs, _, _)) in enumerate(views[:3])]
    refs = [(views[j][0], depths[j], colors[j]) for j in (1, 2)]
    ctx, ctx_z, stereo_z = context_depths(t, refs)
    banks = depth_choices(t, out, world, guards, ctx_z, stereo_z)
    chosen, stats, visibility = predict(t, ctx, banks)
    np.savez_compressed(out / "selection.npz", z=chosen, shared=visibility)
    print("Frozen fusion results", stats, flush=True)

    p0, p1, p2 = [row[1:] for row in plan["anchors"][:3]]
    keyposes = {
        "S00": p0,
        "1p19": route_pose(p0, p1, 1.19),
        "B1": p1,
        "B1-B2": route_pose(p1, p2, 1),
        "B2": p2,
    }
    cameras = {k: camera_at(*pose) for k, pose in keyposes.items()}
    before = {k: render(world, cam) for k, cam in cameras.items()}
    old_guards = [(k, cam, before[k]) for k, cam in cameras.items()]
    layer = world.take(slice(0, 0))
    if np.isfinite(chosen).any():
        candidate = initialize(a, t["ca"], chosen, 1, 8, max_depth_m=200)
        layer = guard_old_views(candidate, [*guards, ("side", d, cd[0]), *old_guards])
    final = out / "world.npz"
    save_world(final, world.append(layer), SKY)
    restored = load_world(final)[0]
    if len(restored) != len(world) + len(layer) or any(
        not np.array_equal(v, getattr(restored, k)[: len(world)]) for k, v in vars(world).items()
    ):
        raise ValueError("Saved world failed geometry round-trip")

    # Keep existing directional observations wherever available. Sky has no finite 3D depth.
    skies = []
    for j, (cam, (obs, edit, _)) in enumerate(views):
        with np.load(out / f"depth-{j}.npz") as f:
            skies.append((cam, colors[j], (f["sky"] > 0.5) & ~obs.supported & edit))
    atlas_cam = camera_at(*p1, size=(1024, 576))
    k = atlas_cam.intrinsic.copy()
    k[:2, :2] *= 0.60
    atlas_cam = replace(atlas_cam, intrinsic=k)
    rgba, backdrop = sky_layer(atlas_cam, [*skies, sky])
    np.savez_compressed(out / "sky.npz", rgba=rgba, k=k, world_to_camera=atlas_cam.world_to_camera)
    sky_obs = [(atlas_cam, rgba[..., :3], rgba[..., 3] > 0)]
    rows = {}
    for k, cam in cameras.items():
        now = render(restored, cam)
        rows[k] = compare(before[k], now)
        if k in ("S00", "1p19", "B2"):
            bg, _ = sky_layer(cam, sky_obs)
            save_rgb(out / (k + "-render.png"), composite_sky(cam, now, bg))
        if k == "B2":
            save_rgb(out / "B2-before.png", composite_sky(cam, before[k], sky_layer(cam, [sky])[0]))
        if k == "1p19":
            import cv2

            from .harbor_third_view import PAIR

            roi = cv2.imread(str(PAIR / "evaluation/frozen-holes.png"), cv2.IMREAD_GRAYSCALE) > 0
            rows[k]["left_roi_before_missing"] = int((roi & ~before[k].supported).sum())
            rows[k]["left_roi_after_missing"] = int((roi & ~now.supported).sum())
    # Bundle both geometry snapshots and their respective direction-only sky layers.
    scenes = {"old": encode_world(PARENT / "world.npz"), "new": encode_world(final)}
    scenes["old"]["skyLayer"] = sky_layer(sky[0], [sky])[1]
    scenes["new"]["skyLayer"] = backdrop
    path = [[0, *p0], [2, *p1], [4, *p2], [6, *p1], [8, *p0]]
    bounds = [
        min(p[1] for p in path) - 1,
        min(p[2] for p in path) - 1,
        max(p[1] for p in path) + 1,
        max(p[2] for p in path) + 1,
    ]
    first = cameras["S00"]
    write_viewer(
        {
            "title": "고대 항구 · 부두 산책",
            "scenes": scenes,
            "sceneLabels": {"old": "확장 전", "new": "확장 후"},
            "initialScene": "new",
            "initialTime": 4.0,
            "path": path,
            "inspection_seconds": [0, 1.19, 2, 4, 8],
            "inspectionLabels": ["출발", "왼쪽 모서리", "첫 부두", "새 부두", "재방문"],
            "size": [first.width, first.height],
            "focal": first.focal,
            "center": first.intrinsic[:2, 2].tolist(),
            "eyeY": float(optical_center(first)[1]),
            "ground_bounds_m": bounds,
            "sidewalks_m": [bounds],
            "buildings": [],
            "background": SKY,
            "mapFar": 200,
            "farPlane": 200,
            "mapTriangles": [],
        },
        out / "viewer.html",
    )
    write_report(
        out / "world.json",
        {
            "kind": "prompt-conditioned preview",
            "hypersim_test_passes": read(inputs.OUT / "test.json")["passes"]["full"],
            "plan_sha256": digest(PLAN),
            "S00_prompt": plan["prompts"]["S00"],
            "S00_seed": plan["anchor_candidates"][0][0],
            "S01_generation": gen,
            "parent_sha256": meta["world_sha256"],
            "world_sha256": digest(final),
            "sky_sha256": digest(out / "sky.npz"),
            "frozen_sha256": digest(inputs.OUT / "frozen.json"),
            "decision": read(inputs.OUT / "frozen.json")["params"],
            "candidate_rays": stats,
            "parent_gaussians": len(world),
            "added_gaussians": len(layer),
            "total_gaussians": len(restored),
            "route_m": path,
            "render_size": [first.width, first.height],
            "render_checks": rows,
        },
    )
    print(rows, flush=True)

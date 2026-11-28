"""Execute a fixed camera route with the shared map, painter and persistent world."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from shutil import copyfile
from time import perf_counter

import cv2
import numpy as np

from .conditions import Condition
from .gallery import write_gallery
from .layout import FAR, camera_record, load_plan
from .verification import LandmarkVerifier, detection_overlay
from .world import DirectionalSky, World, fuse, map_check_allows_fusion
from ..bundle import digest
from ..completion import BUDGET, save_rgb
from ..completion_geometry import deltas
from pose_validation.__main__ import write_report


VARIANTS = {"baseline": (), "grounding": ("grounding",), "geometry": ("geometry",),
            "full": ("grounding", "geometry"), "no-memory": ("grounding", "geometry")}
COLORS = np.array([(24, 28, 38), (123, 145, 98), (93, 98, 109), (224, 188, 137), (55, 136, 160),
                   (50, 110, 68), (179, 107, 86), (195, 170, 79), (130, 135, 143), (165, 134, 113),
                   (169, 170, 151), (197, 189, 185)], np.uint8)


def layout_hash(plan):
    return sha256(json.dumps(asdict(plan.layout), sort_keys=True).encode()).hexdigest()


def cameras(plan, names, *, inspections=False):
    if not names:
        return plan.route + plan.inspections if inspections else plan.route
    by_name = dict(plan.route + plan.inspections if inspections else plan.route)
    positions = {position.id: tuple(position.view_id(angle) for angle in position.angles)
                 for position in plan.positions}
    selected = tuple(view for name in names for view in positions.get(name, (name,)))
    if len(set(selected)) != len(selected) or set(selected) - by_name.keys():
        raise ValueError("Requested positions and views must expand to unique view IDs present in the camera plan.")
    return tuple((name, by_name[name]) for name in selected)


def position_records(plan, views):
    selected = {name for name, _ in views}
    records = {}
    for position in plan.positions:
        angles = [{**asdict(angle), "view_id": position.view_id(angle),
                   "yaw_deg": position.yaw_deg + angle.yaw_offset_deg,
                   "pitch_deg": position.pitch_deg + angle.pitch_offset_deg}
                  for angle in position.angles if position.view_id(angle) in selected]
        if angles:
            records[position.id] = {"label": position.label, "position_m": position.position_m, "angles": angles}
    return records


def write_projection(output, name, camera, projected, prompt):
    overlay = COLORS[projected.semantic]
    extent = np.tile([camera.width, camera.height], 2)
    for item in projected.grounding:
        x0, y0, x1, y1 = np.rint(np.asarray(item.box) * extent).astype(int)
        x0, y0 = min(x0, camera.width - 1), min(y0, camera.height - 1)
        x1, y1 = min(x1 - 1, camera.width - 1), min(y1 - 1, camera.height - 1)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (249, 242, 220), 1)
        cv2.putText(overlay, item.id, (x0 + 2, min(y0 + 12, camera.height - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (249, 242, 220), 1, cv2.LINE_AA)
    save_rgb(output / f"{name}.png", overlay)
    np.savez_compressed(output / f"{name}.npz", semantic=projected.semantic, coarse_depth=projected.depth,
                        coarse_validity=projected.valid)
    return {"camera": camera_record(camera), "prompt": prompt, "grounding": [asdict(item) for item in projected.grounding],
            "map_coverage": float(projected.valid.mean())}


def project_plan(path, output, size, names):
    plan = load_plan(path, size, legacy_size=(512, 512))
    views = cameras(plan, names, inspections=True)
    output.mkdir(parents=True, exist_ok=False)
    records = {name: write_projection(output, name, camera, plan.layout.project(camera), plan.text(camera, name))
               for name, camera in views}
    positions = position_records(plan, views)
    write_report(output / "projection.json", {"map_sha256": layout_hash(plan), "views": records,
                                               "camera_positions": positions})
    if positions:
        first = views[0][1]
        coverage = {name: row["map_coverage"] for name, row in records.items()}
        write_gallery(output, plan.layout, positions, coverage, (first.width, first.height), projected=True)


def save_render(output, name, obs, *, rgb_only=False, display_rgb=None):
    rgb = obs.rgb if display_rgb is None else display_rgb
    save_rgb(output / f"{name}.png", np.rint(rgb.clip(0, 1) * 255).astype(np.uint8))
    if not rgb_only:
        np.savez_compressed(output / f"{name}.npz", **vars(obs))


def repair_coverage(world, proposal, fusion, camera, rgb, observation, gaps, sky, layout):
    accepted = fusion["status"] == "accepted"
    result = proposal.history[-1].observation if accepted else observation
    geometry_pixels = int((gaps & result.visibility).sum())
    if not geometry_pixels:
        proposal, result = world, observation
        if accepted:
            fusion = fusion | {"status": "repair_held", "added": 0}

    sky_pixels = 0
    if sky is not None:
        eligible = sky & gaps & ~result.visibility & ~layout.valid
        if eligible.any():
            background = (DirectionalSky(camera, np.where(eligible[..., None], rgb, 0), eligible)
                          if world.sky is None else world.sky.extend(camera, rgb, eligible))
            sky_pixels = int((gaps & ~result.visibility & (background.project(camera)[..., 3] > 0)).sum())
            if sky_pixels:
                proposal = replace(proposal, sky=background)
                if not geometry_pixels:
                    fusion = fusion | {"status": "sky_repaired"}
    return proposal, fusion | {"repaired_geometry_pixels": geometry_pixels, "repaired_sky_pixels": sky_pixels,
                               "gap_pixels_remaining": int(gaps.sum()) - geometry_pixels - sky_pixels}


def rollout(plan, route, world, renderer, painter, estimator, output, memory, report, *, persistent,
            verifier=None, map_attempts=1, ground_segmenter=None, separate_sky=False, repair_holes=False):
    if separate_sky and ground_segmenter is None:
        raise ValueError("Depth-free sky needs a semantic segmenter.")
    if repair_holes and (not persistent or world.cloud is None):
        raise ValueError("Hole repair needs a saved, persistent world.")
    frames = output / "views"
    frames.mkdir()
    before_revisit = None
    calls = 0
    seed_offset = len(plan.route) if repair_holes else 0
    seeds = {name: (plan.seed + index + seed_offset) % 2**63 for index, (name, _) in enumerate(plan.route)}
    for name, camera in route:
        folder = frames / name
        folder.mkdir()
        tick = perf_counter()
        with memory.measure(f"{name}_prior_render"):
            obs = world.render(camera, renderer)
        projected = plan.layout.project(camera)
        sky_guide = None
        if separate_sky and world.sky is not None:
            sky_guide = world.sky.project(camera)
            # Keep the sky only in rays with neither prior geometry nor a planned surface.
            sky_guide[obs.visibility | projected.valid] = 0
        preserved_sky = np.zeros_like(obs.visibility) if sky_guide is None else sky_guide[..., 3] > 0
        gaps = edit = None
        if repair_holes:
            gaps = ~obs.visibility & ~preserved_sky
            edit = (cv2.dilate(gaps.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~preserved_sky
        condition = Condition(obs, projected, sky_guide, edit)
        ground_only = plan.is_ground_only(name)
        if ground_only and ground_segmenter is None:
            raise ValueError(f"{name} needs --ground-segmenter.")
        preserve = painter.preserve(condition) if ground_segmenter is not None or repair_holes else obs.known
        preserve_depth = preserve & obs.known & ~preserved_sky
        arrays = condition.arrays()
        if repair_holes:
            arrays["gap_mask"] = gaps
        np.savez_compressed(folder / "condition.npz", **arrays, preserve=preserve)
        row = {"id": name, "camera": camera_record(camera), "prompt": plan.text(camera, name),
               "known_fraction": float(obs.known.mean()), "map_coverage": float(projected.valid.mean()),
               "grounding": [asdict(item) for item in projected.grounding], "diffusion": False}
        if ground_segmenter is not None:
            row["inpaint_preserved_fraction"] = float(preserve.mean())
            row["ground_only"] = ground_only
        if separate_sky:
            row["sky_preserved_pixels"] = int(preserved_sky.sum())
        if repair_holes:
            row["gap_pixels_before"] = int(gaps.sum())
        if (repair_holes and not gaps.any()) or obs.known.all() or (sky_guide is not None and preserve.all()):
            row["status"] = "render_only"
        else:
            attempts = []
            for attempt in range(map_attempts):
                seed = (seeds[name] + attempt * len(plan.route)) % 2**63
                attempt_dir = folder if verifier is None else folder / "attempts" / f"{attempt:02d}"
                attempt_dir.mkdir(parents=True, exist_ok=True)
                phase = name if verifier is None else f"{name}_{attempt:02d}"
                with memory.measure(f"{phase}_sdxl"):
                    rgb = painter(row["prompt"], plan.negative, condition, seed)
                calls += 1
                save_rgb(attempt_dir / "generated.png", rgb)
                check = verifier.check(rgb, projected) if verifier is not None else None
                if check is not None:
                    write_report(attempt_dir / "map-verification.json", check)
                    save_rgb(attempt_dir / "landmarks.png", detection_overlay(rgb, check))
                depth = confidence = ground = sky_pixels = None
                if map_check_allows_fusion(check, ground_only=ground_only):
                    with memory.measure(f"{phase}_da3"):
                        depth, confidence = estimator(rgb, camera)
                    if separate_sky:
                        ground, sky_probability = ground_segmenter.probabilities(rgb, include_sky=True)
                        sky_pixels = sky_probability >= .50
                        sky_block = sky_pixels | preserved_sky
                        original_confidence = confidence
                        confidence = np.where(sky_block, 0., confidence)
                    elif ground_segmenter is not None:
                        ground = ground_segmenter(rgb)
                with memory.measure(f"{phase}_fusion"):
                    margins = (0, 5, 9, 13, 21, 33) if ground is not None else (
                        (0, 5, 9, 13) if verifier is not None else (0,))
                    for margin in margins:
                        updated_world, aligned, fusion = fuse(
                            world, renderer, camera, rgb, depth, confidence, obs, projected,
                            persistent=persistent, guard_margin_px=margin, map_verification=check,
                            ground=ground, preserve=preserve_depth if ground is not None or repair_holes else None,
                            landmarks=plan.layout.landmarks if ground is not None else (),
                            ground_only=ground_only, update_mask=gaps,
                        )
                        if fusion["status"] != "prior_render_held":
                            break
                    if repair_holes:
                        updated_world, fusion = repair_coverage(
                            world, updated_world, fusion, camera, rgb, obs, gaps, sky_pixels, projected)
                if depth is not None:
                    arrays = {"depth": depth, "confidence": confidence}
                    if ground is not None:
                        arrays["ground_probability"] = ground
                    if sky_pixels is not None:
                        arrays.update(sky_probability=sky_probability, sky_excluded=sky_block,
                                      confidence_before_sky=original_confidence)
                        fusion["sky_segmented_pixels"] = int(sky_pixels.sum())
                        fusion["sky_new_inpaint_pixels"] = int((sky_pixels & ~preserve).sum())
                        fusion["sky_finite_depth_held_pixels"] = int((sky_block & (original_confidence >= .30)).sum())
                    if aligned is not None:
                        arrays["aligned_depth"] = aligned
                    np.savez_compressed(attempt_dir / "da3.npz", **arrays)
                if verifier is not None:
                    trace = {"attempt": attempt, "seed": seed, **fusion, "guard_margin_px": margin}
                    attempts.append(trace)
                    write_report(attempt_dir / "attempt.json", trace)
                    print(f"{phase}: {fusion['status']}, map {check['status']}, "
                          f"alignment {fusion.get('calibration', {}).get('status', 'skipped')}", flush=True)
                if fusion["status"] in {"accepted", "sky_repaired"}:
                    world = updated_world
                    if not repair_holes and world.sky is None and sky_pixels is not None and sky_pixels.any():
                        sky_rgb = np.where(sky_pixels[..., None], rgb, 0)
                        world = replace(world, sky=DirectionalSky(camera, sky_rgb, sky_pixels))
                    break
            row.update(fusion, diffusion=True, seed=seed)
            if verifier is not None:
                row.update(attempts=attempts, guard_margin_px=margin)
                for name_ in ("generated.png", "da3.npz", "landmarks.png", "map-verification.json"):
                    if (attempt_dir / name_).is_file():
                        copyfile(attempt_dir / name_, folder / name_)
            if fusion["status"] in {"accepted", "sky_repaired"}:
                world.save(output / "world.npz", map_sha256=report["map_sha256"])
        with memory.measure(f"{name}_updated_render"):
            updated = world.render(camera, renderer)
        save_render(folder, "render", updated, display_rgb=world.display_rgb(camera, updated))
        row.update(gaussians=0 if world.cloud is None else len(world.cloud), seconds=perf_counter() - tick)
        report["views"].append(row)
        report["diffusion_calls"] = calls
        write_report(output / "run.json", report)
        print(f"{name}: {row['status']} ({row['gaussians']} Gaussians)", flush=True)
        if world.cloud is None and verifier is None:
            raise RuntimeError("The initial view yielded no supported Gaussian surfaces. See run.json for the diagnostic.")
        if before_revisit is None and world.cloud is not None:
            before_revisit = updated
            initial_camera = camera
            initial_name = name

    if before_revisit is None:
        raise RuntimeError("No camera passed landmark verification and geometry fusion. See the generated attempt evidence.")
    with memory.measure("final_renders"):
        after_revisit = world.render(initial_camera, renderer)
        report["revisit"] = deltas(before_revisit, after_revisit, before_revisit.known)
        report["revisit"]["known_before"] = float(before_revisit.known.mean())
        report["revisit"]["known_after"] = float(after_revisit.known.mean())
        rendered = output / "final"
        rendered.mkdir()
        save_render(rendered, f"{initial_name}-revisit", after_revisit, display_rgb=world.display_rgb(initial_camera, after_revisit))
        inspection = {}
        for name, camera in plan.inspections:
            view = world.render(camera, renderer)
            save_render(rendered, name, view, display_rgb=world.display_rgb(camera, view))
            inspection[name] = {"camera": camera_record(camera), "known_fraction": float(view.known.mean())}
        report["inspection"] = inspection
    if not (output / "world.npz").exists():
        world.save(output / "world.npz", map_sha256=report["map_sha256"])
    return world


def generate(args):
    plan = load_plan(args.plan, args.size)
    verifier = LandmarkVerifier.from_plan(
        args.plan, plan.layout, getattr(args, "landmark_detector", None),
        classifier_checkpoint=getattr(args, "landmark_classifier", None),
    )
    map_attempts = getattr(args, "map_attempts", 1)

    import torch

    from .model import base_hash
    from .ground import GroundSegmenter
    from .sdxl import DepthEstimator, Diffusion
    from ..cuda import MemoryBudget, Renderer

    route = cameras(plan, args.views)
    size = [route[0][1].width, route[0][1].height]
    if any(side < 64 or side % 8 for side in size):
        raise ValueError("SDXL image dimensions must be at least 64 and divisible by 8.")
    map_key = layout_hash(plan)
    world = World() if args.state is None else World.load(args.state, map_sha256=map_key)
    weights = {group: getattr(args, group) for group in VARIANTS[args.variant]}
    sdxl_sha = base_hash(args.sdxl)
    budget = BUDGET
    if (args.group_offload or args.low_vram) and torch.cuda.is_available():
        budget = torch.cuda.get_device_properties(0).total_memory
    memory = MemoryBudget(budget, reserve_bytes=(256 if args.low_vram else 512) * 2**20)
    group_offload = args.low_vram or (args.group_offload and memory.allowance < 6 * 2**30)
    offload_type = "leaf_level" if args.low_vram else "block_level"
    depth_device = "cpu" if args.low_vram else "cuda"
    checkpoint = getattr(args, "ground_segmenter", None)
    ground_segmenter = GroundSegmenter(checkpoint) if checkpoint is not None else None
    separate_sky = getattr(args, "separate_sky", False)
    repair_holes = getattr(args, "repair_holes", False)
    strength = getattr(args, "grounding_strength", 1.0)
    painter = Diffusion(args.sdxl, weights, base_sha256=sdxl_sha, steps=args.steps, cfg=args.cfg,
                        group_offload=group_offload, offload_type=offload_type, coherent_mask=ground_segmenter is not None,
                        grounding_strength=strength)
    estimator = DepthEstimator(args.da3, device=depth_device)
    report = {"status": "running", "variant": args.variant, "map_sha256": map_key, "input_sha256": digest(args.plan),
              "size_px": size, "seed": plan.seed, "steps": args.steps, "cfg": args.cfg, "group_offload": group_offload,
              "grounding_strength": strength,
              "offload_type": offload_type if group_offload else "model", "depth_device": depth_device,
              "vae_tiling": args.low_vram and max(size) >= 1024,
              "state_sha256": digest(args.state) if args.state is not None else None,
              "camera_positions": position_records(plan, route),
              "adapters": {group: digest(path) for group, path in weights.items()},
              "sdxl": str(args.sdxl), "sdxl_unet_sha256": sdxl_sha,
              "da3_metric": str(args.da3), "da3_weights_sha256": digest(args.da3 / "model.safetensors"), "views": []}
    if verifier is not None:
        report["landmark_verification"] = verifier.record()
        report["map_attempts_per_view"] = map_attempts
    if ground_segmenter is not None:
        report["ground_registration"] = {"model": "SegFormer", "weights_sha256": digest(checkpoint / "model.safetensors"),
                                         "holdout_median_absrel_max": .12, "holdout_p75_absrel_max": .22}
    if separate_sky:
        report["sky_policy"] = {"semantic_probability_minimum": .50, "mode": "directional_background"}
    if repair_holes:
        report["repair_holes"] = True
    args.output.mkdir(parents=True, exist_ok=False)
    write_report(args.output / "run.json", report)
    start = perf_counter()
    try:
        with memory:
            renderer = Renderer(far_plane=FAR)
            report["gsplat_version"] = renderer.version
            rollout(plan, route, world, renderer, painter, estimator, args.output, memory, report,
                    persistent=args.variant != "no-memory", verifier=verifier, map_attempts=map_attempts,
                    ground_segmenter=ground_segmenter, separate_sky=separate_sky, repair_holes=repair_holes)
        report["status"] = "completed"
        report["world_sha256"] = digest(args.output / "world.npz")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(vram=memory.report(), seconds=perf_counter() - start)
        write_report(args.output / "run.json", report)


def render_saved(args):
    from ..cuda import MemoryBudget, Renderer

    plan = load_plan(args.plan, args.size)
    world = World.load(args.state, map_sha256=layout_hash(plan))
    views = cameras(plan, args.views, inspections=True)
    coverage = {}
    rgb_only = getattr(args, "rgb_only", False)
    memory = MemoryBudget(BUDGET)
    args.output.mkdir(parents=True, exist_ok=False)
    with memory:
        renderer = Renderer(far_plane=FAR)
        for name, camera in views:
            with memory.measure(name):
                obs = world.render(camera, renderer)
            save_render(args.output, name, obs, rgb_only=rgb_only, display_rgb=world.display_rgb(camera, obs))
            coverage[name] = float(obs.visibility.mean())
    positions = position_records(plan, views)
    write_report(args.output / "render.json", {"world_sha256": digest(args.state), "vram": memory.report(),
                                              "cameras": {name: camera_record(camera) for name, camera in views},
                                              "camera_positions": positions, "coverage": coverage,
                                              "rgb_only": rgb_only, "directional_sky": world.sky is not None})
    if positions:
        first = views[0][1]
        write_gallery(args.output, plan.layout, positions, coverage, (first.width, first.height))

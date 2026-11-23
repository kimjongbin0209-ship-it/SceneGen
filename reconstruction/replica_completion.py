"""Repeat the single-view completion experiment on a fixed Replica RGB-D split."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import gc
import json

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS
from pose_validation.__main__ import write_report
from .bundle import digest
from .completion import BUDGET, CFG, STEPS, STRENGTH, generate, save_rgb
from .completion_geometry import GATE, MIN_OVERLAP, STRIDE, check_protected, depth_tolerance, project
from .completion_metrics import seam_holdout, seam_metrics
from .geometry import Camera, fit_depth, initialize, interior, merge, nearest_observations, pixels_at
from .metrics import ALPHA, error_statistics
from .re10k import CapturedPose, estimate_one
from .replica_metrics import inspect, pooled
from .replica_source import ARCHIVE, MAGS, MAGS_RELEASE, SCENES, mags_archive, read_photo


NATIVE = (1200, 680)
SIZE = (600, 340)
NATIVE_K = np.array([[600., 0., 599.5], [0., 600., 339.5], [0., 0., 1.]])
DEPTH_SCALE = 6553.5
MAX_SHOTS = 6
MAX_ACCEPTED = 3
SEED = 378031
MIN_REGION = 64
NEGATIVE = "new furniture, blocked doorway, people, text, fisheye, warped geometry, new doors"


@dataclass
class ReplicaView:
    id: str
    index: int
    camera: Camera
    rgb_path: Path
    depth_path: Path
    native: tuple
    depth_scale: float

    def read_rgb(self):
        bgr = read_photo(self.rgb_path)
        if bgr.shape[:2] != self.native[::-1]:
            raise ValueError(f"Unexpected Replica RGB size for {self.id}.")
        size = self.camera.width, self.camera.height
        return cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    def read_depth(self):
        depth = cv2.imread(str(self.depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.shape != self.native[::-1]:
            raise ValueError(f"Invalid Replica uint16 depth for {self.id}.")
        size = self.camera.width, self.camera.height
        resized = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST_EXACT)
        metric = resized.astype(np.float32) / self.depth_scale
        return np.where((metric > 0.03) & (metric < 20.) & (resized != 65535), metric, 0)


def quaternion_rotation(q):
    axis_norm = np.linalg.norm(q[:3])
    if axis_norm == 0:
        return np.eye(3)
    return cv2.Rodrigues(q[:3] * (2 * np.arctan2(axis_norm, q[3]) / axis_norm))[0]


def load_split(root, plan_file):
    plan = json.loads(plan_file.read_text())
    scene = plan["scene"]
    inputs, tests, candidates = (plan[key] for key in ("input_indices", "inspection_indices", "candidate_indices"))
    if len(inputs) != 9 or len(tests) != 4 or len(set(inputs + tests + candidates)) != 13 + len(candidates):
        raise ValueError("Expected disjoint fixed input, inspection, and completion cameras.")
    mags = plan.get("release") == MAGS_RELEASE
    if mags:
        if scene not in MAGS:
            raise ValueError(f"Unsupported Replica scene {scene}.")
        directory = root / scene / plan["agent"]
        trajectory_path = directory / "groundtruth.txt"
        trajectory = np.loadtxt(trajectory_path)
        fx, fy, cx, cy, width, height = np.loadtxt(directory / "intrinsics.txt")
        native = size = (int(width), int(height))
        intrinsic = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        depth_scale = 1000.
    else:
        if scene not in SCENES:
            raise ValueError(f"Unsupported Replica scene {scene}.")
        directory = root / scene / "results"
        trajectory_path = root / scene / "traj.txt"
        trajectory = np.loadtxt(trajectory_path).reshape(-1, 4, 4)
        native, size, intrinsic, depth_scale = NATIVE, SIZE, NATIVE_K, DEPTH_SCALE

    def camera(index):
        if not 0 <= index < len(trajectory):
            raise ValueError(f"Invalid frame {index}.")
        if mags:
            c2w = np.eye(4)
            c2w[:3, :3] = quaternion_rotation(trajectory[index, 4:8])
            c2w[:3, 3] = trajectory[index, 1:4]
        else:
            c2w = trajectory[index].copy()
        # Both releases use OpenGL camera-to-world; depth uses positive camera Z.
        c2w[:3, 1:3] *= -1
        np.testing.assert_allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-5)
        pose = CapturedPose(c2w[:3, 3])
        return Camera(pose, intrinsic, *native, np.linalg.inv(c2w)[:3]).resized(*size)

    def view(label, index):
        rgb = directory / (f"rgb/{index:06d}.png" if mags else f"frame{index:06d}.jpg")
        depth = directory / (f"depth/{index:06d}.png" if mags else f"depth{index:06d}.png")
        return ReplicaView(label, index, camera(index), rgb, depth, native, depth_scale)

    refs = [view(f"I{i+1}", index) for i, index in enumerate(inputs)]
    held = [view(f"E{i+1}", index) for i, index in enumerate(tests)]
    return plan, refs, held, {i: camera(i) for i in candidates}, digest(trajectory_path)


def camera_record(camera):
    return {"center_m": camera.pose.center_m.tolist(), "intrinsic": camera.intrinsic.tolist(),
            "world_to_camera_m": camera.world_to_camera.tolist()}


def view_record(view):
    return {"id": view.id, "frame": view.index, **camera_record(view.camera),
            "rgb_sha256": digest(view.rgb_path), "depth_sha256": digest(view.depth_path)}


def measured_points(priors):
    points = []
    for camera, depth, valid in priors:
        pixels = valid[1::2, 1::2]
        rays = camera.rays()[1::2, 1::2][pixels]
        z = depth[1::2, 1::2][pixels]
        points.append(camera.pose.center * CELL_METERS + rays * z[:, None])
    return SimpleNamespace(means=np.concatenate(points).astype(np.float32))


def reconstruct(references, model, report, memory, folder):
    world, history = None, []
    folder.mkdir()
    for view in references:
        rgb, observed = view.read_rgb(), view.read_depth()
        with memory.measure(f"initial_{view.id}"):
            raw = estimate_one(model, rgb, view.camera)
            calibrated, fit = fit_depth(raw, observed, observed > 0)
            layer = initialize(view.camera, rgb, calibrated, STRIDE, 1 << len(history))
            prior_depths = [(camera, np.where(stable, depth, 0)) for camera, depth, stable in history]
            world, fusion = merge(world, layer, view.camera, prior_depths, 3.0)
        history.append((view.camera, observed, interior(observed)))
        report["inputs"].append(view_record(view) | {"depth_fit": fit, "fusion": fusion, "gaussians": len(world)})
        np.save(folder / f"{view.id}-da3.npy", raw, allow_pickle=False)
        np.save(folder / f"{view.id}-calibrated.npy", calibrated, allow_pickle=False)
        print(f"{view.id} frame {view.index}: {len(world)} gaussians", flush=True)
    return world, history


@dataclass
class Visibility:
    known: np.ndarray
    hole: np.ndarray
    observed_depth: np.ndarray


def visibility(camera, render, observed):
    _, depth = nearest_observations(observed, camera, 2.0)
    stable = render.trusted & (depth > 0) & (np.abs(render.depth - depth) <= depth_tolerance(depth))
    raw_hole = (render.alpha < ALPHA) & (render.points <= 0) & (depth <= 0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw_hole.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_REGION
    keep[0] = False
    return Visibility(stable, keep[labels], depth)


def choose_view(world, candidates, observed, exhausted, renderer):
    best, choices = None, []
    for index, camera in candidates.items():
        if index in exhausted:
            continue
        prior = project(world, camera, renderer)
        masks = visibility(camera, prior, observed)
        coverage = {"frame": index, "overlap": float(masks.known.mean()), "hole_rays": int(masks.hole.sum())}
        choices.append(coverage)
        if coverage["overlap"] >= MIN_OVERLAP and coverage["hole_rays"] >= MIN_REGION:
            if best is None or coverage["hole_rays"] > best[0]["hole_rays"]:
                best = coverage, camera, prior, masks
    return best, choices


def make_guide(world, prior, visibility):
    """Carry approved colors through reprojection and initialize blank pixels from their boundary."""
    trust = prior.trusted & ((visibility.observed_depth == 0) | visibility.known)
    guide = np.rint(prior.rgb * 255).astype(np.uint8)
    guide[trust] = np.rint(world.rgb[prior.index[trust]] * 255).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels((~trust).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((labels.max() + 1, 3), np.uint8)
    colors[labels[trust]] = guide[trust]
    guide[~trust] = cv2.GaussianBlur(colors[labels], (15, 15), 0)[~trust]
    # The border may include uncertain pixels and one latent cell of context.
    edit = cv2.dilate(visibility.hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    return guide, edit


def violates_observations(layer, history):
    too_close = np.zeros(len(layer), dtype=bool)
    for camera, depth, stable in history:
        uv, z = camera.project(layer.means)
        pixels, inside = pixels_at(uv, camera)
        x, y = pixels.T
        expected = depth[y, x]
        too_close |= inside & (z > 0.03) & stable[y, x] & (z < expected - depth_tolerance(expected))
    return too_close


def apply_completion(world, layer, from_hole, camera, prior, masks, history, snapshots, renderer):
    raw = layer.take(from_hole)
    xy, z = camera.project(raw.means)
    pixels, inside = pixels_at(xy, camera)
    x, y = pixels.T
    near_hole = cv2.dilate(masks.hole.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    trusted_geometry = inside & (z > 0.03) & (np.linalg.norm(raw.normals, axis=1) > 0.5) & near_hole[y, x]
    stable = raw.take(trusted_geometry)
    blocked = violates_observations(stable, history)
    safe = stable.take(~blocked)
    fused, info = merge(world, safe, camera, [(cam, np.where(p.trusted, p.points, 0)) for cam, p in snapshots], 3.0)
    status = {"source_hole_centers": len(raw), "consistent_source_centers": len(stable),
              "free_space_rejected": int(blocked.sum()), **info, "accepted": False}
    if not info["added"]:
        return world, None, status | {"reason": "no_supported_new_gaussians"}
    prediction = project(fused, camera, renderer)
    fills = (masks.hole & (prediction.alpha >= ALPHA) & (prediction.points > 0) &
             (np.abs(prediction.depth - prediction.points) <= depth_tolerance(prediction.depth)))
    status["covered_candidate_hole"] = int(fills.sum())
    if not fills.any():
        return world, None, status | {"reason": "no_rendered_new_surface"}
    passed, checks = check_protected(fused, [*snapshots, (camera, prior)], renderer)
    status["protection"] = checks
    if not passed:
        return world, None, status | {"reason": "previous_surfaces_changed"}
    return fused, prediction, status | {"accepted": True}


def complete(world, history, refs, candidates, renderer, memory, sdxl, checkpoint, output, report, inpaint=None):
    import torch
    from depth_anything_3.api import DepthAnything3
    from .cuda import fit_affine

    observed = measured_points(history)
    with memory.measure("reference_projections"):
        projections = [(view.camera, project(world, view.camera, renderer)) for view in refs]
    worlds = {"initial": world, "scale": world, "affine": world}
    snapshots = {arm: list(projections) for arm in ("scale", "affine")}
    exhausted, attempts, seam = set(), {}, {"scale": [], "affine": []}
    accepted = 0
    report["stop_reason"] = "attempt_budget"
    for number in range(1, MAX_SHOTS + 1):
        label = f"S{number}"
        with memory.measure(f"{label}_scout"):
            pick, scores = choose_view(worlds["scale"], candidates, observed, exhausted, renderer)
        report["scout"].append(scores)
        if pick is None:
            report["stop_reason"] = "no_eligible_hole_with_overlap"
            break
        score, camera, prior, masks = pick
        index = score["frame"]
        attempts[index] = attempts.get(index, 0) + 1
        seed = SEED + number - 1
        shot = {"id": label, **score, **camera_record(camera), "seed": seed, "arms": {}}
        report["shots"].append(shot)
        print(f"{label}: {score}, seed {seed}", flush=True)
        folder = output / label
        folder.mkdir()
        guide, edit = make_guide(worlds["scale"], prior, masks)
        save_rgb(folder / "guide.png", guide)
        cv2.imwrite(str(folder / "hole.png"), masks.hole.astype(np.uint8) * 255)
        cv2.imwrite(str(folder / "edit.png"), edit.astype(np.uint8) * 255)
        generated, generation = generate(sdxl, guide, edit, seed, memory, label,
                                         prompt=report["prompt"], negative=NEGATIVE, size=report["sdxl_size_px"],
                                         inpaint=inpaint)
        save_rgb(folder / "sdxl.png", generated)
        rgb = cv2.resize(generated, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
        save_rgb(folder / "rgb.png", rgb)
        shot.update({"sdxl": generation, "rgb_sha256": digest(folder / "rgb.png"),
                     "edit_sha256": digest(folder / "edit.png"), "hole_sha256": digest(folder / "hole.png")})
        with memory.measure(f"{label}_DA3"):
            model = DepthAnything3.from_pretrained(checkpoint).eval().to("cuda")
            raw = estimate_one(model, rgb, camera)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        np.save(folder / "da3.npy", raw, allow_pickle=False)
        fit_mask = masks.known & ~seam_holdout(camera)
        try:
            depth, fit = fit_depth(raw, masks.observed_depth, fit_mask)
        except ValueError as error:
            for arm in ("scale", "affine"):
                shot["arms"][arm] = {"accepted": False, "reason": str(error)}
            if attempts[index] == 2:
                exhausted.add(index)
            print(f"{label}: {error}", flush=True)
            continue
        np.save(folder / "calibrated.npy", depth, allow_pickle=False)
        shot["calibration"] = fit
        layer = initialize(camera, rgb, depth, STRIDE, 1 << (len(refs) + number - 1))
        xy, _ = camera.project(layer.means)
        pix, inside = pixels_at(xy, camera)
        from_hole = inside & masks.hole[pix[:, 1], pix[:, 0]]
        with memory.measure(f"{label}_affine"):
            alternate = project(worlds["affine"], camera, renderer)
            fitted, affine = fit_affine(worlds["affine"], layer, camera, renderer, fit_mask=fit_mask & alternate.trusted)
            shot["affine"] = affine
            shot["seam"], errors = seam_metrics(alternate, masks, layer, fitted, camera, renderer)
        for name, incoming, before in (("scale", layer, prior), ("affine", fitted, alternate)):
            with memory.measure(f"{label}_fusion_{name}"):
                fused, projection, status = apply_completion(worlds[name], incoming, from_hole, camera, before,
                                                              masks, history, snapshots[name], renderer)
            shot["arms"][name] = status
            if status["accepted"]:
                worlds[name] = fused
                snapshots[name].append((camera, projection))
            print(f"{label} {name}: {status['added']} added, accepted={status['accepted']}", flush=True)
        if affine["accepted"] and shot["arms"]["affine"]["accepted"] and shot["arms"]["scale"]["accepted"]:
            for name in seam:
                seam[name].append(errors[name])
        if shot["arms"]["scale"]["accepted"]:
            accepted += 1
            exhausted.add(index)
        elif attempts[index] >= 2:
            exhausted.add(index)
        if accepted >= MAX_ACCEPTED:
            report["stop_reason"] = "accepted_view_budget"
            break
    report["seam_on_shared_fused_shots"] = {
        name: error_statistics(np.concatenate(values) if values else np.array([])) for name, values in seam.items()
    }
    report["accepted"] = {name: [shot["id"] for shot in report["shots"] if shot["arms"][name]["accepted"]]
                          for name in ("scale", "affine")}
    return worlds


def run(root, plan_file, output, sdxl, checkpoint, inpaint_arm=None):
    import torch
    from depth_anything_3.api import DepthAnything3
    from .cuda import MemoryBudget, Renderer

    from dataclasses import asdict

    from .inpaint import ARMS

    inpaint = ARMS[inpaint_arm] if inpaint_arm else None
    plan, refs, tests, candidates, trajectory_hash = load_split(root, plan_file)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    output.mkdir(parents=True, exist_ok=False)
    (output / "inspection").mkdir()
    mags = plan.get("release") == MAGS_RELEASE
    archive = mags_archive(plan["scene"]) if mags else ARCHIVE
    report = {"status": "running", "plan": plan, "plan_sha256": digest(plan_file), "archive": archive,
              "trajectory_sha256": trajectory_hash, "input_size_px": (refs[0].camera.width, refs[0].camera.height),
              "sdxl_size_px": (1024, 768) if mags else (960, 544),
              "prompt": plan["prompt"], "negative_prompt": NEGATIVE, "seed_start": SEED,
              "settings": {"min_overlap": MIN_OVERLAP, "min_hole_component_pixels": MIN_REGION,
                           "max_shots": MAX_SHOTS, "max_accepted_primary": MAX_ACCEPTED,
                           "strength": STRENGTH, "steps": STEPS, "cfg": CFG, "protection_gate": GATE,
                           "fit_geometry": "input-only measured depth, held-out seam spatial blocks excluded",
                           "guide_arm": "scale", "sdxl": str(sdxl), "da3": checkpoint,
                           "inpaint_arm": inpaint_arm, "inpaint": asdict(inpaint) if inpaint else None},
              "inputs": [], "shots": [], "scout": [], "inspection": [],
              "candidates": {i: camera_record(camera) for i, camera in candidates.items()}}
    memory = None
    try:
        with MemoryBudget(BUDGET) as memory:
            renderer = Renderer()
            report["gsplat"] = renderer.version
            with memory.measure("load_initial_DA3"):
                model = DepthAnything3.from_pretrained(checkpoint).eval().to("cuda")
            initial, history = reconstruct(refs, model, report, memory, output / "initial_depths")
            del model
            gc.collect()
            torch.cuda.empty_cache()
            worlds = complete(initial, history, refs, candidates, renderer, memory, sdxl, checkpoint, output, report,
                              inpaint)
            for name, world in worlds.items():
                np.savez_compressed(output / f"world-{name}.npz", **vars(world))
            reference_truth = [(camera, depth) for camera, depth, _ in history]
            errors = {name: [] for name in worlds}
            for view in tests:
                with memory.measure(f"inspect_{view.id}"):
                    row, pairs, arrays = inspect(view, worlds, reference_truth, renderer)
                report["inspection"].append(row | view_record(view))
                for name in worlds:
                    errors[name].append(pairs[name])
                np.savez_compressed(output / "inspection" / f"{view.id}.npz", **arrays)
                print(f"{view.id} frame {view.index}: " + ", ".join(f"{k} {v['novel_coverage']}" for k, v in row["arms"].items()),
                      flush=True)
            report["pooled"] = pooled(report["inspection"], errors)
        report["status"] = "completed"
    except Exception as error:
        report.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        if memory is not None:
            report["vram"] = memory.report()
        write_report(output / "metrics.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdxl", type=Path, required=True)
    parser.add_argument("--da3", required=True)
    parser.add_argument("--inpaint", help="Named arm from reconstruction.inpaint.ARMS; omit for the experiment-3 call.")
    args = parser.parse_args()
    run(args.data, args.plan, args.output, args.sdxl, args.da3, args.inpaint)


if __name__ == "__main__":
    main()

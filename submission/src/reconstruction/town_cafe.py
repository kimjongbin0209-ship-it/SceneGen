"""Compare the saved facade grid with map-free DA3 backprojection at the cafe."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS, yaw_difference
from pose_validation.__main__ import write_report
from pose_validation.datasets import Frame
from pose_validation.geometry import View, project, triangulate
from .bundle import digest
from .completion import BUDGET, pose_record, save_rgb
from .dl3dv_pairs import Anchors, calibrate_sparse
from .geometry import Camera, initialize, nearest_observations, pixels_at
from .metrics import ALPHA
from .town import RELIEF_M, load_world, save_world, sky_image
from .town_geometry import Town, camera_at
from .town_viewer import encode_world, write_viewer


BACKGROUND = (63, 70, 78)
STRIDE = 2
FACADES = {
    "W1": [(153, 0), (639, 0), (639, 359), (195, 359), (153, 323)],
    "W2": [(148, 0), (639, 0), (639, 359), (169, 359), (148, 339)],
}
# Pixel coordinates on the saved 640x360 references, selected from RGB.
REGIONS = {
    "W1": {
        "brick": [(226, 88, 242, 260), (356, 80, 410, 260)],
        "window": [(477, 117, 578, 243)], "door": [(295, 165, 317, 279)],
    },
    "W2": {
        "brick": [(236, 88, 253, 260), (394, 80, 458, 260)],
        "window": [(541, 118, 623, 244)], "door": [(322, 160, 345, 279)],
    },
}


@dataclass(frozen=True)
class Reference:
    name: str
    position: list
    camera: Camera
    rgb: np.ndarray
    depth: np.ndarray
    region: np.ndarray
    record: dict


def load_references(folder, plan, shots):
    references = []
    for (name, *position), shot in zip(plan["references"], shots, strict=True):
        camera = camera_at(*position)
        expected = pose_record(camera)
        if name != shot["id"] or any(not np.allclose(value, shot[key]) for key, value in expected.items()):
            raise ValueError(f"Camera {name} differs from the saved reference.")
        path = folder / "shots" / name
        raw_path = path / "sdxl.png"
        if digest(raw_path) != shot["rgb_sha256"]:
            raise ValueError(f"The saved image for {name} changed.")
        size = camera.width, camera.height
        shape = size[::-1]
        image = cv2.resize(cv2.imread(str(raw_path)), size, interpolation=cv2.INTER_AREA)
        guide = cv2.imread(str(path / "guide.png"))
        edited = cv2.imread(str(path / "synthesis-mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        image[~edited] = guide[~edited]
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [np.asarray(FACADES[name], np.int32)], 1)
        depth_path = path / "da3.npy"
        depth = np.load(depth_path, allow_pickle=False)
        if depth.shape != shape:
            raise ValueError(f"The saved {name} DA3 grid does not match the camera.")
        record = {
            "id": name, "pose": position, "seed": shot["seed"], "sdxl_sha256": shot["rgb_sha256"],
            "da3_sha256": digest(depth_path), "synthesis_fraction": float(edited.mean()), **expected,
        }
        references.append(Reference(name, position, camera, cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                    depth, mask.astype(bool), record))
    return references


def tracking_view(reference):
    camera = reference.camera
    size = (camera.width, camera.height)
    frame = Frame(reference.name, reference.name, camera.intrinsic, camera.world_to_camera, size)
    return View(frame, camera.intrinsic, size, np.empty((0, 2)), None)


def calibrate_pair(first, second):
    # Track from the blurrier second image towards the first one. The small blur
    # compensates for the original rasterized guide already present in W2.
    a = cv2.cvtColor(first.rgb, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(second.rgb, cv2.COLOR_RGB2GRAY)
    a = cv2.GaussianBlur(a, (0, 0), 1.2)
    q = cv2.goodFeaturesToTrack(b, maxCorners=1200, qualityLevel=.003, minDistance=5, blockSize=5)
    if q is None:
        raise ValueError("No image correspondences are available for camera-frame calibration.")
    options = {
        "winSize": (21, 21), "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01),
    }
    p, forward, error_forward = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
    reverse_points, reverse, error_reverse = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
    cycle = np.linalg.norm((q - reverse_points).reshape(-1, 2), axis=1)
    good = ((forward[:, 0] != 0) & (reverse[:, 0] != 0) & (cycle < .75)
            & (error_forward[:, 0] < 13) & (error_reverse[:, 0] < 13))
    p, q = p[good, 0], q[good, 0]
    v1, v2 = tracking_view(first), tracking_view(second)
    points, eligible, angles = triangulate(v1, v2, p, q)
    uv1, z1 = project(v1, points)
    uv2, z2 = project(v2, points)
    error = np.maximum(np.linalg.norm(uv1 - p[eligible], axis=1), np.linalg.norm(uv2 - q[eligible], axis=1))
    stable = ((error <= 1.5) & (z1 > .03) & (z2 > .03) & (z1 < 20) & (z2 < 20)
              & np.isfinite(points).all(axis=1))
    calibrated, fits = [], {}
    for ref, view, other, pixels, depths in ((first, v1, v2, p, z1), (second, v2, v1, q, z2)):
        anchors = Anchors(view, other, pixels[eligible][stable], depths[stable], {})
        fitted, fit = calibrate_sparse(ref.depth, anchors)
        if fitted is None:
            raise ValueError(f"Insufficient well-spread image matches for {ref.name}.")
        fits[ref.name] = fit
        calibrated.append(np.where(ref.region & (fitted > .03), fitted, np.nan))
    stats = {
        "round_trip_tracks": len(p), "triangulated_tracks": int(stable.sum()),
        "reprojection_median_px": float(np.median(error[stable])),
        "reprojection_p90_px": float(np.percentile(error[stable], 90)),
        "triangulation_angle_median_deg": float(np.median(angles[stable])), "fits": fits,
    }
    return calibrated, stats


def fuse_direct(references, depths):
    first, second = references
    anchor = initialize(first.camera, first.rgb, depths[0], STRIDE, 1)
    incoming = initialize(second.camera, second.rgb, depths[1], STRIDE, 2)
    screen, depth = nearest_observations(anchor, first.camera, 2.5)
    projected, z = first.camera.project(incoming.means)
    pixels, inside = pixels_at(projected, first.camera)
    x, y = pixels.T
    indices = screen[y, x]
    shared = inside & (z > .03) & (indices >= 0)
    agree = shared & (abs(z - depth[y, x]) <= np.maximum(.05, .02 * z))
    # Keep the first layer's surface in overlap, avoiding two opaque copies.
    # Retain newly seen rays from W2 and record disagreement on shared rays.
    sources = anchor.sources.copy()
    sources[indices[agree]] |= 2
    world = replace(anchor, sources=sources).append(incoming.take(~shared))
    return world, {
        "w1_centers": len(anchor), "w2_candidates": len(incoming),
        "w2_agreed": int(agree.sum()), "w2_conflicted": int((shared & ~agree).sum()),
        "w2_added": int((~shared).sum()), "gaussians": len(world),
    }


def matching_grid(path, plan, references):
    """Take the historical grid geometry and use the same input pixels for color."""
    cloud, _ = load_world(path)
    face = Town(plan).faces[2]
    a, b = face.plane_axes
    lo, hi, low, high = face.bounds
    points = cloud.means
    facade = ((cloud.normals[:, face.axis] == face.sign)
              & (abs(points[:, face.axis] - face.coordinate) <= RELIEF_M + 1e-5)
              & (points[:, a] >= lo) & (points[:, a] <= hi) & (points[:, b] >= low) & (points[:, b] <= high))
    grid = cloud.take(facade)
    original_centers = grid.means.copy()
    original_centers[:, face.axis] = face.coordinate
    selected = []
    for i, ref in enumerate(references):
        uv, z = ref.camera.project(original_centers)
        pixels, visible = pixels_at(uv, ref.camera)
        x, y = pixels.T
        keep = (grid.sources == (1 << i)) & visible & (z > .03) & ref.region[y, x]
        colors = ref.rgb[y[keep], x[keep]].astype(np.float32) / 255
        selected.append(replace(grid.take(keep), rgb=colors))
    control = selected[0].append(selected[1])
    if not len(control):
        raise ValueError("No historical cafe Gaussians match the source image crops.")
    return control


def build(probe, output):
    cv2.setNumThreads(1)
    report = json.loads((probe / "compare.json").read_text())
    folder = probe / "D"
    plan = json.loads((folder / "plan.json").read_text())
    archive = next(row for row in report["styles"] if row["id"] == "D")
    refs = load_references(folder, plan, archive["shots"])
    depths, calibration = calibrate_pair(*refs)
    direct, fusion = fuse_direct(refs, depths)
    control = matching_grid(folder / "world.npz", plan, refs)
    output.mkdir(parents=True, exist_ok=False)
    for label, world in (("grid", control), ("da3", direct)):
        save_world(output / f"{label}.npz", world, BACKGROUND)
    left, right = (np.asarray(ref.position, dtype=float) for ref in refs)
    mid = (left + right) / 2
    mid[2] = left[2] + .5 * yaw_difference(right[2], left[2])
    inspections = [("W1", left.tolist()), ("middle", mid.tolist()), ("W2", right.tolist())]
    cameras = [{"id": name, "pose": position, **pose_record(camera_at(*position))}
               for name, position in inspections]
    write_report(output / "build.json", {
        "input_references": [ref.record for ref in refs], "calibration": calibration, "fusion": fusion,
        "control_gaussians": len(control), "control_world_sha256": digest(folder / "world.npz"),
        "pixel_stride": STRIDE, "cameras": cameras, "regions": REGIONS, "facade_crops": FACADES,
        "world_sha256": {name: digest(output / f"{name}.npz") for name in ("grid", "da3")},
    })
    cam = refs[0].camera
    write_viewer({
        "title": "카페 코너 복원 비교", "initialScene": "da3", "initialTime": 1,
        "sceneLabels": {"grid": "기존 · 지도 표면", "da3": "DA3 · 직접 복원"},
        "inspectionLabels": ["W1", "중간", "W2"], "inspection_seconds": [0, 1, 2],
        "path": [[0, *left], [2, *right], [4, *left]],
        "size": [cam.width, cam.height], "focal": cam.focal, "center": cam.intrinsic[:2, 2].tolist(),
        "eyeY": float(cam.pose.center[1] * CELL_METERS),
        "ground_bounds_m": [8, 3.5, 10.6, 5.65], "sidewalks_m": [[9.2, 4., 10.1, 5.2]],
        "buildings": [next(b for b in plan["buildings"] if b["id"] == "corner-cafe")],
        "background": BACKGROUND, "mapFar": 28., "mapTriangles": [],
        "scenes": {name: encode_world(output / f"{name}.npz") for name in ("grid", "da3")},
    }, output / "cafe-corner-viewer.html")


def region_mask(shape, boxes):
    mask = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def local_relief(camera, depth, shared, regions):
    origin = camera.pose.center * CELL_METERS
    horizontal = (origin + camera.rays() * depth[..., None])[..., (0, 2)]
    brick = region_mask(depth.shape, regions["brick"]) & shared
    points = horizontal[brick]
    if len(points) < 50:
        raise ValueError("Not enough common brick pixels to estimate the diagnostic plane.")
    # Fit a vertical plane to the pictured brick, for measurement only.
    retained = points
    for _ in range(4):
        center = np.median(retained, axis=0)
        normal = np.linalg.svd(retained - center, full_matrices=False)[2][-1]
        residual = (points - center) @ normal
        spread = np.median(abs(residual - np.median(residual)))
        retained = points[abs(residual) <= max(.012, 3 * spread)]
    if (origin[[0, 2]] - center) @ normal < 0:
        normal = -normal
    signed = -(horizontal - center) @ normal
    stats = {}
    for item, boxes in regions.items():
        mask = region_mask(depth.shape, boxes)
        offsets = signed[mask & shared]
        stats[item] = {
            "rays": len(offsets), "common_fraction": float((mask & shared).sum() / mask.sum()),
            "median_m": float(np.median(offsets)) if len(offsets) else None,
            "p90_abs_m": float(np.percentile(abs(offsets), 90)) if len(offsets) else None,
        }
    return stats, signed


def render(folder, output):
    from .cuda import MemoryBudget, Renderer
    from .town_depth import render_depths

    report = json.loads((folder / "build.json").read_text())
    worlds, skies = {}, {}
    for name, checksum in report["world_sha256"].items():
        path = folder / f"{name}.npz"
        if digest(path) != checksum:
            raise ValueError(f"The saved {name} world changed.")
        worlds[name], skies[name] = load_world(path)
    output.mkdir(parents=True, exist_ok=False)
    renderer = Renderer()
    frames = {}
    with MemoryBudget(BUDGET) as memory:
        for row in report["cameras"]:
            name = row["id"]
            camera = camera_at(*row["pose"])
            frames[name], outputs = {}, {}
            for method, world in worlds.items():
                with memory.measure(f"{name}-{method}"):
                    rgb, alpha, crossed, depths, _ = render_depths(world, camera, renderer, False)
                rgb += (1 - alpha[..., None]) * (sky_image(camera, skies[method]).astype(np.float32) / 255)
                save_rgb(output / f"{name}-{method}.png", np.rint(rgb.clip(0, 1) * 255).astype(np.uint8))
                outputs[method] = {"alpha": alpha, "crossed": crossed, "depth": depths["opacity50"]}
            valid = {key: (data["alpha"] >= ALPHA) & data["crossed"] for key, data in outputs.items()}
            shared = valid["grid"] & valid["da3"]
            for method, data in outputs.items():
                summary = {"screen_alpha_coverage": float((data["alpha"] >= ALPHA).mean())}
                if name in report["regions"]:
                    regions = report["regions"][name]
                    summary["normal_relief"], data["normal_relief"] = local_relief(camera, data["depth"], shared, regions)
                frames[name][method] = summary
                np.savez_compressed(output / f"{name}-{method}.npz", **data)
    write_report(output / "render.json", {
        "frames": frames, "gsplat": renderer.version, "vram": memory.report(),
        "outcome": "Positive relief is behind the brick plane. No metric depth ground truth is available.",
    })


def main():
    parser = ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("build", "render"):
        command = subparsers.add_parser(action)
        command.add_argument("input", type=Path)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (build if args.action == "build" else render)(args.input, args.output)


if __name__ == "__main__":
    main()

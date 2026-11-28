"""Export a persistent Map-Guided world to the offline Gaussian viewer."""

from dataclasses import replace
import json
import os

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from ..bundle import digest
from ..geometry import initialize
from ..harbor_disocclusion import sky_layer
from ..town_viewer import encode_cloud, write_viewer
from .layout import FAR, camera_center, load_plan
from .run import cameras, layout_hash, position_records
from .world import World


NEUTRAL_SKY = (30, 44, 54)


def anchor_scene(folder, anchor, cloud):
    image = cv2.imread(str(folder / "generated.png"), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The RGB-D anchor needs the captured generated.png.")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with np.load(folder / "da3.npz", allow_pickle=False) as arrays:
        depth = arrays["aligned_depth"]
        confidence = arrays["confidence"]
    height, width = image.shape[:2]
    if depth.shape != (height, width) or confidence.shape != depth.shape:
        raise ValueError("The RGB-D anchor image and depth need the same dimensions.")
    camera = anchor.resized(width, height)
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    warm_surface = (red > blue + 12) & (red > green + 6)
    sky = (confidence <= .01) & (np.arange(height)[:, None] < .65 * height) & ~warm_surface
    depth_valid = np.isfinite(depth) & (depth > .3) & (depth < FAR) & ~sky
    fill = initialize(camera, rgb, np.where(depth_valid, depth, np.nan), 2, 0, max_depth_m=FAR)
    fill = replace(fill, covars=fill.covars * 1.10, opacity=np.full(len(fill), .89, np.float32))
    color = np.median(rgb[sky], axis=0) if sky.any() else NEUTRAL_SKY
    scene = encode_cloud(cloud.append(fill), color)
    scene["backgroundStart"] = len(cloud)
    if sky.any():
        _, scene["skyLayer"] = sky_layer(camera, [(camera, rgb, sky)])
    return scene


def route_frames(views, duration):
    records = []
    for time, (_, camera) in zip(np.linspace(0., duration, len(views)), views, strict=True):
        x, y, z = camera_center(camera)
        vx, vy, vz = camera.world_to_camera[2, :3]
        yaw = np.degrees(np.arctan2(vz, vx))
        pitch = np.degrees(np.arctan2(vy, np.hypot(vx, vz)))
        records.append([float(time), float(x), float(z), float(yaw), float(y), float(pitch)])
    if len(records) == 1:
        records.append([duration, *records[0][1:]])
    return records


def overview_pose(cloud, camera, cull_radius):
    low, high = cloud.means.min(axis=0), cloud.means.max(axis=0)
    center = (low + high) / 2
    yaw, pitch = 21., -37.
    a, b = np.radians((yaw, pitch))
    c, s, p, q = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    axes = np.array([[-s, 0., c], [c*q, -p, s*q], [c*p, q, s*p]])
    horizontal, vertical, forward = ((cloud.means - center) @ axes.T).T
    distance = float(np.maximum(np.abs(horizontal) * camera.focal / (.42 * camera.width) - forward,
                                np.abs(vertical) * camera.focal / (.42 * camera.height) - forward).max()
                     + 2 * cull_radius)
    extent = float(np.linalg.norm(cloud.means - center, axis=1).max() + cull_radius)
    return {"center": center.tolist(), "distance": distance, "minDistance": max(.3, min(distance, .40 * extent)),
            "maxDistance": max(distance * 1.8, extent), "yaw": yaw, "pitch": pitch}, extent


def export_viewer(args):
    plan = load_plan(args.plan, args.size)
    if not plan.positions:
        raise ValueError("The 3D camera picker needs camera_positions in the map plan.")
    world = World.load(args.state, map_sha256=layout_hash(plan))
    cloud = world.cloud
    core = encode_cloud(cloud, NEUTRAL_SKY)
    if world.sky is not None:
        sky = world.sky
        _, core["skyLayer"] = sky_layer(sky.camera, [(sky.camera, sky.rgb, sky.mask)])
    scenes = {"world": core}
    labels = {"world": "저장된 3D 표면"}
    by_name = dict(plan.route)
    if args.anchor is not None:
        name = args.anchor.name
        if name not in by_name or not any(np.allclose(key.camera.world_to_camera, by_name[name].world_to_camera)
                                          for key in world.history):
            raise ValueError("The anchor folder must identify a fused camera from this plan.")
        scenes["preview"] = anchor_scene(args.anchor, by_name[name], cloud)
        labels["preview"] = "RGB-D 보완 미리보기"

    defaults = [position.view_id(position.angles[0]) for position in plan.positions]
    default_route = [defaults[0], defaults[-1]] if len(defaults) > 1 else defaults
    route = cameras(plan, args.route or default_route)
    first = route[0][1]
    if not np.allclose(first.intrinsic, by_name[defaults[0]].intrinsic) or any(
        not np.allclose(camera.intrinsic, first.intrinsic) for _, camera in route
    ):
        raise ValueError("The viewer route and camera positions need matching camera intrinsics.")
    path = route_frames(route, args.duration)
    orbit, extent = overview_pose(cloud, first, core["cullRadius"])
    position_list = list(position_records(plan, plan.route).values())
    xz = np.asarray([position.position_m for position in plan.positions])[:, [0, 2]]
    walking_area = [*(xz.min(axis=0) - 1.2).tolist(), *(xz.max(axis=0) + 1.2).tolist()]
    title = json.loads(args.plan.read_text(encoding="utf-8")).get("title", "Map-Guided 월드")
    payload = {
        "title": f"{title} · 3D", "size": [first.width, first.height], "focal": first.focal,
        "center": first.intrinsic[:2, 2].tolist(), "eyeY": float(camera_center(first)[1]),
        "farPlane": max(FAR, orbit["maxDistance"] + extent + 4), "mapFar": FAR, "mapTriangles": [],
        "orbit": orbit, "ground_bounds_m": walking_area, "sidewalks_m": [walking_area], "walkSpeed": 1.0,
        "background": NEUTRAL_SKY, "initialScene": "world", "sceneLabels": labels if args.anchor else {}, "scenes": scenes,
        "buildings": [{"footprint_m": [item.lower[0], item.lower[2], item.upper[0], item.upper[2]]}
                      for item in plan.layout.landmarks],
        "path": path, "inspection_seconds": [], "cameraPositions": position_list,
    }
    gallery = args.state.parent / "views" / "gallery.html"
    if gallery.is_file():
        payload["referenceGallery"] = os.path.relpath(gallery, args.output)
        payload["referenceGalleryLabel"] = "카메라별 렌더 이미지"
    args.output.mkdir(parents=True, exist_ok=False)
    write_viewer(payload, args.output / "viewer.html")
    write_report(args.output / "viewer.json", {"world_sha256": digest(args.state), "plan_sha256": digest(args.plan),
                "gaussians": len(cloud), "default_scene": "world",
                "display_support_gaussians": scenes.get("preview", core)["count"] - len(cloud),
                "anchor": args.anchor.name if args.anchor is not None else None,
                "directional_sky": world.sky is not None,
                "positions": len(position_list), "camera_views": sum(len(item["angles"]) for item in position_list),
                "route": [name for name, _ in route], "path": path, "size_px": payload["size"]})

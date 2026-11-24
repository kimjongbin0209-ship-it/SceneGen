"""Plan and render the walk between the two generated harbor views."""

import json

import cv2
import numpy as np

from .harbor_camera_coverage import PLAN, walkable
from .harbor_dense_capture import write_json
from .harbor_endpoint_capture import SOURCES
from .harbor_map_patrol import camera
from .harbor_native_world import OUT, posed, projected_view
from .harbor_patrol_routes import interpolate
from .town import load_world


def walking_path():
    data = json.loads((OUT / "build.json").read_text())["sources"]
    a, b = [np.array(r["pose"]) for r in data]
    layout = json.loads(PLAN.read_text())["map"]

    def clear(p, q):
        return walkable(
            np.linspace(p, q, max(2, int(np.ceil(np.linalg.norm(q - p) / 0.04)) + 1)),
            layout,
            0.22,
        ).all()

    if clear(a[:2], b[:2]):
        vertices = np.stack([a[:2], b[:2]])
    else:
        xmin, zmin = np.minimum(a[:2], b[:2]) - 1
        xmax, zmax = np.maximum(a[:2], b[:2]) + 1
        x, z = np.meshgrid(np.arange(xmin, xmax, 0.15), np.arange(zmin, zmax, 0.15))
        candidates = np.c_[x.ravel(), z.ravel()]
        cost = np.linalg.norm(candidates - a[:2], axis=1) + np.linalg.norm(
            candidates - b[:2], axis=1
        )
        bend = next(
            p
            for p in candidates[np.argsort(cost)]
            if clear(a[:2], p) and clear(p, b[:2])
        )
        vertices = np.stack([a[:2], bend, b[:2]])
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    rows = []
    for xy, dist in zip(vertices, lengths, strict=True):
        t = dist / lengths[-1]
        rows.append([float(t * 4), *xy.tolist(), posed(a, b, t)[2]])
    return rows


def sky_rays(cam, observations=None):
    from .harbor_native_world import REFS

    rays = cam.rays().reshape(-1, 3)
    votes = np.zeros(len(rays), "i2")
    look = np.zeros(len(rays), "i2")
    if observations is None:
        observations = []
        for name in SOURCES:
            c = camera(json.loads((REFS / (name + ".json")).read_text())["pose"])
            im = cv2.imread(str(REFS / (name + ".png")))
            rgb = cv2.cvtColor(
                cv2.resize(im, (c.width, c.height), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            observations.append((c, rgb))
    for c, rgb in observations:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        d = rays @ c.world_to_camera[:, :3].T
        uv = (d @ c.intrinsic.T)[:, :2] / np.where(d[:, 2, None] > 0, d[:, 2, None], 1)
        px = np.rint(uv).astype(int)
        good = (
            (d[:, 2] > 0)
            & (px[:, 0] >= 0)
            & (px[:, 0] < c.width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < c.height)
        )
        x, y = px[good].T
        hue, sat, _ = hsv[y, x].T
        votes[good] += (hue >= 92) & (hue <= 121) & (sat > 36) & (y < c.height * 0.55)
        look[good] += 1
    return (
        (rays[:, 1] > 0.035) & ((votes > 0) | ((look == 0) & (rays[:, 1] > 0.15)))
    ).reshape(cam.height, cam.width)


def target():
    world, sky = load_world(OUT / "two-views.npz")
    path = walking_path()
    options = []
    for t in [1.0, 1.5, 2.0, 2.5, 3.0]:
        pose = interpolate(path, t)
        cam = camera(pose)
        obs = projected_view(world, cam, sky)
        unknown = ~obs.supported & ~sky_rays(cam)
        options.append((int(unknown.sum()), t, list(pose)))
    _, t, pose = max(options)
    cam = camera(pose).resized(1024, 576)
    obs = projected_view(world, cam, sky)
    mask = (~obs.supported) & (~sky_rays(cam))
    # The generator sees a context margin. Only the originally unsupported rays can add geometry.
    paint = cv2.dilate(mask.astype("u1"), np.ones((13, 13), "u1")) > 0
    cv2.imwrite(str(OUT / "middle-guide.png"), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "middle-mask.png"), paint.astype("u1") * 255)
    np.savez_compressed(
        OUT / "middle-input.npz",
        eligible=mask,
        known=obs.supported,
        depth=obs.depth,
        alpha=obs.alpha,
    )
    write_json(
        OUT / "route.json",
        {
            "path": path,
            "positions": [
                {"time": v, "pose": p, "non_sky_holes": n} for n, v, p in options
            ],
            "completion_time": t,
            "completion_pose": pose,
            "eligible": int(mask.sum()),
        },
    )
    print("middle target", t, int(mask.sum()), flush=True)


if __name__ == "__main__":
    target()

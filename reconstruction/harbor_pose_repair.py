"""Complete a measured walking-route disocclusion in the newly built pose world."""

import cv2
import numpy as np

from . import harbor_map_patrol as patrol
from . import harbor_native_completion as completion
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .harbor_dense_capture import DIRECTIONS, write_json
from .harbor_native_route import sky_rays
from .harbor_patrol_routes import interpolate


def repair_route(out, refs, rows, cams, images, scene, tours):
    dest = out / "completion"
    dest.mkdir(exist_ok=True)
    centers = np.array([r["pose"][:2] for r in rows[::DIRECTIONS]])
    options = []
    for tour in tours:
        path = tour["path"]
        # Inspect interior walking poses, including translated positions between keyframes.
        for t in np.linspace(
            0, path[-1][0], min(17, max(5, len(path))), endpoint=False
        )[1:]:
            p = interpolate(path, t)
            cam = patrol.camera(p)
            index = int(np.argmin(np.linalg.norm(centers - p[:2], axis=1))) * DIRECTIONS
            obs = render(scene, cam)
            local = list(
                zip(
                    cams[index : index + DIRECTIONS],
                    images[index : index + DIRECTIONS],
                    strict=True,
                )
            )
            holes = ~obs.supported & ~sky_rays(cam, local)
            if (obs.supported & (obs.alpha > 0.85)).sum() >= 250:
                options.append((int(holes.sum()), p, index))
    if not options or not max(n for n, _, _ in options):
        result = {
            "accepted": False,
            "reason": "No eligible walking-view hole with depth anchors",
            "inserted": 0,
            "pixels_filled": 0,
            "final_count": len(scene),
        }
        write_json(dest / "completion.json", result)
        return result
    _, pose, index = max(options, key=lambda o: o[0])
    cam = patrol.camera(pose).resized(1024, 576)
    obs = render(scene, cam)
    local = list(
        zip(
            cams[index : index + DIRECTIONS],
            images[index : index + DIRECTIONS],
            strict=True,
        )
    )
    holes = ~obs.supported & ~sky_rays(cam, local)
    mask = cv2.dilate(holes.astype("u1"), np.ones((13, 13), "u1")) > 0
    save_rgb(dest / "middle-guide.png", obs.rgb)
    cv2.imwrite(str(dest / "middle-mask.png"), mask.astype("u1") * 255)
    np.savez_compressed(
        dest / "middle-input.npz",
        eligible=holes,
        known=obs.supported,
        depth=obs.depth,
        alpha=obs.alpha,
    )
    angles = [
        abs((r["pose"][2] - pose[2] + 180) % 360 - 180)
        for r in rows[index : index + DIRECTIONS]
    ]
    row = rows[index + int(np.argmin(angles))]
    info = patrol.read(refs / (row["id"] + ".json"))
    write_json(
        dest / "route.json",
        {
            "completion_pose": pose,
            "prompt_source": row["id"],
            "eligible": int(holes.sum()),
            "checked_poses": len(options),
            "parent_sha256": digest(out / "world.npz"),
        },
    )
    completion.paint(dest, info)
    guards = [(r["id"], c) for r, c in zip(rows, cams, strict=True)]
    completion.integrate(dest, out / "world.npz", guards, source=len(rows))
    result = patrol.read(dest / "completion.json")
    if result["accepted"]:
        (out / "world.npz").replace(out / "pre-completion.npz")
        (dest / "world.npz").replace(out / "world.npz")
    return result

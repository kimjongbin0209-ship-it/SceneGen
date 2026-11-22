"""Place a rectified pair at the residual warehouse corner and capture map-conditioned RGBs."""

import argparse
import json
from dataclasses import replace

import cv2
import numpy as np

from . import harbor_camera_coverage as coverage
from . import harbor_map_patrol as patrol
from . import lucid_map as design
from . import lucid_world as lucid
from .bundle import digest
from .gaussian_cpu import render
from .geometry import pixels_at
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .lucid_building_surfaces import ANCHORS, read_view, silhouette
from .town import load_world

OUT = coverage.OUT
STATION = OUT.parent
FROZEN = coverage.BASE / "map-first-da2"
TARGET = "C14-02"


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = patrol.read(FROZEN / "references.json")["frames"]
    row = next(r for r in rows if r["id"] == TARGET)
    camera = patrol.camera(row["pose"])
    rgb, depth = read_view(FROZEN, row)[:2]
    world = load_world(STATION / "foreground-proposal.npz")[0]
    obs = render(world, camera)
    region = silhouette(depth.shape, ANCHORS[TARGET]) & (depth > 0.3) & (depth < 160)
    match = obs.supported & (abs(obs.depth - depth) <= np.maximum(0.12, 0.10 * depth))
    missing = region & ~match
    n, labels, stats, _ = cv2.connectedComponentsWithStats(missing.astype("u1"), 8)
    corner = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    eye = optical_center(camera)
    points = eye + camera.rays()[corner] * depth[corner, None]
    aim = np.median(points[:, [0, 2]], axis=0)
    center = eye[[0, 2]]
    yaw = patrol.look(center, aim)
    forward, right = patrol.camera([*center, yaw]).pose.basis
    layout = patrol.read(design.PLAN)["map"]
    choices = []
    for forward_offset in (0.0, -0.35, 0.35):
        for offset in (0.35, 0.50, 0.70, 0.9):
            mid = center + forward * forward_offset
            coords = mid + np.array([[-offset], [offset]]) * right
            if not coverage.walkable(coords, layout, 0.05).all():
                continue
            cameras = [patrol.camera([*c, yaw]) for c in coords]
            vis = []
            for cam in cameras:
                uv, z = cam.project(points)
                xy, seen = pixels_at(uv, cam)
                # Leave space for the matching patch in each image.
                vis.append(
                    seen
                    & (z > 0.4)
                    & (xy.min(1) > 10)
                    & (xy[:, 0] < cam.width - 10)
                    & (xy[:, 1] < cam.height - 10)
                )
            rays = [points - optical_center(c) for c in cameras]
            angle = np.degrees(
                np.arccos(
                    np.clip(
                        (rays[0] * rays[1]).sum(1)
                        / np.prod([np.linalg.norm(v, axis=1) for v in rays], axis=0),
                        -1,
                        1,
                    )
                )
            )
            joint = vis[0] & vis[1] & (angle > 2.5)
            # Select the shortest usable baseline when common coverage is tied.
            choices.append(
                (
                    int(joint.sum()),
                    -offset,
                    -abs(forward_offset),
                    coords,
                    cameras,
                    float(np.median(angle)),
                )
            )
    if not choices:
        raise ValueError("No walkable candidate camera pair")
    count, _, _, coords, cameras, angle = max(choices, key=lambda c: c[:3])
    local = load_world(STATION / "local/C14/world.npz")[0]
    pair = []
    side = next(
        center + t * right
        for t in (1.25, -1.25, 1.05, -1.05)
        if coverage.walkable((center + t * right)[None], layout, 0.05)[0]
    )
    side_yaw = patrol.look(side, aim)
    holdout = {
        "id": "C40-01",
        "camera": "C40",
        "pose": [*side.tolist(), side_yaw],
        "view": "evaluation-only",
        "target": "quay-warehouse",
    }
    for i, (coord, cam) in enumerate(
        zip([*coords, side], [*cameras, patrol.camera(holdout["pose"])], strict=True)
    ):
        name = f"C{30 + i}" if i < 2 else "C40"
        entry = {
            "id": name + "-01",
            "camera": name,
            "pose": [*coord.tolist(), yaw],
            "view": "warehouse-stereo",
            "target": "quay-warehouse",
        }
        if i < 2:
            pair.append(entry)
        uv, z = cam.project(points)
        xy, valid = pixels_at(uv, cam)
        test = render(local, cam)
        parent = render(world, cam)
        # The local render supplies context. Erase the entire target before diffusion.
        mask = np.zeros(depth.shape, "u1")
        x, y = xy[valid & (z > 0.4)].T
        mask[y, x] = 1
        mask = cv2.dilate(
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), "u1")),
            np.ones((19, 19), "u1"),
        ).astype(bool)
        supported = (test.supported | parent.supported) & ~mask
        ctx = np.where(test.supported[..., None], test.rgb, parent.rgb)
        np.savez_compressed(
            OUT / (name + "-input.npz"),
            context=ctx,
            edit=mask,
            known=supported,
            context_z=np.where(
                supported, np.where(test.supported, test.depth, parent.depth), np.nan
            ),
        )
    np.savez_compressed(
        OUT / "anchor.npz",
        rgb=rgb,
        depth=depth,
        region=region,
        corner=corner,
        pose=row["pose"],
    )
    plan = coverage.plan(pair)
    meta = {
        "baseline_sha256": digest(STATION / "foreground-proposal.npz"),
        "residual": int(missing.sum()),
        "component_pixels": int(corner.sum()),
        "components": n - 1,
        "common_planned": count,
        "median_parallax_deg": angle,
        "baseline_m": float(np.linalg.norm(coords[0] - coords[1])),
        "pair": pair,
        "heldout": holdout,
    }
    (OUT / "pair.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, "added poses", len(plan["added"]), flush=True)


def capture():
    plan = patrol.read(design.PLAN)
    master = read_rgb(coverage.BASE / "overview.png")
    schedule = patrol.read(OUT / "coverage.json")
    heldout = patrol.read(OUT / "pair.json")["heldout"]
    rows = schedule["pair"] + schedule["added"] + [heldout]
    baseline = load_world(STATION / "foreground-proposal.npz")[0]
    conditions = {}
    prompts = {"negative": plan["prompts"]["negative"]}
    for r in rows:
        conditions[r["id"]] = design.street_condition(
            patrol.camera(r["pose"]), plan, master, r["target"]
        )
        prompts[r["id"]] = conditions[r["id"]][-1]
    with np.load(FROZEN / "frames" / TARGET / "reference.npz") as f:
        for r in schedule["pair"] + [heldout]:
            prompts[r["id"]] = str(f["prompt"].item())
    model = None
    for i, r in enumerate(rows):
        name = r["id"]
        dest = OUT / (name + ".npz")
        seed = 824160 + i if r != heldout else 825040
        cam = patrol.camera(r["pose"])
        view, regions, words, _ = conditions[name]
        if r == heldout:
            words = {
                k: v
                for k, v in words.items()
                if all(
                    t.lower() in prompts[name].lower().split()
                    or t.lower()
                    in prompts[name].lower().replace(",", " ").replace(".", " ").split()
                    for t in v
                )
            }
            regions = {k: v for k, v in regions.items() if k in words}
        obs = render(baseline, cam)
        if r in schedule["pair"] + [heldout]:
            with np.load(OUT / (r["camera"] + "-input.npz")) as f:
                edit, known, context = (f[k] for k in ("edit", "known", "context"))
            # Never feed the target texture or target depth through the guide.
            obs = replace(
                obs,
                rgb=np.where(edit[..., None], view, context),
                supported=known,
                alpha=known.astype("f4"),
                depth=np.zeros_like(obs.depth),
            )
        else:
            known = obs.supported & (obs.alpha > 0.55)
            edit = ~known
        guide = lucid.street_guide(obs, known, view) if known.any() else view
        if dest.exists():
            with np.load(dest) as f:
                if (
                    np.array_equal(f["guide"], guide)
                    and np.array_equal(f["edit"], edit)
                    and f["seed"] == seed
                    and f["prompt"].item() == prompts[name]
                ):
                    continue
            raise ValueError("Stale cached capture " + name)
        if model is None:
            model = patrol.Painter(prompts)
        rgba = np.zeros((*known.shape, 4), "u1")
        rgb, _ = model.image(
            cam,
            obs,
            edit,
            guide,
            {"prompts": prompts},
            seed,
            rgba,
            prompt_key=name,
            regions=regions,
            words=words,
            use_reference=bool(known.mean() > 0.1),
            map_initialization=True,
            use_depth_control=False,
        )
        np.savez_compressed(
            dest,
            rgb=rgb,
            guide=guide,
            edit=edit,
            pose=r["pose"],
            K=cam.intrinsic,
            W2C=cam.world_to_camera,
            seed=seed,
            prompt=prompts[name],
        )
        print(name, int(edit.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "capture"])
    stage = parser.parse_args().stage
    (prepare if stage == "prepare" else capture)()

"""Measure station-local reconstruction, a route expansion, and retained source facades."""

import json
import re
from pathlib import Path
from shutil import copyfile

import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_da2 as da2
from . import lucid_map as design
from . import lucid_station_world as station
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .lora_reconstruction import read_rgb
from .lucid_building_surfaces import (
    ANCHORS,
    make_figure,
    metrics,
    read_view,
    silhouette,
)
from .lucid_export import LABELS
from .town import load_world
from .town_viewer import encode_world, write_viewer


def payload_for(root):
    return json.loads(
        re.search(
            r'<script type="application/json" id="town-data">(.*?)</script>',
            (root / "viewer.html").read_text(),
            re.DOTALL,
        )[1]
    )


def harbor_case():
    return design.PLAN.resolve() == design.HARBOR_PLAN.resolve()


def fit_walk(root=da2.ROOT, out=station.OUT):
    from . import lucid_bake

    rows = {r["id"]: r for r in patrol.read(root / "references.json")["frames"]}
    route = patrol.read(out / "walk.json")
    if {r["id"] for r in route["frames"]} != set(rows):
        raise ValueError("Incomplete world for Gaussian optimization")
    target = out / "fitted"
    frames = []
    for r in route["frames"]:
        name = r["id"]
        folder = out / "frames" / name
        measured = (
            root / "frames" / name / "depth.npz"
            if r["station"] == route["seed_station"]
            else folder / "generated.npz"
        )
        with np.load(measured) as f:
            sky = f["sky"]
        rgb = read_rgb(folder / "rgb.png")
        dst = target / "frames" / name
        dst.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst / "frame.npz", rgb=rgb, sky=sky)
        frames.append(rows[name])
    copyfile(out / "world.npz", target / "shared-initial.npz")
    write_report(
        target / "generation.json",
        {"frames": frames, "source_world": digest(out / "world.npz")},
    )
    lucid_bake.bake(target)


def locally(root=da2.ROOT, out=station.OUT):
    base = load_world(root / "world.npz")[0]
    rows = patrol.read(root / "references.json")["frames"]
    scores = {}
    figures = []
    pairs = []
    for st, group in station.groups(rows).items():
        localpath = out / "local" / st
        local = load_world(localpath / "world.npz")[0]
        scalar_prior = []
        scalar_scene = station.lucid.empty()
        for i, r in group:
            cam = patrol.camera(r["pose"])
            rgb, z, _, _ = read_view(root, r)
            old, _ = station.pan_depth(cam, scalar_prior)
            layer = station.surface(cam, rgb, z, ~np.isfinite(old), i)
            scalar_scene = scalar_scene.append(layer)
            scalar_prior.append((cam, rgb, np.where(np.isfinite(old), old, z)))
        first_view = local.take(local.sources == group[0][0])
        pair = []
        for j, (_, r) in enumerate(group):
            cam = patrol.camera(r["pose"])
            rgb, z, _, _ = read_view(root, r)
            mask = (z > 0.3) & (z < 160)
            localobs = render(local, cam)
            old = render(base, cam)
            save_rgb(localpath / r["id"] / "render.png", localobs.rgb)
            if harbor_case() and st in ("C08", "C14"):
                pair.extend([rgb, localobs.rgb])
            d = {
                k: metrics(o, rgb, z, mask)
                for k, o in (("baseline", old), ("local", localobs))
            }
            if j:
                single = render(first_view, cam)
                unfitted = render(scalar_scene, cam)
                prior_cam, prior_rgb, prior_z = scalar_prior[0]
                first_fov, _ = station.pan_depth(
                    cam, [(prior_cam, prior_rgb, np.ones_like(prior_z))]
                )
                new_angle = mask & ~np.isfinite(first_fov)
                d["all_rays"] = {
                    k: metrics(o, rgb, z, mask)
                    for k, o in (
                        ("first_only", single),
                        ("all_unfitted", unfitted),
                        ("all_fitted", localobs),
                    )
                }
                d["outside_first_view"] = {
                    k: metrics(o, rgb, z, new_angle)
                    for k, o in (("first_only", single), ("all_fitted", localobs))
                }
            if harbor_case() and r["id"] in ANCHORS:
                roi = silhouette(z.shape, ANCHORS[r["id"]]) & mask
                d["building"] = {
                    k: metrics(o, rgb, z, roi)
                    for k, o in (("baseline", old), ("local", localobs))
                }
                figures.append((r["id"], [rgb, old.rgb, localobs.rgb]))
            scores[r["id"]] = d
        if len(pair) == 4:
            pairs.append((" / ".join(r["id"] for _, r in group), pair))
    write_report(out / "local-eval.json", scores)
    if figures:
        make_figure(
            figures,
            ["Frozen SDXL", "Previous global world", "All views at this station"],
            out / "local-buildings.png",
        )
    if pairs:
        make_figure(
            pairs,
            ["View 1", "Local 3D", "View 2", "Local 3D"],
            out / "all-directions.png",
        )


def export(root=da2.ROOT, out=station.OUT):
    rows = patrol.read(root / "references.json")["frames"]
    walk = patrol.read(out / "walk.json")
    order = {r["id"]: r for r in walk["frames"]}
    if set(order) != {r["id"] for r in rows}:
        raise ValueError("Incomplete walk")
    base = load_world(root / "world.npz")[0]
    scene = load_world(out / "world.npz")[0]
    extra_files = {
        "revisit": out / "revisited.npz",
        "fitted": out / "fitted/world.npz",
        "foreground": out / "foreground-proposal.npz",
    }
    extra = {k: load_world(v)[0] for k, v in extra_files.items() if v.is_file()}
    layout = design.outline.outline(patrol.read(design.PLAN))
    checks = {}
    figures = []
    changes = []
    for r in rows:
        id = r["id"]
        camera = patrol.camera(r["pose"])
        folder = out / "frames" / id
        result = render(scene, camera)
        save_rgb(folder / "final.png", result.rgb)
        if "foreground" in extra:
            preview = render(extra["foreground"], camera)
            save_rgb(folder / "foreground.png", preview.rgb)
        frozen, z, _, _ = read_view(root, r)
        path = folder / "generated.npz"
        edited = read_rgb(folder / "rgb.png")
        arrival = read_rgb(folder / "after.png")
        before = read_rgb(folder / "before.png")
        step = order[id]
        prior = render(scene.take(slice(0, step["before"])), camera)
        if not np.array_equal(prior.rgb, before):
            raise ValueError("Prefix scene fails to reproduce arrival render for " + id)
        if path.exists():
            with np.load(path) as f:
                known = f["known"]
                aligned = np.where(
                    ~f["sky"],
                    f["raw"] * step["ground_scale"] * step["scale"] + step["shift_m"],
                    np.nan,
                )
                aligned[(aligned <= 0.15) | (aligned >= 160)] = np.nan
                if not np.array_equal(edited[known], before[known]):
                    raise ValueError("Changed known RGB")
        else:
            known = read_rgb(folder / "edit.png")[:, :, 0] == 0
            aligned = np.where(prior.supported, prior.depth, np.nan)
        if not np.array_equal(prior.supported, known):
            raise ValueError("Edit mask does not match the arrival geometry")
        np.savez_compressed(
            folder / "fusion.npz",
            aligned=aligned,
            prior_depth=prior.depth,
            known=known,
            added=scene.means[step["before"] : step["after"]],
            K=camera.intrinsic,
            world_to_camera=camera.world_to_camera,
            pose=r["pose"],
        )
        valid = np.isfinite(z) & (z > 0.3) & (z < 160)
        stats = {
            "frozen": metrics(result, frozen, z, valid),
            "known": int(known.sum()),
            "revisit_too_near": int(
                (
                    known
                    & result.supported
                    & (result.depth < prior.depth - np.maximum(0.12, 0.1 * prior.depth))
                ).sum()
            ),
            "revisit_filled": int((~known & result.supported).sum()),
            "revisit_lost": int((known & ~result.supported).sum()),
            "generated_surface": metrics(
                result, edited, aligned, ~known & np.isfinite(aligned)
            ),
        }
        rendered = read_rgb(out / "local" / r["camera"] / id / "render.png")
        if harbor_case() and id in ANCHORS:
            roi = silhouette(z.shape, ANCHORS[id]) & valid
            stats["building"] = metrics(result, frozen, z, roi)
            stats["building_at_arrival"] = metrics(prior, frozen, z, roi)
            stats["building_masked_for_generation"] = int((roi & ~known).sum())
            stats["local_at_least_ten_percent_closer"] = int(
                (roi & known & (z < 0.9 * prior.depth)).sum()
            )
            stats["alternatives"] = {
                k: metrics(render(v, camera), frozen, z, roi) for k, v in extra.items()
            }
            rgb0 = render(base, camera).rgb
            figures.append((id, [frozen, rgb0, rendered, result.rgb]))
        if id in ("C09-01", "C14-02"):
            changes.append(
                (
                    id,
                    [
                        before,
                        read_rgb(folder / "edit.png"),
                        edited,
                        arrival,
                        result.rgb,
                    ],
                )
            )
        checks[id] = stats
        r.update(
            xy=list(design.map_xy(*r["pose"][:2], layout)),
            place=LABELS.get(r["target"], r["target"] or "부두"),
            known=int(known.sum()),
            added=order[id]["added"],
            seed_station=r["camera"] == walk["seed_station"],
            foreground_check="foreground" in extra,
        )
    route = []
    inspection = (
        patrol.read(patrol.OUT / "plan.json")["inspection"]
        if harbor_case()
        else [(r["id"], r["pose"]) for r in rows]
    )
    for name, p in inspection:
        cam = patrol.camera(p)
        a, b = render(base, cam), render(scene, cam)
        route.append(
            {
                "name": name,
                "old": int(a.supported.sum()),
                "new": int(b.supported.sum()),
                "lost": int((a.supported & ~b.supported).sum()),
                "gained": int((~a.supported & b.supported).sum()),
            }
        )
        for k, v in extra.items():
            rr = render(v, cam)
            route[-1][k] = int(rr.supported.sum())
    write_report(
        out / "comparison.json",
        {
            "world_sha256": digest(out / "world.npz"),
            "gaussians": len(scene),
            "poses": checks,
            "route": route,
            "totals": {
                k: sum(r[k] for r in route) for k in ("old", "new", "lost", "gained")
            },
        },
    )
    if figures:
        make_figure(
            figures,
            [
                "Original SDXL",
                "Previous global 3D",
                "Station-local 3D",
                "Connected final 3D",
            ],
            out / "buildings.png",
        )
    if changes:
        make_figure(
            changes,
            [
                "Arrival render",
                "Edit mask",
                "SDXL completion",
                "After fusion",
                "Final revisit",
            ],
            out / "walk-comparison.png",
        )
    export_viewers(root, out, rows, walk, extra_files)
    print("walk", len(scene), len(route), sum(r["new"] for r in route), flush=True)


def export_viewers(root, out, rows, walk, extra_files):
    payload = payload_for(root)
    payload.update(
        scenes={
            "baseline": encode_world(root / "world.npz"),
            "global": encode_world(out / "world.npz"),
        },
        title="항구 · 위치별 융합과 이동",
        sceneLabels={"baseline": "기존 전역 융합", "global": "이동 후 월드"},
        initialScene="global",
        initialStation=walk["frames"][0]["id"],
        referenceGallery="index.html",
    )
    for k in extra_files:
        if not extra_files[k].is_file():
            continue
        payload["scenes"][k] = encode_world(extra_files[k])
        payload["sceneLabels"][k] = {
            "revisit": "다른 위치에서 확인한 표면",
            "fitted": "가우시안 최적화",
            "foreground": "창고 전경 후보",
        }[k]
    if "foreground" in payload["scenes"]:
        proposal = patrol.read(out / "foreground-proposal.json")
        if (
            proposal["new_front_on_protected"] == 0
            and proposal["lost_on_protected"] == 0
        ):
            payload["initialScene"] = "foreground"
    write_viewer(payload, out / "viewer.html")
    for st, group in station.groups(rows).items():
        folder = out / "local" / st
        views = [r for _, r in group]
        path = [[float(i), *r["pose"]] for i, r in enumerate(views)]
        if len(path) == 1:
            path.append([1.0, *views[0]["pose"]])
        labels = [r["id"] for r in views]
        times = list(range(len(views)))
        tour = {
            "name": st,
            "path": path,
            "inspection_seconds": times,
            "inspectionLabels": labels,
        }
        write_viewer(
            {
                **payload,
                **tour,
                "title": st + " · 위치별 월드",
                "tours": [tour],
                "stations": [[r["id"], r["pose"]] for r in views],
                "initialStation": labels[0],
                "scenes": {"local": encode_world(folder / "world.npz")},
                "initialScene": "local",
                "sceneLabels": {"local": "위치별 융합"},
                "referenceGallery": "../../index.html",
            },
            folder / "viewer.html",
        )
    template = Path(__file__).with_name("lucid_gallery.html").read_text()
    html = (
        template.replace("@@FIRST@@", "false")
        .replace("@@MAP_PATH@@", "../")
        .replace(
            "@@ALTERNATE@@",
            '<a id="alternate" href="../map-first-da2/index.html">기존 DA2 경관</a>',
        )
        .replace(
            "@@PAYLOAD@@", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
        )
    )
    (out / "index.html").write_text(html)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("local", "export", "fit"))
    arg = p.parse_args()
    {"local": locally, "export": export, "fit": fit_walk}[arg.stage]()

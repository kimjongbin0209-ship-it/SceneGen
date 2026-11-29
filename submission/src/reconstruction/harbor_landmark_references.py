"""Generate indexed RGB-D keyframes from a map landmark's independent local camera orbit."""

from dataclasses import replace
from html import escape

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import harbor_outline_world as outline
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize, pixels_at
from .harbor_learned_preview import read
from .harbor_patrol_routes import segment
from .harbor_third_view import PLAN
from .keyframe_mask import optical_center
from .re10k import estimate_one
from .town import load_world, save_world
from .town_memory import SKY, guide_image
from .town_viewer import encode_world, write_viewer

OUT = patrol.OUT / "landmark-references"
DESIGNS = {
    "library": (
        "library",
        "octagonal pale limestone public library topped by an observatory, an arched entrance and tall narrow windows",
    ),
    "quay-warehouse": (
        "warehouse",
        "large limestone quay warehouse with timber cargo doors and a slate blue pitched roof",
    ),
    "customs-hall": (
        "customs hall",
        "two-arched customs hall with a broad stone stair and slate blue roof",
    ),
    "sailmaking-shed": (
        "shed",
        "weathered sailmaking shed with canvas hanging behind wide wooden doors",
    ),
    "rope-store": (
        "storehouse",
        "low rope storehouse with open timber shutters and coils of rope",
    ),
    "harbor-house": (
        "house",
        "pale stone harbor house with a slate blue roof and modest window shutters",
    ),
    "lighthouse": (
        "lighthouse",
        "solitary round limestone lighthouse with a lantern gallery on the cape",
    ),
}


def poses(site, center, layout, grid, library):
    original = np.asarray(site[:2])
    arm = original - center
    radius = np.linalg.norm(arm)
    home = np.arctan2(arm[1], arm[0])
    out = [
        ("front", [*original, patrol.look(original, center)]),
        ("pan", [*original, (patrol.look(original, center) + 24) % 360]),
    ]
    for name, degrees in (
        [("left", 32), ("corner", 72), ("right", -34)]
        if library
        else [("left", 32), ("right", -34)]
    ):
        want = center + radius * np.array(
            [np.cos(home + np.deg2rad(degrees)), np.sin(home + np.deg2rad(degrees))]
        )
        # Never place the camera across an intervening footprint to reach its new position.
        possible = [
            p
            for p in sorted(grid, key=lambda p: np.linalg.norm(p - want))
            if np.linalg.norm(p - original) > 0.5 and segment(layout, original, p)
        ]
        point = next(
            (
                p
                for p in possible
                if not any(np.linalg.norm(p - np.asarray(q[:2])) < 0.4 for _, q in out)
            ),
            None,
        )
        if point is None:
            raise ValueError("Missing distinct camera")
        out.append((name, [*point, patrol.look(point, center)]))
    # At every translated site record a second look direction. The library also
    # keeps a far-side observation, where the front reference cannot supply texture.
    if library:
        want = center + radius * np.array(
            [np.cos(home + np.deg2rad(152)), np.sin(home + np.deg2rad(152))]
        )
        point = next(
            p
            for p in sorted(grid, key=lambda v: np.linalg.norm(v - want))
            if np.linalg.norm(p - want) < 3
            and not any(np.linalg.norm(p - np.asarray(q[:2])) < 0.4 for _, q in out)
        )
        out.append(("far-side", [*point, patrol.look(point, center)]))
    out.extend(
        [
            (label + "-pan", [*p[:2], (p[2] - 24) % 360])
            for label, p in list(out)
            if label not in ("front", "pan")
        ]
    )
    if library:
        far = np.asarray(dict(out)["far-side"][:2])
        want = center + radius * np.array(
            [np.cos(home + np.deg2rad(122)), np.sin(home + np.deg2rad(122))]
        )
        point = next(
            p
            for p in sorted(grid, key=lambda v: np.linalg.norm(v - want))
            if segment(layout, far, p)
            and np.linalg.norm(p - far) > 1.0
            and not any(np.linalg.norm(p - np.asarray(q[:2])) < 0.4 for _, q in out)
        )
        angle = patrol.look(point, center)
        out.extend(
            [
                ("rear-oblique", [*point, angle]),
                ("rear-oblique-pan", [*point, (angle - 24) % 360]),
            ]
        )
    return out


def catalog(plan=None):
    if plan is None:
        plan = read(PLAN)
    sites, grid, _ = patrol.stations(plan)
    layout = outline.outline(plan)
    sites = dict(sites)
    buildings = {b["id"]: b["footprint_m"] for b in plan["map"]["buildings"]}
    for name, (word, subject) in DESIGNS.items():
        if name not in buildings:
            continue
        rect = buildings[name]
        center = (np.array(rect[:2]) + rect[2:]) / 2
        prompt = f"Street level architectural photograph of the same {subject}, centered in the frame. Ancient harbor town on a sheltered turquoise bay, worn limestone quay, warm afternoon light, natural materials, detailed facade."
        yield (
            name,
            word,
            rect,
            prompt,
            poses(sites[name], center, layout, grid, name == "library"),
        )


def reference_dir(folder, label):
    if folder.name == "library" and label.startswith(("far-side", "rear-oblique")):
        return folder / "rear-elevations" / label
    if folder.name == "library" and label.endswith("-pan"):
        return folder / "orientations" / label
    return folder / label


def same_side(local, cameras, position, center):
    # A facade seen only from the street cannot provide its own rear elevation.
    offsets = np.asarray([q[:2] for _, q in cameras]) - center
    offsets /= np.linalg.norm(offsets, axis=1)[:, None]
    direction = np.asarray(position[:2]) - center
    dot = offsets @ (direction / np.linalg.norm(direction))
    source = np.rint(np.log2(local.sources.astype(float))).astype(int)
    return local.take(dot[source] >= np.cos(np.deg2rad(75)))


def corroborate(layer, cameras, folder, center):
    origins = np.asarray([p[:2] for _, p in cameras])
    bearings = origins - center
    bearings /= np.linalg.norm(bearings, axis=1)[:, None]
    source = np.rint(np.log2(layer.sources.astype(float))).astype(int)
    support = np.zeros(len(layer), int)
    independent = np.zeros(len(layer), int)
    for j, (label, p) in enumerate(cameras):
        cam = patrol.camera(p)
        uv, z = cam.project(layer.means)
        xy, inside = pixels_at(uv, cam)
        x, y = xy.T
        separate = (np.linalg.norm(origins[source] - origins[j], axis=1) > 0.4) & (
            bearings[source] @ bearings[j] >= np.cos(np.deg2rad(75))
        )
        keydir = reference_dir(folder, label)
        with (
            np.load(keydir / "aligned.npz") as dz,
            np.load(keydir / "keyframe.npz") as d,
        ):
            measured = dz["z"][y, x]
            color = d["rgb"][y, x] / 255
            match = (
                inside
                & separate
                & (z > 0.3)
                & np.isfinite(measured)
                & (abs(z - measured) <= 0.12 * measured)
                & (abs(layer.rgb - color).mean(1) <= 0.18)
            )
            support += match
            independent += match & d["edit"][y, x]
    counts = {
        label: {
            "registered": int((source == j).sum()),
            "other_position_rgbd": int(((source == j) & (support > 0)).sum()),
            "also_generated_at_other_position": int(
                ((source == j) & (independent > 0)).sum()
            ),
        }
        for j, (label, _) in enumerate(cameras)
    }
    return layer.take(support > 0), int((independent > 0).sum()), counts


def build():
    plan = read(PLAN)
    layout = outline.outline(plan)
    items = list(catalog())
    prompts = {name: p for name, _, _, p, _ in items}
    prompts["library-rear"] = (
        "Street level architectural photograph of the same octagonal pale limestone public library topped by an observatory, its rear facade centered in the frame. The building fills the center, with tall narrow windows, a small service door, dark stone roof and worn stone paving. Ancient harbor town on a sheltered turquoise bay, warm afternoon light, natural materials, detailed facade."
    )
    prompts["negative"] = plan["prompts"]["negative"]
    model = None
    OUT.mkdir(parents=True, exist_ok=True)
    seed_world = load_world(outline.OUT / "world.npz")[0]
    combined = seed_world.take(slice(0, 0))
    verified = seed_world.take(slice(0, 0))
    consistency = {}
    rows = []
    for i, (name, word, rect, _, cameras) in enumerate(items):
        local = seed_world.take(slice(0, 0))
        sub = OUT / name
        sub.mkdir(exist_ok=True)
        anchor_scale = None
        center = (np.array(rect[:2]) + rect[2:]) / 2
        for j, (label, p) in enumerate(cameras):
            folder = reference_dir(sub, label)
            folder.mkdir(parents=True, exist_ok=True)
            cam = patrol.camera(p)
            seed = 380000 + i * 16 + j
            rear = label.startswith(("far-side", "rear-oblique"))
            key = "library-rear" if rear else name
            prompt = prompts[key]
            eligible = (
                same_side(local, cameras, p, center) if folder.parent != sub else local
            )
            obs = render(eligible, cam)
            # Thin projections and the silhouette are uncertain from a new camera.
            stable = (obs.alpha > 0.68) & obs.supported
            edit = ~stable
            rgba = np.zeros((cam.height, cam.width, 4), np.uint8)
            guide = guide_image(replace(obs, supported=stable), edit)
            if (folder / "keyframe.npz").exists():
                with np.load(folder / "keyframe.npz") as f:
                    if (
                        f["prompt"].item() != prompt
                        or not np.allclose(f["pose"], p)
                        or not np.array_equal(f["edit"], edit)
                    ):
                        raise ValueError("Reference inputs changed")
                    seed = int(f["seed"])
                    rgb = f["rgb"]
                    raw = f["raw_depth"]
                    sky = f["sky"]
            else:
                if model is None:
                    model = patrol.Painter(prompts)
                appearance = rear or label.endswith("-pan")
                if appearance:
                    with np.load(sub / "front" / "keyframe.npz") as anchor:
                        h, w = anchor["sky"].shape
                        material = anchor["rgb"][
                            h // 3 : 2 * h // 3, w // 3 : 2 * w // 3
                        ]
                    # Carry coarse material colors into unseen rays without pasting front windows on the rear.
                    palette = cv2.resize(
                        cv2.GaussianBlur(cv2.resize(material, (7, 5)), (5, 5), 1.2),
                        (cam.width, cam.height),
                    )
                    guide[edit] = np.rint(
                        0.65 * guide[edit] + 0.35 * palette[edit]
                    ).astype(np.uint8)
                heat = outline.projected_layout(
                    {**layout, "buildings": [rect]}, cam, regions=True
                )["buildings"]
                anchor_rear = rear and not stable.any()
                # With no shared surface the inpaint guide can be a featureless field.
                # Generate a text-conditioned elevation, then require a visible central facade.
                for attempt in range(3 if anchor_rear else 1):
                    if anchor_rear:
                        seed = 380000 + 997 * attempt
                    rgb, _ = model.image(
                        cam,
                        replace(obs, supported=stable),
                        edit,
                        guide,
                        {"prompts": prompts},
                        seed,
                        rgba,
                        prompt_key=key,
                        regions={"target": heat},
                        words={"target": (word,)},
                        use_reference=appearance and stable.any(),
                    )
                    raw, aux = estimate_one(model.depth, rgb, cam, with_aux=True)
                    sky = aux["sky"] > 0.5
                    h, w = sky.shape
                    core = np.s_[h // 3 : 3 * h // 4, w // 4 : 3 * w // 4]
                    if not anchor_rear or (
                        (~sky[core]).mean() >= 0.45
                        and cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[core].std() >= 15
                    ):
                        break
                else:
                    raise ValueError("No visible central rear elevation")
                np.savez_compressed(
                    folder / "keyframe.npz",
                    rgb=rgb,
                    raw_depth=raw,
                    sky=sky,
                    pose=p,
                    K=cam.intrinsic,
                    world_to_camera=cam.world_to_camera,
                    edit=edit,
                    prompt=prompt,
                    seed=seed,
                )
            if not np.array_equal(rgb[stable], obs.rgb[stable]):
                raise ValueError("Locked reference pixels changed")
            z = np.where((~sky) & np.isfinite(raw) & (raw > 0.03), raw, np.nan)
            if j == 0 or (rear and stable.sum() < 96):
                # The map sets horizontal placement and coarse scale of the facade, never its shape.
                dist = np.linalg.norm(center - p[:2])
                if rear:
                    # Use distance to the first footprint boundary on the central ray.
                    half_size = (np.array(rect[2:]) - rect[:2]) / 2
                    dist -= min(
                        half_size
                        / np.maximum(abs(np.asarray(p[:2]) - center) / dist, 1e-6)
                    )
                y, x = np.indices(z.shape)
                patch = (
                    np.isfinite(z)
                    & (abs(x - cam.width * 0.5) < 0.12 * cam.width)
                    & (abs(y - cam.height * 0.5) < 0.20 * cam.height)
                )
                if not patch.any():
                    raise ValueError("No finite facade anchor")
                scale = dist / float(np.median(z[patch]))
                if j == 0:
                    anchor_scale = scale
            else:
                ratio = obs.depth[stable] / z[stable]
                ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
                scale = float(np.median(ratio)) if len(ratio) >= 96 else anchor_scale
            metric = z * scale
            select = edit & np.isfinite(metric) & (metric > 0.3) & (metric < 200)
            if select[1::2, 1::2].any():
                add = initialize(
                    cam,
                    rgb,
                    np.where(select, metric, np.nan),
                    2,
                    1 << j,
                    max_depth_m=200,
                )
                local = local.append(add)
            np.savez_compressed(
                folder / "aligned.npz", z=metric.astype("f4"), scale=scale
            )
            save_rgb(folder / "rgb.png", rgb)
            disp = np.where(np.isfinite(metric), 1 / np.maximum(metric, 0.3), 0)
            hi = np.percentile(disp[disp > 0], 98) if np.any(disp > 0) else 1
            colored = cv2.applyColorMap(
                np.uint8(np.clip(disp / max(hi, 1e-6), 0, 1) * 255),
                cv2.COLORMAP_VIRIDIS,
            )[..., ::-1].copy()
            colored[disp == 0] = 0
            save_rgb(folder / "depth.png", colored)
            save_rgb(folder / "guide.png", obs.rgb)
            rows.append(
                {
                    "landmark": name,
                    "pose": p,
                    "view": label,
                    "folder": str(folder.relative_to(OUT)),
                    "prompt": prompt,
                    "seed": seed,
                    "scale": scale,
                    "reused": int(stable.sum()),
                    "generated": int(edit.sum()),
                    "keyframe_sha256": digest(folder / "keyframe.npz"),
                }
            )
            print(
                name,
                label,
                "locked",
                int(stable.sum()),
                "new",
                int(edit.sum()),
                flush=True,
            )
        a, b, c, d = rect
        xyz = local.means
        near = (
            (xyz[:, 0] > a - 1.3)
            & (xyz[:, 0] < c + 1.3)
            & (xyz[:, 2] > b - 1.3)
            & (xyz[:, 2] < d + 1.3)
            & (xyz[:, 1] > -0.5)
        )
        layer = local.take(near)
        valid, n_independent, by_view = corroborate(layer, cameras, sub, center)
        verified = verified.append(valid)
        consistency[name] = {
            "registered": len(layer),
            "other_position_rgbd": len(valid),
            "also_generated_at_other_position": n_independent,
            "by_view": by_view,
        }
        combined = combined.append(layer)
        save_world(sub / "landmark.npz", layer, SKY)
    save_world(OUT / "verified.npz", verified, SKY)
    save_world(OUT / "landmarks.npz", combined, SKY)
    write_report(
        OUT / "manifest.json",
        {
            "keyframes": rows,
            "gaussians": len(combined),
            "multiview": consistency,
            "aliases": {"observatory": "library"},
            "map_sha256": digest(PLAN),
        },
    )
    export(rows, verified, plan)


def export(rows, combined, plan):
    labels = {
        "library": "도서관·천문대",
        "quay-warehouse": "부두 창고",
        "customs-hall": "세관",
        "sailmaking-shed": "돛 제작소",
        "rope-store": "밧줄 창고",
        "harbor-house": "항구 주택",
        "lighthouse": "등대",
    }
    cards = []
    last = None
    for r in rows:
        if last != r["landmark"]:
            last = r["landmark"]
            cards.append(f'<h2 id="{last}">{labels[last]}</h2>')
        key = r["folder"]
        x, z, yaw = r["pose"]
        cards.append(
            f"<section><h3>{escape(r['landmark'] + '/' + r['view'])}</h3><p>X {x:.2f} m · Z {z:.2f} m · {yaw:.1f}° · 이전 표면 {r['reused']:,} px</p><div>"
            + "".join(
                f'<figure><a href="{key}/{file}.png"><img loading="lazy" alt="{lab}" src="{key}/{file}.png"></a><figcaption>{lab}</figcaption></figure>'
                for file, lab in (
                    ("guide", "이전 3D 재투영"),
                    ("rgb", "SDXL 키프레임"),
                    ("depth", "DA3 정렬 깊이"),
                    ("world-render", "배치 초안의 3D 렌더"),
                )
            )
            + "</div></section>"
        )
    (OUT / "index.html").write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>항구 랜드마크 키프레임</title><style>body{max-width:1140px;margin:auto;padding:28px;background:#151b1a;color:#edf2ec;font:16px system-ui}section{margin:32px 0}h2{font-size:25px;scroll-margin-top:60px}h3{font-size:17px}nav{position:sticky;top:0;background:#151b1a;padding:12px 0;display:flex;gap:14px;flex-wrap:wrap}div{display:flex;gap:8px}figure{margin:0;flex:1}img{width:100%}a{color:#abe2d1}@media(max-width:630px){div{display:block}}</style><h1>항구 랜드마크 키프레임</h1><a href="viewer.html">지도에 등록한 3D 레퍼런스 보기</a><nav>'
        + "".join(f'<a href="#{k}">{v}</a>' for k, v in labels.items())
        + "</nav>"
        + "".join(cards)
    )
    contact = []
    for label in ("front", "left", "corner", "far-side"):
        folder = reference_dir(OUT / "library", label)
        if not folder.is_dir():
            continue
        strip = np.hstack(
            [
                cv2.resize(
                    cv2.imread(str(folder / (k + ".png")))[:, :, ::-1],
                    (288, 162),
                    interpolation=cv2.INTER_AREA,
                )
                for k in ("guide", "rgb", "depth")
            ]
        )
        head = np.full((24, strip.shape[1], 3), 26, np.uint8)
        for col, title in enumerate(
            (label + " | prior projection", "SDXL keyframe", "DA3 aligned depth")
        ):
            cv2.putText(
                head,
                title,
                (col * 288 + 5, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
        contact.extend([head, strip])
    save_rgb(OUT / "library-poses.png", np.vstack(contact))
    # Experimental map assembly. Replace only above-ground geometry inside the
    # named footprints and a small border. The fixed 49-camera comparison uses
    # the original harbor with these reference assets excluded.
    parent = patrol.OUT / "fusion-ml-protected" / "world.npz"
    if not parent.exists():
        parent = patrol.OUT / "learned-guarded" / "world.npz"
    base = load_world(parent)[0]
    footprint = np.zeros(len(base), bool)
    for name, _, rect, _, _ in catalog():
        a, b, c, d = rect
        x, y, z = base.means.T
        footprint |= (
            (x >= a - 1.3)
            & (x <= c + 1.3)
            & (z >= b - 1.3)
            & (z <= d + 1.3)
            & (y > 0.15)
        )
    draft = base.take(~footprint).append(combined)
    save_world(OUT / "map-draft.npz", draft, SKY)
    previews = []
    for r in rows:
        folder = OUT / r["folder"]
        result = render(draft, patrol.camera(r["pose"]))
        visible = np.where(
            result.supported[..., None], result.rgb, np.uint8([34, 38, 37])
        )
        save_rgb(folder / "world-render.png", visible)
        if r["view"] == "front" or (
            r["landmark"] == "library" and r["view"] == "far-side"
        ):
            raw = cv2.imread(str(folder / "rgb.png"))[..., ::-1]
            picture = cv2.resize(raw, (256, 144), interpolation=cv2.INTER_AREA)
            bar = np.full((24, 256, 3), 26, np.uint8)
            cv2.putText(
                bar,
                r["landmark"] + " / " + r["view"],
                (5, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 240, 237),
                1,
                cv2.LINE_AA,
            )
            previews.append(np.vstack([bar, picture]))
    save_rgb(
        OUT / "places.png",
        np.vstack([np.hstack(previews[:4]), np.hstack(previews[4:])]),
    )
    write_report(
        OUT / "assembly.json",
        {
            "parent_sha256": digest(parent),
            "replaced": int(footprint.sum()),
            "reference_gaussians": len(combined),
            "gaussians": len(draft),
            "world_sha256": digest(OUT / "map-draft.npz"),
        },
    )
    reference_viewer(rows, plan)


def reference_viewer(rows, plan):
    layout = outline.outline(plan)
    p = rows[0]["pose"]
    q = rows[1]["pose"]
    cam = patrol.camera(p)
    pack = {
        key: encode_world(OUT / path)
        for key, path in (
            ("draft", "map-draft.npz"),
            ("references", "landmarks.npz"),
            ("verified", "verified.npz"),
        )
    }
    labels = {
        "references": "등록된 랜드마크",
        "verified": "다른 위치와 일치한 표면",
        "draft": "기존 항구에 배치한 초안",
    }
    record = OUT / "protected-inspection.json"
    checked = read(record) if record.exists() else {}
    additive = OUT / "map-additive.npz"
    if (
        additive.is_file()
        and checked.get("reference_sha256") == digest(OUT / "verified.npz")
        and checked.get("world_sha256") == digest(additive)
    ):
        pack["preserved"] = encode_world(additive)
        labels["preserved"] = (
            f"벽 보호 적용 · 신규 가림 {checked['totals']['new_foreground']:,} px"
        )
    write_viewer(
        {
            "title": "항구 · 랜드마크 레퍼런스",
            "scenes": pack,
            "initialScene": "draft",
            "sceneLabels": labels,
            "path": [[0, *p], [2, *q]],
            "inspection_seconds": [0, 2],
            "inspectionLabels": ["정면", "회전"],
            "stations": [[r["landmark"] + "/" + r["view"], r["pose"]] for r in rows],
            "size": patrol.SIZE,
            "focal": cam.focal,
            "center": cam.intrinsic[:2, 2].tolist(),
            "eyeY": float(optical_center(cam)[1]),
            "ground_bounds_m": layout["bounds"],
            "sidewalks_m": layout["quay"] + layout["land"],
            "buildings": plan["map"]["buildings"],
            "mapTriangles": [],
            "mapFar": 200,
            "farPlane": 200,
            "background": SKY,
        },
        OUT / "viewer.html",
    )


def inspect_draft():
    from .harbor_learned_guard import filter_joint
    from .harbor_preview_fusion import compare

    parent = load_world(patrol.OUT / "fusion-ml-protected" / "world.npz")[0]
    draft = load_world(OUT / "map-draft.npz")[0]
    selected = load_world(OUT / "verified.npz")[0]
    ids, guard = filter_joint(
        parent, selected, np.arange(len(selected)), np.zeros(len(selected), bool)
    )
    selected = selected.take(ids)
    preserved = parent.append(selected)
    save_world(OUT / "map-additive.npz", preserved, SKY)
    rows = {"draft": [], "protected": []}
    for name, pose in read(patrol.OUT / "plan.json")["inspection"]:
        cam = patrol.camera(pose)
        before = render(parent, cam)
        for label, cloud in (("draft", draft), ("protected", preserved)):
            rows[label].append(
                dict(name=name, pose=pose, **compare(before, render(cloud, cam)))
            )
    for label, views in rows.items():
        totals = {
            k: sum(r[k] for r in views) for k in views[0] if k not in ("name", "pose")
        }
        info = {
            "parent": "fusion-ml-protected",
            "totals": totals,
            "poses": views,
            "reference_sha256": digest(OUT / "verified.npz"),
        }
        if label == "protected":
            info.update(retained=len(selected), **guard)
        info["world_sha256"] = digest(
            OUT / ("map-draft.npz" if label == "draft" else "map-additive.npz")
        )
        write_report(OUT / (label + "-inspection.json"), info)
        print(label, totals, flush=True)
    rows = read(OUT / "manifest.json")["keyframes"]
    assembly_examples(rows, preserved)
    reference_viewer(rows, read(PLAN))


def assembly_examples(rows, preserved):
    panels = []
    for landmark, label in (
        ("library", "front"),
        ("library", "rear-oblique"),
        ("lighthouse", "front"),
    ):
        rec = next(r for r in rows if r["landmark"] == landmark and r["view"] == label)
        path = OUT / rec["folder"]
        pic = render(preserved, patrol.camera(rec["pose"]))
        images = [
            cv2.imread(str(path / (n + ".png")))[..., ::-1]
            for n in ("rgb", "world-render")
        ]
        images.append(
            np.where(pic.supported[..., None], pic.rgb, np.uint8([34, 38, 37]))
        )
        bar = np.full((27, 900, 3), 26, np.uint8)
        for j, caption in enumerate(
            (
                landmark + " / " + label + " | SDXL",
                "Replaced footprints | 3D",
                "Protected additions | 3D",
            )
        ):
            cv2.putText(
                bar,
                caption,
                (300 * j + 4, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (236, 243, 238),
                1,
                cv2.LINE_AA,
            )
        panels.extend(
            [
                bar,
                np.hstack(
                    [
                        cv2.resize(im, (300, 169), interpolation=cv2.INTER_AREA)
                        for im in images
                    ]
                ),
            ]
        )
    save_rgb(OUT / "assembly-views.png", np.vstack(panels))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-draft", action="store_true")
    if parser.parse_args().inspect_draft:
        inspect_draft()
    else:
        build()

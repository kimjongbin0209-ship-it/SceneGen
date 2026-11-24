"""Export a labeled harbor plan, camera frusta and occlusion-tested SDXL regional inputs."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPTokenizer

from . import harbor_map_patrol as patrol
from . import lucid_map
from .bundle import digest
from .harbor_camera_coverage import PLAN
from .harbor_dense_capture import write_json
from .harbor_layout_attention import token_columns
from .harbor_pose_rgbd import BANK
from .keyframe_mask import optical_center

# One identity per authored footprint. The observatory is on the library roof.
LANDMARKS = {
    "quay-warehouse": ("Quay Warehouse", "limestone {name} with timber doors"),
    "customs-hall": ("Customs Hall", "two-arched {name}"),
    "sailmaking-shed": ("Sailmaking Shed", "wooden {name}"),
    "rope-store": ("Rope Storehouse", "low {name}"),
    "library": ("Library", "octagonal limestone {name}"),
    "observatory": ("Rooftop Observatory", "{name}"),
    "harbor-house": ("Harbor House", "slate-roofed {name}"),
    "lighthouse": ("Lighthouse", "round limestone {name}"),
}
COLORS = (
    "#ae7859",
    "#a96049",
    "#a58a49",
    "#796a46",
    "#736b9a",
    "#454b78",
    "#637d63",
    "#466c92",
)
OVERVIEW = (
    "Orthographic harbor map, north up. {customs-hall} on the quay. {quay-warehouse} southeast of "
    "{customs-hall}. {sailmaking-shed} east of {customs-hall}, {rope-store} farther east. "
    "{harbor-house} northwest, octagonal {library} north with its {observatory}. "
    "Round {lighthouse} on the northeast cape. Turquoise bay, pale limestone, afternoon light."
).format_map({key: name for key, (name, _) in LANDMARKS.items()})
SIZE = (192, 108)
MAP_SIZE = (1160, 670)
COMPASS = (
    "north",
    "northeast",
    "east",
    "southeast",
    "south",
    "southwest",
    "west",
    "northwest",
)
FLOOR = {
    "water": ("water", "bay"),
    "quay": ("quay", "promenade"),
    "land": ("land", "ground"),
}


def rectangle_mask(x, z, rect):
    a, b, c, d = rect
    return (x >= a) & (x <= c) & (z >= b) & (z <= d)


def identities(layout):
    buildings = []
    catalog = {b["id"]: b for b in layout["buildings"]}
    for i, b in enumerate(layout["buildings"]):
        name = b["id"]
        label, description = LANDMARKS[name]
        base = 0.0
        if name == "observatory":
            parent = catalog["library"]
            inner = np.array(b["footprint_m"]).reshape(2, 2)
            if not rectangle_mask(
                inner[:, 0], inner[:, 1], parent["footprint_m"]
            ).all():
                raise ValueError("The observatory no longer lies on the library roof")
            base = parent["height_m"]
        if not base < b["height_m"]:
            raise ValueError("Invalid building height")
        buildings.append(
            {
                **b,
                "code": f"B{i + 1:02}",
                "label": label,
                "token": label,
                "appearance": description.format(name=label),
                "color": COLORS[i],
                "base_m": base,
            }
        )
    return buildings


def ray_range(eye, rays, b):
    x, z, x2, z2 = b["footprint_m"]
    lo = np.array([x, b["base_m"], z])
    hi = np.array([x2, b["height_m"], z2])
    parallel = np.abs(rays) < 1e-9
    div = np.where(parallel, 1.0, rays)
    t0, t1 = (lo - eye) / div, (hi - eye) / div
    enter = np.maximum(np.where(parallel, -np.inf, np.minimum(t0, t1)).max(-1), 0.0)
    leave = np.where(parallel, np.inf, np.maximum(t0, t1)).min(-1)
    miss = (parallel & ((eye < lo) | (eye > hi))).any(-1)
    return np.where(
        ~miss & (leave > enter) & (leave > 0.03), np.maximum(0.03, enter), np.inf
    )


def visibility(cam, layout, buildings):
    rays = cam.rays()
    eye = optical_center(cam)
    floor = np.divide(
        -eye[1],
        rays[..., 1],
        out=np.full(rays.shape[:2], np.inf),
        where=rays[..., 1] < -1e-8,
    )
    hit = eye + rays * np.where(np.isfinite(floor), floor, 0)[..., None]
    x, z = hit[..., 0], hit[..., 2]
    ground = np.isfinite(floor) & rectangle_mask(x, z, layout["ground_bounds_m"])
    land = np.logical_or.reduce([rectangle_mask(x, z, r) for r in layout["land_m"]])
    quay = np.logical_or.reduce(
        [rectangle_mask(x, z, r) for r in layout["sidewalks_m"]]
    )
    depths = np.stack([ray_range(eye, rays, b) for b in buildings])
    nearest = depths.argmin(0)
    first = depths.min(0)
    front = np.isfinite(first) & (first <= floor)
    masks = {}
    visible = []
    for i, b in enumerate(buildings):
        mask = front & (nearest == i)
        yy, xx = np.where(mask)
        if not len(xx):
            continue
        cx = float((xx.mean() + 0.5) / cam.width)
        side = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
        visible.append(
            {
                "id": b["id"],
                "code": b["code"],
                "side": side,
                "cx": cx,
                "fraction": float(mask.mean()),
                "depth_m": round(float(np.median(first[mask])), 2),
                "bbox": [
                    int(xx.min()),
                    int(yy.min()),
                    int(xx.max() + 1),
                    int(yy.max() + 1),
                ],
            }
        )
        masks[b["id"]] = mask
    for key, mask in [("water", ~land & ~quay), ("quay", quay), ("land", land & ~quay)]:
        mask = ground & ~front & mask
        if mask.any():
            masks[key] = mask
    return sorted(visible, key=lambda v: v["cx"]), masks


def tokens_ok(prompt, words, tokenizers):
    for tok in tokenizers:
        if len(tok.encode(prompt, verbose=False)) > tok.model_max_length:
            return False
    a, b = [token_columns(tok, prompt, words) for tok in tokenizers]
    return all(set(a[k]) & set(b[k]) for k in words)


def placement_condition(visible, occupancy):
    """Reduce the planning diagram to named horizontal sectors before sampling."""
    positions = {b["id"]: b["side"] for b in visible}
    for key in FLOOR:
        if key in occupancy:
            _, xx = np.where(occupancy[key])
            center = (xx.mean() + 0.5) / occupancy[key].shape[1]
            positions[key] = (
                "left" if center < 1 / 3 else ("right" if center > 2 / 3 else "center")
            )
    return positions


def regional_bands(positions):
    """Identical full-height soft attention fields for every label in the same sector."""
    width, height = SIZE
    x = (np.arange(width) + 0.5) / width
    centers = {"left": 1 / 6, "center": 0.5, "right": 5 / 6}
    return {
        key: np.tile(
            np.exp(-0.5 * ((x - centers[side]) / 0.24) ** 2), (height, 1)
        ).astype("f4")
        for key, side in positions.items()
    }


def street_prompt(compass, positions, tokenizers):
    names = {
        key: LANDMARKS[key][0] if key in LANDMARKS else FLOOR[key][1]
        for key in positions
    }
    words = {key: [name] for key, name in names.items()}
    parts = [f"Eye-level photograph of an ancient harbor, looking {compass}."]
    for side, label in (
        ("left", "On the left"),
        ("center", "In the center"),
        ("right", "On the right"),
    ):
        objects = [names[key] for key in positions if positions[key] == side]
        if objects:
            parts.append(label + ", " + ", ".join(objects) + ".")
    prompt = " ".join(parts + ["Warm afternoon light."])
    if not tokens_ok(prompt, words, tokenizers):
        raise ValueError("Placement labels exceed the SDXL text context")
    return prompt, words


def map_transform(layout):
    x0, z0, x1, z1 = layout["ground_bounds_m"]
    w, h = MAP_SIZE
    scale = min((w - 330) / (x1 - x0), (h - 74) / (z1 - z0))
    return [scale, (w - (x0 + x1) * scale) / 2, (h + (z0 + z1) * scale) / 2]


def draw_map(layout, buildings, rows, out):
    w, h = MAP_SIZE
    scale, ox, oy = map_transform(layout)

    def pos(x, z):
        return (round(ox + scale * x), round(oy - scale * z))

    def rect(r):
        return (*pos(r[0], r[3]), *pos(r[2], r[1]))

    def font(n):
        for path in (
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ):
            if Path(path).is_file():
                return ImageFont.truetype(path, n)
        return ImageFont.load_default(size=n)

    im = Image.new("RGB", (w, h), "#dcebed")
    d = ImageDraw.Draw(im)
    for key, color in (("land_m", "#b1c1a6"), ("sidewalks_m", "#dbc9a8")):
        for r in layout[key]:
            d.rectangle(rect(r), fill=color)
    for r in layout["roads_m"]:
        d.rectangle(rect(r), fill="#c7bea9")
    for r in rows[::8]:
        x, z = pos(*r["pose"][:2])
        d.ellipse((x - 2, z - 2, x + 2, z + 2), fill="#57767a")
    centers = {}
    for b in buildings:
        box = rect(b["footprint_m"])
        d.rectangle(box, fill=b["color"], outline="#4a3c34", width=2)
        centers[b["id"]] = (
            box[0] + 5 if b["id"] == "library" else (box[0] + box[2]) // 2,
            (box[1] + box[3]) // 2,
        )
    # Keep related sites grouped. Callouts stay outside the footprint cluster.
    for side, ids in enumerate(
        (
            ("library", "harbor-house", "customs-hall", "quay-warehouse"),
            ("lighthouse", "observatory", "rope-store", "sailmaking-shed"),
        )
    ):
        for j, name in enumerate(ids):
            b = next(b for b in buildings if b["id"] == name)
            x, y = centers[name]
            label_x = 14 if not side else w - 225
            ly = 72 + 132 * j
            end = label_x + 214 if not side else label_x
            d.line(
                [(x, y), (x + (-24 if not side else 24), y), (end, ly + 15)],
                fill="#645246",
                width=2,
            )
            d.rounded_rectangle(
                (label_x, ly, label_x + 214, ly + 32),
                radius=5,
                fill="#f7f4ed",
                outline="#ada48d",
            )
            d.text(
                (label_x + 7, ly + 5),
                b["code"] + "  " + b["label"],
                font=font(17),
                fill="#2b302a",
            )
    d.text((w - 80, 12), "↑ N", font=font(22), fill="#214c51")
    im.save(out / "labeled-map.png")
    return map_transform(layout)


def export(out):
    out.mkdir(exist_ok=True, parents=True)
    (out / "regions").mkdir(exist_ok=True)
    plan = json.loads(PLAN.read_text())
    layout = plan["map"]
    buildings = identities(layout)
    schedule_path = BANK / "poses.json"
    original = json.loads(schedule_path.read_text())
    if original["plan_sha256"] != digest(PLAN):
        raise ValueError("Map/schedule mismatch")
    base = json.loads((BANK / "kcloud-inputs/conditions.json").read_text())
    if base["manifest_sha256"] != digest(schedule_path):
        raise ValueError("Base model fingerprints belong to another camera schedule")
    model = patrol.PUBLIC / "sdxl-base-1.0"
    toks = [
        CLIPTokenizer.from_pretrained(model / sub, local_files_only=True)
        for sub in ("tokenizer", "tokenizer_2")
    ]
    words = {b["id"]: [b["token"]] for b in buildings}
    if not tokens_ok(OVERVIEW, words, toks):
        raise ValueError("Unbound overview landmark")
    lay = patrol.outline.outline(plan)
    regions = {}
    for b in buildings:
        x, z, x2, z2 = b["footprint_m"]
        m = np.zeros((lucid_map.H, lucid_map.W), "u1")
        a = tuple(np.rint(lucid_map.map_xy(x, z2, lay)).astype(int))
        c = tuple(np.rint(lucid_map.map_xy(x2, z, lay)).astype(int))
        cv2.rectangle(m, a, c, 1, -1)
        regions[b["id"]] = m
    regions["library"][regions["observatory"] > 0] = 0
    np.savez_compressed(out / "overview-regions.npz", **regions)
    write_json(
        out / "overview.json",
        {
            "prompt": OVERVIEW,
            "negative": plan["prompts"]["negative"],
            "map_sha256": digest(PLAN),
            "region_words": words,
            "size": [lucid_map.W, lucid_map.H],
            "regions_sha256": digest(out / "overview-regions.npz"),
            "frame": "north up, x east, z north",
        },
    )
    rows = []
    briefs = []
    conds = {}
    for row in original["poses"]:
        cam = patrol.camera(row["pose"]).resized(*SIZE)
        visible, masks = visibility(cam, layout, buildings)
        bearing = (90 - row["pose"][2]) % 360
        compass = COMPASS[int((bearing + 22.5) // 45) % 8]
        positions = placement_condition(visible, masks)
        prompt, words = street_prompt(compass, positions, toks)
        rid = row["id"]
        path = out / "regions" / (rid + ".npz")
        np.savez_compressed(path, **regional_bands(positions))
        conds[rid] = {"sha256": digest(path), "words": words, "sectors": positions}
        rows.append({**row, "prompt": prompt})
        colors = {b["id"]: b["color"] for b in buildings}
        colors.update(water="#79b6c1", quay="#dbc9a8", land="#b1c1a6")
        screen = np.empty((cam.height, cam.width, 3), "u1")
        screen[:] = [225, 234, 235]
        for k, mask in masks.items():
            screen[mask] = list(bytes.fromhex(colors[k][1:]))
        stream = BytesIO()
        Image.fromarray(screen).save(stream, format="PNG")
        encoded = base64.b64encode(stream.getvalue()).decode()
        briefs.append(
            {
                "id": rid,
                "station": rid.split("-")[0],
                "pose": row["pose"],
                "seed": row["seed"],
                "bearing": round(bearing, 3),
                "screen_png": encoded,
                "visible": visible,
                "sectors": positions,
                "prompt": prompt,
            }
        )
    write_json(
        out / "poses.json",
        {
            **original,
            "placement_condition": "label-and-horizontal-sector-v1",
            "poses": rows,
        },
    )
    write_json(
        out / "conditions.json",
        {
            "manifest_sha256": digest(out / "poses.json"),
            "base_files": base["base_files"],
            "poses": conds,
        },
    )
    transform = draw_map(layout, buildings, rows, out)
    data = {
        "map_sha256": digest(PLAN),
        "source_schedule_sha256": digest(schedule_path),
        "buildings": buildings,
        "stations": len(rows) // 8,
        "size": list(SIZE),
        "eye_y": float(optical_center(cam)[1]),
        "hfov": float(np.degrees(2 * np.arctan(cam.width / (2 * cam.focal)))),
        "transform": transform,
        "views": briefs,
        "overview": OVERVIEW,
    }
    write_json(out / "camera-briefs.json", data)
    template = Path(__file__).with_name("harbor_camera_brief.html").read_text()
    png = base64.b64encode((out / "labeled-map.png").read_bytes()).decode()
    (out / "index.html").write_text(
        template.replace(
            "@@DATA@@", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
        ).replace("@@MAP@@", png)
    )
    print(out, len(rows), len(buildings), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=BANK.parent / "labeled-camera-plan")
    export(p.parse_args().output)

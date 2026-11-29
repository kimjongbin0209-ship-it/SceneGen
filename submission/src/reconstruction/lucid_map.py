"""A single map-conditioned SDXL overhead design and a numbered street camera plan."""

import os
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from . import harbor_landmark_references as places
from . import harbor_map_patrol as patrol
from . import harbor_outline_world as outline
from .bundle import digest
from .completion import save_rgb
from .harbor_third_view import PLAN as HARBOR_PLAN
from .keyframe_mask import optical_center

PLAN = Path(os.environ.get("LUCID_MAP_PLAN", HARBOR_PLAN))
OUT = Path(os.environ.get("LUCID_MAP_OUTPUT", patrol.OUT.parent / "harbor-lucid-map"))
W, H = 768, 432
SEED = 378943


# Coordinate transform of the map design, including its margin.
def map_xy(x, z, layout):
    a, b, c, d = layout["bounds"]
    s = min((W - 32) / (c - a), (H - 32) / (d - b))
    return (W - 1) / 2 + (np.asarray(x) - (a + c) / 2) * s, (H - 1) / 2 - (
        np.asarray(z) - (b + d) / 2
    ) * s


def schedule(plan):
    slots = {}

    def add(p, site, label):
        loc = tuple(float(v) for v in p[:2])
        views = slots.setdefault(loc, [])
        if not any(abs((p[2] - q["pose"][2] + 180) % 360 - 180) < 0.01 for q in views):
            views.append(
                {"pose": [*loc, float(p[2]) % 360], "target": site, "view": label}
            )

    if "cameras" in plan:
        camera_ids = {}
        known_sites = {b["id"] for b in plan["map"]["buildings"]}
        for camera in plan["cameras"]:
            number = camera["number"]
            if type(number) is not int or number < 1:
                raise ValueError("Camera number must be a positive integer")
            key = f"C{number:02d}"
            loc = tuple(map(float, camera["xz_m"]))
            if (
                len(loc) != 2
                or not np.isfinite(loc).all()
                or loc in camera_ids
                or key in camera_ids.values()
            ):
                raise ValueError("Camera numbers and positions must be unique")
            camera_ids[loc] = key
            for angle in camera["poses"]:
                yaw = float(angle["yaw_deg"])
                target = angle.get("target")
                if not np.isfinite(yaw) or (
                    target is not None and target not in known_sites
                ):
                    raise ValueError("Invalid camera angle or target")
                add([*loc, yaw], target, angle.get("view", f"{yaw:.1f}°"))
            if loc not in slots:
                raise ValueError("Camera has no poses")
    else:
        for key, x, z, yaw in plan["anchors"]:
            add([x, z, yaw], None, key)
            add([x, z, yaw + 28], None, key + "-pan")
        for name, _, _, _, views in places.catalog(plan):
            for label, p in views:
                add(p, name, label)
        camera_ids = {loc: f"C{i:02d}" for i, loc in enumerate(slots, 1)}
    if not slots:
        raise ValueError("Map must contain at least one camera")
    remaining = [
        dict(**q, camera=camera_ids[loc], id=camera_ids[loc] + f"-{i + 1:02d}")
        for loc, vs in slots.items()
        for i, q in enumerate(vs)
    ]
    # Starting at the authored quay, favor short steps with a common view direction.
    order = [remaining.pop(0)]
    while remaining:
        x, z, yaw = order[-1]["pose"]

        def travel(v, x=x, z=z, yaw=yaw):
            a, b, angle = v["pose"]
            return np.hypot(a - x, b - z) + 0.055 * abs((angle - yaw + 180) % 360 - 180)

        order.append(
            remaining.pop(
                min(range(len(remaining)), key=lambda i: travel(remaining[i]))
            )
        )
    return order


def landmarks(plan):
    for b in plan["map"]["buildings"]:
        if "term" in b and "appearance" in b:
            yield b, b["term"], b["appearance"]
        elif b["id"] in places.DESIGNS:
            term, appearance = places.DESIGNS[b["id"]]
            yield b, term, appearance


def map_inputs(plan, rows):
    lay = outline.outline(plan)
    canvas = np.full((H, W, 3), [71, 158, 178], np.uint8)

    def rectangle(rect, color):
        a, b, c, d = rect
        p = tuple(np.rint(map_xy(a, b, lay)).astype(int))
        q = tuple(np.rint(map_xy(c, d, lay)).astype(int))
        cv2.rectangle(canvas, p, q, color, -1)

    for r in lay["land"]:
        rectangle(r, (136, 150, 110))
    for r in lay["quay"]:
        rectangle(r, (191, 178, 144))
    for r in plan["map"]["buildings"]:
        rectangle(r["footprint_m"], (113, 101, 87))
    clean = canvas.copy()
    ux = np.zeros((H, W), bool)
    for n in dict.fromkeys(r["camera"] for r in rows):
        selected = [r for r in rows if r["camera"] == n]
        x, z, _ = selected[0]["pose"]
        p = tuple(np.rint(map_xy(x, z, lay)).astype(int))
        for r in selected:
            yaw = np.deg2rad(r["pose"][2])
            q = np.rint(np.asarray(p) + [9 * np.cos(yaw), -9 * np.sin(yaw)]).astype(int)
            cv2.line(canvas, p, tuple(q), (145, 59, 32), 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 2, (29, 43, 39), -1, cv2.LINE_AA)
        for dx, dy in [(3, -3), (-17, -4), (2, 11), (-19, 11), (3, -13), (-17, 20)]:
            tx, ty = p[0] + dx, p[1] + dy
            area = ux[ty - 8 : ty + 2, tx - 1 : tx + 16]
            if area.size and not area.any():
                area[:] = True
                break
        cv2.putText(
            canvas,
            n[1:],
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.29,
            (26, 32, 28),
            1,
            cv2.LINE_AA,
        )
    return clean, canvas


def make_overview():
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    from PIL import Image

    from .harbor_learned_preview import PUBLIC
    from .lora import activate_adapter

    OUT.mkdir(parents=True, exist_ok=True)
    plan = patrol.read(PLAN)
    rows = schedule(plan)
    clean, numbered = map_inputs(plan, rows)
    save_rgb(OUT / "footprints.png", clean)
    save_rgb(OUT / "numbered-map.png", numbered)
    # Camera symbols are metadata. Rasterizing them into the appearance latent turns them into boats.
    # Add low-frequency surface variation to the outline while retaining the footprint positions.
    rng = np.random.default_rng(SEED)
    noise = (
        cv2.resize(
            rng.normal(size=(54, 96)).astype("f4"),
            (W, H),
            interpolation=cv2.INTER_CUBIC,
        )
        * 8
    )
    guide = np.uint8(
        np.clip(
            clean.astype(float) + noise[..., None] + rng.normal(0, 3, (H, W, 1)), 0, 255
        )
    )
    save_rgb(OUT / "overview-guide.png", guide)
    prompt = "Drone photograph straight down over an ancient coastal port, limestone warehouse, customs hall, sailmaking shed, rope storehouse, octagonal library observatory, harbor house, round lighthouse, limestone quay, turquoise bay, rocky green headland, textured blue slate roofs, Mediterranean afternoon."
    prompt = plan["prompts"].get("overview", prompt)
    from .harbor_layout_attention import LayoutBias

    regions = {}
    words = {}
    buildings = landmarks(plan)
    for b, term, _appearance in buildings:
        a, z, c, f = b["footprint_m"]
        rect = np.zeros((H, W), np.float32)
        cv2.rectangle(
            rect,
            tuple(np.rint(map_xy(a, z, outline.outline(plan))).astype(int)),
            tuple(np.rint(map_xy(c, f, outline.outline(plan))).astype(int)),
            1,
            -1,
        )
        regions[b["id"]] = cv2.GaussianBlur(rect, (0, 0), 3)
        words[b["id"]] = (term,)
    negative = (
        plan["prompts"]["negative"]
        + ", diagram, arrows, typography, numbers, text labels, street level, horizon"
    )
    write_report(
        OUT / "cameras.json",
        {
            "plan_sha256": digest(PLAN),
            "numbered_map_sha256": digest(OUT / "numbered-map.png"),
            "poses": rows,
            "seed": SEED,
            "prompt": prompt,
            "guide_sha256": digest(OUT / "overview-guide.png"),
            "strength": 0.85,
            "steps": 32,
            "input_size": [W, H],
        },
    )
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        str(PUBLIC / "sdxl-base-1.0"),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, patrol.bench.ADAPTER)
    pipe.to("mps")
    pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)
    bias = LayoutBias(pipe, prompt, [regions], strength=2.5, words=words)
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=Image.fromarray(guide),
            generator=torch.Generator(device="cpu").manual_seed(SEED),
            strength=0.85,
            num_inference_steps=32,
            guidance_scale=6.0,
        ).images[0]
    if not bias.calls:
        raise RuntimeError("Map regions were not applied")
    save_rgb(OUT / "overview.png", np.asarray(result))
    write_report(
        OUT / "overview.json",
        {
            "image_sha256": digest(OUT / "overview.png"),
            "inputs_sha256": digest(OUT / "cameras.json"),
            "model": "SDXL Base 1.0 + team LoRA",
            "adapter_sha256": digest(
                patrol.bench.ADAPTER / "pytorch_lora_weights.safetensors"
            ),
        },
    )
    print("overview generated", len(rows), "poses", flush=True)


def street_condition(cam, plan, master, target):
    layout = outline.outline(plan)
    eye = optical_center(cam)
    rays = cam.rays()
    ground = np.divide(
        -eye[1],
        rays[..., 1],
        out=np.full(rays.shape[:2], 150.0),
        where=rays[..., 1] < -0.012,
    )
    xyz = eye + np.minimum(ground, 150)[..., None] * rays
    x, y = map_xy(xyz[..., 0], xyz[..., 2], layout)
    blurred = cv2.GaussianBlur(master, (0, 0), 3)
    ground_color = cv2.remap(
        blurred,
        x.astype("f4"),
        y.astype("f4"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    horizon = np.clip((rays[..., 1] + 0.04) * 12, 0, 1)[..., None]
    guide = ground_color * (1 - horizon) + np.array([161, 190, 209]) * horizon
    regions = outline.projected_layout(layout, cam, regions=True)
    masks = {"quay": regions["quay"], "water": regions["water"]}
    words = {"quay": ("quay",), "water": ("bay",)}
    names = []
    for b, _, _ in landmarks(plan):
        name = b["id"]
        r = b["footprint_m"]
        heat = outline.projected_layout(
            {**layout, "buildings": [r]}, cam, regions=True
        )["buildings"]
        if heat.max() < 0.16:
            continue
        cx, cz = (np.array(r[:2]) + r[2:]) / 2
        mx, my = np.rint(map_xy(cx, cz, layout)).astype(int)
        col = np.median(
            blurred[max(0, my - 3) : my + 4, max(0, mx - 3) : mx + 4], axis=(0, 1)
        )
        names.append((name, heat, np.hypot(cx - eye[0], cz - eye[2]), col))
    # Individual place words and their camera-space footprints stay distinct.
    names = sorted(names, key=lambda rec: (rec[0] != target, rec[2]))[:4]
    tokens = {b["id"]: word for b, word, _ in landmarks(plan)}
    descriptions = {
        "library": "octagonal limestone library observatory",
        "quay-warehouse": "limestone warehouse with timber doors",
        "customs-hall": "two-arched customs hall",
        "sailmaking-shed": "timber sailmaking shed",
        "rope-store": "rope storehouse",
        "harbor-house": "slate-roofed harbor house",
        "lighthouse": "round cape lighthouse",
    }
    descriptions.update(
        {
            b["id"]: appearance
            for b, _, appearance in landmarks(plan)
            if "appearance" in b
        }
    )
    text = ", ".join(descriptions[n] for n, _, _, _ in names)
    for n, mask, _, col in reversed(names):
        masks[n] = mask
        words[n] = (tokens[n],)
        mix = cv2.resize(mask, (cam.width, cam.height))[..., None] * 0.42
        guide = guide * (1 - mix) + col * mix
    prompt = f"Street level photograph of the ancient harbor, {text}. Worn limestone quay, sheltered turquoise bay, timber boats, warm afternoon light, natural materials."
    if "street" in plan["prompts"]:
        prompt = plan["prompts"]["street"].replace("{landmarks}", text)
    return np.uint8(np.clip(guide, 0, 255)), masks, words, prompt


if __name__ == "__main__":
    make_overview()

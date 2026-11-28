"""Two-layer shared background: one animal-free RGB-D panorama, lifted to 3D once, then only rendered.

Every later stage (keyframes, disocclusion, stations, gap repair) used to paint its own
background into its own holes, so the same hill was drawn several times and the copies met in
visible seams. Here, right after the Front anchor is fused:

1. The two animals are masked out of the Front image and SDXL Base paints the empty pasture
   behind them once (best of a few seeds by join visibility, Poisson-joined to the anchor).
2. The clean Front image is warped onto a cylinder around the Front camera and outpainted to
   +-80 degrees of yaw (`meadow_panorama.outpaint`). The outpaint redraws a band inside the
   anchor and Poisson-joins there; the anchor splats in that band are replaced by the panorama,
   or the join the panorama hides would reappear at the anchor's border.
3. Depth: behind the animals, DA2 on the clean image fitted to the anchor's depth and seated on
   the surrounding ground; outside the Front view, DA2 on rotation-only crops of the panorama,
   each fitted and seated on what is already lifted. All crops share the Front optical centre, so
   the panorama is sampled without parallax error.
4. These splats join the world behind the anchor's animals. Later stages see them as existing
   surface and only generate what is still missing (near ground behind the start, residual gaps).

Source ids: SOURCE for the ground behind the animals, SOURCE + 1 + k for crop k.
"""

import json

import cv2
import numpy as np
from PIL import Image

SOURCE = 40
YAWS = (-20.0, 20.0, -40.0, 40.0)
HALO = 6  # GRID px the animal mask grows so silhouette pixels with blended depth are repainted
FEET = 12  # extra GRID px the mask grows downwards to take in the hooves
CANDIDATES = 3
VBAND = 24  # px the panorama join also reaches into the anchor above and below
OVERLAP = 4  # GRID px new layers overlap the anchor around what they replace, so no crack opens


def animal_mask(depth, max_depth=20.0, halo=HALO):
    """The two largest near blobs clearly in front of their surroundings (the cows), grown by `halo`.

    `foreground` only fires within a window of the outline, so on a large animal it finds a ring;
    each blob is filled to its convex hull. Ground that the hull takes in (between the legs, under
    the head) is repainted as ground, and `build` lifts only pixels the anchor shows in front.
    """
    from scipy import ndimage

    from .meadow_world import foreground

    mask = foreground(depth, np.ones(depth.shape, bool))
    mask = cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_OPEN, np.ones((5, 5), "u1")) > 0
    labels, count = ndimage.label(mask)
    if not count:
        return np.zeros(depth.shape, bool)
    index = range(1, count + 1)
    sizes = np.asarray(ndimage.sum(mask, labels, index))
    medians = np.asarray(ndimage.median(depth, labels, index))
    # Trees and the cabin also stand out; the animals are the large near blobs.
    sizes = np.where(medians < max_depth, sizes, 0)
    out = np.zeros(depth.shape, "u1")
    for k in np.argsort(sizes)[::-1][:2]:
        if sizes[k] > 0:
            y, x = np.nonzero(labels == k + 1)
            cv2.fillConvexPoly(out, cv2.convexHull(np.stack((x, y), axis=1).astype(np.int32)), 1)
    # Hooves stand on the ground at ground depth, below the outline foreground() finds.
    out = cv2.dilate(out, np.ones((FEET + 1, 1), "u1"), anchor=(0, FEET))
    return cv2.dilate(out, np.ones((2 * halo + 1, 2 * halo + 1), "u1")) > 0


def inpaint_best(pipe, embeddings, rgb, edit, seed, candidates=CANDIDATES):
    """SDXL Base inpaint of `edit`, Poisson-joined to the rest; the seed with the least visible join wins."""
    import torch
    from types import SimpleNamespace

    from .inpaint import poisson
    from .meadow_panorama import join_score
    from .town_memory import guide_image

    h, w = edit.shape
    init = guide_image(SimpleNamespace(rgb=rgb, supported=~edit), edit)
    best, calls = None, []
    for c in range(candidates):
        s = seed + c
        with torch.inference_mode():
            out = pipe(**embeddings, image=Image.fromarray(init), mask_image=Image.fromarray(edit.astype("u1") * 255),
                       strength=1.0, width=w, height=h, original_size=(h, w), target_size=(h, w),
                       num_inference_steps=32, guidance_scale=5.0,
                       generator=torch.Generator(device="cpu").manual_seed(s)).images[0]
        joined = np.rint(poisson(np.asarray(out), rgb, edit)).clip(0, 255).astype("u1")
        joined[~edit] = rgb[~edit]
        score = join_score(joined, edit)
        calls.append({"seed": s, "join_ratio": score})
        if best is None or score < best[0]:
            best = (score, joined, s)
    return best[1], {"calls": calls, "selected_seed": best[2], "edited_px": int(edit.sum())}


def ring(mask, width):
    """Pixels within `width` px outside `mask`."""
    k = np.ones((2 * width + 1, 2 * width + 1), "u1")
    return (cv2.dilate(mask.astype("u1"), k) > 0) & ~mask


def seen_from_front(cam, front, mask):
    """`mask` (Front pixels) resampled into a camera sharing the Front optical centre."""
    from .keyframe_mask import optical_center

    uv, z = front.project((optical_center(cam) + cam.rays()).reshape(-1, 3))
    h, w = mask.shape
    x, y = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
    inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.zeros(len(z), bool)
    out[inside] = mask[y[inside], x[inside]]
    return out.reshape(cam.height, cam.width)


def seated_depth(raw, known_depth, region, fit_on):
    """DA2 depth fitted to the existing surface and seated on it along the boundary of `region`."""
    from .lucid_station_world import fit_depth
    from .meadow_expand import seat_depth

    aligned, fit = fit_depth(raw, known_depth, fit_on)
    return seat_depth(aligned, known_depth, region), fit


def lift(surface, cam, rgb_native, raw, known_depth, region, fit_on, source, history):
    """Fit DA2 depth to existing surface, seat it on the boundary, and lift `region` as splats."""
    from .lucid_world import protect
    from .meadow_world import GRID

    seated, fit = seated_depth(raw, known_depth, region, fit_on)
    small = cv2.resize(rgb_native, GRID, interpolation=cv2.INTER_AREA)
    layer = surface(cam, small, seated, region, source)
    kept = protect(layer, history)
    return kept, seated, {"fit": fit, "candidates": len(layer), "added": len(kept)}


def build(pipe, depth_model, renderer, cloud, front_rgb, front_depth, out, seed, surface):
    """Add the shared background layers to `cloud` (which holds only the Front anchor).

    `surface` is passed in by the caller so its --edge-aware setting applies (meadow_world runs as
    __main__, and a fresh import of it would carry the default flags). Returns the cloud, a record,
    and the Front image the later colour optimisation should fit (GRID size).
    """
    from . import meadow_panorama
    from . import meadow_sdxl as sdxl
    from .harbor_kcloud_placement import screen
    from .harbor_pose_sampling import checksum, write_record
    from .meadow_expand import LANDSCAPE, encode
    from .meadow_world import GRID
    from .town_geometry import camera_at

    out.mkdir(parents=True, exist_ok=True)
    front = camera_at(0.0, 0.0, 0.0, size=GRID)
    native = camera_at(0.0, 0.0, 0.0, size=sdxl.SIZE)
    record = {"source": SOURCE, "yaws": list(YAWS), "halo_px": HALO, "candidates": CANDIDATES}
    embeddings = encode(pipe, LANDSCAPE)

    # 1. Paint the pasture behind the animals once.
    animals = animal_mask(front_depth)
    edit = cv2.resize(animals.astype("u1"), sdxl.SIZE, interpolation=cv2.INTER_NEAREST) > 0
    clean, info = inpaint_best(pipe, embeddings, front_rgb, edit, seed + 700)
    Image.fromarray(clean).save(out / "clean-front.png")
    Image.fromarray(animals.astype("u1") * 255).save(out / "animal-mask.png")
    record["clean_front"] = {**info, "sha256": checksum(out / "clean-front.png")}

    # Front pixel of every anchor splat.
    uv, z = front.project(cloud.means)
    x = np.clip(np.rint(uv[:, 0]).astype(int), 0, GRID[0] - 1)
    y = np.clip(np.rint(uv[:, 1]).astype(int), 0, GRID[1] - 1)
    anchor_splats = (cloud.sources == 0) & (z > 0)

    # Inside the mask, the anchor pixels clearly in front of the painted ground are the animals;
    # the rest is anchor ground, which the clean image replaces so that the change from anchor to
    # painted ground happens on the mask border, where the Poisson join made it continuous.
    raw = cv2.resize(depth_model.estimate(clean)[0], GRID, interpolation=cv2.INTER_AREA)
    known = np.where(animals, np.nan, front_depth).astype("f4")
    fit_on = ~cv2.dilate(animals.astype("u1"), np.ones((25, 25), "u1")).astype(bool) & np.isfinite(known)
    seated, _ = seated_depth(raw, known, animals, fit_on)
    cows = animals & (front_depth < 0.95 * seated)
    ground = animals & ~cows
    # Around the mask the clean image equals the anchor: overlap there instead of leaving a seam gap.
    rim = ring(animals, OVERLAP)
    guard = [(front, np.where(ground | rim, np.nan, front_depth).astype("f4"))]
    behind, _, info = lift(surface, front, clean, raw, known, animals | rim, fit_on, SOURCE, guard)
    layers = [behind]
    record["behind_animals"] = {**info, "animal_px": int(cows.sum()), "ground_px": int(ground.sum())}

    # 2. One panorama of the clean landscape.
    warped, seen = meadow_panorama.anchor_to_cylinder(clean, native)
    pano, calls = meadow_panorama.outpaint(pipe, embeddings, warped, seen, seed + 500, vband=VBAND)
    Image.fromarray(pano).save(out / "panorama.png")
    record["panorama"] = {"calls": calls, "shape": list(pano.shape), "vband": VBAND,
                          "sha256": checksum(out / "panorama.png")}

    # Anchor pixels the panorama redrew (its join bands): the world shows the panorama there.
    redrawn_cyl = seen & np.any(pano != warped, axis=-1)
    u, v, inside = meadow_panorama.ray_to_cylinder(front.rays(), native, float(native.intrinsic[0, 0]),
                                                   pano.shape[:2])
    ui = np.clip(np.rint(u).astype(int), 0, pano.shape[1] - 1)
    vi = np.clip(np.rint(v).astype(int), 0, pano.shape[0] - 1)
    redrawn = inside & redrawn_cyl[vi, ui] & ~animals
    redrawn = cv2.dilate(redrawn.astype("u1"), np.ones((3, 3), "u1")).astype(bool) & ~animals
    replaced = anchor_splats & (redrawn | ground)[y, x]
    animal_splats = anchor_splats & cows[y, x]
    cloud = cloud.take(~replaced)
    # Background-only renders: everything but the animals.
    background = cloud.take(~animal_splats[~replaced]).append(behind)
    # Crops may overlap the anchor just outside the band, where the panorama equals the anchor.
    history = [(front, np.where(redrawn | ground | ring(redrawn, OVERLAP), np.nan, front_depth).astype("f4"))]
    record["replaced_anchor"] = {"band_px": int(redrawn.sum()), "ground_px": int(ground.sum()),
                                 "splats": int(replaced.sum())}
    # The Front image the colour optimisation later fits: whatever replaced the anchor.
    front_plate, _ = meadow_panorama.plate(pano, native, native)
    target = cv2.resize(front_rgb, GRID, interpolation=cv2.INTER_AREA)
    target[redrawn] = cv2.resize(front_plate, GRID, interpolation=cv2.INTER_AREA)[redrawn]
    target[ground] = cv2.resize(clean, GRID, interpolation=cv2.INTER_AREA)[ground]
    zone = ring(redrawn | ground, OVERLAP + 2) | redrawn | ground

    # 3. Rotation-only crops: no parallax, so the panorama is exact; lift only what is still missing.
    record["crops"] = []
    for k, yaw in enumerate(YAWS):
        cam = camera_at(0.0, 0.0, yaw, size=GRID)
        plate, covered = meadow_panorama.plate(pano, native, cam.resized(*sdxl.SIZE))
        Image.fromarray(plate).save(out / f"crop{yaw:+.0f}.png")
        obs = screen(renderer, background, cam)
        cover = cv2.resize(covered.astype("f4"), GRID, interpolation=cv2.INTER_AREA) > 0.99
        raw = cv2.resize(depth_model.estimate(plate)[0], GRID, interpolation=cv2.INTER_AREA)
        # Near what replaced the anchor, not fully opaque counts as missing: a half-covered border
        # pixel would otherwise stay a crack. Duplicates on the anchor's surface fail `protect`.
        region = (~obs.supported | ((obs.alpha < 0.99) & seen_from_front(cam, front, zone))) & cover
        layer, _, info = lift(surface, cam, plate, raw, obs.depth, region, obs.supported & cover, SOURCE + 1 + k, history)
        background = background.append(layer)
        layers.append(layer)
        record["crops"].append({"yaw": yaw, "missing_px": int(region.sum()), **info})
        print("shared background", f"{yaw:+.0f}", int(region.sum()), len(layer), flush=True)

    for layer in layers:
        cloud = cloud.append(layer)
    record["added"] = int(sum(len(layer) for layer in layers))
    write_record(out / "background.json", json.loads(json.dumps(record, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))
    return cloud, record, target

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

# `--shared-background 2` (2026-11-30): fixes for what the submission's inspection cameras showed.
# - the Front view must stay the anchor: a narrow full-strength join band plus one low-strength
#   repaint around the join, instead of redrawing 96 px of the anchor (and 24 px top/bottom);
# - no dark storm sky: candidates are penalised when their generated sky is darker than the
#   anchor's (sky = far DA2 depth in the upper part of the image), and more seeds are tried;
# - no sunlit patch where the cows were: candidates are penalised for pixels brighter than the
#   surrounding ground;
# - anchor splats on the left/right image border (unreliable edge depth, seen as a white streak
#   at oblique views) are replaced by the panorama like the join band.
VERSION = 1
NEGATIVE_V2 = (", storm clouds, dark clouds, dramatic sky, lone tree, isolated tree, acacia, savanna,"
               " sunlit patch, bright spot, glare, puddle")
V2 = {"clean_candidates": 5, "bright_weight": 30.0, "band": 32, "vband": 0, "pano_candidates": 6,
      "harmonize": (64, 0.4), "border_px": 8, "sky_weight": 1.0}


# `--shared-background 3`: version 2 plus bridges inside the animals. An animal lifted from one
# view is a relief: where its own depth steps (the far haunch behind the body), an oblique camera
# looks through the step onto the ground and the haunch reads as a detached flap. Each pixel on the
# near side of such a step is extruded along its ray to the far side, so the step shows coat.
BRIDGE_SOURCE = SOURCE + 9
BRIDGE = {"window": 5, "jump": 0.06, "max_gap_m": 3.0, "max_samples": 40}
# Version 3 also paints the clean Front from grass copied sideways (same image rows, so the same
# perspective scale) at reduced strength: a full-strength fill often grows a mound where a cow stood.
# Candidates are still scored for new low-frequency structure.
V3 = {"clean_candidates": 8, "structure_weight": 0.125, "clean_init": "sideways", "clean_strength": 0.6}
# Version 4 drops the bridges (they read as horizontal fins beside the animals at oblique views),
# keeps the sideways clean Front, and also penalises panorama candidates whose upper join band is a flat dark haze, and grows
# the animal mask into non-grass pixels touching it (hooves, tail tips) before painting the clean Front.
V4 = {"haze_weight": 8.0, "colour_band": 14, "colour_pad": 3}
# Version 5 also outpaints the panorama `pad` px above and below (sky and near ground) and lifts it
# with taller rotation-only crops, including one at yaw 0: cameras that move back or turn see more
# sky and nearer ground than the anchor's vertical field of view, and stations used to fill those
# strips as stretched streaks. `pad` is in native px; the GRID crop is 3/4 of it. The sliver gaps the
# cylinder warp leaves above and below the anchor's corners are filled by diffusion first.
V5 = {"pad": 256, "band": 48, "vband": 24, "candidates": 3}
# Version 7: v6 with negatives against the wavy, mound-covered slopes the panorama drew on the left
# since v4 (they read as waves at oblique views).
NEGATIVE_V7 = ", bumpy terrain, mounds, hummocks, wavy hills, ripples, dunes, terraces"
# Version 8: v7 plus a sky dome. Rotation-only crops never see the sky behind a hill crest, so a
# camera that moves sideways looks through a gap there and stations fill it with specks at crest
# depth. The dome is the panorama's sky, continued down behind the hills by diffusion, lifted at
# a fixed far depth behind everything (half-resolution crops at yaw 0 and +-40: it is smooth).
# Version 13: v10 with the near ground below the anchor mirrored instead of outpainted (v12's prompt
# still drew tall tufts there); SDXL extends only the sky. v12 is a branch, not kept.
# Version 12: v10 (not v11) with its own prompt for the above/below outpaint: the landscape prompt's
# "uneven pasture grass in the foreground" drew dark, tall tufts in the near ground the rear camera sees.
NEAR_GROUND = ("Detailed landscape photograph of an Alpine pasture in golden late afternoon side light. "
               "Short, evenly sunlit grass close to the camera continues the same meadow, a pale sky above "
               "the hills. Ground level wide-angle photograph.")
NEGATIVE_V12 = ", tall grass, grass tufts, dark patches, deep shadows, mud, rocks"
# Version 11 (a branch, not kept by v12): v10 redrawing less of the anchor for the Front view: the low-strength join repaint
# reaches 16 px (not 64) into the anchor, and the above/below outpaint 8 px (not 24).
V11 = {"harmonize_inside": 16, "vband": 8}
# Version 10: v9 without the anchor splats on the animals' outer 2 px.
V10 = {"fringe_px": 2}
# Version 9: v8, and every non-grass pixel inside the animal mask stays an animal splat.
V8 = {"depth_m": 150.0, "margin_px": 80, "yaws": (0.0, -40.0, 40.0), "scale": 0.5}
DOME_SOURCE = SOURCE + 10
# Version 6: v5 put the mirrored slivers in before outpainting, so the left/right join became a
# straight full-height edge between mirrored forest and generated sky. v6 outpaints first (as v2)
# and then replaces the slivers with the mirror, Poisson-joined to what SDXL drew around them.


def bridge(cam, rgb, depth, animals, source=BRIDGE_SOURCE, stride=2, window=5, jump=0.06, max_gap_m=3.0,
           max_samples=40):
    """Splats behind near-side pixels of depth steps inside `animals`, spaced to look solid."""
    from .geometry import Cloud, CELL_METERS

    kernel = np.ones((window, window), "u1")
    finite = animals & np.isfinite(depth) & (depth > 0.15)
    lo = cv2.erode(np.where(finite, depth, np.inf).astype("f4"), kernel)
    hi = cv2.dilate(np.where(finite, depth, 0).astype("f4"), kernel)
    inner = cv2.erode(finite.astype("u1"), kernel) > 0
    gap = hi - lo
    near = inner & (gap > jump * lo) & (gap < max_gap_m) & (depth - lo < 0.5 * gap)
    y, x = np.nonzero(near)
    on = ((y % stride) == stride // 2) & ((x % stride) == stride // 2)
    y, x = y[on], x[on]
    if not len(x):
        return None, 0
    z0, z1 = depth[y, x].astype("f8"), hi[y, x].astype("f8")
    foot = 0.68 * stride * z0 / cam.focal
    count = np.clip(np.ceil((z1 - z0) / (1.5 * foot)), 1, max_samples).astype(int)
    rep = np.repeat(np.arange(len(x)), count)
    k = np.concatenate([np.arange(1, c + 1) for c in count]) / np.repeat(count, count)
    z = z0[rep] + (z1 - z0)[rep] * k
    rays = cam.rays()[y, x][rep]
    centre = cam.pose.center * CELL_METERS
    means = (centre + rays * z[:, None]).astype("f4")
    sigma = np.maximum(foot[rep], 0.6 * (z1 - z0)[rep] / count[rep])
    covars = (np.eye(3)[None] * (sigma ** 2)[:, None, None]).astype("f4")
    colours = rgb[y, x][rep].astype("f4") / 255
    normals = (-rays / np.linalg.norm(rays, axis=1, keepdims=True)).astype("f4")
    cloud = Cloud(means, normals, covars, colours, np.full(len(z), 0.94, "f4"), np.full(len(z), source, "u2"))
    return cloud, int(len(x))


def configure(version):
    global VERSION
    VERSION = int(version)


def lightness(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)[..., 0].astype("f4") * (100 / 255)


def bright_patches(rgb, edit, ring_px=30):
    """Share of edited pixels brighter than almost all of the ground around the edit."""
    ring = (cv2.dilate(edit.astype("u1"), np.ones((2 * ring_px + 1, 2 * ring_px + 1), "u1")) > 0) & ~edit
    if not edit.any() or not ring.any():
        return 0.0
    L = lightness(rgb)
    return float((L[edit] > np.percentile(L[ring], 99) + 3).mean())


def new_structure(rgb, edit, sigma=8.0):
    """Mean |low-pass lightness - smooth membrane from the surroundings| inside `edit` (L units).

    Empty ground behind an animal should continue the shading around it; a mound, a patch of
    light or a shadow SDXL adds shows up as low-frequency lightness the membrane does not have."""
    if not edit.any():
        return 0.0
    L = cv2.GaussianBlur(lightness(rgb), (0, 0), sigma)
    small = (L.shape[1] // 4, L.shape[0] // 4)
    l4 = cv2.resize(L, small, interpolation=cv2.INTER_AREA)
    e4 = cv2.resize(edit.astype("u1"), small, interpolation=cv2.INTER_NEAREST)
    e4 = cv2.dilate(e4, np.ones((3, 3), "u1"))
    membrane = cv2.inpaint(np.clip(l4 * 2.55, 0, 255).astype("u1"), e4, 15, cv2.INPAINT_TELEA).astype("f4") / 2.55
    return float(np.abs(l4 - membrane)[e4 > 0].mean())


def sideways_fill(rgb, edit, margin=12, step=8):
    """Fill each component of `edit` with the image beside it in the same rows, Poisson-joined.

    Ground at the same image rows has the same perspective scale, so grass copied sideways keeps
    the pasture flat; it is a starting point that SDXL then repaints at low strength."""
    from scipy import ndimage

    from .inpaint import poisson

    h, w = edit.shape
    out = rgb.copy()
    labels, count = ndimage.label(edit)
    taken = edit.copy()
    for k in range(1, count + 1):
        comp = labels == k
        ys, xs = np.nonzero(comp)
        width = xs.max() - xs.min() + 1
        best = None
        for base in range(width + margin, w, step):
            for dx in (base, -base):
                x2 = xs + dx
                if x2.min() < 0 or x2.max() >= w:
                    continue
                clash = taken[ys, x2].mean()
                if best is None or clash < best[0]:
                    best = (clash, dx)
            if best is not None and best[0] == 0:
                break
        if best is None:
            continue
        out[ys, xs] = rgb[ys, xs + best[1]]
    return np.rint(poisson(out, rgb, edit)).clip(0, 255).astype("u1")


def sky_mask(depth, fraction=0.8, top=0.6):
    rows = np.arange(depth.shape[0])[:, None] < top * depth.shape[0]
    return rows & (depth >= fraction * float(depth.max()))


def sky_reference(rgb, depth_model):
    """Mean and 5th-percentile lightness of the anchor's sky (pale fallback if it shows none)."""
    sky = sky_mask(depth_model.estimate(rgb)[0])
    if sky.sum() < 500:
        return 75.0, 60.0
    L = lightness(rgb)[sky]
    return float(L.mean()), float(np.percentile(L, 5))


def haze(rgb, have, reference, width=96, top=0.45, window=9, flat=2.5):
    """Share of the upper join band that is flat and darker than the anchor's sky.

    Where the anchor's dark hill touches its top edge and the outpaint put sky beside it, the
    Poisson join smears the hill into the sky as a smooth dark haze. Foliage is as dark but textured."""
    from .meadow_panorama import join_band

    band = join_band(have, ~have, width)
    band[int(top * band.shape[0]):] = False
    if band.sum() < 500:
        return 0.0
    L = lightness(rgb)
    m = cv2.blur(L, (window, window))
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (window, window)) - m * m, 0))
    return float(((sd < flat) & (m < reference[1] - 10))[band].mean())


def sky_penalty(depth_model, reference, weight, haze_weight=0.0):
    """Score term for outpaint candidates: generated sky darker than the anchor's sky."""
    mean, low = reference

    def score(joined, edit, have):
        joined = np.rint(joined).clip(0, 255).astype("u1")
        extra = haze_weight * haze(joined, have, reference) if haze_weight else 0.0
        sky = sky_mask(depth_model.estimate(joined)[0]) & edit
        if sky.sum() < 500:
            return extra
        L = lightness(joined)[sky]
        return weight * (max(0.0, mean - float(L.mean())) / 10 + 2 * float((L < low - 10).mean())) + extra

    return score


def sky_dome(pano, depth_model, margin):
    """The panorama's sky continued down behind the hills: (image, mask of the dome's rows)."""
    sky = sky_mask(depth_model.estimate(pano)[0])
    h, w = sky.shape
    has = sky.any(axis=0)
    lowest = (h - 1 - np.argmax(sky[::-1], axis=0)).astype("f4")
    # Columns where a tree hides all sky take the sky line of their neighbours.
    lowest = np.interp(np.arange(w), np.nonzero(has)[0], lowest[has]) if has.any() else np.full(w, -1.0)
    # A crest seen from a little to the side hides sky a few columns over: widen sideways.
    lowest = cv2.dilate(lowest.astype("f4")[None], np.ones((1, 61), "u1"))[0].astype(int)
    dome = np.arange(h)[:, None] <= (lowest + margin)[None, :]
    small = (w // 4, h // 4)
    # Continue the sky only from sky pixels: everything else is hole, so no hill colour bleeds in.
    hole = cv2.resize((~sky).astype("u1"), small, interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(cv2.resize(pano, small, interpolation=cv2.INTER_AREA), hole, 9, cv2.INPAINT_TELEA)
    filled = cv2.GaussianBlur(cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    image = np.where(sky[..., None], pano, filled)
    return np.where(dome[..., None], image, 0).astype("u1"), dome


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


def grass_like(rgb):
    """Sunlit grass or a green/yellow shadow (OpenCV HSV hue 0..180)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((H >= 24) & (H <= 55) & (S > 70)) | ((V < 70) & (H >= 20) & (H <= 70))


def grow_by_colour(rgb, mask, band=14, pad=3):
    """Add to `mask` the non-grass pixels connected to it within `band` px (hooves, a tail tip).

    The depth outline can stop a few px short of a hoof standing at ground depth; the Poisson join
    of the clean Front then diffuses its colour into the painted ground as a soft smear."""
    from scipy import ndimage

    near = cv2.dilate(mask.astype("u1"), np.ones((2 * band + 1, 2 * band + 1), "u1")) > 0
    candidate = ~grass_like(rgb) & near & ~mask
    candidate = cv2.morphologyEx(candidate.astype("u1"), cv2.MORPH_OPEN, np.ones((2, 2), "u1")) > 0
    labels, _ = ndimage.label(candidate | mask)
    added = np.isin(labels, np.unique(labels[mask])) & candidate
    return mask | (cv2.dilate(added.astype("u1"), np.ones((2 * pad + 1, 2 * pad + 1), "u1")) > 0), added


def inpaint_best(pipe, embeddings, rgb, edit, seed, candidates=CANDIDATES, bright_weight=0.0, structure_weight=0.0,
                 init=None, strength=1.0):
    """SDXL Base inpaint of `edit`, Poisson-joined to the rest; the seed with the least visible join wins.

    With `bright_weight`, a candidate's score also grows with its share of unusually bright pixels.
    `init` replaces the default guide image (e.g. `sideways_fill`), usually with `strength` < 1."""
    import torch
    from types import SimpleNamespace

    from .inpaint import poisson
    from .meadow_panorama import join_score
    from .town_memory import guide_image

    h, w = edit.shape
    if init is None:
        init = guide_image(SimpleNamespace(rgb=rgb, supported=~edit), edit)
    best, calls = None, []
    for c in range(candidates):
        s = seed + c
        with torch.inference_mode():
            out = pipe(**embeddings, image=Image.fromarray(init), mask_image=Image.fromarray(edit.astype("u1") * 255),
                       strength=strength, width=w, height=h, original_size=(h, w), target_size=(h, w),
                       num_inference_steps=32, guidance_scale=5.0,
                       generator=torch.Generator(device="cpu").manual_seed(s)).images[0]
        joined = np.rint(poisson(np.asarray(out), rgb, edit)).clip(0, 255).astype("u1")
        joined[~edit] = rgb[~edit]
        score = join_score(joined, edit)
        row = {"seed": s, "join_ratio": score}
        if bright_weight:
            row["bright"] = bright_patches(joined, edit)
            score += bright_weight * row["bright"]
        if structure_weight:
            row["structure_L"] = new_structure(joined, edit)
            score += structure_weight * row["structure_L"]
        calls.append(row)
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


def taller(cam, rows):
    """`cam` with `rows` more pixel rows, half above and half below, same focal and centre."""
    from .geometry import Camera

    intrinsic = cam.intrinsic.copy()
    intrinsic[1, 2] = (cam.height + rows - 1) / 2
    return Camera(cam.pose, intrinsic, cam.width, cam.height + rows, cam.world_to_camera)


def lift(surface, cam, rgb_native, raw, known_depth, region, fit_on, source, history):
    """Fit DA2 depth to existing surface, seat it on the boundary, and lift `region` as splats."""
    from .lucid_world import protect

    seated, fit = seated_depth(raw, known_depth, region, fit_on)
    small = cv2.resize(rgb_native, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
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
    v2 = VERSION >= 2
    record = {"source": SOURCE, "yaws": list(YAWS), "halo_px": HALO, "candidates": CANDIDATES,
              "version": VERSION, **({"v2": V2, "negative_extra": NEGATIVE_V2} if v2 else {}),
              **({"v3": V3} if VERSION >= 3 else {}), **({"bridge": BRIDGE} if VERSION == 3 else {}), **({"v4": V4} if VERSION >= 4 else {}),
              **({"v5": V5} if VERSION >= 5 else {}), **({"negative_v7": NEGATIVE_V7} if VERSION >= 7 else {})}
    if v2:
        from .meadow_expand import NEGATIVE

        embeddings = encode(pipe, LANDSCAPE, NEGATIVE + ", visible sun, sun disc, lens flare" + NEGATIVE_V2
                            + (NEGATIVE_V7 if VERSION >= 7 else ""))
    else:
        embeddings = encode(pipe, LANDSCAPE)

    # 1. Paint the pasture behind the animals once.
    animals = animal_mask(front_depth)
    hooves = np.zeros_like(animals)
    if VERSION >= 4:
        animals, hooves = grow_by_colour(cv2.resize(front_rgb, GRID, interpolation=cv2.INTER_AREA), animals,
                                         V4["colour_band"], V4["colour_pad"])
        record["colour_grown_px"] = int(hooves.sum())
    edit = cv2.resize(animals.astype("u1"), sdxl.SIZE, interpolation=cv2.INTER_NEAREST) > 0
    if VERSION >= 3:
        init = sideways_fill(front_rgb, edit) if V3["clean_init"] == "sideways" else None
        if init is not None:
            Image.fromarray(init).save(out / "clean-init.png")
        clean, info = inpaint_best(pipe, embeddings, front_rgb, edit, seed + 700, candidates=V3["clean_candidates"],
                                   bright_weight=V2["bright_weight"], structure_weight=V3["structure_weight"],
                                   init=init, strength=V3["clean_strength"] if init is not None else 1.0)
    elif v2:
        clean, info = inpaint_best(pipe, embeddings, front_rgb, edit, seed + 700,
                                   candidates=V2["clean_candidates"], bright_weight=V2["bright_weight"])
    else:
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
    # Pixels the colour test added stand at ground depth but are animal (hooves): keep the anchor's.
    cows = animals & ((front_depth < 0.95 * seated) | hooves)
    if VERSION >= 9:
        # Lower legs and hooves stand at ground depth inside the mask; replacing them with painted
        # pasture cut the feet off the body (a detached piece at the Original and Rear cameras).
        cows |= animals & ~grass_like(cv2.resize(front_rgb, GRID, interpolation=cv2.INTER_AREA))
    if VERSION >= 10:
        # The outermost px of each animal mix its coat with what is behind it and sit at blended
        # depth; seen from the side they stretch into a hairy fringe. Treated as ground, they are
        # replaced by the painted pasture behind the animals.
        core = cv2.erode(cows.astype("u1"), np.ones((2 * V10["fringe_px"] + 1,) * 2, "u1")) > 0
        record["fringe_px"] = int((cows & ~core).sum())
        cows &= core
    ground = animals & ~cows
    # Around the mask the clean image equals the anchor: overlap there instead of leaving a seam gap.
    rim = ring(animals, OVERLAP)
    guard = [(front, np.where(ground | rim, np.nan, front_depth).astype("f4"))]
    behind, _, info = lift(surface, front, clean, raw, known, animals | rim, fit_on, SOURCE, guard)
    layers = [behind]
    record["behind_animals"] = {**info, "animal_px": int(cows.sum()), "ground_px": int(ground.sum())}

    # 2. One panorama of the clean landscape.
    warped, seen = meadow_panorama.anchor_to_cylinder(clean, native)
    if VERSION == 5:
        warped, seen = meadow_panorama.fill_slivers(warped, seen)
    if v2:
        reference = sky_reference(clean, depth_model)
        pano, calls = meadow_panorama.outpaint(
            pipe, embeddings, warped, seen, seed + 500, band=V2["band"], vband=V2["vband"],
            candidates=V2["pano_candidates"],
            harmonize=V2["harmonize"] + ((V11["harmonize_inside"],) if VERSION == 11 else ()),
            score_fn=sky_penalty(depth_model, reference, V2["sky_weight"],
                                 haze_weight=V4["haze_weight"] if VERSION >= 4 else 0.0))
        record["sky_reference_L"] = list(reference)
    else:
        pano, calls = meadow_panorama.outpaint(pipe, embeddings, warped, seen, seed + 500, vband=VBAND)
    if VERSION >= 6:
        # SDXL has filled the corner slivers together with the sides; replace that fill with the
        # mirrored anchor, Poisson-joined to the SDXL fill around it (no hard edge at the join).
        from .inpaint import poisson

        mirrored, _ = meadow_panorama.fill_slivers(warped, seen)
        sliver = ~seen & seen.any(axis=0)[None, :]
        pano = poisson(mirrored, pano, sliver)
        record["sliver_px"] = int(sliver.sum())
    pad = V5["pad"] if VERSION >= 5 else 0
    if pad:
        # Same cylinder, taller: rows keep their pitch, so the centre stays on the anchor's horizon.
        tall = np.zeros((pano.shape[0] + 2 * pad,) + pano.shape[1:], pano.dtype)
        tall[pad:pad + pano.shape[0]] = pano
        known = np.zeros(tall.shape[:2], bool)
        known[pad:pad + pano.shape[0]] = True
        if VERSION >= 13:
            # The near ground below the anchor is mirrored from the rows above it, not generated.
            h0 = pano.shape[0]
            rows = np.arange(pad + h0, tall.shape[0])
            tall[rows] = tall[np.maximum(2 * (pad + h0 - 1) - rows, pad)]
            known[rows] = True
        tall_embeddings = embeddings
        if VERSION == 12:
            from .meadow_expand import NEGATIVE

            tall_embeddings = encode(pipe, NEAR_GROUND, NEGATIVE + ", visible sun, sun disc, lens flare"
                                     + NEGATIVE_V2 + NEGATIVE_V7 + NEGATIVE_V12)
            record["near_ground_prompt"] = NEAR_GROUND
        tall, calls_v = meadow_panorama.outpaint(
            pipe, tall_embeddings, tall, known, seed + 600, band=V5["band"],
            vband=V11["vband"] if VERSION == 11 else V5["vband"],
            candidates=V5["candidates"], score_fn=sky_penalty(depth_model, reference, V2["sky_weight"]))
        calls += [{**c, "vertical": True} for c in calls_v]
        pano = tall
        warped = np.pad(warped, ((pad, pad), (0, 0), (0, 0)))
        seen = np.pad(seen, ((pad, pad), (0, 0)))
    Image.fromarray(pano).save(out / "panorama.png")
    record["panorama"] = {"calls": calls, "shape": list(pano.shape), "vband": V2["vband"] if v2 else VBAND, "pad": pad,
                          "sha256": checksum(out / "panorama.png")}

    # Anchor pixels the panorama redrew (its join bands): the world shows the panorama there.
    redrawn_cyl = seen & np.any(pano != warped, axis=-1)
    u, v, inside = meadow_panorama.ray_to_cylinder(front.rays(), native, float(native.intrinsic[0, 0]),
                                                   pano.shape[:2])
    ui = np.clip(np.rint(u).astype(int), 0, pano.shape[1] - 1)
    vi = np.clip(np.rint(v).astype(int), 0, pano.shape[0] - 1)
    redrawn = inside & redrawn_cyl[vi, ui] & ~animals
    redrawn = cv2.dilate(redrawn.astype("u1"), np.ones((3, 3), "u1")).astype(bool) & ~animals
    if v2:
        # Left/right border pixels of the anchor carry unreliable edge depth; the panorama has them.
        border = np.zeros_like(redrawn)
        border[:, :V2["border_px"]] = border[:, -V2["border_px"]:] = True
        redrawn |= border & ~animals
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
    for k, yaw in enumerate(((0.0,) if pad else ()) + YAWS):
        cam = camera_at(0.0, 0.0, yaw, size=GRID)
        if pad:
            cam = taller(cam, 2 * pad * GRID[1] // sdxl.SIZE[1])
        size = (cam.width, cam.height)
        plate, covered = meadow_panorama.plate(pano, native, cam.resized(sdxl.SIZE[0], cam.height * sdxl.SIZE[1] // GRID[1]))
        Image.fromarray(plate).save(out / f"crop{yaw:+.0f}.png")
        obs = screen(renderer, background, cam)
        cover = cv2.resize(covered.astype("f4"), size, interpolation=cv2.INTER_AREA) > 0.99
        raw = cv2.resize(depth_model.estimate(plate)[0], size, interpolation=cv2.INTER_AREA)
        # Near what replaced the anchor, not fully opaque counts as missing: a half-covered border
        # pixel would otherwise stay a crack. Duplicates on the anchor's surface fail `protect`.
        region = (~obs.supported | ((obs.alpha < 0.99) & seen_from_front(cam, front, zone))) & cover
        layer, _, info = lift(surface, cam, plate, raw, obs.depth, region, obs.supported & cover, SOURCE + 1 + k, history)
        background = background.append(layer)
        layers.append(layer)
        record["crops"].append({"yaw": yaw, "missing_px": int(region.sum()), **info})
        print("shared background", f"{yaw:+.0f}", int(region.sum()), len(layer), flush=True)

    if VERSION >= 8:
        dome, dome_mask = sky_dome(pano, depth_model, V8["margin_px"])
        Image.fromarray(dome).save(out / "sky-dome.png")
        record["dome"] = {**V8, "pano_px": int(dome_mask.sum()), "crops": []}
        for yaw in V8["yaws"]:
            cam = taller(camera_at(0.0, 0.0, yaw, size=GRID), 2 * pad * GRID[1] // sdxl.SIZE[1])
            cam = cam.resized(int(cam.width * V8["scale"]), int(cam.height * V8["scale"]))
            view = cam.resized(sdxl.SIZE[0], cam.height * sdxl.SIZE[0] // cam.width)
            plate, covered = meadow_panorama.plate(dome, native, view)
            inside, _ = meadow_panorama.plate(dome_mask.astype("u1") * 255, native, view)
            size = (cam.width, cam.height)
            region = (cv2.resize(inside, size, interpolation=cv2.INTER_AREA) > 127) & (
                cv2.resize(covered.astype("f4"), size, interpolation=cv2.INTER_AREA) > 0.99)
            small = cv2.resize(plate, size, interpolation=cv2.INTER_AREA)
            layer = surface(cam, small, np.full(size[::-1], V8["depth_m"], "f4"), region, DOME_SOURCE)
            layers.append(layer)
            record["dome"]["crops"].append({"yaw": yaw, "region_px": int(region.sum()), "splats": len(layer)})
            print("sky dome", f"{yaw:+.0f}", int(region.sum()), len(layer), flush=True)

    if VERSION == 3:  # bridges extrude the silhouette into fins at oblique views; not kept after v3
        small = cv2.resize(front_rgb, GRID, interpolation=cv2.INTER_AREA)
        bridges, pixels = bridge(front, small, front_depth, cows, **{k: v for k, v in BRIDGE.items()})
        record["bridge"] = {**BRIDGE, "pixels": pixels, "splats": 0 if bridges is None else len(bridges)}
        if bridges is not None:
            layers.append(bridges)
    for layer in layers:
        cloud = cloud.append(layer)
    record["added"] = int(sum(len(layer) for layer in layers))
    write_record(out / "background.json", json.loads(json.dumps(record, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))
    return cloud, record, target

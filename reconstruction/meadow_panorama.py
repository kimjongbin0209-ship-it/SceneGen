"""One shared landscape for every expansion station: a cylindrical panorama around the anchor.

Independent per-station fills give each view its own hills, so neighbouring captures disagree
where they meet. Here the anchor image is warped onto a cylinder centred on the Front camera,
the cylinder is outpainted to +-80 degrees of yaw with SDXL Base (one call per side, each
conditioned on everything generated before it), and each station samples its plate from this
single panorama by ray direction (distant landscape, so the small station translation is
ignored). The panorama only supplies colour to SDXL's init; depth still comes from DA2.
"""

import numpy as np

HALF_YAW = np.radians(80.0)


def cylinder_shape(focal, height):
    return height, int(np.ceil(2 * focal * HALF_YAW)) | 1


def ray_to_cylinder(directions, anchor, focal, shape):
    """Panorama pixel (u, v) for world ray directions, in the anchor camera's frame."""
    h, w = shape
    d = directions @ anchor.world_to_camera[:, :3].T
    horizontal = np.hypot(d[..., 0], d[..., 2])
    theta = np.arctan2(d[..., 0], d[..., 2])
    u = focal * theta + (w - 1) / 2
    v = focal * d[..., 1] / np.maximum(horizontal, 1e-6) + (h - 1) / 2
    return u.astype("f4"), v.astype("f4"), np.abs(theta) <= HALF_YAW


def anchor_to_cylinder(rgb, anchor):
    """Warp the anchor image onto the cylinder; returns the panorama and its known mask."""
    import cv2

    focal = float(anchor.intrinsic[0, 0])
    h, w = cylinder_shape(focal, anchor.height)
    v, u = np.mgrid[:h, :w].astype("f4")
    theta = (u - (w - 1) / 2) / focal
    y = (v - (h - 1) / 2) / focal
    camera = np.stack((np.sin(theta), y, np.cos(theta)), axis=-1)
    pix = camera @ anchor.intrinsic.T
    x_img, y_img = pix[..., 0] / pix[..., 2], pix[..., 1] / pix[..., 2]
    known = (np.cos(theta) > 0) & (x_img >= 0) & (x_img <= anchor.width - 1) & (y_img >= 0) & (
        y_img <= anchor.height - 1)
    pano = cv2.remap(rgb, x_img.astype("f4"), y_img.astype("f4"), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)
    # Keep one pixel away from the warped border so no black edge leaks into the panorama.
    known = cv2.erode(known.astype("u1"), np.ones((3, 3), "u1")) > 0
    pano[~known] = 0
    return pano, known


def fill_slivers(pano, known):
    """Fill the top/bottom corner gaps of the warped anchor by mirroring the anchor at its edge.

    On the cylinder the anchor's top and bottom edges bow, leaving sliver gaps above and below its
    corners (up to ~100 px at 80 degrees field of view). SDXL paints such slivers with little room
    and diffusion smears them; where the anchor's dark hill meets its top edge both read as a
    dark smudge in the sky. Mirroring continues the texture (forest, sky, grass) without a step."""
    pano, filled = pano.copy(), known.copy()
    h = known.shape[0]
    for x in np.nonzero(known.any(axis=0))[0]:
        rows = np.nonzero(known[:, x])[0]
        top, bottom = rows[0], rows[-1]
        if top > 0:
            r = np.arange(top)
            pano[r, x] = pano[np.minimum(2 * top - r, bottom), x]
        if bottom < h - 1:
            r = np.arange(bottom + 1, h)
            pano[r, x] = pano[np.maximum(2 * bottom - r, top), x]
        filled[:, x] = True
    return pano, filled


def join_score(rgb, generated):
    """Visible-seam score of a composite: low-pass gradient on the join over 12 px away."""
    from .meadow_dust import seam_step

    labels = generated.astype(np.int64)
    score, _ = seam_step(rgb, labels, np.ones(generated.shape, "f4"), min_region=50)
    return score["ratio"] if score else float("inf")


def join_band(have, hole, width):
    """Pixels within `width` px horizontally of the anchor's left/right join (both sides)."""
    import cv2

    k = np.ones((1, 2 * width + 1), "u1")
    return (cv2.dilate(hole.astype("u1"), k) > 0) & (cv2.dilate(have.astype("u1"), k) > 0)


def outpaint(pipe, embeddings, pano, known, seed, strength=1.0, band=96, candidates=4, vband=0,
             score_fn=None, harmonize=None):
    """Fill the cylinder left and right of the anchor with SDXL inpainting.

    The edit is widened by `band` px into the anchor so SDXL redraws the join itself; the result
    is Poisson-blended onto the untouched anchor, and among `candidates` seeds the one with the
    least visible join is kept (inference-time search, as in CreativeGen's seam search).
    With `vband` the top/bottom gaps of the cylinder warp also widen, by that many px vertically
    (a full `band` there redraws the anchor's own sky and ground).
    `score_fn(joined, edit, have)` adds a penalty to a candidate's join score (lower is better).
    `harmonize=(width, strength[, inside])` repaints +-width px around the join once more at low
    strength (only `inside` px of it on the known side), so a narrow `band` can hide the join
    without redrawing much of the anchor.
    """
    import cv2
    import torch
    from PIL import Image

    from .inpaint import poisson
    from .town_memory import guide_image

    h, w = known.shape
    window = 1536
    pano, known = pano.copy(), known.copy()
    calls = []
    for k, start in enumerate((0, w - window)):
        sl = slice(start, start + window)
        part, have = pano[:, sl].copy(), known[:, sl].copy()
        hole = ~have
        if not hole.any():
            continue
        # Widen only sideways: the small top/bottom gaps of the cylinder warp must not release
        # the anchor's own sky and ground.
        edit = cv2.dilate(hole.astype("u1"), np.ones((1, 2 * band + 1), "u1")) > 0
        if vband:
            edit |= cv2.dilate(hole.astype("u1"), np.ones((2 * vband + 1, 1), "u1")) > 0

        class View:
            rgb, supported = part, have

        init = guide_image(View, hole)
        best = None
        for c in range(candidates):
            s = seed + 100 * k + c
            with torch.inference_mode():
                out = pipe(**embeddings, image=Image.fromarray(init), mask_image=Image.fromarray(edit.astype("u1") * 255),
                           strength=strength, width=window, height=h, original_size=(h, window),
                           target_size=(h, window), num_inference_steps=32, guidance_scale=5.0,
                           generator=torch.Generator(device="cpu").manual_seed(s)).images[0]
            joined = poisson(np.asarray(out), part, edit)
            score = join_score(joined, edit)
            row = {"window": [start, start + window], "seed": s, "join_ratio": score}
            if score_fn is not None:
                penalty = score_fn(joined, edit, have)
                row["penalty"], score = penalty, score + penalty
            calls.append(row)
            if best is None or score < best[0]:
                best = (score, joined, s)
        result = np.rint(best[1]).clip(0, 255).astype("u1")
        if harmonize:
            width, low = harmonize[:2]
            soft = join_band(have, hole, width)
            if len(harmonize) > 2:
                # Reach only `harmonize[2]` px into what was already there (the anchor).
                soft &= ~have | join_band(have, hole, harmonize[2])
            with torch.inference_mode():
                out = pipe(**embeddings, image=Image.fromarray(result), mask_image=Image.fromarray(soft.astype("u1") * 255),
                           strength=low, width=window, height=h, original_size=(h, window),
                           target_size=(h, window), num_inference_steps=32, guidance_scale=5.0,
                           generator=torch.Generator(device="cpu").manual_seed(best[2] + 50)).images[0]
            result = np.rint(poisson(np.asarray(out), result, soft)).clip(0, 255).astype("u1")
            calls.append({"window": [start, start + window], "harmonize": [width, low],
                          "join_ratio": join_score(result, edit | soft)})
        pano[:, sl], known[:, sl] = result, True
        calls.append({"window": [start, start + window], "selected_seed": best[2], "edited_px": int(edit.sum())})
    return pano, calls


def plate(pano, anchor, camera):
    """Sample a station's plate from the panorama; also returns where the panorama covers it."""
    import cv2

    focal = float(anchor.intrinsic[0, 0])
    u, v, inside = ray_to_cylinder(camera.rays(), anchor, focal, pano.shape[:2])
    out = cv2.remap(pano, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = inside & (v >= 0) & (v <= pano.shape[0] - 1)
    return out, valid

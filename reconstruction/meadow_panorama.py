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


def outpaint(pipe, embeddings, pano, known, seed, strength=1.0):
    """Fill the cylinder left and right of the anchor with two SDXL inpainting calls."""
    import torch
    from PIL import Image

    from .town_memory import guide_image

    h, w = known.shape
    window = 1536
    pano, known = pano.copy(), known.copy()
    calls = []
    for k, start in enumerate((0, w - window)):
        sl = slice(start, start + window)
        part, have = pano[:, sl], known[:, sl]
        edit = ~have
        if not edit.any():
            continue

        class View:
            rgb, supported = part, have

        init = guide_image(View, edit)
        with torch.inference_mode():
            out = pipe(**embeddings, image=Image.fromarray(init), mask_image=Image.fromarray(edit.astype("u1") * 255),
                       strength=strength, width=window, height=h, original_size=(h, window),
                       target_size=(h, window), num_inference_steps=32, guidance_scale=5.0,
                       generator=torch.Generator(device="cpu").manual_seed(seed + k)).images[0]
        out = np.asarray(out)
        part = np.where(edit[..., None], out, part)
        pano[:, sl], known[:, sl] = part, True
        calls.append({"window": [start, start + window], "seed": seed + k, "edited_px": int(edit.sum())})
    return pano, calls


def plate(pano, anchor, camera):
    """Sample a station's plate from the panorama; also returns where the panorama covers it."""
    import cv2

    focal = float(anchor.intrinsic[0, 0])
    u, v, inside = ray_to_cylinder(camera.rays(), anchor, focal, pano.shape[:2])
    out = cv2.remap(pano, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = inside & (v >= 0) & (v <= pano.shape[0] - 1)
    return out, valid

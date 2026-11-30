"""Trace the fixed pre-sync seam samples in saved Indigo Lane renders."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from complete_multiview import observe
from repaint_scene_layers import side_strips, strip_pairs
from reconstruction.cuda import Renderer
from reconstruction.harbor_pose_sampling import checksum
from reconstruction.town_geometry import camera_at
from village_refine import layers, outline


def audit_view(renderer, before, after, pose, size):
    primary, _ = before
    anchor = primary.take(primary.sources == 1)
    empty = anchor.take(slice(0, 0))
    camera = camera_at(*pose, size=size)
    v0, _ = observe(renderer, *before, camera)
    v1, _ = observe(renderer, *after, camera)
    anchor_view, _ = observe(renderer, anchor, empty, camera)
    primary_view, _ = observe(renderer, primary, empty, camera)
    strips = side_strips(outline(anchor_view)[0], outline(primary_view)[0], 20)
    a, b = strip_pairs(v0, strips)
    valid = v1.supported.ravel()[a] & v1.supported.ravel()[b]
    a, b = a[valid], b[valid]
    values = []
    for view in (v0, v1):
        rgb = view.rgb.reshape(-1, 3).astype("f4")
        values.append(abs(rgb[a] - rgb[b]).mean(axis=1))
    return (v0.rgb, v1.rgb), a, b, values


def mark(image, origin, size, scale, pair):
    first, second = pair
    draw = ImageDraw.Draw(image)
    for (x, y), color in zip((first, second), ("#FFC34A", "#E26CF8"), strict=True):
        x1 = round(origin[0] + x * scale[0])
        y1 = round(origin[1] + y * scale[1])
        if origin[0] <= x1 < origin[0]+size[0] and origin[1] <= y1 < origin[1]+size[1]:
            draw.ellipse((x1-8,y1-8,x1+8,y1+8), outline="white", width=3)
            draw.ellipse((x1-6,y1-6,x1+6,y1+6), fill=color, outline="#111827", width=2)


def draw_diagnostic(output, right, post, frame):
    """Label a matched camera frame and the fixed pair on its wall and post."""
    x1, y = post["example_first_xy"]
    x2, _ = post["example_second_xy"]
    # Both frames use the same crop, the same marker coordinates, and the same scale.
    crop = (x1-41, y-37, x2+41, y+33)
    width, height = crop[2]-crop[0], crop[3]-crop[1]
    canvas = Image.new("RGB", (1500, 848), "#171D27")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=34)
    body = ImageFont.load_default(size=24)
    strong = ImageFont.load_default(size=26)
    draw.text((26, 18), f"Indigo Lane   /   Matched right turn   /   Frame {frame}", fill="white", font=title)
    for rgb, x, label, score in zip(right, (24, 762), ("Independent views", "Synchronized panorama"),
                                     (post["example_before_rgb_difference"],post["example_after_rgb_difference"]),
                                     strict=True):
        source = Image.fromarray(rgb)
        draw.text((x, 64), label, fill="#EDF2F8", font=strong)
        canvas.paste(source.resize((714, 402), Image.Resampling.LANCZOS), (x, 103))
        sx, sy = 714/960, 402/540
        draw.rectangle((x+round(crop[0]*sx),103+round(crop[1]*sy),x+round(crop[2]*sx),103+round(crop[3]*sy)),
                       outline="#FFE085",width=3)
        zoom_h = round(321*height/width)
        zoom_origin = (x+192, 523)
        left, top = zoom_origin
        patch = source.crop(crop).resize((321, zoom_h), Image.Resampling.NEAREST)
        canvas.paste(patch, zoom_origin)
        draw.rectangle((left-1,top-1,left+321,top+zoom_h), outline="#9DABBE",width=2)
        mark(canvas, zoom_origin, (321, zoom_h), (321/width,zoom_h/height),
             ((x1-crop[0], y-crop[1]), (x2-crop[0], y-crop[1])))
        draw.text((x+45, 788), f"Same pair at x = {x1}, {x2}   /   RGB difference {score:.1f}",
                  fill="#E8EEF9", font=body)
    canvas.save(output / "indigo-lane-join-diagnostic.jpg", quality=95, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "before", "after", "record", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.input.read_text())
    reference = json.loads(args.record.read_text())
    if (checksum(args.before), checksum(args.after)) != (reference["baseline_sha256"], reference["world_sha256"]):
        raise ValueError("Both scene hashes must match the original study.")
    args.output.mkdir(parents=True, exist_ok=True)
    size = tuple(spec["build"]["frame_px"])
    renderer = Renderer(160)
    torch.set_num_threads(4)
    before, after = layers(args.before), layers(args.after)
    rows = []
    post_sample = None
    samples = {}
    exact = {view["id"]: view for view in reference["seam_samples"]}
    for stop in spec["build"]["route"]:
        name = stop.get("id")
        if name not in exact:
            continue
        images, a, b, (old, new) = audit_view(renderer, before, after, stop["pose"], size)
        expected = exact[name]
        if len(a) != expected["pairs"] or not np.allclose([old.mean(), new.mean()],
                                                          [expected["before"], expected["after"]], atol=1e-5):
            raise ValueError(f"Sample recovery disagrees with the original {name} score.")
        samples[name + "_a"] = a
        samples[name + "_b"] = b
        samples[name + "_before"] = old
        samples[name + "_after"] = new
        if name == "right":
            y, xa = np.divmod(a, size[0])
            xb = b % size[0]
            midpoint = (xa + xb) // 2
            # The wall/post region is the old inner seam on the right-hand facade.
            # Image coordinates use the upper-left pixel as the origin.
            region = (midpoint >= 720) & (midpoint < 780) & (y >= 252) & (y < 360)
            group = np.flatnonzero(region)
            index = group[(new[group]-old[group]).argmax()]
            post_sample = {
                "view": "right", "midpoint_x_range": [720, 780], "y_range": [252, 360],
                "upper_bounds": "exclusive", "samples": len(group),
                "before_mean": float(old[group].mean()), "after_mean": float(new[group].mean()),
                "sum_change": float((new[group]-old[group]).sum()),
                "example_first_xy": [int(xa[index]),int(y[index])],
                "example_second_xy": [int(xb[index]),int(y[index])],
                "example_before_rgb_difference": float(old[index]),
                "example_after_rgb_difference": float(new[index]),
                "example_before_rgb": [rgb.tolist() for rgb in images[0][y[index],[xa[index],xb[index]]]],
                "example_after_rgb": [rgb.tolist() for rgb in images[1][y[index],[xa[index],xb[index]]]],
            }
            right_images = images
            right_frame = min(range(len(reference["route"])),
                              key=lambda i: abs(reference["route"][i][0]-stop["time"]))
        for label, rgb in zip(("before", "after"), images, strict=True):
            Image.fromarray(rgb).save(args.output / f"{name}-{label}.png")
        rows.append({"id": name, "pairs": len(a), "before": float(old.mean()),
                     "after": float(new.mean()), "sum_change": float((new-old).sum())})
    count = sum(row["pairs"] for row in rows)
    for row in rows:
        row["weighted_change"] = row["sum_change"] / count
    np.savez_compressed(args.output/"samples.npz", **samples)
    report = {"scene": reference["scene"], "before_sha256": reference["baseline_sha256"],
              "after_sha256": reference["world_sha256"], "size_px": list(size), "views": rows,
              "pooled": {key: sum(row["pairs"]*row[key] for row in rows)/count
                         for key in ("before","after")}, "sample_count": count}
    if post_sample is None:
        raise ValueError("The original report must have a right-turn measurement.")
    post_sample["weighted_change"] = post_sample["sum_change"] / count
    post_sample["remaining_weighted_change"] = (sum(row["sum_change"] for row in rows)
                                               - post_sample["sum_change"]) / count
    post_sample["frame_zero_indexed"] = right_frame
    post_sample["time_seconds"] = reference["route"][right_frame][0]
    report["right_wall_post"] = post_sample
    draw_diagnostic(args.output, right_images, post_sample, right_frame)
    (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Which expansion stations the meadow's visible seams come from, and whether parallax explains them.

1. Seam attribution. On the same walk frames as `meadow_dust --seam-every`, every scored boundary
   pixel is attributed to the two sources it separates. Stations that only rotate about the
   panorama centre (Pan*) are compared with stations that also translate.
2. Plate alignment (runs with `--panorama`). For each station the world that existed before it is
   rendered at the station camera and compared, by optical flow, with the panorama plate the
   station was given. `--panorama` samples the plate by ray direction and so ignores the
   station's translation; the flow this predicts is the projection of each observed 3D point
   through a camera at the panorama centre with the station's rotation. If the measured flow
   follows that prediction rather than zero, the plate is misaligned by parallax.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .meadow_dust import FRAME, id_colours, seam_pixels, source_map

STATION0 = 20


def category(source, pan):
    if source == 0:
        return "anchor"
    if source < STATION0:
        return "keyframes"
    if source < 40:
        return "station-pan" if source - STATION0 < pan else "station-moved"
    if source < 80:
        return "shared"  # --shared-background layers
    if source < 200:
        return "gaps"
    return "background"


def attribute(world, trip, frames, keep_rgb=False):
    from .harbor_kcloud_placement import screen
    from .meadow_expand_gaps import BackgroundRenderer
    from .town_geometry import camera_at

    renderer = BackgroundRenderer(160)
    tagged = type(world)(world.means, world.normals, world.covars, id_colours(world.sources),
                         world.opacity, world.sources)
    rows = []
    for i in frames:
        cam = camera_at(*trip[i][1:], size=FRAME)
        real = screen(renderer, world, cam)
        rgba, alpha, _ = renderer.rasterize(tagged, cam)
        ids = np.clip(rgba[..., :3] / np.maximum(alpha[..., None], 1e-6), 0, 1)
        labels = source_map(np.rint(ids * 255).astype("u1"), world.sources)
        labels[alpha < 0.8] = -1
        score, strong, pixels = seam_pixels(real.rgb, labels, real.depth)
        if pixels is None:
            continue
        if keep_rgb:
            pixels["rgb"] = real.rgb
        rows.append((i, pixels))
    return rows


# Overlay colour of a visible seam by the stages it separates.
GROUP_COLOURS = {"anchor | keyframes": (255, 40, 40), "station": (60, 140, 255),
                 "background/gaps": (255, 220, 0), "shared": (200, 80, 220), "other": (255, 255, 255)}


def group(lo, hi, pan):
    cats = {category(lo, pan), category(hi, pan)}
    if cats == {"anchor", "keyframes"}:
        return "anchor | keyframes"
    if any(c.startswith("station") for c in cats):
        return "station"
    if cats & {"background", "gaps"}:
        return "background/gaps"
    if "shared" in cats:
        return "shared"
    return "other"


def overlay(rows, views, out):
    """Each frame: render | render with visible seams coloured by the stages they separate."""
    import cv2
    from PIL import Image

    pan = sum(name.startswith("Pan") for name, _ in views)
    for i, p in rows:
        rgb = p["rgb"]
        marked = (rgb.astype("f4") * 0.55).astype("u1")
        for name, colour in GROUP_COLOURS.items():
            sel = np.array([p["strong"][j] and p["lo"][j] != p["hi"][j] and group(p["lo"][j], p["hi"][j], pan) == name
                            for j in range(len(p["y"]))], bool)
            mask = np.zeros(rgb.shape[:2], "u1")
            mask[p["y"][sel], p["x"][sel]] = 1
            mask = cv2.dilate(mask, np.ones((3, 3), "u1")).astype(bool)
            marked[mask] = colour
        Image.fromarray(np.hstack((rgb, marked))).save(out / f"seams-{i:03d}.jpg", quality=90)


def summarise(rows, views):
    pan = sum(name.startswith("Pan") for name, _ in views)
    pairs, stations = {}, {}
    for _, p in rows:
        for lo, hi, hit in zip(p["lo"], p["hi"], p["strong"]):
            if lo == hi:
                continue
            key = " | ".join(sorted((category(lo, pan), category(hi, pan))))
            b, s = pairs.get(key, (0, 0))
            pairs[key] = (b + 1, s + int(hit))
            for src in {lo, hi}:
                if STATION0 <= src < STATION0 + len(views):
                    b, s = stations.get(int(src), (0, 0))
                    stations[int(src)] = (b + 1, s + int(hit))
    frames = len(rows)
    pair_rows = sorted(({"pair": k, "boundary_per_frame": b / frames, "strong_per_frame": s / frames,
                         "strong_rate": s / b} for k, (b, s) in pairs.items()), key=lambda r: -r["strong_per_frame"])
    station_rows = []
    for k, (name, pose) in enumerate(views):
        b, s = stations.get(STATION0 + k, (0, 0))
        station_rows.append({"station": name, "pose_x_z_yaw": list(pose), "kind": "pan" if k < pan else "moved",
                             "translation_m": float(np.hypot(pose[0], pose[1])), "lateral_m": abs(pose[1]),
                             "boundary_per_frame": b / frames, "strong_per_frame": s / frames,
                             "strong_rate": s / b if b else None})
    groups = {}
    for kind in ("pan", "moved"):
        sel = [r for r in station_rows if r["kind"] == kind]
        b = sum(r["boundary_per_frame"] for r in sel)
        s = sum(r["strong_per_frame"] for r in sel)
        groups[kind] = {"stations": len(sel), "boundary_per_frame": b, "strong_per_frame": s,
                        "strong_rate": s / b if b else None}
    total = sum(int(p["strong"].sum()) for _, p in rows) / frames
    return {"frames": [i for i, _ in rows], "mean_strong_pixels": total, "groups": groups,
            "pairs": pair_rows, "stations": station_rows}


def plate_alignment(world, views, pano_path, far=25.0):
    import cv2
    from PIL import Image

    from . import meadow_panorama
    from . import meadow_sdxl as sdxl
    from .cuda import Renderer
    from .harbor_kcloud_placement import optical_center, screen
    from .meadow_world import GRID
    from .town_geometry import camera_at

    pano = np.asarray(Image.open(pano_path).convert("RGB"))
    anchor = camera_at(0.0, 0.0, 0.0, size=sdxl.SIZE)
    anchor_grid = camera_at(0.0, 0.0, 0.0, size=GRID)
    renderer = Renderer(160)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out = []
    for k, (name, pose) in enumerate(views):
        cam = camera_at(*pose, size=GRID).resized(*sdxl.SIZE)
        rot = camera_at(0.0, 0.0, pose[2], size=GRID).resized(*sdxl.SIZE)
        before = world.take((world.sources < STATION0 + k) | ((world.sources >= 40) & (world.sources < 80)))
        obs = screen(renderer, before, cam)
        plate, covered = meadow_panorama.plate(pano, anchor, cam)
        z = np.nan_to_num(obs.depth)
        xyz = (optical_center(cam) + z[..., None] * cam.rays()).reshape(-1, 3)
        h, w = z.shape
        uv, depth_rot = rot.project(xyz)
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).reshape(-1, 2)
        predicted = (uv - grid).reshape(h, w, 2)
        # Only where the panorama holds the anchor itself, i.e. real content rather than outpainting.
        a_uv, a_z = anchor_grid.project(xyz)
        in_anchor = ((a_z > 0) & (a_uv[:, 0] >= 0) & (a_uv[:, 0] < GRID[0]) & (a_uv[:, 1] >= 0)
                     & (a_uv[:, 1] < GRID[1])).reshape(h, w)
        gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (obs.rgb, plate)]
        flow = dis.calc(gray[0], gray[1], None)
        row = {"station": name, "pose_x_z_yaw": list(pose)}
        for band, sel in (("far", z > far), ("mid", (z > 10) & (z <= far))):
            r = obs.supported & covered & in_anchor & sel & np.isfinite(predicted).all(-1)
            if r.sum() < 500:
                row[band] = None
                continue
            m, p = flow[r], predicted[r]
            row[band] = {
                "pixels": int(r.sum()),
                "predicted_dx_median": float(np.median(p[:, 0])),
                "measured_dx_median": float(np.median(m[:, 0])),
                "predicted_shift_median_px": float(np.median(np.hypot(*p.T))),
                "residual_vs_zero_px": float(np.median(np.hypot(*m.T))),
                "residual_vs_parallax_px": float(np.median(np.hypot(*(m - p).T))),
            }
        out.append(row)
        print(name, json.dumps({b: row[b] and {k2: round(v, 1) for k2, v in row[b].items()} for b in ("far", "mid")}))
    return out


def main():
    from .meadow_expand import stations
    from .town import load_world

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="pipeline output dir (has expanded/)")
    parser.add_argument("--every", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay", type=int, nargs="*", help="only draw seam overlays for these walk frames")
    args = parser.parse_args()
    explore = args.run / "expanded" / "explore"
    world, _ = load_world(explore / "world.npz")
    trip = json.loads((explore / "world.json").read_text())["path_t_x_z_yaw"]
    views = stations()
    if args.overlay:
        args.output.mkdir(parents=True, exist_ok=True)
        overlay(attribute(world, trip, args.overlay, keep_rgb=True), views, args.output)
        return
    report = {"run": args.run.name, **summarise(attribute(world, trip, range(0, len(trip), args.every)), views)}
    print(args.run.name, "strong/frame", round(report["mean_strong_pixels"], 1), json.dumps(report["groups"]))
    pano = args.run / "expanded" / "references" / "panorama.png"
    if pano.exists():
        report["plate_alignment"] = plate_alignment(world, views, pano)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

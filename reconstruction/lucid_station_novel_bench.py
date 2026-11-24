"""Score station-local 3D at a separate physical Hypersim position with measured depth."""

import hashlib

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from . import lucid_da2 as da2
from . import lucid_station_world as station
from .gaussian_cpu import render
from .hypersim_visibility import view, view_camera, visibility


def evaluate(domain="Outdoor"):
    result = {}
    model = None
    suffix = "" if domain == "Outdoor" else "-" + domain.lower()
    cache = station.OUT / ("hypersim-pans" + suffix)
    cache.mkdir(exist_ok=True, parents=True)
    for split in ("validation", "test"):
        for _, scene, frame, folder in bench.rows(split):
            source, _, target_file, _ = bench.cameras(scene, frame)
            arms = {}
            priors = {"all": [], "unfitted": []}
            worlds = {k: station.lucid.empty() for k in priors}
            for j, yaw in enumerate((0, -8, 8)):
                with np.load(bench.FRAMES / scene / f"{frame:04}.npz") as f:
                    cam, rgb, _ = view(f, yaw, rgb_only=True)
                    _, rotation = view_camera(f, yaw, f["rgb"].shape[1])
                    wh = np.array(f["rgb"].shape[1::-1])
                    rays = cam.rays() @ cam.world_to_camera[:, :3].T @ rotation.T
                    native = rays @ f["K"].T
                    native = native[..., :2] / native[..., 2:]
                    inside = ((native >= 0) & (native <= wh - 1)).all(2)
                fingerprint = hashlib.sha256(rgb.tobytes()).hexdigest()
                dest = cache / f"{scene}-{frame:04}-{yaw:+d}.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        if fingerprint != f["rgb"].item():
                            raise ValueError("Inconsistent pan RGB")
                        raw = f["depth"]
                else:
                    if model is None:
                        model = da2.MetricDepth(domain, "cpu")
                    raw, _ = model.estimate(rgb)
                    np.savez_compressed(
                        dest, rgb=fingerprint, depth=raw, weights=model.hash
                    )
                raw = np.where(inside & (raw > 0.3) & (raw < 160), raw, np.nan)
                for name, prior_views in priors.items():
                    prior, color = station.pan_depth(cam, prior_views)
                    z = raw
                    if name == "all":
                        z, _ = station.fit_depth(
                            raw, prior, abs(rgb.astype(float) - color).mean(2) < 20
                        )
                    layer = station.surface(cam, rgb, z, ~np.isfinite(prior), j)
                    worlds[name] = worlds[name].append(layer)
                    prior_views.append(
                        (cam, rgb, np.where(np.isfinite(prior), prior, z))
                    )
                if yaw == 0:
                    arms["first"] = worlds["all"]
            arms.update(worlds)
            # First access to target RGB-D or source GT depth occurs after building all three arms.
            with np.load(target_file) as f:
                target, _, tz = view(f, 0)
            with np.load(bench.FRAMES / scene / f"{frame:04}.npz") as f:
                _, _, sz = view(f, 0)
                oracle = station.lucid.empty()
                observed = []
                for j, yaw in enumerate((0, -8, 8)):
                    c, color, gt = view(f, yaw)
                    previous, _ = station.pan_depth(c, observed)
                    oracle = oracle.append(
                        station.surface(c, color, gt, ~np.isfinite(previous), j)
                    )
                    observed.append(
                        (c, color, np.where(np.isfinite(previous), previous, gt))
                    )
                arms["source_gt_oracle"] = oracle
            _, edit, hidden = visibility(source, sz, target, tz)
            visible = (tz > 0.03) & np.isfinite(tz)
            rec = {}
            for k, scene3d in arms.items():
                rr = render(scene3d, target)
                valid = rr.supported & visible
                tol = np.maximum(0.12, 0.1 * tz)
                right = valid & (abs(rr.depth - tz) <= tol)
                near = valid & (rr.depth < tz - tol)
                rec[k] = {
                    n: {
                        "rays": int(m.sum()),
                        "correct": int((m & right).sum()),
                        "too_near": int((m & near).sum()),
                        "unsupported": int((m & ~rr.supported).sum()),
                    }
                    for n, m in (
                        ("all", visible),
                        ("disoccluded", hidden & visible),
                        ("outside_first_fov", edit & ~hidden & visible),
                    )
                }
            result[f"{split}/{scene}/{frame:04}"] = {
                "target_frame": target_file.stem,
                "baseline_m": float(
                    np.linalg.norm(source.pose.center_m - target.pose.center_m)
                ),
                "scores": rec,
            }
            print(
                scene,
                frame,
                rec["first"]["all"]["correct"],
                rec["all"]["all"]["correct"],
                flush=True,
            )
    write_report(station.OUT / ("hypersim-novel-view" + suffix + ".json"), result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("Indoor", "Outdoor"), default="Outdoor")
    evaluate(parser.parse_args().domain)

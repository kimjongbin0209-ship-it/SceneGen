"""Check depth alignment on previously unseen Hypersim surfaces, with labels used only to score."""

from collections import defaultdict

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from . import lucid_da2 as da2
from . import lucid_depth_check as checks
from . import lucid_station_world as station
from .hypersim_visibility import view, visibility
from .town_memory import Projection


def run():
    result = {}
    for split in ("validation", "test"):
        for _, scene, frame, folder in bench.rows(split):
            src, _, target_file, _ = bench.cameras(scene, frame)
            with np.load(bench.FRAMES / scene / f"{frame:04}.npz") as f:
                _, _, sz = view(f, 0)
            with np.load(target_file) as f:
                cam, _, truth = view(f, 0)
            with np.load(folder / "view-0.npz") as f:
                obs = Projection(
                    *(f[k] for k in ("rgb", "depth", "alpha", "supported"))
                )
                edit = f["edit"]
            with np.load(da2.BENCH / "Outdoor" / f"{scene}-{frame:04}.npz") as f:
                raw = f["completed"]
            known = obs.supported & ~edit
            previous, _, _ = station.lucid.align(raw, cam, obs, known, fallback=1.0)
            # Indoor benchmarks have no harbor horizon or prescribed eye height.
            # Estimate the initial scalar from the same visible rendered depth.
            both = known & np.isfinite(raw) & (raw > 0.1) & (obs.depth > 0.1)
            scale = np.median(obs.depth[both] / raw[both]) if both.any() else 1.0
            proposed, coef = station.fit_depth(
                raw * scale, np.where(known, obs.depth, np.nan), known
            )
            _, _, hidden = visibility(src, sz, cam, truth)
            roi = edit & hidden & np.isfinite(previous) & np.isfinite(proposed)
            key = split + "/" + scene
            stats = result.setdefault(
                key, {"totals": defaultdict(lambda: np.zeros(4)), "routes": []}
            )
            stats["routes"].append(
                {"source_frame": frame, "initial_scale": float(scale), **coef}
            )
            for name, z in (("scale_boundary", previous), ("selected", proposed)):
                stats["totals"][name] += checks.errors(z, truth, roi)
    for stats in result.values():
        stats["totals"] = {n: checks.summary(a) for n, a in stats["totals"].items()}
    write_report(station.OUT / "hypersim.json", result)
    print(
        {
            key: [
                (k, v["pixels"], round(v["mae_m"], 3)) for k, v in s["totals"].items()
            ]
            for key, s in result.items()
        }
    )


if __name__ == "__main__":
    run()

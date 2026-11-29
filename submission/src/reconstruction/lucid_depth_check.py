"""Depth diagnostics on the existing Hypersim splits, with GT isolated from alignment."""

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_fusion as bench
from .bundle import digest
from .hypersim_visibility import view, visibility
from .lucid_map import OUT
from .town_memory import Projection


def errors(pred, truth, mask):
    sel = mask & np.isfinite(pred) & (pred > 0.03) & np.isfinite(truth) & (truth > 0.03)
    err = abs(pred[sel] - truth[sel])
    rel = err / truth[sel]
    return np.array(
        [len(err), err.sum(dtype=float), rel.sum(dtype=float), (rel <= 0.1).sum()],
        float,
    )


def summary(x):
    n, err, rel, right = x
    return {
        "pixels": int(n),
        "mae_m": err / n if n else None,
        "abs_rel": rel / n if n else None,
        "within_10pct": right / n if n else None,
    }


def prepare():
    cache = OUT / "hypersim-rgb"
    cache.mkdir(exist_ok=True)
    for split in ("validation", "test"):
        for _, scene, frame, _ in bench.rows(split):
            _, rgb, _, _ = bench.cameras(scene, frame)
            bench.old_depth(split, scene, frame, rgb)
            np.savez_compressed(cache / f"{scene}-{frame:04}.npz", rgb=rgb)


def run():
    from . import lucid_world as lucid

    totals = {}
    for split in ("validation", "test"):
        for _, scene, frame, folder in bench.rows(split):
            source, _rgb, target_file, _cams = bench.cameras(scene, frame)
            with np.load(OUT / "hypersim-rgb" / f"{scene}-{frame:04}.npz") as verified:
                pred = bench.old_depth(split, scene, frame, verified["rgb"])
            with np.load(bench.FRAMES / scene / f"{frame:04}.npz") as f:
                _, _, sz = view(f, 0)
            with np.load(target_file) as f:
                target, _, tz = view(f, 0)
            _, _, hidden = visibility(source, sz, target, tz)
            with np.load(folder / "view-0.npz") as f:
                obs = Projection(
                    *(f[k] for k in ("rgb", "depth", "alpha", "supported"))
                )
                known = obs.supported & ~f["edit"]
                edit = f["edit"]
            with np.load(folder / "depth-0.npz") as f:
                assert str(f["rgb_sha256"]) == digest(folder / "used-0.png")
                raw = (
                    f["z"] / f["scale"]
                    if np.isfinite(f["scale"])
                    else np.full_like(f["z"], np.nan)
                )
            aligned, scaled, _ = lucid.align(raw, target, obs, known, fallback=1.0)
            finite = np.isfinite(raw) & np.isfinite(scaled) & np.isfinite(aligned)
            masks = {"hidden_edited": hidden & edit & finite, "overlap": known & finite}
            result = {"captured_DA3": errors(pred, sz, np.ones_like(sz, bool))}
            for m, mask in masks.items():
                for n, z in [("raw", raw), ("scale", scaled), ("boundary", aligned)]:
                    result[m + "_" + n] = errors(z, tz, mask)
            ref = totals.setdefault(scene, {k: np.zeros(4) for k in result})
            for k, num in result.items():
                ref[k] += num
    out = {s: {k: summary(v) for k, v in stats.items()} for s, stats in totals.items()}
    write_report(lucid.OUT / "hypersim-depth.json", out)
    print(out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        prepare()
    else:
        run()

"""Trace the deployed foreground failures and learn a source-image wall guard on training rays."""

import json

import numpy as np

from pose_validation.__main__ import write_report

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_alignment_eval as previous
from . import hypersim_alignment_fusion as fusion
from . import hypersim_fusion as bench
from .hypersim_side_alignment import OUT as PRIOR
from .hypersim_side_alignment import dist, triplet
from .hypersim_visibility import view
from .keyframe_mask import optical_center

OUT = bench.ROOT / "hypersim-shared-surface"
FROZEN = PRIOR / "anchor/frozen.json"


def policy():
    state = json.loads(FROZEN.read_text())
    if previous.frozen(True) != state["hashes"]:
        raise ValueError("The previous fusion model or gate has changed.")
    return state["thresholds"]["joint"]


def old_prediction(group, scene, i):
    path = PRIOR / "anchor/predictions" / group / scene / f"{i:04}" / "joint.npz"
    with np.load(path) as f:
        keep = previous.keep(f, policy())
        return np.where(keep, f["z"], np.nan)


def training_predictions():
    cutoff = policy()
    with np.load(PRIOR / "models/fusion-anchor.npz") as net, np.load(PRIOR / "models/anchor-all.npz") as w:
        for _, sp, s, i, p, r in rig.routes("training"):
            dest = OUT / "train" / s / f"{i:04}"
            dest.mkdir(parents=True, exist_ok=True)
            t = triplet(sp, s, i, p, r)
            m = fusion.prepare_maps(t, p, r, "anchor", w)
            cloud, guards, _ = previous.projected_geometry(t, p, r)
            z, q, risk, inherited = fusion.choices(t, m, net)
            margin = previous.known_competitor(t, m, z)
            selected = previous.keep({"z": z, "q": q, "risk": risk, "margin": margin}, cutoff)
            layer = previous.guarded(t, z, ~inherited, cloud, guards)
            _, px, _, ok = rig.point_lookup(t["a"], layer.means)
            passed = inherited.copy()
            passed[px[ok, 1], px[ok, 0]] = True
            np.savez_compressed(dest / "parent.npz", z=np.where(passed & selected, z, np.nan))
            print("previous selector", s, i, flush=True)


def diagnose():
    def behind(z, ref, inside):
        return np.isfinite(ref) & inside & (z >= ref + np.maximum(0.05, 0.025 * ref))

    rows = {}
    for g, sp, s, i, p, r in rig.routes("ranked"):
        if g != "reserve" or s != "ai_001_010":
            continue
        t = triplet(sp, s, i, p, r)
        z = old_prediction(g, s, i)
        truth, seen, _ = old.lookup_truth(sp, s, i)
        front = seen & (truth - z > np.maximum(0.05, 0.025 * truth))
        with np.load(bench.FRAMES / s / f"{i:04}.npz") as f:
            _, _, source_truth = view(f, 0)
        with np.load(PRIOR / "anchor/predictions" / g / s / f"{i:04}" / "joint.npz") as f:
            q, risk, margin = (f[k][front] for k in ("q", "risk", "margin"))
        with np.load(r / "result/fusion.npz") as f:
            old_z = np.where(np.isfinite(t["parent"]), t["parent"], f["added_z"])
        prior_front = seen & (truth - old_z > np.maximum(0.05, 0.025 * truth))
        rows[str(i)] = {}
        for key, mask in (("all", front), ("previous", front & prior_front), ("new", front & ~prior_front)):
            origin = optical_center(t["a"])
            rays = t["a"].rays()[mask]
            _, px, zs, inside = rig.point_lookup(t["s"], origin + rays * z[mask, None])
            _, ptrue, _, _ = rig.point_lookup(t["s"], origin + rays * truth[mask, None])
            y, x = px[:, 1], px[:, 0]
            sr = t["sz"][y, x]
            gt = source_truth[y, x]

            rows[str(i)][key] = {
                "count": int(mask.sum()),
                "in_source": int(inside.sum()),
                "passes_estimated_wall": int(behind(zs, sr, inside).sum()),
                "passes_true_wall_at_same_pixel": int(behind(zs, gt, inside).sum()),
                "shortfall_m": dist((truth - z)[mask]),
                "pixel_shift": dist(np.linalg.norm(px - ptrue, axis=1)),
                "source_truth_over_est": dist(gt / sr),
            }
        rows[str(i)]["previous_scores"] = {
            k: dist(v) for k, v in (("confidence", q), ("risk", risk), ("log_wall_margin", margin))
        }
    write_report(OUT / "diagnosis.json", rows)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("diagnose", "parents"))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "diagnose":
        diagnose()
    else:
        training_predictions()

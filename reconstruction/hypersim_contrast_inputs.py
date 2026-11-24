"""Frozen candidate banks and geometry-only descriptors for boundary-pair supervision."""

import argparse
import json
from functools import cache

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as active
from . import hypersim_alignment_eval as aligned
from . import hypersim_alignment_fusion as fusion
from . import hypersim_shared_learning as shared
from . import hypersim_wall_envelope as envelope
from .hypersim_contrast_diagnosis import OUT
from .hypersim_side_alignment import OUT as ALIGN
from .hypersim_side_alignment import triplet
from .hypersim_wall_guard import OUT as CACHE
from .keyframe_mask import optical_center

NAMES = ("parent", "local", "relaxed", "stereo")


@cache
def previous_params():
    return json.loads((CACHE / "context/frozen.json").read_text())["params"]


def sigmoid_logit(p):
    p = np.clip(p, 0.0001, 0.9999)
    return np.log(p / (1 - p))


def candidates(g, s, i, p, r, t, raw, context):
    cloud, guards, _ = aligned.projected_geometry(t, p, r)

    def protected(z):
        layer = aligned.guarded(t, z, np.isfinite(z), cloud, guards)
        _, xy, _, ok = rig.point_lookup(t["a"], layer.means)
        keep = np.zeros(z.shape, bool)
        keep[xy[ok, 1], xy[ok, 0]] = True
        return np.where(keep, z, np.nan)

    if g == "train":
        with (
            np.load(ALIGN / "models/anchor-all.npz") as w,
            np.load(ALIGN / "models/fusion-anchor.npz") as net,
        ):
            m = fusion.prepare_maps(t, p, r, "anchor", w)
            z, q, risk, inherited = fusion.choices(t, m, net)
            z = np.where(inherited, z, protected(np.where(inherited, np.nan, z)))
        with np.load(CACHE / g / s / f"{i:04}" / "parent.npz") as f:
            parent = f["z"]
        local = protected(context["local"])
    else:
        with np.load(ALIGN / "anchor/predictions" / g / s / f"{i:04}" / "joint.npz") as f:
            z, q, risk = (f[k] for k in ("z", "q", "risk"))
        with np.load(CACHE / "context" / g / s / f"{i:04}" / "prediction.npz") as f:
            parent, local = f["parent"], f["local"]
    # Reconsider only already geometry-guarded anchor predictions. Retain their original depth.
    relaxed = np.where((q >= 0.20) & (risk <= 0.65) & ~np.isfinite(parent), z, np.nan)
    return [parent, local, relaxed, protected(raw["local"])]


def relative(z, ref, known):
    valid = known & np.isfinite(ref) & (ref > 0.3)
    return np.where(valid, np.log(np.maximum(z, 0.03) / np.maximum(np.where(valid, ref, 1.0), 0.03)), 0).clip(
        -2, 2
    )


def shape_features(t, context):
    """Signed depth/edge evidence across uncertain target depths, without distance-to-hole or raw color priors."""
    shape = t["za"].shape
    rays = t["a"].rays().reshape(-1, 3)
    origin = optical_center(t["a"])

    # Distinctive appearance is only evidence when texture exists on both sides.
    def texture(rgb):
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        return g - cv2.blur(g, (7, 7)), np.sqrt(
            np.maximum(cv2.blur(g * g, (7, 7)) - cv2.blur(g, (7, 7)) ** 2, 0)
        )

    da, ta = texture(t["ca"])
    dd, td = texture(t["cd"])
    zd = context["D"]
    zraw = t["za"].ravel()
    dvalid = np.isfinite(zd) & (zd > 0.3)
    low = cv2.erode(np.where(dvalid, zd, 200).astype(np.float32), np.ones((7, 7), np.uint8))
    high = cv2.dilate(np.where(dvalid, zd, 0).astype(np.float32), np.ones((7, 7), np.uint8))
    old = t["D"][0]
    fields = []
    for factor in (0.72, 1.0, 1.38, 1.78, 2.32):
        point = origin + rays * (np.nan_to_num(zraw) * factor)[:, None]
        _, uv, z, inside = rig.point_lookup(t["d"], point)
        u, v = uv.T
        texture_ok = inside & (np.minimum(ta.ravel(), td[v, u]) > 0.012)
        observed = inside & old.supported[v, u]
        direct = inside & dvalid[v, u]
        fields.extend(
            [
                direct,
                relative(z, zd[v, u], direct),
                relative(z, low[v, u], direct),
                relative(z, high[v, u], direct),
                observed,
                relative(z, old.depth[v, u], observed),
                texture_ok,
                np.where(texture_ok, abs(da.ravel() - dd[v, u]), 0),
            ]
        )
    return np.stack(fields, axis=1).reshape(*shape, -1).astype(np.float32)


def wall_evidence(t, wctx, ids, z, context, prev_risk, coverage, base):
    rays = wctx[-1].reshape(-1, 3)[ids]
    origin = optical_center(t["a"])
    shape = t["za"].shape
    y, x = np.unravel_index(ids, shape)
    pts = origin + rays * z[:, None]
    _, uv, ds, ok = rig.point_lookup(t["s"], pts)
    u, v = uv.T
    high = wctx[0][2][v, u]
    low = wctx[0][1][v, u]
    steps = []
    # Track the signed source depth crossing and orientation of the occluding edge.
    for factor in (0.93, 0.965, 1.0, 1.035, 1.07, 1.15, 1.30):
        _, px, altz, inside = rig.point_lookup(t["s"], origin + rays * (z * factor)[:, None])
        ux, vy = px.T
        ref = t["sz"][vy, ux]
        has = inside & np.isfinite(ref)
        step = np.linalg.norm(px - uv, axis=1)
        steps.extend(
            [relative(altz, ref, has), relative(ref, t["sz"][v, u], has & ok), np.minimum(step, 30) / 30, has]
        )
    _, pix, dz, inside = rig.point_lookup(t["d"], pts)
    xx, yy = pix.T
    da = context["A"][y, x]
    dd = context["D"][yy, xx]
    _, _, zback, back = rig.point_lookup(
        t["a"], optical_center(t["d"]) + t["d"].rays()[yy, xx] * np.nan_to_num(dd)[:, None]
    )
    features = [
        relative(ds, low, ok),
        relative(ds, high, ok),
        relative(z, da, np.isfinite(da)),
        relative(dz, dd, inside),
        relative(zback, z, inside & back & np.isfinite(dd)),
        context["anchorsA"][y, x],
        context["anchorsD"][yy, xx] & inside,
        coverage,
        sigmoid_logit(prev_risk) / 8,
        *steps,
    ]
    return np.column_stack([base, *features]).astype(np.float32)


def prepare(g):
    routes = rig.routes("training" if g == "train" else "ranked")
    with (
        np.load(CACHE / "w.npz") as w,
        np.load(CACHE / "v-context.npz") as vmodel,
        np.load(CACHE / "wall-envelope.npz") as e,
    ):
        for group, sp, s, i, p, r in routes:
            if group != g:
                continue
            dest = OUT / g / s / f"{i:04}"
            dest.mkdir(parents=True, exist_ok=True)
            t = triplet(sp, s, i, p, r)
            cache = CACHE / g / s / f"{i:04}"
            with np.load(cache / "local.npz") as f, np.load(cache / "context.npz") as c:
                context = {k: c[k] for k in ("A", "D", "anchorsA", "anchorsD", "features", "local")}
                oldx = np.concatenate([f["features"], context["features"]], axis=2).astype(np.float32)
                oldv = shared.probability(oldx, vmodel)
                zs = candidates(g, s, i, p, r, t, f, context)
            geo = shape_features(t, context)
            visx = np.concatenate(
                [geo, context["features"][..., [0, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17]]], axis=2
            )
            np.savez_compressed(dest / "view.npz", x=visx.astype(np.float16), previous=oldv)
            wctx = shared.wall_inputs(t)
            for name, z in zip(NAMES, zs, strict=True):
                ids = np.flatnonzero(np.isfinite(z))
                allx = []
                allrisk = []
                clear = envelope.clearances(t, z, e["table"])[..., previous_params()["envelope"]].ravel()[ids]
                for j in np.array_split(np.arange(len(ids)), max(1, (len(ids) + 8191) // 8192)):
                    take = ids[j]
                    depth = z.ravel()[take]
                    base = shared.wall_features(t, wctx, take, depth)
                    risk = shared.probability(base, w)
                    allx.append(wall_evidence(t, wctx, take, depth, context, risk, clear[j], base))
                    allrisk.append(risk)
                np.savez_compressed(
                    dest / f"{name}.npz",
                    ids=ids.astype(np.int32),
                    z=z.ravel()[ids],
                    x=np.concatenate(allx).astype(np.float16),
                    risk=np.concatenate(allrisk),
                    clear=clear,
                )
            if g == "train":
                truth, seen, hidden = active.lookup_truth(sp, s, i)
                np.savez_compressed(
                    dest / "labels.npz",
                    truth=truth,
                    seen=seen,
                    hidden=hidden,
                    visibility=shared.labels(t, s, truth),
                )
            print("prepared", g, s, i, flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("group", choices=("train", "validation", "test", "reserve"))
    prepare(pa.parse_args().group)

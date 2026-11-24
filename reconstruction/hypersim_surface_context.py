"""Estimate hidden-layer scale from independently projected context views and retain depth discontinuities."""

import argparse

import cv2
import numpy as np

from . import hypersim_active_camera as rig
from . import hypersim_active_fusion as old
from . import hypersim_fusion as bench
from .hypersim_layered_views import fit_planes, project_layers
from .hypersim_local_stereo import warp_at
from .hypersim_side_alignment import triplet
from .hypersim_wall_guard import OUT
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb


def project_observations(cam, source, depth, rgb):
    good = np.isfinite(depth) & (depth > 0.3)
    pts = optical_center(source) + source.rays()[good] * depth[good, None]
    _, pix, z, ok = rig.point_lookup(cam, pts)
    shape = (cam.height, cam.width)
    atlas = np.full(shape, np.inf, np.float32)
    color = np.zeros((*shape, 3), np.uint8)
    if not ok.any():
        return atlas, color, np.full(shape, 1e3)
    pix = pix[ok]
    z = z[ok].astype(np.float32)
    flat = pix[:, 1] * cam.width + pix[:, 0]
    np.minimum.at(atlas.ravel(), flat, z)
    nearest = z == atlas.ravel()[flat]
    color.reshape(-1, 3)[flat[nearest]] = rgb[good][ok][nearest]
    valid = np.isfinite(atlas)
    distance, labels = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    indices = np.zeros(labels.max() + 1, int)
    indices[labels[valid]] = np.flatnonzero(valid)
    idx = indices[labels]
    return atlas.ravel()[idx], color.reshape(-1, 3)[idx], distance


def context(cam, color, raw, cond, refs, planes, src_rgb, initial):
    """Metric estimates from B and C are splatted separately, with per-pixel agreement and RGB checks."""
    maps = [project_observations(cam, *ref) for ref in refs]
    z1, c1, d1 = maps[0]
    z2, c2, d2 = maps[1]
    has = np.isfinite(z1) & np.isfinite(z2) & (raw > 0.3) & np.isfinite(raw)
    la = np.log(np.maximum(np.where(has, z1, 1.0), 0.05) / np.maximum(np.where(has, z2, 1.0), 0.05))
    error = (abs(c1.astype(float) - color).mean(2) + abs(c2.astype(float) - color).mean(2)) / 510
    supported = has & (abs(la) < 0.15) & (error < 0.13) & (np.maximum(d1, d2) < 18)
    estimate = np.sqrt(np.where(has, z1, 1) * np.where(has, z2, 1))
    weight = supported * np.exp(-np.maximum(d1, d2) / 8 - error / 0.10 - abs(la) / 0.1)
    layers, dist, _ = project_layers(cam, planes, src_rgb)
    j = dist.argmin(2)[..., None]
    near = np.take_along_axis(layers, j, axis=2)[..., 0]
    distance = np.take_along_axis(dist, j, axis=2)[..., 0]
    # Extrapolate only a nearby measured plane. The two independently generated
    # reference depths get more weight where both give evidence.
    obs, edit, _ = cond
    locked = obs.supported & ~edit & np.isfinite(obs.depth) & (obs.depth > 0.3)
    rel = lambda z: np.log(
        np.maximum(np.where(np.isfinite(z), z, 1.0), 0.05) / np.maximum(np.nan_to_num(raw, nan=1.0), 0.05)
    ).clip(-1, 1.15)
    plane_weight = np.where((near > 0.3) & (distance < 40), 0.22 * np.exp(-distance / 18), 0)
    wt = np.where(locked, 2, weight + plane_weight)
    offset = np.where(locked, 2 * rel(obs.depth), weight * rel(estimate) + plane_weight * rel(near))
    wt = np.where(np.isfinite(raw) & (raw > 0.3), wt, 0).astype(np.float32)
    offset = np.where(wt > 0, offset, 0).astype(np.float32)

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 8) + 0.33 * cv2.GaussianBlur(a, (0, 0), 25)

    den = blur(wt)
    delta = (blur(offset) + 0.04 * np.log(initial)) / (den + 0.04)
    scale = np.exp(delta)
    far = np.minimum(d1, d2)
    return raw * scale, scale, estimate.astype(np.float32), supported, near, distance, far


def additional_features(t, atlases):
    a, d = atlases
    A, D = t["a"], t["d"]
    project = warp_at(A, D, A.rays())
    # Raw proposals from target A plus metric depth in the separate context
    # images. Neither the labels nor an A-D scale fit are used to infer visibility.
    out = [a[3], a[5] / 50, a[6] / 30]
    for zhint in (t["za"], np.where(a[3], a[2], t["za"]), np.where(a[4] > 0.3, a[4], t["za"])):
        uv, ok, z = project(np.nan_to_num(zhint))
        x = np.rint(uv[..., 0]).astype(int).clip(0, D.width - 1)
        y = np.rint(uv[..., 1]).astype(int).clip(0, D.height - 1)
        for ref, valid in ((d[2], d[3]), (d[4], d[5] < 50), (t["D"][0].depth, t["D"][0].supported)):
            has = ok & valid[y, x]
            gap = np.where(
                has, np.log(np.maximum(z, 0.05) / np.maximum(np.where(has, ref[y, x], 1.0), 0.05)), 2
            )
            out.extend([has, gap])
        out.extend([ok, d[5][y, x] / 50, d[6][y, x] / 30])
    return np.nan_to_num(np.stack(out, axis=2), nan=2).clip(-5, 5).astype(np.float16)


def prepare(group):
    for g, sp, s, i, p, r in rig.routes("training" if group == "train" else "ranked"):
        if g != group:
            continue
        dest = OUT / g / s / f"{i:04}"
        t = triplet(sp, s, i, p, r)
        _, _, _, cams = bench.cameras(s, i)
        refs = [(cams[j], rig.load_z(p, j), read_rgb(p / f"used-{j}.png")) for j in (1, 2)]
        planes = fit_planes(t["s"], t["sz"])
        with np.load(dest / "local.npz") as f:
            atlas = [
                context(cam, rgb, z, c, refs, planes, t["src_rgb"], f["scale" + name])
                for name, cam, rgb, z, c in (
                    ("A", t["a"], t["ca"], t["za"], t["A"]),
                    ("D", t["d"], t["cd"], t["zd"], t["D"]),
                )
            ]
        a, d = atlas
        edit = t["A"][1] & ~t["A"][0].supported
        z, _, steps = old.fuse(t["a"], a[0], t["ca"], t["d"], d[0], t["cd"], t["D"][1], edit, t["s"], t["sz"])
        np.savez_compressed(
            dest / "context.npz",
            features=additional_features(t, atlas),
            A=a[0],
            D=d[0],
            scaleA=a[1],
            scaleD=d[1],
            anchorsA=a[3],
            anchorsD=d[3],
            local=z,
            local_cycle=steps["reciprocal"],
        )
        print("source and reference geometry", g, s, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("train", "validation", "test", "reserve"))
    prepare(p.parse_args().group)

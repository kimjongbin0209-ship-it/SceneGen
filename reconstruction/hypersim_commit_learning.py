"""Learn pairwise depth preferences and an independently supervised commit decision."""

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import hypersim_layered_fusion as previous
from .hypersim_commit_context import path
from .hypersim_commit_trace import frozen

N_INPUT = 33


def module(n, outputs):
    return nn.Sequential(
        nn.Linear(n, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, outputs)
    )


def inputs(f, z, fixed, extra):
    # Include a measured two-view reference only on rays where it exists.
    ref = fixed[:, 0, None]
    available = torch.isfinite(ref)
    gap = torch.where(available, (z.clamp_min(0.001) / ref.clamp_min(0.001)).log(), 0).clamp(-3, 3)
    ids = torch.arange(z.shape[1])
    plane = (ids >= len(previous.SCALES)) & (ids < z.shape[1] - 1)
    family = plane.float().expand_as(z)
    nearest = (ids == z.shape[1] - 1).float().expand_as(z)
    return torch.cat(
        [
            f,
            extra,
            gap[..., None],
            available.float().expand_as(z)[..., None],
            family[..., None],
            nearest[..., None],
        ],
        2,
    )


def extras(group, s, i, *, location=None):
    with np.load(path(group, s, i) if location is None else location) as p:
        arr = np.zeros((*p["shape"], 8), np.float16)
        arr.reshape(-1, 8)[p["indices"]] = p["values"]
    return arr


def batches(d, extra, old, chunk=768):
    for j in range(0, len(d["depth"]), chunk):
        sl = slice(j, j + chunk)
        f = torch.from_numpy(d["features"][sl]).float()
        z = torch.from_numpy(d["depth"][sl]).float()
        mask = previous.eligible(f, torch.from_numpy(d["allowed"][sl]), "surface")
        x = inputs(f, z, torch.from_numpy(d["fixed"][sl]), torch.from_numpy(extra[sl]).float())
        old_score, risk, conf = previous.outputs(old, f, "surface")
        old_score = old_score.masked_fill(~mask, -1e3)
        yield (
            sl,
            {
                "x": x,
                "z": z,
                "mask": mask,
                "old_score": old_score,
                "risk": risk.sigmoid(),
                "conf": conf.sigmoid(),
            },
        )


def rank(net, b, anchored=False):
    x = b["x"]
    # Keep plane depth agreement as a weak prior. Screen distance is learned jointly
    # with evidence on the far side of the discontinuity and both signed side depths.
    delta = net(x).squeeze(-1)
    value = (
        b["old_score"] + 1.25 * torch.tanh(delta) if anchored else delta - 2 * x[..., 2] - 0.25 * x[..., 3]
    )
    return value.masked_fill(~b["mask"], -1e3)


def select(b, scores, idx=None):
    if idx is None:
        idx = scores.argmax(1)
    row = torch.arange(len(idx))
    ff = b["x"][row, idx]
    z = b["z"][row, idx]
    same = abs(b["z"] / z.clamp_min(0.001)[:, None] - 1) < 0.12

    def mass(score):
        return ((score * 2).softmax(1) * same).sum(1).clamp_min(0.001)

    old_mass = mass(b["old_score"])
    old_risk = b["risk"][row, idx]
    old_conf = b["conf"][row, idx]
    q = -previous.prior_cost(ff, "surface") - 0.25 * (1 - old_conf) + 0.22 * old_mass.log() - 0.35 * old_risk
    yes = b["mask"].any(1)
    q = q.masked_fill(~yes, -torch.inf)
    far = scores.masked_fill(same, -1e3).max(1).values
    gap = (scores[row, idx] - far).clamp(-5, 5)
    num = b["mask"].sum(1).float() / b["mask"].shape[1]
    # Identical features at training and inference, including for old-rank ablations.
    inputs = torch.cat(
        [ff, torch.stack([old_mass, old_risk, old_conf, mass(scores), gap, num, q.clamp_min(-5)], 1)], 1
    )
    return idx, z, q, old_risk, inputs


def target(z, truth):
    return abs(z / truth.clamp_min(0.001) - 1) <= 0.1


@torch.no_grad()
def training_data(routes):
    old, state = frozen()
    per_scene = {}
    counts = {}
    for sp, s, i, folder in routes:
        with np.load(folder / "ranking.npz") as src:
            d = {k: src[k] for k in ("features", "depth", "allowed", "fixed", "truth", "seen", "hidden")}
        for sl, b in batches(d, extras(sp, s, i), old):
            keep = b["mask"].any(1)
            if not keep.any():
                continue
            b = {k: v[keep] for k, v in b.items()}
            for k in ("truth", "seen", "hidden"):
                b[k] = torch.from_numpy(d[k][sl])[keep]
            _top, z, q, risk, _ = select(b, b["old_score"])
            top_ok = target(z, b["truth"]) & b["hidden"]
            b["missed"] = top_ok & ((q < state["cutoff"]) | (risk > state["risk"]))
            b["wrong"] = ~top_ok & b["hidden"] & (target(b["z"], b["truth"][:, None]) & b["mask"]).any(1)
            counts.setdefault(s, Counter()).update({k: int(b[k].sum()) for k in ("missed", "wrong")})
            # Keep host memory bounded while fitting the scene-held-out models.
            b["x"] = b["x"].half()
            per_scene.setdefault(s, []).append(b)
    return {s: join(parts) for s, parts in per_scene.items()}, counts


def join(parts):
    return {k: torch.cat([b[k] for b in parts]) for k in parts[0]}


def take(data, idx):
    b = {k: v[idx] for k, v in data.items()}
    b["x"] = b["x"].float()
    return b


def fit_rank(data, seed, anchored=False):
    torch.manual_seed(seed)
    net = module(N_INPUT, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018)
    use = torch.where(data["hidden"] & data["mask"].any(1))[0]
    for _ in range(13):
        for ids in use[torch.randperm(len(use))].split(384):
            b = take(data, ids)
            ok = target(b["z"], b["truth"][:, None]) & b["mask"]
            wrong = ~ok & b["mask"]
            paired = ok.any(1) & wrong.any(1)
            if not paired.any():
                continue
            score = rank(net, b, anchored)
            best_good = score.masked_fill(~ok, -1e3).amax(1)
            best_bad = score.masked_fill(~wrong, -1e3).amax(1)
            weights = 1 + 2 * b["wrong"].float()
            pair = (F.softplus(0.7 + best_bad[paired] - best_good[paired]) * weights[paired]).mean()
            # Calibrate candidate scores even when every proposal misses on a ray.
            calibrated = F.binary_cross_entropy_with_logits(score[b["mask"]], ok.float()[b["mask"]])
            opt.zero_grad()
            (pair + 0.4 * calibrated).backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def commit_examples(net, data, anchored=False):
    parts = []
    for ids in torch.arange(len(data["z"])).split(512):
        b = take(data, ids)
        for scores in (b["old_score"], rank(net, b, anchored)):
            _idx, z, _, _, x = select(b, scores)
            good = target(z, b["truth"])
            front = b["seen"] & (b["truth"] - z > torch.maximum(0.025 * b["truth"], torch.tensor(0.05)))
            parts.append(
                {
                    "x": x,
                    "good": good,
                    "hidden": b["hidden"],
                    "front": front,
                    "hard": b["missed"] & good,
                    "seen": b["seen"],
                }
            )
    return join(parts)


def fit_commit(data, seed):
    torch.manual_seed(seed)
    net = module(N_INPUT + 7, 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014)
    for _ in range(20):
        for ids in torch.randperm(len(data["x"])).split(512):
            b = {k: v[ids] for k, v in data.items()}
            h = net(b["x"])
            # Correctness is conditional on disocclusion. Risk is unconditional
            # because the production selector does not receive a visibility label.
            w = b["hidden"].float() * (1 + 0.8 * b["hard"])
            quality = (
                F.binary_cross_entropy_with_logits(h[:, 0], b["good"].float(), reduction="none") * w
            ).sum() / w.sum().clamp_min(1)
            risk = F.binary_cross_entropy_with_logits(
                h[:, 1], b["front"].float(), pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            (quality + risk).backward()
            opt.step()
    return net.eval()


def fit(routes, anchored=False):
    data, counts = training_data(routes)
    commit = []
    # Every commit example comes from a ranker that never trained on its scene.
    for j, scene in enumerate(data):
        net = fit_rank(join([d for s, d in data.items() if s != scene]), 431 + j, anchored)
        commit.append(commit_examples(net, data[scene], anchored))
        print("out-of-fold", scene, len(commit[-1]["x"]), flush=True)
    return fit_rank(join(list(data.values())), 440, anchored), fit_commit(join(commit), 441), counts


@torch.inference_mode()
def predict(d, extra, old, ranker, committer, anchored=False):
    if not len(d["depth"]):
        empty = np.empty(0, np.float32)
        return {
            a + "_" + b: (empty, empty, empty, np.empty(0, int), np.empty(0, bool))
            for a in ("old", "new")
            for b in ("old", "new")
        }
    out = {}
    for _, b in batches(d, extra, old):
        for mode, scores in [("old", b["old_score"]), ("new", rank(ranker, b, anchored))]:
            idx, z, q, risk, h = select(b, scores)
            heads = committer(h).sigmoid()
            yes = b["mask"].any(1)
            quality = heads[:, 0].masked_fill(~yes, -torch.inf)
            danger = heads[:, 1]
            if anchored:
                # Preserve the physical reliability scale; learning can move quality
                # by at most 0.18 and the old hazard by at most one log-odds unit.
                quality = q + 0.18 * (2 * heads[:, 0] - 1)
                danger = (torch.logit(risk, eps=1e-7) + (2 * heads[:, 1] - 1)).sigmoid()
            for commit, q_out, r_out in [("old", q, risk), ("new", quality, danger)]:
                out.setdefault(mode + "_" + commit, []).append(
                    (z.numpy(), q_out.numpy(), r_out.numpy(), idx.numpy(), yes.numpy())
                )
    return {k: tuple(np.concatenate(a) for a in zip(*parts, strict=True)) for k, parts in out.items()}

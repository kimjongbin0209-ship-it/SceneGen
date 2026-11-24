"""Replay the frozen layered selector and attribute ranking and commitment failures."""

from collections import Counter

import numpy as np
import torch

from pose_validation.__main__ import write_report

from . import hypersim_fusion as benchmark
from . import hypersim_layered_fusion as previous
from .bundle import digest
from .hypersim_layered_views import rows

OUT = benchmark.ROOT / "hypersim-commit-rank"
PENALTIES = ("plane_depth", "plane_distance", "mono", "support", "confidence", "ambiguity", "risk")


def frozen():
    weights = previous.OUT / "ranker.pt"
    state = torch.load(weights, weights_only=True, map_location="cpu")
    model = previous.network().eval()
    model.load_state_dict(state["weights"])
    return model, state


def rank_parts(ff, h, ids, ix):
    g = ff[ids, ix]
    return np.stack(
        [
            -12.5 * g[:, 2],
            -3.25 * g[:, 3],
            -0.36 * g[:, 1],
            -0.75 * (0.65 * g[:, 11] + 0.22 * g[:, 16] + 0.2 * g[:, 13]),
            0.85 * np.tanh(h[ids, ix, 0]),
        ],
        1,
    )


def trace(d, model, state):
    totals = Counter()
    major = Counter()
    rank_terms = Counter()
    restored = Counter()
    med = {
        k: []
        for k in (
            "rejected_q",
            "rejected_risk",
            "wrong_depth_ratio",
            "first_correct_rank",
            "wrong_plane_px",
            "correct_plane_px",
            "ranking_gap",
        )
    }
    for start in range(0, len(d["depth"]), 1024):
        sl = slice(start, start + 1024)
        f = torch.from_numpy(d["features"][sl]).float()
        z = d["depth"][sl]
        valid = previous.eligible(f, torch.from_numpy(d["allowed"][sl]), "surface")
        score, risk, conf = previous.outputs(model, f, "surface")
        scores = score.masked_fill(~valid, -1e3)
        best = scores.argmax(1)
        rr = torch.arange(len(best))
        depth = z[np.arange(len(best)), best.numpy()]
        same = abs(z / np.maximum(depth[:, None], 0.001) - 1) < 0.12
        mass = (torch.softmax(2 * scores, 1) * torch.from_numpy(same)).sum(1)
        ff = f[rr, best]
        risk = torch.sigmoid(risk[rr, best])
        terms = torch.stack(
            [
                2.5 * ff[:, 2],
                0.65 * ff[:, 3],
                0.072 * ff[:, 1],
                0.15 * (0.65 * ff[:, 11] + 0.22 * ff[:, 16] + 0.2 * ff[:, 13]),
                0.25 * (1 - torch.sigmoid(conf[rr, best])),
                -0.22 * torch.log(mass.clamp_min(0.001)),
                0.35 * risk,
            ],
            1,
        ).numpy()
        q = -terms.sum(1)
        risk = risk.numpy()
        truth = d["truth"][sl]
        correct = (abs(z / np.maximum(truth[:, None], 0.001) - 1) <= 0.1) & valid.numpy()
        reachable = correct.any(1) & d["hidden"][sl]
        top = reachable & correct[np.arange(len(best)), best.numpy()]
        quality_fail = q < state["cutoff"]
        risk_fail = risk > state["risk"]
        rejected = top & (quality_fail | risk_fail)
        wrong = reachable & ~top
        accepted = top & ~quality_fail & ~risk_fail
        removed = (score + 3.25 * f[..., 3]).masked_fill(~valid, -1e3).argmax(1).numpy()
        no_distance = reachable & correct[np.arange(len(removed)), removed]
        for k, mask in (
            ("top_correct_without_plane_distance", no_distance),
            ("wrong_restored_without_plane_distance", wrong & no_distance),
            ("correct_lost_without_plane_distance", top & ~no_distance),
            ("oracle", reachable),
            ("correct_top", top),
            ("correct_committed", accepted),
            ("quality_only", top & quality_fail & ~risk_fail),
            ("risk_only", top & ~quality_fail & risk_fail),
            ("both", top & quality_fail & risk_fail),
            ("wrong_top", wrong),
        ):
            totals[k] += int(mask.sum())
        med["rejected_q"].extend(q[rejected].tolist())
        med["rejected_risk"].extend(risk[rejected].tolist())
        for i, k in enumerate(PENALTIES):
            major[k] += int((rejected & (terms.argmax(1) == i)).sum())
            restored[k] += int((rejected & (q + terms[:, i] >= state["cutoff"]) & ~risk_fail).sum())
        if wrong.any():
            ids = np.flatnonzero(wrong)
            right = scores.numpy().copy()
            right[~correct] = -1e3
            competitor = right.argmax(1)
            ff = f.numpy()
            h = model(f).numpy()

            wi = best.numpy()[ids]
            ci = competitor[ids]
            delta = rank_parts(ff, h, ids, wi) - rank_parts(ff, h, ids, ci)
            for j, k in enumerate(("plane_depth", "plane_distance", "mono", "support", "learned_residual")):
                rank_terms[k] += int((delta.argmax(1) == j).sum())
            for k, values in (
                ("wrong_depth_ratio", depth[ids] / truth[ids]),
                ("wrong_plane_px", 50 * ff[ids, wi, 3]),
                ("correct_plane_px", 50 * ff[ids, ci, 3]),
                ("ranking_gap", delta.sum(1)),
                ("first_correct_rank", 1 + (scores.numpy()[ids] > right[ids, ci, None]).sum(1)),
            ):
                med[k].extend(values.tolist())
            totals["wrong_nearer"] += int((depth[ids] < truth[ids]).sum())
            totals["correct_wins_without_plane_distance"] += int(((delta.sum(1) - delta[:, 1]) < 0).sum())
    return {
        "counts": dict(totals),
        "largest_commit_penalty": dict(major),
        "recovered_if_one_penalty_removed": dict(restored),
        "largest_wrong_over_correct_term": dict(rank_terms),
        "distributions": med,
    }


@torch.inference_mode()
def run():
    model, state = frozen()
    output = {}
    for split in ("train", "test"):
        route_rows = []
        accum = {}
        for _, s, i, p in rows(split):
            with np.load(p / "ranking.npz") as source:
                d = {k: source[k] for k in ("features", "allowed", "depth", "truth", "hidden")}
            r = trace(d, model, state)
            acc = accum.setdefault(s, {})
            for k, values in r.items():
                if k == "distributions":
                    store = acc.setdefault(k, {})
                    for name, v in values.items():
                        store.setdefault(name, []).extend(v)
                else:
                    acc.setdefault(k, Counter()).update(values)
            route_rows.append({"scene": s, "frame": i, **r["counts"]})
        for acc in accum.values():
            acc["medians"] = {
                k: float(np.median(v)) if v else None for k, v in acc.pop("distributions").items()
            }
        output[split] = {"scenes": accum, "routes": route_rows}
    OUT.mkdir(exist_ok=True)
    write_report(
        OUT / "previous-trace.json",
        dict(
            previous_sha256=digest(previous.OUT / "ranker.pt"),
            quality_cutoff=state["cutoff"],
            risk_limit=state["risk"],
            **output,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()

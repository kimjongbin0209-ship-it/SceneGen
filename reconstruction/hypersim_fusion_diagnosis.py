"""Account for every original V2 validation miss at the frozen checkpoint."""

import json

import numpy as np
import torch

from pose_validation.__main__ import write_report

from . import hypersim_fusion as old
from .bundle import digest


def diagnose():
    dest = old.ROOT / "hypersim-layered-fusion"
    ckpt = old.OUT / "model-v2.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    net = old.network().eval()
    net.load_state_dict(state["state"])
    report = []
    for _, scene, frame, folder in old.rows("validation"):
        with np.load(folder / "features.npz") as f:
            d = {k: f[k] for k in f}
        y, x = np.indices((288, 384))
        _gt, seen, hidden, _, _ = old.labels(scene, frame, y, x)
        mask = old.read_condition(folder, 0)[1]
        z = d["prior"][:, None] * old.SCALES
        correct = (abs(z / d["truth"][:, None] - 1) <= 0.1) & d["allowed"]
        oracle = d["hidden"] & correct.any(1)
        score = []
        probe = []
        with torch.inference_mode():
            for batch in np.array_split(d["features"], max(1, len(z) // 1024)):
                v = torch.from_numpy(batch).float()
                score.append(torch.sigmoid(net(v).squeeze(-1)).numpy())
                # Keep relative/cross-view evidence unchanged; remove only within-ray absolute-depth variation.
                v[:, :, 0] = v[:, 5:6, 0].clone()
                probe.append(net(v).squeeze(-1).numpy())
        score = np.where(d["allowed"], np.concatenate(score), -np.inf)
        best = score.argmax(1)
        probe_top = np.where(d["allowed"], np.concatenate(probe), -np.inf).argmax(1)
        chosen = correct[np.arange(len(best)), best]
        accepted = score.max(1) >= state["cutoff"]
        best_correct = np.where(correct, score, -np.inf).max(1)
        rank = 1 + (score > best_correct[:, None]).sum(1)
        fail = oracle & ~chosen
        closest = np.where(d["allowed"], abs(np.log(old.SCALES)), np.inf).argmin(1)
        nearest_correct = int((oracle & correct[np.arange(len(z)), closest]).sum())

        def median(a):
            return float(np.median(a)) if len(a) else None

        hidden_ed = hidden & mask
        report.append(
            {
                "scene": scene,
                "frame": frame,
                "hidden": int(hidden.sum()),
                "outside_mask": int((hidden & ~mask).sum()),
                "missing_A_prior_in_mask": int(hidden_ed.sum() - d["hidden"].sum()),
                "no_allowed_correct_depth": int(d["hidden"].sum() - oracle.sum()),
                "oracle": int(oracle.sum()),
                "closest_to_monocular_correct_without_cutoff": nearest_correct,
                "constant_absolute_depth_correct_without_cutoff": int(
                    (oracle & correct[np.arange(len(best)), probe_top]).sum()
                ),
                "wrong_top_farther_than_GT": int((fail & (z[np.arange(len(best)), best] > d["truth"])).sum()),
                "wrong_top_accepted": int((fail & accepted).sum()),
                "wrong_top_rejected": int((fail & ~accepted).sum()),
                "correct_top_rejected": int((oracle & chosen & ~accepted).sum()),
                "correct_top_accepted": int((oracle & chosen & accepted).sum()),
                "median_rank_of_first_correct_when_misranked": median(rank[fail]),
                "median_wrong_top_z_over_GT": median((z[np.arange(len(best)), best] / d["truth"])[fail]),
                "median_DA3_over_GT_on_misranked": median((d["prior"] / d["truth"])[fail]),
                "median_score_gap_on_misranked": median(score.max(1)[fail] - best_correct[fail]),
                "median_A_prior_over_GT_hidden_in_mask": median((d["prior"] / d["truth"])[d["hidden"]]),
                "hidden_in_mask": int(hidden_ed.sum()),
                "known_in_mask": int((seen & mask).sum()),
            }
        )
    write_report(
        dest / "diagnosis.json",
        {"checkpoint_sha256": digest(ckpt), "cutoff": state["cutoff"], "routes": report},
    )
    print(json.dumps(report, indent=1))


def compare_rankings():
    from .hypersim_layered_fusion import network, predict
    from .hypersim_layered_views import OUT, rows

    old_state = torch.load(old.OUT / "model-v2.pt", map_location="cpu", weights_only=True)
    new_state = torch.load(OUT / "ranker.pt", map_location="cpu", weights_only=True)
    v2 = old.network().eval()
    v2.load_state_dict(old_state["state"])
    v3 = network().eval()
    v3.load_state_dict(new_state["weights"])
    result = []
    for split, s, i, folder in rows("validation"):
        with np.load(old.OUT / split / s / f"{i:04}" / "features.npz") as f:
            previous = {k: f[k] for k in f}
        with np.load(folder / "ranking.npz") as f:
            current = {k: f[k] for k in f}
        truth = previous["truth"]
        ok = abs(previous["prior"][:, None] * old.SCALES / truth[:, None] - 1) <= 0.1
        oracle = previous["hidden"] & (ok & previous["allowed"]).any(1)
        old_z, old_p = old.proposals(previous, "learned", v2)
        old_good = oracle & (old_p >= old_state["cutoff"]) & (abs(old_z / truth - 1) <= 0.1)
        z, q, r, _ = predict(current, v3, new_state["mode"])
        canvas = np.full((288, 384), np.nan, np.float32)
        use = (q >= new_state["cutoff"]) & (r <= new_state["risk"])
        canvas[current["y"][use], current["x"][use]] = z[use]
        new_good = oracle & (abs(canvas[previous["y"], previous["x"]] / truth - 1) <= 0.1)
        result.append(
            {
                "scene": s,
                "frame": i,
                "old_oracle": int(oracle.sum()),
                "v2_correct": int(old_good.sum()),
                "new_correct": int(new_good.sum()),
                "recovered": int((new_good & ~old_good).sum()),
                "lost": int((old_good & ~new_good).sum()),
            }
        )
    write_report(OUT / "same-rays.json", {"model_sha256": digest(OUT / "ranker.pt"), "routes": result})


def trace_selected():
    """Separate model eligibility, ranking, and commitment without changing the frozen decision."""
    from .hypersim_layered_fusion import eligible, network, predict
    from .hypersim_layered_views import OUT, rows

    state = torch.load(OUT / "ranker.pt", map_location="cpu", weights_only=True)
    model = network().eval()
    model.load_state_dict(state["weights"])
    report = []
    for part in ("validation", "test"):
        for _, scene, frame, folder in rows(part):
            with np.load(folder / "ranking.npz") as source:
                d = {k: source[k] for k in source}
            z, q, r, _ = predict(d, model, state["mode"])
            hidden = d["hidden"]
            correct = abs(d["depth"] / d["truth"][:, None] - 1) <= 0.1
            permitted = eligible(d["features"], d["allowed"], state["mode"])
            best = hidden & permitted.any(1) & (abs(z / d["truth"] - 1) <= 0.1)
            accepted = (q >= state["cutoff"]) & (r <= state["risk"])
            report.append(
                {
                    "split": part,
                    "scene": scene,
                    "frame": frame,
                    "all_candidates_oracle": int((hidden & (correct & d["allowed"]).any(1)).sum()),
                    "model_eligible_oracle": int((hidden & (correct & permitted).any(1)).sum()),
                    "correct_top": int(best.sum()),
                    "correct_committed": int((best & accepted).sum()),
                }
            )
    write_report(OUT / "selected-trace.json", {"model_sha256": digest(OUT / "ranker.pt"), "routes": report})


if __name__ == "__main__":
    torch.set_num_threads(3)
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", default="previous", choices=["previous", "same-rays", "selected"])
    {"previous": diagnose, "same-rays": compare_rankings, "selected": trace_selected}[p.parse_args().stage]()

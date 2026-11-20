"""Offline supervision from the unchanged RGB verifier and authored scene geometry."""

import numpy as np

from pose_validation.geometry import LinkVerifier

from .planner import build_graph, features_for, geometric_scores, plan_contexts, select_plan
from .rendering import AuthoredScene, SurfaceCoverage


def collect_contexts(graph, rollout_count, seed, beam_width):
    rule_plan = select_plan(graph, geometric_scores, beam_width)
    if rule_plan is None:
        raise ValueError(f"No feasible label route within the common budget for {graph.layout.id}.")

    def add(plan):
        for step, link, selected in plan_contexts(plan):
            contexts.setdefault((step, link.triplet, selected), (step, link, selected))

    contexts = {}
    add(rule_plan)
    # Compare the four local support choices under the same route prefix as well.
    for step, link, selected in plan_contexts(rule_plan):
        for alternative in graph.outgoing[step][link.source]:
            if alternative.target == link.target and alternative.support not in selected:
                contexts.setdefault((step, alternative.triplet, selected), (step, alternative, selected))

    rng = np.random.default_rng(seed)
    for _ in range(rollout_count):
        plan = select_plan(graph, lambda x: rng.uniform(size=(len(x), 1)), min(beam_width, 6))
        if plan is not None:
            add(plan)
    return list(contexts.values())


def label_layout(layout, seeds, rollout_count, sampling_seed, beam_width):
    graph = build_graph(layout)
    contexts = collect_contexts(graph, rollout_count, sampling_seed, beam_width)
    features = np.asarray([features_for(graph, link, selected, index)
                           for index, link, selected in contexts])
    passes = np.zeros((len(contexts), len(seeds)), dtype=bool)
    gains = np.zeros((len(contexts), len(seeds)))
    for variant, seed in enumerate(seeds):
        scene = AuthoredScene(layout, graph.poses, seed)
        verifier = LinkVerifier(scene, support_step=2)
        coverage = SurfaceCoverage(scene)
        verified = {}
        for row, (_, link, selected) in enumerate(contexts):
            triplet = link.triplet
            if triplet not in verified:
                verified[triplet] = verifier.triplet(*triplet)[0]["passed"]
            if verified[triplet]:
                added = selected | {link.target, link.support}
                passes[row, variant] = True
                gains[row, variant] = coverage.fraction(added) - coverage.fraction(selected)
    targets = np.column_stack((passes.mean(axis=1), gains.mean(axis=1)))
    return {
        "features": features,
        "targets": targets,
        "passes": passes,
        "gains": gains,
        "layout_ids": np.full(len(targets), layout.id),
        "steps": np.asarray([step for step, _, _ in contexts]),
        "triplets": np.asarray([link.triplet for _, link, _ in contexts]),
        "selected_pose_ids": np.asarray([" ".join(map(str, sorted(selected))) for _, _, selected in contexts]),
        "variant_seeds": np.broadcast_to(seeds, passes.shape).copy(),
    }

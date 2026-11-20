"""Generate map-only triplets and choose a fixed-budget ordered camera route."""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np

from .maps import EPS, Pose, RAY_COUNT, YAW_STEP, adjacent, yaw_difference


MIN_SHARED_RAY_FRACTION = 0.20
MIN_SUPPORT_OVERLAP = 0.50
SUPPORT_ANGLE = (5.0, 12.0)
SUPPORT_YAW_LIMIT = 15.0
SUPPORT_FORWARD = 0.5
SUPPORT_LATERAL_ANGLE = 8.0

FEATURES = (
    "wall_link", "shared_wall_rays", "shared_wall_count", "shared_floor_fraction",
    "main_distance", "main_yaw_change", "main_heading_error",
    "support_overlap", "support_triangulation_angle", "support_forward",
    "support_lateral", "support_yaw_change", "support_clearance",
    "new_route_cells", "new_wall_segments", "route_progress", "extra_views",
)


@dataclass(frozen=True)
class Link:
    source: int
    target: int
    support: int
    geometry: tuple

    @property
    def triplet(self):
        return self.source, self.target, self.support


@dataclass(frozen=True)
class Plan:
    main: tuple
    links: tuple
    poses: frozenset


class CandidateGraph:
    def __init__(self, layout):
        self.layout = layout
        self.poses = []
        self.ids = {}
        self.sights = {}
        self.layers = []
        self.outgoing = []

    def register(self, pose):
        pose = Pose(round(pose.x, 6), round(pose.z, 6), round(yaw_difference(pose.yaw, 0), 6))
        if pose not in self.ids:
            self.ids[pose] = len(self.poses)
            self.poses.append(pose)
        return self.ids[pose]

    def sight(self, index):
        if index not in self.sights:
            self.sights[index] = self.layout.sight(self.poses[index])
        return self.sights[index]

    @cached_property
    def route_cells(self):
        cells = set()
        for a, b in zip(self.layout.anchors, self.layout.anchors[1:]):
            steps = max(2, math.ceil(np.linalg.norm(b.position - a.position) * 4))
            cells.update(self.layout.cell(point) for point in np.linspace(a.position, b.position, steps))
        return frozenset(cells & self.layout.floor)


def main_layer(graph, anchor, first):
    layout = graph.layout
    center = layout.cell(anchor.position)
    cells = (center,) if first else (center, *adjacent(center))
    return tuple(graph.register(Pose(x + 0.5, z + 0.5, anchor.yaw + yaw_offset))
                 for x, z in cells if layout.eligible(np.array([x + 0.5, z + 0.5]))
                 for yaw_offset in (0, -YAW_STEP, YAW_STEP))


def clear_segment(layout, source, target):
    distance, _ = layout.intersect_walls(source, (target - source)[None, :])
    return distance[0] > 1 - EPS


def link_options(graph, index, source, target):
    layout = graph.layout
    a, b = graph.poses[source], graph.poses[target]
    course = layout.anchors[index + 1].position - layout.anchors[index].position
    movement = b.position - a.position
    if movement @ course <= EPS or not clear_segment(layout, a.position, b.position):
        return []

    sight_a, sight_b = graph.sight(source), graph.sight(target)
    walls_a = np.unique(sight_a.wall_ids[sight_a.wall_ids >= 0])
    common = np.isin(sight_b.wall_ids, walls_a)
    shared_walls = np.unique(sight_b.wall_ids[common])
    wall_fraction = float(common.sum()) / RAY_COUNT
    strong = len(shared_walls) >= 2 and wall_fraction >= MIN_SHARED_RAY_FRACTION
    floors = sight_a.cells & sight_b.cells
    if not strong and not floors:
        return []

    points = sight_a.wall_points[np.isin(sight_a.wall_ids, shared_walls)]
    points = points[layout.horizontal_visibility(b, points)] if len(points) else points
    if not len(points):
        points = np.asarray(sorted(floors), dtype=float).reshape(-1, 2) + 0.5
        points = points[layout.horizontal_visibility(a, points) & layout.horizontal_visibility(b, points)]
    if not len(points):
        return []

    forward, right = a.basis
    offset = points - a.position
    depth = float(np.median(offset @ forward))
    aim = points[np.argmin(np.abs(offset @ forward - depth) + 0.1 * np.abs(offset @ right))]
    sideways = depth * math.tan(math.radians(SUPPORT_LATERAL_ANGLE))
    options = []
    for along in (SUPPORT_FORWARD, -SUPPORT_FORWARD):
        for across in (-sideways, sideways):
            center = a.position + along * forward + across * right
            if not layout.eligible(center) or not clear_segment(layout, a.position, center):
                continue
            heading = math.degrees(math.atan2(aim[1] - center[1], aim[0] - center[0]))
            delta = float(np.clip(yaw_difference(heading, a.yaw), -SUPPORT_YAW_LIMIT, SUPPORT_YAW_LIMIT))
            c = Pose(*center, a.yaw + delta)
            visible = layout.horizontal_visibility(c, points)
            overlap = float(visible.mean())
            if overlap < MIN_SUPPORT_OVERLAP:
                continue
            ray_a = offset[visible]
            ray_c = points[visible] - center
            cosines = (ray_a * ray_c).sum(axis=1) / (np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_c, axis=1))
            angle = float(np.median(np.degrees(np.arccos(np.clip(np.abs(cosines), 0, 1)))))
            support = graph.register(c)
            if support in (source, target):
                continue
            geometry = (
                float(strong), wall_fraction, len(shared_walls),
                len(floors) / min(len(sight_a.cells), len(sight_b.cells)),
                float(np.linalg.norm(movement)), abs(yaw_difference(b.yaw, a.yaw)),
                abs(yaw_difference(b.yaw, layout.anchors[index + 1].yaw)),
                overlap, angle, along, abs(across), abs(delta), layout.clearance(center),
            )
            options.append(Link(source, target, support, geometry))
    return options


def build_graph(layout):
    graph = CandidateGraph(layout)
    graph.layers = tuple(main_layer(graph, anchor, index == 0) for index, anchor in enumerate(layout.anchors))
    reachable = set(graph.layers[-1])
    outgoing = []
    for index in reversed(range(len(graph.layers) - 1)):
        edges = {}
        for source in graph.layers[index]:
            options = [link for target in graph.layers[index + 1] if target in reachable
                       for link in link_options(graph, index, source, target)]
            if options:
                edges[source] = tuple(options)
        outgoing.append(edges)
        reachable = set(edges)
    graph.outgoing = tuple(reversed(outgoing))
    return graph


def visible_footprint(graph, poses):
    floors, walls = set(), set()
    for pose in poses:
        sight = graph.sight(pose)
        floors.update(sight.cells)
        walls.update(int(wall) for wall in sight.wall_ids if wall >= 0)
    return floors, walls


def features_for(graph, link, selected, index, footprint=None):
    before_floor, before_walls = visible_footprint(graph, selected) if footprint is None else footprint
    added = {link.target, link.support} - selected
    add_floor, add_walls = visible_footprint(graph, added)
    return (*link.geometry,
            len((add_floor - before_floor) & graph.route_cells) / len(graph.route_cells),
            len(add_walls - before_walls) / len(graph.layout.walls),
            (index + 1) / len(graph.outgoing), len(added))


def geometric_scores(features):
    """Favor strong wall links, route coverage and the prescribed support geometry."""
    columns = {name: features[:, index] for index, name in enumerate(FEATURES)}
    angle = columns["support_triangulation_angle"]
    preferred = (angle >= SUPPORT_ANGLE[0]) & (angle <= SUPPORT_ANGLE[1])
    return np.column_stack((
        columns["wall_link"], columns["new_route_cells"],
        columns["shared_wall_rays"], preferred, columns["support_overlap"],
        columns["support_lateral"], -columns["support_yaw_change"],
        -columns["main_heading_error"], columns["new_wall_segments"],
    ))


def select_plan(graph, score, beam_width, total_budget=None):
    """Search map estimates only. The budget counts physical poses by their canonical IDs."""
    budget = graph.layout.total_budget if total_budget is None else total_budget
    states = [(None, Plan((pose,), (), frozenset({pose}))) for pose in graph.layers[0]]
    for step, edges in enumerate(graph.outgoing):
        expansions, values = [], []
        remaining = len(graph.outgoing) - step - 1
        for previous_score, plan in states:
            footprint = visible_footprint(graph, plan.poses)
            for link in edges.get(plan.main[-1], ()):
                poses = plan.poses | {link.target, link.support}
                if link.target in plan.main or not len(poses) <= budget <= len(poses) + 2 * remaining:
                    continue
                expansions.append((previous_score, plan, link, poses))
                values.append(features_for(graph, link, plan.poses, step, footprint))
        if not expansions:
            return None
        ranked = []
        for (previous_score, plan, link, poses), local_score in zip(expansions, score(np.asarray(values))):
            cumulative = local_score if previous_score is None else previous_score + local_score
            ranked.append((cumulative, plan, link, poses))
        ranked.sort(key=lambda value: tuple(value[0]), reverse=True)
        states = [(cumulative, Plan((*plan.main, link.target), (*plan.links, link), poses))
                  for cumulative, plan, link, poses in ranked[:beam_width]]
    return states[0][1]


def plan_contexts(plan):
    selected = frozenset({plan.main[0]})
    for index, link in enumerate(plan.links):
        yield index, link, selected
        selected = selected | {link.target, link.support}

"""Connected walking tours through the coarse site plan, including offshore land."""

from collections import deque

import numpy as np

from . import harbor_map_patrol as patrol
from . import harbor_outline_world as outline


def segment(layout, a, b):
    start = np.asarray(a, float)
    delta = np.asarray(b) - start
    n = max(1, int(np.ceil(np.linalg.norm(delta) / 0.15)))
    return all(patrol.navigable(layout, *(start + t * delta)) for t in np.linspace(0, 1, n + 1))


def routes(plan, sites=None):
    authored, points, _ = patrol.stations(plan)
    authored_order = sites is None
    sites = authored if sites is None else sites
    layout = outline.outline(plan)
    grid = {tuple(p) for p in points}
    neighbors = {}
    for x, z in sorted(grid):
        around = ((x + 1, z), (x, z + 1), (x - 1, z), (x, z - 1))
        neighbors[x, z] = [b for b in around if b in grid and segment(layout, (x, z), b)]
    nodes = []
    for _, pose in sites:
        options = sorted(grid, key=lambda p: ((p[0] - pose[0]) ** 2 + (p[1] - pose[1]) ** 2, p))
        nodes.append(next(p for p in options if segment(layout, pose[:2], p)))

    def bfs(a):
        prev = {a: None}
        dist = {a: 0}
        todo = deque([a])
        while todo:
            node = todo.popleft()
            for nxt in neighbors[node]:
                if nxt in prev:
                    continue
                prev[nxt] = node
                dist[nxt] = dist[node] + 1
                todo.append(nxt)
        return prev, dist

    remaining = set(range(len(sites)))
    output = []
    while remaining:
        idx = min(remaining)
        path = [[0.0, *sites[idx][1]]]
        labels = [sites[idx][0]]
        seconds = [0.0]
        remaining.remove(idx)

        def add(p, elapsed, path=path):
            path.append([round(path[-1][0] + max(elapsed, 0.08), 3), *p])

        while True:
            prev, dist = bfs(nodes[idx])
            accessible = [j for j in sorted(remaining) if nodes[j] in prev]
            if not accessible:
                break
            if authored_order:
                j = min(accessible, key=lambda k: (0 if k < 7 else 1, k if k < 7 else dist[nodes[k]], k))
            else:
                j = min(accessible, key=lambda k: (dist[nodes[k]], k))
            rev = []
            point = nodes[j]
            while point is not None:
                rev.append(point)
                point = prev[point]
            raw = [sites[idx][1][:2], *reversed(rev), sites[j][1][:2]]
            active = 0
            while active < len(raw) - 1:
                nxt = next(k for k in range(len(raw) - 1, active, -1) if segment(layout, raw[active], raw[k]))
                a, b = np.array(raw[active]), np.array(raw[nxt])
                length = np.linalg.norm(b - a)
                if length > 0.01:
                    yaw = patrol.look(a, b)
                    turn = abs((yaw - path[-1][3] + 180) % 360 - 180)
                    if turn > 0.1:
                        add([*a, yaw], turn / 90)
                    add([*b, yaw], length / 2)
                active = nxt
            goal = sites[j][1]
            turn = abs((goal[2] - path[-1][3] + 180) % 360 - 180)
            add(goal, turn / 90)
            seconds.append(path[-1][0])
            labels.append(sites[j][0])
            remaining.remove(j)
            idx = j
        output.append({"path": path, "visits": labels, "visit_seconds": seconds})
    assert sum(len(t["visits"]) for t in output) == len(sites)
    return output


def interpolate(path, time):
    ts = [p[0] for p in path]
    i = min(len(path) - 1, max(1, int(np.searchsorted(ts, time, side="right"))))
    t, x, z, yaw = path[i - 1]
    end, nx, nz, nyaw = path[i]
    f = np.clip((time - t) / (end - t), 0, 1)
    return [
        x + f * (nx - x),
        z + f * (nz - z),
        (yaw + f * f * (3 - 2 * f) * ((nyaw - yaw + 180) % 360 - 180)) % 360,
    ]

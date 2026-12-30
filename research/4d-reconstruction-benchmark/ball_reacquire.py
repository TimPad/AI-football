"""Search for a new flight when the old path continues through an occlusion.
Require agreement between local crop detectors and a later reacquisition."""

import numpy as np
from ball_flight import LENGTH, RADIUS, WIDTH, flight, norm, project
from scipy.optimize import least_squares


def coherent_groups(pred, st, primary, second, fps):
    high = []
    common = {}
    for i, ls in primary.items():
        if not st[i]:
            continue
        for row in ls:
            if row[2] < 0.36:
                continue
            for other in second.get(i, []):
                if other[2] < 0.24 or norm(row[:2] - other[:2]) > 10:
                    continue
                center = (row[:2] + other[:2]) * 0.5
                common.setdefault(i, []).append(center)
                off = center - pred[i]
                if -260 < off[1] < -60 and abs(off[0]) < 200:
                    high.append(i)
    for group in np.split(np.unique(high), np.flatnonzero(np.diff(np.unique(high)) > 0.29 * fps) + 1):
        if len(group) < 5:
            continue
        uv = np.array([common[i][0] for i in group])
        if norm(np.ptp(uv, axis=0)) < 45:
            continue
        successors = [
            i
            for i in common
            if group[-1] < i < group[-1] + 0.67 * fps and any(q[1] > pred[i, 1] + 38 for q in common[i])
        ]
        if not successors:
            continue
        tail = max(successors)
        if tail - group[0] < fps * 0.5:
            continue
        yield int(group[0]), tail, common


def ground_point(P, point):
    L = P[:2] - P[2, None, :] * np.asarray(point)[:, None]
    return np.r_[np.linalg.solve(L[:, :2], -L[:, 3] - RADIUS * L[:, 2]), RADIUS]


def model(z, start, a, b, c, fps):
    dx, dy, z0, x1, y1, g, g2 = z
    ends = np.array([start[0] + dx, start[1] + dy, z0])
    path = np.zeros((c - a + 1, 3))
    path[0] = ends
    path[b - a] = [x1, y1, RADIUS]
    path[-1] = start[3:]
    path[: b - a + 1] = flight(path, 0, b - a, g, 0.06, fps)
    path[b - a :] = flight(path, b - a, c - a, g2, 0.04, fps)
    return path


def fit_lob(x, st, p, d, fps, obs, second, dup):
    pred = project(p, x)
    options = []
    for head, tail, common in coherent_groups(pred, st, obs, second, fps):
        after = np.arange(tail + round(0.46 * fps), min(len(x), tail + round(1.3 * fps)))
        land = after[(d[after] < 0.27) & (st[after] == 2) & (x[after, 2] < 0.19)]
        if not len(land):
            continue
        c = int(land[0])
        if not (np.all(st[head:c] > 0) and max(x[head:c, 2]) < 0.36 and np.mean(st[head:c] == 1) > 0.45):
            continue
        # The old solution may have followed an object in the goal while
        # the ball stayed in play. Do not edit sustained scored shots.
        if x[c, 0] < 0.35 or x[c, 0] > LENGTH - 0.35:
            continue
        ending = max(common[tail], key=lambda q: q[1])
        paired = {i: max(pts, key=lambda v: abs(v[1] - pred[i, 1])) for i, pts in common.items() if head <= i <= tail}
        if len(paired) < 9:
            continue
        times = np.array(sorted(paired))
        measured = np.array([paired[i] for i in times])
        for a in range(max(4, head - round(0.55 * fps)), head - round(0.12 * fps)):
            if st[a] != 1 or d[a] > 0.45 or not np.all(st[a - 3 : a + 1] == 1) or x[a, 2] > 0.23:
                continue
            for b in range(tail, min(tail + round(0.24 * fps), c - 5)):
                if not (0.45 < (c - b) / (b - a) < 0.84):
                    continue
                # A partially hidden bounce may come a few frames after the
                # last high-confidence observation. Extrapolate down initially.
                end = ground_point(p[b], ending + [0, (b - tail) * 24])
                if not (0.1 <= end[0] <= LENGTH - 0.1 and 0.1 <= end[1] <= WIDTH - 0.1):
                    continue
                args = (np.r_[x[a], x[c]], a, b, c, fps)

                def loss(z, args=args, ix=times, points=measured):
                    path = model(z, *args)
                    e = project(p[ix], path[ix - args[1]]) - points
                    n = args[2] - args[1]
                    roll = (path[n, :2] - path[0, :2]) * fps / n
                    bounce = (path[-1, :2] - path[n, :2]) * fps / (len(path) - 1 - n)
                    return np.r_[
                        e.ravel(),
                        z[:2] * 28,
                        (z[2] - RADIUS) * 13,
                        (z[5] - 0.97) * 95,
                        (z[6] - 0.95) * 95,
                        (bounce - 0.8 * roll) * 10,
                    ]

                initial = [0, 0, 0.15, *end[:2], 0.97, 0.95]
                opt = least_squares(
                    loss,
                    initial,
                    bounds=(
                        [-0.7, -0.7, RADIUS, 0.1, 0.1, 0.92, 0.88],
                        [0.7, 0.7, 0.48, LENGTH - 0.1, WIDTH - 0.1, 1.08, 1.08],
                    ),
                    loss='soft_l1',
                    f_scale=10,
                    max_nfev=24,
                )
                path = model(opt.x, *args)
                projected = project(p[a : c + 1], path)
                e = norm(projected[times - a] - measured)
                if np.median(e) > 13 or np.quantile(e, 0.9) > 22:
                    continue
                if norm(path[b - a, :2] - path[0, :2]) < 2 or np.max(norm(np.diff(path, axis=0))) * fps > 23:
                    continue
                # Look for weaker, independent evidence of the post-bounce
                # track, including low-confidence glimpses behind a player.
                evidence = []
                for i in range(head, c):
                    rows = [*obs.get(i, []), *second.get(i, [])]
                    if not rows or dup[i]:
                        continue
                    point = min(rows, key=lambda q: norm(q[:2] - projected[i - a]))
                    residual = norm(point[:2] - projected[i - a])
                    if residual < 24:
                        evidence.append([int(i), *map(float, point[:3]), float(residual)])
                post = [v for v in evidence if b + 1 < v[0] < c - 2]
                if len(post) < 3 or len(evidence) < 13:
                    continue
                change = norm(loss(opt.x)[-2:]) / 10
                cost = (
                    np.median(e)
                    + 0.25 * np.quantile(e, 0.9)
                    + norm(opt.x[:2]) * 3
                    + 0.4 * opt.x[2]
                    - 1.1 * len(post)
                    + 2 * d[a]
                    + 2 * change
                )
                options.append(
                    (
                        cost,
                        dict(
                            a=a,
                            b=b,
                            c=c,
                            params=opt.x.tolist(),
                            points=evidence,
                            paired=times.tolist(),
                            paired_error=float(np.median(e)),
                        ),
                        path,
                    )
                )
    if not options:
        return x.copy(), []
    _, event, q = min(options, key=lambda row: row[0])
    a, b, c = event['a'], event['b'], event['c']
    y = x.copy()
    # Meet the previous dribble smoothly within its unobserved frames.
    start = max(a - round(0.4 * fps), 0)
    while start < a - 1 and np.any(st[start + 1 : a] != 1):
        start += 1
    t = np.linspace(0, 1, a - start + 1)[:, None]
    y[start : a + 1, :2] += (q[0, :2] - x[a, :2]) * t**1.5
    y[start : a + 1, 2:] += (q[0, 2] - x[a, 2]) * t * t * (3 - 2 * t)
    y[a : c + 1] = q
    event.update(
        kind='reacquired', peak=float(max(y[a : b + 1, 2])), bounce_peak=float(max(y[b : c + 1, 2])), start=start
    )
    return y, [event]

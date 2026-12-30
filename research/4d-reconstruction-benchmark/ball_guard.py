"""Prevent false corners and retest crowded contacts on the final skin."""

import numpy as np
from ball_benchmark import turn
from ball_flight import RADIUS, norm, project
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize


def separate(x, y, st, cam, initial, final):
    """Adjust constrained samples where multiple feet compete for the same ball."""
    old = initial.closest(x)[0]
    gap = final.closest(y)[0]
    bad = (gap < -0.004) | ((old < 0.015) & (gap > 0.018))
    key = np.unique(final.t[bad])
    z = y.copy()
    for i in key:
        rows = np.flatnonzero((final.t == i) & (old < 0.38))
        if not len(rows):
            continue
        clouds = final.vertices[rows]
        near = old[rows] < 0.015
        below = (old[rows] >= 0.02) & (gap[rows] > 0.02)
        lower = np.where(below, 0.015, 0.001)
        upper = np.where(near, 0.016, 2.0)
        point = y[i]
        uv = project(cam[i], point)

        def constraint(p, clouds=clouds, lower=lower, upper=upper):
            d = norm(p - clouds).min(1) - RADIUS
            return np.r_[d - lower, upper - d]

        def objective(p, point=point, uv=uv, i=i):
            return 500 * np.sum((p - point) ** 2) + 0.007 * (1 + 3 * (st[i] == 2)) * np.sum(
                (project(cam[i], p) - uv) ** 2
            )

        b = np.column_stack((point - 0.084, point + 0.084))
        b[2] = [max(RADIUS, point[2] - 0.032), max(point[2] + 0.025, RADIUS + 0.025)]
        best = 1.0e6
        for direction in [
            [0.0, 0.0, 0.0],
            [0.035, 0.0, 0.0],
            [-0.035, 0.0, 0.0],
            [0.0, 0.035, 0.0],
            [0.0, -0.035, 0.0],
        ]:
            p = minimize(
                objective,
                point + direction,
                bounds=b,
                constraints=dict(type='ineq', fun=constraint),
                method='SLSQP',
                options={'maxiter': 18, 'ftol': 0.00001},
            )
            if constraint(p.x).min() >= -0.0005 and p.fun < best and norm(p.x - x[i]) < 0.185:
                z[i] = p.x
                best = p.fun
                if best < 0.12:
                    break
    return z


def free_motion(x, y, st, gap, fps):
    """Suppress new reversals on a rolling interval away from the boot. Fade the correction at its edges."""
    v = norm(np.diff(x[:, :2], axis=0)) * fps
    moving = (st > 0) & (x[:, 2] < 0.26)
    triple = moving[2:] & moving[1:-1] & moving[:-2] & (v[:-1] > 0.95) & (v[1:] > 0.95)
    open_play = triple & (gap[1:-1] > 0.12)
    previous = turn(x)

    def reversals(r):
        return (r[1:] * r[:-1] < 0) & (np.minimum(abs(r[1:]), abs(r[:-1])) > 5)

    scale = np.ones(len(x))
    impulse = maximum_filter1d((gap < 0.25).astype(float), 5)
    for _ in range(10):
        theta = turn(x + (y - x) * scale[:, None])
        sharp = (abs(theta) > 20) & (abs(previous) <= 20) & open_play
        zig = reversals(theta) & ~reversals(previous) & (open_play[1:] | open_play[:-1])
        bad = np.r_[False, sharp, False]
        bad[1:-2] |= zig
        bad[2:-1] |= zig
        if not bad.any():
            break
        soft = maximum_filter1d(bad.astype(float), 5)
        strength = np.where(impulse > 0.0, 0.0, soft)
        scale *= 1.0 - 0.75 * strength
        scale[scale < 0.008] = 0.0
    return x + (y - x) * scale[:, None]


def refine_intervals(x, y, st, cam, initial, final, events, fps):
    """Refine the whole interval at once where endpoint and swept constraints compete."""
    from ball_flight import runs
    from ball_sweep import chord, sweep

    old, _ = initial.closest(x)
    seek = np.zeros(len(old), bool)
    seek[list(events.values())] = True
    gap, _ = final.closest(y)
    si, sj, dist, _, _ = sweep(final, y)
    original = sweep(initial, x)[2]
    frame = final.t
    z = y.copy()
    conflict = (gap < -0.004) | ((old < 0.015) & (gap > 0.018))
    bad = np.zeros(len(x), bool)
    bad[frame[conflict]] = True
    bad[frame[si[dist < -0.004]]] = True
    bad[frame[sj[dist < -0.004]]] = True

    def window(a, b):
        rows = np.flatnonzero((frame >= a) & (frame < b) & ((old < 0.45) | (gap < 0.24)))
        supports = np.flatnonzero((frame[si] >= a) & (frame[sj] < b) & ((dist < 0.24) | (original < 0.18)))
        if not len(rows) or not len(supports):
            return
        jt = frame[rows] - a
        u, v = si[supports], sj[supports]
        ta, tb = frame[u] - a, frame[v] - a
        n = b - a
        eye = np.eye(n)
        # Match the changes in velocity of the input. Padding returns
        # the correction from both sides of this optimization window.
        diff = np.diff(np.pad(eye, ((2, 2), (0, 0))), 2, axis=0)
        base = x[a:b]
        target = y[a:b]
        ref = project(cam[a:b], target)
        depth = (cam[a:b, 2, :3] * target).sum(1) + cam[a:b, 2, 3]
        jac = (cam[a:b, :2, :3] - ref[:, :, None] * cam[a:b, 2:3, :3]) / depth[:, None, None]
        metric = (
            np.eye(3) * 9.0 + np.einsum('tki,tkj->tij', jac, jac) * np.where(st[a:b] == 2, 0.004, 0.0006)[:, None, None]
        )
        padded = np.nan_to_num((y - x)[np.clip(np.arange(a - 2, b + 2), 0, len(x) - 1)])
        padded[2:-2] = 0.0
        offset = np.diff(padded, 2, axis=0)
        metric[:, 2, 2] += 34 * (base[:, 2] < 0.15)
        penalty = 30.0 * (fps / 25) ** 4

        def objective(q):
            p = q.reshape(n, 3)
            error = p - target
            linear = np.einsum('tij,tj->ti', metric, error)
            smooth = diff @ (p - base) + offset
            return float((linear * error).sum() + penalty * (smooth * smooth).sum()), 2.0 * (
                linear + penalty * diff.T @ smooth
            ).ravel()

        touch = (old[rows] < 0.015) | seek[rows]
        ids = np.flatnonzero(touch)
        low = np.where((old[rows] > 0.02) & ~touch & (gap[rows] > 0.015), 0.012, 0.0003)
        idx = np.arange(len(jt))
        cloud = final.vertices[rows]
        left = final.vertices[u]
        right = final.vertices[v]
        first = eye[jt]
        second = eye[ta]
        third = eye[tb]

        def cons(q):
            p = q.reshape(n, 3)
            d = p[jt, None] - cloud
            length = norm(d)
            col = length.argmin(1)
            near = length[idx, col]
            delta = near - RADIUS
            grad = (first[:, :, None] * (d[idx, col] / near[:, None].clip(0.0001))[:, None]).reshape(-1, 3 * n)
            sep, phase, normal = chord(p[ta, None] - left, p[tb, None] - right)
            slope = ((second * (1 - phase[:, None]) + third * phase[:, None])[:, :, None] * normal[:, None]).reshape(
                -1, 3 * n
            )
            return np.r_[delta - low, 0.017 - delta[ids], sep - 0.0003], np.vstack([grad, -grad[ids], slope])

        # Permit small residual intersections only on previously unresolved
        # intervals. A stable contact is not discarded to fit a chord.
        def fit(q, weight):
            cost, grad = objective(q)
            c, j = cons(q)
            violation = np.minimum(c, 0.0)
            return cost + np.sum(weight * violation**2), grad + 2.0 * ((weight * violation) @ j)

        bounds = np.stack((target - 0.083, target + 0.083), axis=2)
        bounds[:, 2, 0] = np.maximum(bounds[:, 2, 0], RADIUS)
        bounds[:, 2, 1] = np.maximum(target[:, 2], np.minimum(bounds[:, 2, 1], base[:, 2] + 0.051))
        q0 = target.ravel()
        scale = np.r_[np.full(len(rows) + len(ids), 1.0e4), np.where(original[supports] >= -0.005, 1.0e4, 1.8e3)]
        for factor in (0.08, 1.0):
            res = minimize(
                fit,
                q0,
                args=(factor * scale,),
                method='L-BFGS-B',
                jac=True,
                bounds=bounds.reshape(-1, 2),
                options={'maxiter': 45, 'ftol': 1.0e-10},
            )
            q0 = res.x
        c, _ = cons(q0)
        violations = c[len(rows) + len(ids) :]
        if (c[: len(rows) + len(ids)] < -0.0025).any():
            return
        if ((violations < -0.0045) & (original[supports] >= -0.005)).any():
            return
        if np.sum(violations < -0.005) > np.sum(dist[supports] < -0.005):
            return
        z[a:b] = q0.reshape(-1, 3)

    for a, b in runs(maximum_filter1d(bad, 7) & (st > 0)):
        window(a, b)
    return z

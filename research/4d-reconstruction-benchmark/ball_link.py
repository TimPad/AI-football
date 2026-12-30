"""Shared contact evidence for foot and ball, in pitch XYZ (Z up)."""

from dataclasses import dataclass

import numpy as np
from ball_flight import RADIUS, norm, runs
from kit_load_step import cloud
from kit_motion import segments
from scipy.ndimage import maximum_filter1d

ORDER = [0, 2, 1]
LABELS = ('roll', 'carry', 'kick', 'flight', 'bounce', 'deflect')


@dataclass
class Shoes:
    t: np.ndarray
    pose: np.ndarray
    side: np.ndarray
    track: np.ndarray
    vertices: np.ndarray
    velocity: np.ndarray
    spans: dict

    def closest(self, ball, shift=None):
        d = ball[self.t, None] - self.vertices
        if shift is not None:
            d -= shift[:, None]
        length = norm(d)
        row = np.arange(len(d))
        i = np.argmin(length, axis=1)
        gap = length[row, i]
        axis = d[row, i] / np.maximum(gap, 0.0001)[:, None]
        return gap - RADIUS, axis

    def nearest(self, ball):
        gap, _ = self.closest(ball)
        close = np.full(len(ball), np.inf)
        np.minimum.at(close, self.t, gap)
        chosen = np.full(len(ball), -1)
        live = gap == close[self.t]
        chosen[self.t[live]] = np.flatnonzero(live)
        return close, chosen


def shoes(m, w, ball, fps, model, mesh, reference=None, *, radius=1.12):
    n = len(m)
    near = []
    spans = {}
    velocity = np.zeros((n, 2, 3))
    for k, g in enumerate(segments(m, w)):
        for i in g:
            spans[int(i)] = g
        if len(g) >= 2:
            for s in (0, 1):
                velocity[g, s] = np.gradient(w[g, 4 * s, :, 3], axis=0) * fps
    for s in (0, 1):
        p = (w if reference is None else reference)[:, 1 + 4 * s, :, 3][:, ORDER]
        near.append(np.flatnonzero(norm(p - ball[m[:, 0]]) < radius))
    pose = np.concatenate(near)
    side = np.repeat([0, 1], list(map(len, near)))
    # Pad the shorter mesh with copies of a genuine vertex.
    clouds = [cloud(w[ix], 1 + 4 * s, model, mesh, np.zeros((len(ix), 3))) for s, ix in enumerate(near) if len(ix)]
    width = max((v.shape[1] for v in clouds), default=1)
    points = (
        np.concatenate([np.pad(v, ((0, 0), (0, width - v.shape[1]), (0, 0)), mode='edge') for v in clouds])
        if clouds
        else np.empty((0, 1, 3))
    )
    return Shoes(m[pose, 0], pose, side, m[pose, 2], points[:, :, ORDER], velocity[pose, side][:, ORDER], spans)


def kinematics(x, fps):
    v = np.diff(x, axis=0) * fps
    start = np.vstack((v[:1], v))
    end = np.vstack((v, v[-1:]))
    start[~np.isfinite(start).all(1)] = 0.0
    end[~np.isfinite(end).all(1)] = 0.0
    return start, end, norm(end - start)


def decode(emission, transition):
    n = len(emission)
    score = emission[0].copy()
    prev = np.zeros_like(emission, dtype=int)
    for i in range(1, n):
        cost = score[:, None] + transition
        prev[i] = cost.argmin(0)
        score = cost.min(0) + emission[i]
    path = np.empty(n, int)
    path[-1] = score.argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = prev[i, path[i]]
    return path


def infer(x, st, boots, fps):
    """Marginalize short occlusions in physical time. Visibility is an independent flag."""
    gap, index = boots.nearest(x)
    before, after, impulse = kinematics(x, fps)
    speed = norm(after)
    out = np.full(len(x), 'missing', dtype='<U8')
    tr = np.array(
        [
            [0, 0.9, 0.45, 2.0, 2.0, 0.7],
            [0.9, 0, 0.25, 2.0, 1.5, 0.4],
            [0.3, 0.3, 1.0, 0.1, 1.0, 1.0],
            [2.0, 2.0, 0.6, 0, 0.12, 0.6],
            [0.4, 1.0, 1.0, 0.1, 1.0, 1.0],
            [0.3, 0.4, 0.9, 0.3, 0.6, 1.0],
        ]
    )
    for a, b in runs((st > 0) & np.isfinite(x).all(1)):
        z = x[a:b, 2]
        dz = before[a:b, 2]
        low = (np.maximum(0, z - 0.16) / 0.095).clip(0, 5)
        near = np.clip((0.27 - gap[a:b]) / 0.22, 0, 1)
        force = np.clip((impulse[a:b] - 0.6) / 2.45, 0, 1)
        reflection = np.clip(-dz / 1.35, 0, 1) * np.clip(after[a:b, 2] / 0.87, 0, 1)
        flying = np.clip((z - 0.125) / 0.10, 0, 1)
        slow = np.clip((6 - speed[a:b]) / 4, 0, 1)
        launch = np.clip((speed[a:b] - 1.5) / 4, 0, 1)
        costs = np.column_stack(
            (
                low + 1.6 * near * slow + 2.6 * force,
                1.65 * (1 - near) + 0.9 * (1 - slow) + low * 0.4 + 1.4 * force,
                3.2 - 2.6 * force - 1.6 * near - 0.42 * launch,
                2.2 * (1 - flying) + 1.4 * force,
                2.1 - 3.1 * reflection + low,
                2.4 - 2.9 * force + 0.7 * near,
            )
        )
        out[a:b] = np.array(LABELS)[decode(costs, tr)]
    # A kick may lie between frames. Search a small neighbourhood of its
    # change of momentum for a unique plausible boot, including traps.
    strikes = {}
    peaks = (impulse >= maximum_filter1d(impulse, 5)) & (impulse >= 2.0) & (st > 0)
    for t in np.flatnonzero(peaks):
        if t < 2 or t >= len(x) - 2 or not (st[t - 2 : t + 3] > 0).all() or out[t] == 'bounce':
            continue
        ii = np.flatnonzero((abs(boots.t - t) <= 1) & (gap[boots.t] < 0.24))
        ii = ii[index[boots.t[ii]] == ii]
        if not len(ii):
            continue
        rel = boots.velocity[ii] - before[t]
        align = (rel @ (after[t] - before[t])) / np.maximum(0.01, norm(rel) * impulse[t])
        cost = np.maximum(gap[boots.t[ii]], 0.0) + 0.046 * abs(boots.t[ii] - t) + 0.026 * (1 - align)
        j = ii[cost.argmin()]
        at = boots.t[j]
        if gap[at] > 0.12 and (impulse[t] < 4.0 or align[cost.argmin()] < 0.15):
            continue
        if gap[at] > 0.065 and impulse[t] < 2.7:
            continue
        if abs(x[at, 2] - RADIUS) > 0.28 or norm(before[t]) + norm(after[t]) < 2.8:
            continue
        strikes[int(at)] = int(j)
        out[at] = 'kick' if speed[t] >= norm(before[t]) else 'deflect'
    return out, strikes, gap


def disambiguate(x, cam, boots, strikes, mode, fps):
    """Do not pull the ball to a passive bystander behind an overlapping kick."""
    from ball_flight import project

    before, after, impulse = kinematics(x, fps)
    chosen = {}
    ambiguous = []
    for t, j in strikes.items():
        peak = t - 1 + int(np.argmax(impulse[t - 1 : t + 2]))
        others = np.flatnonzero((boots.t == t) & (boots.track != boots.track[j]))
        if len(others) and impulse[peak] > 3.0 and norm(after[peak]) > norm(before[peak]) + 1.0:
            ids = np.r_[j, others]
            p = project(cam[t], x[t])
            motion = project(cam[t], x[t] + (after[peak] - before[peak]) / fps) - p
            step = project(cam[t], x[t] + boots.velocity[ids] / fps) - p
            strength = step @ motion / max(norm(motion), 0.001)
            distance = norm(project(cam[t], boots.vertices[ids]) - p).min(1)
            size = max(5.0, norm(project(cam[t], x[t] + [0.0, 0.0, 0.21]) - p))
            competitors = (distance < 2.1 * size) & (strength > 0.11 * size) & (strength > strength[0] + 0.2 * size)
            if strength[0] < 0.05 * size and competitors[1:].any():
                ambiguous.append(
                    dict(
                        frame=t,
                        near=int(boots.track[j]),
                        alternatives=boots.track[ids[competitors]].astype(int).tolist(),
                    )
                )
                mode[t] = 'unclear'
                continue
        chosen[t] = j
    return chosen, ambiguous

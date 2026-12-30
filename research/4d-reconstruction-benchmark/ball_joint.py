"""Coupled sparse adjustment of ball and foot tracks. All displacements use pitch XYZ, Z up."""

from dataclasses import dataclass

import numpy as np
from ball_flight import RADIUS, G, norm, project
from ball_link import ORDER
from ball_sweep import chord, sweep
from kit_axis import reposition
from kit_balance import shoe
from kit_load_step import safe_pose
from kit_motion import unit
from kit_stride import patch_data
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


class Terms:
    """Residuals on scalar components of 3D offsets."""

    def __init__(self, n):
        self.n = n
        self.i = []
        self.j = []
        self.values = []
        self.y = []
        self.rows = 0

    def add(self, idx, coef, goal, weight):
        shape = idx.shape[:-1]
        wt = np.broadcast_to(weight, shape).ravel()
        active = wt > 1.0e-10
        if not active.any():
            return
        columns = idx.reshape(-1, idx.shape[-1])[active]
        mat = np.broadcast_to(coef, idx.shape).reshape(-1, idx.shape[-1])[active]
        root = np.sqrt(wt[active])
        count = len(root)
        self.i.append(np.repeat(np.arange(count) + self.rows, idx.shape[-1]))
        self.j.append(columns.ravel())
        self.values.append((mat * root[:, None]).ravel())
        self.y.append(np.broadcast_to(goal, shape).ravel()[active] * root)
        self.rows += count

    def point(self, idx, goal, weight):
        self.add(idx[..., None], 1.0, goal, weight)

    def smooth(self, idx, k, weight, goal=0.0):
        blocks = np.stack([idx[i : len(idx) - k + i] for i in range(k + 1)], axis=-1)
        self.add(blocks, np.array([-1.0, 1.0]) if k == 1 else np.array([1.0, -2.0, 1.0]), goal, weight)

    def system(self):
        a = coo_matrix(
            (np.concatenate(self.values), (np.concatenate(self.i), np.concatenate(self.j))), shape=(self.rows, self.n)
        ).tocsr()
        return (a.T @ a).tocsc(), a.T @ np.concatenate(self.y)


@dataclass
class Leg:
    g: np.ndarray
    side: int
    idx: np.ndarray
    height: np.ndarray
    fixed: np.ndarray


def leg_terms(w, boots, selected, model, pair, fps, first):
    legs = []
    mapping = np.full((len(w), 2, 3), -1)
    for row in selected:
        k = boots.pose[row]
        s = boots.side[row]
        if mapping[k, s, 0] >= 0:
            continue
        g = boots.spans[k]
        idx = np.arange(first, first + 3 * len(g)).reshape(-1, 3)
        first += 3 * len(g)
        mapping[g, s] = idx
        mesh = shoe(w[g][:, model.bones] @ model.inv, pair[s])
        height = mesh[:, 1].min(1)
        _, h, step = patch_data(mesh)
        fixed = (h <= 0.023) & (norm(step) * fps <= 0.7)
        legs.append(Leg(g, s, idx, height, fixed))
    return legs, mapping[boots.pose, boots.side], first


def targets(x, cam, uv, st, mode, extra):
    """Suppress spurious observations. A rescan alone cannot overrule a direct measurement."""
    current = project(cam, x)
    good = (st == 2) & np.isfinite(uv).all(1) & (norm(uv - current) < 16.0)
    weight = good.astype(float)
    obs = np.where(good[:, None], uv, current)
    for i, point, quality in extra:
        if st[i] == 1 and norm(point - current[i]) < 24:
            obs[i] = point
            weight[i] = quality
    # Retain depth while strongly penalizing shifts on the sensor, in pixel units.
    depth = (cam[:, 2, :3] * x).sum(1) + cam[:, 2, 3]
    j = (cam[:, :2, :3] - current[:, :, None] * cam[:, 2:3, :3]) / depth[:, None, None]
    distance = norm(obs - current)
    fraction = np.where(weight < 1, 0.82, 0.62)
    residual = (obs - current) * fraction[:, None]
    return np.nan_to_num(j), np.nan_to_num(residual), weight / (1 + np.nan_to_num(distance / 9) ** 2)


def solve(x, cam, uv, st, w, fps, model, pair, boots, mode, strikes, prior, confidence, extra, sweep_weight=1.0):
    """Sequential linearization of skin-to-ball distance, reach and image constraints."""
    old, axis = boots.closest(x)
    seek = np.zeros(len(old), bool)
    seek[list(strikes.values())] = True
    selected = np.flatnonzero((old < 0.24) | seek)
    n = len(x)
    legs, foot, dim = leg_terms(w, boots, selected, model, pair, fps, 3 * n)
    ball = np.arange(3 * n).reshape(n, 3)
    terms = Terms(dim)
    dt = fps / 25
    mask = st != 0
    position = np.nan_to_num(x)
    j, res, quality = targets(x, cam, uv, st, mode, extra)
    terms.point(ball, 0.0, np.where(mask, 1.0, 1.0e6)[:, None] * np.array([6.0, 6.0, 14.0]))
    terms.point(ball[:, 2], 0.0, np.where(position[:, 2] < 0.145, 95.0, 3.0))
    terms.point(ball, np.nan_to_num(prior - x), confidence[:, None] * 27.0)
    terms.add(np.broadcast_to(ball[:, None], (n, 2, 3)), j, res, 0.009 * quality[:, None])
    # Preserve the measured change of momentum at contact. Free roll is allowed
    # to straighten and airborne intervals tend toward gravitational acceleration.
    free = np.isin(mode, ['roll', 'flight'])
    free = free[1:-1] & free[:-2] & free[2:]
    air = mode[1:-1] == 'flight'
    acc = np.diff(position, 2, axis=0)
    acc[:, 2] += np.where(air, G / fps**2, 0.0)
    correction = np.clip(acc, -0.04, 0.04) * free[:, None]
    terms.smooth(ball, 1, 2.4 * dt**2)
    terms.smooth(ball, 2, np.where(free, 58.0, 11.0)[:, None] * dt**4, -0.54 * correction)
    for leg in legs:
        g, s, idx = leg.g, leg.side, leg.idx
        terms.point(idx, 0.0, np.array([7.0, 7.0, 13.0]))
        terms.point(idx[:, 2], 0.0, np.where(leg.height < 0.035, 2.0e6, 22.0))
        terms.smooth(idx, 1, 3.0 * dt**2 + leg.fixed[:, None] * 2.0e5)
        if len(g) >= 3:
            terms.smooth(idx, 2, 32.0 * dt**4)
        p = w[g, :, :, 3]
        f = 1 + s * 4
        reach = norm(p[:, f] - p[:, f + 1]) + norm(p[:, f + 1] - p[:, f + 2])
        direction = (p[:, f] - p[:, f + 2])[:, ORDER]
        slack = reach - norm(direction)
        terms.add(idx, unit(direction), 0.0, 36.0 * np.clip(1.0 - slack / 0.035, 0, 1))
        terms.point(idx, 0.0, (p[:, 23, 1] < 0.56)[:, None] * 2.0e5)
    matrix, rhs = terms.system()
    value = np.zeros(dim)
    freeboot = foot[:, 0] >= 0
    shift = np.zeros((len(old), 3))
    contact = np.flatnonzero(freeboot)
    ix = np.c_[ball[boots.t[contact]], foot[contact]]
    anchor = np.where(seek, 0.003, np.clip(old, 0.002, 0.013))
    tight = (old < 0.015) | seek
    si, sj, _, _, _ = sweep(boots, x)
    use = freeboot[si] & freeboot[sj]
    si, sj = si[use], sj[use]
    for _ in range(9 if sweep_weight else 8):
        shift[freeboot] = value[foot[freeboot]]
        gap, axis = boots.closest(x + value[ball], shift)
        active = Terms(dim)
        diff = value[ball[boots.t]] - shift
        goal = (diff * axis).sum(1) + anchor - gap
        lower = np.where(old >= 0.02, 0.016, 0.001)
        goal = np.where(tight, goal, goal + lower - anchor)
        impact = np.where(tight, np.where(seek, 750.0, 440.0), np.where(gap < lower, 470.0, 0.0))
        active.add(ix, np.c_[axis[contact], -axis[contact]], goal[contact], impact[contact])
        relative = x[boots.t, None] + diff[:, None] - boots.vertices
        separation, phase, normal = chord(relative[si], relative[sj])
        u = normal * (1 - phase[:, None])
        v = normal * phase[:, None]
        sep = (u * diff[si] + v * diff[sj]).sum(1) - separation + 0.001
        active.add(
            np.c_[ball[boots.t[si]], foot[si], ball[boots.t[sj]], foot[sj]],
            np.c_[u, -u, v, -v],
            sep,
            sweep_weight * 550.0 * (separation < 0.002),
        )
        live = position[:, 2] + value[ball[:, 2]] < RADIUS
        active.point(ball[:, 2], RADIUS - position[:, 2], (live & mask) * 2.0e4)
        for leg in legs:
            ids = leg.idx
            low = leg.height + value[ids[:, 2]] < 0.001
            active.point(ids[:, 2], 0.001 - leg.height, low * 3.0e4)
            f = 1 + leg.side * 4
            p = w[leg.g, :, :, 3]
            direct = (p[:, f] - p[:, f + 2])[:, ORDER]
            a = norm(p[:, f] - p[:, f + 1]) + norm(p[:, f + 1] - p[:, f + 2])
            ray = direct + value[ids]
            bound = np.maximum(norm(direct), a - 0.0002)
            line = unit(ray)
            active.add(ids, line, bound - (direct * line).sum(1), 4500.0 * (norm(ray) > bound))
        if not active.rows:
            value = spsolve(matrix, rhs)
            break
        q, b = active.system()
        update = spsolve(matrix + q, rhs + b)
        value = 0.25 * value + 0.75 * update
    result = x + value[ball]
    result[mask, 2] = np.maximum(result[mask, 2], RADIUS)
    return result, [(leg, value[leg.idx]) for leg in legs]


def pose_update(w, legs, model, pair, fps):
    result = w.copy()
    for leg, shift in legs:
        g, s = leg.g, leg.side
        if len(g) < 4 or norm(shift).max() < 0.0004:
            continue
        f = 1 + 4 * s
        old = result[g]
        base = shoe(old[:, model.bones] @ model.inv, pair[s])
        _, h, step = patch_data(base)
        stable = (h <= 0.02) & (norm(step) * fps <= 0.7)
        shift = shift[:, ORDER]
        shift *= min(1.0, 0.112 / norm(shift).max())
        for alpha in (1.0, 0.72, 0.45, 0.25, 0.12):
            q = old.copy()
            reposition(q, f, shift * alpha)
            q[norm(shift) < 0.00001] = old[norm(shift) < 0.00001]
            if not safe_pose(old, q, f):
                continue
            if norm(q[:, f + 1, :, 3] - old[:, f + 1, :, 3]).max() > 0.09:
                continue
            cloud = shoe(q[:, model.bones] @ model.inv, pair[s])
            _, hh, ss = patch_data(cloud)
            skids = (hh <= 0.02) & (norm(ss) * fps > 0.7)
            if np.any(skids & ((h > 0.02) | stable)) or np.any(stable & (hh > 0.02)):
                continue
            if np.min(cloud[:, 1]) < -0.00495:
                continue

            def knee(z, foot=f):
                return norm(np.diff(z[:, foot + 1, :, 3], 2, axis=0)) * fps**2

            if np.max(knee(q) - knee(old)) > 14:
                continue
            result[g] = q
            break
    return result


def correct_surface(x, y, cam, st, before, after, events, sweep_weight=1.0):
    """Refit against realized (possibly IK-limited) foot surfaces."""
    old, _ = before.closest(x)
    seek = np.zeros(len(old), bool)
    seek[list(events.values())] = True
    touch = (old < 0.015) | seek
    n = len(x)
    ids = np.arange(3 * n).reshape(n, 3)
    terms = Terms(3 * n)
    terms.point(ids, 0.0, np.where(st > 0, 1.0, 1.0e6)[:, None] * np.array([9.0, 9.0, 15.0]))
    terms.point(ids[:, 2], 0.0, np.where(y[:, 2] < 0.13, 52.0, 3.0))
    terms.smooth(ids, 1, 7.0)
    terms.smooth(ids, 2, 38.0)
    uv = project(cam, y)
    denom = (cam[:, 2, :3] * y).sum(1) + cam[:, 2, 3]
    j = np.nan_to_num((cam[:, :2, :3] - uv[:, :, None] * cam[:, 2:3, :3]) / denom[:, None, None])
    terms.add(np.broadcast_to(ids[:, None], (n, 2, 3)), j, 0.0, 0.003 * (st == 2)[:, None])
    a, b = terms.system()
    delta = np.zeros_like(y)
    si, sj, _, _, _ = sweep(after, x)
    ta, tb = after.t[si], after.t[sj]
    for _ in range(12 if sweep_weight else 10):
        p = y + delta
        gap, d = after.closest(p)
        local = Terms(3 * n)
        # Re-evaluate the active closest point on the skin at every step.
        goal = np.where(touch, np.clip(gap, 0.001, 0.012), np.maximum(gap, 0.004))
        value = (delta[after.t] * d).sum(1) + goal - gap
        weight = np.where(touch, 2800.0, np.where(gap < 0.009, 1350.0, 0.0))
        local.add(ids[after.t], d, value, weight)
        relative = p[after.t, None] - after.vertices
        separation, phase, normal = chord(relative[si], relative[sj])
        u = normal * (1 - phase[:, None])
        v = normal * phase[:, None]
        sep = (u * delta[ta] + v * delta[tb]).sum(1) - separation + 0.001
        local.add(np.c_[ids[ta], ids[tb]], np.c_[u, v], sep, sweep_weight * 1800.0 * (separation < 0.002))
        local.point(ids[:, 2], np.nan_to_num(RADIUS - y[:, 2]), (p[:, 2] < RADIUS) * 5.0e5)
        if not local.rows:
            break
        q, r = local.system()
        update = spsolve(a + q, b + r).reshape(-1, 3)
        # A local correction cannot invent a new ball trajectory.
        update *= np.minimum(1.0, 0.092 / norm(update).clip(1.0e-7))[:, None]
        delta += 0.76 * (update - delta)
        delta[:, 2] = np.fmax(delta[:, 2], RADIUS - y[:, 2])
    return y + delta

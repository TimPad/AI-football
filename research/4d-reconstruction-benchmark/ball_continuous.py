"""Resolve swept contacts and deflections in windows of the saved 3D track."""

import numpy as np
from ball_benchmark import turn
from ball_flight import RADIUS, norm, project, runs
from ball_sweep import chord, sweep
from kit_axis import reposition
from kit_motion import unit
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize


def corners(p, cap):
    """Signed excess heading change in radians and gradient of its squared norm."""
    delta = np.diff(p[:, :2], axis=0)
    jac = delta[:, ::-1] * [-1, 1] / np.maximum((delta**2).sum(1)[:, None], 1.0e-6)
    theta = np.deg2rad(turn(p))
    excess = theta - np.clip(theta, -cap, cap)
    g = np.zeros_like(p)
    w = excess[:, None]
    g[:-2, :2] += w * jac[:-1]
    g[1:-1, :2] -= w * (jac[1:] + jac[:-1])
    g[2:, :2] += w * jac[1:]
    return excess @ excess, 2 * g


def clearances(d, left, right):
    """Sampled and swept minima, with a derivative per interval endpoint."""
    ii = np.arange(len(d))
    length = norm(d)
    jj = length.argmin(1)
    closest = length[ii, jj]
    axis = d[ii, jj] / closest[:, None].clip(1.0e-7)
    dist, u, n = chord(d[left], d[right])
    return closest - RADIUS, axis, dist, (1 - u[:, None]) * n, u[:, None] * n


def window(x, st, cam, uv, boots, old, edges, active, important, fps, a, b, pose=None, guide=None):
    # The first and last two samples outside the window stay fixed.
    n = b - a
    t = boots.t
    first, last, prior, _, _ = edges
    mask = (t >= a) & (t < b)
    include = mask & (old < 0.41)
    take = (mask[first] | mask[last]) & (prior < 0.31)
    include[first[take]] = True
    include[last[take]] = True
    ids = np.flatnonzero(include)
    index = include.cumsum() - 1
    i, j = index[first[take]], index[last[take]]
    at = t[ids]
    base = x[a:b]
    relative = x[at, None] - boots.vertices[ids]
    span = np.clip(np.arange(a - 2, b + 2), 0, len(x) - 1)
    ref = x[span]
    good = np.isfinite(ref).all(1)
    ref = np.nan_to_num(ref)
    theta = abs(turn(ref))
    valid = good[2:] & good[1:-1] & good[:-2] & (np.diff(span)[:-1] == 1) & (np.diff(span)[1:] == 1)
    # A stationary endpoint has no heading. Otherwise an arbitrary atan2(0,0)
    # can pin the ball inside a boot that crosses it.
    moving = norm(np.diff(ref[:, :2], axis=0)) > 1.0e-6
    valid &= moving[1:] & moving[:-1]
    cap = np.where(valid, np.maximum(19.0, theta), 180.0)
    cap[active[span[1:-1]]] = 16.0
    need = (old[ids] < 0.015) | important[ids]
    upper = np.where(need, 0.0188, np.inf)
    # Preserve close contacts when a neighbouring segment needs clearance.
    spring = np.where(important[ids], 290.0, 0.0)
    touch = np.clip(old[ids], 0.001, 0.005)
    lower = np.where((old[ids] > 0.02) & ~need, 0.015, 0.0003)
    # Anchor the projection to measured samples, without using missing detections.
    p0 = project(cam[a:b], base)
    seen = (st[a:b] == 2) & np.isfinite(uv[a:b]).all(1)
    target = p0 + np.where(seen[:, None], np.clip(uv[a:b] - p0, -2.0, 2.0), 0.0) * 0.26
    depth = (cam[a:b, 2, :3] * base).sum(1) + cam[a:b, 2, 3]
    J = (cam[a:b, :2, :3] - p0[:, :, None] * cam[a:b, 2:3, :3]) / depth[:, None, None]
    pix = np.where(seen, 0.013, 0.001)[:, None]
    W = np.tile([8.0, 8.0, 12.0], (n, 1))
    W[:, 2] += 40.0 * (base[:, 2] < 0.127)
    regular = 15 * (fps / 25) ** 4
    local = at - a + 2
    # If two boots trap the ball, include the unsupported foot in the solve.
    allow = np.zeros(len(ids), bool)
    height = boots.vertices[ids, :, 2].min(1)
    if pose is not None:
        allow = (height > 0.023) & mask[ids]
    mobile = np.flatnonzero(allow)
    if len(mobile):
        p = pose[boots.pose[ids[mobile]], :, :, 3][:, :, [0, 2, 1]]
        foot = boots.side[ids[mobile]] * 4 + 1
        rows = np.arange(len(p))
        leg = p[rows, foot] - p[rows, foot + 2]
        same = (boots.track[ids[mobile], None] == boots.track[ids[mobile]]) & (foot[:, None] == foot)
        lag = abs(at[mobile, None] - at[mobile])
        curvature = np.where(lag == 0, 6.0, np.where(lag == 1, -4.0, np.where(lag == 2, 1.0, 0.0))) * same
        stiffness = curvature * regular * 0.6 + np.eye(len(p)) * 18
    anchor = relative
    if guide is not None:
        seek = guide.contacts[ids]
        spring = np.where(seek, 12500.0, 0.0)
        touch = np.full(len(ids), 0.00095)
        upper[seek] = np.minimum(upper[seek], np.maximum(0.00082, old[ids][seek] - 0.00012))
        # Leave room for export precision and avoid lifting a low return
        # while working around a supported shoe.
        lower = np.where(need, 0.00065, np.minimum(lower, old[ids] - 0.00002))
        pix *= 2.0
        regular *= 1.35
        ht = guide.height[a:b]
        weight = guide.strength[a:b]
        raised = weight > 0
        target[raised] = guide.projection[a:b][raised]
        pix[raised] = 0.045

    def objective(q, k):
        d = q[: 3 * n].reshape(n, 3)
        motion = np.zeros((len(ids), 3))
        motion[mobile] = q[3 * n :].reshape(-1, 3)
        z = np.pad(d, ((2, 2), (0, 0)))
        v = np.diff(z, 2, axis=0)
        e = p0 - target + np.einsum('tij,tj->ti', J, d)
        loss = np.sum(d * d * W) + regular * np.sum(v * v) + np.sum(pix * e * e)
        g = np.zeros_like(z)
        g[2:-2] = 2 * (d * W + regular * np.diff(v, 2, axis=0) + np.einsum('tij,ti->tj', J, pix * e))
        if guide is not None:
            err = base[:, 2] + d[:, 2] - ht
            loss += np.sum(weight * err**2)
            g[2:-2, 2] += 2 * weight * err
        ang, grad = corners(ref + z, np.deg2rad(cap))
        angle_weight = min(k * 0.02, 200.0)
        loss += ang * angle_weight
        g += grad * angle_weight
        val, axis, dist, gi, gj = clearances(anchor + z[local, None] - motion[:, None], i, j)
        ds = np.minimum(0.0, dist - (0.0007 if guide is not None else 0.001))
        dt = val - np.clip(val, lower, upper)
        loss += k * (dt @ dt + ds @ ds) + np.sum(spring * (val - touch) ** 2)
        h = (dt + spring * (val - touch) / k)[:, None] * axis
        np.add.at(h, i, ds[:, None] * gi)
        np.add.at(h, j, ds[:, None] * gj)
        np.add.at(g, local, 2 * k * h)
        if not len(mobile):
            return loss, g[2:-2].ravel()
        step = motion[mobile]
        reach = norm(leg + step) - norm(leg)
        shift = stiffness @ step
        loss += np.sum(step * shift) + 12000 * (reach @ reach)
        grad = 2 * (shift + 12000 * reach[:, None] * unit(leg + step) - k * h[mobile])
        return loss, np.r_[g[2:-2].ravel(), grad.ravel()]

    bounds = np.tile([[-0.115, 0.115]], (n, 3, 1))
    bounds[:, 2, 0] = np.maximum(bounds[:, 2, 0], RADIUS - base[:, 2])
    bounds[:, 2, 1] = np.where(base[:, 2] < 0.12, 0.036, 0.096)
    if len(mobile):
        extra = np.tile([[-0.10, 0.10]], (len(mobile), 3, 1))
        extra[:, 2, 0] = np.maximum(0.022 - height[mobile], -0.06)
        bounds = np.vstack([bounds, extra])
    start = np.zeros(3 * (n + len(mobile)))
    for k in [900.0, 2.0e4, 5.0e5, 6.0e6] if guide is not None else [180.0, 3600.0, 100000.0, 2.0e6]:
        sol = minimize(
            objective,
            start,
            jac=True,
            args=(k,),
            method='L-BFGS-B',
            bounds=bounds.reshape(-1, 2),
            options={'maxiter': 125, 'ftol': 1.0e-12, 'maxcor': 18},
        )
        start = sol.x
    if len(mobile):
        for side in (0, 1):
            use = boots.side[ids[mobile]] == side
            if not use.any():
                continue
            rows = boots.pose[ids[mobile[use]]]
            q = pose[rows]
            reposition(q, 1 + side * 4, start[n * 3 :].reshape(-1, 3)[use][:, [0, 2, 1]])
            pose[rows] = q
    return base + start[: 3 * n].reshape(n, 3)


def resolve(x, st, cam, uv, boots, important, active, fps, pose=None):
    old = boots.closest(x)[0]
    edges = sweep(boots, x)
    first, last, prior, _, _ = edges
    focus = active.copy()
    focus[boots.t[old < 0]] = True
    for side in [first, last]:
        focus[boots.t[side[prior < -0.00001]]] = True
    out = x.copy()
    for a, b in runs(maximum_filter1d(focus, 9) & np.isfinite(x).all(1) & (st > 0)):
        out[a:b] = window(x, st, cam, uv, boots, old, edges, active, important, fps, a, b, pose)
    return out


def packing_margin(y, boots, margin=0.00015):
    """Leave a small clearance for fixed-point rounding in the player matrices."""
    z = y.copy()
    for _ in range(4):
        idx, jdx, d, u, normal = sweep(boots, z)
        gap, axis = boots.closest(z)
        if min(d.min(initial=np.inf), gap.min(initial=np.inf)) >= margin - 1.0e-6:
            break
        delta = np.zeros_like(z)
        # Distribute a normal displacement across both endpoints, with a
        # short taper. Only compensate near-zero residuals, never large collisions.
        for r in np.flatnonzero((d < margin) & (d >= -margin)):
            t = boots.t[idx[r]]
            correction = (margin - d[r]) * normal[r] / ((1 - u[r]) ** 2 + u[r] ** 2)
            delta[t] += (1 - u[r]) * correction
            delta[boots.t[jdx[r]]] += u[r] * correction
        for r in np.flatnonzero((gap < margin) & (gap >= -margin)):
            t = boots.t[r]
            delta[t] += max(0.0, margin - gap[r] - delta[t] @ axis[r]) * axis[r]
        spread = delta.copy()
        spread[1:] += 0.35 * delta[:-1]
        spread[:-1] += 0.35 * delta[1:]
        z += spread
        z[:, 2] = np.maximum(z[:, 2], RADIUS)
    return z

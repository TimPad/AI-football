"""Recover a short plant or a low swing from the motion of the boot mesh."""

import numpy as np
from kit_axis import clear_ground
from kit_brace import contacts
from kit_dive import falls
from kit_glide import endpoint_max, proximity
from kit_motion import XZ, dot, norm, protect, ramp, smooth, unit
from kit_pose_solver import NODES, D, band_solve, difference, jacobian, projection, retract, rig
from kit_relay import compatible
from kit_reproject import accumulate
from kit_shift import flexion
from scipy.ndimage import maximum_filter1d


def plan(y, h, step, run, fps, dist, guard):
    speed = norm(step) * fps
    quiet = (h <= 0.025) & (speed <= 0.70)
    fast = (run >= 2.91)[:, None]
    low = h <= 0.021
    free = (dist > 0.249) & (guard[:, None] > 0.22)
    useful = free[:-1] & free[1:]
    moving = low & fast & ~quiet & useful
    hold = quiet.copy()
    # Admit adjacent low samples only while the whole proposed plant is
    # reachable with bounded horizontal corrections at both ends.
    for side in range(2):
        take = hold[:, side]
        cost = speed[:, side] + h[:, side] * 45 + 0.86 * quiet[:, 1 - side]
        for t in np.argsort(cost):
            if not moving[t, side]:
                continue
            a, b = t, t + 1
            while a and take[a - 1]:
                a -= 1
            while b < len(h) and take[b]:
                b += 1
            path = np.vstack((np.zeros(3), step[a:b, side].cumsum(0)))
            if np.ptp(path, axis=0).dot(np.ptp(path, axis=0)) > 0.232**2:
                continue
            if norm(path - path.mean(0)).max() > 0.157:
                continue
            if np.any(~free[a : b + 1, side]) and norm(path).max() > 0.103:
                continue
            take[t] = True
    # A two-sided skid at running speed is ambiguous. Prefer the lower,
    # slower foot when there is no previous stable patch on either side.
    weak = hold & ~quiet
    conflict = weak.all(1)
    if conflict.any():
        i = np.flatnonzero(conflict)
        s = (speed[i] + 42 * h[i]).argmax(1)
        hold[i, s] = False
    locked = endpoint_max(hold.astype(float))
    advance = moving & ~hold
    # Clear the floor through the swing where both the preceding and the
    # following phase allow it. Never take a point off a stable plant.
    flight = endpoint_max(advance.astype(float)) * (1 - locked)
    loaded = maximum_filter1d(locked[:, ::-1], max(3, round(fps * 0.16)), axis=0)
    arc = (0.041 + 0.014 * loaded) * ramp(0.02, 0.53, smooth(flight, 0.037 * fps))
    rise = np.maximum(0, arc - y) * (1 - locked) * free
    return quiet, hold, moving, advance, rise


def whole_body(w, model, pair, mesh, ball, m, cam, fps, run):
    p = w[:, :, :, 3]
    if run.max() < 2.91:
        return w
    y, h, step, _ = contacts(w, model, pair)
    bad = (norm(step) * fps > 0.7) & (h <= 0.02) & (run[:, None] >= 2.91)
    if not bad.any():
        return w
    dist = proximity(w, ball, model, mesh)
    guard = protect(
        np.minimum.reduce(
            [
                p[:, 23, 1] - 0.59,
                p[:, 14, 1] - p[:, 23, 1] - 0.23,
                p[:, [8, 16], 1].min(1) - 0.215,
                1.0e-12 - falls(m, w, fps),
            ]
        ),
        fps,
    )
    quiet, hold, moving, advance, rise = plan(y, h, step, run, fps, dist, guard)
    if not moving.any():
        return w
    active = maximum_filter1d(endpoint_max(moving.astype(float)).max(1), round(0.36 * fps) | 1)
    guard *= smooth(active, 0.067 * fps)
    guard[guard < 0.009] = 0.0
    fixed = (1 - ramp(0.246, 0.33, dist)) ** 2
    low = ramp(0.049, 0.022, y)
    target = rise - np.minimum(np.maximum(0, y - 0.007), 0.004) * endpoint_max((hold & ~quiet).astype(float))
    toe = p[:, 0] - p[:, 4]
    target_gap = np.minimum(0.124, norm(toe))
    base = p[:, NODES]
    q = base.copy()
    size = fps / 25
    bend0, _ = flexion(base, jacobian(base))
    # Original screen position is a soft constraint, particularly for the
    # loaded knee. Allow more motion in depth.
    uv, j = projection(base, cam)
    scale = norm(j[:, :, 1]).clip(10)
    confidence = np.repeat([74000.0, 26000, 22500, 53000, 24000, 7300], 2)
    accel = np.repeat([130000.0, 86000, 85000, 165000, 360000, 11400], 2) * size**4
    across = base[:, 8:10] - base[:, 6:8]
    axis = unit(base[:, 10:] - base[:, 6:8])
    pole = unit(across - dot(across, axis)[:, :, None] * axis)
    bend = np.minimum(0.052, 0.95 * dot(pole, across))
    pressure = 1.6e8 * quiet + 4.4e7 * (hold & ~quiet) + 2.4e5 * advance
    brake = step * np.where(hold, 0.97, 0.45)[:, :, None]
    for _ in range(13):
        jac = jacobian(q) * guard[:, None, None, None]
        # Preserve posture and control the legs with a small root correction.
        jac[:, :, :, 3:6] = 0.0
        diag = np.tile(np.eye(D) * 7, (len(w), 1, 1))
        b = np.zeros((len(w), D))
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        delta = q - base
        accumulate(diag, b, jac, delta, np.array(3900.0))
        xy, j = projection(q, cam)
        accumulate(
            diag, b, (j / scale[:, :, None, None]) @ jac, (xy - uv) / scale[:, :, None], confidence[None, :, None]
        )
        difference(diag, one, two, b, jac, np.diff(delta, 2, axis=0), accel[None, :, None], 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(1200.0 * size**2), 1)
        theta, grad = flexion(q, jac)
        difference(diag, one, two, b, grad, np.diff(theta - 0.91 * bend0, 2, axis=0), np.array(1800.0 * size**4), 2)
        knee = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        line = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, line, knee - bend, 2.0e6 * (knee < bend))
        foot = jac[:, 10:]
        shift = brake + np.diff(delta[:, 10:], axis=0) * XZ
        difference(diag, one, two, b, foot, shift, pressure[:, :, None] * XZ, 1)
        accumulate(diag, b, foot[:, :, 1], delta[:, 10:, 1] - target, 2.0e7 * low + 7.0e4)
        accumulate(diag, b, foot, delta[:, 10:], (2.0e9 * fixed)[:, :, None])
        gap = toe + delta[:, 10] - delta[:, 11]
        sep = norm(gap) - target_gap
        accumulate(diag, b, unit(gap)[:, None] @ (foot[:, 0] - foot[:, 1]), sep[:, None], 1.0e7 * (sep[:, None] < 0))
        dx = band_solve(diag, one, two, b) * guard[:, None]
        dx *= 0.72 / np.maximum(1, np.max(abs(dx), axis=1) / 0.068)[:, None]
        q, turn = retract(q, dx)
    trial = rig(w, base, q, np.tile(np.eye(3), (len(w), 1, 1)))
    trial[guard == 0] = w[guard == 0]
    clear_ground(trial, model, pair, ball, fps, dist, mesh, pinned=guard == 0)
    trial[guard == 0] = w[guard == 0]
    if not compatible(trial, w, dist, ball, model, mesh):
        return w
    after = trial[:, :, :, 3]
    if np.any((norm(after[:, 0] - after[:, 4]) < 0.115) & (norm(toe) >= 0.115)):
        return w
    _, height, new, _ = contacts(trial, model, pair)
    added = (
        (height <= 0.02) & (norm(new) * fps > 0.7) & ((h > 0.02) | (norm(step) * fps <= 0.7)) & (run[:, None] >= 2.91)
    )
    fixed = (height <= 0.02) & (norm(new) * fps > 0.7) & bad
    if added.any() or fixed.sum() >= bad.sum() or norm(after[:, [1, 5]] - p[:, [1, 5]]).max() > 0.225:
        return w
    return trial


def tie_patch(source, side, model, pair, mesh, ball, dist, fps, run, guard):
    """Short isolated locks for one foot, including strikes by the other foot."""
    from kit_axis import limit, reposition
    from kit_balance import shoe
    from kit_stride import patch_data

    out = source.copy()
    foot = side * 4 + 1

    def measure(v):
        sole = shoe(v[:, model.bones] @ model.inv, pair[side])
        _, h, step = patch_data(sole)
        return sole[:, 1].min(1), h, step

    y, h, step = measure(out)
    fast = run >= 2.91
    free = (dist[:, side] > 0.253) & guard
    moving = fast & (h <= 0.021) & (norm(step) * fps > 0.7) & free[1:] & free[:-1]
    for t in np.argsort(np.where(moving, norm(step), 1.0e6))[: moving.sum()]:
        if (h[t] > 0.021) or norm(step[t]) * fps <= 0.7:
            continue
        l = max(t - 9, 0)
        r = min(t + 11, len(y))
        sl = slice(l, r)
        pairs = slice(l, r - 1)
        n = r - l
        i = t - l
        quiet = (h[pairs] <= 0.023) & (norm(step[pairs]) * fps <= 0.70)
        allowed = free[sl].copy()
        if l:
            allowed[0] = False
        if r < len(y):
            allowed[-1] = False
        # The unknown is ankle displacement. A soft velocity penalty over
        # adjacent supports keeps a correction from just moving the skid.
        eye = np.eye(n)
        d = np.diff(eye, axis=0)
        d2 = np.diff(d, axis=0)
        weight = quiet * 2700.0
        weight[i] = 3800.0
        lhs = eye + 10 * d2.T @ d2 + 2 * d.T @ d + d.T @ (d * weight[:, None])
        lhs += np.diag(~allowed) * 1.0e7
        shift = np.linalg.solve(lhs, -d.T @ (weight[:, None] * step[pairs] * 0.92))
        shift *= min(1, 0.129 / max(1.0e-6, norm(shift).max()))
        initial = out[sl]
        best = None
        first = norm(step[pairs]) * fps
        before = (h[pairs] <= 0.02) & (first > 0.7)
        airborne = allowed & ~(np.r_[quiet, False] | np.r_[False, quiet])
        # Permit a swing arc only with a neighbouring raised foot sample
        # and a fast stride. Keep every earlier contact at the same height.
        rise = (
            airborne
            * np.maximum(0.0, 0.042 - y[sl])
            * ramp(0.0, 0.73, smooth(np.maximum(0.0, 1.0 - abs(np.arange(n) - i - 0.5) / 1.8), 0.73))
        )
        flight = first[i] > 1.45 and np.max(y[max(t - 3, 0) : t + 5]) > 0.034 and rise[i : i + 2].max() > 0.011
        for factor in [1.0, 0.78, 0.53] + ([0.39] if flight else []):
            v = initial.copy()
            correction = shift * factor
            if factor < 0.4:
                correction[:, 1] = rise
            reposition(v, foot, correction)
            v[~allowed] = initial[~allowed]
            lowest, _, _ = measure(v)
            dy = np.maximum(0.0, np.minimum(y[sl], 0.003) - lowest)
            if dy.max() > 0.001:
                reposition(v, foot, dy[:, None] * np.array([0.0, 1.0, 0.0]))
            v[~allowed] = initial[~allowed]
            limit(v, model, fps, dist[sl], pinned=~allowed)
            v[~allowed] = initial[~allowed]
            low, high, delta = measure(v)
            speed = norm(delta) * fps
            if (low < -0.0049).any() or (high[i] <= 0.02 and speed[i] > 0.665):
                continue
            if ((high <= 0.02) & (speed > 0.70) & ~before).any() or (
                (high > 0.02) & (h[pairs] <= 0.02) & (quiet | (factor > 0.4))
            ).any():
                continue
            if np.any(
                (norm(v[:, 0, :, 3] - v[:, 4, :, 3]) < 0.115)
                & (norm(initial[:, 0, :, 3] - initial[:, 4, :, 3]) >= 0.115)
            ):
                continue
            if not compatible(v, source[sl], dist[sl], ball[sl], model, mesh):
                continue
            best = v
            break
        if best is not None:
            out[sl] = best
            y[sl], h[pairs], step[pairs] = measure(best)
    return out


def settle(w, model, pair, mesh, ball, m, cam, fps, reference=None):
    p = w[:, :, :, 3]
    run = norm(np.diff((w if reference is None else reference)[:, 23, :, 3], axis=0)) * fps
    if run.max() < 2.91:
        return w
    y, h, step, _ = contacts(w, model, pair)
    bad = (norm(step) * fps > 0.7) & (h <= 0.02) & (run[:, None] >= 2.91)
    if not bad.any():
        return w
    result = whole_body(w, model, pair, mesh, ball, m, cam, fps, run)
    guard = (
        (p[:, 23, 1] > 0.48)
        & (p[:, 14, 1] - p[:, 23, 1] > 0.15)
        & (p[:, [8, 16], 1].min(1) > 0.145)
        & (falls(m, w, fps) == 0)
    )
    dist = proximity(w, ball, model, mesh)
    for side in range(2):
        if bad[:, side].any():
            proposal = tie_patch(result, side, model, pair, mesh, ball, dist, fps, run, guard)
            if compatible(proposal, w, dist, ball, model, mesh):
                result = proposal
    return result

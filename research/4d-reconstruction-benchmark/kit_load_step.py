"""Re-estimate short supports in court coordinates, with contact constraints at the ball."""

import numpy as np
from kit_axis import reposition
from kit_balance import shoe
from kit_dive import falls
from kit_impact import boot_clearance
from kit_load_chain import load_leg
from kit_load_fall import bounded
from kit_motion import UP, XZ, dot, norm, ramp, unit
from kit_relay import distances
from kit_stride import patch_data


def cloud(w, foot, model, mesh, ball):
    sign = 1 if foot == 1 else -1
    a = mesh[(mesh[:, 1] < 0.14) & (mesh[:, 0] * sign > 0)]
    points = np.column_stack([a[:, :3], np.ones(len(a))])
    skin = w[:, model.bones] @ model.inv
    return (
        sum(
            np.einsum('nvij,vj->nvi', skin[:, a[:, 9 + i].astype(int)], points) * a[None, :, 13 + i, None]
            for i in range(4)
        )
        - ball[:, None]
    )


def safe_pose(old, new, foot):
    p = new[:, :, :, 3]
    if ((norm(p[:, 0] - p[:, 4]) < 0.115) & (norm(old[:, 0, :, 3] - old[:, 4, :, 3]) >= 0.115)).any():
        return False
    r = new[:, foot : foot + 3, :, :3]
    r = r / np.linalg.norm(r, axis=2, keepdims=True)
    return not ((r[1:] * r[:-1]).sum((2, 3)) < 1 + 2 * np.cos(np.deg2rad(27.97))).any()


def safe_ball(q, base, ball, foot, model, mesh):
    for i in np.flatnonzero(np.minimum(distances(q, ball)[:, foot // 4], distances(base, ball)[:, foot // 4]) < 0.407):
        if abs(q[i, foot] - base[i, foot]).max() < 1.0e-7:
            continue
        old = boot_clearance(base[i], model, mesh, foot, ball[i])
        new = boot_clearance(q[i], model, mesh, foot, ball[i])
        if (old < 0.015 and new >= 0.02) or (old >= 0.02 and new < 0.015) or new < min(-0.005, old - 0.00015):
            return False
    return True


def offset(q, foot, step, y, steady, i, allow, model, mesh, ball, fps, ratio):
    p = q[:, :, :, 3]
    n = len(p)
    eye = np.eye(n * 3).reshape(n, 3, n * 3)
    diff = np.diff(eye, axis=0)
    d2 = np.diff(eye, 2, axis=0)
    main = np.eye(n * 3) * 0.95
    rhs = np.zeros(n * 3)

    def term(a, b, weight):
        nonlocal main, rhs
        block = a.reshape(-1, n * 3)
        active = (a * np.asarray(weight)[..., None]).reshape(-1, n * 3)
        main += active.T @ block
        rhs += active.T @ np.broadcast_to(b, a.shape[:-1]).ravel()

    weight = steady * 4100.0
    weight[i] = 12000.0
    scale = fps / 25
    term(diff, 0.0, 1.4 * scale**2)
    term(d2, 0.0, 10.0 * scale**4)
    term(eye, 0.0, 2.0e6 * (~allow)[:, None])
    term(eye[:, 1], 0.0, 3000 * ramp(0.092, 0.027, y) + 1.4)
    target = step * 0.23
    target[i] = step[i] * ratio
    term(diff, -target, XZ * weight[:, None])
    # Keep the application point within the two-link workspace. The
    # clearance inequalities use the actual vertices of the moving boot.
    axis = p[:, foot] - p[:, foot + 2]
    reach = norm(p[:, foot + 1] - p[:, foot + 2]) + norm(p[:, foot] - p[:, foot + 1])
    limit = np.maximum(norm(axis), reach - 0.0015)
    toe = p[:, foot - 1] - p[:, 5 - foot]
    sep = np.minimum(0.118, norm(toe))
    close = np.flatnonzero(distances(q, ball)[:, foot // 4] < 0.49)
    if len(close):
        sample = cloud(q[close], foot, model, mesh, ball[close])
        old = norm(sample).min(1)
    shift = np.linalg.solve(main, rhs).reshape(n, 3)
    for _ in range(6):
        lines = []
        caps = []

        def add(d, j, cap, lines=lines, caps=caps):
            lines.append(np.einsum('ij,ijk->ik', d, eye[j]))
            caps.append(cap)

        up = np.broadcast_to(UP, (n, 3))
        add(-up, np.arange(n), np.maximum(y - 0.001, 0.0))
        add(up, np.arange(n), np.where(y <= 0.02, np.maximum(0, 0.019 - y), 0.05))
        d = unit(axis + shift)
        add(d, np.arange(n), limit - dot(d, axis))
        turn = unit(toe + shift)
        add(-turn, np.arange(n), dot(turn, toe) - sep)
        add(unit(shift), np.arange(n), np.full(n, 0.158))
        if len(close):
            trial = sample + shift[close, None, :]
            v = norm(trial).argmin(1)
            raw = sample[np.arange(len(v)), v]
            d = unit(raw + shift[close])
            base = np.where(old >= 0.125, 0.123, np.minimum(0.104, old))
            add(-d, close, dot(d, raw) - base)
            contact = old < 0.120
            add(d[contact], close[contact], 0.122 - dot(d, raw)[contact])
        a = np.vstack(lines)
        b = np.concatenate(caps)
        if np.max(a @ shift.ravel() - b) < 0.00015:
            break
        shift = bounded(main, rhs, a, b).reshape(n, 3)
    shift[~allow] = 0
    return shift


def fit_step(w, side, fps, clock, guard, ball, model, pair, mesh):
    foot = 1 + side * 4

    def measure(v):
        sole = shoe(v[:, model.bones] @ model.inv, pair[side])
        _, h, step = patch_data(sole)
        return sole[:, 1].min(1), h, step

    out = w.copy()
    y, h, step = measure(out)
    fast = (h <= 0.02) & (norm(step) * fps > 0.7) & clock
    rank = norm(step) * fps + 0.8 * (y[1:] + y[:-1])
    for t in np.argsort(np.where(fast, rank, np.inf))[: fast.sum()]:
        if h[t] > 0.02 or norm(step[t]) * fps <= 0.7:
            continue
        start = max(0, t - round(0.34 * fps))
        end = min(len(w), t + round(0.34 * fps) + 2)
        sl = slice(start, end)
        edges = slice(start, end - 1)
        allow = guard[sl].copy()
        if start:
            allow[0] = False
        if end < len(w):
            allow[-1] = False
        i = t - start
        if not allow[i : i + 2].any():
            continue
        prev = out[sl]
        speed = norm(step[edges]) * fps
        low = h[edges] <= 0.02
        quiet = (h[edges] <= 0.022) & (speed <= 0.7)
        for ratio in (0.0, 0.97, 0.88, 0.71):
            if ratio == 0.0:
                near = np.flatnonzero(distances(prev, ball[sl])[:, side] < 0.49)
                points = cloud(prev[near], foot, model, mesh, ball[sl][near]) if len(near) else None
                trial = load_leg(prev, foot, i, step[edges], quiet, y[sl], allow, points, near, fps)
            else:
                shift = offset(prev, foot, step[edges], y[sl], quiet, i, allow, model, mesh, ball[sl], fps, ratio)
                if np.max(norm(shift)) > 0.175:
                    continue
                trial = prev.copy()
                reposition(trial, foot, shift)
            trial[~allow] = prev[~allow]
            if not safe_pose(w[sl], trial, foot):
                from kit_axis import limit

                limit(trial, model, fps, distances(prev, ball[sl]), pinned=~allow)
                other = slice(0, 4) if foot == 5 else slice(4, 8)
                trial[:, other] = prev[:, other]
                trial[:, 8:] = prev[:, 8:]
                if not safe_pose(w[sl], trial, foot):
                    continue
            level, high, delta = measure(trial)
            vel = norm(delta) * fps
            if (level < -0.0049).any() or high[i] > 0.02 or vel[i] > 0.67:
                continue
            if np.any((high > 0.02) & low) or np.any((high <= 0.02) & (vel > 0.7) & ~(low & (speed > 0.7))):
                continue
            if np.max(norm(trial[:, foot + 1, :, 3] - w[sl, foot + 1, :, 3])) > 0.159:
                continue
            if np.max(norm(trial[:, foot, :, 3] - w[sl, foot, :, 3])) > 0.21:
                continue
            if not safe_ball(trial, w[sl], ball[sl], foot, model, mesh):
                continue
            out[sl] = trial
            y[sl], h[edges], step[edges] = level, high, delta
            break
    # Re-evaluate the *original* stable contacts. Recover the swing only
    # when the stride has room for a real arc between two plant phases.
    base_y, base_h, base_step = measure(w)
    stationary = (base_h <= 0.023) & (norm(base_step) * fps <= 0.7)
    planted = np.r_[stationary, False] | np.r_[False, stationary]
    other = shoe(out[:, model.bones] @ model.inv, pair[1 - side])
    _, oh, ostep = patch_data(other)
    other_load = (oh <= 0.024) & (norm(ostep) * fps < 0.8)
    motion = w[:, foot, :, 3] - w[:, 23, :, 3]
    for t in np.flatnonzero(fast):
        if h[t] > 0.02 or norm(step[t]) * fps <= 0.7:
            continue
        region = slice(max(0, t - round(0.15 * fps)), min(len(h), t + round(0.15 * fps) + 1))
        air = base_y[region].max() > 0.041
        relative = norm(np.diff(motion[region], axis=0) * XZ) * fps
        if not air and not (other_load[region].any() and np.max(relative, initial=0) > 1.35):
            continue
        start = max(0, t - round(0.3 * fps))
        end = min(len(w), t + round(0.3 * fps) + 2)
        sl = slice(start, end)
        edges = slice(start, end - 1)
        allow = guard[sl].copy()
        if start:
            allow[0] = False
        if end < len(w):
            allow[-1] = False
        i = t - start
        loose = allow & ~planted[sl]
        if not loose[i : i + 2].any():
            continue
        a = i + int(not loose[i])
        b = a + 1
        while a > 0 and loose[a - 1] and i - a < 0.125 * fps:
            a -= 1
        while b < len(allow) and loose[b] and b - i < 0.16 * fps:
            b += 1
        if b - a < 2:
            continue
        quiet = (h[edges] <= 0.021) & (norm(step[edges]) * fps <= 0.7)
        # Keep new anchors and use the smooth part of the transfer for the crest.
        fixed = np.r_[False, quiet] | np.r_[quiet, False]
        arc = np.zeros(len(allow))
        arc[a:b] = np.sin(np.pi * np.arange(1, b - a + 1) / (b - a + 1))
        arc[fixed] = 0
        if not arc[i : i + 2].any():
            continue
        rise = np.maximum(0.0, 0.061 * arc - y[sl])
        if rise.max() < 0.01:
            continue
        prev = out[sl]
        near = np.flatnonzero(distances(prev, ball[sl])[:, side] < 0.49)
        points = cloud(prev[near], foot, model, mesh, ball[sl][near]) if len(near) else None
        trial = load_leg(prev, foot, i, step[edges], quiet, y[sl], allow, points, near, fps, rise)
        if not safe_pose(w[sl], trial, foot):
            continue
        level, high, delta = measure(trial)
        vel = norm(delta) * fps
        if np.any(level < -0.0049) or high[i] <= 0.02:
            continue
        if np.any((high > 0.02) & quiet & (h[edges] <= 0.02)):
            continue
        if np.any((high <= 0.02) & (vel > 0.7) & ((h[edges] > 0.02) | (norm(step[edges]) * fps <= 0.7))):
            continue
        if np.max(norm(trial[:, foot + 1, :, 3] - w[sl, foot + 1, :, 3])) > 0.166:
            continue
        if np.max(norm(trial[:, foot, :, 3] - w[sl, foot, :, 3])) > 0.215:
            continue
        if not safe_ball(trial, w[sl], ball[sl], foot, model, mesh):
            continue
        out[sl] = trial
        y[sl], h[edges], step[edges] = level, high, delta
    return out


def resolve(w, m, ball, fps, model, pair, mesh, reference=None):
    p = w[:, :, :, 3]
    clock_base = w if reference is None else reference
    fast = norm(np.diff(clock_base[:, 23, :, 3], axis=0)) * fps >= 3.0
    if not fast.any():
        return w
    dive = falls(m, w, fps) > 0
    clock = fast & ~(dive[:-1] | dive[1:])
    guard = ~dive & (p[:, 23, 1] > 0.58) & (p[:, [8, 16], 1].min(1) > 0.14)
    out = w
    for side in range(2):
        out = fit_step(out, side, fps, clock, guard, ball, model, pair, mesh)
    # Approach a missed contact from the other end of the swing. Only
    # retain it if the protected strike still has the same contact state.
    for side in (1, 0):
        j = 1 + 4 * side
        trial = fit_step(out[::-1], side, fps, clock[::-1], guard[::-1], ball[::-1], model, pair, mesh)[::-1]
        if np.max(abs(out - trial)) < 1.0e-7:
            continue
        if norm(trial[:, j, :, 3] - w[:, j, :, 3]).max() > 0.215:
            continue
        if norm(trial[:, j + 1, :, 3] - w[:, j + 1, :, 3]).max() > 0.17:
            continue
        if safe_pose(w, trial, j) and safe_ball(trial, w, ball, j, model, mesh):
            out = trial
    return out

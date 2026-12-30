"""Continuity of support during fast runs on the fitted Man Base rig."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit
from kit_balance import shoe
from kit_dive import falls
from kit_impact import boot_clearance
from kit_motion import dot, norm, protect, ramp, read, segments, smooth, unit
from kit_pose_solver import ENDS, NODES, D, band_solve, difference, jacobian, product, projection, retract, rhs, rig
from kit_reproject import accumulate
from kit_roll import toe_guard
from kit_stride import patch_data, untwist


def schedule(high, shift, run, fps):
    """Choose whole support intervals on alternating feet, allowing gaps.

    Edges join two frames. The cost of an extra stance depends on whether
    it is reachable without an abrupt extension of the leg. A phase with
    a single good contact is preferable to a fake long double support.
    """
    speed = norm(shift) * fps
    n = len(run)
    stable = (speed < 0.85) & (high < 0.052)
    active = ramp(1.95, 3.35, run)
    eligible = (high < 0.035) & (speed < 4.96) & (run[:, None] > 2.0)
    output = np.zeros_like(high, dtype=bool)
    if not (eligible & ~stable).any():
        return output
    # Favour a slow approach and a low patch. Existing plants are
    # strong evidence even when the opposite leg barely clears the floor.
    evidence = (2.7 + 1.3 * ramp(4.5, 2.4, speed) - 0.7 * ramp(3.3, 5.0, speed)) * active[:, None]
    evidence += stable * 3.1 - ramp(0.012, 0.042, high) * 1.25
    scores = np.zeros((n + 1, 2))
    link = np.zeros((n + 1, 2, 2), int)
    width = max(3, round(0.144 * fps))
    for j in range(1, n + 1):
        for side in range(2):
            best = scores[j - 1, side]
            start = j - 1
            prev = side
            value = -2.24
            span = 0.0
            for length in range(1, min(width, j) + 1):
                i = j - length
                if not eligible[i, side]:
                    break
                span += speed[i, side] / fps
                if span > 0.392:
                    break
                value += evidence[i, side]
                t = max(0, i - round(0.094 * fps))
                other = 1 - side
                if scores[t, side] - 2.9 > scores[t, other]:
                    other = side
                    total = scores[t, other] - 2.9
                else:
                    total = scores[t, other]
                total += value - 3.09 * (span / 0.392) ** 3
                if total > best:
                    best, start, prev = total, i, other
            scores[j, side] = best
            link[j, side] = start, prev
    j, side = n, np.argmax(scores[-1])
    while j:
        i, prev = link[j, side]
        if scores[j, side] > scores[j - 1, side]:
            output[i:j, side] = True
            j = max(0, i - round(0.094 * fps))
        else:
            j = i
        side = prev
    return output


def contacts(skin, pair, p, fps):
    shoes = [shoe(skin, b) for b in pair]
    heights = np.stack([x[:, 1].min(1) for x in shoes], 1)
    _, high, step = [np.stack(group, 1) for group in zip(*(patch_data(x) for x in shoes), strict=True)]
    path = smooth(p[:, 23], fps * 0.062)
    run = norm(np.diff(path, axis=0)) * fps
    speed = norm(step) * fps
    chosen = schedule(high, step, run, fps)
    slow = ramp(1.68, 0.64, speed) * ramp(0.094, 0.048, high)
    load = np.maximum(slow, chosen.astype(float))
    fixed = np.maximum(np.vstack((load, np.zeros(2))), np.vstack((np.zeros(2), load)))
    pressure = 6.0e8 * slow**3 + chosen * 5.5e5
    near = ramp(0.049, 0.016, high)
    # Let the free foot pass through the air. Neither lifting an
    # existing stance nor pulling a high free foot down is permitted.
    midair = ramp(1.48, 4.35, speed) * ramp(1.9, 3.15, run[:, None])
    swing = np.minimum(np.vstack([midair, np.zeros(2)]), np.vstack([np.zeros(2), midair]))
    lift = smooth(swing, 0.032 * fps) * (1 - fixed) * (0.42 + 0.58 * smooth(fixed[:, ::-1], 0.046 * fps))
    goal = heights * (1 - fixed * 0.51)
    goal += np.maximum(0, 0.062 - heights) * lift
    vertical = 650 + fixed * 43500 + lift * 1680 + 1700 * ramp(0.036, 0.008, heights)
    return heights, step, pressure, near, goal, vertical


def image_targets(base, cam, uv, good, fps):
    xy, j = projection(base, cam)
    size = norm(j[:, :, 1]).clip(10)
    r = np.where(good[:, :, None], uv - xy, 0.0)
    confidence = good * ramp(0.46, 0.22, norm(r) / size)
    sigma = fps * 0.028
    support = smooth(confidence, sigma)
    delta = smooth(confidence[:, :, None] * r, sigma) / support.clip(0.06)[:, :, None]
    return xy + delta, support


def solve(base, cam, obs, support, gain, fps, dist):
    q = base.copy()
    total = np.tile(np.eye(3), (len(base), 1, 1))
    height, step, pressure, near, goal, vertical = support
    uv, confidence = obs
    dt = fps / 25
    reg = np.array([40] * 2 + [50] * 2 + [37] * 2 + [55] * 2 + [57] * 2 + [66] * 2)
    acc = np.array([21500] * 2 + [16000] * 2 + [14300] * 2 + [35000] * 2 + [23500] * 2 + [460] * 2)
    radius = np.array([0.078] * 2 + [0.088] * 4 + [0.079] * 2 + [0.127] * 2 + [0.184] * 2)
    confidence = confidence * np.array([3250] * 2 + [2550] * 4 + [3180] * 2 + [2750] * 2 + [2740] * 2)
    retain = np.array([0.39] * 2 + [0.54] * 4 + [0.46] * 2 + [0.39] * 2 + [0.46] * 2)[None, :, None]
    pole = base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])
    axis = unit(base[:, 10:] - base[:, 6:8])
    pole = unit(pole - axis * dot(axis, pole)[:, :, None])
    margin = np.minimum(0.057, 0.99 * dot(pole, base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])))
    speed = norm(step) * fps
    for it in range(16):
        jac = jacobian(q) * gain[:, None, None, None]
        delta = q - base
        diag = product(jac * reg[None, :, None, None], jac)
        b = -rhs(jac * reg[None, :, None, None], delta)
        diag[:, np.arange(D), np.arange(D)] += 3
        one, two = np.zeros_like(diag[1:]), np.zeros_like(diag[2:])
        penalty = np.maximum(0, 1 - radius / norm(delta).clip(1.0e-6))
        accumulate(diag, b, jac, delta * penalty[:, :, None], penalty[:, :, None] * 2850)
        xy, j = projection(q, cam)
        size = norm(j[:, :, 1]).clip(10)
        residual = (xy - uv) / size[:, :, None]
        weight = confidence / np.sqrt(1 + (norm(residual) / 0.096) ** 2)
        accumulate(diag, b, (j / size[:, :, None, None]) @ jac, residual, weight[:, :, None])
        difference(diag, one, two, b, jac, np.diff(delta + base * retain, 2, axis=0), acc[None, :, None] * dt**4, 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(42 * dt**2), 1)
        bend = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        row = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, row, bend - margin, 8400.0 * (bend < margin))
        bones = q[:, ENDS] - q[:, ENDS - 2]
        drift = np.diff(bones, axis=0)
        fast = norm(drift) / norm(bones[:-1]).clip(1.0e-6)
        difference(
            diag, one, two, b, jac[:, ENDS] - jac[:, ENDS - 2], drift, 220 * ramp(0.21, 0.49, fast * dt)[:, :, None], 1
        )
        slip = step + np.diff(delta[:, 10:], axis=0)
        foot = jac[:, 10:]
        difference(diag, one, two, b, foot, slip, pressure[:, :, None] * [1.0, 0.0, 1.0], 1)
        rate = norm(slip) * fps
        ceiling = np.maximum(0.01, speed * (1.026 - 0.209 * ramp(3.2, 4.68, speed)))
        excess = rate - ceiling
        soften = (
            (5500 + 42000 * ramp(3.64, 4.87, rate))
            * ramp(0.099, 0.032, np.maximum(height[:-1], height[1:]))
            * ramp(-0.9, 0.05, excess)
        )
        weight = (180 + 2980 * near) * ramp(1.3, 3.1, speed)
        target = step * (1 - 0.08 * near)[:, :, None]
        difference(diag, one, two, b, foot, slip - target, weight[:, :, None] * [1.0, 0.0, 1.0], 1)
        # Linearise the norm along the direction of slip. This still lets the
        # foot turn across the stride while restraining forward overshoot.
        axis = unit(slip)
        j0 = (axis[:, :, None] @ foot[:-1])[:, :, 0]
        j1 = (axis[:, :, None] @ foot[1:])[:, :, 0]
        z = j1 * soften[:, :, None]
        err = np.maximum(0, excess) / fps
        diag[:-1] += product(j0 * soften[:, :, None], j0)
        diag[1:] += product(z, j1)
        one -= product(z, j0)
        b[:-1] += rhs(j0 * soften[:, :, None], err)
        b[1:] -= rhs(z, err)
        barrier = 1.5e6 * ramp(0.216, 0.084, dist) ** 6 + 42000 * ramp(0.256, 0.142, dist) ** 4
        accumulate(diag, b, foot, delta[:, 10:], barrier[:, :, None])
        y = height + delta[:, 10:, 1]
        accumulate(diag, b, foot[:, :, 1], y - np.maximum(goal, 0.0008), vertical)
        accumulate(diag, b, foot[:, :, 1], y - 0.0005, 62000 * ramp(0.0004, -0.0025, y))
        change = band_solve(diag, one, two, b) * gain[:, None]
        change *= (0.63 if it < 10 or it >= 14 else 0.36) / np.maximum(1, np.max(abs(change[:, 6:]), 1) / 0.041)[
            :, None
        ]
        q, turn = retract(q, change)
        total = turn @ total
    return q, total


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    for ids in segments(meta, w):
        if len(ids) < 4:
            continue
        track = w[ids]
        if falls(meta[ids], track, fps).any():
            continue
        p = track[:, :, :, 3]
        dist = np.column_stack([norm(p[:, [j, j - 1]] - ball[ids, None]).min(1) for j in (1, 5)])
        clearance = dist.copy()
        for row, side in np.argwhere(dist < 0.54):
            clearance[row, side] = boot_clearance(track[row], model, mesh, 1 + side * 4, ball[ids[row]])
        safe = np.minimum.reduce(
            [
                clearance.min(1) - 0.073,
                p[:, 23, 1] - 0.52,
                p[:, 14, 1] - p[:, 23, 1] - 0.20,
                p[:, [8, 16], 1].min(1) - 0.27,
            ]
        )
        gain = protect(safe, fps)
        if not gain.any():
            continue
        base = p[:, NODES]
        obs = image_targets(base, cam[ids], uv[ids], good[ids], fps)
        support = contacts(track[:, model.bones] @ model.inv, pair, p, fps)
        q, total = solve(base, cam[ids], obs, support, gain, fps, clearance)
        out = rig(track, base, q, total)
        out[:, 12:15, :, :3] = track[:, 12:15, :, :3]
        out[:, 12:14, :, 3] = p[:, 12:14] + (out[:, 14, :, 3] - p[:, 14])[:, None]
        track[gain > 0] = out[gain > 0]
        untwist(track)
        clear_ground(track, model, pair, ball[ids], fps, dist, mesh)
        track = track.astype('<f4').astype(float)
        toe_guard(track, w[ids], model, pair, ball[ids], fps, dist, mesh)
        if np.any(clearance < 0.31):
            for row, side in np.argwhere(dist < 0.54):
                now = boot_clearance(track[row], model, mesh, 1 + side * 4, ball[ids[row]])
                old = clearance[row, side]
                if (old < 0.02 and abs(now - old) > 0.0005) or (old >= 0.02 and now < 0.02):
                    break
            else:
                w[ids] = track
            continue
        w[ids] = track


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'out', 'mesh', 'inputs']:
        parser.add_argument(name, type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    if args.out.resolve() == args.baseline.resolve():
        parser.error('Keep baseline separate')
    args.out.mkdir(parents=True, exist_ok=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    func = partial(
        fit,
        local=args.local,
        baseline=args.baseline,
        out=args.out,
        mesh=args.mesh,
        archive=read(args.inputs),
        process=update,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(func, keys):
            print(*record, flush=True)

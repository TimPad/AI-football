"""Fit visible joint motion while distinguishing a planted sole from a low swing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit
from kit_balance import shoe
from kit_dive import falls
from kit_motion import UP, XZ, apply, dot, norm, protect, ramp, read, segments, smooth, spin, unit
from kit_pose_solver import ENDS, NODES, D, band_solve, difference, jacobian, product, projection, retract, rhs, rig
from kit_relay import compatible, distances, swivel
from kit_reproject import accumulate
from kit_roll import toe_guard
from kit_stride import logs, patch_data, untwist
from scipy.ndimage import maximum_filter1d


def observations(base, cam, uv, good, fps, *, precise=True):
    """Estimate image residuals, keeping the camera and person clock fixed."""
    xy, j = projection(base, cam)
    size = norm(j[:, :, 1]).clip(10)
    r = np.where(good[:, :, None], uv - xy, 0.0)
    mag = norm(r) / size
    trust = good * ramp(0.36, 0.14, mag)
    # Downweight isolated peaks relative to the local trend, then bridge short gaps.
    sigma = 0.111 * fps
    mass = smooth(trust, sigma)
    avg = smooth(r * trust[:, :, None], sigma) / mass.clip(0.018)[:, :, None]
    trust *= ramp(0.22, 0.065, norm(r - avg) / size)
    support = smooth(trust, (0.043 if precise else 0.053) * fps)
    sharp = smooth(r * trust[:, :, None], (0.043 if precise else 0.053) * fps) / support.clip(0.03)[:, :, None]
    blend = ramp(0.015, 0.36, support)[:, :, None]
    mix = 0.85 if precise else 0.76
    estimate = (1 - mix * blend) * avg + mix * blend * sharp
    return xy + estimate, np.minimum(1.0, 0.34 * mass + 1.65 * support) * ramp(0.004, 0.072, mass)


def support_plan(height, step, run, fps):
    speed = norm(step) * fps
    near = ramp(0.037, 0.016, height)
    moving = ramp(1.95, 3.04, run)[:, None]
    firm = ramp(1.04, 0.7, speed) * ramp(0.055, 0.024, height)
    opposite = maximum_filter1d(firm[:, ::-1], max(3, round(0.113 * fps)), axis=0)
    # Treat a fast moving shoe opposite a loaded one as a swing. Look for
    # a short reliable plant when neither is carrying the player.
    swing = moving * ramp(2.4, 5.3, speed) * (0.62 + 0.38 * opposite)
    reach = np.zeros_like(speed)
    for side in range(2):
        ok = (moving[:, 0] > 0.25) & (near[:, side] > 0.4) & (speed[:, side] > 0.70) & (speed[:, side] < 5.9)
        ix = np.flatnonzero(ok)
        for group in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1):
            if not len(group):
                continue
            cost = speed[group, side] + 34 * height[group, side] + opposite[group, side] * 0.9
            for t in group[np.argsort(cost)]:
                patch = slice(max(0, t - 2), t + 3)
                if reach[patch, side].any():
                    continue
                budget = 6.1 - 0.79 * firm[patch, side].sum() - 0.66 * opposite[t, side]
                reach[t, side] = ramp(budget + 0.48, budget - 0.45, speed[t, side]) * near[t, side]
    swing = np.maximum(swing, moving * ramp(3.5, 5.9, speed) * 0.82) * (1 - 0.63 * reach)
    active = near * moving
    lock = 2.2e8 * firm**2 + 5.9e6 * reach**2 + 1.85e5 * active * ramp(4.2, 2.1, speed)
    return lock, active, swing, firm


def arc(swing, firm, height, guard, fps):
    """Follow through across toe-off without lifting a supporting foot."""
    projected = np.maximum(np.vstack((swing, [0, 0])), np.vstack(([0, 0], swing)))
    load = np.maximum(np.vstack((firm, [0, 0])), np.vstack(([0, 0], firm)))
    strength = smooth(projected, 0.048 * fps)
    weight = smooth(1.0 - load, 0.032 * fps)
    aim = 0.075 * ramp(0.01, 0.78, strength) * weight
    # If both feet have weak evidence of support, keep the slower, lower one
    # close unless there is a pronounced flight between two running stances.
    priority = height + 0.049 * strength
    planted = ramp(0.012, -0.022, priority - priority[:, ::-1])
    aim *= 1 - 0.83 * planted * ramp(0.079, 0.026, height) * ramp(0.42, 0.05, load[:, ::-1])
    return np.maximum(0, aim - height) * (1 - load) * guard


def roll(track, model, pair, desired, guard, fps):
    # Raise a trailing toe by dorsiflexion. Only pitch the boot if this
    # increases the clearance of the actual lowest vertex.
    skin = track[:, model.bones] @ model.inv
    for side, j in enumerate((1, 5)):
        p = track[:, :, :, 3]
        forward = p[:, j - 1] - p[:, j]
        foot = shoe(skin, pair[side])
        point = foot[np.arange(len(p)), :, foot[:, 1].argmin(1)] - p[:, j]
        axis = unit(np.cross(forward, UP))
        slope = np.cross(axis, point)[:, 1]
        turn = np.minimum(0.37, desired[:, side] / slope.clip(0.06)) * ramp(0.018, 0.089, slope)
        change = smooth(turn, 0.031 * fps) * guard[:, side] * ramp(0.001, 0.019, desired[:, side])
        r = spin(axis * change[:, None])
        track[:, j - 1 : j + 1, :, :3] = r[:, None] @ track[:, j - 1 : j + 1, :, :3]
        p[:, j - 1] = p[:, j] + apply(r, forward)


def heading_limit(q, jac, diag, one, two, b, fps):
    # Derivative of the shoulder/hip azimuth. Keep real changes of direction
    # and penalise high angular velocity without wrapping at +/- pi.
    across = q[:, [0, 6]] - q[:, [1, 7]]
    y = np.unwrap(np.arctan2(-across[:, :, 2], across[:, :, 0]), axis=0)
    speed = np.diff(y, axis=0)
    grad = np.cross(UP, across) / np.maximum(0.006, dot(across * XZ, across))[:, :, None]
    axis = (grad[:, :, None] @ (jac[:, [0, 6]] - jac[:, [1, 7]]))[:, :, 0]
    cost = 53000 * ramp(4.25, 6.0, abs(speed) * fps)
    difference(diag, one, two, b, axis, speed - np.clip(speed, -4.75 / fps, 4.75 / fps), cost, 1)


def shoulders(track, cam, obs, confidence, guard, fps):
    """Fit the two shoulder girdles independently, preserving the clavicle lengths."""
    from kit_motion import swing

    p = track[:, :, :, 3]
    xy, jac = projection(p[:, [10, 18]], cam)
    across = p[:, 10] - p[:, 18]
    yaw = np.unwrap(np.arctan2(-across[:, 2], across[:, 0]))
    rate = np.abs(np.gradient(yaw) * fps)
    gain = smooth(ramp(5.1, 2.1, maximum_filter1d(rate, round(0.21 * fps))), 0.063 * fps)
    normal_yaw = unit(np.cross(UP, across))
    for side, j in enumerate((10, 18)):
        offset = p[:, j] - p[:, j + 1]
        normal = unit(offset)
        plane = np.eye(3) - normal[:, :, None] * normal[:, None, :]
        scale = norm(jac[:, side, 1]).clip(10)
        mat = jac[:, side] @ plane / scale[:, None, None]
        err = (obs[:, side] - xy[:, side]) / scale[:, None]
        correction = apply(mat.swapaxes(1, 2), apply(np.linalg.inv(mat @ mat.swapaxes(1, 2) + 0.18 * np.eye(2)), err))
        weight = confidence[:, side]
        delta = smooth(correction * weight[:, None], 0.073 * fps) / smooth(weight, 0.073 * fps).clip(0.4)[:, None]
        delta *= 0.83 * guard[:, None] / np.maximum(1, norm(delta) / 0.040)[:, None]
        # While turning, constrain the component that changes shoulder yaw.
        tangent = apply(plane, normal_yaw)
        delta -= tangent * (dot(normal_yaw, delta) * (1 - gain) / (dot(tangent, tangent) + 0.002))[:, None]
        rot = swing(offset, offset + delta)
        track[:, j + 1, :, :3] = rot @ track[:, j + 1, :, :3]
        p[:, j - 2 : j + 1] += (apply(rot, offset) - offset)[:, None]


def solve(ref, model, pair, cam, uv, good, fps, dist, guard, *, precise, stance=None):
    base = ref[:, :, :, 3][:, NODES]
    obs, cred = observations(base, cam, uv, good, fps, precise=precise)
    orig = [shoe(ref[:, model.bones] @ model.inv, p) for p in pair]
    patch, high, step = [np.stack(v, 1) for v in zip(*(patch_data(x) for x in orig), strict=True)]
    floor = np.column_stack([x[:, 1].min(1) for x in orig])
    run = norm(np.diff(ref[:, 23, :, 3], axis=0)) * fps
    pressure, near, swing, firm = support_plan(high, step, run, fps)
    free = guard[:, None] * np.column_stack(
        [ramp(0.252, 0.35, d) if precise else protect(d - 0.39, fps) for d in dist.T]
    )
    lift = arc(swing, firm, floor, free, fps)
    track = ref.copy()
    shoulders(track, cam, obs, cred, guard, fps)
    base = track[:, :, :, 3][:, NODES]
    roll(track, model, pair, lift, free, fps)
    now = [shoe(track[:, model.bones] @ model.inv, p) for p in pair]
    ground = np.column_stack([x[:, 1].min(1) for x in now])
    i = np.arange(len(track) - 1)
    step = np.stack([x[i + 1, :, a] - x[i, :, a] for x, a in zip(now, patch.T, strict=True)], 1) * XZ
    hold = np.maximum(np.vstack(([0.0, 0.0], firm)), np.vstack((firm, [0.0, 0.0])))
    goal = np.maximum(0.0005, floor + lift - 0.245 * floor * ramp(0.035, 0.014, floor) * hold)
    vertical = 4900 + 2.55e5 * ramp(0.047, 0.015, floor) + 3.7e6 * hold
    if stance is not None:
        # Keep a supported heel or toe from the reference when both fits
        # put the same foot near the floor. Release it during the swing.
        vertex, confidence = stance
        observed = np.stack([x[i + 1, :, a] - x[i, :, a] for x, a in zip(now, vertex.T, strict=True)], 1) * XZ
        confidence = (
            confidence
            * ramp(0.095, 0.044, high)
            * ramp(3.35, 1.65, norm(observed) * fps)
            * ramp(2.15, 2.92, run)[:, None]
        )
        load = endpoint_max(confidence)
        goal -= load * np.maximum(0, goal - 0.012) * 0.68
        vertical += 2.9e5 * load
    q = base.copy()
    total = np.broadcast_to(np.eye(3), (len(base), 3, 3)).copy()
    dt = fps / 25
    reg = np.repeat([590, 420, 360, 760, 450, 630], 2)
    radius = np.repeat([0.052, 0.078, 0.079, 0.047, 0.085, 0.131], 2)
    acc = np.repeat([27200, 17200, 12500, 35000, 398000, 2550], 2)
    retain = np.repeat([0.05, 0.08, 0.08, 0.18, 1.0, 0.13], 2)[None, :, None]
    trust = np.repeat([68000, 24500, 19800, 63500, 17800, 11800], 2)
    # Slower trajectories can follow the observed joints more closely.
    drift = smooth(np.r_[run, run[-1]], fps * 0.13)
    if precise:
        trust = trust * (1 + ramp(3.25, 1.9, drift)[:, None] * np.repeat([1.55, 0.37, 0.45, 1.5, 1.22, 0.95], 2))
    else:
        trust = trust * (1 + ramp(3.1, 1.3, drift)[:, None] * np.repeat([0.75, 0.25, 0.25, 0.72, 0.28, 0.22], 2))
    axis = unit(base[:, 10:] - base[:, 6:8])
    mid = base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])
    pole = unit(mid - axis * dot(mid, axis)[:, :, None])
    margin = np.minimum(0.058, 0.98 * dot(pole, mid))
    toes = track[:, 0, :, 3] - track[:, 4, :, 3]
    for it in range(13):
        jac = jacobian(q) * guard[:, None, None, None]

        delta = q - base
        diag = product(jac * reg[None, :, None, None], jac)
        b = -rhs(jac * reg[None, :, None, None], delta)
        diag[:, np.arange(D), np.arange(D)] += 4.0

        one, two = np.zeros_like(diag[1:]), np.zeros_like(diag[2:])
        # Fit a small, slowly varying orientation offset. Avoid transferring
        # high-frequency detector jitter to the chest.
        heading_limit(q, jac, diag, one, two, b, fps)
        omega = logs(total)
        orient = np.eye(D)[3:6][None] * guard[:, None, None]
        accumulate(diag, b, orient, omega, np.array([850, 355, 850]) + 19000 * ramp(0.076, 0.19, norm(omega))[:, None])
        difference(diag, one, two, b, orient, np.diff(omega, axis=0), np.array([17200, 36000, 17200]) * dt**2, 1)
        difference(diag, one, two, b, orient, np.diff(omega, 2, axis=0), np.array(36000 * dt**4), 2)
        penalty = np.maximum(0.0, 1 - radius / norm(delta).clip(1.0e-6))
        accumulate(diag, b, jac, delta * penalty[:, :, None], penalty[:, :, None] * 32000)
        xy, j = projection(q, cam)
        scale = norm(j[:, :, 1]).clip(10)
        residual = (xy - obs) / scale[:, :, None]
        weight = cred * trust / np.sqrt(1 + (norm(residual) / 0.068) ** 2)
        accumulate(diag, b, (j / scale[:, :, None, None]) @ jac, residual, weight[:, :, None])
        difference(diag, one, two, b, jac, np.diff(delta + base * retain, 2, axis=0), acc[None, :, None] * dt**4, 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(530 * dt**2), 1)
        bend = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        row = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, row, bend - margin, 32000 * (bend < margin))
        bones = q[:, ENDS] - q[:, ENDS - 2]
        drift = np.diff(bones, axis=0)
        speed = norm(drift) / norm(bones[:-1]).clip(1e-6)
        difference(
            diag,
            one,
            two,
            b,
            jac[:, ENDS] - jac[:, ENDS - 2],
            drift,
            1640 * ramp(0.24, 0.45, speed * dt)[:, :, None],
            1,
        )
        foot = jac[:, 10:]
        shift = step + np.diff(delta[:, 10:], axis=0) * XZ
        rate = norm(shift) * fps
        if it in (5, 9):
            pressure += 2.6e6 * near * ramp(2.3, 1.14, rate)
        difference(diag, one, two, b, foot, shift, pressure[:, :, None] * XZ, 1)
        if stance is not None:
            locked = observed + np.diff(delta[:, 10:], axis=0) * XZ
            difference(diag, one, two, b, foot, locked, 2.1e6 * confidence[:, :, None] * XZ, 1)
        target = np.minimum(norm(step) * fps, 2.7 + 0.21 * np.maximum(0, norm(step) * fps - 2.7))
        excess = np.maximum(0, rate - target)
        difference(
            diag,
            one,
            two,
            b,
            foot,
            unit(shift) * excess[:, :, None] / fps,
            (near * 120000 * ramp(-0.4, 0.16, rate - target))[:, :, None] * XZ,
            1,
        )
        y = ground + delta[:, 10:, 1]
        accumulate(diag, b, foot[:, :, 1], y - goal, vertical)
        accumulate(diag, b, foot[:, :, 1], y - 0.0005, 3.0e5 * ramp(0.0004, -0.002, y))
        # A low dribble is constrained in world space even if hidden in the broadcast.
        accumulate(
            diag,
            b,
            foot,
            delta[:, 10:],
            (2.7e8 * (ramp(0.359, 0.25, dist) if precise else ramp(0.406, 0.248, dist)) ** 4)[:, :, None],
        )
        rel = toes + delta[:, 10] - delta[:, 11]
        normal = unit(rel)
        row = normal[:, None] @ (foot[:, 0] - foot[:, 1])
        gap = norm(rel) - 0.124
        accumulate(diag, b, row, gap[:, None], 1.3e6 * (gap[:, None] < 0))
        change = band_solve(diag, one, two, b) * guard[:, None]

        change *= 0.69 / np.maximum(1, np.max(abs(change[:, 6:]), 1) / 0.045)[:, None]
        q, turn = retract(q, change)
        total = turn @ total
    return rig(track, base, q, total)


def endpoint_max(edges):
    return np.maximum(np.vstack(([0.0, 0.0], edges)), np.vstack((edges, [0.0, 0.0])))


def damp_turn(track, ref, guard, fps):
    """Redistribute very high shoulder rates around the upper spine."""
    from kit_motion import stabilize
    from kit_surge import heading, sweeps

    p = track[:, :, :, 3]
    yaw = heading(p)
    raw = heading(ref[:, :, :, 3])
    speed = np.abs(np.diff(yaw)) * fps
    excess = ramp(4.35, 6.1, speed)
    if not excess.any():
        return
    shift = stabilize(yaw, 3.8 * excess, 3.3 * (fps / 25) ** 4) - yaw
    region = smooth(maximum_filter1d(np.r_[excess, 0.0], round(0.25 * fps)), 0.045 * fps)
    twist = guard * region * 0.84 * np.clip(shift, -0.13, 0.13)
    if sweeps(yaw + twist, fps):
        twist = guard * np.arctan2(np.sin(raw - yaw), np.cos(raw - yaw))
    turn = spin(UP * twist[:, None])
    track[:, 20, :, :3] = turn @ track[:, 20, :, :3]
    for j, k in [(11, 8), (19, 16), (15, 12)]:
        arm = p[:, j] - p[:, 20]
        p[:, k : j + 1] += (apply(turn, arm) - arm)[:, None]
    for j in (11, 19):
        # The shoulder follows its clavicle. Translate the distal chain
        # without twisting the wrist or elbow.
        off = p[:, j - 1] - p[:, j]
        p[:, j - 3 : j] += (apply(turn, off) - off)[:, None]
        track[:, j, :, :3] = turn @ track[:, j, :, :3]


def proximity(ref, ball, model, mesh):
    """Use the skinned boot gap instead of a large sphere around either ankle."""
    from kit_impact import boot_clearance

    distance = distances(ref, ball)
    for t, side in np.argwhere(distance < 0.44):
        gap = boot_clearance(ref[t], model, mesh, 1 + side * 4, ball[t])
        distance[t, side] = 0.229 + 1.54 * np.clip(gap, -0.075, 0.18)
    return distance


def finish(track, ref, meta, model, pair, b, fps, mesh, *, precise):
    """Project the final sole path after angular limits and FK."""
    from kit_axis import reposition
    from kit_relay import settle

    base = track.copy()
    p = ref[:, :, :, 3]
    dist = proximity(ref, b, model, mesh) if precise else distances(ref, b)
    low = falls(meta, ref, fps)
    guard = protect(
        np.minimum.reduce(
            [1.0e-12 - low, p[:, 23, 1] - 0.52, p[:, 14, 1] - p[:, 23, 1] - 0.24, p[:, [8, 16], 1].min(1) - 0.25]
        ),
        fps,
    )
    run = norm(np.diff(p[:, 23], axis=0)) * fps
    if not guard.any():
        return base
    damp_turn(track, ref, guard, fps)
    free = guard[:, None] * np.column_stack(
        [ramp(0.249, 0.317, d) if precise else protect(d - 0.36, fps) for d in dist.T]
    )
    surfaces = [shoe(track[:, model.bones] @ model.inv, v) for v in pair]
    heights = np.column_stack([x[:, 1].min(1) for x in surfaces])
    _, high, step = [np.stack(v, 1) for v in zip(*(patch_data(x) for x in surfaces), strict=True)]
    speed = norm(step) * fps
    fast = ramp(2.0, 3.04, run[:, None])
    moving = fast * ramp(1.05, 3.7, speed) * ramp(0.047, 0.019, high)
    load = endpoint_max(ramp(1.03, 0.718, speed) * ramp(0.040, 0.02, high))
    if not moving.any():
        return track if compatible(track, ref, dist, b, model, mesh) else base
    # Keep one low foot when there is no evidence for a flight phase.
    active = endpoint_max(moving)
    confidence = smooth(active, 0.036 * fps) * 0.39 + 0.61 * active
    lifted = confidence + 0.55 * ramp(0.002, 0.06, heights)
    score = ramp(-0.095, 0.046, lifted - lifted[:, ::-1])
    other = maximum_filter1d(load[:, ::-1], max(3, round(0.16 * fps)), axis=0)
    goal = ((0.034 if precise else 0.033) + 0.013 * other) * ramp(0.03, 0.52, confidence) * (0.68 + 0.32 * score)
    goal *= 1 - 0.6 * (1 - score) * (1 - other)
    delta_y = np.maximum(0, goal - heights) * (1 - load) * free
    roll(track, model, pair, delta_y, free, fps)
    skin = track[:, model.bones] @ model.inv
    for side, j in enumerate((1, 5)):
        ground = shoe(skin, pair[side])[:, 1].min(1)
        dy = heights[:, side] + delta_y[:, side] - ground
        d = settle(step[:, side], high[:, side], run, free[:, side], fps)
        d *= np.minimum(1, 0.033 / norm(d).clip(1.0e-9))[:, None]
        # Share the vertical correction with the ankle only where the toe
        # rotation cannot clear the floor by itself.
        d[:, 1] = np.clip(dy, 0, 0.023)
        axis = unit(track[:, j, :, 3] - track[:, j + 1, :, 3])
        normal = dot(d, axis)
        fraction = 0.68 * ramp(0.009, 0.027, norm(d))
        d -= axis * (normal * fraction)[:, None]
        d *= 0.70
        if norm(d).max() > 0.0001:
            reposition(track, j, d)
    swivel(track, guard, fps)
    untwist(track)
    pinned = guard == 0
    clear_ground(track, model, pair, b, fps, dist, mesh, pinned=pinned)
    track[pinned] = ref[pinned]
    toe_guard(track, base, model, pair, b, fps, dist, mesh)
    track[pinned] = ref[pinned]
    if not compatible(track, ref, dist, b, model, mesh):
        return base
    return track


def process(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh, *, precise):
    for ids in segments(meta, w):
        if len(ids) < 5:
            continue
        ref = w[ids]
        p = ref[:, :, :, 3]
        b = ball[ids]
        dist = proximity(ref, b, model, mesh) if precise else distances(ref, b)
        guard = protect(
            np.minimum.reduce(
                [
                    1.0e-12 - falls(meta[ids], ref, fps),
                    p[:, 23, 1] - 0.52,
                    p[:, 14, 1] - p[:, 23, 1] - 0.24,
                    p[:, [8, 16], 1].min(1) - 0.25,
                    dist.min(1) - 0.267,
                ]
            ),
            fps,
        )
        if not guard.any():
            continue
        track = solve(ref, model, pair, cam[ids], uv[ids], good[ids], fps, dist, guard, precise=precise)
        swivel(track, guard, fps)
        untwist(track)
        clear_ground(track, model, pair, b, fps, dist, mesh)
        toe_guard(track, ref, model, pair, b, fps, dist, mesh)
        track[guard == 0] = ref[guard == 0]
        if (guard == 0).any():
            clear_ground(track, model, pair, b, fps, dist, mesh, pinned=guard == 0)
            track[guard == 0] = ref[guard == 0]
        gap = norm(track[:, 0, :, 3] - track[:, 4, :, 3])
        previous = norm(ref[:, 0, :, 3] - ref[:, 4, :, 3])
        if np.any((gap < 0.115) & (previous >= 0.115)):
            toe_guard(track, ref, model, pair, b, fps, dist, mesh)
            track[guard == 0] = ref[guard == 0]
        if compatible(track, ref, dist, b, model, mesh):
            w[ids] = track
        w[ids] = finish(w[ids].astype('<f4').astype(float), ref, meta[ids], model, pair, b, fps, mesh, precise=precise)


def choose(ref, soft, precise, model, pair, fps):
    """Choose one continuous solution using only world motion, never validation landmarks."""
    from kit_surge import heading, sweeps

    run = norm(np.diff(ref[:, 23, :, 3], axis=0)) * fps
    fast = run >= 3.0
    orig = [shoe(ref[:, model.bones] @ model.inv, p) for p in pair]
    patches = [patch_data(x) for x in orig]
    i = np.arange(len(run))

    def score(w):
        pose = w[:, :, :, 3]
        acc = norm(np.diff(pose[:, [2, 6]], 2, axis=0)) * fps**2
        risk = 2.1 * np.percentile(acc, 95) + 0.11 * acc.max()
        risk += 50 * len(sweeps(heading(pose), fps))
        risk += 0.26 * np.sum(abs(np.diff(heading(pose, 3, 7))) * fps > 6.28)
        for basis, (vertex, high, step) in zip(pair, patches, strict=True):
            x = shoe(w[:, model.bones] @ model.inv, basis)
            _, height, new = patch_data(x)
            fixed = norm((x[i + 1, :, vertex] - x[i, :, vertex]) * XZ) * fps
            low = (high <= 0.02) & fast
            quiet = low & (norm(step) * fps <= 0.7)
            risk += 2.6 * np.sum(fast & (height <= 0.02) & (norm(new) * fps > 0.7))
            risk += 2.3 * np.sum(low & (fixed > 0.7)) + 0.21 * fixed[low].sum()
            risk += 3.0 * np.sum(quiet & ((height > 0.02) | (fixed > 0.7)))
        return risk

    if np.array_equal(soft, precise):
        return soft
    a, b = score(soft), score(precise)
    return precise if b < a + 0.48 else soft


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    args = (model, pair, ball, fps, cam, face, uv, good, mesh)
    base = w.copy()
    soft = w.copy()
    process(key, local, meta, soft, *args, precise=False)
    process(key, local, meta, w, *args, precise=True)
    for g in segments(meta, base):
        if len(g) >= 5:
            a, b = (x[g].astype('<f4').astype(float) for x in (soft, w))
            w[g] = choose(base[g], a, b, model, pair, fps)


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

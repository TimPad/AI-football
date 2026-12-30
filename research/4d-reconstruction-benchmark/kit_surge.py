"""Remove excess winding and fit fast ground contacts on the frozen Man Base rig."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit, reposition
from kit_balance import shoe
from kit_dive import falls
from kit_grip import image_targets, schedule
from kit_impact import boot_clearance
from kit_motion import (
    UP,
    XZ,
    apply,
    dot,
    norm,
    polar,
    protect,
    ramp,
    read,
    segments,
    smooth,
    spin,
    stabilize,
    swing,
    toward,
    unit,
)
from kit_pose_solver import ENDS, NODES, D, band_solve, difference, jacobian, product, projection, retract, rhs, rig
from kit_reproject import accumulate
from kit_roll import toe_guard
from kit_stride import patch_data, untwist
from scipy.ndimage import maximum_filter1d


def heading(p, a=10, b=18):
    across = p[:, a] - p[:, b]
    return np.unwrap(np.arctan2(-across[:, 2], across[:, 0]))


def sweeps(yaw, fps):
    """Find sustained same-direction spins, keeping natural half turns."""
    speed = np.rad2deg(np.diff(smooth(yaw, 0.041 * fps))) * fps
    windows = []
    for sign in (-1, 1):
        active = sign * speed > 212
        edges = np.flatnonzero(active)
        for group in np.split(edges, np.flatnonzero(np.diff(edges) > round(0.16 * fps)) + 1):
            if len(group) < 0.34 * fps:
                continue
            i, j = group[0], group[-1] + 1
            while i > 0 and speed[i - 1] * sign > 38:
                i -= 1
            while j < len(speed) and speed[j] * sign > 38:
                j += 1
            angle = np.rad2deg(yaw[j] - yaw[i]) * sign
            if angle < 272 or angle * fps / (j - i) < 242:
                continue
            if np.max(sign * speed[i:j]) < 357:
                continue
            pad = round(0.135 * fps)
            windows.append((max(0, i - pad), min(len(yaw) - 1, j + pad)))
    return sorted(windows)


def bridge(yaw, lo, hi, fps):
    """Take a short arc with the two observed endpoint headings."""
    span = yaw[hi] - yaw[lo]
    residual = span - 2 * np.pi * np.rint(span / (2 * np.pi))
    t = np.linspace(0, 1, hi - lo + 1)
    target = yaw[lo] + residual * (t * t * (3 - 2 * t))
    fade = ramp(0, 0.15 * fps, np.minimum(t, 1 - t) * (hi - lo))
    d = target - yaw[lo : hi + 1]
    d -= np.where(t > 0.5, 2 * np.pi * np.rint(d[-1] / (2 * np.pi)), 0)
    d *= fade
    return d


def soft_turn(p, fps):
    """Only redistribute excess yaw velocity. Do not orient a defender along their velocity."""
    a = heading(p)
    b = heading(p, 3, 7)
    combined = 0.66 * a + 0.34 * b
    v = abs(np.diff(combined)) * fps
    pressure = ramp(3.2, 6.6, v)
    if not np.any(pressure):
        return np.zeros(len(a))
    dt = fps / 25
    slope = pressure * dt**2 * 9
    target = stabilize(combined, slope, 8 * dt**4)
    d = np.clip(target - combined, -0.29, 0.29)
    env = maximum_filter1d(np.r_[pressure, 0], round(0.25 * fps))
    return smooth(d * smooth(env, 0.055 * fps), 0.049 * fps)


def carry(out, coverage, model, fps):
    """Keep the original stride and camera clock while removing a spurious torso roll."""
    p = out[:, :, :, 3]
    velocity = smooth(np.gradient(p[:, 23], axis=0) * fps * XZ, 0.093 * fps)
    gain = coverage * ramp(1.0, 3.55, norm(velocity))
    chest = unit(0.5 * (p[:, 10] + p[:, 18]) - p[:, 22])
    target = unit(UP + 0.19 * unit(velocity))
    core = swing(chest, unit(chest * (1 - 0.82 * gain[:, None]) + target * (0.82 * gain[:, None])))
    nodes = [22, 21, 20, 11, 10, 9, 8, 19, 18, 17, 16, 15]
    turn = core[:, None]
    around = p[:, 22, None]
    positions = around + (p[:, nodes + [14]] - around) @ core.swapaxes(1, 2)
    p[:, nodes + [14]] = positions
    out[:, nodes, :, :3] = turn @ out[:, nodes, :, :3]
    # The neck follows the corrected chest. Avoid transferring a side tilt
    # from the implausible spin to the head.
    ahead = unit(np.cross(p[:, 10] - p[:, 18], UP))
    head = polar((out[:, 14] @ model.inv[model.bones.index(14)])[:, :, :3])
    look = unit(head[:, :, 2] * XZ)
    lateral = np.cross(UP, ahead)
    angle = np.arctan2(dot(lateral, look), dot(ahead, look))
    glance = smooth(np.clip(angle, -0.78, 0.78), 0.11 * fps)
    axis = apply(spin(UP * glance[:, None]), ahead)
    side = np.cross(UP, axis)
    front = unit(axis - 0.18 * UP)
    basis = np.stack((side, np.cross(front, side), front), axis=2)
    correction = toward(head, basis, 0.86 * coverage) @ head.swapaxes(1, 2)
    out[:, 12:15, :, :3] = correction[:, None] @ out[:, 12:15, :, :3]
    return correction


def refine_turn(track, fps, model, dist, guard):
    p = track[:, :, :, 3]
    yaw = heading(p)
    torso = np.zeros(len(track))
    head = torso.copy()
    coverage = torso.copy()
    rotation = track[:, model.bones] @ model.inv
    forward = rotation[:, model.bones.index(14), :, 2]
    look = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    for lo, hi in sweeps(yaw, fps):
        # Remove winding only between ball contacts. Choose an uninterrupted
        # part of a double turn when one of the turns contains a real kick.
        free = np.arange(lo, hi + 1)[(dist[lo : hi + 1].min(1) > 0.277) & (guard[lo : hi + 1] >= 1)]
        if not len(free):
            continue
        chunks = np.split(free, np.flatnonzero(np.diff(free) > 1) + 1)
        part = max(chunks, key=lambda g: abs(yaw[g[-1]] - yaw[g[0]]))
        lo, hi = part[0], part[-1]
        sl = slice(lo, hi + 1)
        if coverage[sl].any() or hi - lo < 0.44 * fps or abs(yaw[hi] - yaw[lo]) < np.deg2rad(258):
            continue
        phase = np.arange(hi - lo + 1)
        mix = ramp(0, 0.18 * fps, np.minimum(phase, phase[::-1]))
        torso[sl] = bridge(yaw, lo, hi, fps)
        if abs(look[hi] - look[lo]) > np.deg2rad(235):
            head[sl] = bridge(look, lo, hi, fps)
        coverage[sl] = mix
    minor = soft_turn(p, fps) * (1 - coverage) * guard * protect(dist.min(1) - 0.33, fps)
    change = torso + minor
    if not np.any(abs(change) > 1.0e-6):
        return track.copy()
    # Twist around the pelvis, then reconstruct the limb chains, leaving
    # their world-space support targets independent of the yaw correction.
    if coverage.any():
        motion = smooth(np.gradient(p[:, 23], axis=0) * fps * XZ, 0.1 * fps)
        forward = np.cross(p[:, 10] - p[:, 18], UP)
        front = apply(spin(change[:, None] * UP), unit(forward))
        bend = np.arctan2(dot(motion, np.cross(UP, front)), dot(motion, front))
        amount = coverage * ramp(1.65, 3.3, norm(motion)) * ramp(2.61, 1.58, abs(bend))
        adjust = smooth(np.clip(bend, -1.25, 1.25) * amount, 0.09 * fps) * coverage * 0.78
        change += adjust
        torso += adjust
    r = spin(change[:, None] * UP)
    out = track.copy()
    q = out[:, :, :, 3]
    q[:, :24] = p[:, 23, None] + (p[:, :24] - p[:, 23, None]) @ r.swapaxes(1, 2)
    out[:, :24, :, :3] = r[:, None] @ track[:, :24, :, :3]
    h = spin(head[:, None] * UP)
    out[:, 12:15, :, :3] = h[:, None] @ track[:, 12:15, :, :3]
    q[:, 12:14] = q[:, 14, None] + (p[:, 12:14] - p[:, 14, None]) @ h.swapaxes(1, 2)
    if coverage.any():
        correction = carry(out, coverage, model, fps)
        q[:, 12:14] = q[:, 14, None] + (p[:, 12:14] - p[:, 14, None]) @ (correction @ h).swapaxes(1, 2)
    for side, ankle in enumerate((1, 5)):
        hip = ankle + 2
        toe = ankle - 1
        right = ramp(0.31, 0.52, dist[:, side])
        # Preserve a kick in world space. A free boot can unwind around the ankle.
        foot = rotation[:, model.bones.index(ankle), :, 2]
        boot_yaw = np.unwrap(np.arctan2(foot[:, 0], foot[:, 2]))
        desired = yaw + torso + (0.105 if side == 0 else -0.105)
        delta = desired - boot_yaw
        delta = np.arctan2(np.sin(delta), np.cos(delta))
        boot = spin(UP * (delta * coverage * right)[:, None])
        out[:, toe : ankle + 1, :, :3] = boot[:, None] @ track[:, toe : ankle + 1, :, :3]
        q[:, toe] = q[:, ankle] + apply(boot, p[:, toe] - p[:, ankle])
        original = p[:, ankle] - p[:, hip]
        lead = apply(spin(UP * (yaw + torso)[:, None]), np.broadcast_to([0.0, 0.0, 1.0], original.shape))
        lateral = np.cross(UP, lead)
        width = dot(original, lateral)
        lo, hi = (-0.076, 0.24) if side == 0 else (-0.24, 0.076)
        target = p[:, ankle] + (np.clip(width, lo, hi) - width)[:, None] * lateral * (coverage * right)[:, None]
        # Align the rotated thigh/shin using the original bend plane.
        reposition(out, ankle, target - q[:, ankle])
    return out


def stance(height, step, run, fps, *, firm=True):
    """Anchor a reachable part of stance, not an entire low swing."""
    speed = norm(step) * fps
    fast = ramp(2.15, 3.05, run)[:, None]
    low = ramp(0.034, 0.013, height)
    near = low * fast
    planted = ramp(1.45, 0.64, speed) * ramp(0.071, 0.032, height)
    # Choose the lowest-cost short contact in each fast low pass.
    # A two-frame push can be legitimate at the front of a sprinting shoe.
    score = speed + 48 * height
    score += 0.31 * np.maximum(0, 3.2 - speed[:, ::-1])
    score += 0.45 * ramp(0.043, 0.008, height[:, ::-1])
    lock = np.zeros_like(speed)
    for side in range(2):
        eligible = (near[:, side] > 0.28) & (speed[:, side] < 5.9)
        edges = np.flatnonzero(eligible)
        for group in np.split(edges, np.flatnonzero(np.diff(edges) > 1) + 1):
            if not len(group):
                continue
            if np.min(speed[group, side]) < 0.68:
                continue
            j = group[np.argmin(score[group, side])]
            if planted[j, 1 - side] > 0.75:
                continue
            lock[j, side] = near[j, side] * ramp(5.9, 4.35, speed[j, side])
    chosen = schedule(height, step, run, fps)
    lock = np.maximum(lock, chosen * ramp(0.038, 0.018, height) * fast)
    if firm:
        weight = planted**3 * 2.7e8 + lock**2 * 4.5e6 + near * ramp(5.4, 3.9, speed) * 1.1e5
    else:
        weight = planted**3 * 2.7e8 + lock**2 * 1.75e6 + near * ramp(5.18, 3.83, speed) * 8.8e4
    # Lower the upper tail continuously, distributing corrections through
    # adjacent swing frames, rather than pinning a full moving foot to the court.
    speed_target = np.minimum(speed, 3.03 + 0.132 * np.maximum(speed - 3.03, 0))
    return weight, near, speed_target


def solve(track, reference, pair, model, cam, uv, good, fps, dist, guard, *, firm, policy=None):
    base = track[:, :, :, 3][:, NODES]
    init = reference[:, :, :, 3][:, NODES]
    ref = [shoe(reference[:, model.bones] @ model.inv, b) for b in pair]
    shoe_xyz = [shoe(track[:, model.bones] @ model.inv, b) for b in pair]
    h = np.stack([x[:, 1].min(1) for x in shoe_xyz], 1)
    goal = np.stack([x[:, 1].min(1) for x in ref], 1)
    known = [patch_data(x) for x in ref]
    _, high, slip = [np.stack(group, 1) for group in zip(*known, strict=True)]
    i = np.arange(len(track) - 1)
    step = np.stack([x[i + 1, :, a] - x[i, :, a] for x, (a, _, _) in zip(shoe_xyz, known, strict=True)], 1) * XZ
    run = norm(np.diff(reference[:, 23, :, 3], axis=0)) * fps
    pressure, near, speed_target = (stance if policy is None else policy.stance)(high, slip, run, fps, firm=firm)
    obs, conf = image_targets(init, cam, uv, good, fps)
    q = base.copy()
    dt = fps / 25
    rad = np.array([0.055] * 2 + [0.07] * 4 + [0.056] * 2 + [0.104] * 2 + [0.154] * 2)
    reg = np.array([315] * 2 + [227] * 4 + [420] * 2 + [120] * 2 + [120] * 2)
    acc = np.array([20000] * 2 + [14300] * 4 + [29000] * 2 + [43000] * 2 + [1980] * 2)
    keep = np.array([0.09] * 2 + [0.12] * 4 + [0.2] * 2 + [0.67 if firm else 0.56] * 2 + [0.08] * 2)[None, :, None]
    axis = unit(base[:, 10:] - base[:, 6:8])
    pole = base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])
    pole = unit(pole - axis * dot(pole, axis)[:, :, None])
    margin = np.minimum(0.062, 0.99 * dot(pole, base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])))
    turn = np.broadcast_to(np.eye(3), (len(base), 3, 3)).copy()
    trust = (
        [7900] * 2 + [5700] * 4 + [9000] * 2 + [5500] * 2 + [5500] * 2
        if firm
        else [6100] * 2 + [4400] * 4 + [7400] * 2 + [4800] * 2 + [4400] * 2
    )
    if policy is not None:
        policy.tune(acc, keep, reg, rad, trust)
    for it in range(16 if firm else 14):
        jac = jacobian(q) * guard[:, None, None, None]
        # Keep the new heading even if the image observations swapped sides.
        jac[:, :, :, 3:6] = 0
        delta = q - base
        diag = product(jac * reg[None, :, None, None], jac)
        b = -rhs(jac * reg[None, :, None, None], delta)
        diag[:, np.arange(D), np.arange(D)] += 3
        one, two = np.zeros_like(diag[1:]), np.zeros_like(diag[2:])
        excess = np.maximum(0, 1 - rad / norm(delta).clip(1.0e-6))
        accumulate(diag, b, jac, delta * excess[:, :, None], excess[:, :, None] * 12000)
        xy, j = projection(q, cam)
        size = norm(j[:, :, 1]).clip(10)
        residual = (xy - obs) / size[:, :, None]
        weight = conf * np.array(trust) / np.sqrt(1 + (norm(residual) / 0.098) ** 2)
        accumulate(diag, b, (j / size[:, :, None, None]) @ jac, residual, weight[:, :, None])
        difference(diag, one, two, b, jac, np.diff(delta + base * keep, 2, axis=0), acc[None, :, None] * dt**4, 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(120 * dt**2), 1)
        bend = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        row = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, row, bend - margin, 15000.0 * (bend < margin))
        bones = q[:, ENDS] - q[:, ENDS - 2]
        drift = np.diff(bones, axis=0)
        speed = norm(drift) / norm(bones[:-1]).clip(1.0e-6)
        difference(
            diag,
            one,
            two,
            b,
            jac[:, ENDS] - jac[:, ENDS - 2],
            drift,
            1700 * ramp(0.235, 0.455, speed * dt)[:, :, None],
            1,
        )
        feet = jac[:, 10:]
        shift = step + np.diff(delta[:, 10:], axis=0) * XZ
        # Tighten only contacts which the first iterations can nearly
        # stabilise. Adjacent toe-off frames remain free to move.
        if policy is not None:
            pressure = policy.reweight(pressure, near, norm(shift) * fps, it)
        elif firm and it == 7:
            pressure = pressure + 1.85e6 * near * ramp(2.85, 1.05, norm(shift) * fps)
        difference(diag, one, two, b, feet, shift, pressure[:, :, None] * XZ, 1)
        # One-sided penalty for overshoot; never accelerates a correct stance.
        rate = norm(shift) * fps
        over = rate - speed_target
        force = (near * (61000 if firm else 72000) + 2600 * ramp(0.06, 0.018, high)) * ramp(-0.55, 0.09, over)
        direction = unit(shift)
        j0 = (direction[:, :, None] @ feet[:-1])[:, :, 0]
        j1 = (direction[:, :, None] @ feet[1:])[:, :, 0]
        z = j1 * force[:, :, None]
        err = np.maximum(0, over) / fps
        diag[:-1] += product(j0 * force[:, :, None], j0)
        diag[1:] += product(z, j1)
        one -= product(z, j0)
        b[:-1] += rhs(j0 * force[:, :, None], err)
        b[1:] -= rhs(z, err)
        # Preserve floor height, including roll-off, even under pressure.
        y = h + delta[:, 10:, 1]
        vertical = 5800 + 260000 * ramp(0.057, 0.013, goal)
        accumulate(
            diag, b, feet[:, :, 1], y - np.maximum(0.0005, goal * (1 - 0.30 * ramp(0.052, 0.012, goal))), vertical
        )
        accumulate(diag, b, feet[:, :, 1], y - 0.0005, 115000 * ramp(0.001, -0.0025, y))
        if policy is None:
            accumulate(diag, b, feet, delta[:, 10:], (1.8e6 * ramp(0.41, 0.19, dist) ** 4)[:, :, None])
        else:
            policy.strike(diag, b, feet, delta[:, 10:], dist)
        change = band_solve(diag, one, two, b) * guard[:, None]
        change *= 0.65 / np.maximum(1, np.max(abs(change[:, 6:]), 1) / 0.043)[:, None]
        q, _ = retract(q, change)
    return rig(track, base, q, turn)


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh, *, firm=True):
    for ids in segments(meta, w):
        if len(ids) < 5:
            continue
        ref = w[ids]
        p = ref[:, :, :, 3]
        b = ball[ids]
        dist = np.column_stack([norm(p[:, [j, j - 1]] - b[:, None]).min(1) for j in (1, 5)])
        low = falls(meta[ids], ref, fps)
        guard = protect(
            np.minimum.reduce(
                [0.001 - low, p[:, 23, 1] - 0.52, p[:, 14, 1] - p[:, 23, 1] - 0.24, p[:, [8, 16], 1].min(1) - 0.25]
            ),
            fps,
        )
        if not guard.any() or low.any():
            continue
        track = refine_turn(ref, fps, model, dist, guard)
        diff = norm(track[:, 10, :, 3] - p[:, 10])
        run = norm(np.diff(p[:, 23], axis=0)) * fps
        if not (run > 2.25).any() and diff.max() < 0.002:
            continue
        activity = maximum_filter1d(np.r_[ramp(2.1, 2.95, run), 0], round(0.48 * fps))
        activity = np.maximum(activity, maximum_filter1d(ramp(0.001, 0.025, diff), round(0.39 * fps)))
        gain = guard * protect(dist.min(1) - 0.265, fps) * smooth(activity, 0.066 * fps)
        if np.any(gain):
            track = solve(track, ref, pair, model, cam[ids], uv[ids], good[ids], fps, dist, gain, firm=firm)
        untwist(track)
        clear_ground(track, model, pair, b, fps, dist, mesh)
        toe_guard(track, ref, model, pair, b, fps, dist, mesh)
        track = track.astype('<f4').astype(float)
        for t, side in np.argwhere(dist < 0.54):
            j = 1 + side * 4
            old = boot_clearance(ref[t], model, mesh, j, b[t])
            now = boot_clearance(track[t], model, mesh, j, b[t])
            if (old < 0.02 and abs(now - old) > 0.0005) or (old >= 0.02 and now < 0.02):
                break
        else:
            w[ids] = track


def risk(track, base, fps):
    p = track[:, :, :, 3]
    q = base[:, :, :, 3]
    root = norm(p[:, 23] - q[:, 23]).max()
    bend = norm(np.diff(p[:, [2, 6]], 2, axis=0)) * fps**2
    tail = np.percentile(bend, 95)
    return 125 * max(0, root - 0.114) + tail + 0.16 * np.max(bend)


def choose(meta, reference, firm, soft, fps):
    """Use one pressure policy per continuous track. No splicing within a stride."""
    result = firm.copy()
    for ids in segments(meta, reference):
        if len(ids) < 5 or np.array_equal(firm[ids], soft[ids]):
            continue
        base = reference[ids]
        candidates = (firm[ids], soft[ids])
        winding = [len(sweeps(heading(x[:, :, :, 3]), fps)) for x in candidates]
        if winding[0] != winding[1]:
            lighter = winding[1] < winding[0]
        elif np.array_equal(candidates[1], base):
            lighter = False
        else:
            lighter = risk(candidates[0], base, fps) > risk(candidates[1], base, fps) + 1.2
        if lighter:
            result[ids] = candidates[1]
    return result


def adapt(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    args = (model, pair, ball, fps, cam, face, uv, good, mesh)
    base = w.copy()
    alternative = w.copy()
    update(key, local, meta, w, *args, firm=True)
    update(key, local, meta, alternative, *args, firm=False)
    w[:] = choose(meta, base, w.astype('<f4').astype(float), alternative.astype('<f4').astype(float), fps)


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
        process=adapt,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(func, keys):
            print(*record, flush=True)

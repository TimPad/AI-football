"""Couple short stance locks with knee deceleration and ball-aware turn recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit, reposition
from kit_balance import shoe
from kit_dive import falls
from kit_impact import boot_clearance
from kit_motion import UP, XZ, apply, dot, norm, protect, ramp, read, segments, smooth, spin, unit
from kit_reproject import accumulate
from kit_roll import toe_guard
from kit_stride import patch_data, untwist
from kit_surge import bridge, carry, heading, solve, sweeps
from scipy.linalg import solveh_banded


class Support:
    """Prioritise preserving quiet soles, then pick short reachable locks among moving ones."""

    def __init__(self, offset, track):
        self.toe = track[:, 0, :, 3] - track[:, 4, :, 3]
        self.offset = offset

    @staticmethod
    def stance(height, step, run, fps, *, firm):
        speed = norm(step) * fps
        low = ramp(0.038, 0.016, height)
        near = low * ramp(1.7, 2.98, run[:, None])
        fixed = ramp(1.02, 0.72, speed) * ramp(0.053, 0.022, height)
        lock = np.zeros_like(near)
        for side in range(2):
            candidates = np.flatnonzero((near[:, side] > 0.28) & (speed[:, side] > 0.7) & (speed[:, side] < 5.8))
            for group in np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1):
                if not len(group):
                    continue
                cost = speed[group, side] + 36 * height[group, side] + fixed[group, 1 - side] * 1.3
                for j in group[np.argsort(cost)]:
                    a, b = max(j - 2, 0), j + 3
                    if lock[a:b, side].any():
                        continue
                    allowance = 5.65 - 1.75 * fixed[a:b, side].sum() - 0.75 * fixed[j, 1 - side]
                    lock[j, side] = near[j, side] * ramp(allowance + 0.4, allowance - 0.7, speed[j, side])
        pressure = 2.7e8 * fixed**2 + 3.2e6 * lock**2 + 1.38e5 * near * ramp(4.4, 2.6, speed)
        target = np.minimum(speed, 2.68 + 0.17 * np.maximum(speed - 2.68, 0))
        return pressure, near * 1.65, target

    @staticmethod
    def reweight(pressure, near, speed, it):
        if it in (5, 10):
            return pressure + 1.45e6 * near * ramp(2.28, 1.1, speed)
        return pressure

    @staticmethod
    def tune(acc, keep, reg, rad, trust):
        # Penalise acceleration in world coordinates, not just curvature of the edit.
        trust[:] = [17900] * 2 + [10400] * 4 + [19500] * 2 + [10400] * 2 + [11100] * 2
        reg[:6] = 1320
        reg[8:10] = 760
        reg[10:] = 1100
        acc[6:8] = 55000
        acc[8:10] = 144000
        acc[10:] = 3400
        keep[:, 6:8] = 0.3
        keep[:, 8:10] = 1.0
        keep[:, 10:] = 0.13
        reg[6:8] = 1850
        rad[6:8] = 0.036

    def strike(self, diag, b, feet, delta, dist):
        # Linearise a separating plane for the two forefeet. Use the
        # original normal close to coincident toes, where the gradient vanishes.
        rel = self.toe + delta[:, 0] - delta[:, 1]
        normal = unit(rel)
        crowded = norm(rel) < 0.055
        normal[crowded] = unit(self.toe[crowded])
        excess = dot(normal, rel) - 0.125
        row = normal[:, None] @ (feet[:, 0] - feet[:, 1])
        accumulate(diag, b, row, excess[:, None], 2e6 * (excess[:, None] < 0))
        accumulate(diag, b, feet[:, :, 1, :], delta[:, :, 1], 7.5e5 * (abs(delta[:, :, 1]) > 0.0015))
        change = norm(delta)
        excess = np.maximum(0, change - 0.174)
        accumulate(diag, b, feet, unit(delta) * excess[:, :, None], (52000 * ramp(0, 0.044, excess))[:, :, None])
        strength = 2.0e8 * ramp(0.41, 0.235, dist) ** 4
        accumulate(diag, b, feet, delta - self.offset, strength[:, :, None])


def unwind(ref, spans, model, fps, ball):
    p = ref[:, :, :, 3]
    yaw = heading(p)
    motion = smooth(np.gradient(p[:, 23], axis=0) * fps * XZ, 0.10 * fps)
    velocity = norm(motion)
    change = np.zeros(len(yaw))
    coverage = np.zeros_like(change)
    skin = ref[:, model.bones] @ model.inv
    turns = {}
    for j in (14, 1, 5):
        forward = skin[:, model.bones.index(j), :, 2]
        turns[j] = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    shifts = {j: np.zeros_like(change) for j in turns}
    for lo, hi in spans:
        region = slice(lo, hi + 1)
        if coverage[region].any():
            continue
        t = np.arange(hi - lo + 1)
        coverage[region] = ramp(0, 0.20 * fps, np.minimum(t, t[::-1]))
        change[region] = bridge(yaw, lo, hi, fps)
        for j, a in turns.items():
            shifts[j][region] = bridge(a, lo, hi, fps)
    forward = apply(spin(UP * change[:, None]), unit(np.cross(p[:, 10] - p[:, 18], UP)))
    bend = np.arctan2(dot(motion, np.cross(UP, forward)), dot(motion, forward))
    guide = ramp(1.1, 3.55, velocity) * ramp(2.50, 1.65, abs(bend))
    adjust = smooth(np.clip(bend, -1.35, 1.35) * guide * coverage, 0.086 * fps) * coverage * 0.78
    # A pass arriving from directly behind a runner requires a check
    # over the shoulder and a partial turn to cushion the ball.
    for lo, hi in spans:
        line = (ball[lo] - p[lo, 23]) * XZ
        travel = motion[lo]
        alignment = dot(unit(line), unit(travel))
        gain = ramp(-0.55, -0.92, alignment) * ramp(2.6, 3.8, norm(travel))
        gain *= ramp(7.0, 4.0, norm(line))
        t = np.linspace(0, 1, hi - lo + 1)
        adjust[lo : hi + 1] += gain * np.sign(yaw[hi] - yaw[lo]) * 1.63 * np.sin(np.pi * t) ** 2
    change += adjust
    r = spin(change[:, None] * UP)
    out = ref.copy()
    q = out[:, :, :, 3]
    q[:, :24] = p[:, 23, None] + (p[:, :24] - p[:, 23, None]) @ r.swapaxes(1, 2)
    out[:, :24, :, :3] = r[:, None] @ ref[:, :24, :, :3]
    head = spin(UP * (shifts[14] + adjust)[:, None])
    out[:, 12:15, :, :3] = head[:, None] @ ref[:, 12:15, :, :3]
    head = carry(out, coverage, model, fps) @ head
    q[:, 12:14] = q[:, 14, None] + (p[:, 12:14] - p[:, 14, None]) @ head.swapaxes(1, 2)
    # A shoe has its own unwrapped yaw. Unwind it around the ankle, independent
    # of the trunk, then recover the leg chain towards its original world anchor.
    for j in (1, 5):
        d = yaw + change - turns[j] - shifts[j] + (0.10 if j == 1 else -0.10)
        foot = shifts[j] + coverage * 0.64 * np.arctan2(np.sin(d), np.cos(d))
        rot = spin(UP * foot[:, None])
        out[:, j - 1 : j + 1, :, :3] = rot[:, None] @ ref[:, j - 1 : j + 1, :, :3]
        q[:, j - 1] = q[:, j] + apply(rot, p[:, j - 1] - p[:, j])
        reposition(out, j, p[:, j] - q[:, j])
    out[coverage == 0] = ref[coverage == 0]
    return out


def offsets(track, ref, dist, ball, model, mesh):
    data = np.zeros((len(track), 2, 3))
    for t, side in np.argwhere(np.minimum(dist, distances(track, ball)) < 0.4):
        j = 1 + side * 4
        old = boot_clearance(ref[t], model, mesh, j, ball[t])
        goal = np.clip(old, 0.002, 0.009) if old < 0.015 else 0.024
        shift = data[t, side]
        for _ in range(6):
            pos = ball[t] - shift
            gap = boot_clearance(track[t], model, mesh, j, pos)
            if (old >= 0.015 and gap >= 0.021) or abs(goal - gap) < 0.00015:
                break
            grad = (
                np.array(
                    [
                        boot_clearance(track[t], model, mesh, j, pos - v)
                        - boot_clearance(track[t], model, mesh, j, pos + v)
                        for v in np.eye(3) * 0.0002
                    ]
                )
                / 0.0004
            )
            axis = unit(grad * XZ)
            shift += axis * np.clip((goal - gap) / max(0.4, dot(axis, grad)), -0.05, 0.05)
    return data


def refine_ball(track, ref, dist, ball, model, mesh, pair, fps):
    for _ in range(14):
        shift = offsets(track, ref, dist, ball, model, mesh)
        delta = track[:, 0, :, 3] - track[:, 4, :, 3]
        push = np.maximum(0, 0.121 - norm(delta))
        separation = unit(delta * XZ) * push[:, None]
        share = ramp(0.12, 0.34, dist) + 0.35
        share /= share.sum(1, keepdims=True)
        shift[:, 0] += separation * share[:, :1]
        shift[:, 1] -= separation * share[:, 1:]
        if norm(shift).max() < 0.0006:
            break
        for side, j in enumerate((1, 5)):
            rows = np.flatnonzero(norm(shift[:, side]) > 0.0001)
            part = track[rows]
            if len(rows):
                reposition(part, j, shift[rows, side])
                track[rows] = part
        clear_ground(track, model, pair, ball, fps, dist, mesh)


def distances(w, ball):
    p = w[:, :, :, 3]
    return np.column_stack([norm(p[:, [j, j - 1]] - ball[:, None]).min(1) for j in (1, 5)])


def settle(step, height, run, guard, fps, *, residual=False):
    """Correct small residual drift on the skinned mesh after angular limiting."""
    speed = norm(step) * fps
    near = ramp(0.034, 0.016, height)
    moving = ramp(2.15, 3.0, run)
    lock = near * ramp(2.5, 1.22, speed) * moving
    if not residual and not (lock * (speed > 0.38)).any():
        return np.zeros((len(guard), 3))
    strength = 560 * lock**2 + 2800 * near * ramp(1.08, 0.64, speed)
    target = step * (strength * guard[:-1] * guard[1:])[:, None]
    if residual:
        # Redistribute speed in the upper tail without imposing an immobile
        # foot on a swinging leg. Keep already stationary samples intact.
        high = near * moving * ramp(2.4, 4.5, speed)
        if not (near * moving * (speed > 0.38)).any():
            return np.zeros((len(guard), 3))
        strength = 1500 * lock**2 + 6800 * near * ramp(0.97, 0.64, speed)
        braking = np.maximum(0.0, 1.0 - 3.2 / np.maximum(0.01, speed))
        target = step * ((strength + 130 * high * braking) * guard[:-1] * guard[1:])[:, None]
        strength += high * 130
    strength += near * 6.5 + 2.0
    n = len(guard)
    band = np.zeros((3, n))
    band[0] = 1 + 1e6 * (1 - guard) ** 2
    band[0, :-1] += strength
    band[0, 1:] += strength
    band[1, :-1] -= strength
    weight = 7.0 * (fps / 25) ** 4
    for i, c in enumerate([1.0, 4.0, 1.0]):
        band[0, i : n - 2 + i] += c * weight
    band[1, :-2] -= 2 * weight
    band[1, 1:-1] -= 2 * weight
    band[2, :-2] = weight
    rhs = np.zeros((n, 3))
    rhs[:-1] += target
    rhs[1:] -= target
    d = solveh_banded(band, rhs, lower=True)
    # Do not drag a long sliding segment as a single stance.
    return guard[:, None] * d / np.maximum(1, norm(d) / 0.057)[:, None]


def polish(track, ref, model, pair, guard, dist, fps, *, residual=False):
    skin = track[:, model.bones] @ model.inv
    orig = ref[:, model.bones] @ model.inv
    run = norm(np.diff(ref[:, 23, :, 3], axis=0)) * fps
    i = np.arange(len(track) - 1)
    for side, j in enumerate((1, 5)):
        patch, height, _ = patch_data(shoe(orig, pair[side]))
        xyz = shoe(skin, pair[side])
        step = (xyz[i + 1, :, patch] - xyz[i, :, patch]) * XZ
        safe = guard * protect(dist[:, side] - 0.43, fps)
        delta = settle(step, height, run, safe, fps, residual=residual)
        if residual:
            shin = (track[:, j, :, 3] - track[:, j + 1, :, 3]) * XZ
            delta -= shin * (dot(delta, shin) / (dot(shin, shin) + 0.004))[:, None]
            delta *= 0.47
        if norm(delta).max() > 0.0002:
            reposition(track, j, delta)


def compatible(track, ref, dist, ball, model, mesh):
    """Reject the entire proposal on a rotation spike or a changed strike."""
    rot = track[:, :24, :, :3] / np.linalg.norm(track[:, :24, :, :3], axis=2, keepdims=True)
    if ((rot[1:] * rot[:-1]).sum((2, 3)) < 1 + 2 * np.cos(np.deg2rad(28))).any():
        return False
    for t, side in np.argwhere(np.minimum(dist, distances(track, ball)) < 0.38):
        j = 1 + side * 4
        old = boot_clearance(ref[t], model, mesh, j, ball[t])
        gap = boot_clearance(track[t], model, mesh, j, ball[t])
        if (old < 0.015 and gap >= 0.02) or (old >= 0.02 and gap < 0.015) or gap < min(-0.005, old - 0.0005):
            return False
    return True


def swivel(track, guard, fps):
    """Minimum-acceleration bend on the circle left by fixed hip and ankle centres."""
    n = len(track)
    p = track[:, :, :, 3]
    for j in (1, 5):
        h, k, a = (p[:, u] for u in (j + 2, j + 1, j))
        axis = unit(a - h)
        tangent = np.cross(axis, k - h) * guard[:, None]
        cost = 15 * (fps / 25) ** 4
        band = np.zeros((3, n))
        band[0] = 0.014 + dot(tangent, tangent)
        accel = np.diff(k, 2, axis=0)
        rhs = np.zeros(n)
        for i, wi in enumerate([1.0, -2.0, 1.0]):
            u = slice(i, n - 2 + i)
            rhs[u] -= cost * wi * dot(tangent[u], accel)
            for lag, wj in enumerate([1.0, -2.0, 1.0][i:]):
                band[lag, u] += cost * wi * wj * dot(tangent[u], tangent[i + lag : n - 2 + i + lag])
        angles = solveh_banded(band, rhs, lower=True)
        turn = spin((guard * np.clip(angles, -0.155, 0.155))[:, None] * axis)
        k[:] = h + apply(turn, k - h)
        track[:, j + 1 : j + 3, :, :3] = turn[:, None] @ track[:, j + 1 : j + 3, :, :3]


def running_knees(track, fps, guard):
    """Recover a collapsed lead-in to a sprint. Leave the grounded shoe transforms fixed."""
    from kit_motion import swing

    p = track[:, :, :, 3]
    motion = smooth(np.gradient(p[:, 23], axis=0) * fps * XZ, 0.14 * fps)
    velocity = norm(motion)
    n = round(0.25 * fps)
    if np.min(velocity[:n]) < 3.65 or np.median(p[:n, 23, 1]) > 0.68 or np.min(p[:n, [2, 6], 1]) > 0.19:
        return
    forward = unit(motion)
    power = guard * ramp(2.1, 3.8, velocity)
    # Estimate the usable range for the common vertical shift of the hips.
    lift = smooth(np.maximum(0, 0.805 - p[:, 23, 1]), 0.11 * fps) * power
    for j in (1, 5):
        h, k, a = (p[:, u] for u in (j + 2, j + 1, j))
        reach = norm(h - k) + norm(k - a)
        dy = np.sqrt(np.maximum(0, (reach - 0.012) ** 2 - norm((h - a) * XZ) ** 2))
        lift = np.minimum(lift, np.maximum(0, dy - h[:, 1] + a[:, 1]))
    lift = np.minimum(lift, smooth(lift, 0.102 * fps))
    for j in (1, 5):
        h, k, a = (p[:, u] for u in (j + 2, j + 1, j))
        new = h + lift[:, None] * UP
        u = k - h
        v = a - k
        axis = unit(a - new)
        d = norm(a - new)
        z = (dot(u, u) - dot(v, v) + d * d) / (2 * d)
        pole = unit(forward - axis * dot(forward, axis)[:, None])
        previous = unit(u - axis * dot(u, axis)[:, None])
        rate = np.ones_like(power) * 0.92
        pole = unit(pole * rate[:, None] + previous * (1 - rate[:, None]))
        leg = z[:, None] * axis + np.sqrt(np.maximum(0, dot(u, u) - z * z))[:, None] * pole
        shin = a - new - leg
        track[:, j + 2, :, :3] = swing(u, leg) @ track[:, j + 2, :, :3]
        track[:, j + 1, :, :3] = swing(v, shin) @ track[:, j + 1, :, :3]
        h[:] = new
        k[:] = new + leg
    p[:, 8:24, 1] += lift[:, None]


def finish(base, ref, model, pair, guard, dist, b, fps, mesh, spans):
    track = base.copy()
    polish(track, ref, model, pair, guard, dist, fps, residual=True)
    swivel(track, guard, fps)
    untwist(track)
    clear_ground(track, model, pair, b, fps, dist, mesh)
    if spans:
        refine_ball(track, ref, dist, b, model, mesh, pair, fps)
    else:
        toe_guard(track, base, model, pair, b, fps, dist, mesh)
    track[guard == 0] = ref[guard == 0]
    if not compatible(track, ref, dist, b, model, mesh):
        return base
    return track


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    for ids in segments(meta, w):
        if len(ids) < 5:
            continue
        ref = w[ids]
        p = ref[:, :, :, 3]
        b = ball[ids]
        dist = distances(ref, b)
        low = falls(meta[ids], ref, fps)
        guard = protect(
            np.minimum.reduce(
                [1.0e-12 - low, p[:, 23, 1] - 0.52, p[:, 14, 1] - p[:, 23, 1] - 0.24, p[:, [8, 16], 1].min(1) - 0.25]
            ),
            fps,
        )
        if not guard.any():
            continue
        spans = [(a, z) for a, z in sweeps(heading(p), fps) if guard[a : z + 1].min() >= 1]
        if spans:
            track = unwind(ref, spans, model, fps, b)
            running_knees(track, fps, guard)
            offset = offsets(track, ref, dist, b, model, mesh)
        else:
            track = ref.copy()
            offset = np.zeros((len(p), 2, 3))
            guard *= protect(dist.min(1) - 0.278, fps)
        if not guard.any():
            continue
        track = solve(
            track,
            ref,
            pair,
            model,
            cam[ids],
            uv[ids],
            good[ids],
            fps,
            dist,
            guard,
            firm=True,
            policy=Support(offset, track),
        )
        polish(track, ref, model, pair, guard, dist, fps)
        untwist(track)
        clear_ground(track, model, pair, b, fps, dist, mesh)
        track[guard == 0] = ref[guard == 0]
        if spans:
            refine_ball(track, ref, dist, b, model, mesh, pair, fps)
        else:
            toe_guard(track, ref, model, pair, b, fps, dist, mesh)
        track[guard == 0] = ref[guard == 0]
        # Re-evaluate the residual from the same precision used by the pose cache.
        if compatible(track, ref, dist, b, model, mesh):
            base = track.astype('<f4').astype(float)
            if not np.array_equal(base, ref):
                w[ids] = finish(base, ref, model, pair, guard, dist, b, fps, mesh, spans)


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

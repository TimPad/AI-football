"""Support and redirection after the HuMoR pass. Use the actual skinned boots."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground
from kit_balance import assets, shoe
from kit_brace_choice import choose
from kit_brace_fall import recover
from kit_dive import falls
from kit_field_join import follow_arms
from kit_glide import endpoint_max, observations, proximity
from kit_motion import UP, XZ, dot, norm, protect, ramp, read, segments, smooth, unit
from kit_pose_solver import NODES, D, band_solve, difference, jacobian, projection, retract, rig
from kit_relay import compatible, swivel
from kit_reproject import accumulate
from kit_stride import patch_data
from scipy.ndimage import maximum_filter1d


def contacts(w, model, pair):
    skin = w[:, model.bones] @ model.inv
    soles = [shoe(skin, ps) for ps in pair]
    v, h, step = [np.stack(a, 1) for a in zip(*(patch_data(x) for x in soles), strict=True)]
    y = np.column_stack([f[:, 1].min(1) for f in soles])
    i = np.arange(len(w) - 1)
    point = np.stack([0.5 * (f[i, :, j] + f[i + 1, :, j]) for f, j in zip(soles, v.T, strict=True)], 1)
    return y, h, step, point


def course(p, fps):
    pelvis = p[:, 23] * XZ
    v = smooth(np.gradient(pelvis, axis=0) * fps, 0.093 * fps)
    velocity = norm(v)
    lag = max(2, round(0.16 * fps))
    direction = unit(v)
    lo = np.maximum(0, np.arange(len(p)) - lag)
    hi = np.minimum(len(p) - 1, np.arange(len(p)) + lag)
    change = np.arccos(np.clip(dot(direction[lo], direction[hi]), -1, 1))
    moving = np.minimum(velocity[lo], velocity[hi])
    turn = ramp(1.0, 1.9, moving) * ramp(0.11, 0.52, change)
    accel = np.gradient(v, axis=0) * fps
    return v, accel, turn


def centre(p):
    # Approximate segment mass fractions. A proxy, not a force plate.
    return (
        0.44 * p[:, 23]
        + 0.26 * p[:, 20]
        + 0.082 * p[:, 14]
        + 0.04 * p[:, [8, 16]].mean(1)
        + 0.12 * p[:, [2, 6]].mean(1)
        + 0.058 * p[:, [1, 5]].mean(1)
    )


def transfer(p, step, h, points, fps):
    v, acc, turn = course(p, fps)
    speed = norm(step) * fps
    pressure = ramp(0.048, 0.014, h) * ramp(1.65, 0.43, speed)
    alpha = pressure.sum(1)
    cop = (points * pressure[:, :, None]).sum(1) / alpha.clip(1.0e-6)[:, None]
    com = centre(p)
    # The resultant support force points from the loaded patch towards the
    # centre of mass. Only fit its lateral component during redirection.
    lateral = unit(np.cross(UP, v))
    offset = dot(cop - com[:-1], lateral[:-1])
    lean = np.clip(dot(acc, lateral) * com[:, 1] / 9.81, -0.32, 0.32)
    error = offset + lean[:-1]
    weight = turn[:-1] * alpha.clip(0, 1)
    return lateral, error, weight, turn


def pressure_plan(height, step, run, fps, precise=True):
    speed = norm(step) * fps
    near = ramp(0.039, 0.018, height) if precise else ramp(0.032, 0.016, height)
    keep = ramp(1.02, 0.65, speed) * near
    moving = ramp(1.7, 2.9, run)[:, None]
    load = near * ramp(3.0, 1.27, speed)
    # Fill a missing step only for low soles with a short feasible stance.
    # Integrate drift rather than locking an entire sliding interval.
    restore = np.zeros_like(speed)
    occupied = keep.max(1) > 0.55
    cost = speed + height * 34
    for start, stop in np.flatnonzero(np.diff(np.r_[False, ~occupied & (moving[:, 0] > 0.25), False])).reshape(-1, 2):
        if stop - start < 3:
            continue
        stride = max(3, round(0.19 * fps))
        for centre_ in range(start + min(stride // 2, (stop - start) // 2), stop, stride):
            a = max(start, centre_ - stride // 2)
            b = min(stop, centre_ + stride // 2 + 1)
            candidates = cost[a:b] + 0.32 * abs(np.arange(a, b)[:, None] - centre_)
            candidates = np.where((height[a:b] < 0.026) & (speed[a:b] < 6.4), candidates, 100)
            k, s = np.unravel_index(candidates.argmin(), candidates.shape)
            if candidates[k, s] >= 100:
                continue
            t = a + k
            if np.any(restore[max(0, t - stride + 2) : t + stride - 1]):
                continue
            restore[t, s] = 1
            for j in [t - 1, t + 1]:
                if start <= j < stop and height[j, s] < 0.035 and norm(step[t, s] + step[j, s]) < 0.338:
                    restore[j, s] = 0.83
                    break
    # Catch the slower shoe at the edge of a pivot even when the
    # opposite toe has not yet left the floor.
    for side in range(2):
        test = (height[:, side] < 0.022) & (speed[:, side] > 0.68) & (speed[:, side] < 5.7) & (moving[:, 0] > 0.35)
        for t in np.argsort(cost[:, side]):
            if not test[t]:
                continue
            local = slice(max(0, t - 2), t + 3)
            if np.any(restore[local, side]) or np.any(keep[local, side] > 0.7):
                continue
            if speed[t, side] > 3.6 and np.any(keep[local, 1 - side] > 0.6):
                continue
            restore[t, side] = 0.93
    demand = np.maximum(load, restore) * moving
    fixed = np.maximum(keep, demand)
    support = endpoint_max(fixed)
    # Weak brake on the rest of the low path, including the preceding
    # and following contact. No penalty for a true airborne recovery.
    slow = near * moving * ramp(9.8, 4.2, speed)
    return fixed, support, slow


def solve(w, model, pair, fps, cam, fit, guard, dist, precise=True):
    y, h, step, point = contacts(w, model, pair)
    p = w[:, :, :, 3]
    base = p[:, NODES]
    run = norm(np.diff(p[:, 23], axis=0)) * fps
    lateral, err, weight, turn = transfer(p, step, h, point, fps)
    fixed, support, slow = pressure_plan(h, step, run, fps, precise)
    needs = (h < 0.027) & (norm(step) * fps > 0.51) & (run[:, None] > 2.5)
    active = maximum_filter1d(
        np.maximum(turn**0.75 if precise else turn, np.r_[needs.any(1), False].astype(float)), 2 * round(0.19 * fps) + 1
    )
    guard = guard * smooth(active, 0.085 * fps)
    if not (guard > 0.08).any():
        return w.copy()
    # Distribute lean over the neighbouring steps and bend the plant leg
    # a little when braking. Corrections are capped in metres.
    load = smooth(np.r_[weight, weight[-1]], 0.098 * fps)
    lean = smooth(np.r_[np.clip(err, -0.22, 0.22) * weight, 0], 0.098 * fps) / np.maximum(0.17, load)
    goal = lean[:, None] * lateral * 0.24 - UP * ((0.022 if precise else 0.028) * turn[:, None])
    mass = load * guard
    # Raise the moving foot over the change of support. Keep the low
    # pressure point of the opposite stance. Follow the measured heel roll.
    speed = norm(step) * fps
    sweep = endpoint_max(ramp(1.05, 3.8, speed) * ramp(0.060, 0.028, h) * ramp(1.8, 2.94, run)[:, None])
    travel = smooth(sweep, 0.039 * fps)
    opposite = maximum_filter1d(support[:, ::-1], max(3, round(fps * 0.14)), axis=0)
    arc = (
        ((0.047 if precise else 0.044) + 0.013 * opposite) * ramp(0.07, 0.67, travel) * (1 - ramp(0.01, 0.61, support))
    )
    floor = np.maximum(arc, y - np.maximum(y - 0.003, 0) * support * ramp(0.026, 0.017, y))
    # A previous contact and the next one may be on different patches.
    # Do not let a lightly loaded toe acquire a spurious new low phase.
    floor = np.maximum(floor, np.minimum(y, 0.032) * ramp(0.012, 0.024, y) * (1 - 0.86 * support))
    floor = np.where((y > 0.020) & (support < 0.25), np.maximum(floor, np.minimum(0.035, y + 0.006)), floor)
    size = fps / 25
    q = base.copy()
    across = base[:, 8:10] - base[:, 6:8]
    axis = unit(base[:, 10:] - base[:, 6:8])
    pole = unit(across - dot(across, axis)[:, :, None] * axis)
    bend = np.minimum(0.062, 0.95 * dot(pole, across))
    estimate, valid = observations(base, cam, fit[:, :, :2], fit[:, :, 2] > (0.45 if precise else 0.50), fps)
    feet = np.minimum(1, ramp(0.232, 0.40, dist))
    contact_free = feet[1:] * feet[:-1]
    toe = p[:, 0] - p[:, 4]
    target_gap = np.minimum(0.125, norm(toe))
    penalty = np.repeat([1050.0, 1150, 1150, 1250, 950, 740], 2)
    acc = np.repeat([170000.0, 82000, 82000, 195000, 775000, 24400], 2) * size**4
    # Two operating points: stronger image fidelity or a smoother knee path.
    if precise:
        keep = [0.0, 0.12, 0.25, 0.0, 0.49, 0.05]
        radii = [0.033, 0.041, 0.045, 0.033, 0.088, 0.135]
        confidence = [74700.0, 15400.0, 12700.0, 47800.0, 31800.0, 28500.0]
    else:
        keep = [0.0, 0.14, 0.29, 0.0, 0.62, 0.035]
        radii = [0.039, 0.051, 0.056, 0.039, 0.096, 0.144]
        confidence = [21700.0, 9100.0, 10700.0, 17500.0, 20700.0, 20300.0]
    retain = np.repeat(keep, 2)[None, :, None]
    radius = np.repeat(radii, 2)
    trust0 = np.repeat(confidence, 2)[None, :, None]
    for it in range(12):
        jac = jacobian(q) * guard[:, None, None, None]
        # Hold the trunk orientation. Compensate small offsets in the arms.
        jac[:, :, :, 3:6] = 0.0
        diag = np.tile(np.eye(D) * 8, (len(w), 1, 1))
        b = np.zeros((len(w), D))
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        delta = q - base
        hip = jac[:, 6]
        accumulate(diag, b, jac, delta, penalty[None, :, None])
        accumulate(diag, b, hip, delta[:, 6] - goal, 64500 * mass[:, None])
        outside = np.maximum(0.0, 1 - radius / norm(delta).clip(1.0e-9))
        accumulate(diag, b, jac, delta * outside[:, :, None], 190000 * outside[:, :, None])
        xy, j = projection(q, cam)
        scale = norm(j[:, :, 1]).clip(10)
        error = (xy - estimate) / scale[:, :, None]
        trust = valid * (1 / np.sqrt(1 + (norm(error) / (0.046 if precise else 0.075)) ** 2))
        accumulate(diag, b, (j / scale[:, :, None, None]) @ jac, error, trust0 * trust[:, :, None])
        difference(diag, one, two, b, jac, np.diff(delta + base * retain, 2, axis=0), acc[None, :, None], 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(900 * size**2), 1)
        knee = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        line = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, line, knee - bend, 195000 * (knee < bend))
        foot = jac[:, 10:]
        shift = step + np.diff(delta[:, 10:], axis=0) * XZ
        if it in (6, 10):
            rate = norm(shift) * fps
            late = ramp(0.030 if precise else 0.025, 0.016, h) * ramp(2.4, 0.93, rate)
            fixed = np.maximum(fixed, late)
        hold = 1.6e8 * fixed**3 * contact_free
        extra = (153000 if precise else 92000) * slow * contact_free
        difference(diag, one, two, b, foot, shift, (hold + extra)[:, :, None] * XZ, 1)
        vertical = y + delta[:, 10:, 1]
        height_w = 120000 + 4.0e6 * support + 1.6e6 * ramp(0.054, 0.022, y)
        accumulate(diag, b, foot[:, :, 1], vertical - floor, height_w)
        accumulate(diag, b, foot[:, :, 1], vertical - 0.0006, 9.0e6 * (vertical < 0.0006))
        accumulate(diag, b, foot, delta[:, 10:], (1.0e9 * (1 - feet) ** 3)[:, :, None])
        gap = toe + delta[:, 10] - delta[:, 11]
        sep = norm(gap) - target_gap
        accumulate(diag, b, unit(gap)[:, None] @ (foot[:, 0] - foot[:, 1]), sep[:, None], 3.0e6 * (sep[:, None] < 0))
        dx = band_solve(diag, one, two, b) * guard[:, None]
        dx *= 0.72 / np.maximum(1, np.max(abs(dx), axis=1) / 0.057)[:, None]
        q, _ = retract(q, dx)
    return rig(w, base, q, np.tile(np.eye(3), (len(w), 1, 1)))


def refine(w, m, ball, fps, model, pair, mesh, cam, fit, precise):
    if len(w) < 8:
        return w.copy()
    dist = proximity(w, ball, model, mesh)
    p = w[:, :, :, 3]
    guard = protect(
        np.minimum.reduce(
            [
                dist.min(1) - 0.253,
                p[:, 23, 1] - 0.65,
                p[:, 14, 1] - p[:, 23, 1] - 0.28,
                p[:, [8, 16], 1].min(1) - 0.28,
                1.0e-12 - falls(m, w, fps),
            ]
        ),
        fps,
    )
    if not guard.any():
        return w.copy()
    trial = solve(w, model, pair, fps, cam, fit, guard, dist, precise)
    accel = norm(np.diff(trial[:, 23, :, 3] - w[:, 23, :, 3], 2, axis=0)) * fps**2
    ease = np.pad(smooth(ramp(0.05, 1.0, accel), 0.05 * fps), (1, 1))
    follow_arms(trial, guard * ease * (0.29 if precise else 0.42), fps, width=0.041)
    swivel(trial, guard, fps)
    trial[guard == 0] = w[guard == 0]
    clear_ground(trial, model, pair, ball, fps, dist, mesh, pinned=guard == 0)
    trial[guard == 0] = w[guard == 0]
    if ((norm(trial[:, 0, :, 3] - trial[:, 4, :, 3]) < 0.115) & (norm(w[:, 0, :, 3] - w[:, 4, :, 3]) >= 0.115)).any():
        return w.copy()
    if not compatible(trial, w, dist, ball, model, mesh):
        return w.copy()
    return trial


def process(k, local, base, mesh, work, out):
    model, pair, vertices = assets(local, mesh)
    from kit_field_fit import scene

    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    fit = np.median(samples, axis=0)[:, 5:17]
    bends = np.fromfile(local / f'shadow57/palm/{k}.weights', '<f4').reshape(len(w), 4)
    result = w.copy()
    for g in segments(m, w):
        if len(g) < 8:
            continue
        options = []
        for precise in (False, True):
            trial = refine(w[g], m[g], ball[g], fps, model, pair, vertices, cam[g], fit[g], precise)
            solved = recover(trial, cam[g], fit[g], fps, model, pair, vertices, bends[g], ball[g])
            options.append(solved.astype('<f4').astype(float))
        result[g] = choose(w[g], options, model, pair, cam[g], fit[g], fps)
    assert np.isfinite(result).all()
    result.astype('<f4').tofile(out / f'{k}.bin')
    shutil.copyfile(base / f'{k}.ball.json', out / f'{k}.ball.json')
    print(k, len(m), int((abs(w - result).max((1, 2, 3)) > 1.0e-6).sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'base', 'mesh', 'work', 'out']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.base.resolve() == args.out.resolve():
        parser.error('Keep source poses separate')
    args.out.mkdir(exist_ok=True, parents=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    if len(set(keys)) != len(keys) or set(keys) - set(read(args.local / 'shadow57/index.json')):
        parser.error('Unknown or duplicate scene')
    if any((args.out / f'{k}.{ext}').exists() for k in keys for ext in ('bin', 'ball.json')):
        parser.error('Select an unused output path')
    job = partial(process, local=args.local, base=args.base, mesh=args.mesh, work=args.work, out=args.out)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, keys))

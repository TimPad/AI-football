"""Fit small, image-supported posture corrections, then resolve fast stance intervals."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground
from kit_balance import assets
from kit_brace import contacts
from kit_brace_fall import seated
from kit_dive import falls
from kit_field_fit import scene
from kit_field_join import follow_arms
from kit_glide import proximity, shoulders
from kit_motion import XZ, dot, norm, protect, ramp, read, segments, smooth, unit
from kit_pose_solver import NODES, D, band_solve, difference, jacobian, projection, retract, rig
from kit_relay import compatible, swivel
from kit_reproject import accumulate
from kit_shift import flexion, shift_target
from kit_trace_fall import recover
from kit_trace_run import settle


def corrected_projections(base, cam, fit, fps):
    xy, j = projection(base, cam)
    scale = norm(j[:, :, 1]).clip(10)
    r = (fit[:, :, :2] - xy) / scale[:, :, None]
    conf = ramp(0.22, 0.62, fit[:, :, 2]) * ramp(0.32, 0.096, norm(r))
    # Retain low-frequency residuals relative to the moving camera. Downweight
    # abrupt, contradictory detections and taper support into gaps.
    width = 0.082 * fps

    def average(values, weights, sigma):
        return smooth(values * weights[:, :, None], sigma) / smooth(weights, sigma).clip(0.05)[:, :, None]

    prior = average(r, conf, width)
    weight = conf / np.sqrt(1 + (norm(r - prior) / 0.042) ** 2)
    aim = average(r, weight, 0.043 * fps)
    trust = ramp(0.032, 0.38, smooth(weight, 0.053 * fps))
    return xy + aim * scale[:, :, None], trust


def adjust(w, cam, fit, fps, dist, guard, y, h, step, point):
    p = w[:, :, :, 3]
    base = p[:, NODES]
    obs, trust = corrected_projections(base, cam, fit, fps)
    goal, mass = shift_target(p, step, h, point, fps)
    q = base.copy()
    orient = np.tile(np.eye(3), (len(w), 1, 1))
    # Damping acts on the correction to the original trajectory.
    size = fps / 25
    strength = np.repeat([255000.0, 154000, 134000, 223000, 162000, 144000], 2)
    anchor = np.repeat([9550.0, 7600, 7600, 11500, 9300, 9600], 2)
    damping = np.repeat([580000.0, 561000, 1070000, 720000, 2220000, 165000], 2) * size**4
    keep = np.repeat([0.0, 0.075, 0.145, 0.00, 0.355, 0.01], 2)[None, :, None]
    # Dampen only the high-acceleration tail, retaining measured curvature
    # during ordinary changes of direction.
    a0 = np.diff(base, 2, axis=0)
    extra = ramp(6.0, 27.0, norm(a0) * fps**2) * np.repeat([0.0, 0.1, 0.36, 0.0, 0.56, 0.0], 2)
    radius = np.repeat([0.043, 0.061, 0.079, 0.041, 0.065, 0.060], 2)
    free = ramp(0.26, 0.39, dist)
    pressure = ramp(0.049, 0.021, h) * ramp(1.65, 0.73, norm(step) * fps)
    foot_weight = ramp(0.056, 0.018, y)
    toe = p[:, 0] - p[:, 4]
    target_gap = np.minimum(0.124, norm(toe))
    bend0, _ = flexion(base, jacobian(base))
    opposite = unit(base[:, 10:] - base[:, 6:8])
    a = base[:, 8:10] - base[:, 6:8]
    pole = unit(a - opposite * dot(a, opposite)[:, :, None])
    bend = np.minimum(0.071, 0.97 * dot(pole, a))
    for _ in range(7):
        jac = jacobian(q) * guard[:, None, None, None]

        diag_rot = np.eye(D)[3:6]
        yaw_penalty = np.array([21000.0, 48000.0, 21000.0])[:, None]
        diag = np.tile(np.eye(D) * 15, (len(w), 1, 1))
        b = np.zeros((len(w), D))
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        from kit_stride import logs

        angles = logs(orient)
        accumulate(
            diag, b, np.broadcast_to(diag_rot, (len(w), 3, D)) * guard[:, None, None], angles, yaw_penalty[:, 0][None]
        )
        delta = q - base
        accumulate(diag, b, jac, delta, anchor[None, :, None])
        accumulate(diag, b, jac[:, 6:8].mean(1), delta[:, 6:8].mean(1) - 0.20 * goal, 124000.0 * mass[:, None])
        outside = np.maximum(0.0, 1 - radius / norm(delta).clip(1.0e-9))
        accumulate(diag, b, jac, delta * outside[:, :, None], 490000 * outside[:, :, None])
        xy, j = projection(q, cam)
        scale = norm(j[:, :, 1]).clip(10)
        error = (xy - obs) / scale[:, :, None]
        # Translate the same tolerated pixel residual into a stronger
        # position constraint for close subjects.
        importance = np.clip(scale / 88.0, 0.96, 2.4) * trust / np.sqrt(1 + (norm(error) / 0.038) ** 2)
        accumulate(diag, b, (j / scale[:, :, None, None]) @ jac, error, (strength * importance)[:, :, None])
        difference(
            diag,
            one,
            two,
            b,
            jac,
            np.diff(delta + base * keep, 2, axis=0) + a0 * extra[:, :, None],
            damping[None, :, None],
            2,
        )
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(5300 * size**2), 1)
        theta, grad = flexion(q, jac)
        difference(diag, one, two, b, grad, np.diff(theta - 0.34 * bend0, 2, axis=0), np.array(12000.0 * size**4), 2)
        line = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        knee = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        accumulate(diag, b, line, knee - bend, 4.0e5 * (knee < bend))
        foot = jac[:, 10:]
        shift = step * 0.6 * pressure[:, :, None] + np.diff(delta[:, 10:], axis=0) * XZ
        difference(
            diag, one, two, b, foot, shift, (1.6e8 * pressure**3 + 8.0e5 * ramp(0.043, 0.021, h))[:, :, None] * XZ, 1
        )
        accumulate(diag, b, foot[:, :, 1], delta[:, 10:, 1], 14000 + 3.0e8 * foot_weight)
        accumulate(diag, b, foot, delta[:, 10:], (2.0e9 * (1 - free) ** 3 + 1.6e5 * foot_weight)[:, :, None])
        gap = toe + delta[:, 10] - delta[:, 11]
        sep = norm(gap) - target_gap
        accumulate(diag, b, unit(gap)[:, None] @ (foot[:, 0] - foot[:, 1]), sep[:, None], 3.0e6 * (sep[:, None] < 0))
        dx = band_solve(diag, one, two, b) * guard[:, None]
        dx *= 0.72 / np.maximum(1, np.max(abs(dx), axis=1) / 0.046)[:, None]
        q, turn = retract(q, dx)
        orient = turn @ orient
    return rig(w, base, q, orient)


def refine(w, m, ball, fps, model, pair, mesh, cam, fit):
    p = w[:, :, :, 3]
    dist = proximity(w, ball, model, mesh)
    guard = protect(
        np.minimum.reduce(
            [
                p[:, 23, 1] - 0.65,
                p[:, 14, 1] - p[:, 23, 1] - 0.28,
                p[:, [8, 16], 1].min(1) - 0.28,
                1.0e-12 - falls(m, w, fps),
            ]
        ),
        fps,
    )
    for a, _ in seated(p, fps):
        guard *= ramp(0.19, 0.42, abs(np.arange(len(p)) - a) / fps)
    result = w.copy()
    if guard.any():
        y, h, step, point = contacts(w, model, pair)
        trial = adjust(w, cam, fit, fps, dist, guard, y, h, step, point)
        trial[guard == 0] = w[guard == 0]
        uv, trust = corrected_projections(p[:, NODES], cam, fit, fps)
        shoulders(trial, cam, uv, trust, guard * 0.26, fps)
        follow_arms(trial, 0.21 * guard, fps, width=0.041)
        # Retain head direction relative to the original camera.
        trial[:, 12:15, :, :3] = w[:, 12:15, :, :3]
        trial[:, 12:14, :, 3] = trial[:, 14:15, :, 3] + (w[:, 12:14, :, 3] - w[:, 14:15, :, 3])
        # A nearby ball constrains one boot, not both arms or the torso.
        from native_palm import place_elbow

        for s, j in enumerate((1, 5)):
            close = dist[:, s] < 0.261
            if close.any():
                v = trial[close]
                place_elbow(v, (j + 2, j + 1, j), p[close, j], v[:, j + 1, :, 3] - v[:, j + 2, :, 3])
                v[:, j - 1, :, 3] = p[close, j - 1] + v[:, j, :, 3] - p[close, j]
                trial[close] = v
        clear_ground(trial, model, pair, ball, fps, dist, mesh, pinned=guard == 0)
        trial[guard == 0] = w[guard == 0]
        unsafe = np.any((dist < 0.26) & (norm(trial[:, :, :, 3][:, [1, 5]] - p[:, [1, 5]]) > 0.00012))
        toes = norm(trial[:, 0, :, 3] - trial[:, 4, :, 3])
        _, h1, step1, _ = contacts(trial, model, pair)
        new = (h1 <= 0.02) & (norm(step1) * fps > 0.7) & ((h > 0.02) | (norm(step) * fps <= 0.7))
        run = norm(np.diff(p[:, 23], axis=0)) * fps
        unsafe |= np.any(new & (run[:, None] > 2.5))
        if (
            not unsafe
            and not ((toes < 0.115) & (norm(p[:, 0] - p[:, 4]) >= 0.115)).any()
            and compatible(trial, w, dist, ball, model, mesh)
        ):
            result = trial
        else:
            # Even an ambiguous stance can supply useful upper-body cues.
            shoulders(result, cam, uv, trust, guard * 0.63, fps)
            follow_arms(result, 0.15 * guard, fps, width=0.041)
            result[guard == 0] = w[guard == 0]
            if not compatible(result, w, dist, ball, model, mesh):
                return w.copy()
    return result


def process(k, local, base, mesh, work, out):
    model, pair, vertices = assets(local, mesh)
    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    fit = np.median(samples, axis=0)[:, 5:17]
    result = w.copy()
    for g in segments(m, w):
        if len(g) < 8:
            continue
        trial = refine(w[g], m[g], ball[g], fps, model, pair, vertices, cam[g], fit[g])
        trial = settle(trial, model, pair, vertices, ball[g], m[g], cam[g], fps, w[g])
        # Re-distribute the knee bend on the fixed hip-to-ankle axis.
        pos = w[g, :, :, 3]
        guard = protect(
            np.minimum.reduce(
                [
                    pos[:, 23, 1] - 0.65,
                    pos[:, 14, 1] - pos[:, 23, 1] - 0.28,
                    pos[:, [8, 16], 1].min(1) - 0.28,
                    1.0e-12 - falls(m[g], w[g], fps),
                ]
            ),
            fps,
        )
        for a, _ in seated(pos, fps):
            guard *= ramp(0.19, 0.42, abs(np.arange(len(pos)) - a) / fps)
        damped = trial.copy()
        swivel(damped, 0.35 * guard, fps)
        if compatible(damped, trial, proximity(trial, ball[g], model, vertices), ball[g], model, vertices):
            trial = damped
        trial = recover(trial, cam[g], fps, model, pair, vertices, ball[g], fit[g])
        result[g] = trial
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

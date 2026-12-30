"""Damp short knee transients and carry the torso through a loaded change of direction."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground
from kit_balance import assets
from kit_brace import contacts, transfer
from kit_dive import falls
from kit_field_fit import scene
from kit_field_join import follow_arms
from kit_glide import observations, proximity
from kit_motion import UP, XZ, dot, norm, protect, ramp, read, segments, smooth, unit
from kit_pose_solver import NODES, D, band_solve, difference, jacobian, projection, retract, rig
from kit_relay import compatible
from kit_reproject import accumulate


def shift_target(p, step, h, point, fps):
    lateral, error, load, _ = transfer(p, step, h, point, fps)
    # Integrate vectors in the court frame. Adjacent steps can be on opposite
    # sides, and the lateral direction itself changes throughout a cut.
    request = lateral[:-1] * np.clip(error[:, None], -0.29, 0.29)

    def spread(x):
        return smooth(0.5 * (np.r_[x[:1], x] + np.r_[x, x[-1:]]), 0.089 * fps)

    support = spread(load)
    offset = spread(request * load[:, None]) / support[:, None].clip(0.14)
    return offset, support


def flexion(q, jac):
    """Angle at a hinge with two rigid links, with its differential."""
    u = q[:, 6:8] - q[:, 8:10]
    v = q[:, 10:] - q[:, 8:10]
    cos = dot(unit(u), unit(v)).clip(-1, 1)
    bend = np.arccos(cos)
    # Differentiate squared distance between hip and ankle. Damp the
    # derivative at a fully straight knee.
    denom = norm(u) * norm(v) * np.sqrt(1 - cos * cos).clip(0.085)
    direction = (v - u) / denom.clip(1.0e-7)[:, :, None]
    return bend, (direction[:, :, None] @ (jac[:, 10:] - jac[:, 6:8]))[:, :, 0]


def solve(w, model, pair, fps, cam, fit, guard, dist):
    y, h, step, point = contacts(w, model, pair)
    p = w[:, :, :, 3]
    base = p[:, NODES]
    offset, load = shift_target(p, step, h, point, fps)
    estimate, valid = observations(base, cam, fit[:, :, :2], fit[:, :, 2] > 0.45, fps)
    free = ramp(0.253, 0.39, dist)
    speed = norm(step) * fps
    slow = ramp(1.75, 1.02, speed)
    near = ramp(0.042, 0.019, h)
    stance = near * slow
    # Anchor contacting patches, including double support. Reduce residual
    # horizontal drift but leave moving, unloaded feet free to swing.
    fixed = 1.65e8 * stance**3 + 2.1e5 * near
    brake = 0.96 * stance + 0.27 * near * (1 - stance) * ramp(7.6, 2.0, speed)
    size = fps / 25
    penalty = np.repeat([3600.0, 2900, 2900, 3800, 1800, 3250], 2)
    trust0 = np.repeat([153000.0, 42800, 33900, 123000, 81400, 69500], 2)[None, :, None]
    radius = np.repeat([0.058, 0.054, 0.052, 0.049, 0.081, 0.069], 2)
    # A mixed objective on absolute knee acceleration and on the acceleration
    # of the correction avoids blurring intentional kicks and changing cadence.
    acc = np.repeat([340000.0, 197000, 197000, 380000, 1480000, 98000], 2) * size**4
    keep = np.repeat([0.015, 0.16, 0.365, 0.015, 0.975, 0.038], 2)[None, :, None]
    across = base[:, 8:10] - base[:, 6:8]
    axis = unit(base[:, 10:] - base[:, 6:8])
    pole = unit(across - dot(across, axis)[:, :, None] * axis)
    bend = np.minimum(0.063, 0.96 * dot(pole, across))
    front = unit(np.cross(p[:, 3] - p[:, 7], UP))[:, None, :]
    gap0 = base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])
    front_min = np.minimum(0.035, dot(gap0, front) * 0.995)
    toe = p[:, 0] - p[:, 4]
    target_gap = np.minimum(0.122, norm(toe))
    q = base.copy()
    total = np.tile(np.eye(3), (len(w), 1, 1))
    for _ in range(9):
        jac = jacobian(q) * guard[:, None, None, None]
        # Freedom to bank slightly into the new path, no new yaw.
        jac[:, :, :, 4] = 0.0
        diag = np.tile(np.eye(D) * 8, (len(w), 1, 1))
        b = np.zeros((len(w), D))
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        delta = q - base
        accumulate(diag, b, jac, delta, penalty[None, :, None])
        hips = delta[:, 6:8].mean(1)
        torso = delta[:, :2].mean(1)
        root = jac[:, 6:8].mean(1)
        top = jac[:, :2].mean(1)
        mass = load * guard
        accumulate(diag, b, root, hips - 0.219 * offset, 126000 * mass[:, None])
        accumulate(diag, b, top, torso - 0.321 * offset, 128000 * mass[:, None])
        accumulate(diag, b, top - root, torso - hips - 0.11 * offset, 24000 + 69000 * mass[:, None])
        outside = np.maximum(0.0, 1 - radius / norm(delta).clip(1.0e-9))
        accumulate(diag, b, jac, delta * outside[:, :, None], 3.2e5 * outside[:, :, None])
        xy, j = projection(q, cam)
        scale = norm(j[:, :, 1]).clip(10)
        error = (xy - estimate) / scale[:, :, None]
        trust = valid / np.sqrt(1 + (norm(error) / 0.038) ** 2)
        accumulate(diag, b, (j / scale[:, :, None, None]) @ jac, error, trust0 * trust[:, :, None])
        difference(diag, one, two, b, jac, np.diff(delta + base * keep, 2, axis=0), acc[None, :, None], 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(2800 * size**2), 1)
        theta, grad = flexion(q, jac)
        difference(diag, one, two, b, grad, np.diff(theta, 2, axis=0), np.array(6800.0 * size**4), 2)
        knee = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        line = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, line, knee - bend, 212000 * (knee < bend))
        forward = dot(q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]), front)
        line_f = (front[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, line_f, forward - front_min, 1.65e5 * (forward < front_min))
        foot = jac[:, 10:]
        shift = step * brake[:, :, None] + np.diff(delta[:, 10:], axis=0) * XZ
        difference(diag, one, two, b, foot, shift, fixed[:, :, None] * XZ, 1)
        low = ramp(0.055, 0.016, y)
        accumulate(diag, b, foot[:, :, 1], delta[:, 10:, 1], 115000 + 2.1e8 * low)
        accumulate(diag, b, foot, delta[:, 10:], (1.0e9 * (1 - free) ** 3 + 1.65e5 * low)[:, :, None])
        gap = toe + delta[:, 10] - delta[:, 11]
        sep = norm(gap) - target_gap
        accumulate(diag, b, unit(gap)[:, None] @ (foot[:, 0] - foot[:, 1]), sep[:, None], 3.0e6 * (sep[:, None] < 0))
        dx = band_solve(diag, one, two, b) * guard[:, None]
        dx *= 0.70 / np.maximum(1, np.max(abs(dx), axis=1) / 0.042)[:, None]
        q, turn = retract(q, dx)
        total = turn @ total
    return rig(w, base, q, total)


def refine(w, m, ball, fps, model, pair, mesh, cam, fit):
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
    trial = solve(w, model, pair, fps, cam, fit, guard, dist)
    follow_arms(trial, 0.305 * guard, fps, width=0.041)
    trial[guard == 0] = w[guard == 0]
    clear_ground(trial, model, pair, ball, fps, dist, mesh, pinned=guard == 0)
    trial[guard == 0] = w[guard == 0]
    if ((norm(trial[:, 0, :, 3] - trial[:, 4, :, 3]) < 0.115) & (norm(w[:, 0, :, 3] - w[:, 4, :, 3]) >= 0.115)).any():
        return w.copy()
    _, h0, d0, _ = contacts(w, model, pair)
    _, h1, d1, _ = contacts(trial, model, pair)
    fast = norm(np.diff(p[:, 23], axis=0)) * fps
    bad = (h1 < 0.02) & (norm(d1) * fps > 0.7) & ((h0 > 0.02) | (norm(d0) * fps <= 0.7))
    if (bad & (fast[:, None] > 1.45)).any() or norm(trial[:, [1, 5], :, 3] - w[:, [1, 5], :, 3]).max() > 0.09:
        return w.copy()
    if not compatible(trial, w, dist, ball, model, mesh):
        return w.copy()
    return trial


def process(k, local, base, mesh, work, out, video):
    model, pair, vertices = assets(local, mesh)
    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    fit = np.median(samples, axis=0)[:, 5:17]
    result = w.copy()
    for g in segments(m, w):
        if len(g) < 8:
            continue
        trial = refine(w[g], m[g], ball[g], fps, model, pair, vertices, cam[g], fit[g])
        if video:
            from kit_shift_fall import recover

            trial = recover(trial, cam[g], fps, model, pair, vertices, ball[g], m[g, 0], local, video, k, fit[g])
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
    parser.add_argument('--video', type=Path)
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
    job = partial(
        process, local=args.local, base=args.base, mesh=args.mesh, work=args.work, out=args.out, video=args.video
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, keys))

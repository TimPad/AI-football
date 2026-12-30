"""Contact-aware velocity refinement of the final Man Base skeleton, before packing."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_balance import assets, objective, shoe
from kit_impact import boot_clearance
from kit_look import align, landmarks
from kit_motion import apply, dot, norm, polar, protect, ramp, read, recover, segments, smooth, spin, swing, unit
from kit_pose_solver import NODES, retract, rig, tangent
from kit_stride import logs, patch_data, untwist


def refine(w, model, pair, fps, obs, dist, part):
    p = w[:, :, :, 3]
    safety = np.minimum.reduce(
        [dist.min(1) - 0.445, p[:, 23, 1] - 0.52, p[:, 14, 1] - p[:, 23, 1] - 0.24, p[:, [8, 16], 1].min(1) - 0.2]
    )
    gain = protect(safety, fps)
    if not gain.any():
        return
    skin = w[:, model.bones] @ model.inv
    floor, shifts, weights = [], [], []
    running = norm(np.gradient(smooth(p[:, 23], fps * 0.16), axis=0)) * fps
    slow = ramp(2.5, 0.65, (running[1:] + running[:-1]) * 0.5)
    for basis in pair:
        x = shoe(skin, basis)
        _, high, shift = patch_data(x)
        speed = norm(shift) * fps
        low = ramp(0.031, 0.013, high)
        floor.append(x[:, 1].min(1))
        strength = low * (
            150 * ramp(1.31, 0.45, speed) ** 3
            + 1.02 * ramp(1.81, 0.85, speed)
            + 0.016
            + 0.039 * ramp(2.35, 5.6, speed)
            + slow * 0.093 * ramp(6.5, 2.0, speed)
        )
        shifts.append(shift)
        weights.append(strength)
    contact = (np.stack(floor, 1), np.stack(shifts, 1), np.stack(weights, 1), p[:, 0] - p[:, 4])
    base = p[:, NODES]
    targets = base[:, 10:].copy()
    targets[:, :, 1] += np.maximum(0, 0.001 - contact[0])
    # A rapid swing with the other foot down should clear the parquet.
    # Require sustained movement in one direction, not a single outlier.
    travel = norm(smooth(contact[1], 0.047 * fps)) * fps
    swing_phase = ramp(2.1, 5.3, travel) * ramp(1.9, 0.45, travel[:, ::-1])
    phase = np.minimum(np.vstack([swing_phase, np.zeros(2)]), np.vstack([np.zeros(2), swing_phase]))
    targets[:, :, 1] += np.maximum(0, 0.036 - contact[0]) * smooth(phase, 0.033 * fps)
    anchor = np.tile([14.0, 630.0, 14.0], (len(w), 2, 1))
    if part is not None:
        from kit_turns import support_targets

        targets0, anchor0 = support_targets(w, part, contact, fps)
        targets[part] = targets0[part]
        anchor[part] = anchor0[part]
    q = base.copy()
    total = np.tile(np.eye(3), (len(w), 1, 1))
    for scale in [0.53, 0.64, 0.65, 0.6, 0.51, 0.47, 0.39, 0.33]:
        step = objective(q, base, obs, contact, gain, fps, refine=True, foot_prior=(targets, anchor))
        step *= scale / np.maximum(1, np.max(abs(step[:, 6:]), 1) / 0.034)[:, None]
        q, turn = retract(q, step)
        total = turn @ total
    result = rig(w, base, q, total)
    w[gain > 0] = result[gain > 0]


def reposition(w, foot, offset):
    hip, knee = foot + 2, foot + 1
    p = w[:, :, :, 3]
    a = p[:, hip]
    u = p[:, knee] - a
    v = p[:, foot] - p[:, knee]
    length = norm(u + v)
    target = u + v + offset
    reach = norm(u) + norm(v)
    # Dampen extension close to straight legs. Retain the original bend plane.
    need = norm(target) - length
    slack = np.maximum(0.00001, reach - length)
    size = length + np.minimum(need, 0) + 0.93 * slack * np.tanh(np.maximum(need, 0) / slack)
    # A fully folded or extended synthetic input can be singular.
    size = np.clip(size, np.abs(norm(u) - norm(v)) + 1.0e-9, reach)
    axis = unit(target)
    bad = norm(axis) < 0.99
    axis[bad] = unit(u[bad])
    h = (size * size + dot(u, u) - dot(v, v)) / (2 * size)
    lateral = unit(u - unit(u + v) * dot(u, unit(u + v))[:, None])

    straight = norm(lateral) < 0.99
    lateral = apply(swing(u + v, target), lateral)
    lateral[straight] = tangent(axis[straight])[:, :, 0]
    u2 = h[:, None] * axis + np.sqrt(np.maximum(0, dot(u, u) - h * h))[:, None] * lateral
    v2 = size[:, None] * axis - u2
    for j, x, y in [(hip, u, u2), (knee, v, v2)]:
        w[:, j, :, :3] = swing(x, y) @ w[:, j, :, :3]
    p[:, foot - 1] += u2 + v2 - u - v
    p[:, knee] = a + u2
    p[:, foot] = p[:, knee] + v2


def limit(w, model, fps, dist, *, pinned=None):
    """Alternate projections on adjacent rotation pairs, with softer swing frames."""
    mats = w[:, :24, :, :3]
    rot = mats / norm(mats.swapaxes(-1, -2))[:, :, None, :]
    diff = rot[1:] @ rot[:-1].swapaxes(-1, -2)
    cap = np.deg2rad(27.1 * min(1, 30 / fps))
    cap = np.full(24, cap)
    cap[[0, 1, 4, 5]] = np.deg2rad(24.4)
    cap[8:22] = np.deg2rad(22.0)
    cap[[12, 13, 14]] = np.deg2rad(13.5)
    mask = diff.trace(axis1=-1, axis2=-2) < 1 + 2 * np.cos(cap)
    ids = np.flatnonzero(mask.any(0))
    if not len(ids):
        return
    cap = cap[ids]
    orig = polar(mats[:, ids])
    r = orig.copy()
    mobility = np.ones((len(w), 24))
    for j in (0, 1):
        mobility[:, 4 * j : 4 * j + 4] = 0.13 + 0.87 * ramp(0.25, 0.42, dist[:, j, None])
    for j in (8, 16):
        mobility[:, j : j + 4] = 0.03 + 0.97 * ramp(0.1, 0.34, w[:, j, 1, 3, None])
    mobility = mobility[:, ids]
    if pinned is not None:
        mobility[pinned] = 0.0
    movable = mobility[1:] + mobility[:-1] > 0
    for _ in range(180):
        diff = r[1:] @ r[:-1].swapaxes(-1, -2)
        i, j = np.where(movable & (diff.trace(axis1=-1, axis2=-2) < 1 + 2 * np.cos(cap + 0.0002)))
        if not len(i):
            break
        v = logs(diff[i, j])
        extra = v * (1 - cap[j] / norm(v))[:, None]
        share = mobility[i, j] / (mobility[i, j] + mobility[i + 1, j])
        update = np.zeros_like(r[..., 0])
        update[i, j] += 0.49 * extra * share[:, None]
        update[i + 1, j] -= 0.49 * extra * (1 - share[:, None])
        changed = norm(update) > 1e-10
        r[changed] = spin(update[changed]) @ r[changed]
    delta = np.broadcast_to(np.eye(3), (len(w), 24, 3, 3)).copy()
    delta[:, ids] = r @ orig.swapaxes(-1, -2)
    mats[:, ids] = delta[:, ids] @ mats[:, ids]
    p = w[:, :, :, 3]
    before = p.copy()
    for j in model.bones[1:]:
        a = model.parent[j]
        p[:, j] = p[:, a] + apply(delta[:, a], before[:, j] - before[:, a])


def free_turn(p, dist, fps):
    """Search for a full turn between forward-facing poses at running speed."""
    n = round(0.84 * fps)
    if len(p) <= n:
        return
    shoulders = p[:, 10] - p[:, 18]
    yaw = np.unwrap(np.arctan2(-shoulders[:, 2], shoulders[:, 0]))
    rate = yaw[n:] - yaw[:-n]
    start = np.argmax(abs(rate))
    if abs(rate[start]) < 2 * np.pi:
        return
    mid = start + n // 2
    forward = np.cross(shoulders, [0, 1, 0])
    best = None
    for lo in range(max(start - round(0.28 * fps), 0), start + 1):
        for hi in range(start + round(0.52 * fps), min(len(p), start + n + round(0.3 * fps))):
            if hi <= mid or hi - lo < 0.64 * fps or hi - lo > 1.3 * fps:
                continue
            travel = p[hi, 23] - p[lo, 23]
            if norm(travel) < 1.25 or p[lo : hi + 1, 23, 1].min() < 0.85:
                continue
            if dist[lo : hi + 1].min() < 0.265:
                continue
            if dot(unit(forward[[lo, hi]]), unit(travel)).min() < 0.38:
                continue
            arc = abs(yaw[hi] - yaw[lo])
            if not 1.77 * np.pi < arc < 2.32 * np.pi:
                continue
            if dot(unit(forward[lo:hi]), unit(travel)).min() > -0.78:
                continue
            cost = abs(arc - 2 * np.pi) + abs(yaw[lo + 1] - yaw[lo]) + abs(yaw[hi] - yaw[hi - 1])
            if best is None or cost < best[0]:
                best = cost, lo, hi
    if best is not None:
        return best[1], best[2], yaw


def solve(w, model, pair, ball, fps, cam, face, obs, mesh):
    if len(w) < 2:
        return
    p = w[:, :, :, 3]
    dist = np.column_stack([norm(p[:, [j, j - 1]] - ball[:, None]).min(1) for j in (1, 5)])
    window = free_turn(p, dist, fps)
    if window is not None and np.max(ball[window[0] : window[1] + 1, 1]) > 10:
        window = None
    if window is not None:
        from kit_turns import unwind

        proposed, part = unwind(w, ball, fps, model, window=window)
        near = norm(proposed[part][:, :, :, 3][:, [0, 1, 4, 5]] - ball[part, None]).min()
        if near > 0.225:
            print('Turn', len(w), part, near, flush=True)
            w[:] = proposed
            dist[part] = 1.0
            obs[2][part] = False
        else:
            window = None
    align(w, model, cam, face, fps)
    if len(w) >= 4:
        refine(w, model, pair, fps, obs, dist, part if window is not None else None)
        untwist(w)
    clear_ground(w, model, pair, ball, fps, dist, mesh)


def clear_ground(w, model, pair, ball, fps, dist, mesh, *, pinned=None):
    """Alternate world rotation limits and mesh clearance, keeping the ball fixed."""
    base = w.copy()
    limit(w, model, fps, dist, pinned=pinned)

    touched = np.argwhere((dist < 0.36) & (np.max(abs(w[:, [1, 5]] - base[:, [1, 5]]), axis=(2, 3)) > 1.0e-6))
    for _ in range(10):
        skin = w[:, model.bones] @ model.inv
        clear = True
        for side, basis in enumerate(pair):
            ground = shoe(skin, basis)[:, 1].min(1)
            rows = np.flatnonzero((ground < -0.0035) & ((dist[:, side] > 0.27) | (ground < -0.005)))
            if not len(rows):
                continue
            clear = False
            part = w[rows]
            correction = np.zeros((len(rows), 3))
            correction[:, 1] = 0.0005 - ground[rows]
            reposition(part, 1 + side * 4, correction)
            w[rows] = part
        for t, side in touched:
            j = 1 + side * 4
            original = boot_clearance(base[t], model, mesh, j, ball[t])
            now = boot_clearance(w[t], model, mesh, j, ball[t])
            # Keep the contact band when a rotation would move the
            # boot clear of a previously touching ball. Never pull it
            # through the floor to meet a low ball.
            if original <= 0.015 and now > 0.015:
                move = unit(w[t, j, :, 3] - ball[t]) * (0.008 - now)
            elif now < min(0.004, original) - 0.001:
                move = unit(w[t, j, :, 3] - ball[t]) * (min(0.004, original) - now) * 1.12
            else:
                continue
            move[1] = max(0, move[1])
            reposition(w[t : t + 1], j, move[None])
            clear = False
        if clear:
            break
        limit(w, model, fps, dist, pinned=pinned)


def fit(key, local, baseline, out, mesh, archive, *, process=None):
    if baseline.resolve() == out.resolve():
        raise ValueError('Keep the previous version intact')
    model, pair, surface = assets(local, mesh)
    src = local / 'shadow57'
    meta = np.array(read(src / f'meta/{key}.json'))
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    w = np.fromfile(baseline / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
    frames = meta[:, 0]
    ball = np.array([r.get('b') or [100, 100, 100] for r in data['frames']])[:, [0, 2, 1]]
    override = baseline / f'{key}.ball.json'
    changes = read(override) if override.exists() else {}
    for i, xyz in changes.items():
        ball[int(i)] = np.array(xyz)[[0, 2, 1]]
    camera, face = landmarks(local, archive, key, meta)
    face[frames % 5 == 0] = 0
    idx = np.load(local / f'restore/candidate/{key}.npz')['idx']
    uv = np.zeros((len(w), 12, 2))
    good = np.zeros((len(w), 12), bool)
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        uv[idx] = det['uv'][:, 1:13, :2]
        good[idx] = det['valid'][:, 1:13] & ~det['rejected'][:, None]

    extra = local / f'look57/kinetic/observations/{key}.npz'
    if extra.exists():
        feat = np.pad(uv, ((0, 0), (1, 0), (0, 1)))
        usable = np.pad(good, ((0, 0), (1, 0)))
        recover(feat, usable, camera, w[:, 23, :, 3], extra)
        uv, good = feat[:, 1:, :2], usable[:, 1:]
    good[frames % 5 == 0] = False
    if process is not None:
        process(key, local, meta, w, model, pair, ball[frames], data['fps'], camera, face, uv, good, surface)
    for ids in segments(meta, w) if process is None else ():
        track = w[ids]
        solve(
            track,
            model,
            pair,
            ball[frames[ids]],
            data['fps'],
            camera[ids],
            face[ids],
            (camera[ids], uv[ids], good[ids]),
            surface,
        )
        w[ids] = track
    if not np.isfinite(w).all():
        raise ValueError(key)
    (out / f'{key}.ball.json').write_text(json.dumps(changes))
    w.astype('<f4').tofile(out / f'{key}.bin')
    return key, len(w)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'out', 'mesh', 'inputs']:
        parser.add_argument(name, type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.out.resolve() == args.baseline.resolve():
        parser.error('Keep baseline separate')
    args.out.mkdir(parents=True, exist_ok=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    func = partial(
        fit, local=args.local, baseline=args.baseline, out=args.out, mesh=args.mesh, archive=read(args.inputs)
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(func, keys):
            print(*record, flush=True)

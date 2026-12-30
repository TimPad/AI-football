"""Refine sole contact and turn speed in a previous Man Base pose sequence."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_balance import assets, objective, shoe
from kit_motion import apply, norm, polar, protect, ramp, read, recover, segments, spin, stabilize, swing, unit
from kit_pose_solver import EYE, NODES, retract, rig
from scipy.spatial.transform import Rotation


def logs(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-1])


def cap_turns(mats, limit, locked):
    """Redistribute large angular increments in both directions in time."""
    rot = polar(mats)
    cur = rot.copy()
    free = (~locked).astype(float)
    for _ in range(24):
        diff = cur[1:] @ cur[:-1].swapaxes(-1, -2)
        mask = diff.trace(axis1=-1, axis2=-2) < 1 + 2 * np.cos(limit)
        t, j = np.nonzero(mask)
        if not len(t):
            break
        v = logs(diff[t, j])
        extra = np.maximum(0.0, 1 - limit / np.maximum(norm(v), 1.0e-9))
        if extra.max() < 0.0003:
            break
        corr = v * (extra * 0.485)[:, None]
        update = np.zeros_like(rot[..., 0])
        update[t, j] += corr
        update[t + 1, j] -= corr
        changed = (norm(update) > 1.0e-9) & (free[:, None] > 0)
        if not np.any(changed):
            break
        cur[changed] = spin(update[changed]) @ cur[changed]
    return cur @ rot.swapaxes(-1, -2)


def trim(w, ball, fps):
    p = w[:, :, :, 3]
    ball_near = norm(p[:, [1, 5, 0, 4]] - ball[:, None]).min(1) < 0.48
    hands = p[:, [8, 16], 1].min(1) < 0.22
    hip = p[:, [3, 7], 1].mean(1)
    fixed = ball_near | hands | (hip < 0.58) | (p[:, 14, 1] - hip < 0.31)
    out = w.copy()
    # World rotations plus forward propagation of *local* bone vectors.
    # Limit shoulder / forearm twist separately from the shoulder trajectory.
    nodes = [23, 3, 7, 2, 6, 1, 5, 10, 18, 9, 17, 14]
    cap = np.deg2rad(19.0 * min(1, 30 / fps))
    delta = cap_turns(w[:, nodes, :, :3], cap, fixed)
    delta[:, 7:11] = cap_turns(w[:, nodes[7:11], :, :3], cap, hands)
    d = np.broadcast_to(EYE, (len(w), 24, 3, 3)).copy()
    d[:, nodes] = delta
    # Keep thigh, shin and forearm changes predominantly axial.
    for joint in (2, 3, 6, 7, 9, 10, 17, 18):
        vector = p[:, joint - 1] - p[:, joint]
        residual = swing(apply(d[:, joint], vector), vector)
        d[:, joint] = spin(logs(residual) * (0.68 if joint < 8 else 0.18)) @ d[:, joint]
    d[:, [0, 4, 8, 16, 12, 13]] = d[:, [1, 5, 9, 17, 14, 14]]
    out[:, :24, :, :3] = d @ w[:, :24, :, :3]
    for a, b in [
        (23, 3),
        (23, 7),
        (23, 22),
        (22, 21),
        (21, 20),
        (20, 19),
        (20, 11),
        (20, 15),
        (15, 14),
        (14, 12),
        (14, 13),
        (11, 10),
        (19, 18),
        (10, 9),
        (18, 17),
        (9, 8),
        (17, 16),
        (3, 2),
        (7, 6),
        (2, 1),
        (6, 5),
        (1, 0),
        (5, 4),
    ]:
        out[:, b, :, 3] = out[:, a, :, 3] + apply(d[:, a], p[:, b] - p[:, a])
    out[hands] = w[hands]
    return out


def patch_data(x):
    height = np.maximum(x[:-1, 1], x[1:, 1])
    i = np.arange(len(height))
    point = height.argmin(1)
    shift = x[i + 1, :, point] - x[i, :, point]
    shift[:, 1] = 0
    return point, height[i, point], shift


def anchors(ref, w, model, pair, fps):
    original = ref[:, model.bones] @ model.inv
    current = w[:, model.bones] @ model.inv
    floor = []
    slides = []
    weights = []
    for basis in pair:
        start = shoe(original, basis)
        end = shoe(current, basis)
        foot, high, shift = patch_data(start)
        i = np.arange(len(foot))
        slip = end[i + 1, :, foot] - end[i, :, foot]
        slip[:, 1] = 0.0
        speed = norm(shift) * fps
        confidence = ramp(0.031, 0.012, high) ** 2
        # A low, fast moving foot can be in swing. Give a stable part
        # of the stride higher priority than its heel strike and toe-off.
        strength = confidence / (1 + (speed / 1.67) ** 10)
        path = np.vstack([np.zeros((1, 3)), np.cumsum(slip, axis=0)])
        for _ in range(3):
            offset = norm(stabilize(path, 160.0 * strength, 0.25) - path)
            strength /= 1 + (np.maximum(offset[1:], offset[:-1]) / 0.050) ** 9
        weights.append(39.0 * strength)
        slides.append(slip)
        floor.append(end[:, 1].min(1))
    return np.stack(floor, 1), np.stack(slides, 1), np.stack(weights, 1), w[:, 0, :, 3] - w[:, 4, :, 3]


def untwist(w):
    # Project the angular correction onto rotations about the bone axis.
    # This leaves endpoints and all stance and hand positions invariant.
    axes = [(3, 2), (7, 6), (2, 1), (6, 5), (10, 9), (18, 17), (9, 8), (17, 16)]
    joints, children = map(list, zip(*axes))
    r = w[:, joints, :, :3]
    fast = norm(np.diff(r, axis=0).reshape(len(w) - 1, len(joints), 9)) > 0.55 * norm(r[:-1, :, :, 0])
    if not fast.any():
        return w
    keep = np.flatnonzero(fast.any(0))
    joints = np.array(joints)[keep]
    children = np.array(children)[keep]
    r = polar(w[:, joints, :, :3])
    v = unit(w[:, :, :, 3][:, children] - w[:, :, :, 3][:, joints])
    total = np.zeros(v.shape[:-1])
    limit = np.deg2rad(22.0)
    for _ in range(18):
        diff = r[1:] @ r[:-1].swapaxes(-1, -2)
        i, j = np.where(np.trace(diff, axis1=-1, axis2=-2) < 1 + 2 * np.cos(limit))
        if not len(i):
            break
        rot = logs(diff[i, j])
        extra = np.maximum(0.0, 1 - limit / norm(rot))
        change = np.zeros_like(total)
        for t, sign in [(i, 0.48), (i + 1, -0.48)]:
            change[t, j] += sign * extra * (rot * v[t, j]).sum(1)
        if abs(change).max() < 0.0001:
            break
        total += change
        r = spin(v * change[..., None]) @ r
    delta = spin(v * total[..., None])
    w[:, joints, :, :3] = delta @ w[:, joints, :, :3]
    wrists = np.isin(children, [8, 16])
    w[:, children[wrists], :, :3] = delta[:, wrists] @ w[:, children[wrists], :, :3]
    return w


def finish_arms(w):
    # The limb solve can reintroduce a very fast forearm near the edge
    # of the protected region. Never move a wrist that supports a fall.
    r = w[:, [9, 17], :, :3]
    fast = norm(np.diff(r, axis=0).reshape(len(w) - 1, 2, 9)) > 0.63 * norm(r[:-1, :, :, 0])
    if not fast.any():
        return w
    fixed = w[:, [8, 16], 1, 3].min(1) < 0.25
    d = cap_turns(r, np.deg2rad(25.0), fixed)
    for delta, a, b in zip(d.transpose(1, 0, 2, 3), (9, 17), (8, 16), strict=True):
        w[:, b : a + 1, :, :3] = delta[:, None] @ w[:, b : a + 1, :, :3]
        w[:, b, :, 3] = w[:, a, :, 3] + apply(delta, w[:, b, :, 3] - w[:, a, :, 3])
    return w


def solve(ref, obs, ball, fps, model, pair):
    from kit_turns import support_targets, unwind

    ref, window = unwind(ref, ball, fps, model)
    if window is not None:
        cam, uv, good = obs
        good = good.copy()
        good[window, :10] = False
        obs = cam, uv, good
    w = trim(ref, ball, fps)
    p = w[:, :, :, 3]
    hip = p[:, [3, 7]].mean(1)
    prev = ref[:, :, :, 3]
    margin = np.minimum.reduce(
        [
            norm(prev[:, [1, 5, 0, 4]] - ball[:, None]).min(1) - 0.48,
            hip[:, 1] - 0.54,
            p[:, 14, 1] - hip[:, 1] - 0.28,
            prev[:, [8, 16], 1].min(1) - 0.22,
        ]
    )
    gain = protect(margin, fps)
    if not np.any(gain):
        return w
    contact = anchors(ref, w, model, pair, fps)
    targets = support_targets(w, window, contact, fps) if window is not None else None
    base = p[:, NODES]
    q = base.copy()
    total = np.tile(EYE, (len(w), 1, 1))
    scales = [0.5, 0.62, 0.72, 0.67, 0.61, 0.52, 0.45, 0.37, 0.31]
    if window is not None:
        scales = [0.5] * 8 + scales
    for scale in scales:
        step = objective(q, base, obs, contact, gain, fps, refine=True, targets=targets)
        step *= scale / np.maximum(1, np.max(abs(step[:, 6:]), 1) / 0.048)[:, None]
        q, turn = retract(q, step)
        total = turn @ total
    result = rig(w, base, q, total)
    result[gain == 0] = w[gain == 0]
    return finish_arms(untwist(result))


def synchronize(archive, key, local, data, cam, ball, meta, poses, uv, good, model, mesh):
    from kit_impact import boot_clearance, retime
    from kit_plant import plant

    det = read(local / f'shadow57/det/{key}.json')['detections']
    changes = {}
    for start, stop, new, obs, lag in retime(archive, key, data, det, cam, ball):
        # The old hit must be unambiguous. Reuse its player and striking side.
        possible = []
        for ids in segments(meta, poses):
            fr = meta[ids, 0]
            if not (fr[0] + 9 <= start <= fr[-1] - 10):
                continue
            i = start - int(fr[0])
            p = poses[ids, :, :, 3]
            for side, foot in enumerate([1, 5]):
                if norm(p[i - 1, foot] - ball[start - 1]) > 0.38:
                    continue
                gap = boot_clearance(poses[ids[i - 1]], model, mesh, foot, ball[start - 1])
                if abs(gap) > 0.035:
                    continue
                stance = p[i - 2 : i + 3, 5 - 4 * side, ::2]
                anchor = np.median(stance, axis=0)
                if norm(stance - anchor).max() < 0.11:
                    possible.append((ids, i, side, anchor))
        if len(possible) != 1 or not 0 < lag < 0.8:
            continue
        ids, i, side, anchor = possible[0]
        fr = meta[ids, 0]
        revised = ball.copy()
        revised[start:stop] = new[:-1]
        track = plant(
            poses[ids],
            cam[fr],
            uv[ids, 1:13, :2],
            good[ids, 1:13],
            revised[fr],
            data['fps'],
            model,
            mesh,
            events=[(i, 1 - side, anchor)],
            delay=lag,
        )
        track = untwist(track)
        hit = (1 - lag) * track[i] + lag * track[i + 1]
        gap = boot_clearance(hit, model, mesh, 1 + side * 4, new[0])
        if abs(gap) > 0.008:
            continue
        if any(
            boot_clearance(track[j], model, mesh, foot, revised[fr[j]]) < -0.005
            for j in range(i - 2, i + 3)
            for foot in (1, 5)
        ):
            continue
        poses[ids] = track
        changes.update({str(j): new[j - start, [0, 2, 1]].round(6).tolist() for j in range(start, stop)})
        print(
            'Recomputed shot',
            key,
            start,
            stop,
            round(lag, 3),
            round(gap * 1000, 3),
            'mm',
            len(obs),
            'samples',
            flush=True,
        )
    return changes


def fit(key, local, baseline, observations, out, mesh, archive=None, sync=()):
    if out.resolve() == baseline.resolve():
        raise ValueError('Keep the previous version intact')
    model, pair, vertices = assets(local, mesh)
    src = local / 'shadow57'
    meta = np.array(read(src / f'meta/{key}.json'))
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    w = np.fromfile(baseline / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
    frames = meta[:, 0]
    ball = np.array([r.get('b') or [100, 100, 100] for r in data['frames']])[:, [0, 2, 1]]
    with np.load(local / f'restore/candidate/{key}.npz') as det:
        idx = det['idx']
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        if not np.array_equal(det['ids'][:, :2], meta[idx, :2]):
            raise ValueError('Observation order mismatch')
        camera = det['P']
        uv = np.zeros((len(w), 17, 3))
        good = np.zeros((len(w), 17), bool)
        uv[idx] = det['uv']
        good[idx] = det['valid'] & ~det['rejected'][:, None]
    recover(uv, good, camera[frames], w[:, 23, :, 3], observations / f'{key}.npz')
    good[frames % 5 == 0] = False
    res = w.copy()
    for ids in segments(meta, w):
        if len(ids) < 5:
            continue
        obs = camera[frames[ids]], uv[ids, 1:13, :2], good[ids, 1:13]
        res[ids] = solve(w[ids], obs, ball[frames[ids]], data['fps'], model, pair)
    changes = {}
    if key in sync:
        changes = synchronize(archive, key, local, data, camera, ball, meta, res, uv, good, model, vertices)
    if not np.isfinite(res).all():
        raise ValueError(key)
    (out / f'{key}.ball.json').write_text(json.dumps(changes, allow_nan=False))
    res.astype('<f4').tofile(out / f'{key}.bin')
    return key, len(w)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'observations', 'out', 'mesh']:
        parser.add_argument(name, type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--sync', nargs='+', default=[])
    args = parser.parse_args()
    if args.sync and args.archive is None:
        parser.error('Provide local source archive for ball synchronization')
    if args.out.resolve() == args.baseline.resolve():
        parser.error('Keep baseline separate')
    args.out.mkdir(parents=True, exist_ok=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    if not set(args.sync).issubset(keys):
        parser.error('Unknown scene requested for ball synchronization')
    func = partial(
        fit,
        local=args.local,
        baseline=args.baseline,
        observations=args.observations,
        out=args.out,
        mesh=args.mesh,
        archive=args.archive,
        sync=args.sync,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(func, keys):
            print(*record, flush=True)

"""Second contact pass. Keep stance patches fixed, leave take-off and swings free."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit, reposition
from kit_balance import objective, shoe
from kit_motion import apply, norm, protect, ramp, read, segments, smooth, spin, swing
from kit_pose_solver import NODES, retract, rig
from kit_stride import logs, patch_data, untwist


def contact_profile(x, fps):
    """Estimate pressure on the same piece of sole across two adjacent frames."""
    _, high, shift = patch_data(x)
    floor = x[:, 1].min(1)
    speed = norm(shift) * fps
    near = ramp(0.049, 0.014, high)
    anchored = np.maximum(
        ramp(1.86, 0.8, speed) * ramp(0.108, 0.058, high), ramp(2.98, 1.43, speed) * ramp(0.047, 0.016, high)
    )
    # Ignore momentary heel lifts in a sustained contact. Avoid extending the
    # stance into an airborne step simply because the foot is near the floor.
    pressure = np.maximum(np.r_[anchored, 0], np.r_[0, anchored])
    lock = 6400 * anchored**3 + 1.75 * ramp(2.94, 1.7, speed) * near**2
    drag = near**2 * (0.079 + 0.262 * ramp(3.3, 6.60, speed))
    travel = norm(smooth(shift, 0.028 * fps)) * fps
    swing = np.minimum(np.r_[0, travel], np.r_[travel, 0])
    # Transition from braking to toe-off. A planted patch always has priority.
    gap = ramp(1.42, 4.7, swing) * ramp(0.96, 0.11, pressure)
    target = 0.0007 + 0.035 * smooth(gap, 0.036 * fps) * (1 - pressure)
    return floor, shift, lock + drag, target, pressure * ramp(0.043, 0.021, floor)


def absorb(w, result, gain, fps):
    """Let the lumbar spine absorb pelvis corrections during stance.
    Keep the observed world rotations above the chest, including gaze.
    """
    base = w[:, :, :, 3]
    moved = result[:, :, :, 3]
    reach = base[:, 20] - base[:, 22]
    ref = smooth(moved[:, 20] - base[:, 20], 0.094 * fps) * gain[:, None]
    desired = base[:, 20] + ref - moved[:, 22]
    delta = logs(swing(reach, desired))
    turn = spin(delta / np.maximum(1, norm(delta) / 0.154)[:, None])
    result[:, [21, 22], :, :3] = turn[:, None] @ w[:, [21, 22], :, :3]
    for j in (21, 20):
        moved[:, j] = moved[:, 22] + apply(turn, base[:, j] - base[:, 22])
    result[:, 8:21, :, :3] = w[:, 8:21, :, :3]
    moved[:, 8:20] = base[:, 8:20] + (moved[:, 20] - base[:, 20])[:, None]


def step_fit(w, model, pair, dist, obs, fps, *, blocked=None):
    p = w[:, :, :, 3]
    safe = np.minimum.reduce(
        [dist.min(1) - 0.398, p[:, 23, 1] - 0.52, p[:, 14, 1] - p[:, 23, 1] - 0.216, p[:, [8, 16], 1].min(1) - 0.22]
    )
    if blocked is not None:
        safe[blocked] = 0
    gain = protect(safe, fps)
    if not gain.any():
        return False
    skin = w[:, model.bones] @ model.inv
    floor, slides, weights, target, pressure = [
        np.stack(group, 1) for group in zip(*(contact_profile(shoe(skin, b), fps) for b in pair), strict=True)
    ]
    if not ((weights > 0.015) & (gain[1:, None] > 0)).any():
        return False
    base = p[:, NODES]
    # Fit the whole chain. Protect the opposite supporting foot while the
    # swinging foot clears the floor, including in an asymmetric sidestep.
    goals = base[:, 10:].copy()
    goals[:, :, 1] += np.maximum(0, target - floor) - pressure * np.maximum(0, floor - 0.002) * 0.92
    anchor = np.tile([26.0, 1560.0, 26.0], (len(w), 2, 1))
    anchor[:, :, 1] += 1200 * pressure
    contact = (floor, slides, weights, p[:, 0] - p[:, 4])
    total = np.tile(np.eye(3), (len(w), 1, 1))
    q = base.copy()
    for scale in [
        0.57,
        0.6,
        0.58,
        0.52,
        0.53,
        0.45,
        0.5,
        0.5,
        0.56,
        0.67,
        0.67,
        0.81,
        0.7,
        0.56,
        0.47,
        0.42,
        0.3,
        0.28,
    ]:
        step = objective(
            q, base, obs, contact, gain, fps, refine=True, foot_prior=(goals, anchor), running=True, preserve=True
        )
        step *= scale / np.maximum(1, np.max(abs(step[:, 6:]), 1) / 0.037)[:, None]
        q, turn = retract(q, step)
        total = turn @ total
    result = rig(w, base, q, total)
    if blocked is None:
        # Keep the original crossing if the new anchor crowds the other
        # forefoot. Re-solve with a gradual release on both sides of the gap.
        toes = result[:, 0, :, 3] - result[:, 4, :, 3]
        gap = norm(toes)
        blocked = (gap < 0.126) & (gap < norm(contact[3]) - 0.0005)
        if blocked.any():
            return step_fit(w, model, pair, dist, obs, fps, blocked=blocked)
    absorb(w, result, gain, fps)
    w[gain > 0] = result[gain > 0]
    return True


def toe_guard(track, original, model, pair, ball, fps, dist, mesh):
    """Check the final FK pose, as angular limits can displace an ankle again."""
    initial = norm(original[:, 0, :, 3] - original[:, 4, :, 3])
    minimum = np.minimum(initial - 0.0003, 0.120)
    safe = protect(dist.min(1) - 0.395, fps)
    for _ in range(4):
        delta = track[:, 0, :, 3] - track[:, 4, :, 3]
        gap = norm(delta)
        bad = gap < minimum
        if not bad.any():
            return
        lateral = delta.copy()
        lateral[:, 1] = 0.0
        direction = lateral / np.maximum(norm(lateral)[:, None], 1.0e-6)
        push = np.where(bad, 0.004 + minimum - gap, 0)
        step = direction * push[:, None]
        step = (0.66 * step + 0.9 * smooth(step, 0.038 * fps)) * safe[:, None]
        skin = track[:, model.bones] @ model.inv
        height = np.stack([shoe(skin, b)[:, 1].min(1) for b in pair], 1)
        mobility = 0.24 + ramp(0.003, 0.052, height)
        weights = mobility / mobility.sum(1, keepdims=True)
        for side, foot in enumerate((1, 5)):
            use = np.flatnonzero(norm(step) > 1e-6)
            if not len(use):
                continue
            local = track[use]
            reposition(local, foot, step[use] * weights[use, side, None] * (1 - 2 * side))
            track[use] = local
        clear_ground(track, model, pair, ball, fps, dist, mesh)
    gap = norm(track[:, 0, :, 3] - track[:, 4, :, 3])
    if np.any((gap < 0.115) & (initial >= 0.115)):
        track[:] = original


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    from kit_dive import falls
    from kit_roll_keeper import refine_fall

    with np.load(local / f'restore/candidate/{key}.npz') as det:
        idx = det['idx']
    raw = np.zeros((len(w), 17, 3))
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        raw[idx] = det['uv']
    raw[meta[:, 0] % 5 == 0] = 0
    bends = np.fromfile(local / f'shadow57/palm/{key}.weights', '<f4').reshape(-1, 4)
    for ids in segments(meta, w):
        if len(ids) < 4:
            continue
        track = w[ids]
        p = track[:, :, :, 3]
        dist = np.column_stack([norm(p[:, [j, j - 1]] - ball[ids, None]).min(1) for j in (1, 5)])
        if falls(meta[ids], track, fps).any():
            phase = refine_fall(track, raw[ids], cam[ids], model, pair, mesh, fps, ball[ids], bends[ids], dist)
            if phase:
                print(key, meta[ids[0], 2], phase)
        elif step_fit(track, model, pair, dist, (cam[ids], uv[ids], good[ids]), fps):
            untwist(track)
            clear_ground(track, model, pair, ball[ids], fps, dist, mesh)
            track = track.astype('<f4').astype(float)
            toe_guard(track, w[ids], model, pair, ball[ids], fps, dist, mesh)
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

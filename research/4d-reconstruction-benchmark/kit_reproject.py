"""Fit visible joint residuals jointly with the world-space support patch."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit
from kit_balance import shoe
from kit_dive import falls, land
from kit_motion import dot, norm, protect, ramp, read, segments, smooth, unit
from kit_pose_solver import (
    ENDS,
    NODES,
    D,
    band_solve,
    cross_matrix,
    difference,
    jacobian,
    product,
    projection,
    retract,
    rhs,
    rig,
)
from kit_roll import toe_guard
from kit_stride import patch_data, untwist


def match_fall(obs, confidence, guess, scale):
    """Reject intruders and match crossed knees/ankles in the image plane."""
    obs = obs.copy()
    confidence = confidence.copy()
    for i in (2, 4, 8, 10):
        pair = obs[:, i : i + 2]
        weights = confidence[:, i : i + 2]
        estimate = guess[:, i : i + 2]
        dist = norm(pair - estimate) / scale[:, None]
        flip = norm(pair[:, ::-1] - estimate) / scale[:, None]
        swap = (weights.min(1) > 0.25) & (flip.sum(1) + 0.14 < dist.sum(1)) & (flip.max(1) < 0.38)
        pair[swap] = pair[swap, ::-1]
        weights[swap] = weights[swap, ::-1]
        merged = norm(pair[:, 0] - pair[:, 1]) < 0.10 * scale
        weights[merged, np.argmax(norm(pair - estimate)[merged], axis=1)] = 0
    d = norm(obs - guess) / scale[:, None]
    occluded = (np.median(d[:, [0, 1, 6, 7]], axis=1) > 0.31) | (np.min(d[:, :2], axis=1) > 0.38)
    confidence[occluded] = 0
    return obs, ramp(0.19, 0.62, confidence) * ramp(0.44, 0.22, d)


def targets(base, cam, uv, good, fps, raw):
    xy, j = projection(base, cam)
    size = norm(j[:, :, 1]).clip(10)
    wt = good.astype(float)
    if raw is not None:
        uv, wt = match_fall(raw[:, 1:13, :2], raw[:, 1:13, 2], xy, size.mean(1))
        wt *= np.array([1.45] * 2 + [0.88] * 2 + [1.35] * 2 + [1.6] * 2 + [0.73] * 2 + [0.66] * 2)
    shift = np.where(wt[..., None] > 0, uv - xy, 0)
    wt *= ramp(0.46, 0.19, norm(shift) / size)
    # Interpolate *corrections*, never image positions across camera pans.
    sigma = fps * (0.056 if raw is not None else 0.053)
    conf = smooth(wt, sigma)
    motion = smooth(shift * wt[:, :, None], sigma) / conf.clip(0.055)[:, :, None]
    return xy + motion, conf


def patches(x, fps, keeper=False):
    floor = x[:, 1].min(1)
    _, high, step = patch_data(x)
    v = norm(step) * fps
    load = ramp(0.081, 0.021, high)
    if keeper:
        anchored = ramp(1.40, 0.55, v) * ramp(0.091, 0.05, high)
        lock = 1.75e8 * anchored**3 + 5200 * load**2 * ramp(2.22, 1.26, v) ** 3
        drag = load**2 * (120 + 420 * ramp(3.5, 6.0, v))
    else:
        anchored = ramp(2.12, 0.60, v) * ramp(0.091, 0.05, high)
        lock = 1.75e8 * anchored**3 + 2.1e4 * load**2 * ramp(2.97, 2.03, v) ** 3
        # Brake approaching the ground without pinning a fast swing in midair.
        drag = load**2 * (68 + 890 * ramp(3.45, 5.85, v))
    return floor, step, lock + drag


def accumulate(diag, b, j, error, weight):
    weighted = j * weight[..., None]
    diag += product(weighted, j)
    b -= rhs(weighted, error)


def release_profile(slides, floor, fps, keeper):
    """Retain the direction of travel through toe-off and distribute braking."""
    prior = norm(slides) * fps
    high = np.maximum(floor[:-1], floor[1:])
    if keeper:
        low = ramp(0.055, 0.016, high)
        factor = 1 - low * (0.068 + 0.038 * ramp(3.2, 6.0, prior))
        preserve = ramp(1.15, 2.4, prior) * (220 + 2150 * low + 625 * ramp(0.092, 0.048, high))
        ceiling = np.maximum(0.004, prior * 0.996)
        brake = 5100 * ramp(0.084, 0.041, high)
    else:
        low = ramp(0.069, 0.018, high)
        factor = 1 - low * (0.035 + 0.134 * ramp(2.95, 4.35, prior))
        preserve = ramp(1.15, 2.4, prior) * (40 + 7600 * low)
        ceiling = np.maximum(0.004, prior * (1.0 - 0.112 * low))
        brake = 6700 * ramp(0.092, 0.038, high)
    return slides * factor[:, :, None], preserve, ceiling, brake


def solve(base, cam, obs, support, gain, fps, head):
    keeper = head is not None
    q = base.copy()
    total = np.tile(np.eye(3), (len(base), 1, 1))
    floor, slides, pressure = support
    uv, confidence = obs
    dt = fps / 25
    reg = np.array([35] * 2 + [29] * 2 + [25] * 2 + [48] * 2 + [54] * 2 + [84] * 2, dtype=float)
    acc = np.array([920] * 2 + [565] * 2 + [495] * 2 + [1500] * 2 + [780] * 2 + [104] * 2)
    radius = np.array([0.08] * 2 + [0.109] * 4 + [0.072] * 2 + [0.1] * 2 + [0.115] * 2)
    if keeper:
        reg *= 0.39
        radius *= 2.9
        acc = acc.astype(float) * 1.25
    else:
        acc *= np.array([14] * 2 + [15] * 4 + [14] * 2 + [12] * 2 + [2] * 2)
        confidence = confidence * np.array([1.65] * 6 + [1.74] * 2 + [1.16] * 2 + [0.44] * 2)
    retain = np.array([0.38] * 2 + [0.52] * 4 + [0.43] * 2 + [0.39] * 2 + [0.49] * 2)[None, :, None]
    if keeper:
        retain = retain * 0.125
    transfer, preserve, ceiling, brake = release_profile(slides, floor, fps, keeper)
    for it in range(17):
        jac = jacobian(q) * gain[:, None, None, None]
        delta = q - base
        penalty = np.maximum(0.0, 1 - radius / norm(delta).clip(1.0e-6))
        diag = product(jac * reg[None, :, None, None], jac)
        b = -rhs(jac * reg[None, :, None, None], delta)
        diag[:, np.arange(D), np.arange(D)] += 2.3
        one, two = np.zeros_like(diag[1:]), np.zeros_like(diag[2:])
        accumulate(diag, b, jac, delta * penalty[:, :, None], penalty[:, :, None] * 2300)
        xy, j = projection(q, cam)
        size = norm(j[:, :, 1]).clip(10)
        residual = (xy - uv) / size[:, :, None]
        weight = confidence * 720 / np.sqrt(1 + (norm(residual) / 0.091) ** 2)
        accumulate(diag, b, (j / size[:, :, None, None]) @ jac, residual, weight[:, :, None])
        difference(diag, one, two, b, jac, np.diff(delta + base * retain, 2, axis=0), acc[None, :, None] * dt**4, 2)
        difference(diag, one, two, b, jac, np.diff(delta, axis=0), np.array(45 * dt**2), 1)
        # Keep the bend plane when either leg approaches full extension.
        pole = base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])
        axis = unit(base[:, 10:] - base[:, 6:8])
        pole = unit(pole - axis * dot(axis, pole)[:, :, None])
        bend = dot(pole, q[:, 8:10] - 0.5 * (q[:, 6:8] + q[:, 10:]))
        margin = np.minimum(0.045, 0.97 * dot(pole, base[:, 8:10] - 0.5 * (base[:, 6:8] + base[:, 10:])))
        row = (pole[:, :, None] @ (jac[:, 8:10] - 0.5 * (jac[:, 6:8] + jac[:, 10:])))[:, :, 0]
        accumulate(diag, b, row, bend - margin, 3200.0 * (bend < margin))
        bones = q[:, ENDS] - q[:, ENDS - 2]
        drift = np.diff(bones, axis=0)
        speed = norm(drift) / norm(bones[:-1]).clip(1.0e-6)
        difference(
            diag, one, two, b, jac[:, ENDS] - jac[:, ENDS - 2], drift, 165 * ramp(0.21, 0.49, speed * dt)[:, :, None], 1
        )
        slip = slides + np.diff(delta[:, 10:], axis=0)
        foot = jac[:, 10:]
        difference(diag, one, two, b, foot, slip, pressure[:, :, None] * [1.0, 0.0, 1.0], 1)
        # Do not release an anchor by displacing the next frame.
        rate = norm(slip) * fps
        difference(diag, one, two, b, foot, slip - transfer, preserve[:, :, None] * [1.0, 0.0, 1.0], 1)
        excess = rate - ceiling
        soften = brake * ramp(-0.27, 0.035, excess)
        difference(
            diag,
            one,
            two,
            b,
            foot,
            slip * (np.maximum(0, excess) / rate.clip(1.0e-7))[:, :, None],
            soften[:, :, None] * [1.0, 0.0, 1.0],
            1,
        )
        y = floor + delta[:, 10:, 1]
        load = ramp(0.073, 0.021, floor)
        vertical = load * (4900 if keeper else 35000) + 67000 * ramp(0.0004, -0.0025, y)
        accumulate(
            diag, b, foot[:, :, 1], y - np.maximum(floor * (1.0 - (0.0 if keeper else 0.09) * load), 0.0006), vertical
        )
        if keeper:
            # Preserve the low pelvis and the planted palm. The shoulder
            # can still roll and the upper body can move in depth.
            hip = q[:, 6:8, 1].mean(1)
            low = ramp(0.4, 0.22, base[:, 6:8, 1].mean(1))
            accumulate(diag, b, jac[:, 6:8, 1].mean(1), hip - base[:, 6:8, 1].mean(1), 19500 * low)
            braced = ramp(0.22, 0.112, base[:, 4:6, 1])
            accumulate(diag, b, jac[:, 4:6, 1], delta[:, 4:6, 1], 9800 * braced)
            near = ramp(0.20, 0.086, base[:, 2:4, 1])
            accumulate(diag, b, jac[:, 2:4, 1], delta[:, 2:4, 1], 5800 * near)
            ground = ramp(0.21, 0.105, base[:, 8:10, 1])
            accumulate(diag, b, jac[:, 8:10, 1], delta[:, 8:10, 1], 12500 * ground)
            # Stabilise a short descent onto one side. A low wrist beneath
            # a shoulder can support weight, a high glove cannot.
            leaned = ramp(0.07, 0.198, abs(base[:, 0, 1] - base[:, 1, 1]))
            contact = smooth(leaned * ramp(0.28, 0.11, base[:, 4:6, 1].min(1)), fps * 0.19)
            stabilize = contact * ramp(0.32, 0.54, base[:, :2, 1].mean(1))
            accumulate(diag, b, jac[:, :2, 1], delta[:, :2, 1], 2700 * stabilize[:, None])
            accumulate(diag, b, jac[:, 4:6], delta[:, 4:6], 285 * stabilize[:, None, None])
            fit_head(head, cam, q, total, jac, gain, diag, b)
            clearance(q, jac, diag, b)
        step = band_solve(diag, one, two, b) * gain[:, None]
        step *= (0.32 if it >= 9 and (keeper or it < 15) else 0.64) / np.maximum(
            1, np.max(abs(step[:, 6:]), 1) / 0.047
        )[:, None]
        q, turn = retract(q, step)
        total = turn @ total
    return q, total


def clearance(q, jac, diag, b):
    # Signed distance from the torso capsule. The closest point fraction
    # is constant to first order along the separation normal.
    c = q[:, 6:8].mean(1)
    jc = jac[:, 6:8].mean(1)
    axis = q[:, :2].mean(1) - c
    directions = jac[:, :2].mean(1) - jc
    ends = np.concatenate((q[:, 4:6], 0.5 * (q[:, 2:4] + q[:, 4:6]), q[:, 10:]), axis=1)
    j = np.concatenate((jac[:, 4:6], 0.5 * (jac[:, 2:4] + jac[:, 4:6]), jac[:, 10:]), axis=1)
    t = np.clip(dot(ends - c[:, None], axis[:, None]) / dot(axis, axis).clip(1.0e-6)[:, None], 0, 1)
    v = ends - c[:, None] - t[:, :, None] * axis[:, None]
    row = (unit(v)[:, :, None] @ (j - jc[:, None] - t[:, :, None, None] * directions[:, None]))[:, :, 0]
    dist = norm(v) - np.array([0.21, 0.21, 0.194, 0.194, 0.206, 0.206])
    accumulate(diag, b, row, dist, 6100 * ramp(0.012, -0.014, dist))


def head_target(w, model, mesh, raw, cam, fps):
    # Centre of the head surface in the head bone's coordinates, with
    # world gaze held constant. The nose is only a weak vertical cue.
    joints = np.array(model.bones)[mesh[np.arange(len(mesh)), 9 + np.argmax(mesh[:, 13:17], axis=1)].astype(int)]
    xyz = mesh[joints == 14, :3]
    centre = 0.5 * (xyz.max(0) + xyz.min(0))
    rest = model.inv[model.bones.index(14)] @ np.r_[centre, 1]
    offset = w[:, 14, :, :3] @ rest[:3]
    p = w[:, :, :, 3]
    head = p[:, 14] + offset
    xy, j = projection(head[:, None], cam)
    size = norm(j[:, 0, 1]).clip(10)
    r = (raw[:, 0, :2] - xy[:, 0]) / size[:, None] - [0, 0.026]
    wt = ramp(0.22, 0.62, raw[:, 0, 2]) * ramp(0.3, 0.14, norm(r))
    conf = smooth(wt, 0.065 * fps)
    target = xy[:, 0] + size[:, None] * smooth(wt[:, None] * r, 0.065 * fps) / conf.clip(0.07)[:, None]
    return p[:, 14] - p[:, NODES[6:8]].mean(1), offset, target, conf


def fit_head(head, cam, q, total, jac, gain, diag, b):
    neck, offset, target, conf = head
    v = (total @ neck[:, :, None])[:, :, 0]
    x = q[:, 6:8].mean(1) + v + offset
    row = jac[:, 6:8].mean(1)
    row[:, :, 3:6] = cross_matrix(v) * gain[:, None, None]
    xy, j = projection(x[:, None], cam)
    size = norm(j[:, 0, 1]).clip(10)
    accumulate(
        diag, b, (j[:, 0] @ row) / size[:, None, None], (xy[:, 0] - target) / size[:, None], conf[:, None] * [290, 1240]
    )


def refine(w, model, pair, dist, cam, uv, good, fps, raw, mesh):
    p = w[:, :, :, 3]
    safe = dist.min(1) - 0.398
    if raw is None:
        safe = np.minimum.reduce(
            [safe, p[:, 23, 1] - 0.52, p[:, 14, 1] - p[:, 23, 1] - 0.20, p[:, [8, 16], 1].min(1) - 0.25]
        )
    gain = protect(safe, fps)
    if not gain.any():
        return False
    skin = w[:, model.bones] @ model.inv
    support = [
        np.stack(group, 1) for group in zip(*(patches(shoe(skin, b), fps, raw is not None) for b in pair), strict=True)
    ]
    base = p[:, NODES]
    obs = targets(base, cam, uv, good, fps, raw)
    head = head_target(w, model, mesh, raw, cam, fps) if raw is not None else None
    q, total = solve(base, cam, obs, support, gain, fps, head)
    out = rig(w, base, q, total)
    # Compensate at the neck for the world-space gaze estimate.
    out[:, 12:15, :, :3] = w[:, 12:15, :, :3]
    out[:, 12:14, :, 3] = p[:, 12:14] + (out[:, 14, :, 3] - p[:, 14])[:, None]
    w[gain > 0] = out[gain > 0]
    return True


def restore_support(track, base, model, mesh, bends, fps, dist, active):
    from kit_dive import surface_heights
    from kit_motion import XZ
    from native_palm import place_elbow

    ids = np.flatnonzero(active)
    prev = surface_heights(base[ids], model, mesh, bends[ids], [[8], [16]])
    for _ in range(2):
        land(track, model, mesh, bends, fps, dist, active)
        gap = surface_heights(track[ids], model, mesh, bends[ids], [[8], [16]])
        for i, j in enumerate((8, 16)):
            contact = ramp(0.041, 0.016, prev[:, i])
            step = np.maximum(gap[:, i] - 0.004, 0) * contact
            part = track[ids]
            goal = part[:, j, :, 3].copy()
            goal[:, 1] -= step
            shoulder, mid = part[:, j + 2, :, 3], part[:, j + 1, :, 3]
            span = norm(shoulder - mid) + norm(mid - part[:, j, :, 3]) - 0.007
            limit = np.sqrt(np.maximum(0.001, span**2 - (shoulder[:, 1] - goal[:, 1]) ** 2))
            planar = (goal - shoulder) * XZ
            goal -= unit(planar) * (np.maximum(0, norm(planar) - limit) * contact)[:, None]
            place_elbow(part, (j + 2, j + 1, j), goal, mid - shoulder)
            mask = step > 0.0005
            track[ids[mask]] = part[mask]
    land(track, model, mesh, bends, fps, dist, active)


def improves_fall(before, after, cam, raw, valid, phase):
    """Only accept changes supported by the unambiguous fit observations.

    Use the original detector order here, before side reassignment.
    No contribution from the withheld frames, even for model selection.
    """
    eligible = (phase > 0.5)[:, None] & valid
    if eligible.sum() < 8:
        return False

    def error(w):
        xy, _ = projection(w[:, :, :, 3][:, NODES], cam)
        return np.median(norm(xy - raw[:, 1:13, :2])[eligible])

    return error(after) < error(before)


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    with np.load(local / f'restore/candidate/{key}.npz') as det:
        idx = det['idx']
    raw = np.zeros((len(w), 17, 3))
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        raw[idx] = det['uv']
        valid = np.zeros((len(w), 12), bool)
        valid[idx] = det['valid'][:, 1:13] & ~det['rejected'][:, None]
    valid[meta[:, 0] % 5 == 0] = False
    raw[meta[:, 0] % 5 == 0] = 0
    bends = np.fromfile(local / f'shadow57/palm/{key}.weights', '<f4').reshape(-1, 4)
    for ids in segments(meta, w):
        if len(ids) < 4:
            continue
        track = w[ids]
        p = track[:, :, :, 3]
        dist = np.column_stack([norm(p[:, [j, j - 1]] - ball[ids, None]).min(1) for j in (1, 5)])
        phase = falls(meta[ids], track, fps)
        keeper = phase.any()
        if not refine(track, model, pair, dist, cam[ids], uv[ids], good[ids], fps, raw[ids] if keeper else None, mesh):
            continue
        untwist(track)
        clear_ground(track, model, pair, ball[ids], fps, dist, mesh)
        track = track.astype('<f4').astype(float)
        toe_guard(track, w[ids], model, pair, ball[ids], fps, dist, mesh)
        if keeper:
            restore_support(track, w[ids], model, mesh, bends[ids], fps, dist, phase > 0)
            if not improves_fall(w[ids], track, cam[ids], raw[ids], valid[ids], phase):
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

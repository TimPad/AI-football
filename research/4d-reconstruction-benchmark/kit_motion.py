"""Refine continuous Man Base tracks before packing. All coordinates in metres, Y up."""

import argparse
import json
from pathlib import Path

import numpy as np
from native_rig import Model
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, minimum_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 1.0, 0.0])
XZ = 1 - UP
I = np.eye(3)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-10)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def apply(r, v):
    return (r @ v[..., None])[..., 0]


def smooth(v, sigma):
    return gaussian_filter1d(v, sigma, axis=0, mode='nearest')


def polar(x):
    u, _, v = np.linalg.svd(x)
    u[..., :, 2] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def spin(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape, 3)


def swing(a, b):
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    return spin(unit(v) * np.arctan2(norm(v), dot(a, b))[..., None])


def toward(r, s, t):
    rv = Rotation.from_matrix((s @ r.swapaxes(-1, -2)).reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-1])
    return spin(rv * t[..., None]) @ r


def segments(meta, world):
    for track in np.unique(meta[:, 2]):
        idx = np.flatnonzero(meta[:, 2] == track)
        cut = (np.diff(meta[idx, 0]) != 1) | (norm(np.diff(world[idx, 23, :3, 3], axis=0)) > 0.70)
        yield from np.split(idx, np.flatnonzero(cut) + 1)


def cycle(bank):
    # The 25 Hz CMU 09_03 take has two consecutive support peaks at 9 and 19.
    # Average the two half-strides with left/right reflection for a periodic prior.
    src = json.loads((bank / 'sources.json').read_text())
    clip = next(i for i, s in enumerate(src) if s['source'] == 'cmu' and s['id'] == '09_03')
    with np.load(bank / 'bank25.npz') as data:
        mask = data['clip'] == clip * 2
        b = data['bone'][mask].astype(float)
        x = data['x'][mask]
    if len(b) < 24 or min(x[9, 64], x[19, 63]) < 0.56:
        raise ValueError('Run reference has changed')
    ids = np.arange(4, 24)
    right = b[ids]
    left = right[np.arange(20) - 10][:, [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]] * [-1, 1, 1]
    left[:, 2] *= -1
    ref = unit(gaussian_filter1d(right + left, 0.56, axis=0, mode='wrap'))
    return np.roll(ref, -5, axis=0)


def phase_path(cost, rate):
    """Minimum-cost forward path through a periodic reference, no resets during occlusion."""
    n, m = cost.shape
    phase = np.arange(m)
    steps = np.arange(max(3, int(np.ceil(rate.max())) + 3))
    pred = (phase[:, None] - steps) % m
    prev = np.zeros((n, m), int)
    score = cost[0]
    for i in range(1, n):
        loss = score[pred] + 0.16 * (steps - rate[i]) ** 2
        j = np.argmin(loss, axis=1)
        prev[i] = pred[phase, j]
        score = cost[i] + loss[phase, j]
    path = np.empty(n, int)
    path[-1] = np.argmin(score)
    for i in range(n - 1, 0, -1):
        path[i - 1] = prev[i, path[i]]
    return smooth(np.unwrap(path * (2 * np.pi / m)), 0.85) * m / (2 * np.pi)


def match(ref, p, forward, speed, fps, obs):
    # Compare ankle and knee separation, not player location. Body proportions,
    # court calibration and vertical camera jitter then have less influence.
    n = len(p)
    side = np.cross(UP, forward)
    basis = np.stack([side, np.broadcast_to(UP, side.shape), forward], axis=-1)
    leg = ref[:, 7:9] * 0.44
    feet = leg + ref[:, 9:11] * 0.42
    cost = np.zeros((n, len(ref)))
    proj, uv, good = obs
    root = p[:, [3, 7]].mean(1)
    c = apply(proj[:, :, :3], root) + proj[:, :, 3]
    J = (proj[:, :2, :3] - c[:, :2, None] / c[:, 2, None, None] * proj[:, 2:3, :3]) / c[:, 2, None, None]
    for part, ids, idx, weight in [(feet, [1, 5], 11, 1.0), (leg, [2, 6], 9, 0.8)]:
        v = part[:, 0] - part[:, 1] + [0.184, 0, 0]
        delta = p[:, ids[0]] - p[:, ids[1]]
        difference = delta[:, None] - (v @ basis.transpose(0, 2, 1))
        cost += weight * np.minimum(norm(difference) ** 2, 0.45)
        observed = uv[:, idx, :2] - uv[:, idx + 1, :2]
        reproj = observed[:, None, :] - v @ (J @ basis).transpose(0, 2, 1)
        ok = good[:, idx] & good[:, idx + 1]
        scale = np.maximum(norm(J[:, 1]), 5)
        cost += weight * ok[:, None] * 4.4 * np.minimum((norm(reproj) / scale[:, None]) ** 2, 0.38)
    arm = (ref[:, 3:5] + ref[:, 5:7]) * 0.27
    cost += 0.30 * np.square(dot(p[:, 8] - p[:, 16], forward)[:, None] - (arm[:, 0, 2] - arm[:, 1, 2]))
    rate = np.clip(1.02 + 0.14 * speed, 1.22, 1.94) * len(ref) / fps
    grid = np.arange(len(ref) * 3) / 3
    k = grid.astype(int)
    interpolated = mix(cost.T[k], cost.T[(k + 1) % len(ref)], grid - k).T
    t = phase_path(interpolated, rate * 3) / 3
    lo = np.floor(t).astype(int)
    return unit(mix(ref[lo % len(ref)], ref[(lo + 1) % len(ref)], (t - lo)[:, None])) @ basis.transpose(0, 2, 1)


def stabilize(pos, strength, weight):
    """Minimise displacement plus weighted support velocity and second differences."""
    n = len(pos)
    if n < 3:
        return pos.copy()
    band = np.zeros((3, n))
    band[0] = 1
    band[0, 1:] += strength
    band[0, :-1] += strength
    band[1, :-1] = -strength
    band[0, 2:] += weight
    band[0, 1:-1] += 4 * weight
    band[0, :-2] += weight
    band[1, :-2] -= 2 * weight
    band[1, 1:-1] -= 2 * weight
    band[2, :-2] = weight
    return solveh_banded(band, pos, lower=True)


def soles(surface, model):
    vertices = np.fromfile(surface, '<f4').reshape(-1, 29)[:, :3]
    result = []
    for s, i in enumerate((1, 5)):
        v = vertices[(vertices[:, 0] * (1 - 2 * s) > 0) & (vertices[:, 1] < 0.093)]
        result.append(v[ConvexHull(v).vertices] - model.world[i, :3, 3])
    return result


def height(rot, cloud):
    return -(rot[:, 1, :] @ cloud.T).min(1)


def separate(toes, heights, axis, dt):
    """Keep enough space across the two forefeet. Prefer moving the airborne shoe."""
    relative = toes[0] - toes[1]
    distance = norm(relative)
    needed = np.clip(0.148 - distance, 0, 0.074)
    direction = unit(relative * XZ + 0.027 * axis)
    # Spread the correction over the approach, including both sides of closest contact.
    correction = smooth(direction * needed[:, None], 0.83 * dt)
    fraction = 0.5 + 0.4 * np.tanh((heights[0] - heights[1]) / 0.045)
    return correction * fraction[:, None], -correction * (1 - fraction[:, None])


def protect(distance, fps):
    # Zero change at the event and an eased, two-sided transition.
    dt = np.arange(len(distance))
    fixed = distance <= 0.0
    if not fixed.any():
        return np.ones(len(dt))
    return ramp(0, 0.18 * fps, distance_transform_edt(~fixed))


def refine(world, fps, ball, obs, model, clouds, ref):
    p = world[:, :, :3, 3]
    n = len(p)
    if n < 6:
        return world.copy()
    dt = fps / 25
    hips = p[:, [3, 7]].mean(1)
    head = p[:, 14]
    sep = norm(p[:, [1, 5, 0, 4]] - ball[:, None]).min(1)
    margin = np.minimum.reduce(
        [sep - 0.48, hips[:, 1] - 0.54, head[:, 1] - hips[:, 1] - 0.28, p[:, [8, 16], 1].min(1) - 0.22]
    )
    gain = protect(margin, fps) * ramp(0, 0.17, margin)
    gain = np.minimum(gain, smooth(minimum_filter1d(gain, size=3), 1.25 * dt))
    if gain.max() < 1e-4:
        return world.copy()
    v = np.gradient(smooth(p[:, 23], 2.65 * dt), axis=0) * fps * XZ
    speed = norm(v)
    ahead = unit(np.cross(p[:, 3] - p[:, 7], UP))
    direction = unit(v + 0.08 * ahead)
    cosine = dot(direction, ahead)
    facing = unit(smooth(ahead, 1.95 * dt))
    # Gate on a sustained, upright run. Do not straighten defensive shuffles.
    run = ramp(1.95, 4.0, speed) * ramp(-0.26, 0.68, smooth(cosine, 3 * dt))
    sustained = ramp(3.75, 5.50, smooth(speed, 4 * dt)) * ramp(-0.92, -0.13, smooth(cosine, 6 * dt))
    run = np.maximum(run, sustained)
    run *= ramp(0.55, 0.80, hips[:, 1]) * ramp(0.21, 0.41, head[:, 1] - hips[:, 1])
    run *= ramp(0.0, 0.3, margin)
    run = smooth(run, 1.7 * dt)
    # Average headings on the circle. Filtering signed corrections across
    # the -pi/+pi boundary can send a runner through a spurious full turn.
    travel = unit(smooth(mix(facing, direction, run * 0.93), 1.60 * dt))
    # Use the capture in proportion to drift at the lowest foot and loss of observations.
    low = np.argmin(p[:, [0, 4], 1], axis=1)
    drift = norm(np.gradient(p[:, [0, 4]], axis=0) * XZ)[np.arange(n), low] * fps
    bad = smooth(ramp(0.35, 2.4, drift), 3 * dt)
    prior = run * (0.20 + 0.59 * bad + 0.09 * (1 - obs[2][:, 9:13].mean(1)))
    prior = np.maximum(prior, 0.85 * run * sustained)
    prior = smooth(prior, 1.35 * dt)
    if prior.max() > 0.04:
        mocap = match(ref, p, travel, speed, fps, obs)
    else:
        prior[:] = 0
        mocap = np.zeros((n, 13, 3))
    base = world[:, :24, :3, :3]
    ori = polar(base)
    rot = polar(smooth(ori, 1.24 * dt))
    rot[:, 8:20] = polar(smooth(ori[:, 8:20], 1.43 * dt))
    delta = rot @ ori.swapaxes(2, 3)
    torso = unit(p[:, [10, 18]].mean(1) - hips)
    yaw = np.arctan2(dot(UP, np.cross(facing, travel)), dot(facing, travel))
    tilt = np.arcsin(np.clip(dot(torso, facing), -1, 1))
    accel = np.gradient(speed) * fps
    target = 0.026 + 0.030 * speed + 0.008 * np.clip(accel, -3, 3)
    shift = np.clip(target - smooth(tilt, 1.55 * dt), -0.18, 0.27)
    pitch = shift * ramp(0.25, 1.54, speed) * np.maximum(ramp(-0.05, 0.78, cosine), run) * (0.46 + 0.40 * run)
    pitch = smooth(pitch, 1.45 * dt)
    axis = unit(np.cross(UP, travel))
    align = ramp(1.46, 2.96, abs(yaw))

    def turning(fraction):
        return yaw * (fraction + (1 - fraction) * align)

    for j, fraction in [
        (23, 1),
        (22, 0.94),
        (21, 0.85),
        (20, 0.76),
        (11, 0.76),
        (19, 0.76),
        (15, 0.62),
        (14, 0.43),
        (12, 0.43),
        (13, 0.43),
    ]:
        turn = spin(UP * turning(fraction)[:, None]) @ spin(
            np.cross(UP, facing) * (pitch * min(1.0, fraction * 1.25))[:, None]
        )
        delta[:, j] = turn @ delta[:, j]

    q = p.copy()
    q[:, 23] = stabilize(p[:, 23], 0, 1.6 * dt**4)

    def link(j):
        parent = model.parent[j]
        q[:, j] = q[:, parent] + apply(delta[:, parent], p[:, j] - p[:, parent])

    for j in [3, 7, 22, 21, 20, 11, 19, 10, 18, 15, 14, 12, 13]:
        link(j)

    aims = []
    drops = []
    for s, (a, b, c, t) in enumerate([(3, 2, 1, 0), (7, 6, 5, 4)]):
        l1 = norm(p[:, b] - p[:, a])
        l2 = norm(p[:, c] - p[:, b])
        foot = base[:, c] @ model.inv[model.bones.index(c), :3, :3]
        scale = norm(foot[:, :, 0])
        clearance = p[:, c, 1] - height(foot, clouds[s])
        sole = spin(UP * turning(0.75)[:, None]) @ delta[:, c] @ foot
        # In a recovery swing the boot follows the shin. Level the sole at support.
        down = unit(mocap[:, 11 + s])
        angle = np.clip(np.arcsin(-np.clip(down[:, 1], -1, 1)), -0.19, 1.04)
        target = spin(axis * angle[:, None]) @ np.stack([axis, np.broadcast_to(UP, axis.shape), travel], 2)
        sole = toward(polar(sole), target, prior * 0.91)
        sole = polar(smooth(sole, 0.99 * dt)) * scale[:, None, None]
        delta[:, c] = polar(sole) @ polar(foot).swapaxes(1, 2)
        delta[:, t] = delta[:, c]
        floor = height(sole, clouds[s])
        # Blend observed displacement with the capture rather than inventing step times.
        vec = p[:, c] - p[:, a]
        runleg = mocap[:, 7 + s] * l1[:, None] + mocap[:, 9 + s] * l2[:, None]
        runleg += axis * ((1 - 2 * s) * 0.012 - dot(runleg, axis) * 0.8)[:, None]
        ankle = q[:, a] + mix(smooth(vec, 0.66 * dt), runleg, prior)
        lifted = np.maximum(0, ankle[:, 1] - floor)
        close = np.clip(clearance, 0, None)
        high = close + (lifted - close) * prior
        high *= 1 - 0.31 * ramp(0.125, 0, high) * run
        high = smooth(high, 0.64 * dt)
        high *= ramp(0.001, 0.043, high)
        ankle[:, 1] = floor + high
        tangent = apply(sole, np.array([0.0, -0.107, 0.054]))
        ground = ankle + tangent
        speed_sole = norm(np.diff(ground, axis=0) * XZ) * fps
        support = ramp(0.049, 0.003, np.maximum(high[:-1], high[1:]))
        strength = 94 * support**2 / (1 + (speed_sole / (1.85 + 0.36 * speed[1:])) ** 4)
        stable = stabilize(ground, strength, 0.33 * dt**4) - tangent
        off = (stable - ankle) * XZ
        ankle += off * np.minimum(1, 0.125 / np.maximum(norm(off), 0.001))[:, None]
        reach = np.sqrt(np.maximum(0.001, (l1 + l2 - 0.004) ** 2 - norm((ankle - q[:, a]) * XZ) ** 2))
        drops.append(q[:, a, 1] - ankle[:, 1] - reach)
        aims.append((a, b, c, t, l1, l2, ankle, floor, sole))
    toes = [end + apply(delta[:, c], p[:, t] - p[:, c]) for _, _, c, t, _, _, end, _, _ in aims]
    offsets = separate(toes, [end[:, 1] - floor for *_, end, floor, _ in aims], axis, dt)
    for aim, offset in zip(aims, offsets, strict=True):
        aim[6][:] += offset
    drop = np.max(drops, axis=0)
    dip = np.minimum(np.maximum(drop, 0), 0.052)
    dip = smooth(dip, 1.05 * dt)
    q[:, :, 1] -= dip[:, None]
    for a, b, c, t, l1, l2, end, floor, sole in aims:
        root = q[:, a]
        old = unit(p[:, c] - p[:, a])
        pole = p[:, b] - p[:, a]
        pole = unit(pole - old * dot(old, pole)[:, None])
        pole = apply(spin(UP * yaw[:, None]), smooth(pole, 1.4 * dt))
        pole = unit(pole + (0.27 + 1.6 * prior)[:, None] * travel)
        ray = end - root
        reach = l1 + l2 - 0.003
        dist = norm(ray)
        ray *= np.minimum(1, reach / np.maximum(dist, 1e-6))[:, None]
        # Smooth flexion in angle space near full extension, where IK is ill-conditioned.
        bend = np.arccos(np.clip((norm(ray) ** 2 - l1**2 - l2**2) / (2 * l1 * l2), -1, 1))
        bend = smooth(bend, 0.94 * dt)
        length = np.sqrt(l1**2 + l2**2 + 2 * l1 * l2 * np.cos(bend))
        ray = unit(ray) * length[:, None]
        ray[:, 1] = np.maximum(ray[:, 1], floor - root[:, 1])
        d = norm(ray)
        x = unit(ray)
        y = unit(pole - x * dot(pole, x)[:, None])
        along = (d * d + l1 * l1 - l2 * l2) / (2 * np.maximum(d, 1e-6))
        knee = root + x * along[:, None] + y * np.sqrt(np.maximum(0, l1 * l1 - along * along))[:, None]
        for j, k, goal in [(a, b, knee - root), (b, c, root + ray - knee)]:
            start = spin(UP * yaw[:, None]) @ delta[:, j]
            delta[:, j] = swing(apply(start, p[:, k] - p[:, j]), goal) @ start
            link(k)
        link(t)
    for s, (a, b, c) in enumerate([(10, 9, 8), (18, 17, 16)]):
        for j, k, z in [(a, b, 3 + s), (b, c, 5 + s)]:
            turn = spin(UP * turning(0.75)[:, None]) @ spin(np.cross(UP, facing) * pitch[:, None])
            start = turn @ delta[:, j]
            vec = unit(apply(start, p[:, k] - p[:, j]))
            goal = unit(mix(vec, mocap[:, z], prior * 0.80))
            if j == a:
                side = axis * (1 - 2 * s)
                goal = unit(goal + side * (prior * np.maximum(0.14 - dot(goal, side), 0))[:, None])
            goal = unit(smooth(goal, 0.8 * dt))
            delta[:, j] = swing(vec, goal) @ start
            link(k)
        delta[:, c] = delta[:, b]
    # Fade the entire chain together, then propagate exact lengths from the original rig.
    # When the original landmarks explain the image well, keep some of that
    # track's residual motion. A broad window avoids toggling at occlusions.
    cam, uv, good = obs

    def residual(joints):
        projected = (
            joints[:, [10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5]] @ cam[:, :, :3].swapaxes(1, 2) + cam[:, None, :, 3]
        )
        return norm(projected[:, :, :2] / projected[:, :, 2:] - uv[:, 1:13, :2])

    excess = np.maximum(0, residual(q) - residual(p))
    visible = good[:, 1:13]
    excess = smooth((np.minimum(excess, 18) * visible).sum(1), 2.3 * dt) / np.maximum(
        3, smooth(visible.sum(1).astype(float), 2.3 * dt)
    )
    gain *= 1 - 0.38 * ramp(0.75, 5, excess) * (1 - 0.9 * run)
    q[:, 23] = mix(p[:, 23], q[:, 23], gain)
    delta = toward(np.broadcast_to(I, delta.shape), delta, gain[:, None])
    # Suppress isolated axial flips at the transition into protected frames.
    full = delta @ ori
    for _ in range(2):
        step = (full[1:] * full[:-1]).sum((2, 3))
        noise = ramp(2.90, 2.53, np.minimum(np.r_[step[:1], step], np.r_[step, step[-1:]]))
        full = toward(full, polar(smooth(full, 0.82 * dt)), noise * gain[:, None])
    delta = full @ ori.swapaxes(2, 3)
    for j in model.bones[1:]:
        link(j)
    for s, c in enumerate([1, 5]):
        foot = delta[:, c] @ base[:, c] @ model.inv[model.bones.index(c), :3, :3]
        raise_by = height(foot, clouds[s]) - q[:, c, 1]
        q[:, :, 1] += np.maximum(0, raise_by)[:, None]
    out = world.copy()
    out[:, :24, :3, :3] = delta @ base
    out[:, :24, :3, 3] = q[:, :24]
    out[gain == 0] = world[gain == 0]
    return out


def safe_track(original, candidate, ball, obs, fps):
    """Reject the entire fragment on a new discontinuity. Never switch poses frame by frame."""
    if len(original) < 6:
        return original
    before = original[:, :, :3, 3]
    after = candidate[:, :, :3, 3]

    def turns(track):
        axes = track[:, :24, :3, :3]
        r = axes / np.linalg.norm(axes, axis=2, keepdims=True)
        return np.arccos(np.clip(((r[:-1] * r[1:]).sum((2, 3)) - 1) * 0.5, -1, 1))

    old, new = turns(original), turns(candidate)
    if np.any((new > np.deg2rad(63) * 25 / fps) & (new > old + 0.50)):
        return original

    def gap(points):
        return norm(points[:, [0, 1, 4, 5]] - ball[:, None]).min(1)

    if np.any((gap(before) > 0.32) & (gap(after) < 0.27)):
        return original
    # Check sustained divergence on reliable image joints, not single outliers.
    proj, uv, good = obs

    def pixel_error(p):
        joints = p[:, [10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5]]
        xy = joints @ proj[:, :, :3].swapaxes(1, 2) + proj[:, :, 3][:, None]
        delta = xy[:, :, :2] / xy[:, :, 2:] - uv[:, 1:13, :2]
        scale = norm((proj[:, 1, :3] - xy[:, 6, 1, None] / xy[:, 6, 2, None] * proj[:, 2, :3]) / xy[:, 6, 2, None])
        return (norm(delta) / np.maximum(scale[:, None], 10))[good[:, 1:13]]

    a = pixel_error(before)
    if len(a) > 12 and np.median(pixel_error(after)) > max(0.105, np.median(a) + 0.045):
        return original
    return candidate


def read(path):
    return json.loads(path.read_bytes())


def recover(uv, good, proj, centers, source):
    with np.load(source) as det:
        ix = det['idx']
        obs = det['uv'][:, [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    cam = proj[ix]
    h = apply(cam[:, :, :3], centers[ix]) + cam[:, :, 3]
    center = h[:, :2] / h[:, 2:]
    scale = norm((cam[:, 1, :3] - center[:, 1, None] * cam[:, 2, :3]) / h[:, 2:])
    ok = (norm(obs[:, 7:9, :2].mean(1) - center) < 0.29 * scale) & (obs[:, 7:9, 2].min(1) > 0.55)
    keep = (obs[:, :, 2] > 0.54) & ok[:, None] & ~good[ix, :13]
    good[ix, :13] |= keep
    uv[ix, :13] = np.where(keep[:, :, None], obs, uv[ix, :13])
    return int(keep[:, 9:13].sum())


def solve(local, output, surface, keys, observations=None):
    src = local / 'shadow57'
    model = Model(src / 'short.glb')
    ref = cycle(local / 'mocap/graph')
    clouds = soles(surface, model)
    output.mkdir(parents=True, exist_ok=True)
    for k in keys or read(src / 'index.json'):
        meta = np.array(read(src / f'meta/{k}.json'))
        data = json.loads((src / f'data/{k}.js').read_bytes()[15:-2])
        ball = np.array([f.get('b') or [100, 100, 100] for f in data['frames']])[meta[:, 0]][:, [0, 2, 1]]
        w = np.load(src / f'palm/{k}.npy')
        out = w.copy()
        idx = np.load(local / f'restore/candidate/{k}.npz')['idx']
        with np.load(local / f'worldfit/observed/{k}.npz') as det:
            if not np.array_equal(det['ids'][:, :2], meta[idx, :2]):
                raise ValueError(k)
            uv = np.zeros((len(w), 17, 3))
            good = np.zeros((len(w), 17), bool)
            uv[idx] = det['uv']
            good[idx] = det['valid'] & ~det['rejected'][:, None]
            proj = det['P'][meta[:, 0]]
        recovered = 0
        if observations is not None:
            recovered = recover(uv, good, proj, w[:, 23, :3, 3], observations / f'{k}.npz')
        for ids in segments(meta, w):
            obs = (proj[ids], uv[ids], good[ids])
            candidate = refine(w[ids], data['fps'], ball[ids], obs, model, clouds, ref)
            out[ids] = safe_track(w[ids], candidate, ball[ids], obs, data['fps'])
        if not np.isfinite(out).all():
            raise ValueError(k)
        out[:, :, :3].astype('<f4').tofile(output / f'{k}.bin')
        print(k, len(out), recovered, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'output', 'surface']:
        parser.add_argument(name, type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--observations', type=Path)
    args = parser.parse_args()
    solve(args.local, args.output, args.surface, args.keys, args.observations)

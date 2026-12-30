"""Fit one continuous linked track to image joints and fixed shoe contacts.

The inputs are the previous viewer transforms (metres, Y up), not fresh IK
guesses. Only the local pose changes; the footage, clock and ball stay frozen.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from kit_motion import dot, norm, polar, protect, ramp, read, recover, segments, stabilize, swing, unit
from kit_plant import plant
from kit_pose_solver import (
    ENDS,
    EYE,
    NODES,
    D,
    band_solve,
    difference,
    jacobian,
    product,
    projection,
    retract,
    rhs,
    rig,
)
from native_rig import Model


def surface_basis(mesh, *, height=0.057):
    # The same skinned vertices used in the published viewer, including the
    # lower shin weights at the heel. One row per material point on the shoe.
    data = np.fromfile(mesh, '<f4').reshape(-1, 29)
    pair = []
    for sign in (1, -1):
        a = data[(data[:, 1] < height) & (sign * data[:, 0] > 0)]
        vs = np.column_stack([a[:, :3], np.ones(len(a))])
        result = np.zeros((24, len(a), 4))
        for i, j in enumerate(a[:, 9:13].astype(int).T):
            result[j, np.arange(len(a))] += a[:, 13 + i, None] * vs
        take = np.nonzero(np.any(result, axis=(1, 2)))[0]
        pair.append((take, result[take].transpose(0, 2, 1).reshape(len(take) * 4, -1)))
    return pair


def shoe(mats, basis):
    ix, z = basis
    return mats[:, ix].transpose(0, 2, 1, 3).reshape(len(mats), 3, -1) @ z


def support(w, model, pair, fps):
    skin = w[:, model.bones] @ model.inv
    floor = []
    slides = []
    gains = []
    for basis in pair:
        x = shoe(skin, basis)
        low = x[:, 1].min(1)
        floor.append(low)
        # Compare the same physical patch in the two instants. The pivot
        # can move from heel to toe, so never lock the ankle in world space.
        joint = np.maximum(x[:-1, 1], x[1:, 1])
        a = np.arange(len(joint))
        idx = joint.argmin(1)
        delta = x[a + 1, :, idx] - x[a, :, idx]
        delta[:, 1] = 0
        speed = norm(delta) * fps
        confidence = ramp(0.034, 0.009, joint[a, idx])
        # Suppress the rolling contact velocity but allow fast swing,
        # initial touch and a shoe passing just above the turf.
        weight = confidence**2 / (1 + (speed / 1.86) ** 8)
        # A long sliding step must not turn into a locked foot half a metre
        # from its observation. Unload the anchor near the ends of that stride.
        motion = np.vstack([np.zeros((1, 3)), np.cumsum(delta, axis=0)])
        for _ in range(2):
            drift = norm(stabilize(motion, weight * 190, 0.15) - motion)
            weight /= 1 + (np.maximum(drift[:-1], drift[1:]) / 0.116) ** 5
        gains.append(weight)
        slides.append(delta)
    return np.stack(floor, 1), np.stack(slides, 1), np.stack(gains, 1)


def objective(
    q, prior, obs, contacts, gain, fps, *, refine=False, targets=None, foot_prior=None, running=False, preserve=False
):
    cam, uv, good = obs
    jac = jacobian(q)
    # Pinned frames are boundary conditions, not later per-frame overrides.
    jac *= gain[:, None, None, None]
    dt = fps / 25
    reg = np.array([1.3, 1.3, 1.1, 1.1, 0.94, 0.94, 1.6, 1.6, 1.25, 1.25, 1.4, 1.4])
    if refine:
        reg *= 1.5
    if preserve:
        reg[:8] *= 43.0
    j = jac * reg[None, :, None, None]
    diag = product(j, jac)
    b = -rhs(j, q - prior)
    one = np.zeros_like(diag[1:])
    two = np.zeros_like(diag[2:])
    diag[:, np.arange(D), np.arange(D)] += np.array([0.32, 0.42, 0.32, 0.11, 0.08, 0.11] + [0.29] * 16)
    # IRLS. Normalise pixels by local image scale, downweight bad landmarks.
    xy, A = projection(q, cam)
    scale = np.maximum(norm(A[:, :, 1, :]), 15)
    residual = (xy - uv) / scale[:, :, None]
    robust = good * 10.0 / np.sqrt(1 + (norm(residual) / 0.060) ** 2)
    if refine:
        robust *= 2.38 if foot_prior is None else 4.5
    if running:
        robust *= 1.87
    if preserve:
        robust *= np.array([3.65] * 6 + [3.25] * 2 + [1.9] * 2 + [1.2] * 2)
    im = (A / scale[:, :, None, None]) @ jac
    weighted = im * robust[:, :, None, None]
    diag += product(weighted, im)
    b -= rhs(weighted, residual)
    # Smooth joint motion, with the highest penalty on knee acceleration.
    delta = q - prior
    acc = np.array([54.0, 54.0, 24.0, 24.0, 29.0, 29.0, 88.0, 88.0, 28.0, 28.0, 2.8, 2.8])
    # Keep corrections local even for low confidence, occluded legs.
    radius = np.array([0.073, 0.073, 0.098, 0.098, 0.119, 0.119, 0.075, 0.075, 0.106, 0.106, 0.120, 0.120])
    if refine:
        acc *= np.array([2.65] * 6 + [2.5] * 2 + [3.6] * 2 + [1.9] * 2)
        radius *= 0.69
    if foot_prior is not None:
        acc[:8] *= 1.94
        acc[8:10] *= 1.82
        acc[10:] *= 1.12
    if running:
        acc[:2] *= 1.6
        acc[2:6] *= 1.78
        acc[6:8] *= 1.7
        acc[8:10] *= 1.85
        radius[10:] *= 0.72
    if targets is not None:
        active = targets[1][:, :, 1].max(1) > 0
        acc[8:] *= [3.8, 3.8, 21.0, 21.0]
        penalty_mask = np.where(active, 0.07, 1.0)
    length = norm(delta)
    cap = np.maximum(0.0, 1 - radius / np.maximum(length, 1.0e-7))
    penalty = (cap * np.array([95] * 8 + [210] * 2 + [510] * 2))[:, :, None, None]
    if targets is not None:
        penalty *= penalty_mask[:, None, None, None]
    diag += product(jac * penalty, jac)
    b -= rhs(jac * penalty, delta * cap[:, :, None])
    motion = q
    if preserve:
        acc *= np.array([5.9] * 8 + [4.1] * 2 + [1.28] * 2)
        motion = q - prior * np.array([0.62] * 8 + [0.265] * 2 + [0.09] * 2)[None, :, None]
    difference(diag, one, two, b, jac, np.diff(motion, 2, axis=0), acc[None, :, None] * dt**4, 2)
    difference(
        diag,
        one,
        two,
        b,
        jac,
        np.diff(delta, axis=0),
        np.array([4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 6.0, 6.0, 3.0, 3.0, 2.0, 2.0])[None, :, None] * dt**2,
        1,
    )
    # Avoid oscillation along the poorly observed depth axis.
    rods = jac[:, ENDS] - jac[:, ENDS - 2]
    vectors = delta[:, ENDS] - delta[:, ENDS - 2]
    difference(
        diag,
        one,
        two,
        b,
        rods,
        np.diff(vectors, axis=0),
        np.array([8.0, 8.0, 7.0, 7.0, 6.0, 6.0, 4.0, 4.0])[None, :, None] * dt**2,
        1,
    )
    # Penalise angular speed of the segment, not the speed of the player.
    # This avoids a sudden shin whip when the sole comes off an anchor.
    bones = q[:, ENDS] - q[:, ENDS - 2]
    speed = np.diff(bones, axis=0)
    relative = norm(speed) / norm(bones[:-1])
    excess = ramp(0.21, 0.49, relative * dt)
    difference(diag, one, two, b, rods, speed, excess[:, :, None] * 12.0, 1)
    difference(
        diag,
        one,
        two,
        b,
        rods,
        np.diff(vectors, 2, axis=0),
        np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 9.0, 9.0])[None, :, None] * dt**4 * (1.25 if refine else 1.0),
        2,
    )
    floor, slides, strength, _ = contacts
    foot = jac[:, 10:]
    slip = slides + np.diff(delta[:, 10:], axis=0)
    difference(diag, one, two, b, foot, slip, 3650.0 * strength[:, :, None] * np.array([1, 0, 1]), 1)
    if preserve:
        # Spread excess speed over the airborne part of the transfer rather
        # than concentrating the whole correction on the release frame.
        total = norm(slip) * fps
        original = norm(slides) * fps
        ceiling = np.maximum(np.minimum(2.02, original * 1.015), original * 0.706)
        above = np.maximum(0.0, 1 - ceiling / np.maximum(total, 1.0e-7))
        ground = np.maximum(floor[:-1], floor[1:])
        penalty = 1560.0 * ramp(0.05, 0.018, ground) * ramp(-0.55, 0.03, total - ceiling)
        difference(
            diag, one, two, b, foot, slip * above[:, :, None], penalty[:, :, None] * np.array([1.0, 0.0, 1.0]), 1
        )
    if refine:
        # Keep a locked interval from releasing all residual displacement
        # as one horizontal jump at the very next sample.
        speed = norm(slip)
        limit = np.maximum(0.95 * norm(slides), 0.015)
        excess = np.maximum(0.0, 1 - limit / np.maximum(speed, 1e-8))
        release = 125.0 * ramp(0.045, 0.012, np.maximum(floor[:-1], floor[1:])) * ramp(0.9, 2.1, norm(slides) * fps)
        difference(
            diag,
            one,
            two,
            b,
            foot,
            slip * excess[:, :, None],
            release[:, :, None] * (excess > 0)[:, :, None] * np.array([1.0, 0.0, 1.0]),
            1,
        )
    # Clearance between opposite forefeet. The shoe orientations are fixed,
    # hence the Jacobian of the toe separation is the ankle difference.
    toes = contacts[3] + delta[:, 10] - delta[:, 11]
    gap = norm(toes)
    axis = unit(toes)
    row = (axis[:, None] @ (foot[:, 0] - foot[:, 1]))[:, 0]
    w = 180 * ramp(0.156, 0.119, gap)
    if refine:
        w += (3200 if running else 1200) * ramp(0.139, 0.116, gap)
    diag += w[:, None, None] * row[:, :, None] * row[:, None, :]
    b -= row * (w * (gap - 0.149))[:, None]
    # No reduction in apparent slip by lifting stance feet.
    z = floor + delta[:, 10:, 1]
    near = ramp(0.058, 0.016, floor)
    target = np.maximum(0.0008, floor * (1 - near * 0.32))
    weight = 4.0 + near * 380 + 1600 * (z < -0.0002)
    if refine:
        weight += 5500 * ramp(0.002, -0.003, z) + near * 265
        target = np.maximum(0.0012, target)
    if targets is not None or foot_prior is not None:
        goals, load = targets if foot_prior is None else foot_prior
        cost = foot * load[..., None]
        diag += product(cost, foot)
        b -= rhs(cost, q[:, 10:] - goals)
        if foot_prior is None:
            weight /= 1 + load[:, :, 1] / 140
    jy = foot[:, :, 1]
    diag += product(jy * weight[:, :, None], jy)
    b -= rhs(jy, weight * (z - target))
    # Keep the original knee plane near full extension, and retain a little
    # flexion so the pole cannot switch sides at a straight-leg singularity.
    for a in (6, 7):
        line = unit(prior[:, a + 4] - prior[:, a])
        shape = prior[:, a + 2] - 0.5 * (prior[:, a] + prior[:, a + 4])
        pole = unit(shape - line * dot(shape, line)[:, None])
        j = jac[:, a + 2] - 0.5 * (jac[:, a] + jac[:, a + 4])
        bend = q[:, a + 2] - 0.5 * (q[:, a] + q[:, a + 4])
        distance = dot(pole, bend)
        loss = np.minimum(distance - np.minimum(0.049, 0.99 * dot(pole, shape)), 0.0)
        j = (pole[:, None] @ j)[:, 0]
        w = (680.0 if running else 155.0) * (loss < 0)
        diag += w[:, None, None] * j[:, :, None] * j[:, None, :]
        b -= j * (w * loss)[:, None]
    step = band_solve(diag, one, two, b)
    return step * gain[:, None]


def repair_low_knees(w, ball, fps):
    """Reject an isolated branch switch during ground recovery. Keep hands, torso and toe roll."""
    out = w.copy()
    p = w[:, :, :, 3]
    free = norm(p[:, [1, 5, 0, 4]] - ball[:, None]).min(1) > 0.64
    low = p[:, [3, 7], 1].mean(1) < 0.61
    for a, b, c, t in [(3, 2, 1, 0), (7, 6, 5, 4)]:
        v = np.diff(p[:, b], axis=0)
        jump = norm(np.diff(v, axis=0)) * fps**2
        ok = free[1:-1] & free[:-2] & free[2:] & low[1:-1] & (jump > 108) & (dot(unit(v[1:]), unit(v[:-1])) < -0.58)
        for i in np.flatnonzero(ok) + 1:
            if max(norm(p[i + 1, b] - p[i - 1, b]), norm(p[i + 1, c] - p[i - 1, c])) > 0.21:
                continue
            start = p[i, a]
            joint = 0.5 * (p[i - 1, b] + p[i + 1, b])
            end = 0.5 * (p[i - 1, c] + p[i + 1, c])
            end[1] = p[i, c, 1]
            l1, l2 = norm(p[i, a] - p[i, b]), norm(p[i, b] - p[i, c])
            length = norm(end - start)
            if length >= l1 + l2 - 0.001 or length <= abs(l1 - l2) + 0.001:
                continue
            d = unit(end - start)
            x = (length**2 + l1**2 - l2**2) / (2 * length)
            pole = unit(joint - start - dot(joint - start, d) * d)
            target = start + x * d + np.sqrt(max(l1**2 - x**2, 0)) * pole
            if target[1] < 0.075 or norm(pole) < 0.99:
                continue
            for j, k, goal in [(a, b, target - start), (b, c, end - target)]:
                source = w[i, j, :, :3]
                local = np.linalg.solve(source, p[i, k] - p[i, j])
                direction = polar(w[i - 1, j, :, :3] + w[i + 1, j, :, :3]) * norm(source.T)
                out[i, j, :, :3] = swing(direction @ local, goal) @ direction
            out[i, b, :, 3] = target
            out[i, c, :, 3] = end
            out[i, t, :, 3] = p[i, t] + end - p[i, c]
    return out


def balance(w, cam, uv, good, contact, ball, fps):
    p = w[:, :, :, 3]
    hip = p[:, [3, 7]].mean(1)
    margin = np.minimum.reduce(
        [
            norm(p[:, [1, 5, 0, 4]] - ball[:, None]).min(1) - 0.48,
            hip[:, 1] - 0.54,
            p[:, 14, 1] - hip[:, 1] - 0.28,
            p[:, [8, 16], 1].min(1) - 0.22,
        ]
    )
    gain = protect(margin, fps)
    if len(w) < 5 or not np.any(gain):
        return w.copy()
    base = p[:, NODES]
    q = base.copy()
    rotation = np.tile(EYE, (len(w), 1, 1))
    for damping in [0.58, 0.71, 0.67, 0.63, 0.54, 0.48, 0.39]:
        step = objective(q, base, (cam, uv, good), contact, gain, fps)
        step *= damping / np.maximum(1, np.max(abs(step[:, 6:]), 1) / 0.059)[:, None]
        q, turn = retract(q, step)
        rotation = turn @ rotation
    result = rig(w, base, q, rotation)
    result[gain == 0] = w[gain == 0]
    return result


@lru_cache(maxsize=1)
def assets(local, mesh):
    return Model(local / 'shadow57/short.glb'), surface_basis(mesh), np.fromfile(mesh, '<f4').reshape(-1, 29)


def fit(key, local, baseline, out, mesh):
    model, pair, vertices = assets(local, mesh)
    if out.resolve() == (baseline / 'poses').resolve():
        raise ValueError('Keep the baseline and fitted poses in separate directories')
    src = local / 'shadow57'
    meta = np.array(read(src / f'meta/{key}.json'))
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    w = np.fromfile(baseline / f'poses/{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
    frames = meta[:, 0]
    ball = np.array([r.get('b') or [100, 100, 100] for r in data['frames']])[frames][:, [0, 2, 1]]
    idx = np.load(local / f'restore/candidate/{key}.npz')['idx']
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        if not np.array_equal(det['ids'][:, :2], meta[idx, :2]):
            raise ValueError('Observation order mismatch')
        camera = det['P'][frames]
        uv = np.zeros((len(w), 17, 3))
        good = np.zeros((len(w), 17), bool)
        uv[idx] = det['uv']
        good[idx] = det['valid'] & ~det['rejected'][:, None]
    recover(uv, good, camera, w[:, 23, :, 3], baseline / f'observations/{key}.npz')
    # Hold these landmark measurements out of this pass, including the kick test.
    good[frames % 5 == 0] = False
    res = w.copy()
    for ids in segments(meta, w):
        if len(ids) < 5:
            continue
        tracks = repair_low_knees(w[ids], ball[ids], data['fps'])
        contacts = (*support(tracks, model, pair, data['fps']), tracks[:, 0, :, 3] - tracks[:, 4, :, 3])
        obs = camera[ids], uv[ids, 1:13, :2], good[ids, 1:13]
        track = balance(tracks, *obs, contacts, ball[ids], data['fps'])
        # Use the same precision as a saved intermediate pose for the contact pass.
        res[ids] = plant(track.astype('<f4').astype(float), *obs, ball[ids], data['fps'], model, vertices)
    if not np.isfinite(res).all():
        raise ValueError(key)
    res.astype('<f4').tofile(out / f'{key}.bin')
    return key, len(w)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'out', 'mesh']:
        parser.add_argument(name, type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    func = partial(fit, local=args.local, baseline=args.baseline, out=args.out, mesh=args.mesh)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(func, keys):
            print(*record, flush=True)

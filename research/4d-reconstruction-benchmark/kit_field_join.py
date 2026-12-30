"""Join fitted action windows to falls and strikes on a fixed-length rig."""

import numpy as np
from kit_axis import clear_ground, limit, reposition
from kit_balance import shoe
from kit_dive import falls
from kit_glide import choose, finish, solve
from kit_impact import boot_clearance
from kit_motion import UP, XZ, apply, dot, mix, norm, polar, ramp, smooth, spin, swing, unit
from kit_relay import distances, swivel
from kit_stride import logs, patch_data, untwist
from scipy.ndimage import distance_transform_edt, maximum_filter1d


def feather(mask, frames):
    if mask.all():
        return np.ones(len(mask))
    return ramp(0, max(2, frames), distance_transform_edt(mask))


def combine(old, new, weight, model):
    """Interpolate rotations and bind directions. Never scale the limbs."""
    use = np.flatnonzero((weight > 1.0e-7) & (weight < 1 - 1.0e-7))
    out = new.copy()
    out[weight <= 1.0e-7] = old[weight <= 1.0e-7]
    if not len(use):
        return out
    a, b = old[use], new[use]
    f = weight[use]
    orig = polar(a[:, :24, :, :3])
    final = polar(b[:, :24, :, :3])
    delta = final @ orig.swapaxes(2, 3)
    change = logs(delta)
    # Choose the continuous branch for a near-180 degree depth ambiguity.
    for i in range(1, len(use)):
        if use[i] - use[i - 1] != 1:
            continue
        flip = (dot(change[i], change[i - 1]) < 0) & (norm(change[i]) > 2.65) & (norm(change[i - 1]) > 2.65)
        change[i, flip] -= 2 * np.pi * unit(change[i, flip])
    rot = spin(change * f[:, None, None])
    out[use, :24, :, :3] = rot @ a[:, :24, :, :3]
    p = a[:, :, :, 3]
    q = b[:, :, :, 3]
    result = out[:, :, :, 3]
    result[use, 23] = mix(p[:, 23], q[:, 23], f)
    for j in model.bones[1:]:
        par = model.parent[j]
        va = p[:, j] - p[:, par]
        vb = apply(delta[:, par].swapaxes(-1, -2), q[:, j] - q[:, par])
        bone = unit(mix(va, vb, f)) * norm(va)[:, None]
        result[use, j] = result[use, par] + apply(rot[:, par], bone)
    return out


def soles(w, model, pair):
    skin = w[:, model.bones] @ model.inv
    return [shoe(skin, ps) for ps in pair]


def separate(w, guard):
    p = w[:, :, :, 3]
    vec = p[:, 0] - p[:, 4]
    delta = (0.127 - norm(vec)).clip(0)
    if np.max(delta) == 0:
        return
    d = unit(vec * XZ) * (delta * guard)[:, None]
    for j, s in [(1, 0.56), (5, -0.56)]:
        reposition(w, j, d * s)


def lift(w, model, pair, active, contacts, fps):
    floor = soles(w, model, pair)
    h = np.stack([f[:, 1].min(1) for f in floor], 1)
    vel = np.stack([norm(patch_data(f)[2]) * fps for f in floor], 1)
    speed = np.maximum(np.vstack((vel, vel[-1])), np.vstack((vel[0], vel)))
    # An idle foot opposite a sliding leg suggests a real support. Keep the low
    # speed heel down as the other foot swings past.
    stance = ramp(1.38, 0.46, speed) * ramp(0.045, 0.015, h)
    stance = np.maximum(stance, 0.5 * contacts)
    support = maximum_filter1d(stance, 3, axis=0)
    fast = ramp(1.46, 3.55, speed)
    share = ramp(-0.7, 1.3, speed - speed[:, ::-1])
    transfer = fast * (0.24 + 0.76 * np.maximum(share, support[:, ::-1])) * (1 - 0.79 * support)
    target = smooth(transfer, 0.04 * fps) * 0.052
    height = (target - h).clip(0)
    for side, j in enumerate((1, 5)):
        delta = (0.45 * height[:, side] + 0.55 * smooth(height[:, side], 0.039 * fps)) * active
        reposition(w, j, UP * delta[:, None])


def planted(old, model, pair, fps):
    vertex, high, step = [np.stack(a, 1) for a in zip(*(patch_data(x) for x in soles(old, model, pair)), strict=True)]
    return vertex, ramp(0.033, 0.019, high) * ramp(1.75, 0.78, norm(step) * fps)


def recover_floor(w, model, pair, active):
    for side, f in enumerate(soles(w, model, pair)):
        depth = f[:, 1].min(1)
        shift = np.maximum(0.001 - depth, 0)
        if shift.max() > 0.0002:
            reposition(w, side * 4 + 1, UP * (shift * (active > 0))[:, None])


def change_weight(old, proposal, fps):
    def heading(w, j):
        return unit((w[:, j, :, 3] - w[:, j + 4 if j == 3 else j + 8, :, 3]) * XZ)

    diff = np.minimum.reduce([dot(heading(old, j), heading(proposal, j)) for j in (3, 10)])
    head = dot(unit(old[:, 14, :, 2]), unit(proposal[:, 14, :, 2]))
    change = np.maximum(ramp(0.94, 0.24, diff), 0.85 * ramp(0.68, 0.05, head))
    weight = smooth(maximum_filter1d(change, 1 + 2 * round(0.34 * fps)), 0.17 * fps)
    return 0.07 + 0.93 * weight


def ease(w, fps, gain):
    p = w[:, :, :, 3]
    alpha = ramp(0.0, 0.28, gain)
    for j in [3, 7, 2, 6]:
        v = p[:, j - 1] - p[:, j]
        desired = unit(mix(v, smooth(v, 0.046 * fps), alpha)) * norm(v)[:, None]
        w[:, j, :, :3] = swing(v, desired) @ w[:, j, :, :3]
        p[:, j - j % 4 : j] += (desired - v)[:, None]
    return w


def follow_arms(w, guard, fps, width=0.055):
    p = w[:, :, :, 3]
    for j in (10, 18, 9, 17):
        anchor = p[:, j]
        end = p[:, j - 1]
        free = guard * ramp(0.22, 0.48, p[:, 8 if j < 12 else 16, 1])
        v = end - anchor
        aim = mix(end, smooth(end, width * fps), free) - anchor
        rot = swing(v, aim)
        w[:, j, :, :3] = rot @ w[:, j, :, :3]
        p[:, 8 if j < 12 else 16 : j] += (apply(rot, v) - v)[:, None]


def avoid_ball(w, old, model, mesh, ball, pinned, fps):
    # For small errors use a bounded, coherent translation of the stance,
    # retaining the heading and articulation gained from the visual fit.
    nearby = np.argwhere((distances(w, ball) < 0.39) & ~pinned[:, None])
    if not len(nearby):
        return
    free = feather(~pinned, 0.12 * fps)
    for _ in range(2):
        shift = np.zeros((len(w), 3))
        for t, side in nearby:
            j = 1 + side * 4
            gap = boot_clearance(w[t], model, mesh, j, ball[t])
            if not -0.012 < gap < 0.017 or boot_clearance(old[t], model, mesh, j, ball[t]) < 0.02:
                continue
            grad = np.array([boot_clearance(w[t], model, mesh, j, ball[t] - v * 0.0001) - gap for v in np.eye(3)]) * XZ
            shift[t] += unit(grad) * min(0.02, 1.3 * (0.021 - gap))
        if not shift.any():
            break
        shift = smooth(shift, 0.045 * fps) * 2.65
        shift = shift / np.maximum(1, norm(shift) / 0.022)[:, None]
        w[:, :24, :, 3] += (free[:, None] * shift)[:, None]


def compose(old, proposal, m, valid, ball, fps, model, pair, mesh, contact, cam, fit):
    """Choose one temporal solution per continuous segment, without validation labels."""
    if len(old) < 8 or not valid.any():
        return old.copy()
    args = (old, proposal, m, valid, ball, fps, model, pair, mesh, contact, cam, fit)
    soft, firm = [candidate(*args, locked).astype('<f4').astype(float) for locked in (False, True)]
    return choose(old, soft, firm, model, pair, fps)


def candidate(old, proposal, m, valid, ball, fps, model, pair, mesh, contact, cam, fit, locked, extra=None, retry=2):
    if len(old) < 8 or not valid.any():
        return old.copy()
    dist = distances(old, ball)
    pinned = ~valid | (falls(m, old, fps) > 0)
    for t, side in np.argwhere(dist < 0.39):
        if boot_clearance(old[t], model, mesh, 1 + side * 4, ball[t]) < 0.015:
            pinned[t] = True
    proposed_gap = distances(proposal, ball)
    for t, side in np.argwhere(proposed_gap < 0.37):
        if boot_clearance(proposal[t], model, mesh, 1 + side * 4, ball[t]) < -0.002:
            pinned[t] = True
    if extra is not None:
        pinned |= extra
    gain = feather(~pinned, 0.46 * fps) * change_weight(old, proposal, fps)
    w = combine(old, proposal, gain, model)
    active = feather(~pinned, 0.16 * fps) * ramp(0.23, 0.41, distances(w, ball).min(1))
    conf = np.maximum(contact[:, 3:5], contact[:, 5:7])
    untwist(w)
    w[pinned] = old[pinned]
    limit(w, model, fps, dist, pinned=pinned)
    ease(w, fps, gain)
    lift(w, model, pair, active, conf, fps)
    recover_floor(w, model, pair, gain)
    guard = feather(~pinned, 0.2 * fps)
    distance = np.minimum(dist, distances(w, ball))
    w = solve(
        w,
        model,
        pair,
        cam,
        fit[:, :, :2],
        fit[:, :, 2] > 0.5,
        fps,
        distance,
        guard,
        precise=True,
        stance=planted(old, model, pair, fps) if locked else None,
    )
    swivel(w, guard, fps)
    follow_arms(w, guard, fps, 0.055 if locked else 0.042)
    w[pinned] = old[pinned]
    clear_ground(w, model, pair, ball, fps, distance, mesh, pinned=pinned)
    w = finish(w, w.copy(), m, model, pair, ball, fps, mesh, precise=True)
    w[pinned] = old[pinned]
    for _ in range(4):
        if not (norm(w[:, 0, :, 3] - w[:, 4, :, 3])[~pinned] < 0.115).any():
            break
        separate(w, (gain > 0).astype(float))
    clear_ground(w, model, pair, ball, fps, distance, mesh, pinned=pinned)
    w[pinned] = old[pinned]
    avoid_ball(w, old, model, mesh, ball, pinned, fps)
    bad = np.zeros(len(w), bool)
    for t, side in np.argwhere((distances(w, ball) < 0.39) & ~pinned[:, None]):
        gap = boot_clearance(w[t], model, mesh, 1 + side * 4, ball[t])
        if gap < 0.015 and boot_clearance(old[t], model, mesh, 1 + side * 4, ball[t]) >= 0.02:
            bad[t] = True
    bad |= (norm(w[:, 0, :, 3] - w[:, 4, :, 3]) < 0.1151) & (norm(old[:, 0, :, 3] - old[:, 4, :, 3]) >= 0.1151)
    if bad.any():
        if retry <= 0:
            return old.copy()
        return candidate(
            old, proposal, m, valid, ball, fps, model, pair, mesh, contact, cam, fit, locked, pinned | bad, retry - 1
        )
    return w

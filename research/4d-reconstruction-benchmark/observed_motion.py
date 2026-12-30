"""Preserve pre-stride tracks. Procedural motion is a per-leg fallback only.

All coordinates here use the replay export order (pitch X, pitch Y, up).
The input generator is the matching cached grounded-stride take, never a new track.
"""

import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def windows(missing, fps):
    """Use the source solver's interpolation between adjacent detector samples.

    Fade the generator strictly *inside* longer holes. A two-frame hole between
    observations on a stride-three detector is not evidence of an occlusion.
    """
    gate = np.zeros(len(missing))
    edge = max(2, round(0.16 * fps))
    for lo, hi in runs(missing):
        if hi - lo < max(3, round(0.12 * fps)):
            continue
        i = np.arange(lo, hi)
        x = np.minimum((i - lo + 1 if lo else edge) / edge, (hi - i if hi < len(missing) else edge) / edge)
        x = np.clip(x, 0, 1)
        gate[i] = x * x * (3 - 2 * x)
    return gate


def intervals(ids, actor, hips):
    """Never interpolate between slots or across a link, team or time discontinuity."""
    order = np.lexsort((ids[:, 0], actor, ids[:, 1]))
    a, b = order[:-1], order[1:]
    contiguous = (
        (ids[b, 0] == ids[a, 0] + 1)
        & (actor[a] == actor[b])
        & (ids[a, 1] == ids[b, 1])
        & (ids[a, 2] == ids[b, 2])
        & (norm(hips[b] - hips[a]) < 1)
    )
    return np.split(order, np.flatnonzero(~contiguous) + 1)


def mix_leg(p, gen, left, weight):
    """Blend feet as one unit. Intersect the two limb spheres for the knee."""
    i = np.flatnonzero(weight > 0)
    if not len(i):
        return
    s = left
    w = weight[i, None]
    hip = p[i, 7 + s]
    knee = p[i, 9 + s]
    ankle = p[i, 11 + s]
    change = gen[i, 11 + s] - ankle
    # Limit large depth discrepancies between procedural and measured stances.
    change *= np.minimum(1, 0.24 / np.maximum(norm(change), 1e-8))[:, None]
    target = ankle + w * change
    thigh = norm(knee - hip)
    shin = norm(ankle - knee)
    d = np.maximum(norm(target - hip), 1e-7)
    ray = (target - hip) / d[:, None]
    reach = np.clip(d, abs(thigh - shin) + 1.0e-6, thigh + shin - 1.0e-6)
    target = hip + reach[:, None] * ray
    along = (thigh**2 + reach**2 - shin**2) / (2 * reach)
    bend = np.sqrt(np.maximum(0, thigh**2 - along**2))
    pole = knee - hip + w * (gen[i, 9 + s] - knee)
    pole -= np.sum(pole * ray, axis=1)[:, None] * ray
    ok = (norm(pole) > 1e-6) & (thigh > 0.12) & (shin > 0.12)
    out = hip + along[:, None] * ray + bend[:, None] * pole / np.maximum(1e-8, norm(pole))[:, None]
    p[i[ok], 9 + s] = out[ok]
    for j in [13 + s, 15 + s]:
        v = p[i, j] - ankle
        aim = gen[i, j] - gen[i, 11 + s]
        p[i[ok], j] = (target + v + w * (aim - v))[ok]
    p[i[ok], 11 + s] = target[ok]


def restore(source, generated, ids, actor, valid, ball, fps, protected):
    """A single reliable knee, ankle, heel or toe anchors that whole side."""
    if source.shape != generated.shape or source.shape != (len(ids), 17, 3) or valid.shape != source.shape[:2]:
        raise ValueError('Mismatched paired replay rows')
    if not np.isfinite(source).all() or not np.isfinite(generated).all():
        raise ValueError('Invalid motion')
    out = source.copy()
    missing = ~(valid[:, 9:11] | valid[:, 11:13] | valid[:, 13:15] | valid[:, 15:17])
    # No generative motion for ball interactions, dives, or recovered grounded poses.
    close = (norm(source[:, 9:17] - ball[:, None]) < 0.38).any(1)
    allowed = missing & ~(protected | close | (source[:, 7:9, 2].mean(1) < 0.64))[:, None]
    gate = np.zeros_like(allowed, float)
    for indices in intervals(ids, actor, source[:, 7:9].mean(1)):
        for side in range(2):
            gate[indices, side] = windows(allowed[indices, side], fps)
    for side in range(2):
        changed = norm(generated[:, 11 + side] - source[:, 11 + side]) > 0.001
        gate[~changed, side] = 0
        mix_leg(out, generated, side, gate[:, side])
    if np.any(gate[~allowed]) or not np.array_equal(out[:, :9], source[:, :9]):
        raise ValueError('Changed measured motion')
    for s in range(2):
        fixed = gate[:, s] == 0
        if not np.array_equal(out[fixed, 9 + s :: 2], source[fixed, 9 + s :: 2]):
            raise ValueError('Leaked into another side or a valid frame')
    return out, gate


def unit(v):
    return v / np.maximum(norm(v), 1e-8)[..., None]


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def fit_sleeves(p):
    """Retarget to the dressed body without changing the source or arm lengths.

    In a single-view lift the near and far arms can both be inside the ribs.
    Correct only lateral clearance and taper it away in front/behind the trunk.
    """
    out = p.copy()
    top = p[:, 1:3].mean(1)
    up = unit(top - p[:, 7:9].mean(1))
    across = p[:, 1] - p[:, 2]
    side = unit(across - dot(across, up) * up)
    forward = np.cross(up, side)

    def clear(point, axis, radius):
        height = dot(top - point, up)
        depth = abs(dot(point - top, forward))
        fade = np.clip((0.255 - depth) / 0.15, 0, 1) * np.clip((height + 0.11) / 0.17, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        return np.maximum(0, radius * fade - dot(point - top, axis)) * fade

    for s, axis in enumerate([side, -side]):
        shoulder, elbow, wrist = p[:, 1 + s], p[:, 3 + s], p[:, 5 + s]
        upper = elbow - shoulder
        lower = wrist - elbow
        elbow_offset = clear(elbow, axis, 0.232)
        end = shoulder + norm(upper)[:, None] * unit(upper + axis * np.minimum(elbow_offset, 0.24))
        # Carry the wrist with the corrected elbow, preserving wrist swing outside the kit.
        aim = wrist + 0.65 * (end - elbow)
        wrist_offset = clear(aim, axis, 0.219)
        corrected = end + norm(lower)[:, None] * unit(aim + axis * np.minimum(wrist_offset, 0.24) - end)
        active = ((elbow_offset + wrist_offset) > 1e-7).ravel()
        out[active, 3 + s] = end[active]
        out[active, 5 + s] = corrected[active]
    return out


def support_offsets(sole, fps, free, *, stiffness=150.0, limit=0.065):
    """Horizontal adaptation for measured stances, independent of the gait fallback.

    sole contains a single uninterrupted track (time, shoe vertices, XYZ, Y up).
    For each edge, use the same material point at both ends of a support phase.
    Minimise shoe travel and deviation from the recovered motion together.
    """
    offset = np.zeros((len(sole), 2))
    if len(sole) < 3:
        return offset
    levels = sole[:, :, 1]
    near = np.maximum(np.abs(levels[1:]), np.abs(levels[:-1]))
    pick = np.argmin(near, axis=1)
    k = np.arange(len(pick))
    delta = (sole[k + 1, pick] - sole[k, pick])[:, [0, 2]]
    speed = norm(delta) * fps
    contact = (near[k, pick] < 0.032) & (speed < 1.6) & free[1:] & free[:-1]
    # The normal equations are tridiagonal. Solve each stance separately,
    # leaving the swing and either side of a track break untouched.
    for lo, hi in runs(contact):
        if hi - lo < 2:
            continue
        n = hi - lo + 1
        w = stiffness * np.clip((1.85 - speed[lo:hi]) / 0.9, 0.25, 1)
        diag = 1 + np.r_[0, w] + np.r_[w, 0]
        tmp = w[:, None] * delta[lo:hi]
        rhs = np.diff(np.vstack([np.zeros((1, 2)), tmp, np.zeros((1, 2))]), axis=0)
        for t in range(1, n):
            ratio = w[t - 1] / diag[t - 1]
            diag[t] -= ratio * w[t - 1]
            rhs[t] += ratio * rhs[t - 1]
        rhs[-1] /= diag[-1]
        for t in range(n - 2, -1, -1):
            rhs[t] = (rhs[t] + w[t] * rhs[t + 1]) / diag[t]
        offset[lo : hi + 1] = rhs * np.minimum(1, limit / np.maximum(norm(rhs), 1e-8))[:, None]
    # Fade only the spatial correction on the way into and out of a stance.
    # This avoids releasing all of an offset within a single frame.
    radius = max(2, round(0.13 * fps))
    for lo, hi in runs((norm(offset) < 1e-10) & free):
        taps = np.zeros((hi - lo, 2))
        if lo:
            taps[:, 0] = np.maximum(0, 1 - np.arange(1, hi - lo + 1) / radius)
        if hi < len(offset):
            taps[:, 1] = np.maximum(0, 1 - np.arange(hi - lo, 0, -1) / radius)
        taps = taps * taps * (3 - 2 * taps)
        if lo:
            offset[lo:hi] += taps[:, :1] * offset[lo - 1]
        if hi < len(offset):
            offset[lo:hi] += taps[:, 1:] * offset[hi]
        offset[lo:hi] /= np.maximum(1, taps.sum(1, keepdims=True))
    return offset

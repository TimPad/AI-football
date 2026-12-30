"""Remove a full extra yaw winding during a continuous off-ball run."""

import numpy as np
from kit_motion import UP, XZ, apply, dot, norm, polar, ramp, smooth, spin, swing, toward, unit


def winding(p, ball, fps):
    n = round(0.84 * fps)
    pad = round(0.21 * fps)
    if len(p) < n + 2 * pad + 1:
        return
    shoulders = p[:, 10] - p[:, 18]
    yaw = np.unwrap(np.arctan2(-shoulders[:, 2], shoulders[:, 0]))
    integrated = yaw[n:] - yaw[:-n]
    start = int(abs(integrated).argmax())
    lo = start - pad
    hi = start + n + pad
    while hi < len(p) and hi > start + n + 1 and norm(p[hi, 23] - ball[hi]) < 1.6:
        hi -= 1
    if lo < 0 or hi >= len(p) or abs(integrated[start]) < 2 * np.pi:
        return
    # Require two stable, upright endpoints around a single wrap, away
    # from a possible dodge or an observed kick.
    arc = yaw[hi] - yaw[lo]
    if abs(arc) > 3 * np.pi or abs(arc) < 1.55 * np.pi:
        return
    if norm((p[start + n, 23] - p[start, 23]) * XZ) < 1.5:
        return
    if np.max(abs(np.gradient(yaw)[[lo, hi]])) * fps > 3.9:
        return
    part = slice(lo, hi + 1)
    if np.min(p[part, 23, 1]) < 0.85 or np.min(norm(p[part, 23] - ball[part])) < 1.6:
        return
    if np.any(ball[part, 1] > 10):
        return
    return lo, hi, yaw


def unwind(w, ball, fps, model, *, window=None):
    p = w[:, :, :, 3]
    proposal = winding(p, ball, fps) if window is None else window
    if proposal is None:
        return w, None
    lo, hi, yaw = proposal
    seg = slice(lo, hi + 1)
    a = p[seg]
    angle = yaw[seg]
    frames = np.arange(len(angle))
    wrong = angle[-1] - angle[0]
    short = wrong - 2 * np.pi * np.sign(wrong)
    t = frames / frames[-1]
    weight = ramp(0.0, 0.26, t) * ramp(1.0, 0.74, t)
    turn = angle[0] + short * t
    change = turn - angle
    change[:4] *= ramp(0, 4, frames[:4])
    change[-4:] = change[-1] + (change[-4:] - change[-1]) * ramp(frames[-1], frames[-1] - 4, frames[-4:])
    turn = angle + change
    right = spin(UP * turn[:, None])[:, :, 0]
    ahead = np.cross(right, UP)
    basis = spin(UP * change[:, None])
    result = w.copy()
    out = result[seg]
    q = out[:, :, :, 3]
    d = basis[:, None].repeat(24, axis=1)
    # Reorient the core and interpolate a stable anatomical frame in
    # the middle of the turn, where the detector has exchanged sides.
    for j in [23, 22, 21, 20, 19, 11, 15, 14, 12, 13]:
        original = polar(w[seg, j, :, :3])
        local = spin(-angle[:, None] * UP) @ original
        guide = toward(local[:1], local[-1:], t)
        d[:, j] = spin(turn[:, None] * UP) @ toward(local, guide, 0.85 * weight) @ original.swapaxes(1, 2)
    for j in (3, 7, 22, 21, 20, 11, 19, 10, 18, 15, 14, 12, 13):
        r = model.parent[j]
        q[:, j] = q[:, r] + apply(d[:, r], a[:, j] - a[:, r])
    for side in range(2):
        sign = 1 - 2 * side
        hip, knee, ankle, toe = (j + 4 * side for j in (3, 2, 1, 0))
        shoulder, elbow, wrist = (j + 8 * side for j in (10, 9, 8))
        # Keep the original stride phase and the root's path across the court.
        lead = dot(a[:, ankle] - a[:, hip], ahead)
        lead = np.clip(smooth(lead, 1.3), -0.4, 0.4)
        width = np.clip(sign * dot(a[:, ankle] - a[:, hip], right), -0.02, 0.23)
        step = lead[:, None] * ahead + sign * width[:, None] * right
        foot = a[:, ankle] - q[:, hip]
        step[:, 1] = foot[:, 1]
        step = foot + (step - foot) * weight[:, None]
        length = norm(step)
        u = unit(step)
        L = norm(a[:, knee] - a[:, hip])
        M = norm(a[:, ankle] - a[:, knee])
        length = np.clip(length, abs(L - M) + 0.002, L + M - 0.006)
        x = (L**2 - M**2 + length**2) / (2 * length)
        direction = unit(ahead + sign * 0.2 * right)
        pole = unit(direction - u * dot(direction, u)[:, None])
        target = x[:, None] * u + np.sqrt(np.maximum(0, L**2 - x**2))[:, None] * pole
        swingarm = np.clip(-lead * 0.85, -0.35, 0.35)
        for j, k, goal in [
            (hip, knee, target),
            (knee, ankle, length[:, None] * u - target),
            (shoulder, elbow, -0.8 * UP + sign * 0.46 * right + swingarm[:, None] * ahead),
            (elbow, wrist, -0.58 * UP + sign * 0.09 * right + (0.59 + swingarm[:, None]) * ahead),
        ]:
            v = a[:, k] - a[:, j]
            source = apply(basis, v)
            targetdir = unit((1 - weight[:, None]) * unit(source) + weight[:, None] * unit(goal))
            d[:, j] = swing(source, targetdir) @ basis
            q[:, k] = q[:, j] + apply(d[:, j], v)
        d[:, wrist] = d[:, elbow]
        boot = polar(w[seg, ankle, :, :3] @ model.inv[model.bones.index(ankle), :3, :3])
        level = spin(UP * (turn + sign * 0.12)[:, None])
        d[:, toe] = d[:, ankle] = toward(basis @ boot, level, weight) @ boot.swapaxes(1, 2)
        q[:, toe] = q[:, ankle] + apply(d[:, ankle], a[:, toe] - a[:, ankle])
    out[:, :24, :, :3] = d @ w[seg, :24, :, :3]
    result[lo] = w[lo]
    result[hi] = w[hi]
    return result, seg


def support_targets(w, window, contact, fps):
    """Recover alternating support in a turn with swapped left/right observations."""
    floor, _, strength, _ = contact
    p = w[:, :, :, 3]
    speed = norm(np.gradient(p[:, 23], axis=0) * XZ) * fps
    lo, hi = window.start, window.stop - 1
    t = np.arange(len(w))
    duration = (hi - lo) / fps
    count = round(duration * (2.5 + 0.39 * speed[window].mean()))
    side = int(np.argmin(floor[lo]))
    if (side + count) % 2 != np.argmin(floor[hi]):
        count += 1
    centres = np.linspace(lo + 1, hi - 2, count + 1)
    target = p[:, [1, 5]].copy()
    weight = np.zeros_like(target)
    strength[lo:hi] = 0
    for j, c in enumerate(centres):
        s = (side + j) % 2
        k = round(c)
        half = (centres[1] - centres[0]) * 0.48
        if j == 0 or j == count:
            half *= 0.86
        pressure = ramp(half + 1.0, half - 0.9, abs(t - c)) * ramp(lo - 1, lo + 2, t) * ramp(hi + 1, hi - 1, t)
        m = pressure > 0
        target[m, s, 1] += 0.002 - floor[m, s]
        target[m, s, 0] = p[k, 1 + 4 * s, 0]
        target[m, s, 2] = p[k, 1 + 4 * s, 2]
        weight[m, s] = pressure[m, None] ** 2 * [90.0, 2700.0, 90.0]
        strength[:, s] += np.minimum(pressure[:-1], pressure[1:]) ** 3 * 1.45
    return target, weight

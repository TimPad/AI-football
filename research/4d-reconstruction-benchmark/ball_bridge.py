"""Reacquire after a gap using disjoint left and right histories."""

import numpy as np
from ball_flight import RADIUS, norm, project, runs
from ball_modes import court, forecast


def bridge(c0, u0, c1, u1, fps, count):
    """Neither input includes any part of the obscured interval."""
    if count < 1 or len(u0) < 2 or len(u1) < 2:
        return None
    ends = court(np.stack((c0[-1], c1[0])), np.stack((u0[-1], u1[0])))
    if not np.isfinite(ends).all():
        return None
    total = count + 1
    t = np.arange(1, total) / total
    line = ends[0] + t[:, None] * (ends[1] - ends[0])
    base = np.c_[line, np.full(count, RADIUS)]
    left = forecast(c0, u0, fps, total)
    right = forecast(c1[::-1], u1[::-1], fps, total)
    if count <= round(0.2 * fps) or not left or not right:
        return base, 'line', 0.0

    # A branch that anticipates the opposite edge earns support at reacquisition.
    def match(paths, end, cam, uv):
        scored = []
        for i, p in enumerate(paths):
            error = norm(project(cam, p.x[-1]) - uv)
            cost = error / 14.0 - 0.34 * np.log(max(0.02, p.weight)) + 0.12 * (i > 0)
            scored.append((cost, i))
        a = min(scored)[1]
        return paths[a], norm(paths[a].x[-1, :2] - end)

    l, dl = match(left, ends[1], c1[0], u1[0])
    r, dr = match(right, ends[0], c0[-1], u0[-1])
    v = l.x[:-1, :2]
    w = r.x[-2::-1, :2]
    # Two independent predictions agreeing on a ballistic trajectory.
    if l.kind in ('bounce', 'flight') and r.kind in ('bounce', 'flight') and norm(l.x[:-1] - r.x[-2::-1]).mean() < 0.35:
        return (1 - t[:, None]) * l.x[:-1] + t[:, None] * r.x[-2::-1], l.kind, 0.75
    if count < 3:
        return base, 'line', 0.0
    span = norm(ends[1] - ends[0])
    limit = 0.20 + 0.19 * span
    mix = (1 - t[:, None]) * v + t[:, None] * w
    quality = limit / (limit + dl + dr)
    # Locate a possible impact from intersection of two extrapolated rays.
    # Require each prediction to approach the same point at the same time.
    d = norm(v - w)
    i = int(d.argmin())
    if 0 < i < count - 1 and d[i] < 0.18 + 0.03 * span and max(dl, dr) > 0.38 and min(d[0], d[-1]) > 2 * d[i]:
        cut = (np.arange(count) - i)[:, None]
        gate = np.clip(0.5 + 0.45 * cut, 0.0, 1.0)
        pivot = v * (1 - gate) + w * gate
        if norm(pivot - line).max() < 0.30 + span * 0.43:
            base[:, :2] += 0.80 * (pivot - line)
            return base, 'deflect', 0.75
    # Prefer a restrained curve to a false corner in the absence of agreement.
    if dl + dr < 2 * limit and np.max(norm(mix - line)) < limit:
        base[:, :2] += quality * (mix - line)
        return base, 'roll', float(quality)
    return base, 'line', 0.0


def recover(x, st, cam, uv, mode, gap, fps):
    """Return a prior and its confidence, without changing source detection flags."""
    target = x.copy()
    confidence = np.zeros(len(x))
    measured = (st == 2) & np.isfinite(uv).all(1)
    measured &= norm(project(cam, x) - uv) < 12
    filtered = np.where(measured[:, None], uv, np.nan)
    records = []
    for a, b in runs(st == 1):
        if a < 2 or b >= len(st) - 1 or b - a < 3 or b - a > fps * 1.25 or not measured[a - 1] or not measured[b]:
            continue
        if not measured[max(0, a - 6) : a].sum() >= 3 or measured[b : b + 6].sum() < 3:
            continue
        result = bridge(cam[:a], filtered[:a], cam[b:], filtered[b:], fps, b - a)
        if not result:
            continue
        proposed, kind, q = result
        row = dict(a=int(a), b=int(b), model=kind, confidence=q, used=False)
        records.append(row)
        s = slice(a, b)
        if q <= 0 or np.max(norm(proposed - x[s])) > 0.48:
            continue
        if kind in ('roll', 'deflect'):
            if np.max(x[s, 2]) > 0.19 or np.any(np.isin(mode[s], ['kick', 'bounce', 'flight'])):
                continue
            proposed[:, 2] = x[s, 2]
        if np.min(gap[s]) < 0.13 and kind != 'deflect':
            continue
        target[s] = proposed
        confidence[s] = q
        row['used'] = True
    return target, confidence, records

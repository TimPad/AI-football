"""Causal ball hypotheses. Z is up. No pose cache, smoothed 3D track or future observations."""

from dataclasses import dataclass

import numpy as np
from ball_flight import RADIUS, G, norm, project


@dataclass(frozen=True)
class Path:
    kind: str
    x: np.ndarray
    weight: float


def court(cam, uv):
    """Intersection of each observation ray with the ball-centre plane."""
    h = cam[:, :2] - uv[:, :, None] * cam[:, 2:3]
    rhs = -h[:, :, 3] - RADIUS * h[:, :, 2]
    nonsingular = np.isfinite(rhs).all(1) & (np.abs(np.linalg.det(np.nan_to_num(h[:, :, :2]))) > 1e-8)
    xy = np.full((len(cam), 2), np.nan)
    xy[nonsingular] = np.linalg.solve(h[nonsingular, :, :2], rhs[nonsingular, :, None])[:, :, 0]
    return xy


def rolling(xy, velocity, time, friction=0.85):
    speed = max(norm(velocity), 1e-8)
    dt = np.minimum(time, speed / max(1e-8, friction))
    path = xy + velocity * (dt - 0.5 * friction * dt**2 / speed)[:, None]
    return np.column_stack((path, np.full(len(time), RADIUS)))


def ballistic(state, time, restitution=0.32):
    """Solve actual impact times within each exposure, including repeated rebounds."""
    origin, velocity = state[:3], state[3:]
    path = origin + time[:, None] * velocity
    height = max(0.0, origin[2] - RADIUS)
    vz = velocity[2]
    path[:, 2] = RADIUS
    elapsed = 0.0
    for _ in range(6):
        impact = np.sqrt(vz * vz + 2 * G * height)
        landing = elapsed + (vz + impact) / G
        flying = (time >= elapsed) & (time < landing)
        dt = time[flying] - elapsed
        path[flying, 2] += np.maximum(0.0, height + dt * (vz - 0.5 * G * dt))
        elapsed = landing
        height = 0.0
        vz = restitution * impact
        if elapsed >= time[-1] or vz < 0.22:
            break
    return path


def airborne(t, cam, uv, xy):
    """Fit the six unknowns of an arc to rays, only if the image supports curvature."""
    if len(t) < 6 or np.ptp(t) < 0.19:
        return None
    depth = np.abs((cam[:, 2, :3] * np.c_[xy, np.full(len(t), RADIUS)]).sum(1) + cam[:, 2, 3])
    ray = (cam[:, :2] - uv[:, :, None] * cam[:, 2:3]) / depth[:, None, None].clip(0.01)
    x = ray[:, :, :3]
    y = -ray[:, :, 3] + 0.5 * G * x[:, :, 2] * t[:, None] ** 2
    a = np.concatenate((x, x * t[:, None, None]), axis=2).reshape(-1, 6)
    pri = np.diag([0.0, 0.0, 1.8, 0.0, 0.0, 0.4])
    params = np.linalg.lstsq(np.vstack((a, pri)), np.r_[y.ravel(), 0.0, 0.0, 1.17, 0.0, 0.0, 0.0], rcond=None)[0]
    path = params[:3] + params[3:] * t[:, None]
    path[:, 2] -= 0.5 * G * t**2
    if (
        path[:, 2].min() < 0.025
        or path[:, 2].max() > 7
        or params[2] < RADIUS
        or abs(params[5]) > 11
        or norm(params[3:5]) > 32
    ):
        return None
    design = np.c_[t, np.ones(len(t))]
    floor = design @ np.linalg.lstsq(design, xy, rcond=None)[0]
    sf = np.c_[floor, np.full(len(t), RADIUS)]
    err = np.sqrt(np.mean(norm(project(cam, path) - uv) ** 2))
    other = np.sqrt(np.mean(norm(project(cam, sf) - uv) ** 2))
    if err >= min(5.0, 0.85 * other) or other < 1.6:
        return None
    return params, (other - err) / (1.0 + err)


def forecast(cam, uv, fps, steps):
    """Return mutually competing paths up to steps frames after the end of the supplied history."""
    if steps < 1 or fps <= 0 or len(cam) != len(uv):
        raise ValueError('Invalid horizon or history')
    n = len(uv)
    start = max(0, n - 1 - round(0.38 * fps))
    xy = court(cam[start:], uv[start:])
    valid = np.flatnonzero(np.isfinite(xy).all(1))
    if len(valid) < 2:
        return []
    last = valid[-1]
    breaks = np.flatnonzero(np.diff(valid) > round(0.18 * fps))
    ids = valid[breaks[-1] + 1 :] if len(breaks) else valid
    if len(ids) < 2:
        return []
    time = (np.arange(1, steps + 1) + len(xy) - 1 - last) / fps
    t = (ids - last) / fps
    pts = xy[ids]
    paths = []
    # Penalize longer histories when they cross an impulse. Retain the last short
    # estimate as an explicit branch for a deflection or a change of possession.
    for num in (3, 4, 6, 9, 12):
        if num > len(t) and paths:
            break
        a = t[-num:]
        p = pts[-num:]
        v = np.sum((a - a.mean())[:, None] * p, axis=0) / np.sum((a - a.mean()) ** 2)
        est = p.mean(0) - v * a.mean()
        residual = norm(est + a[:, None] * v - p)
        bias = norm(est - p[-1])
        speed = norm(v)
        score = (len(p) / 4) ** 1.85 / (1 + (np.mean(residual) / 0.044) ** 2 + (bias / 0.055) ** 2)
        v *= min(1.0, 33 / max(speed, 1e-7))
        path = rolling(0.65 * est + 0.35 * p[-1], v, time)
        paths.append(Path('roll', path, float(score)))
    # A slow, recentred branch and a short post-impact branch compete with the roll.
    tail = (pts[-1] - pts[-2]) / (t[-1] - t[-2])
    speed = norm(tail)
    delta = norm(tail - (pts[-2] - pts[-3]) / (t[-2] - t[-3])) if len(t) > 2 else 0.0
    short = rolling(pts[-1], tail * min(1, 32 / max(speed, 1e-7)), time)
    paths.append(Path('deflect', short, float(0.025 + 0.46 * np.clip((delta - 2.0) / 5, 0, 1))))
    paths.append(Path('carry', rolling(pts[-1], 0.46 * tail, time, 2.4), float(0.06 + 0.55 * np.exp(-speed / 1.3))))
    arc = airborne(t, cam[start:][ids], uv[start:][ids], pts)
    if arc is not None:
        params, support = arc
        path = ballistic(params, time)
        label = 'bounce' if params[2] + time[-1] * (params[5] - 0.5 * G * time[-1]) < RADIUS else 'flight'
        paths.append(Path(label, path, float(min(1.4, support * 0.42))))
    # Robust consensus of the floor hypotheses only. Never average flight height
    # with a ground path, which would produce a non-physical half-flight.
    floor = [p for p in paths if p.kind not in ('flight', 'bounce')]
    weight = np.array([p.weight for p in floor])
    xyz = np.stack([p.x for p in floor])
    best = np.average(xyz, axis=0, weights=weight)
    for _ in range(3):
        distance = norm(xyz[:, -1] - best[-1])
        best = np.average(xyz, axis=0, weights=weight / np.hypot(distance, 0.09 + time[-1] * 0.27))
    mode = max(floor, key=lambda p: p.weight).kind
    if len(pts) >= 4:
        a = t[-4:]
        v = np.sum((a - a.mean())[:, None] * pts[-4:], axis=0) / np.sum((a - a.mean()) ** 2)
        shock = norm(v - tail)
        # Long fits lag a kick, but one inter-frame difference also confuses
        # duplicated frames with impacts. Restart from the short local fit.
        fraction = np.clip((shock - 1.6) / 2.0, 0, 1)
        if fraction > 0:
            recent = rolling(pts[-1], v, time, 0.8)
            best = best * (1.0 - fraction) + fraction * recent
            if fraction > 0.5:
                mode = 'deflect'
        # Discount unobserved, prolonged possession changes at long horizons.
        decay = np.minimum(0.33, (0.05 + 0.28 * norm(v) / 12) * np.maximum(0, time - 0.19))
        best[:, :2] -= decay[:, None] * (best[:, :2] - pts[-1])
    main = Path(mode, best, float(np.sum(weight)))
    if arc is not None and support > 2.7 and len(t) >= 9 and abs(params[5]) < 6.0:
        return [paths[-1], main, *paths[:-1]]
    return [main, *paths]

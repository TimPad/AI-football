"""Offline proposals for short track gaps. Neither the filter nor the matcher reads player identities."""

from itertools import combinations

import numpy as np

METHODS = ('CV', 'KF', 'BiKF', 'IMM', 'KCF', 'CSRT', 'Hybrid')
MODES = ((0.0, 0.0, 1.4), (7.0, 0.0, 2.2), (0.0, 0.0, 6.0), (0.0, 2.0, 2.8), (0.0, -2.0, 2.8))
PRIOR = np.array([0.48, 0.15, 0.15, 0.11, 0.11])
R = np.eye(2) * 0.054**2


def variants():
    for k in range(1, len(METHODS) + 1):
        yield from combinations(METHODS, k)


def transition(dt, mode):
    """State is position and velocity in height-normalized, camera-stabilized coordinates."""
    damp, turn, noise = mode
    a = turn * dt
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * np.exp(-damp * dt)
    f = np.eye(4)
    f[2:, 2:] = rot
    f[:2, 2:] = (np.eye(2) + rot) * (0.5 * dt)
    g = np.vstack((np.eye(2) * dt**2 / 2, np.eye(2) * dt))
    return f, noise**2 * g @ g.T + np.diag([0.0008, 0.0008, 0.05, 0.05]) * dt


def mix(x, p, weights):
    mean = weights @ x
    diff = x - mean
    return mean, np.einsum('i,ijk->jk', weights, p) + (diff.T * weights) @ diff


def predict(points, when, *, imm=False):
    """Variable step Kalman / interacting multiple model. A time-reversed clip uses negative timestamps."""
    points = np.asarray(points, float)
    if len(points) < 2 or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0) or when < points[-1, 0]:
        raise ValueError('Expected ordered samples followed by a prediction')
    modes = MODES if imm else ((0.0, 0.0, 3.2),)
    prob = PRIOR.copy() if imm else np.ones(1)
    x = np.tile([*points[0, 1:], 0, 0], (len(modes), 1))
    p = np.repeat(np.diag([0.005, 0.005, 9.0, 9.0])[None], len(modes), axis=0)
    old = points[0, 0]
    for t, *measured in points[1:]:
        dt = t - old
        old = t
        if imm:
            stay = np.exp(-dt * 1.1)
            joint = prob[:, None] * (stay * np.eye(len(modes)) + (1 - stay) * PRIOR)
            prob = joint.sum(0)
            x, p = map(np.array, zip(*(mix(x, p, col) for col in (joint / prob).T), strict=True))
        for k, mode in enumerate(modes):
            f, q = transition(dt, mode)
            a = f @ x[k]
            c = f @ p[k] @ f.T + q
            innovation = measured - a[:2]
            s = c[:2, :2] + R
            gain = np.linalg.solve(s, c[:2, :]).T
            x[k] = a + gain @ innovation
            p[k] = c - gain @ c[:2, :]
            if imm:
                d2 = innovation @ np.linalg.solve(s, innovation)
                prob[k] *= np.exp(-0.5 * min(80.0, d2)) / np.sqrt(np.linalg.det(s))
        prob /= prob.sum()
    dt = when - old
    for k, mode in enumerate(modes):
        f, q = transition(dt, mode)
        x[k] = f @ x[k]
        p[k] = f @ p[k] @ f.T + q
    return mix(x, p, prob)


def agreement(x, p, target, gap):
    """Use covariance for association, penalising imprecise forecasts."""
    d = x[:2] - target
    expected = 0.115 + 0.36 * gap
    cov = p[:2, :2] + np.eye(2) * expected**2
    distance = d @ np.linalg.solve(cov, d)
    return float(np.exp(-0.5 * distance) / (1 + 0.12 * np.sqrt(np.trace(p[:2, :2])) / expected))


def motion_features(obs):
    a, b = np.asarray(obs['left']), np.asarray(obs['right'])
    gap = b[0, 0] - a[-1, 0]
    if gap <= 0:
        raise ValueError('Invalid gap')
    center = (a[-1, 0] + b[0, 0]) / 2
    rev = b[::-1] * [-1, 1, 1]
    near = a[a[:, 0] >= a[-1, 0] - 0.36]
    if len(near) < 3:
        near = a[-3:]
    t = near[:, 0] - near[-1, 0]
    v = np.linalg.lstsq(np.c_[np.ones(len(t)), t], near[:, 1:], rcond=None)[0]
    cv = np.linalg.norm(v[0] + v[1] * gap - b[0, 1:])
    first = agreement(*predict(a, b[0, 0]), b[0, 1:], gap)
    back = agreement(*predict(rev, -a[-1, 0]), a[-1, 1:], gap)
    m1, p1 = predict(a, center)
    m2, p2 = predict(rev, -center)
    mid = agreement(m1, p1 + p2, m2[:2], gap * 0.65)
    bi = (first * back * mid) ** (1 / 3)
    multi = agreement(*predict(a, b[0, 0], imm=True), b[0, 1:], gap)

    def visual(k):
        vals = [
            0.0 if r[k] is None else float(np.exp(-0.5 * (r[k] / (0.22 + 0.085 * gap)) ** 2))
            for r in (obs['fwd'], obs['rev'])
        ]
        return 0.25 * max(vals) + 0.75 * min(vals)

    kcf, csrt, flow = map(visual, range(3))
    camera = obs['cam']
    cv_score = float(np.exp(-0.5 * (cv / (0.145 + 0.46 * gap)) ** 2))
    spatial = 0.45 + 0.55 * camera
    hybrid = (0.32 * bi + 0.21 * multi + 0.12 * cv_score) * spatial + 0.18 * flow + 0.17 * max(kcf, csrt)
    return dict(
        CV=cv_score * spatial,
        KF=first * spatial,
        BiKF=bi * spatial,
        IMM=multi * spatial,
        KCF=kcf,
        CSRT=csrt,
        Hybrid=hybrid,
        flow=flow,
    )


def score(rows, methods):
    if not methods or not set(methods).issubset(METHODS):
        raise ValueError('Unknown or empty motion model')
    appearance = np.clip((np.array([r['sim'] for r in rows]) + 0.04) / 0.8, 0.0, 1.0)
    motion = np.array([[r[k] for k in methods] for r in rows], dtype=float).reshape(len(rows), len(methods))
    return 0.61 * appearance + 0.39 * motion.mean(axis=1)


def mutual(rows, values, margin=0.055):
    """Only keep mutual winners. Test the margin before applying the final cutoff."""
    rivals = {}
    for r, val in zip(rows, values, strict=True):
        for k in ('a', 'b'):
            rivals.setdefault((r['g'], k, r[k]), []).append(val)
    minima = {k: max(sorted(s)[-2] + margin, max(s)) if len(s) > 1 else s[0] for k, s in rivals.items()}
    return np.array(
        [all(val >= minima[r['g'], k, r[k]] for k in ('a', 'b')) for r, val in zip(rows, values, strict=True)],
        dtype=bool,
    )

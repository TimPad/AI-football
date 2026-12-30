"""Second pass over fixed timestamps. Keep original status and annotation data separate."""

import numpy as np
from ball_benchmark import turn
from ball_flight import low_ball, norm, project, runs
from scipy.ndimage import maximum_filter1d


def repeat_mask(measure, n):
    diff = np.full(n, np.nan)
    for i, (delta, *_) in measure.items():
        if delta is not None:
            diff[int(i)] = delta
    # Compare overlapping image patches in the original pixels. A low
    # absolute difference alone is not evidence for a repeated frame.
    before = np.r_[np.nan, diff[:-1]]
    after = np.r_[diff[1:], np.nan]
    return (diff < 2.8) & (diff < 0.52 * np.fmax(before, after)) & (diff < 0.75 * np.fmin(before, after))


def associates(x, st, p, u, d, fps, obs, dup):
    """Attach independent detections only inside tracked gaps, with local
    support on both sides. A one-frame island may be a shoe or a reflection."""
    pred = project(p, x)
    diam = norm(project(p, x + [0, 0, 0.21]) - pred)
    hits = {}
    for i, ls in obs.items():
        if st[i] != 1 or not np.isfinite(diam[i]):
            continue
        sigma = np.clip(1.35 * diam[i], 16, 36)
        options = []
        for a, b, conf, w, h in ls:
            off = norm([a, b] - pred[i])
            if conf < 0.22 or off > min(52, 1.65 * sigma) or not 0.42 < w / h < 2.1:
                continue
            val = conf * np.exp(-0.5 * (off / sigma) ** 2)
            options.append((val, np.array([a, b]), conf))
        if not options:
            continue
        options.sort(key=lambda t: -t[0])
        if options[0][0] < 0.16 or len(options) > 1 and options[1][0] > 0.74 * options[0][0]:
            continue
        hits[i] = options[0]
    direct = (st == 2) & np.isfinite(u).all(1) & (norm(pred - u) < 30)
    support = np.where(direct[:, None], u, np.nan)
    for i, (_, point, _) in hits.items():
        support[i] = point
    result = {}
    for i, (score, pt, conf) in hits.items():
        a = max(0, i - round(0.16 * fps))
        b = min(len(x), i + round(0.16 * fps) + 1)
        ix = np.arange(a, b)
        good = np.isfinite(support[ix]).all(1) & (st[ix] > 0)
        err = norm((support[ix] - pred[ix]) - (pt - pred[i]))
        good &= err < np.clip(1.18 * diam[i], 14, 31)
        good &= ix != i
        if dup[i]:
            good &= ix != i - 1
        if i + 1 < len(dup) and dup[i + 1]:
            good &= ix != i + 1
        if not (good[ix < i].any() and good[ix > i].any()):
            continue
        if np.sum(good) < 3 and conf < 0.55:
            continue
        if not direct[ix[good]].any() and (conf < 0.48 or np.sum(good) < 4):
            continue
        result[i] = [float(pt[0]), float(pt[1]), float(conf), float(norm(pt - pred[i]))]
    return result


def dir_change(x):
    theta = turn(x)
    return np.r_[
        False, (theta[:-1] * theta[1:] < 0) & (np.minimum(abs(theta[:-1]), abs(theta[1:])) > 3.0), False, False
    ]


def regularize(track, st, p, uv, dist, fps, dup, blocked):
    """Suppress high-frequency lateral and speed changes in free play only."""
    x = track.copy()
    valid = low_ball(x, st) & (dist > 0.46) & ~blocked
    for a, b in runs(valid):
        if b - a < 4:
            continue
        row = x[a:b]
        v = np.diff(row[:, :2], axis=0)
        speed = norm(v) * fps
        theta = turn(row)
        events = dir_change(row)
        # Repeated pixels do not imply the ball stopped between exposures.
        events |= (dup[a:b] | np.r_[dup[a + 1 : b], False]) & np.r_[False, abs(theta) > 6, False]
        if not np.any(events):
            continue
        # A sustained deflection is a boundary, as is a change of possession.
        lock = np.r_[True, abs(theta) > 32, True]
        for j in np.flatnonzero(abs(theta) > 10) + 1:
            pre = row[j, :2] - row[max(0, j - 3), :2]
            post = row[min(len(row) - 1, j + 3), :2] - row[j, :2]
            if pre @ post < 0.78 * norm(pre) * norm(post):
                lock[j] = True
        lock[1:-1] |= np.minimum(speed[:-1], speed[1:]) < 0.9
        around = maximum_filter1d(events.astype(int), 5).astype(bool)
        for l, r in runs(around & ~lock):
            if not events[l:r].any():
                continue
            q = row[l - 1 : r + 1, :2]
            n = len(q)
            D = np.diff(np.eye(n), n=2, axis=0)
            w = np.where(dup[a + l - 1 : a + r + 1] | np.r_[dup[a + l : a + r + 1], False], 0.35, 1.0)
            kernel = np.diag(w) + 3.6 * (D.T @ D)
            target = w[:, None] * q
            new = np.linalg.solve(kernel[1:-1, 1:-1], target[1:-1] - kernel[1:-1][:, [0, -1]] @ q[[0, -1]])
            delta = new - q[1:-1]
            tangents = q[2:] - q[:-2]
            tangents /= np.maximum(norm(tangents)[:, None], 1e-6)
            # Lateral jitter requires more correction than speed variation.
            along = (delta * tangents).sum(1)[:, None] * tangents
            delta -= 0.83 * along
            scale = min(1.0, 0.095 / max(0.0001, norm(delta).max()))
            idx = np.arange(a + l, a + r)
            trial = x[idx].copy()
            trial[:, :2] += scale * delta
            move = norm(project(p[idx], trial) - project(p[idx], x[idx]))
            scale *= min(1.0, 6 / max(1.0, move.max()))
            before = turn(row)
            old = x[idx, :2].copy()
            x[idx, :2] += scale * delta
            after = turn(row)
            if np.any((abs(after) > 20) & (abs(after) > abs(before) + 1.5)) or np.sum(after**2) > np.sum(before**2):
                x[idx, :2] = old
    return x


def use_observations(x, st, p, hits, blocked, fps):
    """Refine the plane positions between fixed observations. Positions stay
    unknown where no previous track exists. Reject kinks at either join."""
    out = x.copy()
    applied = []
    for a, b in runs((st == 1) & ~blocked & np.isfinite(x).all(1) & (x[:, 2] < 0.235)):
        if a == 0 or b >= len(x) or not (st[a - 1] and st[b]):
            continue
        obs = [i for i in range(a, b) if i in hits]
        if not obs or b - a > fps:
            continue
        ix = np.array(obs)
        target = np.array([hits[i][:2] for i in ix])
        pred = project(p[ix], x[ix])
        before = norm(pred - target)
        if max(before) < 2:
            continue
        J = (p[ix, :2, :2] - pred[:, :, None] * p[ix, 2:3, :2]) / (np.sum(p[ix, 2, :3] * x[ix], 1) + p[ix, 2, 3])[
            :, None, None
        ]
        # Correct XY at the current height. Penalise changes in acceleration
        # of the correction even across the two ends of the interval.
        design = np.zeros((len(ix) * 2, (b - a) * 2))
        for k, i in enumerate(ix):
            design[2 * k : 2 * k + 2, 2 * (i - a) : 2 * (i - a) + 2] = J[k]
        D = np.kron(np.diff(np.eye(b - a + 4), n=2, axis=0)[:, 2:-2], np.eye(2))
        mat = design.T @ design + np.eye((b - a) * 2) * 42**2 + D.T @ D * 68**2
        adjust = np.linalg.solve(mat, design.T @ (target - pred).ravel()).reshape(-1, 2)
        adjust *= min(1.0, 0.165 / max(1e-5, norm(adjust).max()))
        left = max(0, a - 2)
        right = min(len(x), b + 2)
        angles = turn(out[left:right])
        prev = np.diff(out[left:right, :2], axis=0)
        for gain in [1.0, 0.65, 0.4, 0.25]:
            trial = out[left:right].copy()
            trial[a - left : b - left, :2] += adjust * gain
            theta = turn(trial)
            dv = np.diff(trial[:, :2], axis=0)
            if np.any((prev * dv).sum(1) < 0.45 * norm(prev) ** 2):
                continue
            if np.any(abs(theta) > np.maximum(12, abs(angles) + 1.2)):
                continue
            if np.any(dir_change(trial) & ~dir_change(out[left:right])):
                continue
            if np.nansum(theta**2) > 1.04 * np.nansum(angles**2) + 25:
                continue
            error = norm(project(p[ix], trial[ix - left]) - target)
            if np.mean(error) > 0.9 * np.mean(before) or max(error - before) > 2:
                continue
            out[a:b] = trial[a - left : b - left]
            applied.extend(obs)
            break
    return out, applied


def corroborate(hits, checks):
    """Match an additional detector on centered crops at two input scales."""
    return {
        i: point
        for i, point in hits.items()
        if any(prob >= 0.15 and error <= 6 for prob, error in (scale[str(i)] for scale in checks))
    }

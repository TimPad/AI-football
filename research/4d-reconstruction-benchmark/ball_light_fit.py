"""Use supported, temporally coherent shadow or mirror tracks as height cues.
A flattened patch under a ball and a round mirror image on a glossy floor
have different scale factors. Neither one is a second ball detection."""

import numpy as np
from ball_flight import RADIUS, G, flight, norm, project, smooth_track
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


def lift(x, p, z):
    origin = -np.linalg.solve(p[:, :, :3], p[:, :, 3:])[:, :, 0]
    return x + (origin - x) * ((z - x[:, 2]) / (origin[:, 2] - x[:, 2]))[:, None]


def patch_observations(measurements, mirror):
    samples = []
    for key, (_, diam, spots) in measurements.items():
        for dx, dy, w, h, c, g in spots:
            if not (0.78 < w < 1.53 and c > 15 and g > 42 and dy > 0.88 * diam):
                continue
            if mirror:
                if not (0.68 < h / w < 1.21 and abs(dx) < 0.3 * dy and 54 < g < 178):
                    continue
            elif not 0.23 < h / w < 0.65:
                continue
            samples.append([int(key), dx, dy, 0.21 * dy / diam])
    return np.array(samples).reshape(-1, 4)


def arc_from_rays(curve, st, p, u, fps, a, b, endpoints, heights):
    """Gravity prior and per-frame ray constraints, including stabilised endpoints."""
    local = curve[a : b + 1].copy()
    local[[0, -1]] = endpoints
    t = np.linspace(0, 1, len(local))
    prior = local[0] + t[:, None] * (local[-1] - local[0])
    prior[:, 2] = heights
    prior[[0, -1]] = endpoints
    return smooth_track(prior, st[a : b + 1], p[a : b + 1], u[a : b + 1], fps, True)


def fit_pair(x, st, p, u, fps, obs, first, second):
    """An ongoing flight followed by a visible bounce and a kick. Fit
    velocity on either side of the impact with one local lighting model."""
    a, b, c = first['a'], first['b'], second['b']
    samples = obs[(obs[:, 0] >= a) & (obs[:, 0] <= c)]
    if not (a == 0 and second['a'] == b and c + 4 < len(x)):
        return None
    if len(np.unique(samples[:, 0])) < 0.65 * (c - a):
        return None
    # The second arc may end at a foot rather than on the floor.
    if norm(x[c + 1, :2] - x[c, :2]) * fps < 2.8:
        return None
    # Require a nearby low point to anchor the redirected ball.
    land = np.arange(c + 4, min(len(x) - 1, c + round(0.45 * fps)))
    land = land[(x[land, 2] < 0.12) & (x[land, 2] <= x[land - 1, 2]) & (x[land, 2] <= x[land + 1, 2])]
    if not len(land):
        return None
    end = int(land[0])
    if not np.all(st[a : end + 1] > 0):
        return None

    def heights(frame, vi, vo):
        t = (frame - b) / fps
        return RADIUS + np.where(t < 0, -vi, vo) * t - G * 0.5 * t * t

    def error(params, pts):
        vi, vo, base, change = params
        times = pts[:, 0]
        return heights(times, vi, vo) * (base + change * (times - b) / fps) - pts[:, 3]

    def objective(params, pts):
        vi, vo, base, change = params
        return np.r_[error(params, pts) / 0.04, (base - 1) / 0.2, change / 0.35]

    pars = np.array([5.0, 3.0, 1.0, 0.0])
    group = samples
    for _ in range(2):
        pars = least_squares(
            objective, pars, args=(group,), bounds=([2.5, 1.3, 0.75, -0.6], [7, 5, 1.4, 0.6]), loss='soft_l1'
        ).x
        residual = np.abs(error(pars, samples))
        keep = []
        for i in np.unique(samples[:, 0]):
            indices = np.flatnonzero(samples[:, 0] == i)
            best = indices[np.argmin(residual[indices])]
            if residual[best] < 0.09:
                keep.append(best)
        group = samples[keep]
        if len(group) < 0.63 * (c - a) or np.sum(group[:, 0] > b) < 0.6 * (c - b):
            return None
    if pars[1] >= 0.86 * pars[0]:
        return None
    z = heights(np.arange(c + 1), *pars[:2])
    if min(z) < RADIUS - 1e-4 or z[c] < 0.23 or max(z) > 3:
        return None
    y = x.copy()
    ends = lift(x[[a, b, c]], p[[a, b, c]], z[[a, b, c]])
    for j, (lo, hi) in enumerate([(a, b), (b, c)]):
        y[lo : hi + 1] = arc_from_rays(x, st, p, u, fps, lo, hi, ends[j : j + 2], z[lo : hi + 1])
    y[c] = ends[2]
    h = flight(y, c, end, 1, 0, fps)[:, 2]
    if h.max() > h[0] + 0.03:
        return None
    y[c : end + 1] = arc_from_rays(x, st, p, u, fps, c, end, y[[c, end]], h)
    seen = (st[: end + 1] == 2) & np.isfinite(u[: end + 1]).all(1)
    err = norm(project(p[: end + 1], y[: end + 1]) - u[: end + 1])[seen]
    if len(err) < 3 or np.median(err) > 9 or np.quantile(err, 0.9) > 22:
        return None
    if st[c + 1] == 2 and norm(project(p[c + 1], y[c + 1]) - u[c + 1]) > 20:
        joint = c + 1
        z1 = heights(np.arange(b, joint + 1), *pars[:2])
        peak = lift(x[[joint]], p[[joint]], z1[-1:])[0]
        trial = y.copy()
        trial[b : joint + 1] = arc_from_rays(x, st, p, u, fps, b, joint, np.array([ends[1], peak]), z1)
        h = flight(trial, joint, end, 1, 0, fps)[:, 2]
        trial[joint : end + 1] = arc_from_rays(x, st, p, u, fps, joint, end, trial[[joint, end]], h)
        e = norm(project(p[: end + 1], trial[: end + 1]) - u[: end + 1])[seen]
        if max(e) < max(err) and np.median(e) < 9:
            y = trial
            c = joint
    return y, dict(
        kind='shadow_pair',
        a=a,
        b=end,
        touch=b,
        redirect=c,
        points=group[:, :3].tolist(),
        fit=pars.tolist(),
        residual=float(np.median(abs(error(pars, group)))),
        peaks=[float(y[: b + 1, 2].max()), float(y[b : c + 1, 2].max())],
    )


def continuation(x, st, p, u, d, fps, obs, arc, mirror, repeat=False):
    """Accept an extra bounce only with a measured rise or descent and a
    compatible next low point. For a shadow calibrate against the previous arc."""
    start = arc['b']
    if d[start] < 0.6:
        return None
    if not mirror:
        earlier = obs[(obs[:, 0] > arc['a']) & (obs[:, 0] < start)]
        if len(earlier) < 7:
            return None
        ratio = earlier[:, 3] / x[earlier[:, 0].astype(int), 2]
        factor = np.median(ratio)
        if not 0.76 < factor < 1.4 or np.median(abs(ratio - factor)) > 0.14:
            return None
    else:
        factor = 2.0
    candidates = []
    for a in range(start, min(len(x) - 1, start + 1 + int(mirror and not repeat))):
        if x[a, 2] > 0.14:
            continue
        for b in range(a + round(0.32 * fps), min(len(x) - 1, a + round(0.72 * fps))):
            if x[b, 2] > 0.14 or x[b, 2] > min(x[b - 1, 2], x[b + 1, 2]) + 0.002:
                continue
            if min(d[a : b + 1]) < 0.52 or not np.all(st[a : b + 1] > 0) or max(x[a : b + 1, 2]) > 0.25:
                continue
            t = np.arange(a, b + 1)
            samples = obs[(obs[:, 0] > a) & (obs[:, 0] < b)]
            required = 3 if repeat else (4 if mirror else 5)
            if len(samples) < required:
                continue
            model = flight(x, a, b, 1, 0, fps)
            if model[:, 2].max() > arc['peak'] * 0.87:
                continue
            idx = samples[:, 0].astype(int) - a
            z = samples[:, 3] / factor
            err = abs(z - model[idx, 2])
            keep = err < 0.072
            picked = samples[keep]
            if len(np.unique(picked[:, 0])) < required or np.ptp(picked[:, 0]) < required - 1:
                continue
            if np.ptp(z[keep]) < 0.042 or np.median(err[keep]) > 0.044:
                continue
            if np.median(abs(z[keep] - x[idx[keep] + a, 2])) < 0.055:
                continue
            # A floor reflection reverses the ball height. Its centre
            # should project below the real centre on the vertical ray.
            lifted = lift(x[t], p[t], model[:, 2])
            virtual = lifted.copy()
            virtual[:, 2] *= -1
            if mirror:
                expected = project(p[t], virtual) - project(p[t], lifted)
                if np.median(norm(expected[idx[keep]] - picked[:, 1:3])) > 16:
                    continue
            # Keep the low-frequency horizontal path supported by the camera.
            # Smooth its ray intersections, regularising second derivatives.
            trend = gaussian_filter1d(lifted[:, :2], 1.65, axis=0, mode='nearest')
            model[1:-1, :2] = trend[1:-1] + np.linspace(x[a, :2] - trend[0], x[b, :2] - trend[-1], len(t))[1:-1]
            trial = smooth_track(model, st[t], p[t], u[t], fps, True)
            seen = (st[t] == 2) & np.isfinite(u[t]).all(1)
            pixel = norm(project(p[t], trial) - u[t])[seen]
            if len(pixel) < (2 if repeat else 3) or np.median(pixel) > 7 or max(pixel) > 17:
                continue
            if np.max(norm(np.diff(trial, axis=0))) * fps > 20:
                continue
            if np.min(np.diff(trial[:, 2], n=2)) * fps**2 < -17 or np.max(np.diff(trial[:, 2], n=2)) >= 0:
                continue
            score = float(keep.sum() - 25 * np.median(err[keep]))
            candidates.append(
                (
                    score,
                    trial,
                    dict(
                        kind='mirror' if mirror else 'shadow',
                        a=a,
                        b=b,
                        points=picked[:, :3].tolist(),
                        factor=float(factor),
                        peak=float(max(trial[:, 2])),
                        residual=float(np.median(err[keep])),
                    ),
                )
            )
    if candidates:
        _, trial, report = max(candidates, key=lambda row: row[0])
        return trial, report
    return None


def refine_light(x, st, p, u, d, fps, measure, arcs):
    y = x.copy()
    events = []
    shade = patch_observations(measure, False)
    mirror = patch_observations(measure, True)
    for i, arc in enumerate(arcs):
        if arc['kind'] == 'partial' and i + 1 < len(arcs) and arcs[i + 1]['kind'] == 'bounce':
            pair = fit_pair(x, st, p, u, fps, shade, arc, arcs[i + 1])
            if pair:
                y, report = pair
                events.append(report)
            continue
        if arc['kind'] != 'flight' or 'receive' in arc:
            continue
        for refl, measurements in [(False, shade), (True, mirror)]:
            extra = continuation(x, st, p, u, d, fps, measurements, arc, refl)
            if not extra:
                continue
            trial, report = extra
            y[report['a'] : report['b'] + 1] = trial
            events.append(report)
            if refl:
                second = continuation(x, st, p, u, d, fps, measurements, report, True, True)
                if second:
                    trial, report = second
                    y[report['a'] : report['b'] + 1] = trial
                    events.append(report)
            break
    return y, events


def ease_bounces(path, events, fps):
    """Match horizontal velocities through free bounces. Do not penalise
    the vertical impact, a new shot, or a redirect by a nearby player."""
    y = path.copy()
    for r in events:
        if r['kind'] == 'reacquired':
            joints = [r['b']]
        elif r['kind'] == 'shadow_pair':
            joints = []
        else:
            joints = [r['a'], r['b']]
        for i in joints:
            radius = round(fps * (0.36 if r['kind'] == 'reacquired' else 0.19))
            a = max(0, i - radius)
            b = min(len(y), i + radius + 1)
            q = y[a:b, :2]
            if len(q) < 6 or not np.isfinite(q).all():
                continue
            n = len(q)
            D = np.diff(np.eye(n), n=2, axis=0)
            reg = 38.0 if r['kind'] == 'reacquired' else 3.0
            mat = np.eye(n) + reg * D.T @ D
            mat[[1, n - 2], [1, n - 2]] += 40
            rhs = q.copy()
            rhs[[1, n - 2]] *= 41
            z = np.linalg.solve(mat[1:-1, 1:-1], rhs[1:-1] - mat[1:-1][:, [0, -1]] @ q[[0, -1]])
            delta = z - q[1:-1]
            cap = 0.24 if r['kind'] == 'reacquired' else 0.046
            q[1:-1] += delta * min(1.0, cap / max(1e-8, norm(delta).max()))
    return y

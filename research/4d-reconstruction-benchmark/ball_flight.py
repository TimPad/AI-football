"""Monocular ball trajectory refinement. Court coordinates X, Y, Z in metres, Z up."""

import numpy as np

RADIUS = 0.105
G = 9.81
LENGTH = 40.07
WIDTH = 19.79


def norm(x):
    return np.linalg.norm(x, axis=-1)


def project(P, x):
    p = (P[..., :3] @ x[..., None])[..., 0] + P[..., 3]
    return p[..., :2] / p[..., 2:]


def runs(valid):
    return np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)


def arrays(d, raw):
    f = d['frames']
    xyz = np.array([a.get('b') or [np.nan] * 3 for a in f], float)
    status = np.array([a['st'] for a in f])
    C = np.array(
        [np.array(m['K']).reshape(3, 3) @ np.column_stack([np.array(m['R']).reshape(3, 3), m['T']]) for m in d['meta']]
    )
    P = C[:, :, [0, 2, 1, 3]]
    uv = np.array([x.get('det') or [np.nan, np.nan] for x in raw['frames']], float)
    dist = np.full(len(f), np.inf)
    for i, frame in enumerate(f):
        if frame.get('people') and np.isfinite(xyz[i]).all():
            pts = np.asarray(frame['people'])[:, 3:].reshape(-1, 17, 3) / 1000
            dist[i] = norm(pts - xyz[i]).min()
    return xyz, status, P, uv, dist, d['fps']


def candidates(x, st, P, uv, dist, fps):
    """Fit the same endpoints to a rolling ball and a gravity-driven pass.
    For the flight, moving a point along the viewing ray changes its height
    without moving it in the image. Require a consistent arc on multiple hits.
    """
    inside = (x[:, 0] > 0.08) & (x[:, 0] < LENGTH - 0.08) & (x[:, 1] > -3) & (x[:, 1] < WIDTH + 2)
    low = inside & (x[:, 2] < 0.29) & (x[:, 2] >= 0.09) & (st > 0)
    hits = (st == 2) & np.isfinite(uv).all(1)
    origin = -np.linalg.solve(P[:, :, :3], P[:, :, 3:])[:, :, 0]
    low &= origin[:, 2] > 3
    windows = []
    for l, r in runs(low):
        a, b = np.triu_indices(r - l, k=max(8, int(np.ceil(0.4 * fps))))
        windows.append(np.c_[l + a, l + b][(b - a) <= 1.95 * fps])
    if not windows:
        return []
    a, b = np.concatenate(windows).T
    span = b - a
    delta = x[b, :2] - x[a, :2]
    length = norm(delta)
    good = (length > 2.5) & (length * fps > 3 * span) & (length * fps < 32 * span)
    for ends in [a, b]:
        good &= (x[ends, 1] > -0.2) & (x[ends, 1] < WIDTH + 0.2)
    a, b, span, delta, length = [t[good] for t in (a, b, span, delta, length)]
    if not len(a):
        return []
    idx = a[:, None] + np.rint(span[:, None] * np.linspace(0, 1, 13)).astype(int)
    u = ((idx - a[:, None]) / span[:, None])[..., None]
    tau = u * (1 - u)
    start = x[a, None, :]
    line = start + (x[b, None, :] - start) * u
    pos = x[idx]
    slope = (origin[idx, ..., :2] - pos[..., :2]) / (origin[idx, ..., 2:] - pos[..., 2:])
    base = pos[..., :2] + slope * (line[..., 2:] - pos[..., 2:]) - line[..., :2]
    lift = slope * (G * 0.5 * (span[:, None, None] / fps) ** 2 * tau)
    drag = -tau * delta[:, None, :]

    def dot(l, r):
        return (l * r).sum(axis=(1, 2))

    # Fit gravity multiplier and fractional horizontal deceleration.
    gg = dot(lift, lift) + 2
    gd = dot(lift, drag)
    dd = dot(drag, drag) + 1.2
    gy = -dot(lift, base) + 2 * 0.97
    dy = -dot(drag, base) + 1.2 * 0.08
    scale = (gy * dd - dy * gd) / (gg * dd - gd * gd)
    dec = (dy - gd * scale) / dd
    g = np.clip(scale, 0.84, 1.08)
    dec = np.clip(dec, 0, 0.26)
    err = base + lift * g[:, None, None] + drag * dec[:, None, None]
    flat = base + drag * np.clip(dy / dd, 0, 0.26)[:, None, None]
    rms = np.sqrt(dot(err, err) / len(u[0]))
    floor = np.sqrt(dot(flat, flat) / len(u[0]))
    crossing = np.abs(base[:, :, 0] * delta[:, None, 1] - base[:, :, 1] * delta[:, None, 0]).max(1) / length
    good = (
        (scale > 0.76)
        & (scale < 1.17)
        & (floor > 3 * rms)
        & (floor > 0.4)
        & (crossing > 0.36)
        & (rms < 0.17 + 0.019 * length)
    )
    result = []
    for j in np.flatnonzero(good):
        left, right = int(a[j]), int(b[j])
        ix = np.arange(left, right + 1)
        t = (ix - left) / span[j]
        seen = hits[ix]
        if (
            seen.sum() < max(6, len(t) * 0.32)
            or min(seen[t < 0.3].sum(), seen[t > 0.7].sum(), seen[(t >= 0.3) & (t <= 0.7)].sum()) < 1
        ):
            continue
        model = flight(x, left, right, g[j], dec[j], fps)
        roll = flight(x, left, right, 0, np.clip(dy[j] / dd[j], 0, 0.26), fps)
        e1 = norm(project(P[ix], model) - uv[ix])[seen]
        e0 = norm(project(P[ix], roll) - uv[ix])[seen]
        score = span[j] * (min(1, seen.mean() * 1.8)) ** 0.3 / (1 + rms[j] * 0.55 + np.median(e1) * 0.025)
        result.append(
            dict(
                a=left,
                b=right,
                gravity=float(g[j]),
                drag=float(dec[j]),
                n=int(seen.sum()),
                height=float(model[:, 2].max()),
                error=float(rms[j]),
                bend=float(crossing[j]),
                length=float(length[j]),
                hit=float(np.median(e1)),
                roll=float(np.median(e0)),
                p90=float(np.quantile(e1, 0.9)),
                score=float(score),
            )
        )
    return result


def flight(x, left, right, g, drag, fps):
    t = np.linspace(0, 1, right - left + 1)[:, None]
    u = t * (1 - t)
    v = x[right] - x[left]
    model = x[left] + t * v
    model[:, :2] += drag * u * v[:2]
    model[:, 2:] += (G * 0.5 * ((right - left) / fps) ** 2 * g) * u
    return model


def first_arc(x, st, P, uv, dist, fps):
    """Clip starts in midair. Demand a good fit, wide coverage and a projected
    track that would otherwise leave the court and reverse in open space."""
    if len(x) < 12 or st[0] == 0:
        return None
    o = -np.linalg.solve(P[:, :, :3], P[:, :, 3:])[:, :, 0]
    valid = (st > 0) & (x[:, 2] < 0.28) & (o[:, 2] > 3)
    if not valid[0]:
        return None
    stop = runs(valid)[0, 1]
    fits = []
    for b in range(int(0.55 * fps), min(stop, int(fps * 1.7))):
        q = x[: b + 1]
        over = np.maximum(-q[:, 0], q[:, 0] - LENGTH)
        if max(over) < 0.5 or over[-1] > -0.2 or x[b, 2] > 0.14:
            continue
        ok = (st[: b + 1] == 2) & np.isfinite(uv[: b + 1]).all(1)
        if ok.sum() < 0.65 * len(ok):
            continue
        t = np.linspace(0, 1, b + 1)[:, None]
        h = G * 0.5 * (b / fps) ** 2 * t * (1 - t)
        slope = (o[: b + 1, :2] - q[:, :2]) / (o[: b + 1, 2:] - q[:, 2:])

        def model(z, g, q=q, slope=slope, t=t, h=h):
            start = q[0, :2] + slope[0] * (z - q[0, 2])
            return np.c_[start + (q[-1, :2] - start) * (t + 0.06 * t * (1 - t)), (1 - t) * z + t * q[-1, 2] + h * g]

        def residual(z, g, q=q, slope=slope, model=model):
            m = model(z, g)
            return (q[:, :2] + (m[:, 2:] - q[:, 2:]) * slope - m[:, :2]).ravel()

        base = residual(0, 0)
        design = np.array([residual(1, 0) - base, residual(0, 1) - base]).T
        z, g = np.linalg.lstsq(np.vstack([design, [[0.2, 0], [0, 2]]]), np.r_[-base, 0.3, 1.94], rcond=None)[0]
        if not 0.28 < z < 4 or not 0.82 < g < 1.13:
            continue
        m = model(z, g)
        err = norm(project(P[: b + 1], m) - uv[: b + 1])[ok]
        if np.max(m[:, :2] - [LENGTH, WIDTH]) > 0 or np.min(m[:, :2]) < 0:
            continue
        if np.median(err) > 7 or np.quantile(err, 0.9) > 14 or norm(residual(z, g)) > 0.16 * np.sqrt(b):
            continue
        fits.append(
            dict(
                a=0,
                b=b,
                gravity=float(g),
                drag=0.06,
                start=m[0].tolist(),
                kind='partial',
                n=int(ok.sum()),
                hit=float(np.median(err)),
                score=float(b / (1 + 0.03 * np.median(err))),
            )
        )
    # A small secondary arc can disambiguate the first stroke of a
    # truncated track. Prefer a shared touchdown over a second reversal.
    for row in fits:
        hit = follow_up(x, st, P, uv, dist, fps, row)
        if hit:
            row['score'] *= 1.25
    return max(fits, key=lambda r: r['score'], default=None)


def follow_up(x, st, P, uv, dist, fps, prev):
    """Look for a lower, shorter hop after touchdown with compatible velocity."""
    a = prev['b']
    m = segment(x, prev, fps)
    v = (m[-1, :2] - m[-2, :2]) * fps
    fall = (m[-2, 2] - m[-1, 2]) * fps
    if fall < 1.7 or dist[a] < 0.5:
        return None
    fits = []
    for b in range(a + max(7, round(0.30 * fps)), min(len(x), a + 1 + int(1.7 * fall / G * fps))):
        ix = np.arange(a, b + 1)
        if min(st[ix]) < 1 or max(x[ix, 2]) > 0.25 or min(dist[ix[1:-2]]) < 0.36:
            break
        if x[b, 2] > 0.15:
            continue
        w = (x[b, :2] - x[a, :2]) * fps / (b - a)
        if prev['kind'] == 'partial':
            # Depth is weakly constrained before the initial bounce.
            if norm(w) > norm(v) or norm(w - v) > 4:
                continue
        elif norm(w) < 0.65 or norm(w - v) > max(1.85, 0.54 * norm(v)) or w @ v <= 0:
            continue
        ok = (st[ix] == 2) & np.isfinite(uv[ix]).all(1)
        if ok.sum() < max(5, len(ix) * 0.45) or not ok[len(ix) // 3 : 2 * len(ix) // 3].any():
            continue
        floor = flight(x, a, b, 0, 0.06, fps)
        flat = norm(project(P[ix], floor) - uv[ix])[ok]
        for g in [0.88, 0.96, 1.03]:
            air = flight(x, a, b, g, 0.06, fps)
            err = norm(project(P[ix], air) - uv[ix])[ok]
            if np.median(err) > 8 or np.quantile(err, 0.9) > 16:
                continue
            if np.median(err) > 0.46 * np.median(flat) or np.median(flat) < 9:
                continue
            fits.append(
                dict(
                    a=a,
                    b=b,
                    gravity=g,
                    drag=0.06,
                    kind='bounce',
                    n=int(ok.sum()),
                    hit=float(np.median(err)),
                    roll=float(np.median(flat)),
                    score=float((b - a) / (1 + 0.05 * np.median(err))),
                )
            )
    return max(fits, key=lambda r: r['score'], default=None)


def segment(x, row, fps):
    a, b = row['a'], row['b']
    path = flight(x, a, b, row['gravity'], row['drag'], fps)
    if 'start' in row:
        t = np.linspace(0, 1, b - a + 1)[:, None]
        shift = np.asarray(row['start']) - x[a]
        path += (1 - t) * shift
        path[:, :2] -= t * (1 - t) * row['drag'] * shift[:2]
    if 'receive' in row:
        copy = x.copy()
        copy[row['b']] = row['receive']
        return flight(copy, a, b, row['gravity'], row['drag'], fps)
    return path


def detect(x, st, P, uv, dist, fps):
    options = candidates(x, st, P, uv, dist, fps)
    # Prefer starts near a detected player over an arbitrary late launch.
    options.sort(key=lambda q: q['score'] + (1.2 if dist[q['a']] < 0.3 else 0), reverse=True)
    spans = []
    taken = np.zeros(len(x), bool)
    first = first_arc(x, st, P, uv, dist, fps)
    if first:
        spans.append(first)
        taken[: first['b']] = True
    for row in options:
        a, b = row['a'], row['b']
        if taken[a:b].any():
            continue
        # Absolute thresholds assume a 1920x1080 detection feed.
        if row['height'] < 0.46 or row['bend'] < 0.6 or row['length'] * fps / (b - a) < 4:
            continue
        if row['hit'] > min(10.5, 0.31 * row['roll']) or row['p90'] > 25:
            continue
        mid = round((b - a) * 0.30)
        if min(dist[a + mid : b - mid + 1]) < 0.3:
            continue
        sl = slice(a, b + 1)
        test = segment(x, row, fps)
        error = norm(project(P[sl], test) - uv[sl])
        original = norm(project(P[sl], x[sl]) - uv[sl])
        if np.nanmax((error - original)[st[sl] == 2]) > 20:
            continue
        row['kind'] = 'flight'
        spans.append(row)
        taken[a:b] = True
    for row in spans.copy():
        hop = follow_up(x, st, P, uv, dist, fps, row)
        if hop and not taken[hop['a'] : hop['b']].any():
            spans.append(hop)
            taken[hop['a'] : hop['b']] = True
    return sorted(spans, key=lambda r: r['a'])


def smooth_track(path, st, P, uv, fps, air):
    """Fixed-endpoint least squares. Balance measured pixels against a
    constant-acceleration flight or approximately constant-velocity roll.
    Outlying detections have bounded influence. No missing positions enter."""
    n = len(path)
    measured = (st == 2) & np.isfinite(uv).all(1)
    if n < 3:
        return path.copy()
    # Work in the three coordinates together: a change in depth and height
    # can preserve a measured point much better than independent XYZ filters.
    result = path.copy()
    D = np.diff(np.eye(n), n=2, axis=0)
    prior = path.copy()
    if air:
        sigma = np.array([0.12, 0.12, 0.06])
        acc = np.array([2.3, 2.3, 1.8])
    else:
        sigma = np.array([0.106, 0.106, 0.042])
        prior[:, 2] = RADIUS
        acc = np.array([4.5, 4.5, 10.0])
    curvature = np.kron(D[:, 1:-1].T @ D[:, 1:-1], np.diag((fps**2 / acc) ** 2))
    fixed = np.diff(path, n=2, axis=0) if air else np.zeros((n - 2, 3))
    # Boundary values remain the original contacts.
    target = fixed - D[:, [0, -1]] @ path[[0, -1]]
    rhs = (D[:, 1:-1].T @ target) * (fps**2 / acc) ** 2
    if not air:
        # Match the tangents at each locked boundary. A free endpoint
        # derivative can otherwise move a kink one frame away from a touch.
        for j in [0, n - 3]:
            ii = np.arange(j * 3, j * 3 + 2)
            weight = (fps / 0.095) ** 2
            curvature[ii, ii] += weight
            rhs[j, :2] += weight * path[j + 1, :2]
    idx = np.arange(3 * (n - 2)).reshape(-1, 3)
    for _ in range(3):
        pix = project(P, result)
        depth = (P[:, 2, :3] * result).sum(1) + P[:, 2, 3]
        jac = (P[:, :2, :3] - pix[:, :, None] * P[:, 2:3, :3]) / depth[:, None, None]
        diff = np.where(measured[:, None], uv - pix, 0)
        # Only measured points have image residuals. Priors cover dropouts.
        weight = np.where(measured, np.minimum(1, 10 / np.maximum(1, norm(diff))) / (1.3 if air else 0.92) ** 2, 0.0)
        jtw = jac.transpose(0, 2, 1) * weight[:, None, None]
        blocks = jtw @ jac + np.diag(1 / sigma**2)
        matrix = curvature.copy()
        matrix[idx[:, :, None], idx[:, None, :]] += blocks[1:-1]
        vec = prior / sigma**2 + ((jtw @ (diff[:, :, None] + jac @ result[:, :, None]))[:, :, 0])
        result[1:-1] = np.linalg.solve(matrix, (vec[1:-1] + rhs).ravel()).reshape(-1, 3)
        result[1:-1, 2] = np.maximum(result[1:-1, 2], RADIUS)
    return result


def low_ball(x, st):
    return (
        (st > 0)
        & (x[:, 0] > 0.25)
        & (x[:, 0] < LENGTH - 0.25)
        & (x[:, 1] > 0.10)
        & (x[:, 1] < WIDTH - 0.1)
        & (x[:, 2] < 0.235)
    )


def anchors(x, st, dist, fps):
    """Protect proximity to a player and persistent impulses even if the
    player track has dropped out. An isolated back-and-forth is not a kick."""
    low = low_ball(x, st)
    lock = (~low) | (dist < 0.43)
    for a, b in runs(low):
        lock[a] = lock[b - 1] = True
        t = np.arange(a + 1, b - 1)
        if not len(t):
            continue
        i = np.maximum(a, t - 3)
        j = np.minimum(b - 1, t + 3)
        pre = (x[t, :2] - x[i, :2]) * fps / (t - i)[:, None]
        post = (x[j, :2] - x[t, :2]) * fps / (j - t)[:, None]
        instant = (x[t + 1, :2] - 2 * x[t, :2] + x[t - 1, :2]) * fps
        dv = post - pre
        same = (instant * dv).sum(1) > 0.55 * norm(instant) * norm(dv)
        turn = (pre * post).sum(1) < 0.70 * norm(pre) * norm(post)
        kick = same & (norm(instant) > 1.05) & ((turn & (norm(dv) > 1.7)) | (norm(dv) > 5.5))
        lock[t[kick]] = True
    # Do not change the incoming or outgoing velocity at a protected
    # touch. This also covers a shot starting directly in front of goal.
    guarded = lock.copy()
    guarded[1:] |= lock[:-1]
    guarded[:-1] |= lock[1:]
    return guarded


def elevated_receive(x, st, P, uv, fps, row, people):
    """If the landing coincides with a gap at a player, test a higher
    receiving point. Only accept if this also removes a horizontal reversal
    and explains the observed flight at least as well as a low landing."""
    a, b = row['a'], row['b']
    if people is None or row['kind'] != 'flight' or st[b] != 1 or not len(people[b]):
        return None
    following = np.flatnonzero(st[b:] == 2)
    if not len(following) or not 4 <= following[0] <= 0.34 * fps:
        return None
    c = b + int(following[0])
    if not np.all(st[b:c] == 1) or np.max(x[b : c + 1, 2]) > 0.23:
        return None
    old = x[b, :2] - x[a, :2]
    after = x[c, :2] - x[b, :2]
    if after @ old > 0.48 * norm(after) * norm(old):
        return None
    origin = -np.linalg.solve(P[b, :, :3], P[b, :, 3])
    if origin[2] <= 3:
        return None
    sl = slice(a, b + 1)
    ok = (st[sl] == 2) & np.isfinite(uv[sl]).all(1)
    best = None
    for height in np.arange(0.45, 1.31, 0.05):
        end = x[b] + (origin - x[b]) * (height - x[b, 2]) / (origin[2] - x[b, 2])
        distance = norm(people[b] - end).min()
        if distance > 0.58:
            continue
        incoming = end[:2] - x[a, :2]
        outgoing = x[c, :2] - end[:2]
        if incoming @ outgoing < 0.45 * norm(incoming) * norm(outgoing):
            continue
        if norm(outgoing) / (c - b) > 1.05 * norm(incoming) / (b - a):
            continue
        track = x.copy()
        track[b] = end
        for g in [0.91, 0.95, 0.99, 1.03]:
            for drag in [0.03, 0.06, 0.09, 0.12, 0.15]:
                model = flight(track, a, b, g, drag, fps)
                error = norm(project(P[sl], model) - uv[sl])[ok]
                if np.median(error) > row['hit'] or np.quantile(error, 0.9) > 22:
                    continue
                landing = flight(track, b, c, 1, 0.04, fps)
                if landing[1, 2] > height or np.max(norm(np.diff(landing, axis=0))) * fps > 15:
                    continue
                score = np.median(error) + 6 * distance + 0.1 * np.quantile(error, 0.9)
                if best is None or score < best[0]:
                    best = (score, g, drag, model, landing)
    if not best:
        return None
    _, g, drag, model, landing = best
    row.update(gravity=g, drag=drag, receive=model[-1].tolist(), down=c)
    return model, landing


def refine(x, st, P, uv, dist, fps, people=None):
    if not (0 < len(x) == len(st) == len(P) == len(uv) == len(dist)) or fps <= 0:
        raise ValueError('Inconsistent ball sample clock')
    out = x.copy()
    arcs = detect(x, st, P, uv, dist, fps)
    lock = anchors(x, st, dist, fps)
    for r in arcs:
        sl = slice(r['a'], r['b'] + 1)
        lock[sl] = True
        path = segment(x, r, fps)
        nearby = any(r['b'] <= q['a'] <= r['b'] + 0.34 * fps for q in arcs)
        reception = None if nearby else elevated_receive(x, st, P, uv, fps, r, people)
        if reception:
            path, landing = reception
            tail = slice(r['b'], r['down'] + 1)
            out[tail] = landing
            lock[tail] = True
        out[sl] = smooth_track(path, st[sl], P[sl], uv[sl], fps, True)
        r['peak'] = float(out[sl, 2].max())
    for r in arcs:
        # Keep the transition at both ends independent of rolling filters.
        lock[max(0, r['a'] - 1) : min(len(lock), r.get('down', r['b']) + 2)] = True
    for i, j in runs(~lock):
        if j - i < 2:
            continue
        sl = slice(i - 1, j + 1)
        old = x[sl]
        trial = smooth_track(old, st[sl], P[sl], uv[sl], fps, False)
        # Refuse a new shortcut across a potential touch. Use one scale for
        # the whole segment so coordinate-wise clamping cannot create a kink.
        delta = norm(trial[:, :2] - old[:, :2])
        err0 = norm(project(P[sl], old) - uv[sl])
        err1 = norm(project(P[sl], trial) - uv[sl])
        seen = (st[sl] == 2) & np.isfinite(err0)
        added = (err1 - err0)[seen]
        gain = min(1.0, 0.24 / max(0.001, max(delta)), 3 / max(1.0, np.max(added, initial=0)))
        if np.max(delta) * gain < 0.01:
            continue
        smoothed = old + gain * (trial - old)
        original_steps = np.diff(old[:, :2], axis=0)
        new_steps = np.diff(smoothed[:, :2], axis=0)
        if np.any(
            (norm(original_steps) * fps > 1.2)
            & ((original_steps * new_steps).sum(1) < 0.25 * norm(original_steps) ** 2)
        ):
            continue
        # A local bend is only worth changing if acceleration falls.
        if norm(np.diff(smoothed[:, :2], n=2, axis=0)).mean() >= 0.87 * norm(np.diff(old[:, :2], n=2, axis=0)).mean():
            continue
        out[sl] = smoothed
    return out, arcs, lock

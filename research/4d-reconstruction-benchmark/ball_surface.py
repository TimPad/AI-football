"""Conservative triangle checks for a linearly interpolated, skinned boot relative to the ball."""

import numpy as np
from ball_flight import RADIUS, norm
from ball_sweep import chord
from kit_balance import shoe, surface_basis


def faces_for(mesh):
    raw = np.fromfile(mesh, '<f4').reshape(-1, 29)
    f = np.fromfile(mesh.with_name('faces.bin'), '<u2').reshape(-1, 3)
    result = []
    for sign in [1, -1]:
        subset = (sign * raw[:, 0] > 0) & (raw[:, 1] < 0.14)
        result.append((subset.cumsum() - 1)[f[subset[f].all(1)]])
    return result


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def closest(p):
    """Vector from the origin to the closest point of each triangle, including degenerate edges."""
    a, b, c = p.transpose(1, 0, 2)
    u = b - a
    v = c - a
    n = np.cross(u, v)
    den = dot(n, n)
    inside = (
        (den > 1.0e-24) & (dot(np.cross(a, b), n) >= 0) & (dot(np.cross(b, c), n) >= 0) & (dot(np.cross(c, a), n) >= 0)
    )
    out = n * (dot(n, a) / np.maximum(den, 1.0e-24))[:, None]
    q = p[~inside]
    d = q[:, [1, 2, 0]] - q
    phase = np.clip(-dot(q, d) / np.maximum(dot(d, d), 1.0e-24), 0.0, 1.0)
    z = q + phase[:, :, None] * d
    out[~inside] = z[np.arange(len(z)), dot(z, z).argmin(1)]
    return out


def swept(a, b, radius=RADIUS, precision=0.000002):
    """For each near triangle find a minimum to within precision (in metres).
    For every material point, squared distance at t is the interpolated squared
    distance minus t(1-t) times squared displacement. Its displacement is bounded
    by the largest of the three vertex displacements. Apply this bound recursively.
    """
    u, v = closest(a), closest(b)
    l, r = dot(u, u), dot(v, v)
    z = np.where((l < r)[:, None], u, v)
    best = np.minimum(l, r)
    time = (l >= r).astype(float)
    i = np.arange(len(a))
    t = np.zeros(len(a))
    dt = 1.0
    for _ in range(32):
        motion = dot(a - b, a - b).max(1)
        low = np.minimum(l, r) - 0.25 * motion
        use = low < np.maximum(0.0, np.minimum(np.sqrt(best[i]), radius) - precision) ** 2
        if not use.any():
            return np.sqrt(best) - RADIUS, time, z / np.sqrt(best[:, None]).clip(1.0e-12)
        i, a, b, l, r, t = [q[use] for q in (i, a, b, l, r, t)]
        dt *= 0.5
        mid = (a + b) * 0.5
        p = closest(mid)
        dist = dot(p, p)
        np.minimum.at(best, i, dist)
        ids = dist == best[i]
        time[i[ids]] = t[ids] + dt
        z[i[ids]] = p[ids]
        a, b = np.concatenate((a, mid)), np.concatenate((mid, b))
        l, r = np.r_[l, dist], np.r_[dist, r]
        i, t = np.r_[i, i], np.r_[t, t + dt]
    raise ValueError('Surface check did not converge')


def nearby(a, b, faces, margin):
    # Bound one moving boot by a sphere around its moving centroid.
    u = a.mean(1, keepdims=True)
    v = b.mean(1, keepdims=True)
    sz = np.maximum(dot(a - u, a - u).max(1), dot(b - v, b - v).max(1))
    take = np.flatnonzero(chord(u, v)[0] < np.sqrt(sz) + margin)
    # A swept triangle is contained in the six endpoints' bounding box.
    rows = []
    cols = []
    for first in range(0, len(take), 48):
        ix = take[first : first + 48]
        p, q = a[ix][:, faces], b[ix][:, faces]
        box = np.maximum(np.minimum(p, q).min(2), -np.maximum(p, q).max(2)).clip(0.0)
        j, k = np.nonzero(dot(box, box) <= (RADIUS + margin) ** 2)
        rows.extend(ix[j])
        cols.extend(k)
    return np.asarray(rows, int), np.asarray(cols, int)


def inspect(meta, skin, x, mesh, margin=0.0002):
    """Return one worst witness per near frame and adjacent interval, in viewer coordinates (Y up)."""
    lookup = {(t, k): i for i, (t, _, k, *_) in enumerate(meta)}
    t = meta[:, 0]
    observed = np.isfinite(x).all(1)[t]
    nxt = np.array([lookup.get((s + 1, k), -1) for s, _, k, *_ in meta])
    use = observed & (nxt >= 0) & observed[nxt]
    for side, (sole, faces) in enumerate(zip(surface_basis(mesh, height=0.14), faces_for(mesh), strict=True)):
        pts = np.flatnonzero(observed)
        for start in range(0, len(pts), 384):
            rows = pts[start : start + 384]
            a = x[t[rows], None] - shoe(skin[rows], sole).transpose(0, 2, 1)
            for moving in [False, True]:
                ii = rows[use[rows]] if moving else rows
                if not len(ii):
                    continue
                jj = nxt[ii] if moving else ii
                p = a[use[rows]] if moving else a
                q = x[t[jj], None] - shoe(skin[jj], sole).transpose(0, 2, 1) if moving else p
                row, col = nearby(p, q, faces, margin)
                if not len(row):
                    continue
                ma = p[row[:, None], faces[col]]
                mb = q[row[:, None], faces[col]]
                gap, phase, normal = swept(ma, mb, RADIUS + margin)
                for j in np.unique(row[gap <= margin]):
                    ids = np.flatnonzero(row == j)
                    k = ids[gap[ids].argmin()]
                    yield (t[ii[j]], meta[ii[j], 2], side, int(moving), gap[k], phase[k], normal[k])


def encoded_skin(q, model):
    """Match kit_pack.compress including rounding the pelvis proxy and matrix channels."""
    from kit_pack import kinematic_rows

    proxy = kinematic_rows(q, model)
    origin = (proxy[:, 21:24] + proxy[:, 24:27])[:, [0, 2, 1]] * 0.0005
    skin = (q[:, model.bones] @ model.inv).astype(float)
    skin[:, :, :, 3] -= origin[:, None]
    skin = np.rint(skin * 8192) / 8192.0
    skin[:, :, :, 3] += origin[:, None]
    return skin.astype('f')


def protect(meta, q, model, ball, mesh):
    """Take a small outward step at both ends of a risky interval. Recheck all neighbouring intervals."""
    skins = [encoded_skin(q, model), q.astype(float)[:, model.bones] @ model.inv]
    y = ball.copy()
    for _ in range(10):
        steps = {}
        for skin in skins:
            for t, _, _, moving, gap, _, normal in inspect(meta, skin, y[:, [0, 2, 1]], mesh, margin=0.00005):
                for i in range(t, t + moving + 1):
                    direction = normal[[0, 2, 1]]
                    if y[i, 2] <= RADIUS + 0.0003 and direction[2] < 0:
                        direction[2] = 0.0
                    d = (0.00016 - gap) * direction / max(dot(direction, direction), 0.01)
                    if i not in steps or norm(d) > norm(steps[i]):
                        steps[i] = d
        if not steps:
            return y
        for i, d in steps.items():
            y[i] = np.round(y[i] + d, 6)
            y[i, 2] = max(y[i, 2], RADIUS)
        if np.nanmax(norm(y - ball)) > 0.002:
            raise ValueError('Surface correction exceeds two millimetres')
    raise ValueError('Overlapping boot triangles after refinement')


def tighten(meta, w, q, model, x, y, mesh, events):
    """Where the nearest point moved onto an edge or face, preserve actual surface contact too."""
    if not events:
        return y
    soles = surface_basis(mesh, height=0.14)
    triangles = faces_for(mesh)
    result = y.copy()
    old, new = (encoded_skin(v, model) for v in (w.astype('f'), q))
    lookup = {(t, k): i for i, (t, _, k, *_) in enumerate(meta)}
    for e in events:
        t, side = e['frame'], e['side']
        i = lookup[t, e['track']]

        def distance(skin, ball, i=i, side=side, t=t):
            points = shoe(skin[i : i + 1], soles[side])[0].T
            vectors = closest(ball[t, [0, 2, 1]] - points[triangles[side]])
            length = norm(vectors)
            k = length.argmin()
            return length[k] - RADIUS, vectors[k, [0, 2, 1]] / max(length[k], 1.0e-9)

        before, _ = distance(old, x)
        gap, axis = distance(new, result)
        if gap >= before and gap > 0.00035:
            step = -axis
            if result[t, 2] <= RADIUS + 0.0003 and step[2] < 0:
                step[2] = 0.0
            delta = min(gap - 0.00035, gap - before + 0.00010)
            result[t] += step * min(0.001, delta / max(dot(step, step), 0.01))
            result[t, 2] = max(RADIUS, result[t, 2])
    return np.round(result, 6)

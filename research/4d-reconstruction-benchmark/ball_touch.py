"""Short, smooth adjustments anchored to the same contact times on the exported boot surface."""

import numpy as np
from ball_flight import RADIUS, runs
from ball_surface import closest, encoded_skin, faces_for, inspect
from kit_balance import shoe, surface_basis
from kit_motion import norm
from scipy.ndimage import maximum_filter1d
from scipy.optimize import LinearConstraint, minimize


def anchor(boot, point):
    vectors = closest(point - boot)
    lengths = norm(vectors)
    i = lengths.argmin()
    return (lengths[i] - RADIUS) * 1000, vectors[i] / max(lengths[i], 1.0e-10)


def support_plane(n, t, moving, gap, phase, normal, shift, margin):
    """The relative displacement at the closest subframe depends on both endpoints."""
    row = np.zeros((n, 3))
    for k, r in [(t, 1 - phase), (t + moving, phase)]:
        if 0 <= k < n:
            row[k] += normal * r
    if not row.any():
        return None
    return row.ravel(), np.sum(row * shift) + margin - gap * 1000


def energy(n, fps):
    # Penalize acceleration of the correction, with fixed samples outside the window.
    basis = np.pad(np.eye(n), ((2, 2), (0, 0)))
    d2 = np.diff(basis, n=2, axis=0)
    d1 = np.diff(basis, axis=0)
    return np.eye(n) * 0.21 + (0.4 * (fps / 25) ** 2) * (d1.T @ d1) + (fps / 25) ** 4 * (d2.T @ d2)


def solve(x, targets, fps, check):
    """Ball coordinates are Y up here. Optimisation variables are millimetres."""
    n = len(x)
    h = energy(n, fps)
    start = np.zeros_like(x)
    floor = (RADIUS - x[:, 1]) * 1000
    if floor.max() > 1.0e-4:
        raise ValueError('Ball already below the floor')
    bounds = np.tile([[-12.0, 12.0]], (n, 3, 1))
    bounds[:, 1, 0] = np.maximum(bounds[:, 1, 0], floor)

    def objective(flat):
        s = flat.reshape(n, 3)
        grad = h @ s
        loss = (grad * s).sum()
        for i, faces in targets:
            gap, normal = anchor(faces, x[i] + s[i] * 0.001)
            diff = gap - 0.205
            loss += 180 * diff**2
            grad[i] += 180 * diff * normal
        return loss * 0.5, grad.ravel()

    def improves(trial):
        return all(anchor(faces, trial[i])[0] < anchor(faces, x[i])[0] for i, faces in targets)

    cuts = []
    for _ in range(10):
        opt = ()
        if cuts:
            rows, lo = zip(*cuts, strict=True)
            opt = (LinearConstraint(np.array(rows), np.array(lo), np.inf),)
        sol = minimize(
            objective,
            start.ravel(),
            jac=True,
            method='SLSQP',
            bounds=bounds.reshape(-1, 2),
            constraints=opt,
            options={'maxiter': 80, 'ftol': 1.0e-8},
        )
        if not np.isfinite(sol.x).all():
            break
        start = sol.x.reshape(-1, 3)
        trial = np.round(x + 0.001 * start, 6)
        unsafe = check(trial)
        if not unsafe and improves(trial):
            return trial
        if not unsafe:
            break
        for case in unsafe:
            plane = support_plane(n, *case, (trial - x) * 1000, 0.113)
            if plane is not None:
                cuts.append(plane)
    for alpha in [0.75, 0.5, 0.25, 0.125, 0.0625]:
        trial = np.round(x + 0.001 * start * alpha, 6)
        if not check(trial) and improves(trial):
            return trial
    return x


def fit(meta, q, model, ball, mesh, events, locked, fps):
    if not events:
        return ball.copy()
    skin = encoded_skin(q, model)
    full = q.astype(float)[:, model.bones] @ model.inv
    soles = surface_basis(mesh, height=0.14)
    triangles = faces_for(mesh)
    lookup = {(t, k): i for i, (t, _, k, *_) in enumerate(meta)}
    x = ball[:, [0, 2, 1]].copy()
    selected = []
    active = np.zeros(len(x), bool)
    for e in events:
        t, side = e['frame'], e['side']
        i = lookup[t, e['track']]
        points = shoe(skin[i : i + 1], soles[side])[0].T
        selected.append((t, points[triangles[side]]))
        active[t] = True
    windows = maximum_filter1d(active, 9) & np.isfinite(x).all(1)
    windows[locked] = False

    def correct(a, b):
        ids = np.flatnonzero((meta[:, 0] >= a - 1) & (meta[:, 0] <= b))
        targets = [(t - a, f) for t, f in selected if a <= t < b]
        if not targets:
            return

        def violations(trial):
            work = x.copy()
            work[a:b] = trial
            problems = []
            for matrices in (skin, full):
                for t, _, _, moving, gap, phase, normal in inspect(
                    meta[ids], matrices[ids], work, mesh, margin=0.000075
                ):
                    if t + moving >= a and t < b:
                        problems.append((t - a, moving, gap, phase, normal))
            return problems

        x[a:b] = solve(x[a:b], targets, fps, violations)

    for a, b in runs(windows):
        correct(a, b)
    return x[:, [0, 2, 1]]


def refine(m, prev, w, ball, cam, fps, model, pair, mesh, history, limits):
    from ball_surface import protect
    from kit_touch_knee import recover

    q = recover(m, prev, w, ball[:, [0, 2, 1]], cam[:, :, [0, 2, 1, 3]], fps, model, pair, limits).astype('<f4')
    y = fit(m, q, model, ball, mesh, history['events'], history.get('height_prior', []), fps)
    return protect(m, q, model, y, mesh), q

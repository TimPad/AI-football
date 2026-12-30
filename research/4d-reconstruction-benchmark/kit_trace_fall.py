"""Refine the start of an airborne leg swing using timed ankle detections."""

import numpy as np
from kit_axis import limit
from kit_balance import shoe
from kit_brace_fall import seated
from kit_glide import proximity
from kit_motion import apply, norm, polar, ramp, spin, unit
from kit_pose_solver import cross_matrix, projection
from kit_relay import compatible
from kit_stride import logs


def fit_lift(w, cam, measured, weight, j, free, fps):
    from scipy.optimize import minimize

    if len(w) < 3 or not np.any(free):
        return w.copy()
    n = len(w)
    p = w[:, :, :, 3][:, [j + 2, j + 1, j]]
    v = np.diff(p, axis=1)
    orient = polar(w[:, [j + 2, j + 1], :, :3])
    _, image_j = projection(p[:, 1:], cam)
    scale = norm(image_j[:, 1, 1]).clip(10)
    r = np.tile(np.eye(3), (n, 2, 1, 1))
    basis = np.eye(9 * n).reshape(n, 3, 3, 9 * n) * free[:, None, None, None]
    offset = np.zeros((n, 3))
    rate = fps / 25
    for _ in range(38):
        gradient = cross_matrix(apply(r, v)) @ basis[:, 1:]
        jac = gradient.cumsum(1) + basis[:, :1]
        pos = offset[:, None] + p[:, :1] + apply(r, v).cumsum(1)
        delta = pos - p[:, 1:]
        uv, pr = projection(pos, cam)
        mat = np.eye(9 * n) * 14.0
        b = np.zeros(9 * n)

        def term(a, x, c):
            nonlocal mat, b
            block = a.reshape(-1, 9 * n)
            weighted = (a * c[..., None]).reshape(-1, 9 * n)
            mat += weighted.T @ block
            b -= weighted.T @ x.ravel()

        error = (uv[:, 1] - measured) / scale[:, None]
        term(pr[:, 1] @ jac[:, 1] / scale[:, None, None], error, weight[:, None])
        term(basis[:, 1:], logs(r), np.array(0.017))
        term(basis[:, 0], offset, np.array(2.5))
        term(np.diff(basis[:, 0], 2, axis=0), np.diff(offset, 2, axis=0), np.array(27.0 * rate**4))
        term(jac, delta, np.array([0.43, 0.06])[None, :, None])
        term(np.diff(basis[:, 1:], 2, axis=0), np.diff(logs(r), 2, axis=0), np.array(0.046 * rate**4))
        term(
            np.diff(jac, 2, axis=0),
            np.diff(delta + p[:, 1:] * np.array([0.82, 0.0])[None, :, None], 2, axis=0),
            np.array([14.0, 0.12])[None, :, None] * rate**4,
        )
        after = r @ orient
        turns = logs(after[1:] @ after[:-1].swapaxes(-1, -2))
        excess = norm(turns) - np.radians(27.075)
        bound = (unit(turns)[:, :, None] @ np.diff(basis[:, 1:], axis=0))[:, :, 0]
        active = np.repeat(free > 0, 9)
        c = bound.reshape(-1, n * 9)[:, active]
        ids = norm(c) > 0.001
        c = c[ids]
        d = excess.ravel()[ids]
        h = mat[active][:, active]
        g = b[active]

        def loss(u, h=h, g=g):
            return 0.5 * u @ h @ u - u @ g, h @ u - g

        opt = minimize(
            loss,
            np.zeros(len(g)),
            jac=True,
            method='SLSQP',
            constraints=[dict(type='ineq', fun=lambda x, c=c, d=d: -c @ x - d, jac=lambda x, c=c: -c)],
            options=dict(ftol=1.0e-9, maxiter=85),
        )
        if not np.isfinite(opt.x).all() or (not opt.success and np.any(c @ opt.x + d > 1.0e-4)):
            return w.copy()
        dx = np.zeros(9 * n)
        dx[active] = opt.x
        change = 0.62 * dx.reshape(n, 3, 3)
        r = spin(change[:, 1:]) @ r
        offset += change[:, 0]
    # Move the opposite leg via two-link IK to preserve the planted ankle.
    out = w.copy()
    from native_palm import place_elbow

    f = 6 - j
    out[:, :24, :, 3] += offset[:, None]
    place_elbow(out, (f + 2, f + 1, f), w[:, f, :, 3], w[:, f + 1, :, 3] - w[:, f + 2, :, 3])
    out[:, f - 1, :, 3] = w[:, f - 1, :, 3] + out[:, f, :, 3] - w[:, f, :, 3]
    out[:, [j + 2, j + 1], :, :3] = r @ w[:, [j + 2, j + 1], :, :3]
    change = (apply(r, v) - v).cumsum(1)
    out[:, j + 1, :, 3] += change[:, 0]
    out[:, j - 1 : j + 1, :, 3] += change[:, 1, None]
    return out


def recover(w, cam, fps, model, pair, mesh, ball, fit):
    for a, side in seated(w[:, :, :, 3], fps):
        j = 1 + 4 * side
        dist = proximity(w, ball, model, mesh)
        y = shoe(w[:, model.bones] @ model.inv, pair[side])[:, 1].min(1)
        xy, pr = projection(w[:, j, :, 3][:, None], cam)
        xy = xy[:, 0]
        scale = norm(pr[:, 0, 1]).clip(10)
        before = (np.arange(len(w)) - a) / fps
        speed = -np.gradient(xy[:, 1]) * fps / scale
        phase = (before > -0.35) & (before < 0.2) & (speed > 1.5) & (y > 0.046) & (dist[:, side] > 0.27)
        if not phase.any():
            continue
        uv = fit[:, 10 + side]
        residual = uv[:, :2] - xy
        # The previous solution can lead on the way up. Do not retard the
        # whole arc, or interpolate across a frame with no valid measurement.
        lead = residual[:, 1] / scale
        weight = ramp(0.23, 0.52, uv[:, 2]) * ramp(0.18, 0.085, norm(residual) / scale) * phase
        weight *= ramp(0.003, 0.035, lead)
        if not np.any(weight > 0.1):
            continue
        goal = np.where((weight > 0.02)[:, None], uv[:, :2], xy)
        cost = np.where(weight > 0.02, 174.0 * weight, 260000.0)
        ids = np.arange(max(0, a - round(0.41 * fps)), min(len(w), a + round(0.31 * fps)))
        phase = (
            (before > -0.35)
            & (before < 0.22)
            & (y > 0.046)
            & (dist[:, side] > 0.27)
            & (w[:, [8, 16], 1, 3].min(1) > 0.15)
        )
        if not (phase & (weight > 0.1)).any():
            continue
        free = phase.astype(float)
        result = w.copy()
        result[ids] = fit_lift(w[ids], cam[ids], goal[ids], cost[ids], j, free[ids], fps)
        limit(result, model, fps, dist, pinned=~phase)
        result[~phase] = w[~phase]
        new = shoe(result[:, model.bones] @ model.inv, pair[side])[:, 1].min(1)
        if np.any((new < 0.018) & phase) or not compatible(result, w, dist, ball, model, mesh):
            continue
        w = result
    return w

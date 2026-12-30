"""Smooth the knee path through a seated fall without moving the supporting hands."""

import numpy as np
from kit_balance import shoe
from kit_brace_fall import seated
from kit_glide import proximity
from kit_motion import apply, norm, polar, ramp, spin, unit
from kit_pose_solver import cross_matrix, projection
from kit_relay import compatible
from kit_stride import logs
from scipy.linalg import cho_factor, cho_solve


def bounded(a, b, c, ceiling):
    """Solve a small positive-definite system with linearized angle limits."""
    factor = cho_factor(a)
    x = cho_solve(factor, b)
    # Only the small set of saturated links belongs in the reduced system.
    active = []
    y = x
    for _ in range(32):
        violation = c @ y - ceiling
        if violation.max(initial=0.0) < 1.0e-7:
            break
        i = int(violation.argmax())
        if i in active:
            break
        active.append(i)
        while active:
            j = c[active]
            u = cho_solve(factor, j.T)
            forces = np.linalg.solve(j @ u + np.eye(len(j)) * 1.0e-10, j @ x - ceiling[active])
            if forces.min() >= 0:
                y = x - u @ forces
                break
            active.pop(int(forces.argmin()))
        if not active:
            break
    return y


def ease_leg(w, foot, cam, fps, freedom, anchor, rise):
    p = w[:, :, :, 3][:, [foot + 2, foot + 1, foot]]
    n = len(p)
    v = np.diff(p, axis=1)
    orient = polar(w[:, [foot + 2, foot + 1], :, :3])
    base, j = projection(p[:, 1:], cam)
    scale = norm(j[:, :, 1]).clip(10)
    r = np.tile(np.eye(3), (n, 2, 1, 1))
    all_axes = np.eye(9 * n).reshape(n, 3, 3, 9 * n) * freedom[:, None, None, None]
    basis = all_axes[:, 1:]
    move = rise * ramp(0.13, 0.25, w[:, [8, 16], 1, 3].min(1))
    root = all_axes[:, 0] * move[:, None, None]
    offset = np.zeros((n, 3))
    rate = fps / 25
    along = np.repeat(freedom > 0, 9)
    if not along.any():
        return w.copy()
    for _ in range(38):
        links = apply(r, v)
        jac = (cross_matrix(links) @ basis).cumsum(1) + root[:, None]
        pos = offset[:, None] + p[:, :1] + links.cumsum(1)
        delta = pos - p[:, 1:]
        uv, pr = projection(pos, cam)
        mat = np.eye(9 * n) * 14.0
        b = np.zeros(9 * n)

        def term(a, x, c):
            nonlocal mat, b
            block = a.reshape(-1, 9 * n)
            weighted = (a * np.asarray(c)[..., None]).reshape(-1, 9 * n)
            mat += weighted.T @ block
            b -= weighted.T @ x.ravel()

        error = (uv - base) / scale[:, :, None]
        visible = np.stack((np.full(n, 4.0), 5.0 + rise * 1.0e7), axis=1)
        term(pr @ jac / scale[:, :, None, None], error, visible[:, :, None])
        term(basis, logs(r), 0.17)
        term(root, offset, 10.0)
        term(np.diff(root, 2, axis=0), np.diff(offset, 2, axis=0), 19.0 * rate**4)
        term(jac, delta, np.array([2.0, 2.0])[None, :, None])
        term(jac[:, 1], delta[:, 1], anchor)
        term(np.diff(basis, 2, axis=0), np.diff(logs(r), 2, axis=0), 0.35 * rate**4)
        term(np.diff(jac, axis=0), np.diff(delta, axis=0), np.array([3.0, 5.0])[None, :, None] * rate**2)
        term(np.diff(jac, 3, axis=0), np.diff(pos, 3, axis=0), np.array([49.0, 0.0])[None, :, None] * rate**6)
        term(np.diff(jac, 2, axis=0), np.diff(pos, 2, axis=0), np.array([159.0, 5.0])[None, :, None] * rate**4)
        after = r @ orient
        turns = logs(after[1:] @ after[:-1].swapaxes(-1, -2))
        gap = np.radians(27.80) - norm(turns)
        bound = (unit(turns)[:, :, None] @ np.diff(basis, axis=0))[:, :, 0]
        c = bound.reshape(-1, 9 * n)[:, along]
        use = norm(c) > 0.0001
        dx = np.zeros(9 * n)
        dx[along] = bounded(mat[along][:, along], b[along], c[use], gap.ravel()[use])
        change = 0.36 * dx.reshape(n, 3, 3) * freedom[:, None, None]
        r = spin(change[:, 1:]) @ r
        offset += change[:, 0] * move[:, None]
    result = w.copy()
    if move.any():
        from native_palm import place_elbow

        result[:, :24, :, 3] += offset[:, None]
        j = 6 - foot
        place_elbow(result, (j + 2, j + 1, j), w[:, j, :, 3], w[:, j + 1, :, 3] - w[:, j + 2, :, 3])
        result[:, j - 1, :, 3] = w[:, j - 1, :, 3] + result[:, j, :, 3] - w[:, j, :, 3]
        result[move == 0, j - 1 : j + 3] = w[move == 0, j - 1 : j + 3]
    result[:, [foot + 2, foot + 1], :, :3] = r @ w[:, [foot + 2, foot + 1], :, :3]
    change = (apply(r, v) - v).cumsum(1)
    result[:, foot + 1, :, 3] += change[:, 0]
    result[:, foot - 1 : foot + 1, :, 3] += change[:, 1, None]
    return result


def cushion(w, cam, ball, fps, model, pair, mesh):
    result = w.copy()
    for a, side in seated(w[:, :, :, 3], fps):
        ids = np.arange(max(0, a - round(0.53 * fps)), min(len(w), a + round(0.70 * fps)))
        phase = (ids - a) / fps
        base = result[ids]
        dist = proximity(base, ball[ids], model, mesh)
        gate = ramp(-0.48, -0.26, phase) * ramp(0.64, 0.42, phase)
        gate[:2] = gate[-2:] = 0.0
        for s in (side, 1 - side):
            foot = 1 + 4 * s
            y = shoe(base[:, model.bones] @ model.inv, pair[s])[:, 1].min(1)
            from kit_stride import patch_data

            sole = shoe(base[:, model.bones] @ model.inv, pair[s])
            _, height, step = patch_data(sole)
            quiet = (height < 0.028) & (norm(step) * fps < 0.72)
            fixed = np.r_[quiet, False] | np.r_[False, quiet]
            weight = (fixed * 1.0e5)[:, None] + ramp(0.052, 0.026, y)[:, None] * np.array([3.0, 9.0e5, 3.0])
            guard = gate * ramp(0.26, 0.41, dist[:, s])
            lift = ramp(-0.32, -0.18, phase) * ramp(0.21, 0.04, phase) * (s == side)
            patch = ease_leg(base, foot, cam[ids], fps, guard, weight, lift)
            floor = shoe(patch[:, model.bones] @ model.inv, pair[s])[:, 1].min(1)
            # Skin weights at the heel also follow the shin. Correct the
            # contact surface itself, not just the ankle centre.
            if s != side:
                from kit_axis import reposition

                original = shoe(w[ids][:, model.bones] @ model.inv, pair[s])[:, 1].min(1)
                for _ in range(3):
                    dy = (original - floor) * ramp(0.065, 0.027, original)
                    if np.max(abs(dy)) < 0.00005:
                        break
                    reposition(patch, foot, dy[:, None] * np.array([0.0, 1.0, 0.0]))
                    floor = shoe(patch[:, model.bones] @ model.inv, pair[s])[:, 1].min(1)
            if np.any(floor < -0.0049) or not compatible(patch, base, dist, ball[ids], model, mesh):
                continue
            base = patch
        result[ids] = base
    return result

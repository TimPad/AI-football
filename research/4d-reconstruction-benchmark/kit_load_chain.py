"""Solve the loaded leg in joint space when a direct plant is out of reach."""

import numpy as np
from kit_load_fall import bounded
from kit_motion import XZ, apply, norm, polar, ramp, spin, unit
from kit_pose_solver import cross_matrix
from kit_stride import logs


def load_leg(w, j, i, step, quiet, ground, free, cloud, near, fps, rise=None):
    n = len(w)
    p = w[:, :, :, 3]
    nodes = [j + 2, j + 1, j]
    v = np.diff(p[:, nodes], axis=1)
    rot = polar(w[:, nodes[:2], :, :3])
    basis = np.eye(6 * n).reshape(n, 2, 3, 6 * n) * free[:, None, None, None]
    r = np.tile(np.eye(3), (n, 2, 1, 1))
    leg = p[:, nodes[1:]]
    toes = p[:, j - 1] - p[:, 5 - j]
    pad = np.minimum(norm(toes), 0.122)
    loading = rise is None
    if loading:
        rise = np.zeros(n)
    damp = fps / 25
    if len(near):
        gaps = norm(cloud).min(1)
    # Force horizontal constraints at existing plants and damp the unobserved
    # acceleration between them. The boot keeps its original pitch and yaw.
    aim = step * 0.22
    pressure = quiet * 1.2e5
    aim[i] = step[i] * (0.94 if loading else 0.28)
    pressure[i] = 1.7e5 if loading else 17.0
    for it in range(19):
        links = apply(r, v)
        jac = (cross_matrix(links) @ basis).cumsum(1)
        pos = p[:, j + 2, None] + links.cumsum(1)
        delta = pos - leg
        ankle = delta[:, 1]
        foot = jac[:, 1]
        a = np.eye(6 * n) * 6.0
        b = np.zeros(6 * n)

        def term(mat, res, weight):
            nonlocal a, b
            block = mat.reshape(-1, n * 6)
            lhs = (mat * np.asarray(weight)[..., None]).reshape(-1, n * 6)
            a += lhs.T @ block
            b -= lhs.T @ np.broadcast_to(res, mat.shape[:-1]).ravel()

        term(basis, logs(r), 0.14)
        term(jac, delta, np.array([7.5, 2.4])[None, :, None])
        term(np.diff(jac, axis=0), np.diff(delta, axis=0), 3.0 * damp**2)
        term(
            np.diff(jac, 2, axis=0),
            np.diff(delta + leg * 0.30, 2, axis=0),
            np.array([36.0, 5.0])[None, :, None] * damp**4,
        )
        term(np.diff(foot, axis=0), np.diff(ankle, axis=0) + aim, pressure[:, None] * XZ)
        term(foot[:, 1], ankle[:, 1] - rise, 3.0 + 4.0e4 * ramp(0.043, 0.023, ground))
        gap = toes + ankle
        z = norm(gap) - pad
        term((unit(gap)[:, None] @ foot)[:, 0], z, (z < 0.0) * 4.0e5)
        if len(near):
            xyz = cloud + ankle[near, None, :]
            vtx = xyz[np.arange(len(near)), norm(xyz).argmin(1)]
            gap = norm(vtx)
            lower = np.where(gaps >= 0.125, 0.123, np.minimum(0.104, gaps + 0.0015))
            upper = np.where(gaps < 0.12, 0.121, 2.0)
            error = gap - np.clip(gap, lower, upper)
            term((unit(vtx)[:, None] @ foot[near])[:, 0], error, 7.0e5 * (error != 0.0))
        # Project the incremental relative rotations onto a safe cone.
        current = r @ rot
        omega = logs(current[1:] @ current[:-1].swapaxes(-1, -2))
        c = (unit(omega)[:, :, None] @ np.diff(basis, axis=0))[:, :, 0]
        bounds = np.radians(27.5) - norm(omega)
        use = norm(c) > 0.0001
        dx = bounded(a, b, c[use], bounds[use]).reshape(n, 2, 3)
        dx *= min(0.52, 0.129 / max(1.0e-6, norm(dx).max()))
        r = spin(dx * free[:, None, None]) @ r
    out = w.copy()
    out[:, nodes[:2], :, :3] = r @ w[:, nodes[:2], :, :3]
    correction = (apply(r, v) - v).cumsum(1)
    out[:, j + 1, :, 3] += correction[:, 0]
    out[:, j - 1 : j + 1, :, 3] += correction[:, 1, None]
    return out

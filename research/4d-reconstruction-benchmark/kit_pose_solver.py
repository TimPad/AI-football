"""Fixed-length joint chains and a banded normal equation for motion fitting.

Each frame contributes 3 root offsets, 3 torso rotations and 2 tangent
directions per articulated bone. Differences couple at most three frames.
"""

import numpy as np
from kit_motion import apply, norm, spin, swing, unit
from scipy.linalg import solveh_banded

# Detector order, excluding the face. The four chains share a hip centre.
NODES = np.array([10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5])
ENDS = np.array([2, 3, 4, 5, 8, 9, 10, 11])
D = 22
EYE = np.eye(3)


def cross_matrix(v):
    """Jacobian of a point with respect to a small world-space rotation."""
    return np.cross(EYE, v[..., None, :]).swapaxes(-1, -2)


def tangent(v):
    z = unit(v)
    side = unit(np.cross(z, EYE[np.argmin(abs(z), axis=-1)]))
    return np.stack((side, np.cross(z, side)), axis=-1)


def jacobian(q):
    n = len(q)
    j = np.zeros((n, 12, 3, D))
    j[:, :, :, :3] = EYE
    j[:, [0, 1, 6, 7], :, 3:6] = cross_matrix(q[:, [0, 1, 6, 7]] - q[:, 6:8].mean(1, keepdims=True))
    for k, i in enumerate(ENDS):
        j[:, i] = j[:, i - 2]
        j[:, i, :, 6 + k * 2 : 8 + k * 2] = tangent(q[:, i] - q[:, i - 2])
    return j


def retract(q, step):
    """Update directions on the unit sphere; no stretch or change to bind weights."""
    centre = q[:, 6:8].mean(1)
    rot = spin(step[:, 3:6])
    result = centre[:, None] + step[:, None, :3] + (q - centre[:, None]) @ rot.swapaxes(1, 2)
    for k, i in enumerate(ENDS):
        v = q[:, i] - q[:, i - 2]
        d = apply(tangent(v), step[:, 6 + 2 * k : 8 + 2 * k])
        result[:, i] = result[:, i - 2] + unit(v + d) * norm(v)[:, None]
    return result, rot


def projection(q, cam):
    h = q @ cam[:, :, :3].swapaxes(1, 2) + cam[:, None, :, 3]
    xy = h[:, :, :2] / h[:, :, 2:]
    J = (cam[:, None, :2, :3] - xy[:, :, :, None] * cam[:, None, 2:3, :3]) / h[:, :, 2:, None]
    return xy, J


def product(j, r):
    return j.reshape(len(j), -1, D).swapaxes(1, 2) @ r.reshape(len(j), -1, D)


def rhs(j, r):
    return apply(j.reshape(len(j), -1, D).swapaxes(1, 2), r.reshape(len(j), -1))


def band_solve(diag, one, two, b):
    # Gauss-Newton normal matrix has only two neighbouring frame blocks.
    n, d = b.shape
    out = np.zeros((3 * d, n * d))
    for lag, x in enumerate((diag, one, two)):
        r, c = np.indices((d, d)).reshape(2, -1)
        if lag == 0:
            keep = r >= c
            r, c = r[keep], c[keep]
        out[lag * d + r - c, (np.arange(n - lag) * d)[:, None] + c] = x[:, r, c]
    return solveh_banded(out, b.ravel(), lower=True, overwrite_ab=True, check_finite=False).reshape(n, d)


def difference(diag, one, two, b, j, delta, weight, order):
    """Accumulate a first or second difference term without forming a dense matrix."""
    mult = (-1, 1) if order == 1 else (1, -2, 1)
    m = len(delta)
    for i, ai in enumerate(mult):
        ii = slice(i, i + m)
        a = j[ii]
        wj = a * weight[..., None]
        b[ii] -= ai * rhs(wj, delta)
        diag[ii] += ai * ai * product(wj, a)
        for k in range(i):
            block = one if i - k == 1 else two
            block[k : k + m] += ai * mult[k] * product(wj, j[k : k + m])


def rig(w, base, q, torso):
    out = w.copy()
    center = base[:, 6:8].mean(1)
    moved = q[:, 6:8].mean(1)
    delta = np.broadcast_to(torso[:, None], (len(w), 24, 3, 3)).copy()
    out[:, :24, :, 3] = (w[:, :24, :, 3] - center[:, None]) @ torso.swapaxes(1, 2) + moved[:, None]
    for end in ENDS:
        a, b = NODES[end - 2], NODES[end]
        delta[:, a] = swing(base[:, end] - base[:, end - 2], q[:, end] - q[:, end - 2])
        out[:, b, :, 3] = q[:, end]
    # Preserve wrist articulation, boot angle and roll about the toe.
    delta[:, [8, 16]] = delta[:, [9, 17]]
    delta[:, [0, 1, 4, 5]] = EYE
    for toe in [0, 4]:
        out[:, toe, :, 3] = out[:, toe + 1, :, 3] + (w[:, toe, :, 3] - w[:, toe + 1, :, 3])
    out[:, :24, :, :3] = delta @ w[:, :24, :, :3]
    return out

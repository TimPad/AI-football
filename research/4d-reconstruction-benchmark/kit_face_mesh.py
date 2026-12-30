"""Refine only the visible Man Base face in the existing 29-float skin buffer."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

# Symmetric section depths in the fitted rig's rest space, in mm.
# The orbital rim is separate from the eyelids. The nose is added below.
_SECTIONS = RectBivariateSpline(
    [1570, 1581, 1591, 1601, 1610, 1621, 1632, 1646, 1656, 1669, 1681, 1690, 1702, 1715, 1727],
    [0, 10, 20, 30, 40, 50, 60, 68],
    [
        [82, 79, 69, 46, 26, 15, 7, 3],
        [89, 88, 81, 69, 53, 28, 12, 4],
        [89, 87, 82, 72, 61, 44, 21, 5],
        [87, 86, 82, 74, 63, 48, 27, 6],
        [88, 87, 83, 74, 64, 50, 31, 9],
        [89, 87, 83, 75, 65, 52, 36, 13],
        [85, 83, 79, 73, 67, 56, 38, 19],
        [80, 78, 76, 74, 70, 62, 43, 22],
        [78, 76, 73, 71, 68, 61, 43, 22],
        [79, 74, 68, 65, 64, 59, 42, 22],
        [81, 79, 76, 74, 71, 64, 42, 23],
        [84, 83, 81, 79, 75, 65, 41, 23],
        [82, 82, 80, 76, 70, 59, 39, 23],
        [77, 76, 75, 71, 64, 53, 39, 23],
        [71, 70, 69, 65, 58, 50, 39, 24],
    ],
)


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def face_depth(x, y):
    """Continuous front surface in millimetres. Positive z points forward."""
    x = np.abs(x)
    z = _SECTIONS.ev(y, x)

    def fall(d, w):
        return np.exp(-np.square(d / w))

    # Eye globe, upper and lower lid rolls, and the crease of the upper lid.
    u = (x - 31.5) / 14.8
    line = 1668.7 + 1.25 * u
    v = y - line
    arc = np.clip(1 - u * u, 0, 1)
    top = 5.25 * arc * (1 - 0.12 * u)
    lower = -4.25 * arc * (1 + 0.18 * u)
    orbit = fall(u, 1.10) * fall(v, 10)
    z += 6.95 * orbit - 1.6 * fall(v - 9, 3.8) * fall(u, 1.1)
    lid = ramp(1.19, 0.81, abs(u))
    z += lid * (1.1 * fall(v - top - 1.2, 2.0) + 0.54 * fall(v - lower + 1.5, 2.6) - 0.76 * fall(v - top - 4.1, 2.2))
    z += 1.38 * fall(x - 29, 23) * fall(y - 1686, 6)
    # Tapered bridge, tip, columella, rounded alae and recessed nostrils.
    z += (
        (5.8 + 11.7 * ramp(1680, 1650, y))
        * fall(x, 8.6 + 1.35 * ramp(1665, 1642, y))
        * ramp(1690, 1670, y)
        * ramp(1628, 1643, y)
    )
    z += 5.15 * fall(x, 10.2) * fall(y - 1638.9, 10.5)
    z += 5.55 * fall(x, 4.6) * fall(y - 1633.5, 6.4)
    z += 9.0 * fall(x - 12.55, 5.4) * fall(y - 1637, 5.7)
    z -= 3.9 * fall(x - 8.6, 3.4) * fall(y - 1633.7 - 0.16 * (x - 8.6), 2.25)
    z -= 1.1 * fall(x - 18, 2.8) * fall(y - 1636, 6)
    z += 1.2 * fall(x - 4, 2.2) * fall(y - 1623, 6)
    # Mouth corners wrap around the muzzle. No baked shadow crossing the lips.
    line = 1609.8 - 0.9 * fall(x, 4.2) + 0.55 * fall(x - 8, 5) - 1.45 * (x / 24) ** 2
    z += fall(x, 19) * (3.1 * fall(y - line - 3.1, 3.1) + 4.0 * fall(y - line + 3.6, 3.65) - 1.4 * fall(y - line, 1.45))
    z -= 1.45 * fall(x - 23.5, 3.9) * fall(y - 1608, 3.8)
    z -= 1.35 * fall(x, 15) * fall(y - 1598, 3.5)
    return z


def influence(x, y, z):
    return ramp(32, 55, z) * ramp(64, 49, abs(x)) * ramp(1572, 1598, y) * ramp(1720, 1696, y)


def blend_rows(left, right):
    """Interpolate sparse skin weights by bone index, including UV seams."""
    rows = (left + right) * 0.5
    dense = np.zeros((len(rows), 24))
    for sample in (left, right):
        np.add.at(dense, (np.arange(len(rows))[:, None], sample[:, 9:13].astype(int)), sample[:, 13:17] * 0.5)
    joints = np.argsort(-dense, axis=1, kind='stable')[:, :4]
    w = np.take_along_axis(dense, joints, axis=1)
    rows[:, 9:13] = joints
    rows[:, 13:17] = w / np.sum(w, axis=1, keepdims=True)
    rows[:, 3:6] /= np.maximum(1e-9, np.linalg.norm(rows[:, 3:6], axis=1, keepdims=True))
    return rows


def split_edges(v, f):
    edges = np.stack((f, np.roll(f, -1, axis=1)), axis=2)
    edges = np.sort(edges.reshape(-1, 2), axis=1)
    unique, inverse = np.unique(edges, axis=0, return_inverse=True)
    ends = v[unique, :3] * 1000
    x, y, z = ends.mean(1).T
    region = (np.abs(x) < 60) & (z > 33) & (y > 1584) & (y < 1714)
    if not region.any():
        return v, f, False
    lengths = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    eye = np.hypot((abs(x) - 31.5) / 21, (y - 1668.7) / 13)
    nose = np.hypot(x / 21, (y - 1641) / 19)
    lip = np.hypot(x / 27, (y - 1609) / 11)
    target = np.minimum.reduce(
        [2.83 + 5.27 * ramp(0.68, 1.58, eye), 2.8 + 5.3 * ramp(0.67, 1.4, nose), 3.85 + 4.25 * ramp(0.73, 1.45, lip)]
    )
    which = np.flatnonzero(region & (lengths > target))
    if not len(which):
        return v, f, False
    ids = np.full(len(unique), -1)
    ids[which] = np.arange(len(which)) + len(v)
    i, j = unique[which].T
    vertices = np.concatenate((v, blend_rows(v[i], v[j])))
    mid = ids[inverse.reshape(-1, 3)]
    result = []
    # Rotate each triangle so a one-edge split starts at edge 0 and a
    # two-edge split uses edges 0 and 1. Neighbours share midpoints.
    code = (mid >= 0) @ np.array([1, 2, 4])
    result.extend(f[code == 0])
    for pattern, offset in [(1, 0), (2, 1), (4, 2), (3, 0), (6, 1), (5, 2), (7, 0)]:
        sel = code == pattern
        if not sel.any():
            continue
        a, b, c = np.roll(f[sel], -offset, axis=1).T
        ab, bc, ca = np.roll(mid[sel], -offset, axis=1).T
        if pattern in (1, 2, 4):
            pieces = [(a, ab, c), (ab, b, c)]
        elif pattern == 7:
            pieces = [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        else:
            shorter = np.linalg.norm(vertices[a, :3] - vertices[bc, :3], axis=1) < np.linalg.norm(
                vertices[ab, :3] - vertices[c, :3], axis=1
            )
            pieces = [(ab, b, bc), (a, ab, np.where(shorter, bc, c)), (np.where(shorter, a, ab), bc, c)]
        result.extend(np.column_stack(p) for p in pieces)
    return vertices, np.vstack(result), True


def refine(vertices, faces):
    v = vertices.astype(float)
    f = faces.astype(int)
    for _ in range(10):
        v, f, changed = split_edges(v, f)
        if not changed:
            break
    else:
        raise ValueError('Face refinement did not converge')
    x, y, z = v[:, :3].T * 1000
    factor = influence(x, y, z)
    sel = np.flatnonzero(factor > 0)
    x, y = x[sel], y[sel]
    a = factor[sel, None]
    v[sel, 2] += (face_depth(x, y) - z[sel]) * a[:, 0] * 0.001
    dx = face_depth(x + 0.3, y) - face_depth(x - 0.3, y)
    dy = face_depth(x, y + 0.3) - face_depth(x, y - 0.3)
    normal = np.column_stack([-dx, -dy, np.full(len(x), 0.6)])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    v[sel, 3:6] = (1 - a) * v[sel, 3:6] + a * normal
    v[sel, 3:6] /= np.linalg.norm(v[sel, 3:6], axis=1, keepdims=True)
    v[sel, 6:9] = (1 - a) * v[sel, 6:9] + a * [0.843, 0.621, 0.486]
    if len(v) > 65535 or not np.isfinite(v).all():
        raise ValueError('Invalid face mesh')
    return v.astype('<f4'), f.astype('<u2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error('Separate the reference from the candidate')
    v = np.fromfile(args.source / 'surface.bin', '<f4').reshape(-1, 29)
    f = np.fromfile(args.source / 'faces.bin', '<u2').reshape(-1, 3)
    new, tri = refine(v, f)
    args.out.mkdir(parents=True, exist_ok=True)
    new.tofile(args.out / 'surface.bin')
    tri.tofile(args.out / 'faces.bin')
    print(len(v), len(f), '->', len(new), len(tri))

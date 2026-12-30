"""A tapered Man Base mesh in the original bind pose. No change to motion or skin."""

import argparse
import copy
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from native_rig import DIGEST, Model
from scipy.interpolate import PchipInterpolator


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def profile(y, samples):
    table = np.array(samples)
    return PchipInterpolator(table[:, 0], table[:, 1:], axis=0)(y.clip(table[0, 0], table[-1, 0])).T


def taper(vertices, strength=1.0):
    """Continuous field in the source asset's Y-up mesh coordinates, in metres."""
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be in [0, 1]')
    x, y, z = np.asarray(vertices, float).T
    a = abs(x)
    # Width and depth reductions and the depth of the cross-section centre.
    # Preserve the fabric folds and keep the shoulder line wider than the waist.
    width, depth, cz = profile(
        y,
        [
            (0.55, 0.10, 0.12, -0.009),
            (0.72, 0.12, 0.145, -0.005),
            (0.85, 0.138, 0.15, -0.006),
            (0.96, 0.157, 0.18, -0.004),
            (1.075, 0.174, 0.204, 0.002),
            (1.15, 0.151, 0.183, -0.005),
            (1.235, 0.108, 0.151, -0.014),
            (1.32, 0.075, 0.14, -0.024),
            (1.40, 0.052, 0.128, -0.04),
            (1.46, 0.06, 0.114, -0.042),
            (1.51, 0.055, 0.077, -0.032),
            (1.56, 0, 0, -0.015),
        ],
    )
    dx = -a * width
    dz = -(z - cz) * depth
    # Narrow each leg around its own cross-section. Fade to a common volume
    # above the fork of the shorts. Do not shift the support or knee height.
    leg_x, leg_z, leg_width, leg_depth = profile(
        y,
        [
            (0.16, 0.16, -0.067, 0, 0),
            (0.235, 0.158, -0.07, 0.062, 0.064),
            (0.36, 0.15, -0.065, 0.105, 0.111),
            (0.49, 0.13, -0.031, 0.076, 0.085),
            (0.55, 0.122, -0.015, 0.088, 0.097),
            (0.61, 0.12, -0.005, 0.177, 0.167),
            (0.69, 0.111, -0.002, 0.177, 0.16),
            (0.81, 0.10, -0.005, 0.14, 0.14),
        ],
    )
    legs = 1 - ramp(y, 0.655, 0.84)
    dx += legs * (-(a - leg_x * ramp(a, 0, 0.052)) * leg_width - dx)
    dz += legs * (-(z - leg_z) * leg_depth - dz)
    # Separate the arm from the ribcage by the natural underarm gap in A pose.
    # The upper arm blends back into the shoulder cap. Keep fingers intact.
    ax, az, radius = profile(
        y,
        [
            (0.985, 0.47, 0.036, 0),
            (1.035, 0.42, 0.001, 0.076),
            (1.116, 0.366, -0.035, 0.137),
            (1.17, 0.337, -0.054, 0.129),
            (1.23, 0.292, -0.059, 0.161),
            (1.31, 0.255, -0.057, 0.172),
            (1.39, 0.21, -0.055, 0.128),
            (1.465, 0.186, -0.05, 0.072),
            (1.505, 0.18, -0.04, 0),
        ],
    )
    boundary = 0.205 + 0.095 * (1 - ramp(y, 1.00, 1.225))
    band = 0.031 + 0.065 * ramp(y, 1.19, 1.38)
    arm = ramp(a, boundary - band, boundary + band) * ramp(y, 0.695, 0.765) * (1 - ramp(y, 1.38, 1.5))
    cap = 0.006 * ramp(y, 1.20, 1.36)
    dx += arm * (-(a - ax) * radius - cap - dx)
    dz += arm * (-(z - az) * radius - dz)
    return np.column_stack((x + np.sign(x) * dx * strength, y, z + dz * strength))


def surface(points, normals, strength, mapping=taper):
    """Transport split vertex normals by the local inverse transpose, preserving UV seams."""
    v = np.asarray(points, float)
    eps = 1e-5

    def deform(p):
        return mapping(p, strength)

    out = deform(v)
    jacobian = np.stack([(deform(v + e) - deform(v - e)) / (2 * eps) for e in eps * np.eye(3)], axis=-1)
    determinant = np.linalg.det(jacobian)
    if not np.all(np.isfinite(determinant)) or determinant.min() <= 0:
        raise ValueError('Fold in rest-space shape')
    n = np.linalg.solve(jacobian.swapaxes(1, 2), normals[:, :, None])[:, :, 0]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    n[np.all(v == out, axis=1)] = normals[np.all(v == out, axis=1)]
    return out, n, determinant


def attributes(model, positions, normals):
    """Replace only the interleaved POSITION/NORMAL columns and their bounds."""
    header = copy.deepcopy(model.header)
    payload = bytearray(model.buffer)
    writable = copy.copy(model)
    writable.buffer = memoryview(payload)
    for name, data in [('POSITION', positions), ('NORMAL', normals)]:
        k = model.prim['attributes'][name]
        array = writable.access(k)
        array[:] = data
        for field in ('min', 'max'):
            if field in header['accessors'][k]:
                header['accessors'][k][field] = getattr(array, field)(axis=0).tolist()
    return header, payload


def encode(model, positions, normals):
    return pack_glb(*attributes(model, positions, normals))


def pack_glb(header, payload):
    meta = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode()
    meta += b' ' * (-len(meta) % 4)
    size = 28 + len(meta) + len(payload)
    return (
        struct.pack('<4sIII4s', b'glTF', 2, size, len(meta), b'JSON')
        + meta
        + struct.pack('<I4s', len(payload), b'BIN\0')
        + payload
    )


def check_skin(original, result):
    header, data = attributes(result, original.attrs['POSITION'], original.attrs['NORMAL'])
    if data != original.buffer or header != original.header:
        raise ValueError('Unexpected changes outside vertex positions/normals')
    for col in ('JOINTS_0', 'WEIGHTS_0', 'TEXCOORD_0'):
        if not np.array_equal(original.attrs[col], result.attrs[col]):
            raise ValueError(col)
    if not np.array_equal(original.inv, result.inv) or not np.array_equal(original.faces, result.faces):
        raise ValueError('Binding or topology changed')


def check(original, result):
    check_skin(original, result)
    p = original.attrs['POSITION']
    protected = (p[:, 1] <= 0.16) | (p[:, 1] >= 1.56) | ((abs(p[:, 0]) > 0.4) & (p[:, 1] < 0.985))
    if not np.array_equal(p[protected], result.attrs['POSITION'][protected]):
        raise ValueError('Head, feet or hands changed')


def measures(p, q):
    # Use the same vertices on each side of the comparison.
    x, y, _ = p.T
    result = {}
    for name, h, w in [
        ('shoulders', 1.398, 0.34),
        ('chest', 1.24, 0.19),
        ('waist', 1.075, 0.20),
        ('hip', 0.875, 0.23),
        ('shorts', 0.635, 0.245),
    ]:
        use = (abs(y - h) < 0.012) & (abs(x) < w)
        result[name] = [np.round(np.ptp(s[use], axis=0)[[0, 2]].astype(float) * 1000, 2).tolist() for s in (p, q)]
    return result


def build(src, dest, strength=1.0):
    if src.resolve() == dest.resolve():
        raise ValueError('Keep the original file')
    model = Model(src)
    if model.sha != DIGEST:
        raise ValueError('Only the known rigged Man Base asset is supported')
    points = model.attrs['POSITION']
    new, n, det = surface(points, model.attrs['NORMAL'], strength)
    binary = encode(model, new, n)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(binary)
    try:
        candidate = Model(tmp)
        check(model, candidate)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(
        sha256=candidate.sha,
        source=model.sha,
        strength=strength,
        det_range=[float(det.min()), float(det.max())],
        vertices=len(points),
        triangles=len(model.faces),
        bones=len(model.bones),
        width_depth_mm=measures(points, candidate.attrs['POSITION']),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--strength', type=float, default=1.0)
    args = cli.parse_args()
    print(json.dumps(build(args.source, args.output, args.strength), indent=2))

"""Regional proportions for the slim Man Base revision, in mesh space (metres)."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from native_lean import check_skin, encode, ramp, surface
from native_rig import Model

LEAN_SHA = '1dd9b8bd7684d0c6db7808b54e268f038b9531496c59b0ee776580021d4a38dc'


def proportions(vertices, strength=1.0):
    """Preserve crown height and the sole plane. Keep all four limb transitions smooth."""
    if not 0 <= strength <= 1:
        raise ValueError('Strength must be in [0, 1]')
    v = np.asarray(vertices, float)
    x, y, z = v.T
    a = abs(x)
    side = np.sign(x)
    # The face and hair scale as one piece around a point at crown height.
    # Fade into the throat below the chin and protect the trapezius laterally.
    jaw = ramp(y, 1.450, 1.540) * (1 - ramp(a, 0.067, 0.135))
    head = ramp(y, 1.530, 1.570)
    up = head + (1 - head) * jaw
    radius = head + (1 - head) * ramp(y, 1.451, 1.550) * (1 - ramp(a, 0.063, 0.133))
    offset = np.column_stack((-x * radius, (1.8 - y) * up, -(z + 0.009) * radius)) * 0.096
    # Taper about the actual wrist in the A pose. The two sides of the
    # supplied rig have slightly different wrist centres.
    hand = ramp(a, 0.292, 0.395) * (1 - ramp(y, 0.970, 1.051)) * ramp(y, 0.687, 0.760)
    origin = np.column_stack((side * 0.47375, 0.99125 - 0.00195 * side, 0.03735 + 0.00065 * side))
    offset -= 0.123 * hand[:, None] * (v - origin)
    # Shorten around the ankle, preserving plantar height. Scale both feet
    # symmetrically, including the heel, with a blend along the distal shin.
    foot = 1 - ramp(y, 0.085, 0.225)
    offset -= foot[:, None] * np.column_stack((0.104 * (x - side * 0.161), 0.055 * y, 0.104 * (z + 0.035)))
    return v + strength * offset


def check(original, result):
    check_skin(original, result)
    p = original.attrs['POSITION']
    q = result.attrs['POSITION']
    x, y, _ = p.T
    protected = (y >= 0.225) & (y <= 1.45) & ((abs(x) < 0.292) | (y > 1.051) | (y < 0.687))
    if not np.array_equal(p[protected], q[protected]):
        raise ValueError('Changes outside the intended regions')
    if not np.isfinite(q).all() or abs(np.ptp(p[:, 1]) - np.ptp(q[:, 1])) > 1.0e-6:
        raise ValueError('Unexpected height')


def measures(p, q):
    x, y, z = p.T
    jaw = np.flatnonzero((y > 1.515) & (z > 0.079) & (abs(x) < 0.022))
    chin = jaw[y[jaw].argmin()]
    # Stable vertex correspondences. Hand length uses the longest radius from
    # the wrist. Foot length follows the ground-plane long axis of each foot.
    out = {}
    for s, side in [(1, 'left'), (-1, 'right')]:
        wrist = np.array([s * 0.47375, 0.99125 - 0.00195 * s, 0.03735 + 0.00065 * s])
        fingers = (x * s > 0.41) & (y < 0.960)
        foot = (x * s > 0) & (y < 0.085)
        xy = p[foot][:, [0, 2]].astype(float)
        axis = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
        out['hand_' + side] = [np.linalg.norm(r[fingers] - wrist, axis=1).max() for r in (p, q)]
        out['foot_' + side] = [np.ptp(r[foot][:, [0, 2]] @ axis) for r in (p, q)]
        out['foot_width_' + side] = [np.ptp(r[foot][:, [0, 2]] @ np.array([-axis[1], axis[0]])) for r in (p, q)]
    out['head_height'] = [r[:, 1].max() - r[chin, 1] for r in (p, q)]
    out['head_width'] = [np.ptp(r[y > 1.6, 0]) for r in (p, q)]
    return {k: np.round(np.asarray(val, dtype=float) * 1000, 2).tolist() for k, val in out.items()}


def build(src, dest, strength=1.0):
    if src.resolve() == dest.resolve():
        raise ValueError('Keep the original file')
    model = Model(src)
    if model.sha != LEAN_SHA:
        raise ValueError('Expected the verified slim Man Base GLB')
    p = model.attrs['POSITION']
    positions, normals, dets = surface(p, model.attrs['NORMAL'], strength, proportions)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / 'model.glb'
        path.write_bytes(encode(model, positions, normals))
        candidate = Model(path)
        check(model, candidate)
        path.replace(dest)
    return dict(
        sha256=candidate.sha,
        source=model.sha,
        strength=strength,
        det_range=[float(dets.min()), float(dets.max())],
        bones=len(model.bones),
        measures_mm=measures(p, candidate.attrs['POSITION']),
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--strength', type=float, default=1.0)
    args = cli.parse_args()
    print(json.dumps(build(args.source, args.output, args.strength), indent=2))

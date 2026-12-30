"""Shorter arms for the calibrated Man Base. Rebind the four translated pivots only."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from native_lean import attributes, pack_glb, ramp, surface
from native_rig import Model
from native_series import save_matrices

BASE_SHA = 'c78448c115bff2450fb75828b442f4635d9fdd6502a06ffa9cdb62f3819c5737'
ARMS = ((10, 9, 8), (18, 17, 16))
REDUCTION = (0.06, 0.06)


def targets(w, strength=1.0):
    """Translations in the source coordinate frame. Keep flexion and hand size."""
    if not 0 <= strength <= 1.5:
        raise ValueError('Strength out of range')
    shifts = {}
    for s, e, h in ARMS:
        a, b, c = (w[..., j, :3, 3] for j in (s, e, h))
        shifts[e] = -strength * REDUCTION[0] * (b - a)
        shifts[h] = shifts[e] - strength * REDUCTION[1] * (c - b)
    return shifts


def shorter(w, strength=1.0):
    out = w.copy()
    for j, diff in targets(w, strength).items():
        out[..., j, :3, 3] += diff
    return out


def arm_field(world):
    """Distribute the shortening along the bone axes. Rigidly carry each palm."""
    origin = world[24, :3, 3]
    delta = targets(world)

    def move(points, strength):
        v = np.asarray(points, float)
        out = v.copy()
        for sign, (s, e, h) in zip((1, -1), ARMS, strict=True):
            use = (sign * v[:, 0] > 0.17) & (v[:, 1] > 0.62) & (v[:, 1] < 1.46)
            p = v[use]
            x, y = sign * p[:, 0], p[:, 1]
            a, b, c = (world[j, :3, 3] - origin for j in (s, e, h))

            def along(start, end, p=p):
                t = end - start
                return ((p - start) @ t) / (t @ t)

            upper = ramp(along(a, b), 0.065, 0.97) * ramp(x, 0.173, 0.255)
            fore = ramp(along(b, c), 0.02, 0.92) * ramp(x, 0.226, 0.32)
            palm = ramp(x, 0.363, 0.419) * (1 - ramp(y, 0.99, 1.055))
            upper += palm * (1 - upper)
            fore += palm * (1 - fore)
            lateral = ramp(x, 0.226, 0.32)
            gate = lateral + (1 - lateral) * ramp(y, 1.08, 1.20)
            out[use] += strength * gate[:, None] * (upper[:, None] * delta[e] + fore[:, None] * (delta[h] - delta[e]))
        return out

    return move


def translation_channels(header):
    seen = set()
    for clip in header['animations']:
        for channel in clip['channels']:
            target = channel['target']
            j = target['node']
            if target['path'] != 'translation' or j not in (8, 9, 16, 17):
                continue
            sampler = clip['samplers'][channel['sampler']]
            key = sampler['output']
            if key in seen or sampler.get('interpolation', 'LINEAR') != 'LINEAR':
                raise ValueError('Unexpected translation sampler')
            seen.add(key)
            yield j, key


def encode(base, strength):
    p, n, det = surface(base.attrs['POSITION'], base.attrs['NORMAL'], strength, arm_field(base.world))
    if det.max() > 1.4 or det.min() < 0.60:
        raise ValueError('Check continuity around cuffs and shoulders')
    header, payload = attributes(base, p, n)
    dest = copy.copy(base)
    dest.buffer = memoryview(payload)
    shifts = targets(base.world, strength)
    factors = {j: 1 - strength * REDUCTION[i] for s, e, h in ARMS for i, j in enumerate((e, h))}
    ibm = dest.access(header['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
    for j, d in shifts.items():
        node = header['nodes'][j]
        node['translation'] = (np.array(node['translation']) * factors[j]).tolist()
        # W' = T(d) W, so W' B' = W B at bind. Leave the old axis basis intact.
        k = base.bones.index(j)
        ibm[k, :3, 3] = base.inv[k, :3, 3] - np.linalg.solve(base.world[j, :3, :3], d)
    for j, key in translation_channels(header):
        dest.access(key)[:] = base.access(key).astype(float) * factors[j]
    return pack_glb(header, payload), [float(det.min()), float(det.max())]


def verify(base, model, strength):
    if model.bones != base.bones or model.name != base.name or model.parent != base.parent:
        raise ValueError('Unexpected hierarchy')
    if not np.allclose(model.world, shorter(base.world, strength), rtol=0, atol=2.0e-8):
        raise ValueError('Joint position')
    rest = base.world[base.bones] @ base.inv
    actual = model.world[model.bones] @ model.inv
    if not np.allclose(actual, rest, rtol=0, atol=2.0e-7):
        raise ValueError('Inverse bind is inconsistent')
    # Revert only permitted bytes. This includes checks on all weights, UVs,
    # textures, other tracks, triangle indices and unrelated transforms.
    header, payload = attributes(model, base.attrs['POSITION'], base.attrs['NORMAL'])
    test = copy.copy(model)
    test.buffer = memoryview(payload)
    for j, key in translation_channels(header):
        factor = 1 - strength * REDUCTION[int(j in (8, 16))]
        if not np.allclose(model.access(key), base.access(key) * factor, rtol=0, atol=5.0e-6):
            raise ValueError('Animation disagrees with skeleton')
        test.access(key)[:] = base.access(key)
    ib = header['skins'][0]['inverseBindMatrices']
    for j in targets(base.world):
        header['nodes'][j]['translation'] = base.nodes[j]['translation']
        k = base.bones.index(j)
        test.access(ib)[k, 12:15] = base.access(ib)[k, 12:15]
    if header != base.header or payload != base.buffer:
        raise ValueError('Unexpected edits')
    p = base.attrs['POSITION']
    q = model.attrs['POSITION']
    fixed = (abs(p[:, 0]) < 0.17) | ((abs(p[:, 0]) < 0.226) & (p[:, 1] < 1.08)) | (p[:, 1] < 0.62) | (p[:, 1] > 1.46)
    if not np.array_equal(q[fixed], p[fixed]):
        raise ValueError('Changed body')
    for s, j in [(1, 8), (-1, 16)]:
        use = (s * p[:, 0] > 0.42) & (p[:, 1] < 0.99)
        if not np.allclose(q[use] - p[use], targets(base.world, strength)[j], atol=1.0e-7, rtol=0):
            raise ValueError('Hand is not rigid')


def segments(w):
    return np.stack(
        [np.linalg.norm(np.diff(w[..., :3, 3][..., list(ids), :], axis=-2), axis=-1) for ids in ARMS], axis=-2
    )


def build(src, dest, strength=1.0):
    if src.resolve() == dest.resolve():
        raise ValueError('Keep the original file')
    base = Model(src)
    if base.sha != BASE_SHA:
        raise ValueError('Use the verified Man Base with adjusted head, hands and feet')
    binary, det = encode(base, strength)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / 'short.glb'
        path.write_bytes(binary)
        result = Model(path)
        verify(base, result, strength)
        path.replace(dest)
    return dict(
        sha256=result.sha,
        source=base.sha,
        strength=strength,
        det_range=det,
        lengths_mm=[(1000 * segments(m.world)).round(3).tolist() for m in (base, result)],
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--strength', type=float, default=1.0)
    cli.add_argument('--replays', action='store_true')
    args = cli.parse_args()
    print(json.dumps(build(args.source, args.output, args.strength), indent=2))
    if args.replays:
        for key in json.loads(Path('../kitlite/list.json').read_text()):
            pose = np.load(f'adjusted/{key}.npy')
            save_matrices('shorter', key, shorter(pose, args.strength))

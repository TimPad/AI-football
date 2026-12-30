"""Build a local Man Base candidate against the frozen replay player.

Run from private/restore. G is the local goal-replay output directory and R
the matching goal_replay source directory. No media are fetched or published.
"""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from observed_motion import fit_sleeves, restore

dest = Path('candidate')


def sources(name):
    G = Path(os.environ['G'])
    root = G / name / 'release'
    meta = json.loads((root / 'pack.json').read_text())
    return {
        f'{m[:2]}{j + 1}': (root / 'json/assets' / meta['name'] / m / f'{j + 1}.json', start)
        for m, r in meta['matches'].items()
        for j, start in enumerate(r['starts'])
    }


def poses(item, ids, n):
    with gzip.open(item[0]) as f:
        clip = json.load(f)
    rows = [(i, u) for i, fr in enumerate(clip['frames']) for u in fr['people']]
    if len(clip['frames']) != n or not np.array_equal([[i, u[0], u[1]] for i, u in rows], ids):
        raise ValueError(f'Unmatched frame or player in {item[0]}')
    return np.array([u[3:54] for i, u in rows], float).reshape(-1, 17, 3) * 0.001


def build(key, raw, gen, ref):
    data = json.loads(Path(f'data/{key}.js').read_text()[15:-2])
    n = len(data['frames'])
    with np.load(f'../worldfit/observed/{key}.npz') as det:
        ids = det['ids']
        valid = det['valid'] & ~det['rejected'][:, None]
    meta = np.array(json.loads(Path(f'baseline/{key}.json').read_text()))
    lookup = {(i, k): x for x, (i, k, *_) in enumerate(meta)}
    idx = np.array([lookup[i, k] for i, k, t in ids])
    if len(lookup) != len(meta) or len(idx) != len(set(idx)):
        raise ValueError(f'Duplicate player slots in {key}')
    info = json.loads(Path(f'../limits/source/{key}.json').read_text())['info']
    flags = {(i, k): bool(f) for i, k, a, t, f in info}
    protected = np.array([flags.get((i, k), True) for i, k, t in ids])
    if not raw[key][1] == gen[key][1] == ref[key][1]:
        raise ValueError(f'Time offset mismatch in {key}')
    src, step = (poses(v[key], ids, n) for v in (raw, gen))
    ball = np.array([f.get('b') or [np.nan] * 3 for f in data['frames']])[ids[:, 0]]
    p, gate = restore(src, step, ids, meta[idx, 2], valid, ball, data['fps'], protected)
    np.savez(dest / f'{key}.npz', idx=idx, p=p, gate=gate, src=src, protected=protected)
    idx.astype('<u4').tofile(dest / f'{key}.idx')
    fit_sleeves(p).astype('<f4').tofile(dest / f'{key}.pose')
    print(key, n, len(ids), len(meta) - len(ids), protected.sum(), (gate > 0).sum(), flush=True)


def hull(v):
    from scipy.spatial import ConvexHull

    x = v[:, :3].astype(float)
    return x[ConvexHull(x).vertices]


def joint(m, b, q):
    return m[:, b, :3, :3] @ q[b] + m[:, b, :3, 3]


def mat(rows):
    return rows[:, :640].reshape(-1, 40, 4, 4).transpose(0, 1, 3, 2)


def align(k, q, feet):
    z = np.load(f'candidate/{k}.npz')
    p = z['p'][:, :, [0, 2, 1]]
    a = np.fromfile(f'candidate/{k}.raw', '<f4').reshape(-1, 652)
    idx = z['idx']
    m = mat(a[idx])
    heights = []
    for s, b in enumerate([13, 16]):
        r = m[:, b, :3, :3]
        r[:, :, 2] /= np.maximum(1e-6, np.linalg.norm(r[:, :, 2], axis=1))[:, None]
        heights.append(-(r[:, 1, :] @ (hull(feet[s]) - q[b]).T).min(1))
    clearance = p[:, 11:13, 1] - np.stack(heights, axis=1)
    gap = np.maximum(0, clearance.min(1))
    # Adapt near-floor stances to Man Base soles. Preserve flight and toe roll.
    blend = np.clip((0.085 - gap) / 0.043, 0, 1)
    drop = gap * blend * blend * (3 - 2 * blend)
    for s, b in enumerate([13, 16]):
        # Align the ankle, preserving the rotation from the source foot. No length change of shoes.
        r = m[:, b, :3, :3]
        r[:, :, 2] /= np.maximum(1e-6, np.linalg.norm(r[:, :, 2], axis=1))[:, None]
        ankle = p[:, 11 + s].copy()
        height = -(r[:, 1, :] @ (hull(feet[s]) - q[b]).T).min(1)
        ankle[:, 1] = np.maximum(height, ankle[:, 1] - drop * np.clip((0.09 - clearance[:, s] + gap) / 0.08, 0, 1))
        m[:, b, :3, 3] = ankle - r @ q[b]
        m[:, 22 + s] = m[:, b]
        # Pin the shin's two ends; preserve the transported rotation of its cross section.
        delta = q[b] - q[b - 1]
        m[:, b - 1, :3, :3] += (
            delta[None, None, :] * (ankle - p[:, 9 + s] - m[:, b - 1, :3, :3] @ delta)[:, :, None] / (delta @ delta)
        )
        m[:, b - 1, :3, 3] = p[:, 9 + s] - m[:, b - 1, :3, :3] @ q[b - 1]
        if not np.allclose(joint(m, b, q), ankle, atol=5e-6):
            raise ValueError(f'Boot binding failed on {k}')
    mat(a)[idx] = m
    keep = idx[z['protected']]
    if len(keep):
        a[keep] = np.fromfile(f'baseline/{k}.bin', '<f4').reshape(-1, 652)[keep]
    a.tofile(f'candidate/{k}.bin')


def main(keys):
    G = Path(os.environ['G'])
    raw, gen, ref = map(sources, ['flight-stability', 'grounded-stride', 'roster57/site'])
    if not set(raw) == set(gen) == set(ref) or len(raw) != 57:
        raise ValueError('Replay sets differ')
    if not set(keys).issubset(raw):
        raise ValueError('Unknown key')
    keys = keys or list(raw)
    dest.mkdir(exist_ok=True)
    q = np.array(json.loads((G / 'event-review/release/work/rig.json').read_text())['rest'])
    v = np.fromfile('base.v', '<f4').reshape(-1, 19)
    feet = [v[(v[:, 1] < 0.108) & (sign * v[:, 0] > 0)] for sign in [1, -1]]
    for k in keys:
        build(k, raw, gen, ref)
    subprocess.run(['node', str(Path(__file__).with_name('observed_bind.mjs')), *keys], check=True)
    for k in keys:
        align(k, q, feet)


if __name__ == '__main__':
    os.umask(0o077)
    main(sys.argv[1:])

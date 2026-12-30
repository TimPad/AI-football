"""Paired replay inputs and frozen reference for the native Man Base rig.

Run from private/native-fit57. Inputs are read-only and use Three Y-up metres.
"""

import copy
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from native_rig import DIGEST, Model, Retarget

ROOT = Path('../restore')
PILOT = Path('../native-rig-pilot')


def read(f):
    return json.loads(Path(f).read_text())


@lru_cache(maxsize=1)
def assets():
    from scipy.spatial import ConvexHull

    q = np.array(read(Path(os.environ['G']) / 'event-review/release/work/rig.json')['rest'])
    g = Model('native.glb')
    if g.sha != DIGEST:
        raise ValueError('Different asset')
    v = np.fromfile('base.v', '<f4').reshape(-1, 19)
    shoes = [v[(v[:, 1] < 0.108) & (sign * v[:, 0] > 0), :3] for sign in [1, -1]]
    scale = float(v[:, 1].max() / np.ptp(g.skin(g.world)[:, 1]))
    ref = Retarget(g, scale, 0)
    # Convex hull support gives exactly the same plane distance as all sole vertices.
    ref.feet = [x[ConvexHull(x).vertices] for x in ref.feet]
    return q, g, shoes, scale, ref


def norm(x):
    return np.linalg.norm(x, axis=-1)


def groups(meta):
    return [np.flatnonzero((meta[:, 2:] == key).all(1)) for key in np.unique(meta[:, 2:], axis=0)]


def inputs(k):
    q, g, shoes, scale, ref = assets()
    meta = np.array(read(ROOT / f'baseline/{k}.json'))
    raw = np.fromfile(ROOT / f'candidate/{k}.bin', '<f4').reshape(-1, 652)
    assert len(raw) == len(meta) and len({(f, a, t) for f, l, a, t in meta}) == len(meta)
    old = raw[:, :640].reshape(-1, 40, 4, 4).transpose(0, 1, 3, 2)
    j = np.einsum('ntij,tj->nti', old[:, :, :3, :3], q) + old[:, :, :3, 3]
    obs = j[:, [4, 5, 8, 6, 9, 7, 10, 11, 14, 12, 15, 13, 16]].copy()
    obs[:, 0] += 0.119 * old[:, 4, :3, 1]
    obs[:, 3:7] += raw[:, 640:].reshape(-1, 4, 3)[:, [0, 2, 1, 3]]
    sole = np.stack([(old[:, b, 1, :3] @ shoes[i].T).min(1) + old[:, b, 1, 3] for i, b in enumerate([13, 16])], axis=1)
    return meta, obs, old, sole


def bias_for(obs, g, scale):
    height = np.median(norm(obs[:, 1:3].mean(1) - obs[:, 7:9].mean(1)))
    bias = (
        np.median(obs[:, 0, 1] - obs[:, 7:9, 1].mean(1))
        - (g.world[14, 1, 3] + 0.126 - g.world[[3, 7], 1, 3].mean()) * scale
    )
    return (bias + height - (g.world[[10, 18], 1, 3].mean() - g.world[[3, 7], 1, 3].mean()) * scale) / 3


def solve_track(solver, indices, meta, obs, old, sole):
    solver.prev = {}
    matrices = []
    previous = None
    for i in indices:
        if previous is not None and (meta[i, 0] != meta[previous, 0] + 1 or norm(obs[i, 7] - obs[previous, 7]) > 1):
            solver.prev = {}
        w, _ = solver.pose(obs[i], old[i], sole[i])
        matrices.append(w)
        previous = i
    return np.array(matrices)


def save_matrices(folder, k, w):
    if not np.isfinite(w).all():
        raise ValueError(f'Bad solution {k}')
    # Keep double precision for geometry validation. Render a float32 copy.
    np.save(Path(folder) / (k + '.npy'), w)
    w[:, :, :3, :].astype('<f4').tofile(Path(folder) / (k + '.bin'))


def before(k):
    t = time.monotonic()
    _, g, _, scale, ref = assets()
    meta, obs, old, sole = inputs(k)
    w = np.empty((len(meta), 26, 4, 4))
    for ix in groups(meta):
        obj = copy.copy(ref)
        obj.root_bias = bias_for(obs[ix], g, scale)
        w[ix] = solve_track(obj, ix, meta, obs, old, sole)
    if k == 'd714':
        # The published excerpt is the exact reference, including its initial roll.
        z = np.load(PILOT / 'frozen.npz')
        ix = (meta[:, 0] >= 35) & (meta[:, 0] < 135) & (meta[:, 1] == 3)
        assert np.array_equal(obs[ix], z['obs']) and np.array_equal(old[ix], z['old'])
        w[ix] = z['world']
    save_matrices('before', k, w)
    return k, len(meta), round(time.monotonic() - t, 2)


def run(fn):
    keys = sorted(read('../kitlite/list.json'), key=lambda k: (k != 'd714', k[:2], int(k[2:])))
    keys = sys.argv[1:] or keys
    if len(keys) == 1:
        print(*fn(keys[0]))
        return
    with get_context('spawn').Pool(int(os.environ.get('NJOBS', 5))) as pool:
        for record in pool.imap_unordered(fn, keys):
            print(*record, flush=True)


if __name__ == '__main__':
    run(before)

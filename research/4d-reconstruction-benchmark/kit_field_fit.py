"""Fit all continuous track intervals in a scene, keeping separate restoration points."""

import json

import numpy as np
from kit_balance import assets
from kit_direction import evidence, optimize, pathway
from kit_motion import UP, dot, read, segments, unit


def scene(local, base, work, k):
    src = local / 'shadow57'
    meta = np.array(read(src / f'meta/{k}.json'))
    w = np.fromfile(base / f'{k}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
    data = json.loads((src / f'data/{k}.js').read_bytes()[15:-2])
    ball = np.array([r.get('b') or [100, 100, 100] for r in data['frames']], float)[:, [0, 2, 1]]
    override = base / f'{k}.ball.json'
    if override.exists():
        for i, v in read(override).items():
            ball[int(i)] = np.array(v)[[0, 2, 1]]
    with np.load(work / 'obs' / f'{k}.npz') as det:
        assert np.array_equal(det['meta'], meta)
        cam = det['cam']
        samples = det['fit'].astype(float)
    return meta, w, cam, samples, ball[meta[:, 0]], data['fps']


def blocks(m, w, cam, samples, fps):
    for track in segments(m, w):
        p = w[track, :, :, 3]
        valid = (p[:, 23, 1] > 0.76) & (p[:, 14, 1] - p[:, 23, 1] > 0.35)
        for a, b in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
            ids = track[a:b]
            if len(ids) < 8:
                continue
            _, _, right, front, trust, rows, weights = evidence(w[ids], cam[ids], samples[:, ids])
            if np.mean(trust[:, 5:17] > 0.2) < 0.18:
                continue
            y = pathway(front, rows, weights, fps)
            old = dot(unit(np.cross(w[ids, 3, :, 3] - w[ids, 7, :, 3], UP)), right)
            active = (old * np.sin(y - front) < -0.1) & (weights[:, 2:].sum(1) > 1.4)
            count = int(active.sum())
            yield ids, count


def start(local, base, work, mesh, k):
    model, pair, _ = assets(local, mesh)
    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    path = work / 'work' / f'{k}.npz'
    if path.exists():
        return
    state = np.zeros((len(w), 36))
    groups = []
    for ids, count in blocks(m, w, cam, samples, fps):
        n = 185 if count >= 0.20 * len(ids) else (94 if count >= 4 else 54)
        seed = optimize(w[ids], model, pair, cam[ids], samples[:, ids], ball[ids], fps, iterations=n, initial_only=True)
        state[ids] = seed.reshape(-1, 36)
        groups.append([ids[0], len(ids), count, n])
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f, state=state, groups=np.array(groups))
    path.with_suffix('.tmp').replace(path)
    print(k, len(groups), len(w), sum(x[1] for x in groups), flush=True)

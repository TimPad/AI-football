"""Freeze restore, solve the unmodified author's armature, then export for the pilot renderer.

Run from the private/native-rig-pilot workspace with G set to goal-replay.
The existing local Man Base and the restored motion must already be available.
"""

import json
import os
from pathlib import Path

import numpy as np
from native_rig import DIGEST, Model, Retarget, continuous


def build():
    root = Path('../restore')
    G = Path(os.environ['G'])
    data = json.loads((root / 'data/d714.js').read_text()[15:-2])
    meta = np.array(json.loads((root / 'baseline/d714.json').read_text()))
    ix = (meta[:, 0] >= 35) & (meta[:, 0] < 135) & (meta[:, 1] == 3)
    assert np.array_equal(meta[ix, 0], np.arange(35, 135))
    release = np.fromfile(root / 'candidate/d714.bin', '<f4').reshape(-1, 652)[ix]
    assert release.shape == (100, 652) and not release[:, 640:].any()
    z = np.load(root / 'candidate/d714.npz')
    assert not z['gate'][ix[z['idx']]].any()
    old = release[:, :640].reshape(-1, 40, 4, 4).transpose(0, 1, 3, 2)
    q = np.array(json.loads((G / 'event-review/release/work/rig.json').read_text())['rest'])
    j = np.einsum('ntij,tj->nti', old[:, :, :3, :3], q) + old[:, :, :3, 3]
    obs = j[:, [4, 5, 8, 6, 9, 7, 10, 11, 14, 12, 15, 13, 16]].copy()
    obs[:, 0] += 0.119 * old[:, 4, :3, 1]
    v = np.fromfile('base.v', '<f4').reshape(-1, 19)
    shoe = [v[(v[:, 1] < 0.108) & (sign * v[:, 0] > 0), :3] for sign in [1, -1]]
    sole = np.stack([(old[:, b, 1, :3] @ shoe[i].T).min(1) + old[:, b, 1, 3] for i, b in enumerate([13, 16])], axis=1)
    g = Model('native.glb')
    assert g.sha == DIGEST and len(g.bones) == 24 and g.size == 11354468

    scene = g.skin(g.world)
    scale = float(v[:, 1].max() / np.ptp(scene[:, 1]))
    height = np.median(np.linalg.norm(obs[:, 1:3].mean(1) - obs[:, 7:9].mean(1), axis=1))
    bias = (
        np.median(obs[:, 0, 1] - obs[:, 7:9, 1].mean(1))
        - (g.world[14, 1, 3] + 0.126 - g.world[[3, 7], 1, 3].mean()) * scale
    )
    bias = (bias + height - (g.world[[10, 18], 1, 3].mean() - g.world[[3, 7], 1, 3].mean()) * scale) / 3
    target = Retarget(g, scale, bias)
    w, qq = map(np.array, zip(*[target.pose(a, b, c) for a, b, c in zip(obs, old, sole, strict=True)]))
    qq = continuous(qq)
    out = {
        'scale': scale,
        'joints': g.name,
        'armature': w[:, 25, :3, 3].tolist(),
        'quaternion': qq.tolist(),
        'target': obs.tolist(),
        'positions': w[:, :, :3, 3].tolist(),
        'frames': list(range(35, 135)),
        'pts': [x['pts'] for x in data['meta'][35:135]],
        'ball': [f.get('b') for f in data['frames'][35:135]],
    }
    Path('retarget.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False))
    Path('clip.json').write_text(json.dumps(data, separators=(',', ':')))
    release.tofile('frozen.bin')
    np.savez('frozen.npz', obs=obs, old=old, world=w, quat=qq, sole=sole, scale=scale, bias=bias)


if __name__ == '__main__':
    os.umask(0o077)
    build()

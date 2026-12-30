"""Recover original 23 landmarks by exact detection correspondence for all players."""

from pathlib import Path

import numpy as np
from kit_look import image_basis
from kit_motion import norm, read, segments


def detected(local, archive, key, m, w):
    src = Path(archive[key][0])
    with np.load(src.with_name(src.name[3:])) as d:
        table = {p[[0, 5, 6], :2].astype('<f4').tobytes(): p[:23] for p in d['kp'] if p[0, 2] > 0}
    ids = np.load(local / f'restore/candidate/{key}.npz')['idx']
    uv = np.zeros((len(m), 23, 3))
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        assert np.array_equal(det['ids'][:, :2], m[ids, :2])
        cam = det['P'][m[:, 0]]
        for i, p, reject, valid in zip(ids, det['uv'], det['rejected'], det['valid'], strict=True):
            if reject or p[0, 2] <= 0:
                continue
            val = table.get(p[:3, :2].astype('<f4').tobytes())
            if val is not None:
                uv[i] = val
                uv[i, 5:17, 2] *= np.where(valid[1:13], 1, 0.44)
    center, jac = image_basis(cam, w[:, 23, :, 3])
    scale = norm(jac[:, 1]).clip(10)
    path = local / f'look57/kinetic/observations/{key}.npz'
    if path.exists():
        with np.load(path) as extra:
            ix = extra['idx']
            p = extra['uv']
            ok = (norm(p[:, 11:13, :2].mean(1) - center[ix]) < scale[ix] * 0.29) & (p[:, 11:13, 2].min(1) > 0.55)
            take = (uv[ix, :17, 2] < 0.15) & (p[:, :, 2] > 0.5) & ok[:, None]
            uv[ix, :17] = np.where(take[:, :, None], p, uv[ix, :17])
    return cam, uv


def bridge(obs, xy, scale, fps):
    """Fill small internal gaps relative to the moving camera. No extra labels."""
    result = obs.copy()
    delta = (obs[:, :, :2] - xy[:, None]) / scale[:, None, None]
    for j in range(23):
        valid = np.flatnonzero(obs[:, j, 2] > 0.23)
        if len(valid) < 2:
            continue
        miss = np.flatnonzero(obs[:, j, 2] <= 0.23)
        k = np.searchsorted(valid, miss)
        keep = (k > 0) & (k < len(valid))
        miss, k = miss[keep], k[keep]
        l, r = valid[k - 1], valid[k]
        good = (r - l <= max(6, round(0.23 * fps))) & (norm(delta[l, j] - delta[r, j]) < 0.82)
        l, r, t = l[good], r[good], miss[good]
        frac = (t - l) / (r - l)
        result[t, j, :2] = xy[t] + scale[t, None] * (delta[l, j] * (1 - frac[:, None]) + delta[r, j] * frac[:, None])
        result[t, j, 2] = 0.79 * np.minimum(obs[l, j, 2], obs[r, j, 2])
    return result


def prepare(local, raw, archive, key, fps, dense=None):
    m = np.array(read(local / f'shadow57/meta/{key}.json'))
    w = np.fromfile(raw / f'{key}.bin', '<f4').reshape(-1, 26, 3, 4).astype(float)
    cam, uv = detected(local, archive, key, m, w)
    center, jac = image_basis(cam, w[:, 23, :, 3])
    samples = np.repeat(uv[None], 3, axis=0)
    # Hold out before bridging. No fitted or filled labels enter the evaluation set.
    samples[:, m[:, 0] % 5 == 0] = 0
    for g in segments(m, w):
        samples[:, g] = bridge(samples[0, g], center[g], norm(jac[g, 1]).clip(10), fps)
    if dense is not None:
        with np.load(dense) as d:
            ii = d['idx']
            assert np.array_equal(m[ii, 0], d['frames']) and len(set(m[ii, 2])) == 1
            if 'scene' in d and d['scene'].item() != key:
                raise ValueError('Wrong scene')
            samples[:, ii] = d['uv']
    samples[:, m[:, 0] % 5 == 0] = 0
    return dict(cam=cam, uv=uv, fit=samples.astype('f'), meta=m)

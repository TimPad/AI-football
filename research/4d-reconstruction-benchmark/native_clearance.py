"""Calibrated rig clearance in metres. Only rigid pose adjustments are allowed here."""

import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from native_series import assets, inputs, norm, run, save_matrices
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def feet():
    _, g, _, _, _ = assets()
    return foot_geometry(g)


def foot_geometry(g, reference=None):
    rest = g.skin(g.world) if reference is None else reference
    data = []
    for sign in [1, -1]:
        idx = np.flatnonzero((rest[:, 0] * sign > 0) & (rest[:, 1] < 0.145))
        v = np.column_stack([g.attrs['POSITION'][idx], np.ones(len(idx))])
        parts = []
        for j, k in enumerate(g.bones):
            weight = np.sum((g.j[idx] == j) * g.w[idx], axis=1)
            if np.any(weight):
                parts.append((k, (v @ g.inv[j].T) * weight[:, None]))
        # The renderer uses the original (slightly non-unit) weight sums.
        parts.append((24, np.column_stack([np.zeros((len(idx), 3)), 1 - g.w[idx].sum(1)])))
        data.append(([k for k, _ in parts], np.hstack([p for _, p in parts]).T.copy()))
    return data


def floor(world, clouds=None):
    h = []
    for bones, points in feet() if clouds is None else clouds:
        plane = world[:, bones][:, :, 1, :].reshape(len(world), -1)
        h.append(np.concatenate([(plane[a : a + 192] @ points).min(1) for a in range(0, len(world), 192)]))
    return np.array(h).T


def clear(world, obs):
    """Clear the calibrated sleeve and hand at the hip. Preserve the elbow hinge."""
    chest = obs[:, 1:3].mean(1)
    up = chest - obs[:, 7:9].mean(1)
    up /= np.maximum(norm(up), 1e-8)[:, None]
    front = np.cross(obs[:, 1] - obs[:, 2], up)
    front /= np.maximum(norm(front), 1e-8)[:, None]
    side = np.cross(up, front)
    origin = world[:, 20, :3, 3]
    for sign, ids in [(1, [10, 9, 8]), (-1, [18, 17, 16])]:
        a = world[:, ids]
        d = a[:, :, :3, 3] - origin[:, None]
        lat = np.sum(d * side[:, None], axis=-1) * sign
        dep = np.abs(np.sum(d * front[:, None], axis=-1))
        down = -np.sum(d * up[:, None], axis=-1)
        # A longer upper arm brings the forearm close to the waist. Taper
        # only the small supplemental roll as the palm swings clear of it.
        elbow = (0.282 - lat[:, 1]) * np.clip((0.215 - dep[:, 1]) / 0.085, 0, 1)
        fore = (0.288 - 0.53 * lat[:, 1] - 0.47 * lat[:, 2] - 0.12 * dep[:, 2]) * np.clip(
            (0.255 - dep[:, 2]) / 0.078, 0, 1
        )
        release = np.clip((down[:, 2] - 0.265) / 0.125, 0, 1)
        angle = np.clip(np.maximum(elbow / 0.28, fore * release / 0.39), 0, 0.085) * np.clip(
            (down[:, 1] - 0.04) / 0.10, 0, 1
        )
        r = Rotation.from_rotvec(front * (sign * angle[:, None])).as_matrix()[:, None]
        shoulder = a[:, :1, :3, 3:].copy()
        a[:, :, :3, 3:] -= shoulder
        a[:, :, :3, :] = r @ a[:, :, :3, :]
        a[:, :, :3, 3:] += shoulder
        world[:, ids] = a
    # Keep authored sole geometry. Compensate only for vertices driven
    # below the court by the longer shins; never force an airborne foot down.
    h = floor(world)
    shift = np.clip(-h.min(1), 0, 0.030)
    world[:, :, 1, 3] += shift[:, None]
    return h + shift[:, None]


def apply(k):
    t = time.monotonic()
    _, obs, _, _ = inputs(k)
    w = np.load(f'after/{k}.npy')
    h = clear(w, obs)
    save_matrices('final', k, w)
    np.save(Path('stats') / (k + '_floor.npy'), h)
    return k, round(float(h.min()), 4), round(time.monotonic() - t, 2)


if __name__ == '__main__':
    run(apply)

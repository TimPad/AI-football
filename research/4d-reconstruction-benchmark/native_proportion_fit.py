"""Preserve local neck axes and the previous support phase for the slim Man Base rig."""

import json
from pathlib import Path

import numpy as np
from native_clearance import floor, foot_geometry
from native_lean import ramp
from native_proportions import LEAN_SHA
from native_rig import Model
from native_series import groups, save_matrices
from scipy.spatial.transform import Rotation


def restore_neck(w):
    # Recover part of the 12 mm and 21 mm local reductions in native_fit.
    # Head, headfront and head_end move as a group even when looking down.
    def extend(child, parent, amount):
        v = w[:, child, :3, 3] - w[:, parent, :3, 3]
        return amount * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-10)

    lower = extend(15, 20, 0.005)
    upper = extend(14, 15, 0.010)
    w[:, 15, :3, 3] += lower
    w[:, 12:15, :3, 3] += (lower + upper)[:, None]


def support_delta(old, new):
    """Match the lower of the soles without snapping an airborne player down."""
    target = old.min(axis=1)
    actual = new.min(axis=1)
    follow = 1 - ramp(target, 0.02, 0.08)
    return np.maximum(-actual, (target - actual) * follow)


def length(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def rotate(r, v):
    return (r @ v[..., None])[..., 0]


def tilt_for_double_support(w, old, new, meta):
    """Match both requested heights with a small pelvic roll about the hip midpoint.

    Move each chain rigidly. Bring the spine back toward the original chest
    axis without changing the length of any segment or rotating the shoulders.
    """
    correction = old - new
    wanted = correction[:, 0] - correction[:, 1]
    near = old.max(1)
    target = wanted * (1 - ramp(near, 0.005, 0.043))
    # Smooth within a track and never mix different occlusion segments.
    smooth = target.copy()
    for seq in groups(meta):
        for ix in np.split(seq, np.flatnonzero(np.diff(meta[seq, 0]) != 1) + 1):
            values = np.pad(target[ix], 2, mode='edge')
            smooth[ix] = np.convolve(values, np.array([1, 4, 6, 4, 1]) / 16, mode='valid')
    dy = target + np.clip(smooth - target, -0.0017, 0.0017) * (1 - ramp(near, 0.024, 0.055))
    # Prefer the original pelvis when only one foot is loaded.
    pos = w[:, :, :3, 3]
    v = pos[:, 3] - pos[:, 7]
    h = v[:, 1]
    axis = np.cross(v, [0.0, 1.0, 0.0])
    radius = length(v)[:, 0]
    angle = np.arcsin(np.clip((h + dy) / radius, -1, 1)) - np.arcsin(np.clip(h / radius, -1, 1))
    angle = np.clip(angle, -0.084, 0.084) * ramp(length(axis)[:, 0], 0.115, 0.183)
    r = Rotation.from_rotvec(axis / np.maximum(length(axis), 1.0e-12) * angle[:, None]).as_matrix()
    mid = (pos[:, 3] + pos[:, 7]) * 0.5

    def shift(j):
        return rotate(r, pos[:, j] - mid) - (pos[:, j] - mid)

    for k in [0, 4]:
        pos[:, k : k + 4] += shift(k + 3)[:, None]
    spine = pos[:, 20] - pos[:, 22]
    pos[:, 23] += shift(23)
    pos[:, 22] += shift(22)
    w[:, 23, :3, :3] = r @ w[:, 23, :3, :3]
    goal = pos[:, 20] - pos[:, 22]
    axis = np.cross(spine, goal)
    theta = np.arctan2(length(axis), (spine * goal).sum(1, keepdims=True))
    q = Rotation.from_rotvec(axis * theta / np.maximum(length(axis), 1.0e-12)).as_matrix()
    chest = rotate(q, spine) - goal
    pos[:, 21] = pos[:, 22] + rotate(q, pos[:, 21] - pos[:, 20] + spine)
    w[:, 21:23, :3, :3] = q[:, None] @ w[:, 21:23, :3, :3]
    pos[:, 8:21] += chest[:, None]
    return angle


def adjust(w, old, clouds, meta):
    out = w.copy()
    restore_neck(out)
    new = floor(out, clouds)
    tilt = tilt_for_double_support(out, old, new, meta)
    new = floor(out, clouds)
    delta = support_delta(old, new)
    out[:, :, 1, 3] += delta[:, None]
    return out, new + delta[:, None], delta, tilt


def fit(clips):
    base = Model('lean.glb')
    if base.sha != LEAN_SHA:
        raise ValueError('Unexpected baseline')
    # Select identical vertex indices for all size variants.
    rig = Model('native.glb')
    reference = rig.skin(rig.world)
    new = Model('balanced.glb')
    clouds = foot_geometry(new, reference)
    before = foot_geometry(base, reference)
    for k in clips:
        w = np.load(f'refined/{k}.npy')
        old = np.load(f'../native-fit57/stats/{k}_floor.npy')
        if not np.allclose(old, floor(w, before), rtol=0, atol=1.0e-6):
            raise ValueError(f'Bad reference height for {k}')
        meta = np.array(json.loads(Path(f'meta/{k}.json').read_text()))
        out, after, delta, tilt = adjust(w, old, clouds, meta)
        if not np.allclose(floor(out, clouds), after, atol=1.0e-7) or after.min() < -1.0e-6:
            raise ValueError(f'Bad sole for {k}')
        save_matrices('adjusted', k, out)
        np.savez(Path('stats') / (k + '.npz'), old=old, after=after, delta=delta, tilt=tilt)
        print(k, len(w), round(float(delta.min() * 1e3), 2), flush=True)


if __name__ == '__main__':
    import sys

    fit(sys.argv[1:] or list(json.loads(Path('../kitlite/list.json').read_text())))
